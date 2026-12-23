// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

/// The BPE tokenizer flavors shared by `HunyuanTokenizer`; the Gemma families have their own
/// tokenizers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DenseTokFlavor {
  Hunyuan,
  Qwen3,
  Qwen35,
  Tekken { bos: u32, eos: u32 },
}

pub(super) struct HunyuanTokenizer {
  tok: Tokenizer,
  merges: Merges,
  flavor: DenseTokFlavor,
  special_from: u32,
  special_below: u32,
}

/// The prompt tokenizer of a loaded model: BPE for the dense families, SentencePiece unigram
/// for Gemma 3, and SentencePiece-alphabet BPE for Gemma 4.
pub(super) enum Tok {
  Dense(HunyuanTokenizer),
  Gemma3(gemma3::Tokenizer),
  Gemma4(Box<gemma4::Tokenizer>),
}

impl Tok {
  pub(super) fn load(g: &Gguf, family: &FamilyConfig) -> Result<Self> {
    match family {
      FamilyConfig::Gemma3(_) => Ok(Tok::Gemma3(gemma3::Tokenizer::load(g)?)),
      FamilyConfig::Gemma4(_) => Ok(Tok::Gemma4(Box::new(gemma4::Tokenizer::load(g)?))),
      FamilyConfig::Qwen35(q) => {
        Ok(Tok::Dense(HunyuanTokenizer::load(g, DenseTokFlavor::Qwen35, q.special_from, 0)?))
      }
      FamilyConfig::Dense(d) => {
        let (flavor, special_below) = match d.tokens {
          DenseTokens::Hunyuan { .. } => (DenseTokFlavor::Hunyuan, 0),
          DenseTokens::Qwen3 { .. } => (DenseTokFlavor::Qwen3, 0),
          DenseTokens::Llama { bos, eos, special_below } => {
            (DenseTokFlavor::Tekken { bos, eos }, special_below)
          }
        };
        Ok(Tok::Dense(HunyuanTokenizer::load(g, flavor, d.special_from, special_below)?))
      }
    }
  }

  /// Pairs this tokenizer with the `FamilyConfig` it was loaded for so prompt encoding matches
  /// exhaustively without `unreachable!()` arms.
  pub(super) fn into_family(self, family: FamilyConfig) -> Result<FamilyTok> {
    match (family, self) {
      (FamilyConfig::Dense(d), Tok::Dense(t)) => Ok(FamilyTok::Dense(d, t)),
      (FamilyConfig::Qwen35(q), Tok::Dense(t)) => Ok(FamilyTok::Qwen35(q, t)),
      (FamilyConfig::Gemma3(m), Tok::Gemma3(t)) => Ok(FamilyTok::Gemma3(m, t)),
      (FamilyConfig::Gemma4(m), Tok::Gemma4(t)) => Ok(FamilyTok::Gemma4(m, t)),
      _ => bail!("tokenizer does not match model family"),
    }
  }
}

impl HunyuanTokenizer {
  pub(super) fn load(
    g: &Gguf,
    flavor: DenseTokFlavor,
    special_from: u32,
    special_below: u32,
  ) -> Result<Self> {
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let merges_raw = g.array::<&str>("tokenizer.ggml.merges")?;
    let tok = Tokenizer::from_tokens(&tokens)?;
    let merges = match flavor {
      DenseTokFlavor::Hunyuan => Merges::from_raw_partial(&tokens, &merges_raw)?,
      DenseTokFlavor::Qwen3 | DenseTokFlavor::Qwen35 | DenseTokFlavor::Tekken { .. } => {
        Merges::from_raw(&tokens, &merges_raw)?
      }
    };
    Ok(Self { tok, merges, flavor, special_from, special_below })
  }

  pub(super) fn encode(&self, text: &str) -> Vec<u32> {
    match self.flavor {
      DenseTokFlavor::Hunyuan => {
        let mut out = Vec::new();
        for piece in hunyuan_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      DenseTokFlavor::Qwen3 => self.merges.encode(text),
      DenseTokFlavor::Qwen35 => {
        let mut out = Vec::new();
        for piece in qwen35::qwen35_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      DenseTokFlavor::Tekken { bos, eos } => {
        let marks = [("</s>", eos), ("<s>", bos)];
        let mut next: [Option<usize>; 2] = marks.map(|(m, _)| text.find(m));
        let mut out = Vec::new();
        let mut pos = 0;
        while let Some((idx, at)) = next
          .iter()
          .enumerate()
          .filter_map(|(idx, &opt)| opt.map(|at| (idx, at)))
          .min_by_key(|&(_, at)| at)
        {
          let (mark, id) = marks[idx];
          self.encode_tekken(&text[pos..at], &mut out);
          out.push(id);
          pos = at + mark.len();
          for (i, slot) in next.iter_mut().enumerate() {
            if let Some(prev) = *slot
              && prev < pos
            {
              *slot = text[pos..].find(marks[i].0).map(|rel| pos + rel);
            }
          }
        }
        self.encode_tekken(&text[pos..], &mut out);
        out
      }
    }
  }

  fn encode_tekken(&self, text: &str, out: &mut Vec<u32>) {
    for piece in tekken::pieces(text) {
      self.merges.encode_piece(piece, out);
    }
  }

  pub(super) fn decode(&self, ids: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
      if id >= self.special_from || id < self.special_below {
        continue;
      }
      bytes.extend_from_slice(self.tok.bytes(id as usize));
    }
    String::from_utf8_lossy(&bytes).into_owned()
  }
}
