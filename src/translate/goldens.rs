// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Golden tests of the translator's pure parts: the `hunyuan-dense` and `qwen35` pre-tokenizers,
//! the prompt templates, [`TranslateOptions`], the byte-merge table and load errors.
//!
//! Everything here is synthetic and offline: no model file, no network, no GPU.

use crate::translate::{
  TranslateOptions, format_inst_trans, format_prompt, format_prompt_with, hunyuan_pieces, qwen35,
};
use crate::whisper::tokenizer::Merges;
use crate::{Backend, Translator};

/// The pre-tokenizer edge cases every family's golden test runs.
const EDGE_CASES: &[&str] = &[
  "Привет, мир!",
  "¿Cómo estás? mañana",
  "明日の会議は9時です。",
  "你好世界",
  "Hello 🚀!",
  "1234567",
  "18:45",
  "a\n  b",
  "  lead",
  "trail  ",
  "'s",
  "-word",
  "\"hi\"",
];

#[test]
fn hunyuan_pieces_goldens() {
  // `hunyuan-dense`: 1..=3 numerics, then CJK, then the byte-BPE word/punctuation/space split.
  let expected: &[&[&str]] = &[
    &["Привет", ",", " мир", "!"],
    &["¿", "Cómo", " estás", "?", " mañana"],
    &["明日の会議は", "9", "時です", "。"],
    &["你好世界"],
    &["Hello", " ", "🚀", "!"],
    &["123", "456", "7"],
    &["18", ":", "45"],
    &["a", "\n", " ", " b"],
    &[" ", " lead"],
    &["trail", "  "],
    &["'s"],
    &["-word"],
    &["\"hi", "\""],
  ];
  assert_eq!(EDGE_CASES.len(), expected.len());
  for (&input, &want) in EDGE_CASES.iter().zip(expected) {
    assert_eq!(hunyuan_pieces(input), want, "{input:?}");
  }
}

#[test]
fn qwen35_pieces_goldens() {
  // `qwen35`: single numerics, `\p{L}\p{M}` runs, the `'s` contraction and the `?punct` prefix.
  let expected: &[&[&str]] = &[
    &["Привет", ",", " мир", "!"],
    &["¿Cómo", " estás", "?", " mañana"],
    &["明日の会議は", "9", "時です", "。"],
    &["你好世界"],
    &["Hello", " 🚀!"],
    &["1", "2", "3", "4", "5", "6", "7"],
    &["1", "8", ":", "4", "5"],
    &["a", "\n", " ", " b"],
    &[" ", " lead"],
    &["trail", "  "],
    &["'s"],
    &["-word"],
    &["\"hi", "\""],
  ];
  assert_eq!(EDGE_CASES.len(), expected.len());
  for (&input, &want) in EDGE_CASES.iter().zip(expected) {
    assert_eq!(qwen35::qwen35_pieces(input), want, "{input:?}");
  }
}

#[test]
fn format_prompt_goldens() {
  assert_eq!(
    format_prompt("Привет.", "ru", "en", None),
    "Translate the following segment into English, without additional explanation.\nПривет."
  );
  assert_eq!(
    format_prompt("Hello.", "en", "ru", None),
    "Translate the following segment into Russian, without additional explanation.\nHello."
  );
  assert_eq!(
    format_prompt("你好。", "zh", "en", None),
    "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n你好。"
  );
  assert_eq!(
    format_prompt("Hello.", "en", "zh", None),
    "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\nHello."
  );
  // A context is prepended verbatim; a blank one is ignored.
  assert_eq!(
    format_prompt("Он прав.", "ru", "en", Some("John left.")),
    "John left.\nBased on the context above, translate only the following segment into English, \
     without additional explanation.\nОн прав."
  );
  assert_eq!(
    format_prompt("Он прав.", "ru", "en", Some("   ")),
    "Translate the following segment into English, without additional explanation.\nОн прав."
  );
}

#[test]
fn format_prompt_with_goldens() {
  let glossary = [
    ("residency".to_string(), "резидентура".to_string()),
    ("Falcon".to_string(), "Сокол".to_string()),
  ];
  assert_eq!(
    format_prompt_with("Hello.", "en", "ru", None, &glossary),
    concat!(
      "Use the following glossary (without additional explanation):\n",
      "residency -> резидентура\n",
      "Falcon -> Сокол\n\n",
      "Translate the following segment into Russian, without additional explanation.\n",
      "Hello."
    )
  );
  assert_eq!(
    format_prompt_with("你好。", "zh", "en", None, &glossary),
    concat!(
      "参考下面的术语表（不要额外解释）：\n",
      "residency -> резидентура\n",
      "Falcon -> Сокол\n\n",
      "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n",
      "你好。"
    )
  );
  // A blank context is ignored, and glossary entries are trimmed.
  assert_eq!(
    format_prompt_with(
      "Hello.",
      "en",
      "ru",
      Some("  \n "),
      &[(" residency ".to_string(), " резидентура ".to_string())],
    ),
    concat!(
      "Use the following glossary (without additional explanation):\n",
      "residency -> резидентура\n\n",
      "Translate the following segment into Russian, without additional explanation.\n",
      "Hello."
    )
  );
}

#[test]
fn format_inst_trans_goldens() {
  // Without context or glossary it is the plain prompt, with no constraint section.
  assert_eq!(
    format_inst_trans("Привет.", Some("ru"), "en", None, &[]),
    "Translate the following segment into English, without additional explanation.\nПривет."
  );

  assert_eq!(
    format_inst_trans("Привет.", Some("ru"), "en", Some("Earlier."), &[]),
    concat!(
      "Please translate the following Russian subtitle into English and strictly follow all ",
      "constraints.\n",
      "【Source Text】\n",
      "Привет.\n\n",
      "【Constraints】\n",
      "1. 【Context】Prior dialogue (for disambiguation only, do not translate):\n",
      "Earlier.\n",
      "Output the translation directly, without any extra explanation."
    )
  );

  assert_eq!(
    format_inst_trans(
      "Привет.",
      None,
      "en",
      None,
      &[("residency".to_string(), "резидентура".to_string())],
    ),
    concat!(
      "Please translate the following subtitle into English and strictly follow all constraints.\n",
      "【Source Text】\n",
      "Привет.\n\n",
      "【Constraints】\n",
      "1. 【Hard Constraints】Terminology glossary: residency→резидентура.\n",
      "Output the translation directly, without any extra explanation."
    )
  );

  // Context first, then the glossary, numbered from 1.
  assert_eq!(
    format_inst_trans(
      "Привет.",
      Some("ru"),
      "en",
      Some("Earlier."),
      &[
        ("residency".to_string(), "резидентура".to_string()),
        ("Falcon".to_string(), "Сокол".to_string()),
      ],
    ),
    concat!(
      "Please translate the following Russian subtitle into English and strictly follow all ",
      "constraints.\n",
      "【Source Text】\n",
      "Привет.\n\n",
      "【Constraints】\n",
      "1. 【Context】Prior dialogue (for disambiguation only, do not translate):\n",
      "Earlier.\n",
      "2. 【Hard Constraints】Terminology glossary: residency→резидентура, Falcon→Сокол.\n",
      "Output the translation directly, without any extra explanation."
    )
  );
}

#[test]
fn translate_options_defaults_and_builders() {
  let default = TranslateOptions::default();
  assert_eq!(default.source, None);
  assert_eq!(default.target, "en");
  assert_eq!(default.context, None);
  assert!(default.glossary.is_empty());
  assert_eq!(default.max_tokens, 256);

  let set = TranslateOptions::new("ru")
    .source("en")
    .context("Earlier line.")
    .glossary(vec![("home".to_string(), "дом".to_string())])
    .max_tokens(64);
  assert_eq!(set.source.as_deref(), Some("en"));
  assert_eq!(set.target, "ru");
  assert_eq!(set.context.as_deref(), Some("Earlier line."));
  assert_eq!(set.glossary, vec![("home".to_string(), "дом".to_string())]);
  assert_eq!(set.max_tokens, 64);
}

/// GPT-2's token string for `byte`: the byte's own char when printable, else one of the chars
/// from U+0100 up, in byte order (as `whisper::tokenizer` maps them).
fn byte_token(byte: u8) -> String {
  let mut next = 256u32;
  for b in 0..256u32 {
    let c = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
      b
    } else {
      let c = next;
      next += 1;
      c
    };
    if b == u32::from(byte) {
      return char::from_u32(c).unwrap().to_string();
    }
  }
  unreachable!("every byte has a token string")
}

/// The id of `byte`'s token in `tokens`.
fn id_of(tokens: &[String], byte: u8) -> u32 {
  let token = byte_token(byte);
  tokens.iter().position(|t| *t == token).unwrap() as u32
}

#[test]
fn merges_partial_vocabulary_omits_an_unused_byte() {
  // A vocabulary like Hy-MT3's: every byte token but byte 0x0e's, which no text uses.
  let omitted = byte_token(0x0e);
  let tokens: Vec<String> = (0..=255u8).map(byte_token).filter(|t| *t != omitted).collect();
  let raw: Vec<&str> = tokens.iter().map(String::as_str).collect();

  assert!(Merges::from_raw(&raw, &[]).is_err(), "from_raw needs every byte");
  let merges = Merges::from_raw_partial(&raw, &[]).unwrap();

  for text in ["Hello", "Привет"] {
    let mut out = Vec::new();
    merges.encode_piece(text, &mut out);
    let want: Vec<u32> = text.bytes().map(|b| id_of(&tokens, b)).collect();
    assert_eq!(out, want, "{text:?}");
  }

  // The missing byte is dropped rather than encoded.
  let mut out = Vec::new();
  merges.encode_piece("\u{0e}", &mut out);
  assert!(out.is_empty(), "byte 0x0e has no token: {out:?}");
}

#[test]
fn load_with_reports_missing_files_and_the_neural_engine() {
  let missing = std::env::temp_dir().join("wavo-goldens-no-such-model.gguf");
  let _ = std::fs::remove_file(&missing);
  assert!(Translator::load_with(&missing, Backend::Cpu).is_err());

  // A header-only GGUF opens, so `load_with` reaches the backend check.
  let path = std::env::temp_dir().join(format!("wavo-goldens-empty-{}.gguf", std::process::id()));
  let mut header = b"GGUF".to_vec();
  header.extend(3u32.to_le_bytes());
  header.extend(0u64.to_le_bytes()); // tensors
  header.extend(0u64.to_le_bytes()); // metadata
  std::fs::write(&path, &header).unwrap();
  let err = Translator::load_with(&path, Backend::NeuralEngine).err().unwrap();
  let _ = std::fs::remove_file(&path);
  assert!(err.to_string().contains("Neural Engine"), "{err}");
}
