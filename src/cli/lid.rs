// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The language of a model's text, for models that don't say which of their languages they heard
//! (Parakeet v3 and ultra): whatlang's trigrams among the model's languages.

/// ISO 639-1 codes, as the models name languages, and whatlang's ISO 639-3 ones: Parakeet's 25
/// but Maltese, which whatlang lacks, and the other Whisper / MOSS codes whatlang supports
/// (absent from whatlang 0.18: `mt`, `fil`, `ms`, `yue`).
const CODES: &str = "en:eng ru:rus uk:ukr be:bel bg:bul de:deu fr:fra es:spa it:ita pt:por pl:pol \
  cs:ces sk:slk sl:slv hr:hrv nl:nld da:dan sv:swe fi:fin et:est lv:lav lt:lit hu:hun ro:ron \
  el:ell he:heb ar:ara zh:cmn ja:jpn ko:kor \
  fa:pes hi:hin id:ind mk:mkd th:tha tl:tgl tr:tur ur:urd vi:vie";

/// Pairs of `CODES`.
fn codes() -> impl Iterator<Item = (&'static str, &'static str)> {
  CODES.split_whitespace().filter_map(|pair| pair.split_once(':'))
}

/// whatlang's language of an ISO 639-1 code.
fn lang(code: &str) -> Option<whatlang::Lang> {
  codes().find(|x| x.0 == code).and_then(|x| whatlang::Lang::from_code(x.1))
}

/// The language of `text` among `codes` (ISO 639-1; whatlang's 69 when none of them is known to
/// it), with whatlang's confidence in [0, 1]; `None` without letters to tell by.
pub fn language(text: &str, codes: &[String]) -> Option<(&'static str, f64)> {
  let list: Vec<whatlang::Lang> = codes.iter().filter_map(|c| lang(c)).collect();
  let detector = match list.is_empty() {
    true => whatlang::Detector::new(),
    false => whatlang::Detector::with_allowlist(list),
  };

  let info = detector.detect(text)?;
  let code = info.lang().code();
  Some((self::codes().find(|x| x.1 == code).map_or(code, |x| x.0), info.confidence()))
}

/// Whisper's languages and their English names, `_` for a space: `LANGUAGES` in openai/whisper's
/// `whisper/tokenizer.py`.
const NAMES: &str = "en:english zh:chinese de:german es:spanish ru:russian ko:korean fr:french \
  ja:japanese pt:portuguese tr:turkish pl:polish ca:catalan nl:dutch ar:arabic sv:swedish \
  it:italian id:indonesian hi:hindi fi:finnish vi:vietnamese he:hebrew uk:ukrainian el:greek \
  ms:malay cs:czech ro:romanian da:danish hu:hungarian ta:tamil no:norwegian th:thai ur:urdu \
  hr:croatian bg:bulgarian lt:lithuanian la:latin mi:maori ml:malayalam cy:welsh sk:slovak \
  te:telugu fa:persian lv:latvian bn:bengali sr:serbian az:azerbaijani sl:slovenian kn:kannada \
  et:estonian mk:macedonian br:breton eu:basque is:icelandic hy:armenian ne:nepali mn:mongolian \
  bs:bosnian kk:kazakh sq:albanian sw:swahili gl:galician mr:marathi pa:punjabi si:sinhala \
  km:khmer sn:shona yo:yoruba so:somali af:afrikaans oc:occitan ka:georgian be:belarusian tg:tajik \
  sd:sindhi gu:gujarati am:amharic yi:yiddish lo:lao uz:uzbek fo:faroese ht:haitian_creole \
  ps:pashto tk:turkmen nn:nynorsk mt:maltese sa:sanskrit lb:luxembourgish my:myanmar bo:tibetan \
  tl:tagalog mg:malagasy as:assamese tt:tatar haw:hawaiian ln:lingala ha:hausa ba:bashkir \
  jw:javanese su:sundanese yue:cantonese";

/// The English name of a language, lowercase, as Whisper's `LANGUAGES` has it (`english`): for
/// whisper-asr-webservice's `detected_language`. The code itself for one Whisper doesn't know.
pub fn name(code: &str) -> String {
  let mut names = NAMES.split_whitespace().filter_map(|pair| pair.split_once(':'));
  names.find(|x| x.0 == code).map_or(code.to_string(), |x| x.1.replace('_', " "))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn languages_of_text() {
    let codes = |c: &[&str]| c.iter().map(|c| c.to_string()).collect::<Vec<_>>();
    let parakeet = codes(&["en", "de", "uk", "ru", "pl", "cs", "sk"]);
    let said = |text| language(text, &parakeet).map(|l| l.0);
    assert_eq!(said("The quick brown fox jumps over the lazy dog."), Some("en"));
    assert_eq!(said("Привіт, як справи? Що ти робиш сьогодні ввечері?"), Some("uk"));
    assert_eq!(said("Привет, как дела? Что ты делаешь сегодня вечером?"), Some("ru"));
    assert_eq!(said("Ich habe heute keine Zeit, aber morgen gerne."), Some("de"));
    assert_eq!(said(""), None);
    // Outside the list: the closest within it.
    assert_eq!(language("Привет, как дела?", &codes(&["uk", "en"])).map(|l| l.0), Some("uk"));
    let moss = codes(&["en", "fa", "hi", "id", "mk", "th", "tl", "tr", "ur", "vi"]);
    assert_eq!(
      language("Bugün hava çok güzel, dışarı çıkmak istiyorum.", &moss).map(|l| l.0),
      Some("tr")
    );
    assert_eq!(language("วันนี้เป็นวันที่ดีมากสำหรับทุกคน", &moss).map(|l| l.0), Some("th"));
    assert_eq!(language("आज मौसम बहुत अच्छा है और हम बाहर जा रहे हैं।", &moss).map(|l| l.0), Some("hi"));
    assert_eq!(
      language("Hôm nay trời rất đẹp và tôi muốn đi dạo.", &moss).map(|l| l.0),
      Some("vi")
    );
    assert_eq!(
      language("امروز هوا خیلی خوب است و ما بیرون می‌رویم.", &moss).map(|l| l.0),
      Some("fa")
    );
    assert_eq!(name("en"), "english");
    assert_eq!(name("uk"), "ukrainian");
    assert_eq!(name("zh"), "chinese");
    assert_eq!(name("ht"), "haitian creole");
    assert_eq!(name("xx"), "xx");
  }
}
