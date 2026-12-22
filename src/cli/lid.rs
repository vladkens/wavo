// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The language of a model's text, for models that don't say which of their languages they heard
//! (Parakeet v3 and ultra): whatlang's trigrams among the model's languages.

#![allow(dead_code)] // `classify_utterance` and friends are exercised in tests pending wiring.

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

/// ISO 639-1 codes whatlang 0.18 has no model for (see `CODES`): it can neither detect them nor
/// take them in an allowlist, so `lang` returns `None` and a caller asking for one gets no
/// language rather than a neighbouring one. Explicit so callers can tell them from a typo.
pub const UNSUPPORTED_BY_WHATLANG: &[&str] = &["fil", "ms", "yue", "mt"];

/// whatlang's language of an ISO 639-1 code.
fn lang(code: &str) -> Option<whatlang::Lang> {
  codes().find(|x| x.0 == code).and_then(|x| whatlang::Lang::from_code(x.1))
}

/// Detects the script of `text` by counting alphabetic characters across writing systems.
/// Returns `Some(iso_639_1)` directly when the script uniquely identifies a language (`ja`, `zh`,
/// `ko`, `he`, `th`, `hi`), or `None` when Latin/Cyrillic/Arabic/no letters need further handling.
pub fn script_hint(text: &str) -> Option<&'static str> {
  let (mut kana, mut han, mut hangul, mut he, mut th, mut hi, mut cyr, mut ar, mut lat) =
    (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
  for c in text.chars() {
    match c {
      '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}' => kana += 1,
      '\u{3400}'..='\u{4dbf}'
      | '\u{4e00}'..='\u{9fff}'
      | '\u{f900}'..='\u{faff}'
      | '\u{20000}'..='\u{2ffff}' => han += 1,
      '\u{ac00}'..='\u{d7af}' | '\u{1100}'..='\u{11ff}' | '\u{3130}'..='\u{318f}' => hangul += 1,
      '\u{0590}'..='\u{05ff}' => he += 1,
      '\u{0e00}'..='\u{0e7f}' => th += 1,
      '\u{0900}'..='\u{097f}' => hi += 1,
      '\u{0400}'..='\u{04ff}' | '\u{0500}'..='\u{052f}' => cyr += 1,
      '\u{0600}'..='\u{06ff}' | '\u{0750}'..='\u{077f}' => ar += 1,
      c if c.is_ascii_alphabetic() || matches!(c, '\u{00c0}'..='\u{024f}') => lat += 1,
      _ => {}
    }
  }
  let max_cjk = (kana + han).max(hangul);
  let max_other = he.max(th).max(hi).max(cyr).max(ar).max(lat);
  if max_cjk == 0 && max_other == 0 {
    return None;
  }
  if kana > 0 && kana + han >= max_other {
    return Some("ja");
  }
  if han > 0 && han >= max_other && han >= hangul {
    return Some("zh");
  }
  if hangul > 0 && hangul >= max_other {
    return Some("ko");
  }
  if he > 0 && he >= th.max(hi).max(cyr).max(ar).max(lat) {
    return Some("he");
  }
  if th > 0 && th >= hi.max(cyr).max(ar).max(lat) {
    return Some("th");
  }
  if hi > 0 && hi >= cyr.max(ar).max(lat) {
    return Some("hi");
  }
  if cyr > 0 && cyr >= ar.max(lat) {
    return Some("cyr");
  }
  if ar > 0 && ar >= lat {
    return Some("ar");
  }
  None
}

/// Whether `code` is normally written in a non-Latin script.
fn script_of_lang(code: &str) -> &'static str {
  match code {
    "ja" => "ja",
    "zh" | "yue" => "zh",
    "ko" => "ko",
    "he" => "he",
    "th" => "th",
    "hi" => "hi",
    "ru" | "uk" | "be" | "bg" | "mk" | "sr" => "cyr",
    "ar" | "fa" | "ur" => "ar",
    _ => "lat",
  }
}

/// Returns `Some(source_code)` when `text` appears to be in a different language from `target`
/// and should be translated; `None` when it already matches `target`, has no letters, or is too
/// short in the same script to distinguish reliably.
pub fn should_translate(text: &str, target: &str) -> Option<&'static str> {
  if !text.chars().any(char::is_alphabetic) {
    return None;
  }
  let target_norm = target.split(['-', '_']).next().unwrap_or(target).to_ascii_lowercase();
  let target_script = script_of_lang(&target_norm);

  match script_hint(text) {
    Some("ja") => (target_norm != "ja").then_some("ja"),
    Some("zh") => (target_norm != "zh" && target_norm != "yue").then_some("zh"),
    Some("ko") => (target_norm != "ko").then_some("ko"),
    Some("he") => (target_norm != "he").then_some("he"),
    Some("th") => (target_norm != "th").then_some("th"),
    Some("hi") => (target_norm != "hi").then_some("hi"),
    Some("cyr") => {
      let allow = ["ru", "uk", "be", "bg", "mk"].iter().map(|s| s.to_string()).collect::<Vec<_>>();
      let list: Vec<whatlang::Lang> = allow.iter().filter_map(|c| lang(c)).collect();
      let detected = whatlang::Detector::with_allowlist(list).detect(text).and_then(|info| {
        if !info.is_reliable() {
          return None;
        }
        let iso3 = info.lang().code();
        Some(codes().find(|x| x.1 == iso3).map_or(iso3, |x| x.0))
      });
      let detected = detected.unwrap_or_else(|| {
        if text.chars().any(|c| matches!(c, 'і' | 'ї' | 'є' | 'ґ' | 'І' | 'Ї' | 'Є' | 'Ґ'))
        {
          "uk"
        } else if text.chars().any(|c| matches!(c, 'ы' | 'э' | 'ё' | 'ъ' | 'Ы' | 'Э' | 'Ё' | 'Ъ'))
        {
          "ru"
        } else {
          "und"
        }
      });
      if target_script != "cyr" {
        return Some(detected);
      }
      if text.split_whitespace().count() <= 2 {
        return None;
      }
      (detected != "und" && detected != target_norm).then_some(detected)
    }
    Some("ar") => {
      let allow = ["ar", "fa", "ur"].iter().map(|s| s.to_string()).collect::<Vec<_>>();
      let list: Vec<whatlang::Lang> = allow.iter().filter_map(|c| lang(c)).collect();
      let detected = whatlang::Detector::with_allowlist(list)
        .detect(text)
        .filter(whatlang::Info::is_reliable)
        .map(|info| {
          let iso3 = info.lang().code();
          codes().find(|x| x.1 == iso3).map_or(iso3, |x| x.0)
        })
        .unwrap_or_else(|| {
          if text.chars().any(|c| matches!(c, 'ٹ' | 'ڈ' | 'ڑ' | 'ے')) {
            "ur"
          } else if text.chars().any(|c| matches!(c, 'پ' | 'چ' | 'ژ' | 'گ' | 'ی' | 'ک')) {
            "fa"
          } else {
            "und"
          }
        });
      if target_script != "ar" {
        return Some(detected);
      }
      if text.split_whitespace().count() <= 2 {
        return None;
      }
      (detected != "und" && detected != target_norm).then_some(detected)
    }
    _ => {
      // Latin (or mixed punctuation with Latin).
      let info = whatlang::Detector::new().detect(text)?;
      let iso3 = info.lang().code();
      let detected = codes().find(|x| x.1 == iso3).map_or(iso3, |x| x.0);
      if target_script != "lat" {
        return Some(if info.is_reliable() || info.confidence() >= 0.5 { detected } else { "und" });
      }
      if detected == target_norm {
        return None;
      }
      // Avoid mangling short ambiguous Latin lines (e.g. "Okay.", "Yes.", "Wait.") when translating
      // between Latin-script languages.
      if text.split_whitespace().count() <= 2 && !info.is_reliable() {
        return None;
      }
      Some(detected)
    }
  }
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

/// One utterance's language, with the evidence behind it: `code` is `None` when the text has no
/// letters, is too short, or is ambiguous between languages of one script (`unknown`).
#[derive(Debug, Clone, PartialEq)]
pub struct LidResult {
  /// The ISO 639-1 code of `CODES`, or whatlang's ISO 639-3 for a language it lacks.
  pub code: Option<&'static str>,
  /// The evidence's confidence in [0, 1]; `0.0` without a code.
  pub confidence: f64,
  /// What decided it (`whatlang`, `script-kana`, ...) or why it abstained (`han-ambiguous`).
  pub evidence: &'static str,
  /// Whether no language was decided, so `code` is `None`.
  pub unknown: bool,
}

/// `text` without markup and acoustic events, for detection only (never for display):
/// `[laughter]` and `(applause)` lose their whole span, `<v Speaker>` and `<i>`/`</i>` only their
/// tags. The words left over are joined by single spaces; the caller's text is not touched.
pub fn strip_markup_and_events(text: &str) -> String {
  let chars: Vec<char> = text.chars().collect();
  let mut out = String::with_capacity(text.len());
  let mut i = 0;
  while i < chars.len() {
    let close = match chars[i] {
      '[' => ']',
      '(' => ')',
      '<' => '>',
      c => {
        out.push(c);
        i += 1;
        continue;
      }
    };
    if let Some(offset) = chars[i..].iter().position(|c| *c == close) {
      out.push(' ');
      i += offset + 1;
    } else {
      out.push(chars[i]);
      i += 1;
    }
  }
  out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The language of one utterance, with its evidence: the script first, then whatlang among the
/// languages of that script. `prev_speaker_lang`, the last language of the same speaker, only
/// gives context to text too short to tell (and keeps Han-only text under a Japanese speaker from
/// turning Chinese); it is never taken as the answer itself.
pub fn classify_utterance(text: &str, prev_speaker_lang: Option<&str>) -> LidResult {
  let cleaned = strip_markup_and_events(text);
  let letters = cleaned.chars().filter(|c| c.is_alphabetic()).count();
  if letters == 0 {
    return abstain("no-letters");
  }
  let hint = script_hint(&cleaned);
  let prev = prev_speaker_lang.and_then(known_code);
  if letters <= 3 {
    return classify_short(hint, prev);
  }
  match hint {
    Some(code @ ("ja" | "ko" | "he" | "th" | "hi")) => script_result(code, 0.9),
    Some("zh") if prev == Some("ja") => abstain("han-ambiguous"),
    Some("zh") => script_result("zh", 0.8),
    Some("cyr") => cyrillic(&cleaned),
    Some("ar") => arabic(&cleaned),
    _ => latin(&cleaned),
  }
}

/// The three-letters-or-fewer case: a script that names one language still decides (with less
/// confidence), Han needs the speaker's context to choose between Chinese and Japanese, and
/// Cyrillic, Arabic and Latin have too few trigrams: only the speaker's script says anything.
fn classify_short(hint: Option<&'static str>, prev: Option<&'static str>) -> LidResult {
  match hint {
    Some(code @ ("ja" | "ko" | "he" | "th" | "hi")) => script_result(code, 0.6),
    Some("zh") if prev == Some("ja") => abstain("han-ambiguous"),
    Some("zh") => script_result("zh", 0.5),
    _ => {
      let script = match hint {
        Some("cyr") => "cyr",
        Some("ar") => "ar",
        _ => "lat",
      };
      match prev.filter(|code| script_of_lang(code) == script) {
        Some(code) => LidResult {
          code: Some(code),
          confidence: 0.55,
          evidence: "speaker-context",
          unknown: false,
        },
        None => abstain("too-short"),
      }
    }
  }
}

/// Cyrillic text: whatlang among `ru`, `uk`, `be`, `bg` and `mk` when it is sure, else the letters
/// only `uk` or `ru` uses, else no guess: `"Да, верно"` is not enough to call it Russian.
fn cyrillic(text: &str) -> LidResult {
  let allow = ["ru", "uk", "be", "bg", "mk"];
  let list: Vec<whatlang::Lang> = allow.iter().filter_map(|c| lang(c)).collect();
  let info = whatlang::Detector::with_allowlist(list).detect(text);
  if let Some(info) = info.filter(whatlang::Info::is_reliable) {
    return LidResult {
      code: Some(iso1(info.lang())),
      confidence: info.confidence(),
      evidence: "whatlang",
      unknown: false,
    };
  }
  if text.chars().any(|c| matches!(c, 'і' | 'ї' | 'є' | 'ґ' | 'І' | 'Ї' | 'Є' | 'Ґ')) {
    return LidResult {
      code: Some("uk"),
      confidence: 0.7,
      evidence: "cyrillic-letters",
      unknown: false,
    };
  }
  if text.chars().any(|c| matches!(c, 'ы' | 'э' | 'ё' | 'ъ' | 'Ы' | 'Э' | 'Ё' | 'Ъ')) {
    return LidResult {
      code: Some("ru"),
      confidence: 0.7,
      evidence: "cyrillic-letters",
      unknown: false,
    };
  }
  abstain("cyrillic-ambiguous")
}

/// Arabic text: whatlang among `ar`, `fa` and `ur` when it is sure, else the letters only `ur`
/// or `fa` writes, else no guess.
fn arabic(text: &str) -> LidResult {
  let allow = ["ar", "fa", "ur"];
  let list: Vec<whatlang::Lang> = allow.iter().filter_map(|c| lang(c)).collect();
  let detector = whatlang::Detector::with_allowlist(list);
  if let Some(info) = detector.detect(text).filter(whatlang::Info::is_reliable) {
    return LidResult {
      code: Some(iso1(info.lang())),
      confidence: info.confidence(),
      evidence: "whatlang",
      unknown: false,
    };
  }
  if text.chars().any(|c| matches!(c, 'ٹ' | 'ڈ' | 'ڑ' | 'ے')) {
    return LidResult {
      code: Some("ur"),
      confidence: 0.7,
      evidence: "arabic-letters",
      unknown: false,
    };
  }
  if text.chars().any(|c| matches!(c, 'پ' | 'چ' | 'ژ' | 'گ' | 'ی' | 'ک')) {
    return LidResult {
      code: Some("fa"),
      confidence: 0.7,
      evidence: "arabic-letters",
      unknown: false,
    };
  }
  abstain("arabic-ambiguous")
}

/// Latin text: whatlang when it is sure, or at least half sure, else no guess (cognates such as
/// `"La radio"` carry too little signal).
fn latin(text: &str) -> LidResult {
  match whatlang::Detector::new().detect(text) {
    Some(info) if info.is_reliable() || info.confidence() >= 0.5 => LidResult {
      code: Some(iso1(info.lang())),
      confidence: info.confidence(),
      evidence: "whatlang",
      unknown: false,
    },
    _ => abstain("latin-ambiguous"),
  }
}

/// `detected` as an ISO 639-1 code of `CODES`, or whatlang's ISO 639-3 for one it lacks.
fn iso1(detected: whatlang::Lang) -> &'static str {
  let code = detected.code();
  codes().find(|x| x.1 == code).map_or(code, |x| x.0)
}

/// The static ISO 639-1 code `code` names (its primary subtag, lowercased),
/// `UNSUPPORTED_BY_WHATLANG` included; `None` for one the file doesn't know (`und`, a typo).
fn known_code(code: &str) -> Option<&'static str> {
  let code = code.split(['-', '_']).next().unwrap_or(code).to_ascii_lowercase();
  codes()
    .find(|x| x.0 == code.as_str())
    .map(|x| x.0)
    .or_else(|| UNSUPPORTED_BY_WHATLANG.iter().copied().find(|x| *x == code.as_str()))
}

/// No language decided, for `evidence`.
fn abstain(evidence: &'static str) -> LidResult {
  LidResult { code: None, confidence: 0.0, evidence, unknown: true }
}

/// A language the script alone names, with `confidence` and the script as evidence.
fn script_result(code: &'static str, confidence: f64) -> LidResult {
  let evidence = match code {
    "ja" => "script-kana",
    "zh" => "script-han",
    "ko" => "script-hangul",
    "he" => "script-hebrew",
    "th" => "script-thai",
    _ => "script-devanagari",
  };
  LidResult { code: Some(code), confidence, evidence, unknown: false }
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

  #[test]
  fn script_and_should_translate() {
    assert_eq!(should_translate("...", "en"), None);
    assert_eq!(should_translate("", "en"), None);
    assert_eq!(should_translate("12:45", "en"), None);
    assert_eq!(should_translate("Да.", "en"), Some("und"));
    assert_eq!(
      should_translate("Привет, как дела? Что ты делаешь сегодня вечером?", "en"),
      Some("ru")
    );
    assert_eq!(should_translate("Мы были здесь.", "en"), Some("ru"));
    assert_eq!(should_translate("Привіт, як справи?", "en"), Some("uk"));
    assert_eq!(should_translate("你好。", "en"), Some("zh"));
    assert_eq!(should_translate("明日の午前九時に会議が始まります。", "en"), Some("ja"));
    assert_eq!(should_translate("안녕하세요", "en"), Some("ko"));
    assert_eq!(should_translate("שלום", "en"), Some("he"));
    assert_eq!(should_translate("วันนี้", "en"), Some("th"));
    assert_eq!(should_translate("नमस्ते", "en"), Some("hi"));
    assert_eq!(should_translate("مرحبا", "en"), Some("und"));
    assert_eq!(should_translate("مرحبا، كيف حالك اليوم؟ الطقس جميل جدا.", "en"), Some("und"));
    assert_eq!(should_translate("امروز هوا خیلی خوب است و ما بیرون می‌رویم.", "en"), Some("fa"));
    assert_eq!(should_translate("The meeting starts at nine in the morning.", "en"), None);
    assert_eq!(
      should_translate("El tren sale del andén 12 a las seis y media de la tarde.", "en"),
      Some("es")
    );
    assert_eq!(should_translate("Okay.", "en"), None);
    assert_eq!(should_translate("Hello.", "ru"), Some("und"));
    assert_eq!(should_translate("The meeting starts at nine in the morning.", "ru"), Some("en"));
    assert_eq!(should_translate("Привет, как дела?", "ru"), None);
  }
}

#[cfg(test)]
mod classify_tests {
  use super::*;

  fn said(text: &str, prev: Option<&str>) -> LidResult {
    classify_utterance(text, prev)
  }

  #[test]
  fn markup_and_events_are_stripped_for_detection() {
    assert_eq!(strip_markup_and_events("[laughter] (applause)"), "");
    assert_eq!(strip_markup_and_events("<v Speaker>Hello</v> <i>there</i>"), "Hello there");
    assert_eq!(strip_markup_and_events("a [music] b (coughs) c"), "a b c");
    assert_eq!(strip_markup_and_events("plain text, untouched!"), "plain text, untouched!");
    assert_eq!(strip_markup_and_events("unclosed [bracket"), "unclosed [bracket");
    let original = String::from("[laughter] hello");
    assert_eq!(strip_markup_and_events(&original), "hello");
    assert_eq!(original, "[laughter] hello");
  }

  #[test]
  fn markup_and_events_only_have_no_language() {
    for text in ["[laughter] (applause)", "<v Speaker>", "♪ ♪"] {
      assert_eq!(
        said(text, None),
        LidResult { code: None, confidence: 0.0, evidence: "no-letters", unknown: true },
        "{text}"
      );
    }
  }

  #[test]
  fn names_and_numbers_have_no_letters() {
    assert_eq!(said("12:45", None).evidence, "no-letters");
    assert_eq!(said("42 / 7 = 6", None).evidence, "no-letters");
    assert_eq!(
      said("Li", None),
      LidResult { code: None, confidence: 0.0, evidence: "too-short", unknown: true }
    );
  }

  #[test]
  fn three_letters_or_fewer_abstain_without_context() {
    for text in ["OK", "Да", "نعم", "abc"] {
      assert_eq!(
        said(text, None),
        LidResult { code: None, confidence: 0.0, evidence: "too-short", unknown: true },
        "{text}"
      );
    }
    // A script that names one language still decides, with less confidence than a sentence.
    assert_eq!(
      said("はい", None),
      LidResult { code: Some("ja"), confidence: 0.6, evidence: "script-kana", unknown: false }
    );
    assert_eq!(said("네", None).code, Some("ko"));
    assert_eq!(said("כן", None).code, Some("he"));
    assert_eq!(said("ใช่", None).code, Some("th"));
  }

  #[test]
  fn short_text_uses_the_speaker_only_within_its_script() {
    assert_eq!(
      said("Да", Some("ru")),
      LidResult { code: Some("ru"), confidence: 0.55, evidence: "speaker-context", unknown: false }
    );
    assert_eq!(said("Yes", Some("en")).code, Some("en"));
    assert_eq!(said("Yes", Some("en-US")).code, Some("en"));
    // Another script's speaker says nothing about it.
    assert_eq!(said("Да", Some("en")).evidence, "too-short");
    assert_eq!(said("Yes", Some("ru")).evidence, "too-short");
    // A script that names one language is not overridden by the speaker.
    assert_eq!(said("はい", Some("en")).code, Some("ja"));
  }

  #[test]
  fn han_only_is_chinese_unless_the_speaker_is_japanese() {
    assert_eq!(
      said("東京大学", None),
      LidResult { code: Some("zh"), confidence: 0.8, evidence: "script-han", unknown: false }
    );
    assert_eq!(
      said("東京大学", Some("ja")),
      LidResult { code: None, confidence: 0.0, evidence: "han-ambiguous", unknown: true }
    );
    assert_eq!(
      said("日本", None),
      LidResult { code: Some("zh"), confidence: 0.5, evidence: "script-han", unknown: false }
    );
    assert_eq!(said("日本", Some("ja")).evidence, "han-ambiguous");
    // Kana decides Japanese; Han alone never does.
    assert_eq!(
      said("こんにちは", None),
      LidResult { code: Some("ja"), confidence: 0.9, evidence: "script-kana", unknown: false }
    );
  }

  #[test]
  fn cyrillic_languages() {
    assert_eq!(said("Привіт, як справи? Що ти робиш сьогодні ввечері?", None).code, Some("uk"));
    assert_eq!(said("Привет, как дела? Что ты делаешь сегодня вечером?", None).code, Some("ru"));
    // Shared letters and too few trigrams: no Russian guess.
    assert_eq!(
      said("Да, верно", None),
      LidResult { code: None, confidence: 0.0, evidence: "cyrillic-ambiguous", unknown: true }
    );
    // Whatlang unsure, but the letters decide.
    assert_eq!(said("Дякую, їжак!", None).code, Some("uk"));
    assert_eq!(said("Це ёлка, а не дуб.", None).code, Some("ru"));
    // The speaker never overrides whatlang's Cyrillic call.
    assert_eq!(
      said("Привет, как дела? Что ты делаешь сегодня вечером?", Some("uk")).code,
      Some("ru")
    );
  }

  #[test]
  fn arabic_languages() {
    assert_eq!(said("امروز هوا خیلی خوب است و ما بیرون می‌رویم.", None).code, Some("fa"));
    assert_eq!(said("آج موسم بہت اچھا ہے اور ہم باہر جا رہے ہیں۔", None).code, Some("ur"));
    assert_eq!(
      said("مرحبا، كيف حالك اليوم؟", None),
      LidResult { code: None, confidence: 0.0, evidence: "arabic-ambiguous", unknown: true }
    );
  }

  #[test]
  fn latin_languages_and_cognates() {
    assert_eq!(said("Ich habe heute keine Zeit, aber morgen gerne.", None).code, Some("de"));
    assert_eq!(
      said("El tren sale del andén 12 a las seis y media de la tarde.", None).code,
      Some("es")
    );
    for text in ["La radio", "international", "police"] {
      assert_eq!(
        said(text, None),
        LidResult { code: None, confidence: 0.0, evidence: "latin-ambiguous", unknown: true },
        "{text}"
      );
    }
  }

  #[test]
  fn english_subtitle_cues_below_half_confidence() {
    // whatlang reports English under 0.5 for a cue this short, so `classify_utterance`
    // abstains: a Latin script's language needs whatlang reliable or at least half sure.
    for cue in [
      "And so my fellow Americans\nask not what your country",
      "can do for you, ask what\nyou can do for your country.",
    ] {
      assert_eq!(
        said(cue, None),
        LidResult { code: None, confidence: 0.0, evidence: "latin-ambiguous", unknown: true },
        "{cue}"
      );
      // Translation needs less certainty: a multi-word Latin line that isn't the target's
      // language is still worth translating.
      assert_eq!(should_translate(cue, "es"), Some("en"), "{cue}");
    }
  }

  #[test]
  fn short_latin_cognates_stay_untranslated() {
    // Too little signal to name the language, and two words or fewer is not translated
    // between Latin scripts without a reliable call.
    for text in ["La radio", "international", "police"] {
      assert!(said(text, None).unknown, "{text}");
      assert_eq!(should_translate(text, "es"), None, "{text}");
    }
  }

  #[test]
  fn spanish_cue_to_spanish_target() {
    let text = "El tren sale del andén 12 a las seis y media de la tarde.";
    assert_eq!(should_translate(text, "es"), None);
    assert_eq!(said(text, None).code, Some("es"));
  }

  #[test]
  fn mixed_scripts_go_by_the_dominant_script() {
    assert_eq!(said("こんにちは hello", None).code, Some("ja"));
    assert_eq!(said("hello こんにちは", None).code, Some("ja"));
    // Han does not force Chinese when Latin dominates.
    let r = said("你好 hello world, this is a longer English sentence.", None);
    assert_eq!(r.code, Some("en"));
  }

  #[test]
  fn whatlang_unsupported_languages_are_explicit() {
    assert_eq!(UNSUPPORTED_BY_WHATLANG, &["fil", "ms", "yue", "mt"][..]);
    for code in UNSUPPORTED_BY_WHATLANG {
      assert_eq!(lang(code), None, "{code}");
      assert_eq!(known_code(code), Some(*code), "{code}");
      assert!(codes().all(|x| x.0 != *code), "{code}");
    }
    // They are real Whisper languages, only missing from whatlang.
    assert_eq!(name("mt"), "maltese");
    assert_eq!(name("ms"), "malay");
    // An unknown hint is no context.
    assert_eq!(known_code("und"), None);
  }
}
