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
