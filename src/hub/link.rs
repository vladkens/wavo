// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Links to Hugging Face model repositories and their GGUF files, and the names they give.

/// A repository on the Hub, a revision of it and a file in it, from a link or a name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Link {
  /// `<owner>/<name>`.
  pub(super) repo: String,
  /// A branch, tag or commit; `None` for the default branch.
  pub(super) rev: Option<String>,
  /// The path of a `.gguf` file in the repository.
  pub(super) file: Option<String>,
}

/// The repository, revision and file a link or name gives: `https://huggingface.co/<owner>/<repo>`
/// (also `hf.co`, without the scheme, with `www.`), with `/tree/<rev>`, or `/blob/<rev>/<file>` or
/// `/resolve/<rev>/<file>` of a `.gguf` file; or `<owner>/<repo>` and `<owner>/<repo>/<file>`.
/// `None` for anything else: datasets and spaces, a file that isn't a `.gguf`, and
/// `<dir>/<file>.gguf`, which is a path.
pub(super) fn parse(s: &str) -> Option<Link> {
  let url = s.split(['?', '#']).next()?;
  let rest = ["https://", "http://", ""].iter().find_map(|scheme| url.strip_prefix(scheme))?;
  let site = ["www.huggingface.co/", "huggingface.co/", "hf.co/"];
  let (link, rest) = match site.iter().find_map(|host| rest.strip_prefix(host)) {
    Some(path) => (true, path),
    None if rest.len() < url.len() => return None, // another site
    None => (false, url),
  };
  let parts: Vec<&str> = rest.trim_end_matches('/').split('/').collect();
  let [owner, name, ref more @ ..] = parts[..] else { return None };
  if !segment(owner) || !segment(name) || ["datasets", "spaces"].contains(&owner) {
    return None;
  }

  let repo = format!("{owner}/{name}");
  let (rev, file) = match *more {
    [] if !link && name.to_ascii_lowercase().ends_with(".gguf") => return None,
    [] => (None, None),
    ["tree", rev] if link => (Some(decode(rev)?), None),
    ["blob" | "resolve", rev, ref file @ ..] if link => (Some(decode(rev)?), Some(path(file)?)),
    ref file if !link => (None, Some(path(file)?)),
    _ => return None,
  };
  Some(Link { repo, rev: rev.filter(|r| !r.is_empty()), file })
}

/// An owner or repository name as the Hub allows them: letters, digits, `-`, `_` and `.`, neither
/// `--` nor `..` inside, and no `-` or `.` at either end.
pub(super) fn segment(s: &str) -> bool {
  let allowed = |b: u8| b.is_ascii_alphanumeric() || b"-_.".contains(&b);
  (1..=96).contains(&s.len())
    && s.bytes().all(allowed)
    && !s.contains("--")
    && !s.contains("..")
    && !s.starts_with(['-', '.'])
    && !s.ends_with(['-', '.'])
}

/// A file's path in a repository from its link's segments, percent-decoded: a `.gguf` file, no
/// segment empty, `.` or `..`, no backslash, colon or control character, so that it stays inside
/// the snapshot it is joined onto (`C:` is a drive on Windows).
fn path(segments: &[&str]) -> Option<String> {
  let segments: Vec<String> = segments.iter().map(|s| decode(s)).collect::<Option<_>>()?;
  let fine = |s: &String| {
    !matches!(s.as_str(), "" | "." | "..")
      && !s.contains(['\\', '/', ':'])
      && !s.chars().any(char::is_control)
  };
  let file = segments.join("/");
  (segments.iter().all(fine) && file.to_ascii_lowercase().ends_with(".gguf")).then_some(file)
}

/// `s` with its `%XX` escapes decoded.
fn decode(s: &str) -> Option<String> {
  let (mut out, mut bytes) = (Vec::new(), s.bytes());
  while let Some(b) = bytes.next() {
    out.push(match b {
      b'%' => {
        let hex = [bytes.next()?, bytes.next()?];
        u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?
      }
      b => b,
    });
  }
  String::from_utf8(out).ok()
}

/// `s` for a URL's path: every byte but letters, digits, `-._~` and `/` as `%XX`.
pub(super) fn encode(s: &str) -> String {
  let plain = |b: u8| b.is_ascii_alphanumeric() || b"-._~/".contains(&b);
  s.bytes().map(|b| if plain(b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  fn link(repo: &str, rev: Option<&str>, file: Option<&str>) -> Option<Link> {
    let (rev, file) = (rev.map(String::from), file.map(String::from));
    Some(Link { repo: repo.into(), rev, file })
  }

  #[test]
  fn every_form() {
    let repo = "alesha-pro/GigaAM-Dev-GGUF";
    let page = link(repo, None, None);
    assert_eq!(parse("https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF"), page);
    assert_eq!(parse("https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF/"), page);
    assert_eq!(parse("huggingface.co/alesha-pro/GigaAM-Dev-GGUF?not-for-wavo=1"), page);
    assert_eq!(parse("https://hf.co/alesha-pro/GigaAM-Dev-GGUF"), page);
    assert_eq!(parse("http://www.huggingface.co/alesha-pro/GigaAM-Dev-GGUF#files"), page);
    assert_eq!(parse("alesha-pro/GigaAM-Dev-GGUF"), page);
    let main = link(repo, Some("main"), None);
    assert_eq!(parse("https://huggingface.co/alesha-pro/GigaAM-Dev-GGUF/tree/main"), main);
    let file = "GigaAM-Dev-Q8_0.gguf";
    let blob = format!("https://huggingface.co/{repo}/blob/main/{file}");
    assert_eq!(parse(&blob), link(repo, Some("main"), Some(file)));
    let resolve = format!("https://huggingface.co/{repo}/resolve/102584f/{file}?download=true");
    assert_eq!(parse(&resolve), link(repo, Some("102584f"), Some(file)));
    assert_eq!(parse(&format!("{repo}/{file}")), link(repo, None, Some(file)));
    let nested = format!("https://hf.co/{repo}/blob/refs%2Fpr%2F1/q8/a%20b.GGUF");
    assert_eq!(parse(&nested), link(repo, Some("refs/pr/1"), Some("q8/a b.GGUF")));
    assert_eq!(parse(&format!("{repo}/q8/{file}")), link(repo, None, Some(&format!("q8/{file}"))));
  }

  #[test]
  fn not_a_model_link() {
    for s in [
      "parakeet-v3",
      "dir/m.gguf",
      "./a/b.gguf",
      "/abs/a/b.gguf",
      "~/a/b/c.gguf",
      r"C:\models\x.gguf",
      "a/b/README.md",
      "a/b/../c.gguf",
      "a/b//c.gguf",
      "a--b/c",
      "a/b./c.gguf",
      "https://huggingface.co/datasets/a/b",
      "https://huggingface.co/spaces/a/b",
      "https://huggingface.co/a",
      "https://huggingface.co/a/b/blob/main/README.md",
      "https://huggingface.co/a/b/tree/main/extra",
      "https://huggingface.co/a/b/discussions",
      "https://github.com/a/b",
      "https://huggingface.co/a/b/blob/main/x%2F..%2Fy.gguf",
      "https://huggingface.co/a/b/blob/main/%zz.gguf",
      "https://huggingface.co/a/b/blob/main/C:/Users/x/a.gguf",
      "https://huggingface.co/a/b/blob/main/C%3A%5Cx.gguf",
      "https://huggingface.co/a/b/blob/main/%2Fetc%2Fa.gguf",
      "https://huggingface.co/a/b/blob/main/q8%5C..%5Ca.gguf",
      "a/b/C:/x.gguf",
      "a/b/x.gguf:stream.gguf",
    ] {
      assert_eq!(parse(s), None, "{s}");
    }
  }

  #[test]
  fn encodes_paths() {
    assert_eq!(encode("q8/a b#?.gguf"), "q8/a%20b%23%3F.gguf");
    assert_eq!(encode("refs/pr/1"), "refs/pr/1");
    assert_eq!(decode(&encode("ü %/x")).unwrap(), "ü %/x");
  }
}
