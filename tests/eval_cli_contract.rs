// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The `wavo eval-translation` command line, offline: fixture validation, chrF scoring of a
//! prediction TSV, and the extended metrics, subtitle readability and redacted tag reports.
#![cfg(feature = "cli")]

use std::path::PathBuf;
use std::process::{Command, Output};

const WAVO: &str = env!("CARGO_BIN_EXE_wavo");
/// The RU-EN smoke fixture, relative to the package root.
const FIXTURE: &str = "scripts/translation/eval-v1.tsv";

/// `wavo` with `args`, run from the package root so relative fixture paths resolve.
fn wavo(args: &[&str]) -> Output {
  Command::new(WAVO)
    .current_dir(env!("CARGO_MANIFEST_DIR"))
    .arg("eval-translation")
    .args(args)
    .output()
    .expect("running wavo")
}

fn stdout(out: &Output) -> String {
  String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
  String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Asserts that `out` succeeded, quoting both streams when it did not.
fn assert_ok(out: &Output) {
  assert!(out.status.success(), "wavo failed\nstdout:\n{}\nstderr:\n{}", stdout(out), stderr(out));
}

/// A unique temporary path for `test`, so parallel runs and repeated runs never share a file.
fn temp_path(test: &str, name: &str) -> PathBuf {
  std::env::temp_dir().join(format!("wavo-eval-{}-{test}-{name}", std::process::id()))
}

#[test]
fn validates_default_fixture() {
  let out = wavo(&[]);
  assert_ok(&out);
  assert!(stdout(&out).contains("12 examples valid"), "{}", stdout(&out));
}

#[test]
fn scores_self_chrf_100() {
  let out = wavo(&[FIXTURE]);
  assert_ok(&out);
  let text = stdout(&out);
  assert!(text.contains("ru→en chrF: 100.00"), "{text}");
  assert!(text.contains("en→ru chrF: 100.00"), "{text}");
  assert!(text.contains("combined chrF: 100.00"), "{text}");
}

#[test]
fn metrics_and_smooth_bleu() {
  let out = wavo(&[FIXTURE, "--metrics", "--smooth-bleu"]);
  assert_ok(&out);
  let text = stdout(&out);
  for line in ["chrF:", "chrF++:", "macro chrF:", "BLEU:", "cps p50:"] {
    assert!(text.contains(line), "missing {line:?} in:\n{text}");
  }
}

#[test]
fn srt_readability_reports_cues() {
  let srt = temp_path("srt_readability_reports_cues", "cues.srt");
  let cues = concat!(
    "1\n00:00:01,000 --> 00:00:03,000\nFirst cue.\n\n",
    "2\n00:00:04,000 --> 00:00:06,500\nSecond cue, a bit longer.\n",
  );
  std::fs::write(&srt, cues).unwrap();
  let out = wavo(&["--srt", srt.to_str().unwrap()]);
  let _ = std::fs::remove_file(&srt);
  assert_ok(&out);
  let text = stdout(&out);
  assert!(text.contains("cues: 2"), "{text}");
  assert!(text.contains("cps p50:"), "{text}");
}

#[test]
fn tags_redacts_dialogue_text() {
  const SECRET: &str = "CONFIDENTIAL_MARKER_991";
  let fixture = temp_path("tags_redacts_dialogue_text", "fixture.tsv");
  let predictions = temp_path("tags_redacts_dialogue_text", "predictions.tsv");
  let fixture_tsv = format!(
    "id\tru\ten\nempty\t{SECRET} позвони в 12:30\tCall me at 12:30.\n\
     number\tПозвони в 12:30\tCall me at 12:30.\n"
  );
  let predictions_tsv =
    format!("id\tru\ten\nempty\tчто-то {SECRET}\t\nnumber\tПозвони мне\tCall me.\n");
  std::fs::write(&fixture, fixture_tsv).unwrap();
  std::fs::write(&predictions, predictions_tsv).unwrap();
  let out =
    wavo(&[predictions.to_str().unwrap(), "--fixture", fixture.to_str().unwrap(), "--tags"]);
  let _ = std::fs::remove_file(&fixture);
  let _ = std::fs::remove_file(&predictions);
  assert_ok(&out);
  let text = stdout(&out);
  assert!(text.contains("EmptyOutput"), "{text}");
  assert!(text.contains("DroppedNumber"), "{text}");
  assert!(!text.contains(SECRET), "stdout leaked dialogue text:\n{text}");
  assert!(!stderr(&out).contains(SECRET), "stderr leaked dialogue text:\n{}", stderr(&out));
}

#[test]
fn rejects_unknown_flag() {
  let out = wavo(&["--bogus"]);
  assert!(!out.status.success(), "wavo accepted --bogus:\n{}", stdout(&out));
  assert!(stderr(&out).contains("unknown option"), "{}", stderr(&out));
}
