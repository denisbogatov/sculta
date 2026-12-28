//! The command line's side of the policy for Booleans computed with a shifted tool.
use serde_json::Value;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const CODE: &str = "SCULTA_BOOLEAN_APPROXIMATE";
const SHIFTED: &str = "p=box(2,2,2)|add(box(1,1,1)|rot(0,0,0.0000001),at=(1.499999,1,1.5))";
const SHIFTED_COMPACT: &str =
    "new p box 2 2 2\nadd p box 1 1 1 rot 0 0 0.0000001 @ 1.499999 1 1.5";
const EXACT: &str = "p=box(2,2,2)|add(box(2,2,2),at=(1,0,0))";

/// Runs `sculta ARGS -` on `script`; the exit code and the JSON object it printed.
fn sculta_json(args: &[&str], script: &str) -> (Option<i32>, Value) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(args)
        .args(["--json", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("run sculta");
    let mut stdin = child.stdin.take().expect("piped stdin");
    stdin.write_all(script.as_bytes()).expect("send the script");
    drop(stdin);
    let out = child.wait_with_output().expect("sculta output");
    let json = serde_json::from_slice(&out.stdout).expect("one JSON object");
    (out.status.code(), json)
}

fn output_path(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("sculta_{name}_{}.stl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    path
}

fn mentions_code(list: &Value) -> bool {
    list.as_array().expect("a list").iter().any(|item| item.to_string().contains(CODE))
}

#[test]
fn strict_refuses_and_writes_nothing() {
    for (dialect, script) in [("pipe", SHIFTED), ("compact", SHIFTED_COMPACT)] {
        let path = output_path(&format!("shifted_{dialect}"));
        let out = path.to_str().expect("UTF-8 path");
        let (code, json) = sculta_json(&["eval", "--dialect", dialect, "--out", out], script);
        assert_eq!(code, Some(3), "{dialect}: {json}");
        assert_eq!(json["ok"], false, "{dialect}");
        assert!(json["error"].as_str().is_some_and(|e| e.contains(CODE)), "{dialect}: {json}");
        assert!(!path.exists(), "{dialect}");
    }
}

#[test]
fn permissive_reports_the_shift() {
    for (dialect, script) in [("pipe", SHIFTED), ("compact", SHIFTED_COMPACT)] {
        let (code, json) = sculta_json(&["eval", "--no-strict", "--dialect", dialect], script);
        assert_eq!(code, Some(0), "{dialect}: {json}");
        assert_eq!(json["boolean_approximate"], true, "{dialect}");
        assert!(mentions_code(&json["warnings"]), "{dialect}: {json}");
    }

    let (code, json) = sculta_json(&["lint", "--no-strict"], SHIFTED);
    assert_eq!(code, Some(0), "{json}");
    assert_eq!((&json["clean"], &json["boolean_approximate"]), (&false.into(), &true.into()));
    assert!(mentions_code(&json["findings"]) && mentions_code(&json["warnings"]), "{json}");
}

#[test]
fn exact_results_carry_no_mark() {
    let (code, json) = sculta_json(&["eval"], EXACT);
    assert_eq!((code, &json["ok"]), (Some(0), &true.into()), "{json}");
    assert_eq!(json["boolean_approximate"], false);
    let volume = json["parts"]["p"]["volume"].as_f64().expect("volume");
    assert!((volume - 12.0).abs() < 1e-9, "{volume}");
}
