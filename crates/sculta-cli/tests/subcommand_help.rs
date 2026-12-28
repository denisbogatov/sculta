//! Help is reachable in three ways, is always harmless, and unknown names are usage errors.
use std::process::{Command, Stdio};

/// Exit code, stdout and stderr of `sculta` with `args` and nothing on stdin.
fn sculta(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("run sculta");
    let text = |bytes| String::from_utf8(bytes).expect("UTF-8 output");
    (out.status.code(), text(out.stdout), text(out.stderr))
}

#[test]
fn the_full_help_is_the_same_however_it_is_asked_for() {
    let full = sculta(&["help"]);
    assert_eq!((full.0, &*full.2), (Some(0), ""));
    assert!(full.1.contains("USAGE:\n  sculta eval "), "{}", full.1);
    for args in [&["--help"][..], &["-h"], &["help", "help"], &["help", "--help"], &[]] {
        assert_eq!(sculta(args), full, "{args:?}");
    }
}

/// `words`, separated by spaces, must print the help of `command`, which must mention `options`.
fn assert_help_of(command: &str, words: &str, options: &[&str]) {
    let args: Vec<&str> = words.split(' ').collect();
    let (code, help, errors) = sculta(&args);
    assert_eq!(code, Some(0), "`{words}` failed: {errors}");
    assert_eq!(errors, "", "`{words}` complains");
    let usage = format!("USAGE:\n  sculta {command} ");
    assert_eq!(help.find(&usage), Some(0), "`{words}` is not about {command}: {help}");
    let missing: Vec<_> = options.iter().filter(|o| !help.contains(**o)).collect();
    assert!(missing.is_empty(), "`{words}` leaves out {missing:?}: {help}");
    // Only `render` takes a camera, and that option has one spelling.
    let cameras = if command == "render" { 1 } else { 0 };
    assert_eq!(help.matches("--camera").count(), cameras, "`{words}`: {help}");
    assert!(!help.contains("--camera-path"), "`{words}`: {help}");
}

#[test]
fn each_command_explains_its_own_options() {
    assert_help_of("version", "version --help", &["--version", "-V"]);
    assert_help_of("spec", "spec --help", &["--topic", "--gbnf"]);
    // Help comes before the file is looked for.
    assert_help_of("inspect", "inspect no-such-model.stl --help", &["--unit", "--no-yup"]);
    assert_help_of("draw", "draw --help", &["--out", "--callouts"]);
    assert_help_of("render", "render --help", &["--camera FILE", "--mode"]);
    assert_help_of("lint", "lint -h", &["--contact-tolerance", "--raw-box"]);
    for words in ["help eval", "eval --help"] {
        assert_help_of("eval", words, &["--no-fs", "--critique"]);
    }
}

#[test]
fn version_flags_print_the_version_even_next_to_help() {
    let version = sculta(&["--version"]);
    assert!(version.1.starts_with("sculta "), "{}", version.1);
    assert_eq!(sculta(&["-V", "--help"]), version);
}

#[test]
fn unknown_commands_and_topics_are_usage_errors() {
    let unknown = "ERR: unknown subcommand 'bogus'. Run `sculta --help`.\n";
    for args in [&["bogus"][..], &["help", "bogus"], &["bogus", "--help"]] {
        assert_eq!(sculta(args), (Some(2), String::new(), unknown.into()), "{args:?}");
    }
    for args in [&["docs"][..], &["help", "docs"]] {
        let (code, stdout, stderr) = sculta(args);
        assert_eq!((code, &*stdout), (Some(2), ""), "{args:?}");
        for part in ["unknown", "sculta spec", "sculta --help"] {
            assert!(stderr.contains(part), "{args:?} lacks {part}: {stderr}");
        }
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
}
