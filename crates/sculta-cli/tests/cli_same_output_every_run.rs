//! The same script gives the same bytes in every process. The standard hash maps are seeded per
//! process, so an order taken from one of them shows up only between runs.
use std::io::Write;
use std::process::{Command, Stdio};

const RUNS: usize = 12;

/// Runs `sculta eval --strict --out FILE` on `script`: exit code and the file, if one was written.
fn build(script: &str, name: &str, ext: &str, run: usize) -> (Option<i32>, Option<Vec<u8>>) {
    let path = std::env::temp_dir()
        .join(format!("sculta_same_{name}_{}_{run}.{ext}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut child = Command::new(env!("CARGO_BIN_EXE_sculta"))
        .args(["eval", "--strict", "--out"])
        .arg(&path)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("run sculta");
    let mut stdin = child.stdin.take().expect("piped stdin");
    stdin.write_all(script.as_bytes()).expect("send the script");
    drop(stdin);
    let status = child.wait().expect("sculta exit status");
    let bytes = std::fs::read(&path).ok();
    let _ = std::fs::remove_file(&path);
    (status.code(), bytes)
}

fn assert_same_every_run(script: &str, name: &str) {
    for ext in ["glb", "stl", "obj", "step"] {
        let first = build(script, name, ext, 0);
        assert_eq!(first.0, Some(0), "{name}.{ext} should build");
        assert!(first.1.as_ref().is_some_and(|bytes| !bytes.is_empty()), "{name}.{ext} is missing");
        for run in 1..RUNS {
            let again = build(script, name, ext, run);
            assert_eq!(again.0, first.0, "{name}.{ext}: exit code of run {run}");
            assert!(again.1 == first.1, "{name}.{ext}: run {run} wrote a different file");
        }
    }
}

#[test]
fn imprint_of_a_solid() {
    assert_same_every_run("p = box(1,1,1) | imprint(box(0.5,0.5,0.5))", "imprint_box");
}

#[test]
fn imprint_of_text() {
    assert_same_every_run("p = box(6,2,1) | imprint(text(\"O8B\", size=1))", "imprint_text");
}

#[test]
fn hull_of_points() {
    let points: Vec<String> = (0..24)
        .map(|i| {
            let (turn, z) = (f64::from(i) * 2.4, f64::from(i) / 11.5 - 1.0);
            let r = (1.05 - z * z).sqrt();
            format!("({:.4}, {:.4}, {z:.4})", r * turn.cos(), r * turn.sin())
        })
        .collect();
    assert_same_every_run(&format!("p = hull([{}])", points.join(", ")), "hull");
}

/// Thin plates between an apex and neighbouring rim points. While hulls came out in a different
/// face order each time, strict mode accepted this join in some runs and refused it in others.
#[test]
fn join_of_thin_tilted_plates() {
    assert_same_every_run(TENT, "tent");
}

const TENT: &str = "\
def minus(p, q) = (p[0] - q[0], p[1] - q[1], p[2] - q[2])
def cross(u, v) = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
def along(p, n, s) = (p[0] + n[0] * s, p[1] + n[1] * s, p[2] + n[2] * s)
def slab(a, b, c, n, s) = hull([along(p, n, s) for p in [a, b, c]] + [along(p, n, -s) for p in [a, b, c]])
def thick(a, b, c, n, t) = slab(a, b, c, n, t / 2 / sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2))
def plate(a, b, c) = thick(a, b, c, cross(minus(b, a), minus(c, a)), 0.004)
_p0 = plate((-0.55, 0.20, 1.52), (2.27, 0.50, -0.11), (1.43, 1.54, 0.04))
_p1 = plate((-0.55, 0.20, 1.52), (1.43, 1.54, 0.04), (-0.99, 2.25, 0.04))
_p2 = plate((-0.55, 0.20, 1.52), (-0.99, 2.25, 0.04), (-2.81, -0.27, -0.01))
_p3 = plate((-0.55, 0.20, 1.52), (-2.81, -0.27, -0.01), (-1.02, -1.96, 0.10))
_p4 = plate((-0.55, 0.20, 1.52), (-1.02, -1.96, 0.10), (0.96, -2.13, -0.07))
_p5 = plate((-0.55, 0.20, 1.52), (0.96, -2.13, -0.07), (2.27, 0.50, -0.11))
tent = _p0 | add([_p1, _p2, _p3, _p4, _p5])
";
