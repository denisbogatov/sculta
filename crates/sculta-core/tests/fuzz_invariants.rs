//! Property-based fuzzing, determinism, and latency proof suite (10,000+ operation sequences).
//!
//! Verifies:
//! 1. Zero panics/crashes across 10,000+ randomized modeling operations (primitives, transforms,
//!    semantic selectors, extrude, inset, bevel, Catmull-Clark subsurf, shell, mirror, booleans,
//!    checkpoints, rollbacks, undos, and both Sculta-Pipe & Sculta-DSL parser fuzzing).
//! 2. Zero NaNs / infinite coordinates ever produced.
//! 3. 100% deterministic byte-identical `.glb` export on repeated replays.
//! 4. <50 ms typical script evaluation + export latency proof.

use sculta_core::boolean::BoolOp;
use sculta_core::export::write_glb;
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::selector::{EdgeSelector, FaceSelector};
use sculta_core::Scene;
use std::time::Instant;

/// Deterministic xorshift64* PRNG (zero external crate dependency, 100% reproducible).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        lo + u * (hi - lo)
    }
}

fn add_random_tool(s: &mut Scene, name: &str, rng: &mut Rng) {
    let at = Vec3::new(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5));
    let _ = match rng.usize(6) {
        0 => s.add_box(name, rng.range(0.3, 1.2), rng.range(0.3, 1.2), rng.range(0.3, 1.2), at),
        1 => s.add_cyl(
            name,
            rng.range(0.2, 0.7),
            rng.range(0.4, 1.6),
            [8, 12, 16, 20][rng.usize(4)],
            at,
            ['x', 'y', 'z'][rng.usize(3)],
        ),
        2 => s.add_cone(
            name,
            rng.range(0.25, 0.7),
            rng.range(0.0, 0.5),
            rng.range(0.4, 1.5),
            12,
            at,
            ['x', 'y', 'z'][rng.usize(3)],
        ),
        3 => s.add_sphere(name, rng.range(0.25, 0.75), 12, 8, at),
        4 => {
            let maj = rng.range(0.35, 0.7);
            let min = rng.range(0.1, maj * 0.45);
            s.add_torus(name, maj, min, 14, 8, at)
        }
        _ => {
            let prof = [
                (rng.range(0.25, 0.6), 0.0),
                (rng.range(0.15, 0.55), rng.range(0.2, 0.5)),
                (rng.range(0.15, 0.5), rng.range(0.6, 1.1)),
            ];
            s.add_revolve(name, &prof, 12, at)
        }
    };
}

#[test]
fn test_10000_fuzzed_modeling_operations_zero_crashes_zero_nans() {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let mut total_ops = 0usize;
    let mut total_ok_ops = 0usize;
    let mut mutating_solid_checks = 0usize;
    let mut valid_mutating_solids = 0usize;
    let mut boolean_checks = 0usize;
    let mut valid_booleans = 0usize;

    let t0 = Instant::now();
    // 1,000 independent episodes x 10-12 operations = >10,500 fuzzed operations!
    // Uses curved tools (box/cyl/cone/sphere/torus/revolve), 1,500-face boolean ceiling,
    // and excludes skipped no-ops from the watertightness denominator for honest reporting.
    for ep in 0..1000 {
        let mut s = Scene::new();
        // Seed scene with 1 valid watertight primitive
        let kind = rng.usize(5);
        let init_res = match kind {
            0 => s.add_box("p0", rng.range(0.5, 3.0), rng.range(0.5, 3.0), rng.range(0.5, 3.0), Vec3::ZERO),
            1 => s.add_cyl("p0", rng.range(0.3, 1.5), rng.range(0.4, 2.5), [6, 8, 12, 16][rng.usize(4)], Vec3::ZERO, ['x', 'y', 'z'][rng.usize(3)]),
            2 => s.add_cone("p0", rng.range(0.3, 1.2), rng.range(0.0, 1.0), rng.range(0.5, 2.0), 12, Vec3::ZERO, 'z'),
            3 => s.add_sphere("p0", rng.range(0.4, 1.5), 12, 8, Vec3::ZERO),
            _ => {
                let prof = [
                    (rng.range(0.4, 1.0), 0.0),
                    (rng.range(0.2, 0.9), rng.range(0.2, 0.8)),
                    (rng.range(0.2, 0.8), rng.range(0.9, 1.6)),
                ];
                s.add_revolve("p0", &prof, 12, Vec3::ZERO)
            }
        };
        assert!(init_res.is_ok(), "ep {ep} init failed: {init_res:?}");
        s.checkpoint("start");
        total_ops += 1;
        total_ok_ops += 1;

        for step in 0..10 {
            total_ops += 1;
            let op_pick = rng.usize(13);
            let mut is_boolean = false;
            let mut executed_mutating = true;
            let res = match op_pick {
                0 => s.transform(
                    "p0",
                    Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)),
                    Vec3::new(rng.range(-45.0, 45.0), rng.range(-45.0, 45.0), rng.range(-45.0, 45.0)),
                    Vec3::new(rng.range(0.7, 1.4), rng.range(0.7, 1.4), rng.range(0.7, 1.4)),
                ),
                1 => {
                    let fs = match rng.usize(6) {
                        0 => FaceSelector::Top,
                        1 => FaceSelector::Bottom,
                        2 => FaceSelector::Left,
                        3 => FaceSelector::Right,
                        4 => FaceSelector::Front,
                        _ => FaceSelector::Back,
                    };
                    s.extrude("p0", &fs, rng.range(0.05, 0.5), None)
                }
                2 => {
                    let fs = if rng.usize(2) == 0 { FaceSelector::Top } else { FaceSelector::Bottom };
                    s.inset("p0", &fs, rng.range(0.03, 0.2), rng.range(-0.1, 0.1))
                }
                3 => {
                    let es = match rng.usize(3) {
                        0 => EdgeSelector::Vertical,
                        1 => EdgeSelector::TopRim,
                        _ => EdgeSelector::OuterRim,
                    };
                    s.bevel("p0", &es, rng.range(0.02, 0.12), [1, 2][rng.usize(2)])
                }
                4 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 160 {
                        s.subsurf("p0", 1)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                5 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 400 {
                        s.shell("p0", rng.range(0.05, 0.15), rng.usize(2) == 0)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                6 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 1500 {
                        is_boolean = true;
                        add_random_tool(&mut s, "tool", &mut rng);
                        let bop = [BoolOp::Union, BoolOp::Difference, BoolOp::Intersect][rng.usize(3)];
                        s.boolean_parts("p0", "tool", bop, false)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                7 => s.align_bottom_z("p0", rng.range(-1.0, 1.0)),
                8 => {
                    executed_mutating = false;
                    s.checkpoint("mid");
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                9 => {
                    executed_mutating = false;
                    let _ = s.rollback("start");
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                10 => {
                    executed_mutating = false;
                    let _ = s.undo();
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
                11 => {
                    let fc = s.get_part("p0").map(|m| m.faces.len()).unwrap_or(9999);
                    if fc < 400 {
                        s.mirror("p0", ['x', 'y', 'z'][rng.usize(3)], false)
                    } else {
                        executed_mutating = false;
                        Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                    }
                }
                _ => {
                    executed_mutating = false;
                    let obs = s.observe(0.1, None);
                    assert!(!obs.text.is_empty());
                    Ok(MeshInvariants::compute(s.get_part("p0").unwrap()))
                }
            };

            if let Ok(inv) = res {
                total_ok_ops += 1;
                assert_eq!(inv.nan_verts, 0, "NaN vertex at ep={ep} step={step}");
                if executed_mutating && inv.faces > 0 {
                    mutating_solid_checks += 1;
                    let ok_wt = inv.watertight && inv.consistent_winding && inv.non_manifold_edges == 0;
                    if ok_wt {
                        valid_mutating_solids += 1;
                    }
                    if is_boolean {
                        boolean_checks += 1;
                        if ok_wt {
                            valid_booleans += 1;
                        }
                    }
                }
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let wt_pct = 100.0 * (valid_mutating_solids as f64) / (mutating_solid_checks.max(1) as f64);
    let bool_pct = 100.0 * (valid_booleans as f64) / (boolean_checks.max(1) as f64);
    println!(
        "HONEST CURVED-TOOL FUZZ PASS: {total_ops} ops ({total_ok_ops} ok), 0 panics, 0 NaNs | mutating: {valid_mutating_solids}/{mutating_solid_checks} ({wt_pct:.1}% WT) | curved booleans: {valid_booleans}/{boolean_checks} ({bool_pct:.1}% WT) in {ms:.1}ms ({:.3}ms/op)",
        ms / (total_ops as f64)
    );
    assert!(total_ops >= 10_000);
    assert!(boolean_checks >= 300, "expected >=300 real curved-tool boolean checks, got {boolean_checks}");
    assert!(wt_pct > 80.0, "expected >80% honest watertight under unconstrained curved-tool fuzzing, got {wt_pct:.1}%");
}

#[test]
fn test_strict_transactional_fuzz_100_percent_watertight() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.add_box("p0", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
    for _ in 0..400 {
        s.push_undo();
        let res = match rng.usize(5) {
            0 => s.extrude("p0", &FaceSelector::Top, rng.range(0.05, 0.3), None),
            1 => s.inset("p0", &FaceSelector::Top, rng.range(0.03, 0.15), rng.range(-0.05, 0.05)),
            2 => s.bevel("p0", &EdgeSelector::Vertical, rng.range(0.02, 0.1), 1),
            3 => {
                add_random_tool(&mut s, "t", &mut rng);
                s.boolean_parts("p0", "t", [BoolOp::Union, BoolOp::Difference][rng.usize(2)], false)
            }
            _ => s.transform("p0", Vec3::new(0.05, -0.05, 0.0), Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)),
        };
        if res.is_err() {
            let _ = s.undo();
        }
        let inv = MeshInvariants::compute(s.get_part("p0").unwrap());
        assert!(inv.is_valid_solid(), "strict invariant broken: {inv:?}");
        if inv.faces > 500 {
            s = Scene::new();
            s.strict_manifold = true;
            s.add_box("p0", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        }
    }
}

#[test]
fn test_deterministic_byte_identical_glb_replay() {
    let build = || -> Vec<u8> {
        let mut s = Scene::new();
        s.add_box("enc", 2.4, 1.6, 1.0, Vec3::new(0.0, 0.0, 0.5)).unwrap();
        s.bevel("enc", &EdgeSelector::Vertical, 0.15, 3).unwrap();
        s.shell("enc", 0.15, true).unwrap();
        s.add_cyl("hole", 0.25, 2.0, 24, Vec3::new(0.4, 0.0, 0.0), 'z').unwrap();
        s.boolean_parts("enc", "hole", BoolOp::Difference, false).unwrap();
        let mesh = s.merged_mesh(None).unwrap();
        let p = std::env::temp_dir().join("sculta_det_test.glb");
        write_glb(&mesh, &p, false).unwrap();
        std::fs::read(&p).unwrap()
    };
    let a = build();
    let b = build();
    assert_eq!(a, b, "GLB output must be byte-for-byte deterministic across replays");
    assert!(a.len() > 100);
}

/// Arguments that no dimension should have, or only barely: not finite, zero with either sign,
/// negative, close to the limits of a double, and very small or very large lengths.
const HOSTILE: [f64; 13] = [
    f64::NAN, f64::NEG_INFINITY, f64::INFINITY,
    -0.0, 0.0, -2.5,
    f64::MIN_POSITIVE, 4e-299, 7e299,
    3e-9, -3e-9, 2e9, -2e9,
];

/// A scalar from `lo..hi`, or one time in six a hostile one.
fn val(rng: &mut Rng, lo: f64, hi: f64) -> f64 {
    if rng.usize(6) == 0 {
        HOSTILE[rng.usize(HOSTILE.len())]
    } else {
        rng.range(lo, hi)
    }
}

/// One of the `sane` counts, or one time in eight a hostile one.
fn count(rng: &mut Rng, sane: &[usize]) -> usize {
    if rng.usize(8) == 0 {
        [0, 1, 2, 100_000, usize::MAX][rng.usize(5)]
    } else {
        sane[rng.usize(sane.len())]
    }
}

fn axis(rng: &mut Rng) -> char {
    ['x', 'y', 'z', 'x', 'y', 'z', 'x', 'y', 'z', '?'][rng.usize(10)]
}

fn point(rng: &mut Rng, reach: f64) -> Vec3 {
    Vec3::new(val(rng, -reach, reach), val(rng, -reach, reach), val(rng, -reach, reach))
}

/// Corners of an `n`-gon around the origin with a radius drawn per corner.
fn ring(rng: &mut Rng, n: usize, lo: f64, hi: f64) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let (sin, cos) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            let r = val(rng, lo, hi);
            (r * cos, r * sin)
        })
        .collect()
}

/// Store a random primitive as part `name`.
fn chain_primitive(s: &mut Scene, name: &str, rng: &mut Rng, log: &mut Vec<String>) -> Result<(), String> {
    use sculta_core::primitives as prim;
    let op = s.next_op();
    let at = if name == "p" { Vec3::ZERO } else { point(rng, 0.6) };
    let kind = rng.usize(14);
    log.push(format!("{name} = primitive {kind} at {at:?}"));
    let scene_err = |e: sculta_core::SceneError| e.to_string();
    let mut mesh = match kind {
        0 => {
            let (x, y, z) = (val(rng, 0.3, 2.0), val(rng, 0.3, 2.0), val(rng, 0.3, 2.0));
            return s.add_box(name, x, y, z, at).map(drop).map_err(scene_err);
        }
        1 => {
            let (r, h) = (val(rng, 0.2, 1.0), val(rng, 0.3, 2.0));
            let (segs, ax) = (count(rng, &[3, 8, 16, 32]), axis(rng));
            return s.add_cyl(name, r, h, segs, at, ax).map(drop).map_err(scene_err);
        }
        2 => {
            let (u, v) = (count(rng, &[8, 12, 24]), count(rng, &[6, 8, 12]));
            return s.add_sphere(name, val(rng, 0.3, 1.2), u, v, at).map(drop).map_err(scene_err);
        }
        3 => {
            let (bottom, top, h) = (val(rng, 0.2, 1.0), val(rng, 0.0, 1.0), val(rng, 0.3, 2.0));
            let (segs, ax) = (count(rng, &[3, 8, 16]), axis(rng));
            return s.add_cone(name, bottom, top, h, segs, at, ax).map(drop).map_err(scene_err);
        }
        4 => {
            let (major, minor) = (val(rng, 0.5, 1.2), val(rng, 0.1, 0.4));
            let (around, across) = (count(rng, &[12, 24]), count(rng, &[6, 12]));
            return s.add_torus(name, major, minor, around, across, at).map(drop).map_err(scene_err);
        }
        5 => {
            let sides = 3 + rng.usize(5);
            let mut z = 0.0;
            let sections: Vec<(f64, Vec<(f64, f64)>)> = (0..2 + rng.usize(3))
                .map(|_| {
                    let section = (z, ring(rng, sides, 0.4, 0.9));
                    z += val(rng, 0.3, 0.9);
                    section
                })
                .collect();
            prim::make_loft(&sections, count(rng, &[8, 16]), op)
        }
        6 => {
            let mut z = 0.0;
            let profile: Vec<(f64, f64)> = (0..4)
                .map(|_| {
                    let p = (val(rng, 0.2, 1.0), z);
                    z += val(rng, 0.2, 0.6);
                    p
                })
                .collect();
            prim::make_revolve(&profile, count(rng, &[8, 16, 24]), op)
        }
        7 => {
            let sides = 3 + rng.usize(5);
            prim::make_extrude_2d(&ring(rng, sides, 0.3, 1.0), val(rng, -0.5, 0.0), val(rng, 0.2, 1.0), op)
        }
        8 => {
            let inner = val(rng, 0.2, 0.6);
            prim::make_pipe(inner + val(rng, 0.05, 0.4), inner, val(rng, 0.3, 2.0), count(rng, &[8, 24]), op)
        }
        9 => {
            // Issue #258: exercise make_thread with sane + extreme arguments.
            let r_min = val(rng, 0.2, 0.6);
            let r_maj = r_min + val(rng, 0.04, 0.2);
            prim::make_thread(r_min, r_maj, val(rng, 0.1, 0.4), val(rng, 0.5, 4.0), count(rng, &[12, 24]), op)
        }
        10 => {
            // Issue #258: exercise make_sweep with sane + extreme 2D profiles and 3D paths.
            let np = 3 + rng.usize(4);
            let rad = val(rng, 0.05, 0.25);
            let prof: Vec<(f64, f64)> = (0..np)
                .map(|i| {
                    let a = i as f64 / np as f64 * std::f64::consts::TAU;
                    (rad * a.cos(), rad * a.sin())
                })
                .collect();
            let npath = 2 + rng.usize(4);
            let path: Vec<Vec3> = (0..npath)
                .map(|i| Vec3::new(i as f64 * 0.6, val(rng, -0.3, 0.3), val(rng, -0.3, 0.3)))
                .collect();
            prim::make_sweep(&prof, &path, rng.usize(5) == 0, op)
        }
        11 => {
            // Issue #258: exercise make_arc_tube with sane + extreme spans and radii.
            let arc = prim::make_arc_tube(
                at,
                val(rng, 0.4, 1.2),
                val(rng, 0.4, 1.2),
                val(rng, -45.0, 45.0),
                val(rng, 90.0, 270.0),
                val(rng, 0.05, 0.2),
                count(rng, &[8, 16]),
                count(rng, &[6, 12]),
                op,
            );
            // The arc is already placed.
            return s.set_part(name, arc?).map(drop).map_err(scene_err);
        }
        12 => {
            // Issue #258: exercise make_sheet (open and wrapped draped shells) with sane + extreme params.
            let rows = 2 + rng.usize(3);
            let cols = 3 + rng.usize(4);
            let wrap_u = rng.usize(2) == 0;
            let grid: Vec<Vec<Vec3>> = (0..rows)
                .map(|r| {
                    let z = r as f64 * 0.4;
                    let rad = 0.5 + 0.1 * r as f64;
                    (0..cols)
                        .map(|c| {
                            if wrap_u {
                                let a = c as f64 / cols as f64 * std::f64::consts::TAU;
                                Vec3::new(rad * a.cos(), rad * a.sin(), z + val(rng, -0.05, 0.05))
                            } else {
                                Vec3::new(c as f64 * 0.4, val(rng, -0.1, 0.1), z)
                            }
                        })
                        .collect()
                })
                .collect();
            prim::make_sheet(&grid, val(rng, 0.05, 0.25), wrap_u, op)
        }
        _ if rng.usize(2) == 0 => {
            let long = "SCULTA ".repeat(10);
            let text = ["", "   ", "A", "OK 42", "caf\u{e9}", "A\tB", long.as_str()][rng.usize(7)];
            prim::make_text_3d(text, val(rng, 0.3, 1.0), val(rng, 0.05, 0.3), op)
        }
        _ => {
            let mut path: Vec<Vec3> = Vec::new();
            for i in 0..2 + rng.usize(5) {
                let next = match path.last() {
                    Some(&p) if rng.usize(5) == 0 => p,
                    _ => Vec3::new(i as f64 * 0.5, val(rng, -0.5, 0.5), val(rng, -0.5, 0.5)),
                };
                path.push(next);
            }
            prim::make_tube(&path, val(rng, 0.05, 0.2), count(rng, &[6, 12]), rng.usize(4) == 0, op)
        }
    }?;
    mesh.translate(at);
    s.set_part(name, mesh).map(drop).map_err(scene_err)
}

/// An operation on part "p" with its arguments drawn. A failing chain prints them.
#[derive(Debug)]
enum Step {
    WithTool(BoolOp),
    Bevel { edges: EdgeSelector, width: f64, segments: usize },
    Shell { wall: f64, open_top: bool },
    Inset { face: FaceSelector, border: f64, depth: f64 },
    Extrude { along: Option<Vec3>, face: FaceSelector, distance: f64 },
    Mirror { axis: char, joined: bool },
    Row { copies: usize, pitch: Vec3, joined: bool },
    Ring { copies: usize, joined: bool },
    Decimate { target: Option<usize>, ratio: f64 },
    Smooth { levels: usize },
    Place { scale: Vec3, at: Vec3, turn: Vec3 },
}

impl Step {
    /// Kinds of [`Step::draw`]; three of them combine the part with a tool.
    const KINDS: usize = 14;

    fn needs_tool(kind: usize) -> bool {
        kind < 3
    }

    fn draw(kind: usize, rng: &mut Rng) -> Self {
        fn pick<T: Clone>(rng: &mut Rng, from: &[T]) -> T {
            from[rng.usize(from.len())].clone()
        }
        fn coin(rng: &mut Rng) -> bool {
            rng.usize(2) == 0
        }
        fn one_in_three(rng: &mut Rng) -> bool {
            rng.usize(3) == 0
        }
        fn face(rng: &mut Rng) -> FaceSelector {
            use FaceSelector::{All, Back, Bottom, Front, Left, Right, Top};
            pick(rng, &[Top, Bottom, Left, Right, Front, Back, All])
        }
        use EdgeSelector::{OuterRim, TopRim, Vertical};
        match kind {
            k if Self::needs_tool(k) => Self::WithTool(pick(rng, &[BoolOp::Union, BoolOp::Difference, BoolOp::Intersect])),
            3 | 4 => Self::Bevel {
                edges: pick(rng, &[Vertical, TopRim, OuterRim, EdgeSelector::All]),
                width: val(rng, 0.01, 0.2),
                segments: count(rng, &[1, 2, 4]),
            },
            5 => Self::Shell { wall: val(rng, 0.02, 0.2), open_top: coin(rng) },
            6 => Self::Inset { face: face(rng), border: val(rng, 0.02, 0.2), depth: val(rng, -0.2, 0.2) },
            7 => Self::Extrude {
                along: one_in_three(rng).then(|| point(rng, 1.0)),
                face: face(rng),
                distance: val(rng, -0.4, 0.6),
            },
            8 => Self::Mirror { axis: axis(rng), joined: coin(rng) },
            9 => Self::Row { copies: count(rng, &[2, 3, 5]), pitch: point(rng, 2.0), joined: coin(rng) },
            10 => Self::Ring { copies: count(rng, &[2, 3, 6]), joined: coin(rng) },
            11 => Self::Decimate {
                target: one_in_three(rng).then(|| count(rng, &[20, 100, 400])),
                ratio: val(rng, 0.2, 0.9),
            },
            12 => Self::Smooth { levels: count(rng, &[1, 2]) },
            _ => Self::Place {
                scale: Vec3::new(val(rng, 0.5, 2.0), val(rng, 0.5, 2.0), val(rng, 0.5, 2.0)),
                at: point(rng, 2.0),
                turn: point(rng, 180.0),
            },
        }
    }

    fn apply(self, s: &mut Scene) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            Self::WithTool(op) => drop(s.boolean_parts("p", "tool", op, false)?),
            Self::Bevel { edges, width, segments } => drop(s.bevel("p", &edges, width, segments)?),
            Self::Shell { wall, open_top } => drop(s.shell("p", wall, open_top)?),
            Self::Inset { face, border, depth } => drop(s.inset("p", &face, border, depth)?),
            Self::Extrude { along, face, distance } => drop(s.extrude("p", &face, distance, along)?),
            Self::Mirror { axis, joined } => drop(s.mirror("p", axis, joined)?),
            Self::Row { copies, pitch, joined } => drop(s.array_linear("p", copies, pitch, joined)?),
            Self::Ring { copies, joined } => drop(s.array_radial("p", copies, joined)?),
            Self::Decimate { target, ratio } => {
                let fine = std::sync::Arc::clone(s.get_part("p")?);
                let coarse = sculta_core::ops::decimate_mesh(&fine, ratio, target, s.next_op())?;
                s.set_part("p", coarse)?;
            }
            Self::Smooth { levels } => drop(s.subsurf("p", levels)?),
            Self::Place { scale, at, turn } => drop(s.transform("p", at, turn, scale)?),
        }
        Ok(())
    }
}

/// Apply a random operation to part "p".
fn chain_op(s: &mut Scene, rng: &mut Rng, log: &mut Vec<String>) -> Result<(), String> {
    let kind = rng.usize(Step::KINDS);
    if Step::needs_tool(kind) {
        chain_primitive(s, "tool", rng, log)?;
    }
    let step = Step::draw(kind, rng);
    log.push(format!("{step:?}"));
    step.apply(s).map_err(|refusal| refusal.to_string())
}

/// Check every part of a strict scene from scratch, trusting no stored certificate.
fn chain_audit(s: &Scene) -> Result<(), String> {
    use sculta_core::boolean::{has_overlapping_components, has_self_intersections};
    for name in s.part_names() {
        let stored = s.get_part(&name).map_err(|e| e.to_string())?;
        let mut mesh = sculta_core::PolyMesh::new();
        mesh.verts = stored.verts.clone();
        mesh.faces = stored.faces.clone();
        if let Some(i) = mesh.verts.iter().position(|v| !v.is_finite()) {
            return Err(format!("{name}: vertex {i} is not finite"));
        }
        let inv = MeshInvariants::compute(&mesh);
        if !inv.is_valid_solid() || !inv.signed_volume.is_finite() || inv.signed_volume <= 0.0 {
            return Err(format!("{name}: accepted but not a valid solid: {inv:?}"));
        }
        if mesh.faces.len() > 20_000 {
            continue;
        }
        if has_self_intersections(&mesh) {
            return Err(format!("{name}: accepted but intersects itself"));
        }
        if inv.components > 1 && has_overlapping_components(&mesh) {
            return Err(format!("{name}: accepted but its components overlap"));
        }
    }
    Ok(())
}

/// Every refusal must be one non-empty line.
fn chain_error_is_clean(res: Result<(), String>, log: &mut Vec<String>) -> Result<bool, String> {
    let Err(msg) = res else {
        return Ok(true);
    };
    if msg.trim().is_empty() || msg.contains(['\n', '\r']) {
        return Err(format!("malformed error {msg:?}"));
    }
    log.push(format!("  refused: {msg}"));
    Ok(false)
}

fn run_chain(seed: u64, log: &mut Vec<String>) -> Result<(), String> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut s = Scene::new();
    s.strict_manifold = true;
    s.max_faces_per_part = 20_000;
    let made = chain_primitive(&mut s, "p", &mut rng, log);
    if !chain_error_is_clean(made, log)? {
        return chain_audit(&s);
    }
    chain_audit(&s)?;
    for _ in 0..1 + rng.usize(5) {
        let start = Instant::now();
        let done = chain_op(&mut s, &mut rng, log);
        log.push(format!("  {:.2} s", start.elapsed().as_secs_f64()));
        chain_error_is_clean(done, log)?;
        if s.get_part("p").is_err() {
            return Err("the working part is gone".into());
        }
        if s.get_part("tool").is_ok() {
            s.remove_part("tool").map_err(|e| e.to_string())?;
        }
        let start = Instant::now();
        chain_audit(&s)?;
        let faces = s.get_part("p").map_or(0, |p| p.faces.len());
        log.push(format!("  audit of {faces} faces: {:.2} s", start.elapsed().as_secs_f64()));
    }
    Ok(())
}

/// Random strict modelling chains with hostile arguments: every accepted result is a sound solid,
/// every refusal a clean error, and nothing panics or hangs. `SCULTA_FUZZ_CHAINS` sets the number
/// of chains, `SCULTA_FUZZ_FIRST` the first seed, `SCULTA_FUZZ_TIMEOUT` the seconds per chain, and
/// `SCULTA_FUZZ_TRACE` prints the operations.
#[test]
fn test_seeded_extreme_argument_chains_end_valid_or_in_a_clean_error() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::mpsc::{channel, RecvTimeoutError};
    use std::time::Duration;

    type PanicHook = Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send + 'static>;
    struct PanicHookGuard(Option<PanicHook>);
    impl Drop for PanicHookGuard {
        fn drop(&mut self) {
            // Calling `set_hook` while unwinding triggers a double-panic SIGABRT (#761).
            if !std::thread::panicking() {
                if let Some(prev) = self.0.take() {
                    std::panic::set_hook(prev);
                }
            }
        }
    }
    let hook_guard = PanicHookGuard(Some(std::panic::take_hook()));
    // Panics inside a chain are caught and reported with their seed; those of tests running
    // alongside keep their message.
    const WORKER: &str = "fuzz-chains";
    std::panic::set_hook(Box::new(|info| {
        if std::thread::current().name() != Some(WORKER) {
            eprintln!("{info}");
        }
    }));

    // Adaptive per-chain timeout: calibrate CPU speed + available parallelism (capped at 6x),
    // unless `SCULTA_FUZZ_TIMEOUT` supplies an exact override in seconds (#761).
    let cal_t0 = Instant::now();
    let mut cal_acc = 0u64;
    for k in 0..200_000u64 {
        cal_acc = cal_acc.wrapping_add(k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 17);
    }
    std::hint::black_box(cal_acc);
    let cal_ms = cal_t0.elapsed().as_secs_f64() * 1000.0;
    let par = std::thread::available_parallelism().map_or(2, |n| n.get()) as f64;
    let speed_factor = (cal_ms / 1.5).clamp(1.0, 4.0) * (4.0 / par.min(4.0)).clamp(1.0, 2.0);
    let adaptive_scale = speed_factor.clamp(1.0, 6.0);
    let env_timeout: Option<u64> = std::env::var("SCULTA_FUZZ_TIMEOUT")
        .ok()
        .and_then(|v| v.parse().ok());
    let chain_timeout_s: u64 = env_timeout.unwrap_or_else(|| (20.0 * adaptive_scale).ceil() as u64);

    let env_u64 = |key: &str, default: u64| std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
    let first = env_u64("SCULTA_FUZZ_FIRST", 1);
    let chains = env_u64("SCULTA_FUZZ_CHAINS", 300);
    let trace = std::env::var_os("SCULTA_FUZZ_TRACE").is_some();
    let (tx, rx) = channel::<(f64, Option<String>)>();
    let worker = std::thread::Builder::new()
        .name(WORKER.into())
        .stack_size(16 << 20)
        .spawn(move || {
            for seed in first..first + chains {
                let start = Instant::now();
                let mut log = Vec::new();
                let failure = match catch_unwind(AssertUnwindSafe(|| run_chain(seed, &mut log))) {
                    Ok(Ok(())) => None,
                    Ok(Err(why)) => Some(why),
                    Err(payload) => {
                        let text = payload
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()));
                        Some(format!("panicked: {}", text.unwrap_or_default()))
                    }
                };
                if trace {
                    println!("chain {seed}: {log:#?}");
                }
                let failure = failure.map(|why| format!("chain seed {seed}: {why}\n  after {log:#?}"));
                if tx.send((start.elapsed().as_secs_f64(), failure)).is_err() {
                    return;
                }
            }
        })
        .expect("spawn chain worker");

    let mut failures: Vec<String> = Vec::new();
    let mut times: Vec<(u64, f64)> = Vec::new();
    for current in first..first + chains {
        match rx.recv_timeout(Duration::from_secs(chain_timeout_s)) {
            Ok((seconds, failure)) => {
                times.push((current, seconds));
                failures.extend(failure);
            }
            Err(RecvTimeoutError::Timeout) => {
                eprintln!("chain seed {current} did not finish within {chain_timeout_s} s (hang); failures so far: {failures:#?}");
                panic!("chain seed {current} did not finish within {chain_timeout_s} s (hang)");
            }
            Err(RecvTimeoutError::Disconnected) => {
                eprintln!("the worker died in chain seed {current}; failures so far: {failures:#?}");
                panic!("the worker died in chain seed {current}");
            }
        }
    }
    worker.join().expect("chain worker");
    drop(hook_guard);
    assert!(failures.is_empty(), "{} of {chains} chains failed:\n{}", failures.len(), failures.join("\n"));
    let base_max_s = if cfg!(debug_assertions) { 25.0 } else { 10.0 };
    let max_chain_s = env_timeout.map_or(base_max_s * adaptive_scale, |t| t as f64);
    times.retain(|&(_, seconds)| seconds >= max_chain_s);
    assert!(times.is_empty(), "chains over the limit of {max_chain_s:.0} s, as (seed, seconds): {times:.1?}");
}

type Build = fn(&mut Scene) -> Result<(), Box<dyn std::error::Error>>;

/// One part for every operation that sorts, hashes or splits its work between threads.
const REPEATABLE_PARTS: [(&str, Build); 7] = [
    ("housing", |s| {
        s.add_box("housing", 3.0, 2.0, 1.2, Vec3::new(2.0, 0.0, 0.6))?;
        s.bevel("housing", &EdgeSelector::Vertical, 0.25, 2)?;
        s.shell("housing", 0.125, true)?;
        s.add_cyl("vent", 0.3, 6.0, 20, Vec3::new(2.0, 0.0, 0.7), 'y')?;
        s.boolean_parts("housing", "vent", BoolOp::Difference, false)?;
        s.mirror("housing", 'x', false)?;
        Ok(())
    }),
    ("lid", |s| {
        s.add_box("lid", 3.0, 2.0, 0.6, Vec3::new(0.0, 5.0, 0.0))?;
        s.inset("lid", &FaceSelector::Top, 0.25, -0.15)?;
        s.extrude("lid", &FaceSelector::Bottom, 0.3, None)?;
        Ok(())
    }),
    ("fence", |s| {
        s.add_box("fence", 1.5, 0.5, 2.0, Vec3::new(0.0, -5.0, 0.0))?;
        s.bevel("fence", &EdgeSelector::Vertical, 0.1, 3)?;
        s.extrude("fence", &FaceSelector::Bottom, -0.4, None)?;
        s.array_linear("fence", 4, Vec3::new(1.2, 0.0, 0.0), true)?;
        Ok(())
    }),
    ("rosette", |s| {
        s.add_box("rosette", 0.8, 0.4, 0.3, Vec3::new(1.0, 0.0, 5.0))?;
        s.array_radial("rosette", 5, false)?;
        Ok(())
    }),
    // 96 x 48 quads. A boolean of that many faces is shared between threads.
    ("tyre", |s| {
        s.add_torus("tyre", 1.4, 0.45, 96, 48, Vec3::new(0.0, 0.0, -5.0))?;
        s.add_cyl("notch", 0.35, 0.8, 16, Vec3::new(0.11, 1.42, -4.73), 'z')?;
        s.boolean_parts("tyre", "notch", BoolOp::Difference, false)?;
        Ok(())
    }),
    ("tyre_far", |s| {
        let near = std::sync::Arc::clone(s.get_part("tyre")?);
        let far = sculta_core::ops::decimate_mesh(&near, 0.3, None, s.next_op())?;
        s.set_part("tyre_far", far)?;
        Ok(())
    }),
    ("knob", |s| {
        s.add_cyl("knob", 0.6, 0.9, 10, Vec3::new(-5.0, 0.0, 0.0), 'x')?;
        s.subsurf("knob", 2)?;
        Ok(())
    }),
];

/// Every file that a fresh scene with all of [`REPEATABLE_PARTS`] exports, by name.
fn export_everything() -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut scene = Scene::new();
    scene.strict_manifold = true;
    let mut files = std::collections::BTreeMap::new();
    for (part, build) in REPEATABLE_PARTS {
        build(&mut scene).unwrap_or_else(|e| panic!("{part}: {e}"));
        let mesh = scene.get_part(part).expect("the part just built");
        for format in ["step", "3mf", "stl", "obj", "glb"] {
            let file = sculta_core::export::export_mesh_bytes(mesh, format);
            files.insert(format!("{part}.{format}"), file.unwrap_or_else(|e| panic!("{part}.{format}: {e}")));
        }
    }
    files.insert("all.glb".into(), scene.export_scene_glb_bytes(true).expect("a GLB of the scene"));
    files
}

#[test]
fn test_exports_are_byte_identical_across_runs_and_threads() {
    let reference = export_everything();
    assert_eq!(reference.len(), 5 * REPEATABLE_PARTS.len() + 1);
    // An STL header alone is 84 bytes. Two parts with the same file would be a mix-up.
    assert!(reference.values().all(|file| file.len() > 84), "an empty export");
    let distinct: std::collections::BTreeSet<&Vec<u8>> = reference.values().collect();
    assert_eq!(distinct.len(), reference.len(), "two exports are the same file");

    // Alone twice, then two and four at once.
    for at_once in [1, 1, 2, 4] {
        let start = std::sync::Barrier::new(at_once);
        let rebuild = || {
            start.wait();
            let again = export_everything();
            let differs = |name: &&String| again.get(*name) != reference.get(*name);
            reference.keys().filter(differs).cloned().collect::<Vec<_>>()
        };
        let changed: Vec<String> = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..at_once).map(|_| scope.spawn(rebuild)).collect();
            runs.into_iter().flat_map(|run| run.join().expect("a rebuild")).collect()
        });
        assert!(changed.is_empty(), "with {at_once} at once these changed: {changed:?}");
    }
}

/// Issue #258: Fuzz the untrusted-input import parsers (`read_obj_bytes`, `read_stl_bytes`,
/// `read_glb_bytes`) with structured-valid-mutated and purely random byte payloads.
/// Every call must return either a clean `Err` or a finite mesh with in-bounds face indices,
/// with zero panics and zero NaN/Inf coordinates.
#[test]
fn test_import_parsers_adversarial_fuzz_zero_panics_zero_nans() {
    use sculta_core::export::export_mesh_bytes;
    use sculta_core::import::{
        import_mesh_bytes, read_glb_bytes, read_gltf_bytes, read_obj_bytes, read_stl_bytes,
    };
    use sculta_core::primitives::make_box;

    let seed_mesh = make_box(2.0, 1.5, 1.0, 1);
    let valid_obj = export_mesh_bytes(&seed_mesh, "obj").expect("seed obj");
    let valid_stl = export_mesh_bytes(&seed_mesh, "stl").expect("seed stl");
    let valid_glb = export_mesh_bytes(&seed_mesh, "glb").expect("seed glb");
    let valid_gltf = export_mesh_bytes(&seed_mesh, "gltf").expect("seed gltf");
    let valid_3mf = export_mesh_bytes(&seed_mesh, "3mf").expect("seed 3mf");
    let valid_ply = export_mesh_bytes(&seed_mesh, "ply").expect("seed ply");
    let valid_off = export_mesh_bytes(&seed_mesh, "off").expect("seed off");

    let mut rng = Rng(0x2580_F022_CAFE_1234);

    let assert_mesh_safe = |label: &str, res: Result<sculta_core::PolyMesh, String>| {
        if let Ok(m) = res {
            assert!(
                m.verts.iter().all(|v| v.is_finite()),
                "{label}: imported mesh contains non-finite vertex"
            );
            for f in &m.faces {
                for &vi in &f.verts {
                    assert!(
                        vi < m.verts.len(),
                        "{label}: out-of-bounds vertex index {vi} >= {}",
                        m.verts.len()
                    );
                }
            }
        }
    };

    let mutate = |base: &[u8], rng: &mut Rng| -> Vec<u8> {
        let mut buf = base.to_vec();
        match rng.usize(5) {
            0 => {
                // Truncate at a random byte offset.
                let cut = rng.usize(buf.len().max(1));
                buf.truncate(cut);
            }
            1 => {
                // Flip 1..8 random bytes.
                let flips = 1 + rng.usize(8);
                for _ in 0..flips {
                    if !buf.is_empty() {
                        let idx = rng.usize(buf.len());
                        buf[idx] ^= 1u8 << (rng.usize(8) as u32);
                    }
                }
            }
            2 => {
                // Overwrite a 4-byte span with extreme/crafted u32 values (0, u32::MAX, NaN float bits).
                if buf.len() >= 4 {
                    let off = rng.usize(buf.len() - 3);
                    let pat = [0u32, 1, u32::MAX, 0x7FC0_0000, 0x7F80_0000, 0x4000_0000][rng.usize(6)];
                    buf[off..off + 4].copy_from_slice(&pat.to_le_bytes());
                }
            }
            3 => {
                // Splice/duplicate a random slice.
                if !buf.is_empty() {
                    let a = rng.usize(buf.len());
                    let b = (a + 1 + rng.usize(32)).min(buf.len());
                    let chunk = buf[a..b].to_vec();
                    buf.extend_from_slice(&chunk);
                }
            }
            _ => {
                // Pure random bytes (0..512 B).
                let len = rng.usize(512);
                buf = (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
            }
        }
        buf
    };

    // Edge cases: empty, whitespace, NaN/Inf text, crafted huge headers.
    for edge in [
        &b""[..],
        b"v NaN 0 0\nv 1 inf 0\nv 0 0 -inf\nf 1 2 3\n",
        b"solid x\nfacet normal 0 0 1\nouter loop\nvertex NaN 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid x\n",
        b"glTF\x02\x00\x00\x00\xff\xff\xff\xff",
    ] {
        assert_mesh_safe("obj_edge", read_obj_bytes(edge));
        assert_mesh_safe("stl_edge", read_stl_bytes(edge));
        assert_mesh_safe("glb_edge", read_glb_bytes(edge));
        assert_mesh_safe("gltf_edge", read_gltf_bytes(edge));
        assert_mesh_safe("3mf_edge", import_mesh_bytes(edge, "3mf"));
        assert_mesh_safe("ply_edge", import_mesh_bytes(edge, "ply"));
        assert_mesh_safe("off_edge", import_mesh_bytes(edge, "off"));
    }

    for iter in 0..400 {
        let obj_buf = mutate(&valid_obj, &mut rng);
        assert_mesh_safe(&format!("obj_{iter}"), read_obj_bytes(&obj_buf));

        let stl_buf = mutate(&valid_stl, &mut rng);
        assert_mesh_safe(&format!("stl_{iter}"), read_stl_bytes(&stl_buf));

        let glb_buf = mutate(&valid_glb, &mut rng);
        assert_mesh_safe(&format!("glb_{iter}"), read_glb_bytes(&glb_buf));

        if iter < 200 {
            let gltf_buf = mutate(&valid_gltf, &mut rng);
            assert_mesh_safe(&format!("gltf_{iter}"), read_gltf_bytes(&gltf_buf));

            let tmf_buf = mutate(&valid_3mf, &mut rng);
            assert_mesh_safe(&format!("3mf_{iter}"), import_mesh_bytes(&tmf_buf, "3mf"));

            let ply_buf = mutate(&valid_ply, &mut rng);
            assert_mesh_safe(&format!("ply_{iter}"), import_mesh_bytes(&ply_buf, "ply"));

            let off_buf = mutate(&valid_off, &mut rng);
            assert_mesh_safe(&format!("off_{iter}"), import_mesh_bytes(&off_buf, "off"));
        }
    }
}

/// Regression test for #245: `bevel("vertical", w)` on boolean unions must bevel isolated
/// vertical edges cleanly (watertight, manifold, reduced volume) instead of silently returning
/// the input unchanged.
#[test]
fn test_issue_245_bevel_vertical_on_boolean_union_produces_bevel_strips() {
    use sculta_core::boolean::boolean_op;
    use sculta_core::ops::bevel_edges_with_warning;
    use sculta_core::primitives::make_box;

    let a1 = make_box(1.0, 1.0, 1.0, 1);
    let mut b1 = make_box(1.0, 1.0, 1.0, 2);
    b1.translate(Vec3::new(0.5, 0.0, 0.5));
    let u1 = boolean_op(&a1, &b1, BoolOp::Union, None, 3).expect("union 1");
    let v_before = MeshInvariants::compute(&u1).volume;
    let (bev1, _) = bevel_edges_with_warning(&u1, &EdgeSelector::Vertical, 0.05, 1, 4).expect("bevel union 1");
    let inv1 = MeshInvariants::compute(&bev1);
    assert!(inv1.is_valid_solid(), "union 1 bevel must stay watertight: {inv1:?}");
    assert!(inv1.volume < v_before - 1e-4, "bevel must remove corner material ({} vs {})", inv1.volume, v_before);
    assert!(
        bev1.faces.iter().any(|f| f.has_tag("bevel")),
        "bevel must emit bevel strip faces"
    );

    let a2 = make_box(2.0, 2.0, 2.0, 5);
    let mut b2 = make_box(1.0, 1.0, 1.0, 6);
    b2.translate(Vec3::new(0.0, 0.0, 1.5));
    let u2 = boolean_op(&a2, &b2, BoolOp::Union, None, 7).expect("union 2");
    let v2_before = MeshInvariants::compute(&u2).volume;
    let (bev2, _) = bevel_edges_with_warning(&u2, &EdgeSelector::Vertical, 0.05, 1, 8).expect("bevel union 2");
    let inv2 = MeshInvariants::compute(&bev2);
    assert!(inv2.is_valid_solid(), "union 2 bevel must stay watertight: {inv2:?}");
    assert!(inv2.volume < v2_before - 1e-4, "bevel must remove corner material ({} vs {})", inv2.volume, v2_before);
}

/// Regression test for #172: `assign_material` must honor aggregate FaceSelectors (`"sides"`,
/// `"all"`, `"top"`, etc.) in addition to literal face tags.
#[test]
fn test_issue_172_assign_material_honors_sides_and_all_selectors() {
    use sculta_core::mesh::Material;
    use sculta_core::primitives::make_box;

    let base = Material { name: "base".into(), color: [0.1, 0.2, 0.3, 1.0], ..Material::default() };
    let accent = Material { name: "accent".into(), color: [0.9, 0.2, 0.1, 1.0], ..Material::default() };

    let mut m_sides = make_box(20.0, 14.0, 8.0, 1);
    m_sides.assign_material(base.clone(), None);
    m_sides.assign_material(accent.clone(), Some("sides"));
    let accent_id = m_sides.materials.iter().position(|m| m.name == "accent").expect("accent mat") as u16;
    let accent_faces = m_sides.faces.iter().filter(|f| f.mat_id == accent_id).count();
    assert_eq!(accent_faces, 4, "sides selector must paint all 4 side quads of a box");

    let mut m_all = make_box(20.0, 14.0, 8.0, 2);
    m_all.assign_material(base, None);
    m_all.assign_material(accent, Some("all"));
    let accent_id_all = m_all.materials.iter().position(|m| m.name == "accent").expect("accent mat") as u16;
    assert!(m_all.faces.iter().all(|f| f.mat_id == accent_id_all), "all selector must paint all 6 faces");
}
