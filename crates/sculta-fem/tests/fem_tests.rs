use sculta_core::math::Vec3;
use sculta_core::primitives::make_box;
use sculta_fem::{list_materials, lookup_material, solve_static_fem, BoundaryPlane, FemError, FemOptions, DEFAULT_GRID_CELLS, DEFAULT_MIN_GRID_CELLS};

#[test]
fn cantilever_beam_matches_euler_bernoulli_and_safety_factor() {
    assert!(list_materials().len() >= 9);
    let alu = lookup_material("alu6061").expect("alu6061 missing");

    // 100 x 10 x 10 mm Aluminum 6061 cantilever beam fixed at MinX, 100 N downward (-Z) at MaxX.
    // Analytical Euler-Bernoulli:
    //   I = b * h^3 / 12 = 10 * 1000 / 12 = 833.3333 mm^4
    //   w = F * L^3 / (3 * E * I) = 100 * 1e6 / (3 * 68900 * 833.3333) = 0.58055 mm
    //   sigma_root = F * L * (h/2) / I = 100 * 100 * 5 / 833.3333 = 60.0 MPa
    //   SF = 276 / 60 = 4.6
    let beam = sculta_core::primitives::make_box(100.0, 10.0, 10.0, 1);
    let opts = FemOptions {
        material: "alu6061".into(),
        fixed: BoundaryPlane::MinX,
        load_face: BoundaryPlane::MaxX,
        force_n: [0.0, 0.0, -100.0],
        max_grid_cells: 24,
        min_grid_cells: 4,
        scale_to_mm: 1.0,
        target_safety_factor: 2.0,
        displacement_limit_mm: None,
    };
    let rep = solve_static_fem(&beam, &opts).expect("FEM solve failed");
    assert!(rep.pass, "expected Alu6061 beam to pass: {}", rep.summary);
    assert!(rep.relative_residual < 1e-6);

    assert!(
        (0.56..=0.60).contains(&rep.max_displacement_mm),
        "unexpected tip deflection {} mm (analytical 0.581 mm)",
        rep.max_displacement_mm
    );
    assert!(
        (57.0..=63.0).contains(&rep.max_von_mises_mpa),
        "unexpected max von Mises {} MPa (analytical 60 MPa)",
        rep.max_von_mises_mpa
    );
    assert!(
        (rep.safety_factor - (alu.yield_strength_mpa / rep.max_von_mises_mpa)).abs() < 1e-6
    );

    // Same beam in PLA under 100 N should FAIL safety factor >= 2.0 (yield 50 MPa < ~60 MPa stress).
    let pla_opts = FemOptions {
        material: "pla".into(),
        ..opts
    };
    let rep_pla = solve_static_fem(&beam, &pla_opts).expect("PLA FEM solve failed");
    assert!(!rep_pla.pass, "expected PLA beam under 100 N to fail SF>=2: {}", rep_pla.summary);
    assert!(rep_pla.max_displacement_mm > rep.max_displacement_mm * 15.0);
}

#[test]
fn axial_bar_tension_matches_exact_formula() {
    // 50 x 10 x 10 mm steel bar under 10,000 N axial tension (+X):
    //   stress = F / A = 10,000 / 100 = 100.0 MPa
    //   delta = F * L / (E * A) = 10,000 * 50 / (205,000 * 100) = 0.02439 mm
    let bar = sculta_core::primitives::make_box(50.0, 10.0, 10.0, 1);
    let opts = FemOptions {
        material: "steel1018".into(),
        fixed: BoundaryPlane::MinX,
        load_face: BoundaryPlane::MaxX,
        force_n: [10_000.0, 0.0, 0.0],
        max_grid_cells: 10,
        min_grid_cells: 2,
        scale_to_mm: 1.0,
        target_safety_factor: 2.0,
        displacement_limit_mm: None,
    };
    let rep = solve_static_fem(&bar, &opts).expect("axial FEM solve failed");
    assert!(rep.pass);
    assert!(
        (rep.max_displacement_mm - 0.02439).abs() < 0.0005,
        "axial elongation mismatch: {} mm",
        rep.max_displacement_mm
    );
    assert!(
        (rep.max_von_mises_mpa - 100.0).abs() < 15.0,
        "axial stress mismatch: {} MPa",
        rep.max_von_mises_mpa
    );
}

fn x_cantilever(material: &str, force_n: [f64; 3]) -> FemOptions {
    FemOptions {
        material: material.into(),
        fixed: BoundaryPlane::MinX,
        load_face: BoundaryPlane::MaxX,
        force_n,
        max_grid_cells: 24,
        min_grid_cells: 4,
        scale_to_mm: 1.0,
        target_safety_factor: 2.0,
        displacement_limit_mm: None,
    }
}

#[test]
fn load_on_a_detached_piece_never_passes() {
    // Two blocks with a 40 mm gap: one is fixed, the other is loaded. The system is singular, and
    // PCG used to report a small residual, a huge safety factor and a displacement of kilometres.
    let mut parts = make_box(20.0, 10.0, 10.0, 1);
    let mut loaded = parts.clone();
    loaded.translate(Vec3::new(60.0, 0.0, 0.0));
    parts.append_mesh(&loaded);

    for material in ["steel1018", "pla"] {
        for force in [1e-6, 1e-3, 1.0, 1000.0] {
            for force_n in [[force, 0.0, 0.0], [0.0, 0.0, -force]] {
                // Lift the displacement limit so that only the convergence check can fail it.
                let opts = FemOptions {
                    displacement_limit_mm: Some(f64::MAX),
                    target_safety_factor: 1e-300,
                    max_grid_cells: 12,
                    min_grid_cells: 2,
                    ..x_cantilever(material, force_n)
                };
                let rep = solve_static_fem(&parts, &opts).expect("solve");
                assert!(!rep.converged, "{material} {force_n:?}: {rep:?}");
                assert!(!rep.pass, "{material} {force_n:?}: {rep:?}");
                assert!(rep.summary.contains("did not converge"), "{}", rep.summary);
            }
        }
    }
}

#[test]
fn a_strong_but_flexible_beam_fails_on_displacement() {
    // 30 N on a 100 mm PLA beam: well below yield, but the tip sags about 3 mm (limit 1 mm).
    let beam = make_box(100.0, 10.0, 10.0, 1);
    let opts = x_cantilever("pla", [0.0, 0.0, -30.0]);
    let rep = solve_static_fem(&beam, &opts).expect("solve");
    assert!(rep.converged && rep.safety_factor >= 2.0, "{}", rep.summary);
    assert!((rep.displacement_limit_mm - 1.0).abs() < 1e-9);
    assert!(rep.max_displacement_mm > 1.0);
    assert!(!rep.pass, "{}", rep.summary);
    assert!(rep.summary.ends_with("FAIL (displacement)"), "{}", rep.summary);

    let relaxed = FemOptions { displacement_limit_mm: Some(5.0), ..opts };
    let rep = solve_static_fem(&beam, &relaxed).expect("solve");
    assert!(rep.pass, "{}", rep.summary);
}

#[test]
fn default_displacement_limit_follows_the_mm_scale() {
    // The same beam modelled in metres.
    let beam = make_box(0.1, 0.01, 0.01, 1);
    let opts = FemOptions { scale_to_mm: 1000.0, ..x_cantilever("alu6061", [0.0, 0.0, -100.0]) };
    let rep = solve_static_fem(&beam, &opts).expect("solve");
    assert!((rep.displacement_limit_mm - 1.0).abs() < 1e-9);
    assert!(rep.pass, "{}", rep.summary);
}

#[test]
fn light_loads_converge_and_scale_linearly() {
    let beam = make_box(100.0, 10.0, 10.0, 1);
    let full = solve_static_fem(&beam, &x_cantilever("steel1018", [0.0, 0.0, -1.0])).expect("solve");
    for force in [1e-2, 1e-5, 1e-8] {
        let rep = solve_static_fem(&beam, &x_cantilever("steel1018", [0.0, 0.0, -force])).expect("solve");
        assert!(rep.converged && rep.pass, "{force} N: {}", rep.summary);
        let expected = full.max_displacement_mm * force;
        assert!((rep.max_displacement_mm / expected - 1.0).abs() < 1e-4, "{force} N: {rep:?}");
    }
}

#[test]
fn invalid_displacement_limits_are_rejected() {
    let beam = make_box(100.0, 10.0, 10.0, 1);
    for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let opts = FemOptions {
            displacement_limit_mm: Some(limit),
            ..x_cantilever("steel1018", [0.0, 0.0, -1.0])
        };
        assert!(matches!(solve_static_fem(&beam, &opts), Err(FemError::InvalidParam(_))), "{limit}");
    }
}

#[test]
fn thin_beams_match_bending_theory_on_default_and_coarse_grids() {
    // Peak surface stress 6 F L / (b h^2), tip deflection 4 F L^3 / (E b h^3), in PLA (3500 MPa).
    let (length, width, force) = (100.0, 10.0, 5.0);
    for height in [10.0, 5.0, 3.0] {
        let beam = make_box(length, width, height, 1);
        let stress = 6.0 * force * length / (width * height * height);
        let sag = 4.0 * force * length.powi(3) / (3500.0 * width * height.powi(3));
        for grid in [20, DEFAULT_GRID_CELLS] {
            let opts = FemOptions {
                max_grid_cells: grid,
                min_grid_cells: DEFAULT_MIN_GRID_CELLS,
                ..x_cantilever("pla", [0.0, 0.0, -force])
            };
            let rep = solve_static_fem(&beam, &opts).expect("solve");
            assert!(rep.converged, "{}", rep.summary);
            let stress_ratio = rep.max_von_mises_mpa / stress;
            let sag_ratio = rep.max_displacement_mm / sag;
            assert!((stress_ratio - 1.0).abs() < 0.06, "h={height} grid={grid}: stress x{stress_ratio}");
            assert!((sag_ratio - 1.0).abs() < 0.06, "h={height} grid={grid}: sag x{sag_ratio}");
        }
    }
}

#[test]
fn a_part_too_weak_in_bending_fails_on_safety_factor() {
    // 60 N on a 100 mm PLA beam: 36 MPa at the surface, so SF is about 1.4. Reading stress at the
    // element centres reported less than half of that and passed it.
    let beam = make_box(100.0, 10.0, 10.0, 1);
    let opts = FemOptions {
        max_grid_cells: DEFAULT_GRID_CELLS,
        min_grid_cells: DEFAULT_MIN_GRID_CELLS,
        displacement_limit_mm: Some(100.0),
        ..x_cantilever("pla", [0.0, 0.0, -60.0])
    };
    let rep = solve_static_fem(&beam, &opts).expect("solve");
    assert!((1.3..=1.5).contains(&rep.safety_factor), "{}", rep.summary);
    assert!(rep.summary.ends_with("FAIL (safety factor)"), "{}", rep.summary);
}
