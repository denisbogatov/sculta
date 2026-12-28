use sculta_cad::step_import::{import_step_bytes, inspect_step_bytes};
use sculta_core::invariants::MeshInvariants;
use sculta_core::Scene;
use sculta_lang::{eval_script, Dialect};

/// Helper: export a 10x10x10 mm box to STEP and locate the top (+Z) face & its PLANE surface ID.
fn box_10mm_step_and_top_plane() -> (String, usize) {
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, "units(\"mm\")\nb = box(10,10,10)")
        .expect("eval 10mm box");
    let step = String::from_utf8(scene.export_scene_bytes("step").expect("export box STEP"))
        .expect("utf8 STEP");
    // Find the PLANE whose AXIS2_PLACEMENT_3D origin has z=+5 and normal (0,0,1).
    let mut top_plane_id = None;
    for line in step.lines() {
        if let Some((lhs, rhs)) = line.split_once('=') {
            if rhs.starts_with("PLANE(") {
                let pid: usize = lhs.trim_start_matches('#').parse().expect("plane id");
                let ax_ref = rhs
                    .split('#')
                    .nth(1)
                    .expect("axis ref")
                    .trim_end_matches(");")
                    .parse::<usize>()
                    .expect("axis id");
                let ax_pat = format!("#{ax_ref}=AXIS2_PLACEMENT_3D(");
                if let Some(ax_line) = step.lines().find(|l| l.starts_with(&ax_pat)) {
                    // Check origin point has z=5.00000000
                    let cp_ref = ax_line
                        .split('#')
                        .nth(2)
                        .expect("cp ref")
                        .split(',')
                        .next()
                        .expect("cp token")
                        .parse::<usize>()
                        .expect("cp id");
                    let cp_pat = format!("#{cp_ref}=CARTESIAN_POINT(");
                    if let Some(cp_line) = step.lines().find(|l| l.starts_with(&cp_pat)) {
                        if cp_line.contains(",5.00000000))") {
                            top_plane_id = Some(pid);
                            break;
                        }
                    }
                }
            }
        }
    }
    (step, top_plane_id.expect("locate top +Z PLANE in box STEP"))
}

fn replace_entity_and_append(step: &str, replace_id: usize, new_line: &str, extra: &str) -> String {
    let prefix = format!("#{replace_id}=");
    let mut out = String::with_capacity(step.len() + extra.len() + 256);
    for line in step.lines() {
        if line.starts_with(&prefix) {
            out.push_str(new_line);
            out.push('\n');
        } else if line.trim() == "ENDSEC;" && out.contains("DATA;") {
            out.push_str(extra);
            out.push_str("ENDSEC;\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

#[test]
fn issue_768_complex_rational_bspline_surface_imports_watertight() {
    let (step, top_plane_id) = box_10mm_step_and_top_plane();
    // The top square as a flat rational patch: quadratic along y, linear along x. Its middle control
    // row is in the plane, off centre, and all weights are 0.7, so the surface stays flat.
    let extra = "\
#9101=CARTESIAN_POINT('',(5.,-5.,5.));
#9102=CARTESIAN_POINT('',(-5.,-5.,5.));
#9103=CARTESIAN_POINT('',(5.,1.5,5.));
#9104=CARTESIAN_POINT('',(-5.,1.5,5.));
#9105=CARTESIAN_POINT('',(5.,5.,5.));
#9106=CARTESIAN_POINT('',(-5.,5.,5.));
";
    let complex_surf = format!(
        "#{top_plane_id}=(BOUNDED_SURFACE()\
         B_SPLINE_SURFACE(2,1,((#9101,#9102),(#9103,#9104),(#9105,#9106)),.UNSPECIFIED.,.F.,.F.,.F.)\
         B_SPLINE_SURFACE_WITH_KNOTS((3,3),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.)\
         GEOMETRIC_REPRESENTATION_ITEM()\
         RATIONAL_B_SPLINE_SURFACE(((0.7,0.7),(0.7,0.7),(0.7,0.7)))\
         REPRESENTATION_ITEM('')SURFACE());"
    );
    let patched = replace_entity_and_append(&step, top_plane_id, &complex_surf, extra);

    let summary = inspect_step_bytes(patched.as_bytes()).expect("inspect COMPLEX STEP");
    assert_eq!(summary.total_surfaces.get("BSplineSurface"), Some(&1));

    let imported = import_step_bytes(patched.as_bytes()).expect("import COMPLEX STEP");
    assert!(
        imported.is_watertight(),
        "COMPLEX B-spline box must be watertight, defect: {:?}",
        imported.defect_summary()
    );
    let name = imported.scene.part_names().into_iter().next().expect("part name");
    let mesh = imported.scene.get_part(&name).expect("part mesh");
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "invalid solid: {inv:?}");
    assert!(
        (mesh.signed_volume() - 1000.0).abs() < 0.5,
        "expected volume 1000 mm^3, got {}",
        mesh.signed_volume()
    );
}

#[test]
fn issue_769_trimmed_quadratic_bspline_patch_welds_watertight_with_exact_volume() {
    let (step, top_plane_id) = box_10mm_step_and_top_plane();
    // A biquadratic Bezier patch over the top square. Its border is in the plane z = 5 and its centre
    // control point is 3.6 below. The middle Bernstein function integrates to 1/3 in u and in v, so
    // the box loses 10 * 10 * 3.6 / 9 = 40 mm^3.
    let extra = "\
#9201=CARTESIAN_POINT('',(-5.,-5.,5.));
#9202=CARTESIAN_POINT('',(-5.,0.,5.));
#9203=CARTESIAN_POINT('',(-5.,5.,5.));
#9204=CARTESIAN_POINT('',(0.,-5.,5.));
#9205=CARTESIAN_POINT('',(0.,0.,1.4));
#9206=CARTESIAN_POINT('',(0.,5.,5.));
#9207=CARTESIAN_POINT('',(5.,-5.,5.));
#9208=CARTESIAN_POINT('',(5.,0.,5.));
#9209=CARTESIAN_POINT('',(5.,5.,5.));
";
    let patch_surf = format!(
        "#{top_plane_id}=B_SPLINE_SURFACE_WITH_KNOTS('',2,2,\
         ((#9201,#9202,#9203),(#9204,#9205,#9206),(#9207,#9208,#9209)),\
         .UNSPECIFIED.,.F.,.F.,.F.,(3,3),(3,3),(0.,1.),(0.,1.),.UNSPECIFIED.);"
    );
    let expected = 1000.0 - 100.0 * 3.6 / 9.0;
    let patched = replace_entity_and_append(&step, top_plane_id, &patch_surf, extra);

    let imported = import_step_bytes(patched.as_bytes()).expect("import #769 dished box STEP");
    assert!(
        imported.is_watertight(),
        "trimmed B-spline dished box must be watertight (0 boundary edges), defect: {:?}",
        imported.defect_summary()
    );
    let name = imported.scene.part_names().into_iter().next().expect("part name");
    let mesh = imported.scene.get_part(&name).expect("part mesh");
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "not valid solid: {inv:?}");
    assert_eq!(inv.boundary_edges, 0);
    assert_eq!(inv.non_manifold_edges, 0);
    let vol = mesh.signed_volume();
    assert!(
        (vol - expected).abs() < 4.0,
        "expected dished box volume near {expected} mm^3, got {vol}"
    );
}

#[test]
fn issue_768_complex_rational_bspline_curve_samples_on_curve() {
    // Planar square face whose top edge is a COMPLEX rational quadratic B-spline arc (quarter circle-ish bulge)
    // extruded/closed as a simple STEP solid? Test a cylinder whose circular rims use COMPLEX B_SPLINE_CURVE.
    let step = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('HiCAD-style COMPLEX curve'),'2;1');
FILE_NAME('complex_curve.step','2026-12-22T00:00:00',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = MANIFOLD_SOLID_BREP('BoxComplexEdge',#11);
#11 = CLOSED_SHELL('',(#100,#110,#120,#130,#140,#150));

#20 = DIRECTION('',(1.,0.,0.));
#21 = DIRECTION('',(-1.,0.,0.));
#22 = DIRECTION('',(0.,1.,0.));
#23 = DIRECTION('',(0.,-1.,0.));
#24 = DIRECTION('',(0.,0.,1.));
#25 = DIRECTION('',(0.,0.,-1.));

#30 = CARTESIAN_POINT('',(0.,0.,0.));
#31 = CARTESIAN_POINT('',(10.,0.,0.));
#32 = CARTESIAN_POINT('',(10.,10.,0.));
#33 = CARTESIAN_POINT('',(0.,10.,0.));
#34 = CARTESIAN_POINT('',(0.,0.,10.));
#35 = CARTESIAN_POINT('',(10.,0.,10.));
#36 = CARTESIAN_POINT('',(10.,10.,10.));
#37 = CARTESIAN_POINT('',(0.,10.,10.));
#38 = CARTESIAN_POINT('',(5.,0.,10.));

#40 = VERTEX_POINT('',#30);
#41 = VERTEX_POINT('',#31);
#42 = VERTEX_POINT('',#32);
#43 = VERTEX_POINT('',#33);
#44 = VERTEX_POINT('',#34);
#45 = VERTEX_POINT('',#35);
#46 = VERTEX_POINT('',#36);
#47 = VERTEX_POINT('',#37);

#50 = LINE('',#30,#59); #59 = VECTOR('',#20,1.);
#55 = ( BOUNDED_CURVE() B_SPLINE_CURVE(2,(#34,#38,#35),.UNSPECIFIED.,.F.,.F.) B_SPLINE_CURVE_WITH_KNOTS((3,3),(0.,1.),.UNSPECIFIED.) RATIONAL_B_SPLINE_CURVE((1.,1.,1.)) CURVE() GEOMETRIC_REPRESENTATION_ITEM() REPRESENTATION_ITEM('') );

#60 = EDGE_CURVE('',#40,#41,#50,.T.);
#61 = EDGE_CURVE('',#41,#42,#50,.T.);
#62 = EDGE_CURVE('',#42,#43,#50,.T.);
#63 = EDGE_CURVE('',#43,#40,#50,.T.);
#64 = EDGE_CURVE('',#44,#45,#55,.T.);
#65 = EDGE_CURVE('',#45,#46,#50,.T.);
#66 = EDGE_CURVE('',#46,#47,#50,.T.);
#67 = EDGE_CURVE('',#47,#44,#50,.T.);
#68 = EDGE_CURVE('',#40,#44,#50,.T.);
#69 = EDGE_CURVE('',#41,#45,#50,.T.);
#70 = EDGE_CURVE('',#42,#46,#50,.T.);
#71 = EDGE_CURVE('',#43,#47,#50,.T.);

#100 = ADVANCED_FACE('',(#101),#102,.T.); #101 = FACE_OUTER_BOUND('',#103,.T.); #102 = PLANE('',#104); #104 = AXIS2_PLACEMENT_3D('',#30,#23,#20);
#103 = EDGE_LOOP('',(#105,#106,#107,#108));
#105 = ORIENTED_EDGE('',*,*,#60,.T.); #106 = ORIENTED_EDGE('',*,*,#69,.T.); #107 = ORIENTED_EDGE('',*,*,#64,.F.); #108 = ORIENTED_EDGE('',*,*,#68,.F.);

#110 = ADVANCED_FACE('',(#111),#112,.T.); #111 = FACE_OUTER_BOUND('',#113,.T.); #112 = PLANE('',#114); #114 = AXIS2_PLACEMENT_3D('',#31,#20,#22);
#113 = EDGE_LOOP('',(#115,#116,#117,#118));
#115 = ORIENTED_EDGE('',*,*,#61,.T.); #116 = ORIENTED_EDGE('',*,*,#70,.T.); #117 = ORIENTED_EDGE('',*,*,#65,.F.); #118 = ORIENTED_EDGE('',*,*,#69,.F.);

#120 = ADVANCED_FACE('',(#121),#122,.T.); #121 = FACE_OUTER_BOUND('',#123,.T.); #122 = PLANE('',#124); #124 = AXIS2_PLACEMENT_3D('',#32,#22,#21);
#123 = EDGE_LOOP('',(#125,#126,#127,#128));
#125 = ORIENTED_EDGE('',*,*,#62,.T.); #126 = ORIENTED_EDGE('',*,*,#71,.T.); #127 = ORIENTED_EDGE('',*,*,#66,.F.); #128 = ORIENTED_EDGE('',*,*,#70,.F.);

#130 = ADVANCED_FACE('',(#131),#132,.T.); #131 = FACE_OUTER_BOUND('',#133,.T.); #132 = PLANE('',#134); #134 = AXIS2_PLACEMENT_3D('',#33,#21,#23);
#133 = EDGE_LOOP('',(#135,#136,#137,#138));
#135 = ORIENTED_EDGE('',*,*,#63,.T.); #136 = ORIENTED_EDGE('',*,*,#68,.T.); #137 = ORIENTED_EDGE('',*,*,#67,.F.); #138 = ORIENTED_EDGE('',*,*,#71,.F.);

#140 = ADVANCED_FACE('',(#141),#142,.T.); #141 = FACE_OUTER_BOUND('',#143,.T.); #142 = PLANE('',#144); #144 = AXIS2_PLACEMENT_3D('',#34,#24,#20);
#143 = EDGE_LOOP('',(#145,#146,#147,#148));
#145 = ORIENTED_EDGE('',*,*,#64,.T.); #146 = ORIENTED_EDGE('',*,*,#65,.T.); #147 = ORIENTED_EDGE('',*,*,#66,.T.); #148 = ORIENTED_EDGE('',*,*,#67,.T.);

#150 = ADVANCED_FACE('',(#151),#152,.T.); #151 = FACE_OUTER_BOUND('',#153,.T.); #152 = PLANE('',#154); #154 = AXIS2_PLACEMENT_3D('',#30,#25,#20);
#153 = EDGE_LOOP('',(#155,#156,#157,#158));
#155 = ORIENTED_EDGE('',*,*,#63,.F.); #156 = ORIENTED_EDGE('',*,*,#62,.F.); #157 = ORIENTED_EDGE('',*,*,#61,.F.); #158 = ORIENTED_EDGE('',*,*,#60,.F.);
ENDSEC;
END-ISO-10303-21;
"#;
    let summary = inspect_step_bytes(step.as_bytes()).expect("inspect COMPLEX curve");
    assert_eq!(summary.total_curves.get("BSpline"), Some(&1));
    let imported = import_step_bytes(step.as_bytes()).expect("import COMPLEX curve");
    assert!(
        imported.is_watertight(),
        "COMPLEX curve box not watertight: {:?}",
        imported.defect_summary()
    );
}

#[test]
fn issue_789_step_export_preserves_nested_group_hierarchy_and_multishell_names() {
    let src = r#"
units("mm")
base = box(50, 30, 6) | group("rig/frame")
cap = box(30, 20, 4) | on(base) | group("rig/frame")
_dowel = cyl(2, 12)
inst(_dowel, at=[(40, 0, 0), (40, 12, 0)], group="rig/hardware", name="dowel")
feet = box(5, 3, 8) | array(2, (14, 0, 0)) | move(-60, 9, 0) | group("rig/hardware")
"#;
    let mut scene = Scene::new();
    eval_script(&mut scene, Dialect::Pipe, src).expect("eval grouped scene");
    let step_bytes = scene.export_scene_bytes("step").expect("export grouped STEP");
    let summary = inspect_step_bytes(&step_bytes).expect("inspect grouped STEP");

    let has_edge = |parent: &str, child: &str| {
        summary
            .assembly
            .iter()
            .any(|n| n.parent == parent && n.child == child)
    };
    assert!(has_edge("sculta_scene", "rig"), "missing sculta_scene -> rig: {:?}", summary.assembly);
    assert!(has_edge("rig", "frame"), "missing rig -> frame: {:?}", summary.assembly);
    assert!(has_edge("frame", "base"), "missing frame -> base: {:?}", summary.assembly);
    assert!(has_edge("frame", "cap"), "missing frame -> cap: {:?}", summary.assembly);
    assert!(has_edge("rig", "hardware"), "missing rig -> hardware: {:?}", summary.assembly);
    assert!(has_edge("hardware", "dowel_0"), "missing hardware -> dowel_0: {:?}", summary.assembly);
    assert!(has_edge("hardware", "dowel_1"), "missing hardware -> dowel_1: {:?}", summary.assembly);
    assert!(has_edge("hardware", "feet"), "missing hardware -> feet: {:?}", summary.assembly);

    // Multi-shell `feet` part must emit distinct `feet_0` and `feet_1` solid names.
    let solid_names: Vec<&str> = summary.solids.iter().map(|s| s.name.as_str()).collect();
    assert!(solid_names.contains(&"feet_0"), "expected feet_0 in {solid_names:?}");
    assert!(solid_names.contains(&"feet_1"), "expected feet_1 in {solid_names:?}");

    let imported = import_step_bytes(&step_bytes).expect("reimport grouped STEP");
    assert!(
        imported.is_watertight(),
        "grouped STEP reimport not watertight: {:?}",
        imported.defect_summary()
    );
}
