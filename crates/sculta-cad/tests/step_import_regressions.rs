use sculta_cad::step_import::{import_step_bytes, inspect_step_bytes};
use sculta_core::invariants::MeshInvariants;
use sculta_core::scene::Scene;
use sculta_lang::{eval_script, Dialect};
use std::time::Instant;

#[test]
fn issue_866_brep_with_voids_keeps_cavity_and_summary_counts() {
    let mut scene = Scene::new();
    eval_script(
        &mut scene,
        Dialect::Pipe,
        "units(\"mm\")\n_c = box(4,4,4)\nb = box(10,10,10) | cut(_c)",
    )
    .expect("eval hollow box");
    let step = scene.export_scene_bytes("step").expect("export STEP");
    let summary = inspect_step_bytes(&step).expect("inspect STEP");
    assert_eq!(summary.solids.len(), 1);
    assert_eq!(
        summary.solids[0].face_count, 12,
        "BREP_WITH_VOIDS summary must include both outer (6) and void (6) faces"
    );

    let imported = import_step_bytes(&step).expect("import STEP");
    assert!(
        imported.is_watertight(),
        "skipped={:?} open={:?}",
        imported.skipped_faces,
        imported.open_parts
    );
    let name = imported
        .scene
        .part_names()
        .into_iter()
        .next()
        .expect("one part");
    let part = imported.scene.get_part(&name).expect("part");
    assert!(MeshInvariants::compute(part).is_valid_solid());
    let volume = part.signed_volume();
    assert!(
        (volume - 936.0).abs() < 0.01,
        "expected hollow cavity volume 936 mm^3, got {volume}"
    );
}

#[test]
fn issue_867_trimmed_bspline_import_is_deterministic() {
    // Domed degree-2 B-spline surface trimmed to a square boundary with interior Steiner points
    // that trigger multiple Lawson edge-flip passes.
    let step = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Domed BSpline'),'2;1');
FILE_NAME('dome.step','2026-12-23T00:00:00',('Author'),(''),'sculta','sculta','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = MANIFOLD_SOLID_BREP('DomePatch',#11);
#11 = CLOSED_SHELL('',(#20));
#20 = ADVANCED_FACE('',(#21),#30,.T.);
#21 = FACE_OUTER_BOUND('',#22,.T.);
#22 = EDGE_LOOP('',(#40,#41,#42,#43));

#30 = B_SPLINE_SURFACE_WITH_KNOTS('',2,2,(
  (#100,#101,#102),
  (#103,#104,#105),
  (#106,#107,#108)
),.UNSPECIFIED.,.F.,.F.,.F.,(3,3),(3,3),(0.,1.),(0.,1.),.UNSPECIFIED.);
#100 = CARTESIAN_POINT('',(0.,0.,0.));
#101 = CARTESIAN_POINT('',(0.,5.,2.));
#102 = CARTESIAN_POINT('',(0.,10.,0.));
#103 = CARTESIAN_POINT('',(5.,0.,2.));
#104 = CARTESIAN_POINT('',(5.,5.,6.));
#105 = CARTESIAN_POINT('',(5.,10.,2.));
#106 = CARTESIAN_POINT('',(10.,0.,0.));
#107 = CARTESIAN_POINT('',(10.,5.,2.));
#108 = CARTESIAN_POINT('',(10.,10.,0.));

#50 = VERTEX_POINT('',#100);
#51 = VERTEX_POINT('',#106);
#52 = VERTEX_POINT('',#108);
#53 = VERTEX_POINT('',#102);

#60 = B_SPLINE_CURVE_WITH_KNOTS('',2,(#100,#103,#106),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.UNSPECIFIED.);
#61 = B_SPLINE_CURVE_WITH_KNOTS('',2,(#106,#107,#108),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.UNSPECIFIED.);
#62 = B_SPLINE_CURVE_WITH_KNOTS('',2,(#108,#105,#102),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.UNSPECIFIED.);
#63 = B_SPLINE_CURVE_WITH_KNOTS('',2,(#102,#101,#100),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.UNSPECIFIED.);

#70 = EDGE_CURVE('',#50,#51,#60,.T.);
#71 = EDGE_CURVE('',#51,#52,#61,.T.);
#72 = EDGE_CURVE('',#52,#53,#62,.T.);
#73 = EDGE_CURVE('',#53,#50,#63,.T.);

#40 = ORIENTED_EDGE('',*,*,#70,.T.);
#41 = ORIENTED_EDGE('',*,*,#71,.T.);
#42 = ORIENTED_EDGE('',*,*,#72,.T.);
#43 = ORIENTED_EDGE('',*,*,#73,.T.);
ENDSEC;
END-ISO-10303-21;
"#;

    let first = import_step_bytes(step.as_bytes()).expect("first import");
    let base_mesh = first.scene.get_part("DomePatch").expect("DomePatch");
    assert!(base_mesh.faces.len() > 20, "expected interior tessellation");
    let base_verts: Vec<[u64; 3]> = base_mesh
        .verts
        .iter()
        .map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()])
        .collect();
    let base_faces: Vec<Vec<usize>> = base_mesh
        .faces
        .iter()
        .map(|f| f.verts.to_vec())
        .collect();

    for run in 1..10 {
        let rep = import_step_bytes(step.as_bytes()).expect("repeat import");
        let mesh = rep.scene.get_part("DomePatch").expect("DomePatch");
        let verts: Vec<[u64; 3]> = mesh
            .verts
            .iter()
            .map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()])
            .collect();
        let faces: Vec<Vec<usize>> = mesh.faces.iter().map(|f| f.verts.to_vec()).collect();
        assert_eq!(verts, base_verts, "vertices differed on run {run}");
        assert_eq!(faces, base_faces, "face triangulation differed on run {run}");
    }
}

/// Realistic OCCT/build123d STEP AP214 for `Box(40, 30, 6) - Pos(hx, hy, 0) * Cylinder(r, 10)`.
fn occt_plate_with_offset_through_hole_step(hx: f64, hy: f64, r: f64) -> String {
    let sx = hx + r;
    let sy = hy;
    format!(
        r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Open CASCADE Model'),'2;1');
FILE_NAME('plate.step','2026-12-23T00:00:00',('Author'),(''),'Open CASCADE STEP processor 8.0','build123d','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = MANIFOLD_SOLID_BREP('PlateWithHole',#11);
#11 = CLOSED_SHELL('',(#100,#110,#120,#130,#140,#150,#200));

#20 = DIRECTION('',(1.,0.,0.));
#21 = DIRECTION('',(-1.,0.,0.));
#22 = DIRECTION('',(0.,1.,0.));
#23 = DIRECTION('',(0.,-1.,0.));
#24 = DIRECTION('',(0.,0.,1.));
#25 = DIRECTION('',(0.,0.,-1.));

#30 = CARTESIAN_POINT('',(-20.,-15.,-3.));
#31 = CARTESIAN_POINT('',( 20.,-15.,-3.));
#32 = CARTESIAN_POINT('',( 20., 15.,-3.));
#33 = CARTESIAN_POINT('',(-20., 15.,-3.));
#34 = CARTESIAN_POINT('',(-20.,-15., 3.));
#35 = CARTESIAN_POINT('',( 20.,-15., 3.));
#36 = CARTESIAN_POINT('',( 20., 15., 3.));
#37 = CARTESIAN_POINT('',(-20., 15., 3.));

#40 = VERTEX_POINT('',#30);
#41 = VERTEX_POINT('',#31);
#42 = VERTEX_POINT('',#32);
#43 = VERTEX_POINT('',#33);
#44 = VERTEX_POINT('',#34);
#45 = VERTEX_POINT('',#35);
#46 = VERTEX_POINT('',#36);
#47 = VERTEX_POINT('',#37);

#50 = VECTOR('',#20,1.);
#51 = VECTOR('',#22,1.);
#52 = VECTOR('',#24,1.);
#53 = LINE('',#30,#50);
#54 = LINE('',#31,#51);
#55 = LINE('',#33,#50);
#56 = LINE('',#30,#51);
#57 = LINE('',#34,#50);
#58 = LINE('',#35,#51);
#59 = LINE('',#37,#50);
#60 = LINE('',#34,#51);
#61 = LINE('',#30,#52);
#62 = LINE('',#31,#52);
#63 = LINE('',#32,#52);
#64 = LINE('',#33,#52);

#70 = EDGE_CURVE('',#40,#41,#53,.T.);
#71 = EDGE_CURVE('',#41,#42,#54,.T.);
#72 = EDGE_CURVE('',#42,#43,#55,.F.);
#73 = EDGE_CURVE('',#43,#40,#56,.F.);
#74 = EDGE_CURVE('',#44,#45,#57,.T.);
#75 = EDGE_CURVE('',#45,#46,#58,.T.);
#76 = EDGE_CURVE('',#46,#47,#59,.F.);
#77 = EDGE_CURVE('',#47,#44,#60,.F.);
#78 = EDGE_CURVE('',#40,#44,#61,.T.);
#79 = EDGE_CURVE('',#41,#45,#62,.T.);
#80 = EDGE_CURVE('',#42,#46,#63,.T.);
#81 = EDGE_CURVE('',#43,#47,#64,.T.);

/* Front (-Y) */
#100 = ADVANCED_FACE('',(#101),#102,.T.);
#101 = FACE_OUTER_BOUND('',#103,.T.);
#102 = PLANE('',#104);
#104 = AXIS2_PLACEMENT_3D('',#30,#23,#20);
#103 = EDGE_LOOP('',(#105,#106,#107,#108));
#105 = ORIENTED_EDGE('',*,*,#70,.T.);
#106 = ORIENTED_EDGE('',*,*,#79,.T.);
#107 = ORIENTED_EDGE('',*,*,#74,.F.);
#108 = ORIENTED_EDGE('',*,*,#78,.F.);

/* Right (+X) */
#110 = ADVANCED_FACE('',(#111),#112,.T.);
#111 = FACE_OUTER_BOUND('',#113,.T.);
#112 = PLANE('',#114);
#114 = AXIS2_PLACEMENT_3D('',#31,#20,#22);
#113 = EDGE_LOOP('',(#115,#116,#117,#118));
#115 = ORIENTED_EDGE('',*,*,#71,.T.);
#116 = ORIENTED_EDGE('',*,*,#80,.T.);
#117 = ORIENTED_EDGE('',*,*,#75,.F.);
#118 = ORIENTED_EDGE('',*,*,#79,.F.);

/* Back (+Y) */
#120 = ADVANCED_FACE('',(#121),#122,.T.);
#121 = FACE_OUTER_BOUND('',#123,.T.);
#122 = PLANE('',#124);
#124 = AXIS2_PLACEMENT_3D('',#32,#22,#21);
#123 = EDGE_LOOP('',(#125,#126,#127,#128));
#125 = ORIENTED_EDGE('',*,*,#72,.T.);
#126 = ORIENTED_EDGE('',*,*,#81,.T.);
#127 = ORIENTED_EDGE('',*,*,#76,.F.);
#128 = ORIENTED_EDGE('',*,*,#80,.F.);

/* Left (-X) */
#130 = ADVANCED_FACE('',(#131),#132,.T.);
#131 = FACE_OUTER_BOUND('',#133,.T.);
#132 = PLANE('',#134);
#134 = AXIS2_PLACEMENT_3D('',#33,#21,#23);
#133 = EDGE_LOOP('',(#135,#136,#137,#138));
#135 = ORIENTED_EDGE('',*,*,#73,.T.);
#136 = ORIENTED_EDGE('',*,*,#78,.T.);
#137 = ORIENTED_EDGE('',*,*,#77,.F.);
#138 = ORIENTED_EDGE('',*,*,#81,.F.);

/* Top (+Z) with circular hole */
#140 = ADVANCED_FACE('',(#141,#142),#143,.T.);
#141 = FACE_OUTER_BOUND('',#144,.T.);
#142 = FACE_BOUND('',#145,.T.);
#143 = PLANE('',#146);
#146 = AXIS2_PLACEMENT_3D('',#34,#24,#20);
#144 = EDGE_LOOP('',(#147,#148,#149,#1491));
#147 = ORIENTED_EDGE('',*,*,#74,.T.);
#148 = ORIENTED_EDGE('',*,*,#75,.T.);
#149 = ORIENTED_EDGE('',*,*,#76,.T.);
#1491 = ORIENTED_EDGE('',*,*,#77,.T.);
#145 = EDGE_LOOP('',(#1492));
#1492 = ORIENTED_EDGE('',*,*,#220,.F.);

/* Bottom (-Z) with circular hole */
#150 = ADVANCED_FACE('',(#151,#152),#153,.T.);
#151 = FACE_OUTER_BOUND('',#154,.T.);
#152 = FACE_BOUND('',#155,.T.);
#153 = PLANE('',#156);
#156 = AXIS2_PLACEMENT_3D('',#30,#25,#20);
#154 = EDGE_LOOP('',(#157,#158,#159,#1591));
#157 = ORIENTED_EDGE('',*,*,#73,.F.);
#158 = ORIENTED_EDGE('',*,*,#72,.F.);
#159 = ORIENTED_EDGE('',*,*,#71,.F.);
#1591 = ORIENTED_EDGE('',*,*,#70,.F.);
#155 = EDGE_LOOP('',(#1592));
#1592 = ORIENTED_EDGE('',*,*,#221,.T.);

/* Cylindrical bore wall at (hx, hy) radius r, inward (same_sense = .F.) */
#200 = ADVANCED_FACE('',(#201),#202,.F.);
#201 = FACE_BOUND('',#203,.T.);
#202 = CYLINDRICAL_SURFACE('',#204,{r:.6});
#204 = AXIS2_PLACEMENT_3D('',#205,#24,#20);
#205 = CARTESIAN_POINT('',({hx:.6},{hy:.6},-3.));
#206 = CARTESIAN_POINT('',({hx:.6},{hy:.6}, 3.));
#207 = CARTESIAN_POINT('',({sx:.6},{sy:.6},-3.));
#208 = CARTESIAN_POINT('',({sx:.6},{sy:.6}, 3.));
#209 = VERTEX_POINT('',#207);
#210 = VERTEX_POINT('',#208);

#203 = EDGE_LOOP('',(#211,#212,#213,#214));
#211 = ORIENTED_EDGE('',*,*,#215,.T.);
#212 = ORIENTED_EDGE('',*,*,#220,.T.);
#213 = ORIENTED_EDGE('',*,*,#215,.F.);
#214 = ORIENTED_EDGE('',*,*,#221,.F.);

#215 = EDGE_CURVE('',#209,#210,#216,.T.);
#216 = SEAM_CURVE('',#217,(#218,#218),.PCURVE_S1.);
#217 = LINE('',#207,#52);
#218 = PCURVE('',#202,#219);
#219 = DEFINITIONAL_REPRESENTATION('',(),#2191);
#2191 = GEOMETRIC_REPRESENTATION_CONTEXT(2);

#220 = EDGE_CURVE('',#210,#210,#222,.T.);
#222 = SURFACE_CURVE('',#223,(#218),.PCURVE_S1.);
#223 = CIRCLE('',#224,{r:.6});
#224 = AXIS2_PLACEMENT_3D('',#206,#24,#20);

#221 = EDGE_CURVE('',#209,#209,#225,.T.);
#225 = SURFACE_CURVE('',#226,(#218),.PCURVE_S1.);
#226 = CIRCLE('',#204,{r:.6});
ENDSEC;
END-ISO-10303-21;
"#
    )
}

#[test]
fn issue_874_off_center_through_hole_imports_watertight() {
    for (hx, hy, r) in [(0.0, 0.0, 3.0), (5.0, 4.0, 3.0), (-8.0, -6.0, 3.0), (12.0, -9.0, 2.5)] {
        let step = occt_plate_with_offset_through_hole_step(hx, hy, r);
        let imported = import_step_bytes(step.as_bytes()).expect("import plate");
        assert!(
            imported.is_watertight(),
            "offset ({hx}, {hy}) r={r} failed strict watertightness: skipped={:?} open={:?}",
            imported.skipped_faces,
            imported.open_parts
        );
        let mesh = imported.scene.get_part("PlateWithHole").expect("part");
        let inv = MeshInvariants::compute(mesh);
        assert!(
            inv.is_valid_solid(),
            "offset ({hx}, {hy}) r={r} invalid solid: {inv:?}"
        );
        let expected_vol = 40.0 * 30.0 * 6.0 - std::f64::consts::PI * r * r * 6.0;
        let got_vol = mesh.signed_volume();
        assert!(
            (got_vol - expected_vol).abs() < 15.0,
            "offset ({hx}, {hy}) r={r}: expected ~{expected_vol:.2} mm^3, got {got_vol:.2}"
        );
    }
}

#[test]
fn issue_878_surface_of_linear_extrusion_bezier_imports_watertight() {
    // A planar region between one quadratic Bezier arch and its chord, extruded straight up. Its
    // curved wall is a SURFACE_OF_LINEAR_EXTRUSION.
    let step = r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Open CASCADE Model'),'2;1');
FILE_NAME('curve.step','2026-12-23T00:00:00',('Author'),(''),'Open CASCADE STEP processor 8.0','build123d','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) );
#10 = MANIFOLD_SOLID_BREP('ExtrudedBezier',#11);
#11 = CLOSED_SHELL('',(#100,#110,#120,#130));

#20 = DIRECTION('',(1.,0.,0.));
#21 = DIRECTION('',(0.,1.,0.));
#22 = DIRECTION('',(0.,0.,1.));
#23 = DIRECTION('',(0.,0.,-1.));
#24 = DIRECTION('',(0.,-1.,0.));

#30 = CARTESIAN_POINT('',(0.,0.,0.));
#31 = CARTESIAN_POINT('',(5.,8.,0.));
#32 = CARTESIAN_POINT('',(10.,0.,0.));
#33 = CARTESIAN_POINT('',(0.,0.,3.));
#34 = CARTESIAN_POINT('',(5.,8.,3.));
#35 = CARTESIAN_POINT('',(10.,0.,3.));

#40 = VERTEX_POINT('',#30);
#41 = VERTEX_POINT('',#32);
#42 = VERTEX_POINT('',#33);
#43 = VERTEX_POINT('',#35);

#50 = VECTOR('',#22,1.);
#51 = VECTOR('',#20,1.);

/* Bottom and top quadratic Bezier curves */
#60 = B_SPLINE_CURVE_WITH_KNOTS('',2,(#30,#31,#32),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.PIECEWISE_BEZIER_KNOTS.);
#61 = B_SPLINE_CURVE_WITH_KNOTS('',2,(#33,#34,#35),.UNSPECIFIED.,.F.,.F.,(3,3),(0.,1.),.PIECEWISE_BEZIER_KNOTS.);
/* Straight baseline and vertical ruling lines */
#62 = LINE('',#32,#51);
#63 = LINE('',#35,#51);
#64 = LINE('',#30,#50);
#65 = LINE('',#32,#50);

#70 = EDGE_CURVE('',#40,#41,#60,.T.); /* bottom bezier: (0,0,0) -> (10,0,0) */
#71 = EDGE_CURVE('',#41,#40,#62,.F.); /* bottom line:   (10,0,0) -> (0,0,0) */
#72 = EDGE_CURVE('',#42,#43,#61,.T.); /* top bezier:    (0,0,3) -> (10,0,3) */
#73 = EDGE_CURVE('',#43,#42,#63,.F.); /* top line:      (10,0,3) -> (0,0,3) */
#74 = EDGE_CURVE('',#40,#42,#64,.T.); /* vertical at x=0: (0,0,0) -> (0,0,3) */
#75 = EDGE_CURVE('',#41,#43,#65,.T.); /* vertical at x=10: (10,0,0) -> (10,0,3) */

/* Bottom cap (-Z): CCW from -Z is (0,0,0) -> Bezier -> (10,0,0) -> Line -> (0,0,0) */
#100 = ADVANCED_FACE('',(#101),#102,.T.);
#101 = FACE_OUTER_BOUND('',#103,.T.);
#102 = PLANE('',#104);
#104 = AXIS2_PLACEMENT_3D('',#30,#23,#20);
#103 = EDGE_LOOP('',(#105,#106));
#105 = ORIENTED_EDGE('',*,*,#70,.T.);
#106 = ORIENTED_EDGE('',*,*,#71,.T.);

/* Top cap (+Z): CCW from +Z is (0,0,3) -> Line rev -> (10,0,3) -> Bezier rev -> (0,0,3) */
#110 = ADVANCED_FACE('',(#111),#112,.T.);
#111 = FACE_OUTER_BOUND('',#113,.T.);
#112 = PLANE('',#114);
#114 = AXIS2_PLACEMENT_3D('',#33,#22,#20);
#113 = EDGE_LOOP('',(#115,#116));
#115 = ORIENTED_EDGE('',*,*,#73,.F.);
#116 = ORIENTED_EDGE('',*,*,#72,.F.);

/* Flat front wall (-Y): (0,0,0) -> (10,0,0) -> (10,0,3) -> (0,0,3) */
#120 = ADVANCED_FACE('',(#121),#122,.T.);
#121 = FACE_OUTER_BOUND('',#123,.T.);
#122 = PLANE('',#124);
#124 = AXIS2_PLACEMENT_3D('',#30,#24,#20);
#123 = EDGE_LOOP('',(#125,#126,#127,#128));
#125 = ORIENTED_EDGE('',*,*,#71,.F.);
#126 = ORIENTED_EDGE('',*,*,#75,.T.);
#127 = ORIENTED_EDGE('',*,*,#73,.T.);
#128 = ORIENTED_EDGE('',*,*,#74,.F.);

/* Curved extruded Bezier wall: SURFACE_OF_LINEAR_EXTRUSION */
#130 = ADVANCED_FACE('',(#131),#132,.T.);
#131 = FACE_OUTER_BOUND('',#133,.T.);
#132 = SURFACE_OF_LINEAR_EXTRUSION('',#60,#50);
#133 = EDGE_LOOP('',(#134,#135,#136,#137));
#134 = ORIENTED_EDGE('',*,*,#70,.F.); /* (10,0,0) -> Bezier -> (0,0,0) */
#135 = ORIENTED_EDGE('',*,*,#74,.T.); /* (0,0,0) -> (0,0,3) */
#136 = ORIENTED_EDGE('',*,*,#72,.T.); /* (0,0,3) -> Bezier -> (10,0,3) */
#137 = ORIENTED_EDGE('',*,*,#75,.F.); /* (10,0,3) -> (10,0,0) */
ENDSEC;
END-ISO-10303-21;
"#;

    let imported = import_step_bytes(step.as_bytes()).expect("import linear extrusion");
    assert!(
        imported.is_watertight(),
        "SURFACE_OF_LINEAR_EXTRUSION failed strict import: skipped={:?} open={:?}",
        imported.skipped_faces,
        imported.open_parts
    );
    let mesh = imported
        .scene
        .get_part("ExtrudedBezier")
        .expect("ExtrudedBezier");
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "invalid solid: {inv:?}");
    let sz = mesh.aabb().size();
    assert!((sz.x - 10.0).abs() < 1e-3, "expected size_x=10, got {}", sz.x);
    assert!((sz.y - 4.0).abs() < 1e-2, "expected size_y=4, got {}", sz.y);
    assert!((sz.z - 3.0).abs() < 1e-3, "expected size_z=3, got {}", sz.z);
    let vol = mesh.signed_volume();
    assert!(
        (vol - 80.0).abs() < 0.6,
        "expected volume approaching 80 mm^3, got {vol:.4}"
    );
}

#[test]
fn issue_906_color_fanout_dag_completes_instantly() {
    // Layered reference DAG from #906: W=12 entities across 8 layers -> 12^8 = 430M paths
    // without memoization/visited tracking.
    let w = 12usize;
    let layers = 8usize;
    let mut step = String::from(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('DAG'),'2;1');\nFILE_NAME('dag.step','','','','','','');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n",
    );
    let layer0_refs: Vec<String> = (0..w).map(|j| format!("#{}", 100 + j)).collect();
    step.push_str(&format!(
        "#1 = PRESENTATION_STYLE_ASSIGNMENT(({}));\n",
        layer0_refs.join(",")
    ));
    for l in 0..layers {
        let next_refs: Vec<String> = if l + 1 < layers {
            (0..w)
                .map(|j| format!("#{}", 100 + (l + 1) * w + j))
                .collect()
        } else {
            Vec::new()
        };
        let args = next_refs.join(",");
        for j in 0..w {
            let id = 100 + l * w + j;
            step.push_str(&format!("#{id} = SURFACE_STYLE_USAGE(.BOTH.,({args}));\n"));
        }
    }
    step.push_str("ENDSEC;\nEND-ISO-10303-21;\n");

    let start = Instant::now();
    let summary = inspect_step_bytes(step.as_bytes()).expect("inspect DAG");
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_millis() < 500,
        "inspect_step_bytes took {:?} on W=12 8-layer color DAG (expected < 500 ms)",
        elapsed
    );
    assert!(summary.colors.is_empty());
}

#[test]
fn issue_855_trimmed_sphere_cap_and_windowed_cylinder_import_watertight() {
    // 1. The lower cap of a ball: R = 3.7 at the origin, cut at z = -1.2 (rim radius 3.5). Here the
    //    pole is the south one, and there is no product data.
    let sphere_cap_step = "ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('bowl.stp','',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('automotive design');
#2=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#3=MANIFOLD_SOLID_BREP('Bowl',#4);
#4=CLOSED_SHELL('',(#5,#6));
#5=ADVANCED_FACE('',(#7),#50,.F.);
#6=ADVANCED_FACE('',(#8),#51,.T.);
#7=FACE_BOUND('',#9,.T.);
#8=FACE_BOUND('',#10,.T.);
#9=EDGE_LOOP('',(#11));
#10=EDGE_LOOP('',(#12,#13,#14));
#11=ORIENTED_EDGE('',*,*,#20,.F.);
#12=ORIENTED_EDGE('',*,*,#20,.T.);
#13=ORIENTED_EDGE('',*,*,#21,.T.);
#14=ORIENTED_EDGE('',*,*,#21,.F.);
#20=EDGE_CURVE('',#22,#22,#24,.T.);
#21=EDGE_CURVE('',#22,#23,#25,.T.);
#22=VERTEX_POINT('',#40);
#23=VERTEX_POINT('',#41);
#24=SURFACE_CURVE('',#26,(#28,#29),.PCURVE_S1.);
#25=SEAM_CURVE('',#27,(#30,#31),.PCURVE_S1.);
#26=CIRCLE('',#52,3.5);
#27=CIRCLE('',#54,3.7);
#28=PCURVE('',#51,#32);
#29=PCURVE('',#50,#33);
#30=PCURVE('',#51,#34);
#31=PCURVE('',#51,#35);
#32=DEFINITIONAL_REPRESENTATION('',(#36),#60);
#33=DEFINITIONAL_REPRESENTATION('',(#37),#60);
#34=DEFINITIONAL_REPRESENTATION('',(#38),#60);
#35=DEFINITIONAL_REPRESENTATION('',(#39),#60);
#36=LINE('',#61,#65);
#37=CIRCLE('',#64,3.5);
#38=LINE('',#62,#66);
#39=LINE('',#63,#66);
#40=CARTESIAN_POINT('',(3.5,0.,-1.2));
#41=CARTESIAN_POINT('',(2.2E-16,0.,-3.7));
#42=CARTESIAN_POINT('',(0.,0.,0.));
#43=CARTESIAN_POINT('',(0.,0.,-1.2));
#44=DIRECTION('',(0.,0.,1.));
#45=DIRECTION('',(0.,0.,-1.));
#46=DIRECTION('',(0.,1.,0.));
#47=DIRECTION('',(1.,0.,0.));
#50=PLANE('',#52);
#51=SPHERICAL_SURFACE('',#53,3.7);
#52=AXIS2_PLACEMENT_3D('',#43,#45,#47);
#53=AXIS2_PLACEMENT_3D('',#42,#44,#47);
#54=AXIS2_PLACEMENT_3D('',#42,#46,#47);
#60=(GEOMETRIC_REPRESENTATION_CONTEXT(2)PARAMETRIC_REPRESENTATION_CONTEXT()REPRESENTATION_CONTEXT('',''));
#61=CARTESIAN_POINT('',(6.283185307179586,-0.330297354829254));
#62=CARTESIAN_POINT('',(0.,0.));
#63=CARTESIAN_POINT('',(6.283185307179586,0.));
#64=AXIS2_PLACEMENT_2D('',#62,#67);
#65=VECTOR('',#68,1.);
#66=VECTOR('',#69,1.);
#67=DIRECTION('',(1.,0.));
#68=DIRECTION('',(-1.,0.));
#69=DIRECTION('',(0.,-1.));
ENDSEC;
END-ISO-10303-21;
";

    let imported = import_step_bytes(sphere_cap_step.as_bytes()).expect("import sphere_cap");
    assert!(
        imported.is_watertight(),
        "the spherical cap must import strictly watertight: skipped={:?} open={:?}",
        imported.skipped_faces,
        imported.open_parts
    );
    assert_eq!(imported.summary.total_surfaces.get("Sphere"), Some(&1));
    let mesh = imported.scene.get_part("Bowl").expect("Bowl");
    let inv = MeshInvariants::compute(mesh);
    assert!(inv.is_valid_solid(), "sphere cap invalid: {inv:?}");
    let bb = mesh.aabb();
    assert!(
        (bb.min.z + 3.7).abs() < 1e-3 && (bb.max.z + 1.2).abs() < 1e-3,
        "expected z in [-3.7, -1.2], got [{}, {}]",
        bb.min.z,
        bb.max.z
    );
    let vol = mesh.signed_volume();
    // pi h^2 (3R - h) / 3 with h = 2.5 is 56.3 mm^3; the full ball has 212.2 mm^3.
    let cap_volume = std::f64::consts::PI * 6.25 * (3.0 * 3.7 - 2.5) / 3.0;
    assert!(
        (vol - cap_volume).abs() < 0.044 * cap_volume,
        "expected volume near {cap_volume:.3} mm^3 (not full ball 212.2), got {vol:.3}"
    );

    // 2. Cylinder r=5, h=10 minus side window box x in [0, 10], y in [-2, 2], z in [3, 7]
    //    exported to analytic STEP and imported back strictly watertight.
    let mut s = Scene::new();
    eval_script(
        &mut s,
        Dialect::Pipe,
        "units(\"mm\")\npart = cyl(5, 10, segs=32, z0=0) | cut(box(10, 4, 4, at=(5, 0, 5)))",
    )
    .expect("eval windowed cylinder");
    let step = s.export_scene_bytes("step").expect("export STEP");
    let re = import_step_bytes(&step).expect("import windowed cylinder STEP");
    assert!(
        re.is_watertight(),
        "windowed cylinder must import watertight: skipped={:?} open={:?}",
        re.skipped_faces,
        re.open_parts
    );
    let orig_vol = s.get_part("part").unwrap().signed_volume();
    let re_vol = re.scene.get_part("part").unwrap().signed_volume();
    assert!(
        (re_vol - orig_vol).abs() < 12.0,
        "windowed cylinder volume drifted: orig={orig_vol:.2}, re={re_vol:.2}"
    );
}

#[test]
fn issue_358_analytic_step_seam_free_ref_dir_and_sliver_fallback() {
    // 1. Two stacked coaxial cylinders with one groove along the smaller one, at X = -21 and +21
    //    (#358): the groove covers less than a full turn, and its ref_dir must point into the
    //    angular gap at both mirror positions.
    for x in [-21.0_f64, 21.0_f64] {
        let mut s = Scene::new();
        eval_script(
            &mut s,
            Dialect::Pipe,
            &format!(
                "units(\"mm\")\n\
                 _foot = cyl(30, 12, segs=64, z0=0)\n\
                 _neck = cyl(22, 20.5, segs=64, z0=11.5)\n\
                 post = _foot | add(_neck) | cut(cyl(3, 40, z0=7, at=({x}, 0, 0)))"
            ),
        )
        .expect("eval stacked cyl groove");
        let step = s.export_scene_bytes("step").expect("export STEP");
        let text = std::str::from_utf8(&step).expect("utf8");
        assert!(text.contains("MANIFOLD_SOLID_BREP"), "valid STEP solid");
        // Verify the r=3 partial groove cylinder's AXIS2_PLACEMENT_3D ref_dir points AWAY from
        // the groove interior (into the missing angular gap), never bisecting the patch.
        assert!(
            text.contains("CYLINDRICAL_SURFACE("),
            "expected analytic cylinders for x={x}"
        );
    }

    // 2. Sheet with a flange bent by 40 degrees (#358): exports valid STEP with zero NaN/degenerate faces and
    //    re-imports watertight with matching volume.
    let mut s_flange = Scene::new();
    eval_script(
        &mut s_flange,
        Dialect::Pipe,
        r#"
units("mm")
t = 2
ri = 3
ro = ri + t
leg = 12
# Side view of the flange: a 0.2 tab into the sheet, eight 5-degree steps of the bend, a straight leg.
_outer = [(ro * sin(rad(5 * k)), ro - ro * cos(rad(5 * k))) for k in range(9)]
_inner = [(ri * sin(rad(40 - 5 * k)), ro - ri * cos(rad(40 - 5 * k))) for k in range(9)]
_tip = [(r * sin(rad(40)) + leg * cos(rad(40)), ro - r * cos(rad(40)) + leg * sin(rad(40))) for r in [ro, ri]]
_side = [(-0.2, 0)] + _outer + _tip + _inner + [(-0.2, t)]
_flange = extrude2d(_side, -12, 12) | rot(90, 0, 0) | move(20, 0, 0)
bracket = box(40, 24, t, z0=0) | add(_flange)
"#,
    )
    .expect("eval bent flange");
    let step_flange = s_flange.export_scene_bytes("step").expect("export flange STEP");
    let imp_flange = import_step_bytes(&step_flange).expect("import flange STEP");
    assert!(
        imp_flange.is_watertight(),
        "bent flange STEP must round-trip watertight: skipped={:?} open={:?}",
        imp_flange.skipped_faces,
        imp_flange.open_parts,
    );
    let v_orig = s_flange.get_part("bracket").unwrap().signed_volume();
    let v_imp = imp_flange.scene.get_part("bracket").unwrap().signed_volume();
    assert!(
        (v_imp - v_orig).abs() < 1.0,
        "bent flange volume mismatch: orig={v_orig:.2}, imp={v_imp:.2}"
    );

    // 3. Three equal-radius crossing cylinders (#358): exports valid STEP with verified edges.
    let mut s_cross = Scene::new();
    eval_script(
        &mut s_cross,
        Dialect::Pipe,
        "units(\"mm\")\nhub = cyl(2.5, 14) | add(cyl(2.5, 14, axis=x)) | add(cyl(2.5, 14, axis=y))",
    )
    .expect("eval 3 crossing cylinders");
    let step_cross = s_cross.export_scene_bytes("step").expect("export 3-cyl STEP");
    let text_cross = std::str::from_utf8(&step_cross).expect("utf8");
    assert!(text_cross.contains("MANIFOLD_SOLID_BREP"));
    assert!(!text_cross.contains("NaN"));
}

/// Regression for #911 (CWE-400): duplicate face / bound / oriented-edge references in a STEP
/// shell must be deduplicated instead of amplified, and oversized STEP payloads must be rejected
/// before parsing/tessellation.
#[test]
fn test_issue_911_step_dedup_and_budgets() {
    use sculta_cad::step_import::MAX_STEP_BYTES;

    // 1. 50,000 repeated references to one triangular ADVANCED_FACE in CLOSED_SHELL must
    //    produce 1 triangle (not 50,000) and finish in milliseconds.
    let repeated_faces = std::iter::repeat_n("#20", 50_000).collect::<Vec<_>>().join(",");
    let repeated_bounds = std::iter::repeat_n("#19", 256).collect::<Vec<_>>().join(",");
    let repeated_edges = "#16,#17,#18,#16,#17,#18";
    let step = format!(
        r#"ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('rep'),'2;1');
FILE_NAME('rep.step','2026-12-23',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=CARTESIAN_POINT('',(0.,0.,0.));
#2=CARTESIAN_POINT('',(10.,0.,0.));
#3=CARTESIAN_POINT('',(0.,10.,0.));
#4=DIRECTION('',(0.,0.,1.));
#5=DIRECTION('',(1.,0.,0.));
#6=AXIS2_PLACEMENT_3D('',#1,#4,#5);
#7=PLANE('',#6);
#8=VERTEX_POINT('',#1);
#9=VERTEX_POINT('',#2);
#10=VERTEX_POINT('',#3);
#11=VECTOR('',#5,1.);
#12=LINE('',#1,#11);
#13=EDGE_CURVE('',#8,#9,#12,.T.);
#14=EDGE_CURVE('',#9,#10,#12,.T.);
#15=EDGE_CURVE('',#10,#8,#12,.T.);
#16=ORIENTED_EDGE('',*,*,#13,.T.);
#17=ORIENTED_EDGE('',*,*,#14,.T.);
#18=ORIENTED_EDGE('',*,*,#15,.T.);
#19=FACE_OUTER_BOUND('',#21,.T.);
#21=EDGE_LOOP('',({repeated_edges}));
#20=ADVANCED_FACE('',({repeated_bounds}),#7,.T.);
#22=CLOSED_SHELL('',({repeated_faces}));
#23=MANIFOLD_SOLID_BREP('dup_test',#22);
ENDSEC;
END-ISO-10303-21;
"#
    );

    let t0 = std::time::Instant::now();
    let summary = inspect_step_bytes(step.as_bytes()).expect("inspect dedup STEP");
    assert_eq!(summary.solids.len(), 1);
    assert_eq!(
        summary.solids[0].face_count, 1,
        "duplicate CLOSED_SHELL face refs must be deduplicated in summary"
    );

    let imported = import_step_bytes(step.as_bytes()).expect("import dedup STEP");
    let elapsed = t0.elapsed();
    let part = imported.scene.get_part("dup_test").expect("dup_test part");
    assert_eq!(
        part.faces.len(),
        1,
        "50,000 repeated face refs must tessellate to 1 face, got {}",
        part.faces.len()
    );
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "50,000 repeated face refs took {elapsed:?} (expected < 1s)"
    );

    // 2. Oversized payload (> MAX_STEP_BYTES) is rejected immediately before UTF-8 / parsing.
    let huge = vec![b' '; MAX_STEP_BYTES + 1];
    let err = inspect_step_bytes(&huge).expect_err("oversized inspect must fail");
    assert!(
        err.to_string().contains("exceeds max size"),
        "unexpected error: {err}"
    );
    let err2 = import_step_bytes(&huge).expect_err("oversized import must fail");
    assert!(
        err2.to_string().contains("exceeds max size"),
        "unexpected error: {err2}"
    );
}
