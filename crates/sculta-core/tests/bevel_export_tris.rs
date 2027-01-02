use sculta_core::boolean::{boolean_op, BoolOp};
use sculta_core::export::export_mesh_bytes;
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::ops::bevel_edges;
use sculta_core::primitives::{make_box, make_cylinder};
use sculta_core::print_facets::refine_curved_facets;
use sculta_core::selector::EdgeSelector;
use sculta_core::PolyMesh;

fn u32_at(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes")) as usize
}

/// The number of triangles in an exported file, taken from the part of the format that says so.
fn triangles_in(format: &str, file: &[u8]) -> usize {
    let text = || String::from_utf8_lossy(file);
    match format {
        // The header states the count, and the length of the file has to agree.
        "stl" => {
            let stated = u32_at(file, 80);
            assert_eq!(file.len(), 84 + 50 * stated, "50 bytes for each triangle");
            stated
        }
        // An n-gon is n - 2 triangles.
        "obj" => {
            let (mut corners, mut polygons) = (0, 0);
            for record in text().lines().filter(|record| record.starts_with("f ")) {
                corners += record.split(' ').skip(1).filter(|corner| !corner.is_empty()).count();
                polygons += 1;
            }
            corners - 2 * polygons
        }
        // Our archives are not compressed. Only triangles have an attribute v3.
        "3mf" => text().split(" v3=\"").count() - 1,
        "glb" => {
            let end = 20 + u32_at(file, 12);
            let doc: serde_json::Value = serde_json::from_slice(&file[20..end]).expect("GLB JSON");
            let list = |value: &serde_json::Value| value.as_array().cloned().expect("a JSON array");
            let corners = list(&doc["meshes"]).into_iter().flat_map(|mesh| list(&mesh["primitives"])).map(|part| {
                assert!(matches!(part["mode"].as_u64(), None | Some(4)), "not a list of triangles: {part}");
                let indices = part["indices"].as_u64().expect("an indexed primitive");
                doc["accessors"][indices as usize]["count"].as_u64().expect("count")
            });
            corners.sum::<u64>() as usize / 3
        }
        other => panic!("no counter for {other}"),
    }
}

/// Solids with straight, round, concave and stepped edges.
fn props() -> [(&'static str, PolyMesh); 4] {
    let block = |z| make_box(3.0, 2.4, z, 1);
    let mut boss = make_box(1.4, 1.2, 0.8, 2);
    boss.translate(Vec3::new(0.2, 0.0, 0.7));
    let bored = boolean_op(&block(1.2), &make_cylinder(0.6, 3.0, 28, 2), BoolOp::Difference, None, 3);
    let stepped = boolean_op(&block(0.8), &boss, BoolOp::Union, None, 3);
    [
        ("drum", make_cylinder(1.3, 1.6, 36, 1)),
        ("stepped block", stepped.expect("block with a boss")),
        ("bored block", bored.expect("block with a hole")),
        ("block", block(1.8)),
    ]
}

/// Every format must hold as many triangles as the invariants count for `mesh`, or for its
/// refined version in the case of 3MF.
fn assert_same_count_in_every_format(mesh: &PolyMesh, what: &str) {
    let solid = MeshInvariants::compute(mesh);
    assert!(solid.is_valid_solid(), "{what}: {}", solid.summary_line("bevelled"));
    let written = ["glb", "3mf", "obj", "stl"].map(|format| {
        let file = export_mesh_bytes(mesh, format).unwrap_or_else(|e| panic!("{what}, {format}: {e}"));
        (format, triangles_in(format, &file))
    });
    // These meshes are in metres.
    let printed = MeshInvariants::compute(&refine_curved_facets(mesh, 1000.0));
    assert!(printed.is_valid_solid(), "{what}: {}", printed.summary_line("refined"));
    let expected = |format| if format == "3mf" { printed.tris } else { solid.tris };
    assert!(
        written.iter().all(|&(format, count)| count == expected(format)),
        "{what}: {written:?}, not {} ({} in 3mf)",
        solid.tris,
        printed.tris
    );
}

#[test]
fn exporters_write_exactly_the_triangles_of_a_bevelled_prop() {
    let rims = [EdgeSelector::OuterRim, EdgeSelector::BottomRim, EdgeSelector::TopRim];
    let wide = [EdgeSelector::Sharp { min_deg: 50.0 }, EdgeSelector::Vertical, EdgeSelector::All];
    let mut without_edges = Vec::new();
    for (name, prop) in props() {
        for edges in rims.iter().chain(&wide) {
            if edges.select(&prop).is_empty() {
                without_edges.push((name, format!("{edges:?}")));
                continue;
            }
            for segments in [3, 1, 2] {
                let what = format!("{name}, {edges:?} in {segments} segments");
                match bevel_edges(&prop, edges, 0.07, segments, 10) {
                    Ok(bevelled) => assert_same_count_in_every_format(&bevelled, &what),
                    Err(e) => panic!("{what}: {e}"),
                }
            }
        }
    }
    // The sides of a drum are smooth: at most that one combination has nothing to bevel.
    without_edges.retain(|(name, edges)| (*name, edges.as_str()) != ("drum", "Vertical"));
    assert!(without_edges.is_empty(), "nothing to bevel: {without_edges:?}");
}

#[test]
fn box_bevels_add_a_predictable_number_of_triangles() {
    // The vertical prism path adds four strips. With all edges selected, the six
    // original quads, twelve strips and eight corner patches each contribute triangles.
    let b = make_box(2.0, 2.0, 2.0, 1);
    let tris = |sel: &EdgeSelector, segs: usize| {
        MeshInvariants::compute(&bevel_edges(&b, sel, 0.05, segs, 10).expect("bevel box")).tris
    };
    assert_eq!(MeshInvariants::compute(&b).tris, 12);
    for segs in 1..=3 {
        assert_eq!(tris(&EdgeSelector::Vertical, segs), 12 + 16 * segs, "vertical segs={segs}");
        assert_eq!(
            tris(&EdgeSelector::All, segs),
            12 + 24 * segs + 8 * segs * segs,
            "all segs={segs}"
        );
    }
}
