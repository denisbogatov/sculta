//! The printability report must not vary between calls. Every standard hash map gets its own seed,
//! so repeating the audit in one process shows an order that comes from a map.
use sculta_core::math::Vec3;
use sculta_core::primitives::make_box;
use sculta_print::{audit_mesh, default_material_for_printer, get_printer, DfmOptions};

#[test]
fn first_floating_island_is_always_the_same() {
    let printer = get_printer("bambu_p1s").expect("printer");
    let material = default_material_for_printer(printer);
    let mut model = make_box(60.0, 60.0, 5.0, 1);
    model.translate(Vec3::new(0.0, 0.0, 2.5));
    for i in 0..6 {
        let mut island = make_box(5.0, 5.0, 5.0, 2);
        island.translate(Vec3::new(-25.0 + 10.0 * f64::from(i), 0.0, 20.0));
        model.append_mesh(&island);
    }
    let report = || {
        let report = audit_mesh(&model, printer, material, &DfmOptions::default());
        serde_json::to_value(&report).expect("report as JSON")
    };
    let first = report();
    let island = first["issues"]
        .as_array()
        .and_then(|issues| issues.iter().find(|i| i["check"] == "floating_islands"))
        .expect("floating islands are reported");
    assert_eq!(island["location_mm"][0], -25.0, "the first island in the mesh: {island}");
    for _ in 1..24 {
        assert_eq!(report(), first);
    }
}
