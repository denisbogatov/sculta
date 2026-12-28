use sculta_core::export::{
    export_mesh_bytes, export_mesh_bytes_with_unit, write_3mf_bytes, write_3mf_bytes_with_unit,
    write_glb_bytes_with_unit, write_scene_glb_bytes_with_unit, write_step_bytes,
    write_step_bytes_with_unit,
};
use sculta_core::primitives::make_box;
use sculta_core::{PolyMesh, Scene, Unit};

/// The sides of [`slab`], in whatever unit a test gives them.
const SLAB: [f64; 3] = [100.0, 50.0, 20.0];

fn slab() -> PolyMesh {
    let [length, width, height] = SLAB;
    make_box(length, width, height, 1)
}

/// A file as text, one character per byte. All that the tests look for is ASCII.
fn text(file: &[u8]) -> String {
    file.iter().map(|&byte| char::from(byte)).collect()
}

#[test]
fn the_unit_of_a_3mf_changes_its_label_and_nothing_else() {
    // The archive is not compressed, so its model part can be read in place.
    let model_in = |unit: Unit| {
        let archive = write_3mf_bytes_with_unit(&slab(), unit).unwrap_or_else(|e| panic!("{unit}: {e}"));
        let archive = text(&archive);
        let (from, to) = (archive.find("<model ").expect("a model"), archive.find("</model>").expect("its end"));
        archive[from..to].to_owned()
    };
    let metres = model_in(Unit::Meter);
    let mut corners = 0;
    for tag in metres.split('<').filter(|tag| tag.starts_with("vertex ")) {
        // The values of x, y and z are the quoted pieces.
        for (value, side) in tag.split('"').skip(1).step_by(2).zip(SLAB) {
            let value: f64 = value.parse().unwrap_or_else(|e| panic!("<{tag}: {e}"));
            assert!((value.abs() - side / 2.0).abs() < 1e-9, "<{tag}");
        }
        corners += 1;
    }
    assert_eq!(corners, 8);

    let label = |name: &str| format!("<model unit=\"{name}\"");
    assert!(metres.starts_with(&label("meter")), "{:.60}", metres);
    for (name, unit) in [
        ("foot", Unit::Foot),
        ("inch", Unit::Inch),
        ("centimeter", Unit::Centimeter),
        ("millimeter", Unit::Millimeter),
        ("micron", Unit::Micrometer),
    ] {
        assert_eq!(model_in(unit), metres.replacen(&label("meter"), &label(name), 1), "{name}");
    }
}

#[test]
fn step_declares_its_length_unit_and_accuracy() {
    let step = |unit| text(&write_step_bytes_with_unit(&slab(), unit).unwrap());
    for (unit, prefix) in [
        (Unit::Meter, "$"),
        (Unit::Centimeter, ".CENTI."),
        (Unit::Millimeter, ".MILLI."),
        (Unit::Micrometer, ".MICRO."),
    ] {
        let file = step(unit);
        let line = file.lines().find(|l| l.starts_with("#9=")).expect("entity #9");
        assert!(
            line.contains("LENGTH_UNIT()") && line.contains(&format!("SI_UNIT({prefix},.METRE.)")),
            "{line}"
        );
        assert!(file.contains("CARTESIAN_POINT('',(50.00000000,25.00000000,10.00000000))"), "{prefix}");
    }
    for (unit, name, millimetres) in [(Unit::Inch, "INCH", "25.4"), (Unit::Foot, "FOOT", "304.8")] {
        let file = step(unit);
        for line in [
            format!("#9=(CONVERSION_BASED_UNIT('{name}',#14)LENGTH_UNIT()NAMED_UNIT(#15));"),
            format!("#14=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({millimetres}),#16);"),
            "#16=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));".to_owned(),
        ] {
            assert!(file.lines().any(|l| l == line), "{name}: no line {line}");
        }
    }
    for (unit, accuracy) in [(Unit::Millimeter, "1.000000E-3"), (Unit::Meter, "1.000000E-6")] {
        let want = format!("LENGTH_MEASURE({accuracy}),#9,'distance_accuracy_value'");
        assert!(step(unit).contains(&want), "{want}");
    }
}

#[test]
fn exports_without_a_unit_mean_metres() {
    use sculta_core::render::render_blueprint_svg_string_with_unit;
    let tray = make_box(64.0, 36.0, 12.0, 1);
    assert_eq!(Unit::Meter, Scene::new().unit, "a new scene is in metres");
    for format in ["step", "3mf", "stl", "obj", "glb"] {
        let [implied, stated] = [
            export_mesh_bytes(&tray, format),
            export_mesh_bytes_with_unit(&tray, format, Unit::Meter),
        ]
        .map(|bytes| bytes.unwrap_or_else(|e| panic!("{format}: {e}")));
        assert!(implied == stated, "{format} differs when metres are stated");
    }
    // The two formats that name a unit do so in the plain writers too.
    let step_file = text(&write_step_bytes(&tray).expect("STEP"));
    let unit_entity = "#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));";
    assert_eq!(step_file.lines().filter(|l| *l == unit_entity).count(), 1);
    assert_eq!(text(&write_3mf_bytes(&tray).expect("3MF")).matches("<model unit=\"meter\"").count(), 1);

    // A blueprint labels lengths and volume in the unit that it is given.
    let sheet = render_blueprint_svg_string_with_unit(&tray, "tray", Unit::Millimeter).expect("blueprint");
    for label in ["64.000 mm", "mm^3"] {
        assert!(sheet.contains(label), "the sheet lacks {label}");
    }
    assert!(!sheet.contains("64.000 m<"), "a length in millimetres is labelled as metres");
}

#[test]
fn an_fbx_export_names_the_glb_route() {
    let m = slab();
    let mut scene = Scene::new();
    scene.set_part("slab", slab()).expect("the slab is a valid part");
    let path = std::env::temp_dir().join(format!("sculta_fbx_route_{}.FBX", std::process::id()));
    let errors = [
        export_mesh_bytes(&m, "fbx").err(),
        sculta_core::export::export_mesh(&m, &path).err(),
        scene.export_scene_bytes("fbx").err().map(|e| e.to_string()),
        scene.export_scene_path(&path).err().map(|e| e.to_string()),
    ];
    assert!(!path.exists(), "no file is written for an unsupported extension");
    for (site, e) in errors.into_iter().enumerate() {
        let e = e.unwrap_or_else(|| panic!("export site {site} accepted .fbx"));
        assert!(e.contains("(supported: .glb") && e.contains("export .glb and convert it in Blender"), "site {site}: {e}");
    }
    let e = export_mesh_bytes(&m, "iges").err().unwrap_or_default();
    assert!(e.contains("(supported: .glb") && !e.contains("Blender"), "other extensions keep the plain list: {e}");
}

fn glb_json(glb: &[u8]) -> serde_json::Value {
    let jlen = u32::from_le_bytes(glb[12..16].try_into().expect("JSON chunk length")) as usize;
    serde_json::from_slice(&glb[20..20 + jlen]).expect("valid glb json")
}

/// Size of the first accessor (the positions of the first primitive), in glTF axes.
fn glb_extents(glb: &[u8]) -> [f64; 3] {
    let gltf = glb_json(glb);
    let min = gltf["accessors"][0]["min"]
        .as_array()
        .expect("accessor min array");
    let max = gltf["accessors"][0]["max"]
        .as_array()
        .expect("accessor max array");
    [0, 1, 2].map(|k| {
        max[k].as_f64().expect("max coord") - min[k].as_f64().expect("min coord")
    })
}

#[test]
fn single_part_glb_preserves_the_selected_name_in_bytes_and_on_disk() {
    let mut scene = Scene::new();
    let first = "first \"part\"";
    scene.set_part(first, slab()).unwrap();
    scene.set_part("last", slab()).unwrap();

    let path = std::env::temp_dir().join(format!("sculta-named-part-{}.glb", std::process::id()));
    for (part, name) in [(None, "last"), (Some(first), first)] {
        let bytes = scene.export_part_glb_bytes(part).unwrap();
        let json = glb_json(&bytes);
        assert_eq!(json["nodes"][0]["name"], name);
        assert_eq!(json["meshes"][0]["name"], name);

        scene.export(&path, part).unwrap();
        let file_bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(file_bytes, bytes);
    }
}

#[test]
fn single_part_glb_keeps_its_name_when_an_export_pivot_moves_the_node() {
    let mut scene = Scene::new();
    scene.export_settings.pivot = sculta_core::Pivot::Base;
    let mut raised = slab();
    for v in raised.verts.iter_mut() {
        v.z += 40.0;
    }
    scene.set_part("lid", raised).unwrap();

    let bytes = scene.export_part_glb_bytes(None).unwrap();
    let json = glb_json(&bytes);
    assert_eq!(json["nodes"][0]["name"], "lid");
    assert!(json["nodes"][0]["translation"].is_array(), "the pivot should translate the node: {}", json["nodes"][0]);

    let path = std::env::temp_dir().join(format!("sculta-named-pivot-part-{}.glb", std::process::id()));
    scene.export(&path, Some("lid")).unwrap();
    let file_bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(file_bytes, bytes);
}


#[test]
fn glb_positions_are_metres() {
    let extents = |unit| glb_extents(&write_glb_bytes_with_unit(&slab(), true, unit).unwrap());
    for (got, want) in extents(Unit::Millimeter).into_iter().zip([0.1, 0.02, 0.05]) {
        assert!((got - want).abs() < 1e-6, "mm: {got} != {want}");
    }
    assert!((extents(Unit::Inch)[0] - 2.54).abs() < 1e-5);
    assert!((extents(Unit::Meter)[0] - 100.0).abs() < 1e-4);
}

#[test]
fn unitless_formats_keep_model_numbers() {
    let m = slab();
    let stl = export_mesh_bytes_with_unit(&m, "stl", Unit::Millimeter).unwrap();
    assert_eq!(stl, export_mesh_bytes(&m, "stl").unwrap());
    let obj = text(&export_mesh_bytes_with_unit(&m, "obj", Unit::Millimeter).unwrap());
    assert!(obj.lines().any(|l| l.starts_with("v 50") || l.starts_with("v -50")));
}

#[test]
fn a_scene_exports_in_its_unit() {
    let dir = std::env::temp_dir();
    for (unit, short, metres, in_3mf, in_step) in [
        (Unit::Millimeter, "mm", 1e-3, "\"millimeter\"", "SI_UNIT(.MILLI.,.METRE.)"),
        (Unit::Centimeter, "cm", 1e-2, "\"centimeter\"", "SI_UNIT(.CENTI.,.METRE.)"),
    ] {
        let mut scene = Scene::new();
        scene.unit = unit;
        scene.set_part("case", slab()).expect("a box");
        let summary = scene.observe(0.0, None).text;
        assert!(summary.contains(&format!("unit={short}")), "{summary}");

        // A loose mesh is written as if the caller had named the unit of the scene.
        for format in ["3mf", "step", "stl", "obj"] {
            let by_scene = scene.export_mesh_bytes(&slab(), format).expect("export through the scene");
            let by_unit = export_mesh_bytes_with_unit(&slab(), format, unit).expect("export with a unit");
            assert!(by_scene == by_unit, "{format} in {short}");
        }
        let glb = scene.export_mesh_bytes(&slab(), "glb").expect("GLB through the scene");
        for (got, side) in glb_extents(&glb).into_iter().zip([SLAB[0], SLAB[2], SLAB[1]]) {
            assert!((got - side * metres).abs() < 1e-6, "{side} {short} is {got} m");
        }
        // The file of a stored part names the unit too.
        for (format, declared) in [("3mf", format!("<model unit={in_3mf}")), ("step", in_step.to_owned())] {
            let path = dir.join(format!("sculta-unit-{short}-{}.{format}", std::process::id()));
            scene.export(&path, None).expect("export to disk");
            let file = std::fs::read(&path).expect("the exported file");
            std::fs::remove_file(&path).expect("remove the exported file");
            assert!(text(&file).contains(&declared), "{format} lacks {declared}");
        }
    }
}

#[test]
fn undo_and_rollback_bring_the_unit_back() {
    let mut scene = Scene::new();
    scene.set_part("case", slab()).expect("a box");
    // glTF is always in metres, so the length of the box there tells which unit is in force.
    let metres = |scene: &Scene| glb_extents(&scene.export_scene_bytes("glb").expect("GLB"))[0];
    let expect = |scene: &Scene, unit: Unit, length: f64| {
        assert_eq!(scene.unit, unit);
        let got = metres(scene);
        assert!((got / length - 1.0).abs() < 1e-6, "{unit}: {got} m, not {length} m");
    };

    scene.unit = Unit::Centimeter;
    scene.checkpoint("drawn in cm");
    expect(&scene, Unit::Centimeter, 1.0);
    scene.push_undo();
    scene.unit = Unit::Foot;
    expect(&scene, Unit::Foot, 30.48);
    scene.undo().expect("one step to undo");
    expect(&scene, Unit::Centimeter, 1.0);
    scene.unit = Unit::Millimeter;
    expect(&scene, Unit::Millimeter, 0.1);
    scene.rollback("drawn in cm").expect("the checkpoint");
    expect(&scene, Unit::Centimeter, 1.0);
}

#[test]
fn scene_glb_scales_positions_and_node_translations() {
    let part = std::sync::Arc::new(slab());
    let nodes = [("slab", &part, [1000.0, 0.0, 0.0])];
    let glb = write_scene_glb_bytes_with_unit(&nodes, true, Unit::Millimeter).unwrap();
    assert!((glb_extents(&glb)[0] - 0.1).abs() < 1e-6);
    let x = glb_json(&glb)["nodes"][0]["translation"][0].as_f64().unwrap();
    assert!((x - 1.0).abs() < 1e-6, "{x}");
}

#[test]
fn glb_assets_arrive_in_the_scene_unit_and_unitless_assets_unscaled() {
    // Load an asset into a scene in `unit` and compare its sides with those of the slab.
    let assert_loads_scaled = |unit: Unit, format: &str, asset: Vec<u8>, factor: f64| {
        let mut scene = Scene::new();
        scene.unit = unit;
        let name = format!("part.{format}");
        scene.insert_asset(name.as_str(), asset);
        let loaded = scene.load_asset_mesh(&name).unwrap_or_else(|e| panic!("{name} into {unit}: {e}"));
        for (got, side) in loaded.aabb().size().to_array().into_iter().zip(SLAB) {
            assert!((got / (side * factor) - 1.0).abs() < 1e-6, "{name} into {unit}: {got} for {side} x {factor}");
        }
    };
    let metres_per = [(Unit::Millimeter, 1e-3), (Unit::Inch, 0.0254), (Unit::Meter, 1.0)];
    for (into, scene_metres) in metres_per {
        for (from, asset_metres) in metres_per {
            let glb = export_mesh_bytes_with_unit(&slab(), "glb", from).expect("GLB");
            assert_loads_scaled(into, "glb", glb, asset_metres / scene_metres);
        }
        for format in ["stl", "obj"] {
            assert_loads_scaled(into, format, export_mesh_bytes(&slab(), format).expect(format), 1.0);
        }
    }
}
