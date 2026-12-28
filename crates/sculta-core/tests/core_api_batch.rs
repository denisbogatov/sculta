//! Read-only position, normal and frame queries: each returns new data and leaves its input alone.

use sculta_core::boundary::winding_plan;
use sculta_core::box_grid::box_frame;
use sculta_core::deform::{deform_simple, taper_positions, wave_heights, WaveMotion};
use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::PolyMesh;
use sculta_core::primitives::{make_box, make_cylinder, make_sweep};

const UNIT_SQUARE: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

fn box_at(size: [f64; 3], position: [f64; 3]) -> PolyMesh {
    let mut mesh = make_box(size[0], size[1], size[2], 1);
    mesh.translate(Vec3::from_array(position));
    mesh
}

fn mesh_of(verts: &[[f64; 3]], faces: &[&[usize]]) -> PolyMesh {
    let mut mesh = PolyMesh::new();
    mesh.verts = verts.iter().map(|&p| Vec3::from_array(p)).collect();
    for &face in faces {
        mesh.add_face(face.to_vec(), 1, None);
    }
    mesh
}

#[track_caller]
fn assert_near(actual: Vec3, expected: Vec3, tol: f64) {
    let gap = (actual - expected).len();
    assert!(gap <= tol, "{actual:?} is {gap:e} away from {expected:?}");
}

/// Call `query` and check that it did not touch the mesh.
fn unchanged<T>(mesh: &PolyMesh, query: impl FnOnce(&PolyMesh) -> T) -> T {
    let before = serde_json::to_string(mesh).expect("mesh to JSON");
    let result = query(mesh);
    assert_eq!(before, serde_json::to_string(mesh).expect("mesh to JSON"));
    result
}

/// The other scenarios name box corners and faces by number.
#[test]
fn box_numbering() {
    let mesh = make_box(2.0, 2.0, 2.0, 1);
    let low = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    for (v, p) in mesh.verts.iter().enumerate() {
        let [x, y] = low[v % 4];
        assert_eq!(*p, Vec3::new(x, y, if v < 4 { -1.0 } else { 1.0 }));
    }
    let normals = [Vec3::Z, -Vec3::Z, -Vec3::Y, Vec3::Y, -Vec3::X, Vec3::X];
    for (face, normal) in normals.into_iter().enumerate() {
        assert_near(mesh.face_normal(face), normal, 1e-15);
    }
}

#[test]
fn winding_plan_flips_the_odd_faces_of_each_component() {
    let mesh = make_box(1.0, 1.0, 1.0, 1);
    let mut loops: Vec<Vec<usize>> = mesh.faces.iter().map(|f| f.verts.to_vec()).collect();
    loops[2].reverse();
    loops.push(vec![8, 9, 10]);
    loops.push(vec![8, 9, 11]);
    let rings: Vec<&[usize]> = loops.iter().map(Vec::as_slice).collect();

    let plan = winding_plan(&rings).expect("two orientable components");
    assert_eq!(plan.components.len(), 2);
    assert!(plan.components[0].closed);
    assert!(!plan.components[1].closed);
    let mut open_faces = plan.components[1].faces.clone();
    open_faces.sort_unstable();
    assert_eq!(open_faces, [6, 7]);
    let flipped: Vec<usize> = (0..plan.flip.len()).filter(|&f| plan.flip[f]).collect();
    assert_eq!(flipped, [2, 7]);

    let three_on_an_edge: [&[usize]; 3] = [&[0, 1, 2], &[1, 0, 3], &[0, 1, 4]];
    assert!(winding_plan(&three_on_an_edge).is_err());
    let moebius_band: [&[usize]; 3] = [&[0, 1, 3, 2], &[2, 3, 5, 4], &[4, 5, 0, 1]];
    assert!(winding_plan(&moebius_band).is_err());
}

/// Three separate solids that differ in every attribute a shell can carry, as one mesh and apart.
fn three_shells() -> (PolyMesh, [PolyMesh; 3]) {
    let plain = make_box(2.0, 2.0, 2.0, 1);
    let mut printed = box_at([1.0, 3.0, 1.0], [4.0, 0.0, 0.0]);
    printed.smooth_angle_deg = Some(38.0);
    printed.weighted_normals = true;
    let mut painted = make_cylinder(0.5, 2.0, 5, 3);
    painted.translate(Vec3::new(-4.0, 0.0, 1.0));
    painted.smooth_angle_deg = Some(12.5);
    for (i, face) in printed.faces.iter_mut().enumerate() {
        face.uvs = UNIT_SQUARE.map(|[u, v]| [u + i as f32, v]).to_vec();
    }
    for (i, face) in painted.faces.iter_mut().enumerate() {
        face.colors = vec![[0.125 * i as f32, 0.5, 0.75, 1.0]; face.verts.len()];
    }
    let mut all = plain.clone();
    all.append_mesh(&printed);
    all.append_mesh(&painted);
    (all, [plain, printed, painted])
}

#[test]
fn masked_shells_takes_any_shell_back_out_as_it_went_in() {
    let (all, sources) = three_shells();
    let (mut first_vert, mut first_face) = (0, 0);
    for source in &sources {
        let verts = first_vert..first_vert + source.verts.len();
        let faces = first_face..first_face + source.faces.len();
        let mask: Vec<bool> = (0..all.verts.len()).map(|v| verts.contains(&v)).collect();
        let (shell, from_verts, from_faces) =
            unchanged(&all, |m| m.masked_shells(&mask)).expect("one whole shell");
        assert!(from_verts.iter().copied().eq(verts.clone()), "{from_verts:?} is not {verts:?}");
        assert!(from_faces.iter().copied().eq(faces.clone()), "{from_faces:?} is not {faces:?}");
        assert_eq!(shell.verts, source.verts);
        assert_eq!(shell.faces.len(), source.faces.len());
        for (i, (got, want)) in shell.faces.iter().zip(&source.faces).enumerate() {
            assert_eq!((&got.verts, &got.uvs, &got.colors), (&want.verts, &want.uvs, &want.colors));
            assert_eq!(got.lineage, all.faces[faces.start + i].lineage);
            assert_eq!(shell.face_smooth_policy(i), (source.smooth_angle_deg, source.weighted_normals));
        }
        (first_vert, first_face) = (verts.end, faces.end);
    }
}

#[test]
fn masked_shells_refuses_masks_that_are_not_some_of_the_shells() {
    let (mut all, _) = three_shells();
    let n = all.verts.len();
    let select = |len: usize, chosen: &dyn Fn(usize) -> bool| (0..len).map(chosen).collect::<Vec<_>>();
    for (why, mask) in [
        ("nothing", select(n, &|_| false)),
        ("everything", select(n, &|_| true)),
        ("part of the second box", select(n, &|v| (9..16).contains(&v))),
        ("one corner too many", select(n, &|v| v <= 8)),
        ("a mask that is too short", select(n - 1, &|v| v < 8)),
    ] {
        assert!(all.masked_shells(&mask).is_err(), "accepted: {why}");
    }
    // A vertex without faces belongs to no shell. It may stay behind but not be taken along.
    let loose = all.add_vert(Vec3::ZERO);
    assert!(all.masked_shells(&select(n + 1, &|v| v < 8)).is_ok());
    assert!(all.masked_shells(&select(n + 1, &|v| v < 8 || v == loose)).is_err());
}

#[test]
fn bounds_positions_resize_about_an_anchor() {
    let mesh = box_at([2.0, 4.0, 1.0], [3.0, 1.0, -2.0]);
    let anchor = Vec3::new(-0.5, 0.0, 0.0);
    let shift = Vec3::new(0.0, 0.25, 0.0);
    let moved = unchanged(&mesh, |m| m.bounds_positions(anchor, Vec3::new(1.5, 0.5, 1.0), shift))
        .expect("positive scale");
    assert_eq!(moved.len(), mesh.verts.len());
    for (p, q) in mesh.verts.iter().zip(&moved) {
        let x = if p.x < 3.0 { 2.0 } else { 5.0 };
        let y = if p.y < 1.0 { 1.0 } else { 3.0 };
        assert_near(*q, Vec3::new(x, y, p.z), 1e-12);
    }
    assert!(mesh.bounds_positions(anchor, Vec3::new(1.0, 0.0, 1.0), shift).is_err());
}

#[test]
fn taper_positions_narrow_a_post_away_from_the_origin() {
    // A six-sided post from s = -1 to s = 3 on its axis: 4 long, so a factor f scales the
    // section at s by 1 + f s / 4.
    let radius = 1.5;
    let mut post = make_cylinder(radius, 4.0, 6, 1);
    post.translate(Vec3::Z);
    // The turns that carry Z to each axis in a cyclic order of the coordinates.
    let turned = |axis: char| {
        let mut mesh = post.clone();
        for v in &mut mesh.verts {
            *v = match axis {
                'x' => Vec3::new(v.z, v.x, v.y),
                'y' => Vec3::new(v.y, v.z, v.x),
                _ => *v,
            };
        }
        mesh
    };
    for (axis, along) in [('x', Vec3::X), ('y', Vec3::Y), ('z', Vec3::Z)] {
        let mesh = turned(axis);
        for factor in [-0.4, 0.8] {
            let narrowed = unchanged(&mesh, |m| taper_positions(m, axis, factor)).expect("no section vanishes");
            assert_eq!(narrowed, taper_positions(&mesh, axis.to_ascii_uppercase(), factor).expect("capital"));
            for (before, after) in mesh.verts.iter().zip(narrowed) {
                let s = after.dot(along);
                assert_eq!(s.to_bits(), before.dot(along).to_bits(), "{axis}: moved along the axis");
                let (spoke, old_spoke) = (after - along * s, *before - along * s);
                assert!((spoke.len() - radius * (1.0 + factor * s / 4.0)).abs() < 1e-12, "{axis} {factor}");
                assert!(spoke.cross(old_spoke).len() < 1e-12 && spoke.dot(old_spoke) > 0.0, "{axis}: turned");
            }
        }
        // At s = 3 the scale is 0 for a factor of -4/3, and negative below that.
        assert!(taper_positions(&mesh, axis, -1.3).is_ok());
        assert!(taper_positions(&mesh, axis, -1.5).is_err(), "{axis}: inside out at the far end");
    }
    for (mesh, axis, factor) in [(&post, 'q', 0.1), (&post, 'z', f64::NAN), (&PolyMesh::new(), 'z', 0.1)] {
        assert!(taper_positions(mesh, axis, factor).is_err(), "axis {axis}, factor {factor}");
    }
}

#[test]
fn the_taper_operation_keeps_the_near_end_and_widens_towards_the_far_one() {
    // The scale runs from 1 at the lowest coordinate to 1 + f at the highest, about the centre line
    // of the mesh, wherever that is. The mean of its square is 1 + f + f^2 / 3.
    let (size, factor) = ([2.0, 4.0, 1.0], 0.4);
    let block = box_at(size, [3.0, 1.0, 0.0]);
    let wedge = deform_simple(&block, "taper", 'y', 0.0, factor, 4, 2).expect("taper");
    assert!(wedge.verts.len() > block.verts.len(), "no cuts along the axis");
    let solid = MeshInvariants::compute(&wedge);
    assert!(solid.is_valid_solid());
    let volume = size.iter().product::<f64>() * (1.0 + factor + factor * factor / 3.0);
    assert!((solid.volume - volume).abs() < 1e-12, "{} is not {volume}", solid.volume);
    // Undoing that scale puts every vertex back inside the block, and the outermost on its sides.
    let (mut widest, mut tallest) = (0.0f64, 0.0f64);
    for p in &wedge.verts {
        let scale = 1.0 + factor * (p.y + 1.0) / 4.0;
        widest = widest.max(((p.x - 3.0) / scale).abs());
        tallest = tallest.max((p.z / scale).abs());
    }
    assert!((widest - 1.0).abs() < 1e-12 && (tallest - 0.5).abs() < 1e-12, "{widest} x {tallest}");
}

#[test]
fn wave_heights_give_one_bump_or_a_train() {
    // Stations a sixteenth apart across three periods; a bump is four stations wide to each side.
    const HALF: usize = 4;
    let (width, height) = (0.25, 0.02);
    let stations: Vec<Vec3> = (0..=6 * HALF).map(|i| Vec3::new(i as f64 / 16.0, 9.0, -3.0)).collect();
    let run = |offset, width, repeat| wave_heights(&stations, WaveMotion::X, Vec3::ZERO, offset, width, height, repeat);

    // One bump that has travelled two widths: flat, up to the crest, down again, flat.
    let bump = run(2.0 * width, width, false).expect("one bump");
    let crest = 2 * HALF;
    let falloff = |u: f64| (-(1.5 * u).powi(2)).exp();
    assert!((f64::from(bump[crest]) - height * (1.0 - falloff(width))).abs() < 1e-9);
    for (i, &h) in bump.iter().enumerate() {
        let steps = i.abs_diff(crest);
        if steps >= HALF {
            assert_eq!(h, 0.0, "station {i} is outside the bump");
        } else {
            assert_eq!(h, bump[crest - steps], "station {i}: the sides differ");
            assert!(h > bump[crest + steps + 1], "station {i}: not falling away from the crest");
        }
    }

    // A train repeats the same bump every two widths, on both sides of the one that was sent.
    let train = run(2.0 * width, width, true).expect("a train");
    for (i, h) in train.iter().enumerate() {
        assert_eq!(h.to_bits(), bump[HALF + (i + HALF) % (2 * HALF)].to_bits(), "station {i}");
    }

    // A dent is the same shape downwards.
    let dent = wave_heights(&stations, WaveMotion::X, Vec3::ZERO, 2.0 * width, width, -height, false);
    assert!(dent.expect("a dent").iter().zip(&bump).all(|(down, up)| *down == -up));
    for flat in [0.0, -width, f64::NAN] {
        assert!(run(0.0, flat, false).is_err(), "width {flat}");
    }
}

#[test]
fn wave_motion_selects_the_distance() {
    let origin = Vec3::new(1.0, 2.0, 0.0);
    let point = origin + Vec3::new(0.3, 0.4, 7.0);
    let height = |motion, offset| {
        wave_heights(&[point], motion, origin, offset, 0.1, 1.0, false).expect("valid wave")[0]
    };
    // Each motion peaks where the offset equals its own distance, and is flat at the others.
    for (motion, distance) in [(WaveMotion::X, 0.3), (WaveMotion::Y, 0.4), (WaveMotion::XY, 0.5)] {
        assert!(height(motion, distance) > 0.02);
        assert_eq!(height(motion, distance + 0.1001), 0.0);
        assert_eq!(height(motion, distance - 0.1001), 0.0);
    }
}

#[test]
fn vertex_normals_by_area_and_by_ellipsoid() {
    let verts = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]];
    let mut mesh = mesh_of(&verts, &[&[0, 1, 2, 3], &[1, 0, 4]]);

    let by_area = unchanged(&mesh, PolyMesh::area_weighted_vertex_normals).expect("all used");
    let shared = Vec3::new(0.0, 1.0, 6.0).normalized();
    assert_near(by_area[0], shared, 1e-12);
    assert_near(by_area[1], shared, 1e-12);
    assert_near(by_area[2], Vec3::Z, 1e-12);
    assert_near(by_area[4], Vec3::Y, 1e-12);

    let center = Vec3::new(1.0, 1.0, 0.5);
    let radial = unchanged(&mesh, |m| m.radial_vertex_normals(center)).expect("off centre");
    assert_near(radial[2], Vec3::new(9.0, 8.0, -18.0).normalized(), 1e-12);
    assert!(mesh.radial_vertex_normals(Vec3::ZERO).is_err(), "vertex 0 is at the centre");
    assert!(mesh.radial_vertex_normals(Vec3::splat(f64::NAN)).is_err());

    mesh.add_vert(Vec3::new(5.0, 5.0, 5.0));
    assert!(mesh.area_weighted_vertex_normals().is_err(), "a loose vertex has no normal");
}

#[test]
fn skin_link_path_spaces_stations_by_tube_diameter() {
    let verts = [[0.0, 0.0, 0.0], [0.3125, 0.0, 0.0], [0.3125, 0.25, 0.0], [0.0, 0.25, 0.0]];
    let mesh = mesh_of(&verts, &[&[0, 1, 2, 3]]);

    let r = 0.03125;
    let path = unchanged(&mesh, |m| m.skin_link_path([0, 1], r)).expect("a side of the face");
    assert_eq!(path.len(), 7);
    let square = [(-r, -r), (r, -r), (r, r), (-r, r)];
    let tube = make_sweep(&square, &path, false, 1).expect("sweep");
    assert_eq!((tube.verts.len(), tube.faces.len()), (28, 26));

    let back = mesh.skin_link_path([1, 0], 0.020).expect("the same side reversed");
    assert_eq!(back.len(), 9);
    let bits = |p: Vec3| p.to_array().map(f64::to_bits);
    assert_eq!(bits(back[0]), bits(path[6]));
    assert_eq!(bits(back[8]), bits(path[0]));

    assert!(mesh.skin_link_path([0, 2], r).is_err(), "diagonal");
    assert!(mesh.skin_link_path([0, 1], f64::NAN).is_err());
    assert!(mesh.skin_link_path([0, 0], r).is_err());
    assert!(mesh.skin_link_path([0, 9], r).is_err());
}

#[test]
fn skin_link_path_counts_whole_diameters_despite_rounding() {
    // None of these lengths or radii is exact in binary, and some quotients round down.
    for diameters in 1..=40usize {
        let radius = 0.05;
        let end = 0.1 + diameters as f64 * 2.0 * radius;
        let mesh = mesh_of(&[[0.1, 0.0, 0.0], [end, 0.0, 0.0], [0.1, 1.0, 0.0]], &[&[0, 1, 2]]);
        let path = mesh.skin_link_path([0, 1], radius).expect("edge");
        assert_eq!(path.len(), diameters + 2, "{diameters} diameters");
    }
}

#[test]
fn x_segment_transform_lays_the_mesh_along_a_segment() {
    // The X range is [1, 4]. Y and Z are offsets from the segment, whatever the X range is.
    let beam = box_at([3.0, 0.5, 1.0], [2.5, 0.75, -2.0]);
    let start = Vec3::new(-7.0, 11.0, 0.5);
    // Headings with a rational sine and cosine in every quadrant, and segments of several lengths.
    for (heading, length) in [
        (Vec3::new(0.8, 0.6, 0.0), 3.0),
        (Vec3::new(-0.28, 0.96, 0.0), 12.5),
        (Vec3::new(-15.0 / 17.0, -8.0 / 17.0, 0.0), 0.5),
        (Vec3::new(0.0, -1.0, 0.0), 1.0),
    ] {
        let end = start + heading * length;
        let (stretch, degrees, shift) =
            unchanged(&beam, |m| m.x_segment_transform(start, end)).expect("level segment");
        assert!((stretch * 3.0 - length).abs() < 1e-12, "stretch {stretch} for length {length}");
        let (sin, cos) = degrees.to_radians().sin_cos();
        assert_near(Vec3::new(cos, sin, 0.0), heading, 1e-12);

        let left = Vec3::new(-heading.y, heading.x, 0.0);
        for &p in &beam.verts {
            let x = p.x * stretch;
            let placed = Vec3::new(cos * x - sin * p.y, sin * x + cos * p.y, p.z) + shift;
            let along = (placed - start).dot(heading) / length;
            assert!((along - (p.x - 1.0) / 3.0).abs() < 1e-12, "{p:?} is at {along} of the segment");
            assert!(((placed - start).dot(left) - p.y).abs() < 1e-12, "{p:?} is beside the segment");
            assert!((placed.z - start.z - p.z).abs() < 1e-12, "{p:?} is at another height");
        }
    }
    for (why, end) in [
        ("no length", start),
        ("a slope", start + Vec3::new(3.0, 0.0, 0.01)),
        ("an infinite end", Vec3::new(f64::INFINITY, 0.0, start.z)),
    ] {
        assert!(beam.x_segment_transform(start, end).is_err(), "accepted: {why}");
    }
}

#[test]
fn box_frame_turns_the_edges_into_bars_of_known_volume() {
    // A bar is a kite of area w^2 / 2 around its edge, h = w / 2 to each side. The mitred ends take
    // h / 3 off each half of it on average, so an edge of length L gives (w^2 / 2)(L - w / 3), and
    // the twelve edges of an a x b x c box give 2 w^2 (a + b + c) - 2 w^3.
    for (size, width) in [([2.0, 4.0, 8.0], 0.2), ([3.0, 3.0, 3.0], 1.0), ([5.0, 0.75, 1.5], 0.7)] {
        // Neither the order of the panels nor the first corner of a panel may matter.
        for turn in 0..4 {
            let mut panels = box_at(size, [1.0, -2.0, 0.5]);
            panels.faces.rotate_right(turn);
            panels.faces[turn].verts.rotate_right(turn);
            let frame = unchanged(&panels, |m| box_frame(m, width, 2)).expect("bars thinner than the box");
            let bars = MeshInvariants::compute(&frame.mesh);
            assert!(bars.is_valid_solid());
            assert_eq!(bars.genus, 5, "the edge graph of a box has 12 - 8 + 1 loops");
            let volume = 2.0 * width * width * (size.iter().sum::<f64>() - width);
            assert!((bars.signed_volume - volume).abs() < 1e-12, "{} is not {volume}", bars.signed_volume);

            // Each panel is behind eight quads in a row, two of them along each of its sides.
            assert_eq!(frame.source_faces.len(), frame.mesh.faces.len());
            let runs: Vec<(usize, usize)> =
                frame.source_faces.chunk_by(|a, b| a == b).map(|run| (run[0], run.len())).collect();
            assert_eq!(runs, [0, 1, 2, 3, 4, 5].map(|panel| (panel, 8)));
            for (quad, &panel) in frame.mesh.faces.iter().zip(&frame.source_faces) {
                let (middle, normal) = (panels.face_centroid(panel), panels.face_normal(panel));
                let on_panel = quad.verts.iter().filter(|&&v| (frame.mesh.verts[v] - middle).dot(normal).abs() < 1e-12);
                assert_eq!((quad.verts.len(), on_panel.count()), (4, 2), "a quad starts at the opening of its panel");
            }
        }
    }

    let mut panels = make_box(2.0, 4.0, 8.0, 1);
    for width in [2.0, 0.0, -0.1, f64::NAN] {
        assert!(box_frame(&panels, width, 2).is_err(), "width {width}");
    }
    panels.faces[3].verts.reverse();
    assert!(box_frame(&panels, 0.2, 2).is_err(), "a panel faces inward");
}
