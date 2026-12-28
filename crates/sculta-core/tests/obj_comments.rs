use sculta_core::import::{read_obj_bytes, read_obj_parts};

#[test]
fn comments_may_follow_any_record() {
    let obj = b"# a triangle\nv 0 0 0\nv 1 0 0 # right corner\nv 0 1 0\nf -3 -2 -1 # all of it\n";
    let mesh = read_obj_bytes(obj).unwrap();
    assert_eq!((mesh.verts.len(), mesh.faces.len()), (3, 1));
}

#[test]
fn a_trailing_backslash_continues_a_record() {
    // The backslash in the first comment is part of the comment and joins nothing.
    let obj = "v 0 0 0 # origin \\\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 \\\n -3 -2 \\\n -1 # closes the quad\n";
    for text in [obj.to_owned(), obj.replace('\n', "\r\n")] {
        let mesh = read_obj_bytes(text.as_bytes()).unwrap();
        assert_eq!(mesh.faces.len(), 1);
        assert_eq!(mesh.faces[0].verts.as_slice(), [0, 1, 2, 3]);
    }

    let split_vertex = read_obj_bytes(b"v 0 0 0\nv 1 0 \\\n0\nv 0 1 0\nf 1 2 3\n").unwrap();
    assert_eq!(split_vertex.verts.len(), 3);
}

#[test]
fn a_continuation_at_the_end_of_the_file_is_an_error() {
    let error = read_obj_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 \\").unwrap_err();
    assert!(error.contains("OBJ unfinished line continuation"), "{error}");
}

#[test]
fn the_part_reader_joins_continued_records() {
    let obj = "o left\\\n  wing # two words\nv 0 0 \\\n0\nv 2 0 0\nv 2 3 0\nv 0 3 0\nf 1\\\n2 \\\n\\\n 3 4\n";
    for text in [obj.to_owned(), obj.replace('\n', "\r\n")] {
        let parts = read_obj_parts(text.as_bytes()).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].0, "left_wing");
        assert_eq!(parts[0].1.faces[0].verts.as_slice(), [0, 1, 2, 3]);
    }

    for end in ["\\", "\\\n"] {
        let error = read_obj_parts(format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 {end}").as_bytes()).unwrap_err();
        assert!(error.contains("OBJ unfinished line continuation"), "{error}");
    }
}
