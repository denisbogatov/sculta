//! Standalone expressions: which ones are refused, and which parts a committed result used up.

use sculta_core::Scene;

/// Error for a bare mesh expression whose geometry nothing would keep. `head` describes a
/// statement of the form `part | op(...)`: the part, the first op, and whether more ops follow.
pub(crate) fn discarded_expr_error(line: usize, head: Option<(&str, &str, bool)>) -> String {
    let fix = match head {
        Some((part, op, more)) => {
            let rest = if more { " | ..." } else { "" };
            format!("prefix the statement with '{part} = ' (e.g. '{part} = {part} | {op}(...){rest}')")
        }
        None => "give it a part name (e.g. 'name = ...')".to_string(),
    };
    format!("line {line}: this standalone mesh expression would be discarded; to keep the geometry, {fix}")
}

/// After `dst` is stored, mark the parts that went into it as consumed helpers, and empty both lists.
///
/// A boolean operand always counts. A part that was only refined counts when the result still
/// occupies some of the same space; a refined copy moved elsewhere leaves its source in use.
pub(crate) fn mark_operands(
    scene: &mut Scene,
    dst: &str,
    boolean_reads: &mut Vec<String>,
    refined_reads: &mut Vec<String>,
) {
    for name in boolean_reads.drain(..) {
        if name != dst {
            scene.mark_consumed_operand(&name);
        }
    }
    if refined_reads.is_empty() {
        return;
    }
    let dst_box = scene.try_get_part(dst).map(|m| m.aabb()).filter(|b| b.is_valid());
    for name in refined_reads.drain(..) {
        let (Some(dst_box), Some(src)) = (dst_box, scene.try_get_part(&name)) else {
            continue;
        };
        if name != dst && dst_box.overlaps(&src.aabb(), 0.0) {
            scene.mark_consumed_operand(&name);
        }
    }
}
