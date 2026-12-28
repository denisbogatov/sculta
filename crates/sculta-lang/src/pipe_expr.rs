//! Expression helpers for Sculta-Pipe: floor division, ranges, comprehension iterables and list `+`.

use crate::pipeline::Val;

/// Largest magnitude accepted for a `range` argument.
const MAX_RANGE_VALUE: f64 = 1e9;

/// Turn `-0.0` into `0.0`; every other value is unchanged.
pub(crate) fn no_negative_zero(v: f64) -> f64 {
    // IEEE 754: the sum of zeros with different signs is positive zero.
    v + 0.0
}

/// `(a // b, a % b)` as Python computes them for floats, or `None` for a zero divisor. The
/// remainder has the sign of `b`. The quotient is the one that goes with it, not the floor of the
/// rounded `a / b`, so `1.0 // 0.1` is 9.
pub(crate) fn floored_div_rem(a: f64, b: f64) -> Option<(f64, f64)> {
    if b == 0.0 {
        return None;
    }
    let mut rem = a % b;
    // `a - rem` is a multiple of `b`, so rounding only removes the error of the division.
    let mut quotient = ((a - rem) / b).round();
    // `%` truncates towards zero. Move a remainder on the wrong side of zero up by one divisor.
    if (rem < 0.0 && b > 0.0) || (rem > 0.0 && b < 0.0) {
        rem += b;
        quotient -= 1.0;
    }
    Some((no_negative_zero(quotient), no_negative_zero(rem)))
}

/// The items of a list, or the value itself when it is not one.
fn into_items(val: Val) -> Result<Vec<Val>, Val> {
    match val {
        Val::List(items) => Ok(items),
        Val::Num3(xyz) => Ok(xyz.map(Val::Num).into()),
        other => Err(other),
    }
}

/// What an error message calls a value that is not a list. `quote` goes around numbers and bools.
fn describe_non_list(val: &Val, quote: &str) -> String {
    match val {
        Val::Num(n) => format!("number {quote}{n}{quote}"),
        Val::Bool(b) => format!("bool {quote}{b}{quote}"),
        Val::Str(s) | Val::BareAxis(s) => format!("string \"{s}\""),
        Val::Mesh(_) => "a mesh".into(),
        Val::Lambda(_) => "a function".into(),
        Val::List(_) | Val::Num3(_) => "a list".into(),
    }
}

/// The numbers of `range(stop)`, `range(start, stop)` or `range(start, stop, step)`.
pub(crate) fn expand_range(
    args: Vec<Val>,
    has_keywords: bool,
    max: usize,
    ctx: &str,
) -> Result<Vec<Val>, String> {
    if has_keywords {
        return Err(format!("{ctx}: range() takes positional arguments only: range(stop) or range(start, stop, step)"));
    }
    let whole = |v: &Val| -> Result<i64, String> {
        let n = v.as_num(ctx)?;
        if n.fract() == 0.0 && n.abs() <= MAX_RANGE_VALUE {
            Ok(n as i64)
        } else {
            Err(format!("{ctx}: range() arguments must be whole integers from -1e9 to 1e9 (got {n})"))
        }
    };
    let (start, stop, step) = match args.as_slice() {
        [stop] => (0, whole(stop)?, 1),
        [start, stop] => (whole(start)?, whole(stop)?, 1),
        [start, stop, step] => (whole(start)?, whole(stop)?, whole(step)?),
        _ => return Err(format!("{ctx}: range() takes 1 to 3 arguments, got {}", args.len())),
    };
    if step == 0 {
        return Err(format!("{ctx}: range() step must not be 0"));
    }
    let span = if step > 0 { stop - start } else { start - stop };
    let stride = step.abs();
    let count_i64 = if span > 0 { (span + stride - 1) / stride } else { 0 };
    if count_i64 > max as i64 {
        return Err(format!(
            "{ctx}: range count ({count_i64}) exceeds limit ({max}). \
             Split into ranges of {max} or fewer, one call each"
        ));
    }
    Ok((0..count_i64).map(|i| Val::Num((start + i * step) as f64)).collect())
}

/// The items a comprehension clause walks over when its iterable is not a `range(...)`.
pub(crate) fn expect_comp_list(val: Val, max: usize, ctx: &str) -> Result<Vec<Val>, String> {
    let items = into_items(val).map_err(|other| {
        let got = describe_non_list(&other, "");
        format!("{ctx}: expected 'range(...)' or list after 'in', got {got}")
    })?;
    if items.len() > max {
        return Err(format!(
            "{ctx}: list length ({}) exceeds limit ({max}). Split the list into chunks of {max} or fewer",
            items.len()
        ));
    }
    Ok(items)
}

/// The `want` values of one comprehension element (`index` counts from 0, of `count` in all).
pub(crate) fn unpack_comp_item(
    item: Val,
    want: usize,
    index: usize,
    count: usize,
    ctx: &str,
) -> Result<Vec<Val>, String> {
    let problem = match into_items(item) {
        Ok(values) if values.len() == want => return Ok(values),
        Ok(values) => format!("has {} values, expected {want}", values.len()),
        Err(other) => {
            let plural = if want == 1 { "" } else { "s" };
            format!("is {}, expected {want} value{plural}", describe_non_list(&other, "'"))
        }
    };
    Err(format!("{ctx}: element {} of {count} {problem}", index + 1))
}

/// `left + right` for two lists of at most `max` items together.
pub(crate) fn join_lists(mut left: Vec<Val>, right: Vec<Val>, max: usize, ctx: &str) -> Result<Val, String> {
    let total = left.len() + right.len();
    if total > max {
        return Err(format!(
            "{ctx}: joined list of {total} items exceeds limit ({max}). Keep lists within {max} items, or split the work into separate statements"
        ));
    }
    left.extend(right);
    Ok(Val::List(left))
}

/// Actionable error for statement-level `if cond:` pointing to conditional expressions and filters.
pub(crate) fn statement_if_error(stmt_line: usize) -> String {
    format!(
        "line {stmt_line}: Sculta-Pipe has no imperative 'if' block; use a conditional expression (a if cond else b) or a comprehension filter ([expr for x in xs if cond])"
    )
}

/// Error for a statement that starts like a loop header.
pub(crate) fn statement_for_error(line: usize) -> String {
    format!(
        "line {line}: Sculta-Pipe has no 'for' statement. Build a list with [expr for x in range(n)] or [expr for x in list], e.g. row = union([box(1, 1, 1, at=(2*i, 0, 0)) for i in range(4)])"
    )
}

/// Error for a C-style comment line.
pub(crate) fn slash_comment_error(line: usize) -> String {
    format!("line {line}: '//' is floor division, not a comment; start comments with '#'")
}
