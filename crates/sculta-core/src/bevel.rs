//! Unit bevel cross sections. Reference: Blender Authors (GPL-2.0-or-later),
//! fbe6228777e7d9afefcd61a413844e790ae75db7, bmesh/tools/bmesh_bevel.cc,
//! BM_mesh_bevel and find_even_superellipse_chords. Independent Rust implementation.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

type Point = (f64, f64);

/// Return the normalized superellipse exponent for a bevel shape in [0, 1].
/// Zero and infinity denote the inward and outward square limits.
pub fn exponent(shape: f32) -> Option<f64> {
    if !(0.0..=1.0).contains(&shape) {
        return None;
    }
    if shape >= 0.95 {
        return Some(f64::INFINITY);
    }
    let power = f64::from(-2.0_f32.ln() / shape.sqrt().ln());
    for exact in [0., 1., 2.] {
        if (power - exact).abs() < 1e-4 {
            return Some(exact);
        }
    }
    Some(power)
}

/// Sample a bevel from (0, 1) to (1, 0), including both ends.
/// Shape 0.25 gives a line and 0.5 gives a circular arc. Reject zero
/// segments and non-finite or out-of-range shapes before allocating.
pub fn profile(segments: u16, shape: f32) -> Option<Vec<Point>> {
    let power = exponent(shape)?;
    let n = usize::from(segments);
    let last = n.checked_sub(1)? / 2;
    let mut points = vec![(0., 1.); n + 1];
    let left = &mut points[..=n / 2];
    if power == 0. || power.is_infinite() {
        // An odd final chord crosses the diagonal at 45 degrees.
        let span = (n / 2) as f64 + (n % 2) as f64 * FRAC_1_SQRT_2;
        for (i, point) in left.iter_mut().enumerate() {
            let t = i as f64 / span;
            *point = if power == 0. { (0., 1. - t) } else { (t, 1.) };
        }
    } else if power == 1. || power == 2. {
        for (i, point) in left.iter_mut().enumerate() {
            let t = i as f64 / n as f64;
            *point = if power == 1. {
                (t, 1. - t)
            } else {
                (t * FRAC_PI_2).sin_cos()
            };
        }
    } else {
        space_chords(left, n, power);
    }
    for i in 0..=last {
        points[n - i] = (points[i].1, points[i].0);
    }
    Some(points)
}

fn chord(a: Point, b: Point) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

// Solve only the shallow half of the curve. Reflect concave profiles
// before solving to avoid the vertical tangent at their first point.
fn space_chords(left: &mut [Point], n: usize, power: f64) {
    let reflect = |u: f64| if power < 1. { 1. - u } else { u };
    let mid = reflect(0.5_f64.powf(1. / power));
    let at = |x: f64| {
        (
            x,
            reflect((1. - reflect(x).powf(power)).max(0.).powf(1. / power)),
        )
    };
    let last = (n - 1) / 2;
    let span = &mut left[..=last];
    for (i, p) in span.iter_mut().enumerate().skip(1) {
        *p = at(2. * mid * i as f64 / n as f64);
    }
    for _ in 0..10 {
        let end = span[last];
        let tail = if n % 2 == 0 {
            chord(end, (mid, mid))
        } else {
            0.5 * chord(end, (end.1, end.0))
        };
        let length = span.windows(2).map(|p| chord(p[0], p[1])).sum::<f64>();
        let step = (length + tail) * 2. / n as f64;
        let mut start = span[0];
        for p in &mut span[1..] {
            let (mut a, mut b) = (start.0, mid);
            for _ in 0..48 {
                let x = (a + b) * 0.5;
                if chord(start, at(x)) < step {
                    a = x;
                } else {
                    b = x;
                }
            }
            *p = at(b);
            start = *p;
        }
    }
    if n % 2 == 0 {
        left[n / 2] = (mid, mid);
    }
    if power < 1. {
        for p in left {
            *p = (1. - p.1, 1. - p.0);
        }
    }
}
