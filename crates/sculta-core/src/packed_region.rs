//! Planar queries against sampled closed outlines and swept discs.
//! SPDX-License-Identifier: GPL-3.0-or-later

type Point = (f64, f64);

/// Input samples and query positions share one coordinate system. The boundary
/// counts as a hit. A closed outline uses the even-odd rule, including when
/// the path crosses itself. Consecutive repeated samples are harmless.
///
/// ```
/// use sculta_core::packed_region::Region;
/// let path = [[0., 0.], [4., 0.], [4., 4.]];
/// let area = Region::outline(&path).unwrap();
/// assert!(area.contains([3., 1.]));
/// assert!(!area.contains([1., 3.]));
/// let stroke = Region::stroke(&path, 0.5).unwrap();
/// assert!(stroke.contains([2., 0.5]));
/// assert!(!stroke.contains([2., 2.])); // no implicit closing segment
/// ```
pub struct Region {
    samples: Vec<Point>,
    min: Point,
    max: Point,
    radius_squared: Option<f64>,
}

impl Region {
    pub fn outline(samples: &[[f32; 2]]) -> Option<Self> {
        Self::new(samples, None)
    }

    pub fn stroke(samples: &[[f32; 2]], radius: f32) -> Option<Self> {
        if !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        Self::new(samples, Some(f64::from(radius)))
    }

    fn new(input: &[[f32; 2]], radius: Option<f64>) -> Option<Self> {
        let mut samples = Vec::with_capacity(input.len());
        let mut min = (f64::INFINITY, f64::INFINITY);
        let mut max = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &[x, y] in input {
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            let p = (f64::from(x), f64::from(y));
            if samples.last() != Some(&p) {
                samples.push(p);
                min = (min.0.min(p.0), min.1.min(p.1));
                max = (max.0.max(p.0), max.1.max(p.1));
            }
        }
        let &a = samples.first()?;
        if radius.is_none() {
            let &b = samples.get(1)?;
            if !samples
                .iter()
                .skip(2)
                .any(|p| (p.0 - a.0) * (b.1 - a.1) != (p.1 - a.1) * (b.0 - a.0))
            {
                return None;
            }
        }
        let r = radius.unwrap_or_default();
        Some(Self {
            samples,
            min: (min.0 - r, min.1 - r),
            max: (max.0 + r, max.1 + r),
            radius_squared: radius.map(|r| r * r),
        })
    }

    pub fn contains(&self, [x, y]: [f32; 2]) -> bool {
        let p = (f64::from(x), f64::from(y));
        if !(self.min.0..=self.max.0).contains(&p.0) || !(self.min.1..=self.max.1).contains(&p.1) {
            return false;
        }
        let path = &self.samples;
        if let Some(r2) = self.radius_squared {
            if path.len() == 1 {
                return seg_dist2_2d(p, path[0], path[0]) <= r2;
            }
            return path
                .windows(2)
                .any(|ab| seg_dist2_2d(p, ab[0], ab[1]) <= r2);
        }
        pt_in_poly_2d(p, path)
            || path
                .iter()
                .zip(path.iter().cycle().skip(1))
                .any(|(&a, &b)| {
                    (a.0.min(b.0)..=a.0.max(b.0)).contains(&p.0)
                        && (a.1.min(b.1)..=a.1.max(b.1)).contains(&p.1)
                        && (p.0 - a.0) * (b.1 - a.1) == (p.1 - a.1) * (b.0 - a.0)
                })
    }
}

/// Ray-casting point-in-polygon test in 2D (even-odd rule).
pub(crate) fn pt_in_poly_2d(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let cond = (yi > p.1) != (yj > p.1);
        if cond {
            let x_int = (xj - xi) * (p.1 - yi) / (yj - yi) + xi;
            if p.0 < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

pub(crate) fn seg_dist2_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (ex, ey) = (a.0 + t * dx - p.0, a.1 + t * dy - p.1);
    ex * ex + ey * ey
}
