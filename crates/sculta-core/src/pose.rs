// SPDX-License-Identifier: GPL-3.0-or-later
//! Direct quaternion evaluation at the precision of the supplied coordinates.
//! No matrix expansion or coordinate-system conversion occurs here.
use std::array::from_fn;
use std::ops::{Add, Mul, Sub};

fn rotate<T>(xyzw: [T; 4], value: [T; 3]) -> [T; 3]
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let spin = |p: [T; 3]| -> [T; 3] {
        from_fn(|k| {
            let i = (k + 1) % 3;
            let j = (k + 2) % 3;
            xyzw[i] * p[j] - xyzw[j] * p[i]
        })
    };
    let tangent = spin(value).map(|v| v + v);
    let radial = spin(tangent);
    from_fn(|k| value[k] + tangent[k] * xyzw[3] + radial[k])
}

pub fn transform<T>(point: [T; 3], gain: [T; 3], rotation: [T; 4], shift: [T; 3]) -> [T; 3]
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    let oriented = rotate(rotation, from_fn(|k| point[k] * gain[k]));
    from_fn(|k| oriented[k] + shift[k])
}

/// Inverse-transpose before normalization. The scale must be nonsingular.
pub fn covector<T>(normal: [T; 3], gain: [T; 3], rotation: [T; 4]) -> [T; 3]
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + std::ops::Div<Output = T>,
{
    rotate(rotation, from_fn(|k| normal[k] / gain[k]))
}

/// Count signs instead of multiplying the scales to avoid underflow.
pub fn reversed<T: PartialOrd + From<u8>>(gain: [T; 3]) -> bool {
    gain.into_iter().filter(|x| *x < T::from(0)).count() % 2 == 1
}
