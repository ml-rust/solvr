//! The Bessel-Thomson analog lowpass prototype.

use crate::signal::filter::traits::iir_design::BesselNorm;

type Complex = (f64, f64);

/// The largest order whose poles are found to full accuracy.
pub(super) const MAX_ORDER: usize = 25;

fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn div(a: Complex, b: Complex) -> Complex {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

/// A number held as the unevaluated sum of two doubles, about 32 digits.
#[derive(Clone, Copy)]
struct Wide(f64, f64);

impl Wide {
    fn add(self, other: Self) -> Self {
        let sum = self.0 + other.0;
        let part = sum - self.0;
        let error = (self.0 - (sum - part)) + (other.0 - part) + self.1 + other.1;
        let high = sum + error;
        Self(high, error - (high - sum))
    }

    fn mul(self, other: Self) -> Self {
        let product = self.0 * other.0;
        let error = self.0.mul_add(other.0, -product) + self.0 * other.1 + self.1 * other.0;
        let high = product + error;
        Self(high, error - (high - product))
    }

    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}

/// A complex [`Wide`].
type WideComplex = (Wide, Wide);

fn wide_mul(a: WideComplex, b: WideComplex) -> WideComplex {
    (
        a.0.mul(b.0).add(a.1.mul(b.1).neg()),
        a.0.mul(b.1).add(a.1.mul(b.0)),
    )
}

/// The reverse Bessel polynomial of `order` over its derivative at `s`, by the
/// recurrence `t[n] = (2n - 1) t[n-1] + s^2 t[n-2]`.
///
/// Its terms cancel by up to 12 digits near a pole at the highest orders, so
/// they are summed at twice the working precision.
fn newton_step(order: usize, s: Complex) -> Complex {
    let point = (Wide(s.0, 0.0), Wide(s.1, 0.0));
    let square = wide_mul(point, point);
    let mut before = (Wide(1.0, 0.0), Wide(0.0, 0.0));
    let mut now = (point.0.add(Wide(1.0, 0.0)), point.1);
    for n in 2..=order {
        let odd = Wide((2 * n - 1) as f64, 0.0);
        let tail = wide_mul(square, before);
        let next = (odd.mul(now.0).add(tail.0), odd.mul(now.1).add(tail.1));
        (before, now) = (now, next);
    }
    // t'[n] = t[n] - s t[n-1].
    let tail = wide_mul(point, before);
    let slope = (now.0.add(tail.0.neg()), now.1.add(tail.1.neg()));
    div((now.0.0, now.1.0), (slope.0.0, slope.1.0))
}

/// `(2n)! / (2^n n!)` to the power `1/n`: the geometric mean of the pole
/// magnitudes, from its factors `1 * 3 * 5 * ... * (2n - 1)`.
fn mean_magnitude(order: usize) -> f64 {
    let log: f64 = (1..=order).map(|i| ((2 * i - 1) as f64).ln()).sum();
    (log / order as f64).exp()
}

/// The poles with a group delay of 1 s at 0 rad/s, by Aberth iteration.
fn delay_poles(order: usize) -> Vec<Complex> {
    if order == 1 {
        return vec![(-1.0, 0.0)];
    }
    let radius = mean_magnitude(order);
    // Butterworth angles, pulled in: the poles lie on a flatter arc.
    let mut poles: Vec<Complex> = (0..order)
        .map(|i| {
            let angle = std::f64::consts::PI * (2 * i + order + 1) as f64 / (2 * order) as f64;
            (radius * angle.cos() - 0.1, 0.8 * radius * angle.sin())
        })
        .collect();
    for _ in 0..200 {
        let mut largest = 0.0f64;
        for i in 0..order {
            let p = poles[i];
            let step = newton_step(order, p);
            let mut pull = (0.0, 0.0);
            for (j, q) in poles.iter().enumerate() {
                if j != i {
                    let r = div((1.0, 0.0), (p.0 - q.0, p.1 - q.1));
                    pull = (pull.0 + r.0, pull.1 + r.1);
                }
            }
            let drag = mul(step, pull);
            let step = div(step, (1.0 - drag.0, -drag.1));
            poles[i] = (p.0 - step.0, p.1 - step.1);
            largest = largest.max(step.0.hypot(step.1));
        }
        if largest < 1e-14 * radius {
            break;
        }
    }
    // Real coefficients: average each pole with its mirror image.
    poles.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut paired = Vec::with_capacity(order);
    for i in 0..order / 2 {
        let (low, high) = (poles[i], poles[order - 1 - i]);
        let (re, im) = (0.5 * (low.0 + high.0), 0.5 * (high.1 - low.1));
        paired.extend([(re, im), (re, -im)]);
    }
    if order % 2 == 1 {
        paired.push((poles[order / 2].0, 0.0));
    }
    paired
}

/// The frequency where the response of `poles` has fallen by 3 dB.
fn half_power(poles: &[Complex]) -> f64 {
    let power = |w: f64| -> f64 {
        poles
            .iter()
            .map(|p| (p.0 * p.0 + p.1 * p.1) / (p.0 * p.0 + (w - p.1) * (w - p.1)))
            .product()
    };
    let (mut low, mut high) = (0.0, 1.0);
    while power(high) > 0.5 {
        (low, high) = (high, 2.0 * high);
    }
    // The response falls steadily, so halving always closes in.
    for _ in 0..100 {
        let middle = 0.5 * (low + high);
        if power(middle) > 0.5 {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// The poles of an `order` filter, scaled as `norm` asks.
pub(super) fn poles(order: usize, norm: BesselNorm) -> Vec<Complex> {
    let poles = delay_poles(order);
    let scale = match norm {
        BesselNorm::Phase => 1.0 / mean_magnitude(order),
        BesselNorm::Delay => 1.0,
        BesselNorm::Mag => 1.0 / half_power(&poles),
    };
    poles.iter().map(|p| (p.0 * scale, p.1 * scale)).collect()
}
