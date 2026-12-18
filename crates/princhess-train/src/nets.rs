/// # Panics
///
/// Panics if `x` quantised at `Q` doesn't fit in `T`.
#[must_use]
pub fn q<T: TryFrom<i64>, const Q: i32>(x: f32) -> T {
    let quantized = (x * Q as f32).trunc() as i64;
    T::try_from(quantized).unwrap_or_else(|_| panic!("{x} at Q {Q} is out of range"))
}
