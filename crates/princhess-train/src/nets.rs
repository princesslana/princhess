/// # Panics
///
/// Panics if `x` quantised at `Q` isn't finite or doesn't fit in `T`.
#[must_use]
pub fn q<T: TryFrom<i64>, const Q: i32>(x: f32) -> T {
    let scaled = x * Q as f32;
    assert!(scaled.is_finite(), "{x} at Q {Q} is not finite");
    T::try_from(scaled.trunc() as i64).unwrap_or_else(|_| panic!("{x} at Q {Q} is out of range"))
}
