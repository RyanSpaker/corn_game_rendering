pub mod bounds;
pub mod compact;
pub mod generate;

/// Maximum work between cooperative suspension points.
pub(crate) const ASYNC_CPU_CHUNK: usize = 2048;

pub const MAX_CORN_INSTANCES: u32 = 256u32.pow(3);

pub const TAU: f32 = 6.283185307179586;

/// Stable integer mixing used to seed independent candidate attributes.
pub fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
/// Stable random value in [0, 1).
pub fn random(x: u32) -> f32 {
    (hash(x) & 0x00ff_ffff) as f32 / 16777216.
}
