//! Common utilities shared across solvr modules.
//!
//! This module contains shared infrastructure used by multiple solvr submodules
//! (optimize, integrate, interpolate, etc.).

pub mod arithmetic;
pub(crate) mod grid;
mod host;
pub mod jacobian;

pub(crate) use host::{host_f64, host_vec, in_dtype, len_1d, scalar_f64, tensor_of};
pub use jacobian::{jacobian_autograd, jvp_autograd};
