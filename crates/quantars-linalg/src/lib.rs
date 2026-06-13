pub mod backend;
pub mod dense;
pub mod lanczos;
pub mod sparse;
pub mod svd;

pub use backend::{EighResult, LinalgBackend, SvdResult};
pub use dense::{CpuBackend, eigh};
pub use lanczos::{krylov_expv, lanczos_eig};
pub use sparse::SparseMatrix;
pub use svd::{svd, svd_full, truncated_svd};

pub type C64 = quantars_core::C64;
pub use quantars_core::{QuantaError, Result};
