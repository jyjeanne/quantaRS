//! # quantars-python
//!
//! PyO3 Python bindings for QuantaRS.
//!
//! Design rule: *Python is the interface, Rust is the engine.*
//!
//! The bindings are feature-gated so that the workspace builds without a
//! Python toolchain:
//!
//! - `cargo check -p quantars-python` — stub only, no Python required.
//! - `cargo build -p quantars-python --features python` — links against the
//!   local Python (≥ 3.9, abi3).
//! - `maturin build` (uses the `extension-module` feature via
//!   `pyproject.toml`) — produces an installable wheel.
//!
//! ```python
//! import quantars
//!
//! model = quantars.Ising1D(20, j=1.0, h=0.5)
//! ground = model.dmrg(chi_max=32)
//! print(ground.energy, ground.entanglement_entropy(10))
//! ```

#[cfg(feature = "python")]
mod bindings;

#[cfg(feature = "python")]
pub use bindings::*;
