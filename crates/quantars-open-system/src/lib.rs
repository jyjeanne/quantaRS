//! # quantars-open-system
//!
//! Simulation of open (dissipative) quantum systems.
//!
//! Implemented:
//! - Lindblad master equation (dense RK4 integrator): [`lindblad_evolve`]
//! - Quantum trajectories / Monte Carlo wave function: [`mcwf`]
//!
//! Planned:
//! - Stochastic Schrödinger equation
//! - Superoperator / Liouvillian spectral tools
//!
//! Validation reference: damped and driven two-level systems against the
//! analytic decay law and the dense master equation (see module tests),
//! mirroring QuTiP's `mesolve` / `mcsolve` test problems.

pub mod lindblad;
pub mod mcwf;

pub use lindblad::{LindbladConfig, LindbladProblem, LindbladResult, lindblad_evolve};
pub use mcwf::{McwfConfig, McwfResult, mcwf, mcwf_parallel};

pub type C64 = quantars_core::C64;
pub use quantars_core::{QuantaError, Result};
