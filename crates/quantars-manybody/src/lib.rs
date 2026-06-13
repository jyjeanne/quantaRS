pub mod algorithms;
pub mod models;

pub use algorithms::dmrg::{DmrgConfig, DmrgResult, dmrg};
pub use algorithms::tdvp::{TdvpConfig, TdvpResult, tdvp};
pub use algorithms::tebd::{TebdConfig, TebdResult, tebd};
pub use models::{BoseHubbard, HeisenbergXXZ, Hubbard, Ising1D};

pub type C64 = quantars_core::C64;
pub use quantars_core::{QuantaError, Result};
