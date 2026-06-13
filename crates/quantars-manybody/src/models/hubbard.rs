//! Stub implementations of the Hubbard and Bose-Hubbard models.
//!
//! Full implementations are planned for v0.5.

/// Fermi-Hubbard model (stub).
///
/// H = -t Σ_{i,σ} (c†_{i,σ} c_{i+1,σ} + h.c.) + U Σ_i n_{i↑} n_{i↓}
pub struct Hubbard {
    pub n_sites: usize,
    /// Hopping amplitude.
    pub t: f64,
    /// On-site interaction strength.
    pub u: f64,
}

impl Hubbard {
    /// Create a new Hubbard model instance.
    pub fn new(n_sites: usize, t: f64, u: f64) -> Self {
        Hubbard { n_sites, t, u }
    }
}

/// Bose-Hubbard model (stub).
///
/// H = -t Σ_i (b†_i b_{i+1} + h.c.) + U/2 Σ_i n_i(n_i-1)
pub struct BoseHubbard {
    pub n_sites: usize,
    /// Hopping amplitude.
    pub t: f64,
    /// On-site interaction strength.
    pub u: f64,
    /// Maximum boson occupation per site.
    pub max_occ: usize,
}

impl BoseHubbard {
    /// Create a new Bose-Hubbard model instance.
    pub fn new(n_sites: usize, t: f64, u: f64, max_occ: usize) -> Self {
        BoseHubbard {
            n_sites,
            t,
            u,
            max_occ,
        }
    }
}
