//! Matrix Product Operators (MPO) for 1D quantum systems.
//!
//! Convention: site tensor W[i] has shape [chi_L, chi_R, d_in, d_out].
//! Boundary: chi_L = 1 for site 0, chi_R = 1 for site N-1.

use crate::{C64, mps::Mps};
use ndarray::Array4;
use quantars_core::{QuantaError, Result};

// ---------------------------------------------------------------------------
// MPO
// ---------------------------------------------------------------------------

/// Matrix Product Operator for a 1D system.
///
/// Each site tensor has shape `[chi_L, chi_R, d_in, d_out]`.
pub struct Mpo {
    tensors: Vec<Array4<C64>>,
    pub n_sites: usize,
    pub phys_dim: usize,
}

impl Mpo {
    /// Construct from a list of rank-4 site tensors.
    pub fn new(tensors: Vec<Array4<C64>>, phys_dim: usize) -> Result<Self> {
        if tensors.is_empty() {
            return Err(QuantaError::InvalidState(
                "Mpo::new: tensors must not be empty".into(),
            ));
        }
        let n_sites = tensors.len();
        // Validate boundary conditions.
        let (chi_l_first, _, _d_in_first, _d_out_first) = tensors[0].dim();
        if chi_l_first != 1 {
            return Err(QuantaError::DimensionMessage(format!(
                "Mpo::new: first tensor must have chi_L = 1, got {}",
                chi_l_first
            )));
        }
        let (_, chi_r_last, _, _) = tensors[n_sites - 1].dim();
        if chi_r_last != 1 {
            return Err(QuantaError::DimensionMessage(format!(
                "Mpo::new: last tensor must have chi_R = 1, got {}",
                chi_r_last
            )));
        }
        // Validate all tensors have consistent phys_dim.
        for (i, t) in tensors.iter().enumerate() {
            let (_, _, d_in, d_out) = t.dim();
            if d_in != phys_dim || d_out != phys_dim {
                return Err(QuantaError::DimensionMessage(format!(
                    "Mpo::new: tensor[{}] has d_in={} d_out={}, expected phys_dim={}",
                    i, d_in, d_out, phys_dim
                )));
            }
        }
        // Validate bond connectivity.
        for i in 0..n_sites - 1 {
            let (_, chi_r, _, _) = tensors[i].dim();
            let (chi_l_next, _, _, _) = tensors[i + 1].dim();
            if chi_r != chi_l_next {
                return Err(QuantaError::DimensionMessage(format!(
                    "Mpo::new: bond mismatch between tensor[{}] (chi_R={}) and tensor[{}] (chi_L={})",
                    i,
                    chi_r,
                    i + 1,
                    chi_l_next
                )));
            }
        }
        Ok(Mpo {
            tensors,
            n_sites,
            phys_dim,
        })
    }

    // --- Accessors ----------------------------------------------------------

    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    pub fn phys_dim(&self) -> usize {
        self.phys_dim
    }

    pub fn site_tensor(&self, i: usize) -> &Array4<C64> {
        &self.tensors[i]
    }

    /// chi_R of site `i` (= chi_L of site `i+1`).
    pub fn bond_dim(&self, site: usize) -> usize {
        self.tensors[site].dim().1
    }

    // --- Operations ---------------------------------------------------------

    /// Compute the expectation value ⟨mps|MPO|mps⟩.
    ///
    /// Builds the left environment tensor E[chi_bra, chi_mpo, chi_ket] iteratively.
    pub fn expectation(&self, mps: &Mps) -> Result<C64> {
        if mps.n_sites() != self.n_sites {
            return Err(QuantaError::DimensionMessage(format!(
                "expectation: n_sites mismatch: MPS={} MPO={}",
                mps.n_sites(),
                self.n_sites
            )));
        }
        if mps.phys_dim() != self.phys_dim {
            return Err(QuantaError::DimensionMessage(format!(
                "expectation: phys_dim mismatch: MPS={} MPO={}",
                mps.phys_dim(),
                self.phys_dim
            )));
        }

        // E[b, w, k] where b = bra bond, w = MPO bond, k = ket bond.
        // Start: E = 1 shaped [1, 1, 1].
        let mut e_dims = (1usize, 1usize, 1usize); // (chi_bra, chi_mpo, chi_ket)
        let mut e_data = vec![C64::new(1.0, 0.0)]; // [1,1,1]

        let d = self.phys_dim;

        for i in 0..self.n_sites {
            let a_bra = mps.site_tensor(i); // [chi_bra_l, d, chi_bra_r]
            let a_ket = a_bra; // same MPS for expectation value
            let w = &self.tensors[i]; // [chi_mpo_l, chi_mpo_r, d_in, d_out]

            let (chi_bra_l, _d_bra, chi_bra_r) = a_bra.dim();
            let (chi_mpo_l, chi_mpo_r, _d_in, _d_out) = w.dim();
            let (chi_ket_l, _d_ket, chi_ket_r) = a_ket.dim();

            // New environment: E'[b', w', k'] with dimensions [chi_bra_r, chi_mpo_r, chi_ket_r]
            // E'[b', w', k'] = sum_{b,w,k,s,s'} E[b,w,k] * conj(A_bra[b,s,b']) * W[w,w',s,s'] * A_ket[k,s',k']
            let new_size = chi_bra_r * chi_mpo_r * chi_ket_r;
            let mut new_e = vec![C64::new(0.0, 0.0); new_size];

            // Stride for old E.
            let e_stride_b = e_dims.1 * e_dims.2;
            let e_stride_w = e_dims.2;
            let e_stride_k = 1;

            // Stride for new E.
            let new_stride_b = chi_mpo_r * chi_ket_r;
            let new_stride_w = chi_ket_r;
            let new_stride_k = 1;

            for bp in 0..chi_bra_r {
                for wp in 0..chi_mpo_r {
                    for kp in 0..chi_ket_r {
                        let mut acc = C64::new(0.0, 0.0);

                        for b in 0..chi_bra_l {
                            for ww in 0..chi_mpo_l {
                                for k in 0..chi_ket_l {
                                    let e_val =
                                        e_data[b * e_stride_b + ww * e_stride_w + k * e_stride_k];
                                    if e_val.norm_sqr() == 0.0 {
                                        continue;
                                    }
                                    for s in 0..d {
                                        let bra_val = a_bra[(b, s, bp)].conj();
                                        for sp in 0..d {
                                            let w_val = w[(ww, wp, sp, s)]; // d_in=sp, d_out=s
                                            let ket_val = a_ket[(k, sp, kp)];
                                            acc += e_val * bra_val * w_val * ket_val;
                                        }
                                    }
                                }
                            }
                        }

                        new_e[bp * new_stride_b + wp * new_stride_w + kp * new_stride_k] = acc;
                    }
                }
            }

            e_dims = (chi_bra_r, chi_mpo_r, chi_ket_r);
            e_data = new_e;
        }

        // Result is E[0,0,0].
        Ok(e_data[0])
    }

    /// Apply MPO to MPS, producing a new (un-normalized) MPS.
    ///
    /// The result has bond dimension chi_mps * chi_mpo at each bond.
    pub fn apply_to_mps(&self, mps: &Mps) -> Result<Mps> {
        if mps.n_sites() != self.n_sites {
            return Err(QuantaError::DimensionMessage(format!(
                "apply_to_mps: n_sites mismatch: MPS={} MPO={}",
                mps.n_sites(),
                self.n_sites
            )));
        }
        if mps.phys_dim() != self.phys_dim {
            return Err(QuantaError::DimensionMessage(format!(
                "apply_to_mps: phys_dim mismatch: MPS={} MPO={}",
                mps.phys_dim(),
                self.phys_dim
            )));
        }

        let d = self.phys_dim;
        let mut new_tensors: Vec<ndarray::Array3<C64>> = Vec::with_capacity(self.n_sites);

        for i in 0..self.n_sites {
            let a = mps.site_tensor(i); // [chi_l, d, chi_r]
            let w = &self.tensors[i]; // [w_l, w_r, d_in, d_out]

            let (chi_l, _d, chi_r) = a.dim();
            let (w_l, w_r, _d_in, _d_out) = w.dim();

            // New tensor shape: [chi_l * w_l, d, chi_r * w_r]
            // new_t[(a*w_l + alpha, s_out, b*w_r + beta)] = sum_{s_in} W[alpha,beta,s_in,s_out] * A[a,s_in,b]
            let new_chi_l = chi_l * w_l;
            let new_chi_r = chi_r * w_r;
            let mut new_t = ndarray::Array3::<C64>::zeros((new_chi_l, d, new_chi_r));

            for a_idx in 0..chi_l {
                for alpha in 0..w_l {
                    for b_idx in 0..chi_r {
                        for beta in 0..w_r {
                            for s_out in 0..d {
                                let mut val = C64::new(0.0, 0.0);
                                for s_in in 0..d {
                                    val += w[(alpha, beta, s_in, s_out)] * a[(a_idx, s_in, b_idx)];
                                }
                                new_t[(a_idx * w_l + alpha, s_out, b_idx * w_r + beta)] = val;
                            }
                        }
                    }
                }
            }

            new_tensors.push(new_t);
        }

        // Reconstruct MPS from the new tensors.
        // Use internal constructor since we bypass the Mps public API.
        Ok(Mps::from_raw_tensors(new_tensors, self.n_sites, d))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;

    fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    /// Build an identity MPO for N qubits.
    fn identity_mpo(n_sites: usize, d: usize) -> Mpo {
        let tensors: Vec<Array4<C64>> = (0..n_sites)
            .map(|_| {
                // [1, 1, d, d]
                let mut t = Array4::<C64>::zeros((1, 1, d, d));
                for s in 0..d {
                    t[(0, 0, s, s)] = c(1.0, 0.0);
                }
                t
            })
            .collect();
        Mpo::new(tensors, d).unwrap()
    }

    #[test]
    fn test_identity_expectation() {
        use ndarray::Array1;
        // |+> = (|0> + |1>) / sqrt(2)
        let s = Array1::from(vec![c(1.0 / 2f64.sqrt(), 0.0), c(1.0 / 2f64.sqrt(), 0.0)]);
        let mps = Mps::product_state(&[s.clone(), s.clone()]);
        let mpo = identity_mpo(2, 2);
        let exp = mpo.expectation(&mps).unwrap();
        // <psi|I|psi> = <psi|psi> = 1
        assert!((exp.re - 1.0).abs() < 1e-10, "expected 1.0, got {}", exp.re);
        assert!(exp.im.abs() < 1e-10);
    }

    #[test]
    fn test_apply_identity_mpo() {
        use ndarray::Array1;
        let s0 = Array1::from(vec![c(1.0, 0.0), c(0.0, 0.0)]);
        let mps = Mps::product_state(&[s0.clone(), s0.clone()]);
        let mpo = identity_mpo(2, 2);
        let result = mpo.apply_to_mps(&mps).unwrap();
        let psi_orig = mps.to_state_vector();
        let psi_new = result.to_state_vector();
        for (a, b) in psi_orig.iter().zip(psi_new.iter()) {
            assert!((a.re - b.re).abs() < 1e-10);
            assert!((a.im - b.im).abs() < 1e-10);
        }
    }
}
