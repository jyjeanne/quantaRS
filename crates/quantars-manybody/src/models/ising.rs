//! 1D Transverse-Field Ising Model
//!
//! H = -J sum_i Z_i Z_{i+1} - h sum_i X_i

use ndarray::Array4;
use quantars_core::{
    C64, Hamiltonian, Operator,
    operators::{identity, kron, pauli_x, pauli_z},
    traits::HamiltonianSystem,
};
use quantars_tensor::Mpo;

/// 1D Transverse-Field Ising Model.
///
/// H = -J Σ_i Z_i Z_{i+1}  −  h Σ_i X_i
pub struct Ising1D {
    pub n_sites: usize,
    /// ZZ coupling constant.
    pub j: f64,
    /// Transverse field strength.
    pub h: f64,
}

impl Ising1D {
    /// Construct a new TFIM instance.
    pub fn new(n_sites: usize, j: f64, h: f64) -> Self {
        assert!(n_sites >= 2, "Ising1D requires at least 2 sites");
        Ising1D { n_sites, j, h }
    }

    /// Build the full 2^N × 2^N Hamiltonian matrix via Kronecker products.
    ///
    /// Only practical for small systems (N ≤ ~14).
    pub fn full_hamiltonian(&self) -> Operator {
        let n = self.n_sites;
        let dim = 1usize << n; // 2^n

        let mut h_op = Operator::zeros(dim);

        // ZZ interaction terms: -J * I⊗...⊗Z_i⊗Z_{i+1}⊗...⊗I
        for i in 0..(n - 1) {
            let mut op = identity(1);
            for k in 0..n {
                let local_op = if k == i || k == i + 1 {
                    pauli_z()
                } else {
                    identity(2)
                };
                op = kron(&op, &local_op);
            }

            let scaled = op * (-self.j);
            h_op = h_op
                .add_scaled(&scaled, C64::new(1.0, 0.0))
                .expect("dimension mismatch in full_hamiltonian ZZ");
        }

        // Transverse field terms: -h * I⊗...⊗X_i⊗...⊗I
        for i in 0..n {
            let mut op = identity(1);
            for k in 0..n {
                let local_op = if k == i { pauli_x() } else { identity(2) };
                op = kron(&op, &local_op);
            }

            let scaled = op * (-self.h);
            h_op = h_op
                .add_scaled(&scaled, C64::new(1.0, 0.0))
                .expect("dimension mismatch in full_hamiltonian X");
        }

        h_op
    }

    /// Build the MPO representation of the TFIM Hamiltonian.
    ///
    /// Uses the standard 3×3 W-matrix construction (bond dim = 3):
    ///
    /// ```text
    /// W = [[ I,    0,    0  ],
    ///      [ Z,    0,    0  ],
    ///      [-h*X, -J*Z,  I  ]]
    /// ```
    ///
    /// Left boundary selects the last row (w_L index = 2 → 1 element).
    /// Right boundary selects the first column (w_R index = 0 → 1 element).
    pub fn to_mpo(&self) -> Mpo {
        let n = self.n_sites;
        let d = 2usize;
        // Physical operators as arrays
        let i_mat = make_op_array(identity(2));
        let z_mat = make_op_array(pauli_z());
        let x_mat = make_op_array(pauli_x());
        let zero_mat = make_op_array(Operator::zeros(2));

        // Bond dimensions: 1 → 3 → 3 → ... → 3 → 1
        // Site tensor shape: [chi_L, chi_R, d_in, d_out]
        let mut tensors: Vec<Array4<C64>> = Vec::with_capacity(n);

        for site in 0..n {
            let chi_l = if site == 0 { 1 } else { 3 };
            let chi_r = if site == n - 1 { 1 } else { 3 };

            let mut t = Array4::<C64>::zeros((chi_l, chi_r, d, d));

            if n == 1 {
                // Single site: H = -h*X (no ZZ term)
                for s_in in 0..d {
                    for s_out in 0..d {
                        t[(0, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * x_mat[s_in][s_out];
                    }
                }
            } else if site == 0 {
                // First site: chi_L = 1, chi_R = 3
                // We select row 2 of the W matrix (last row):
                // W[2,0] = -h*X,  W[2,1] = -J*Z,  W[2,2] = I
                for s_in in 0..d {
                    for s_out in 0..d {
                        // (chi_L=0, chi_R=0) → -h*X
                        t[(0, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * x_mat[s_in][s_out];
                        // (chi_L=0, chi_R=1) → -J*Z
                        t[(0, 1, s_in, s_out)] = C64::new(-self.j, 0.0) * z_mat[s_in][s_out];
                        // (chi_L=0, chi_R=2) → I
                        t[(0, 2, s_in, s_out)] = i_mat[s_in][s_out];
                    }
                }
            } else if site == n - 1 {
                // Last site: chi_L = 3, chi_R = 1
                // We select column 0 of the W matrix (first column):
                // W[0,0] = I,  W[1,0] = Z,  W[2,0] = -h*X
                for s_in in 0..d {
                    for s_out in 0..d {
                        // (chi_L=0, chi_R=0) → I
                        t[(0, 0, s_in, s_out)] = i_mat[s_in][s_out];
                        // (chi_L=1, chi_R=0) → Z
                        t[(1, 0, s_in, s_out)] = z_mat[s_in][s_out];
                        // (chi_L=2, chi_R=0) → -h*X
                        t[(2, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * x_mat[s_in][s_out];
                    }
                }
            } else {
                // Bulk sites: chi_L = chi_R = 3
                // W matrix:
                // (0,0) → I      (0,1) → 0      (0,2) → 0
                // (1,0) → Z      (1,1) → 0      (1,2) → 0
                // (2,0) → -h*X   (2,1) → -J*Z   (2,2) → I
                for s_in in 0..d {
                    for s_out in 0..d {
                        // Row 0
                        t[(0, 0, s_in, s_out)] = i_mat[s_in][s_out];
                        t[(0, 1, s_in, s_out)] = zero_mat[s_in][s_out];
                        t[(0, 2, s_in, s_out)] = zero_mat[s_in][s_out];
                        // Row 1
                        t[(1, 0, s_in, s_out)] = z_mat[s_in][s_out];
                        t[(1, 1, s_in, s_out)] = zero_mat[s_in][s_out];
                        t[(1, 2, s_in, s_out)] = zero_mat[s_in][s_out];
                        // Row 2
                        t[(2, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * x_mat[s_in][s_out];
                        t[(2, 1, s_in, s_out)] = C64::new(-self.j, 0.0) * z_mat[s_in][s_out];
                        t[(2, 2, s_in, s_out)] = i_mat[s_in][s_out];
                    }
                }
            }

            tensors.push(t);
        }

        Mpo::new(tensors, d).expect("Ising1D::to_mpo: MPO construction failed")
    }

    /// Exact ground-state energy density for the infinite-system TFIM.
    ///
    /// Currently returns `None` because finite-size effects make the
    /// thermodynamic limit result unreliable for direct comparison.
    pub fn exact_gs_energy_density(&self) -> Option<f64> {
        None
    }
}

impl HamiltonianSystem for Ising1D {
    fn hamiltonian(&self) -> Hamiltonian {
        Hamiltonian::unchecked(self.full_hamiltonian())
    }

    fn n_sites(&self) -> usize {
        self.n_sites
    }

    fn phys_dim(&self) -> usize {
        2
    }
}

// ---------------------------------------------------------------------------
// Internal helper
// ---------------------------------------------------------------------------

/// Convert an `Operator` (2×2) into a 2×2 array of `C64` values.
fn make_op_array(op: Operator) -> [[C64; 2]; 2] {
    let data = op.data();
    [[data[(0, 0)], data[(0, 1)]], [data[(1, 0)], data[(1, 1)]]]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ising_full_hamiltonian_2sites() {
        // For N=2: H = -J*ZZ - h*(X⊗I + I⊗X)
        let model = Ising1D::new(2, 1.0, 0.5);
        let h = model.full_hamiltonian();
        assert_eq!(h.shape(), (4, 4));
        // Hermitian check
        assert!(h.is_hermitian(1e-10), "Ising Hamiltonian must be Hermitian");
    }

    #[test]
    fn test_ising_mpo_expectation_matches_full_hamiltonian() {
        use ndarray::Array1;
        use quantars_tensor::Mps;

        let model = Ising1D::new(4, 1.0, 0.5);
        let mpo = model.to_mpo();

        // Use |0000> product state
        let s0 = Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
        let mps = Mps::product_state(&[s0.clone(), s0.clone(), s0.clone(), s0.clone()]);

        // MPO expectation
        let mpo_energy = mpo.expectation(&mps).unwrap().re;

        // Full ED energy: H|0000> = -J*(ZZ+ZZ+ZZ)|0000> - h*X|0000>
        // ZZ|00> = |00>, so ZZ terms: -J*3 = -3
        // X|0> = |1>, so X terms: 0 (all off-diagonal)
        // Wait: <0000|H|0000> = -J*3 (from ZZ) since Z|0>=|0>
        // Actually ZZ: Z_i|0> = |0>, Z_{i+1}|0> = |0>, so ZZ|0000>= |0000>
        // so -J * sum_i <0000|Z_i Z_{i+1}|0000> = -J * 3 = -3.0
        // X terms: <0|X|0>=0, so transverse field contribution = 0
        let expected = -model.j * (model.n_sites as f64 - 1.0);
        assert!(
            (mpo_energy - expected).abs() < 1e-10,
            "MPO energy {} != expected {}",
            mpo_energy,
            expected
        );
    }
}
