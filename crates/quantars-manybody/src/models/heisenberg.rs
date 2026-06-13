//! 1D XXZ Heisenberg Model
//!
//! H = Σ_i [ Jxy/2 * (S⁺_i S⁻_{i+1} + S⁻_i S⁺_{i+1}) + Jz * Sz_i Sz_{i+1} ]
//!       − h * Σ_i Sz_i
//!
//! where S⁺ = σ⁺, S⁻ = σ⁻, Sz = σz/2.

use ndarray::Array4;
use quantars_core::{
    C64, Hamiltonian, Operator,
    operators::{identity, kron, pauli_minus, pauli_plus, pauli_z},
    traits::HamiltonianSystem,
};
use quantars_tensor::Mpo;

/// 1D XXZ Heisenberg spin-1/2 chain.
pub struct HeisenbergXXZ {
    pub n_sites: usize,
    /// XY coupling (coefficient of S⁺S⁻ + S⁻S⁺).
    pub jxy: f64,
    /// ZZ (Ising) coupling (coefficient of Sz Sz).
    pub jz: f64,
    /// Longitudinal field (on Sz).
    pub h: f64,
}

impl HeisenbergXXZ {
    /// Full XXZ model with longitudinal field.
    pub fn new(n_sites: usize, jxy: f64, jz: f64, h: f64) -> Self {
        assert!(n_sites >= 2, "HeisenbergXXZ requires at least 2 sites");
        HeisenbergXXZ {
            n_sites,
            jxy,
            jz,
            h,
        }
    }

    /// Isotropic Heisenberg model (Jxy = Jz = J, h = 0).
    pub fn heisenberg(n_sites: usize, j: f64) -> Self {
        Self::new(n_sites, j, j, 0.0)
    }

    /// XXZ model without longitudinal field.
    pub fn xxz(n_sites: usize, jxy: f64, jz: f64) -> Self {
        Self::new(n_sites, jxy, jz, 0.0)
    }

    /// Build the full 2^N × 2^N Hamiltonian matrix via Kronecker products.
    ///
    /// Only practical for small systems (N ≤ ~12).
    pub fn full_hamiltonian(&self) -> Operator {
        let n = self.n_sites;
        let dim = 1usize << n;

        let mut h_op = Operator::zeros(dim);

        for i in 0..(n - 1) {
            // Jxy/2 * (S⁺_i S⁻_{i+1} + S⁻_i S⁺_{i+1})
            {
                let sp_sm = site_pair_op(n, i, &pauli_plus(), &pauli_minus());
                let sm_sp = site_pair_op(n, i, &pauli_minus(), &pauli_plus());
                let xy_term = sp_sm
                    .add_scaled(&sm_sp, C64::new(1.0, 0.0))
                    .expect("HeisenbergXXZ: xy_term add");
                let scaled = xy_term * (self.jxy / 2.0);
                h_op = h_op
                    .add_scaled(&scaled, C64::new(1.0, 0.0))
                    .expect("HeisenbergXXZ: xy add");
            }

            // Jz * Sz_i Sz_{i+1}  = Jz/4 * Z_i Z_{i+1}
            {
                let zz = site_pair_op(n, i, &pauli_z(), &pauli_z());
                let scaled = zz * (self.jz / 4.0);
                h_op = h_op
                    .add_scaled(&scaled, C64::new(1.0, 0.0))
                    .expect("HeisenbergXXZ: zz add");
            }
        }

        // -h * Sz_i = -h/2 * Z_i
        if self.h != 0.0 {
            for i in 0..n {
                let z_i = single_site_op(n, i, &pauli_z());
                let scaled = z_i * (-self.h / 2.0);
                h_op = h_op
                    .add_scaled(&scaled, C64::new(1.0, 0.0))
                    .expect("HeisenbergXXZ: field add");
            }
        }

        h_op
    }

    /// Build the MPO representation with bond dimension 5.
    ///
    /// W matrix:
    /// ```text
    /// W = [[ I,          0,            0,          0,    0 ],
    ///      [ S⁺,         0,            0,          0,    0 ],
    ///      [ S⁻,         0,            0,          0,    0 ],
    ///      [ Sz,         0,            0,          0,    0 ],
    ///      [-h*Sz,  Jxy/2*S⁻,  Jxy/2*S⁺,  Jz*Sz,   I  ]]
    /// ```
    ///
    /// Left boundary: select last row (w_L dimension = 1).
    /// Right boundary: select first column (w_R dimension = 1).
    pub fn to_mpo(&self) -> Mpo {
        let n = self.n_sites;
        let d = 2usize;

        let i_mat = make_op_array(identity(2));
        let sp_mat = make_op_array(pauli_plus());
        let sm_mat = make_op_array(pauli_minus());
        // Sz = Z/2
        let sz_mat = make_op_array_scaled(pauli_z(), 0.5);
        let zero_mat = make_op_array(Operator::zeros(2));

        let mut tensors: Vec<Array4<C64>> = Vec::with_capacity(n);

        for site in 0..n {
            let chi_l = if site == 0 { 1 } else { 5 };
            let chi_r = if site == n - 1 { 1 } else { 5 };

            let mut t = Array4::<C64>::zeros((chi_l, chi_r, d, d));

            if n == 1 {
                // Single site: H = -h*Sz
                for s_in in 0..d {
                    for s_out in 0..d {
                        t[(0, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * sz_mat[s_in][s_out];
                    }
                }
            } else if site == 0 {
                // First site: chi_L = 1, chi_R = 5
                // Select row 4 (last row) of W:
                // (0,0)=-h*Sz, (0,1)=Jxy/2*S-, (0,2)=Jxy/2*S+, (0,3)=Jz*Sz, (0,4)=I
                for s_in in 0..d {
                    for s_out in 0..d {
                        t[(0, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * sz_mat[s_in][s_out];
                        t[(0, 1, s_in, s_out)] =
                            C64::new(self.jxy / 2.0, 0.0) * sm_mat[s_in][s_out];
                        t[(0, 2, s_in, s_out)] =
                            C64::new(self.jxy / 2.0, 0.0) * sp_mat[s_in][s_out];
                        t[(0, 3, s_in, s_out)] = C64::new(self.jz, 0.0) * sz_mat[s_in][s_out];
                        t[(0, 4, s_in, s_out)] = i_mat[s_in][s_out];
                    }
                }
            } else if site == n - 1 {
                // Last site: chi_L = 5, chi_R = 1
                // Select column 0 (first column) of W:
                // (0,0)=I, (1,0)=S+, (2,0)=S-, (3,0)=Sz, (4,0)=-h*Sz
                for s_in in 0..d {
                    for s_out in 0..d {
                        t[(0, 0, s_in, s_out)] = i_mat[s_in][s_out];
                        t[(1, 0, s_in, s_out)] = sp_mat[s_in][s_out];
                        t[(2, 0, s_in, s_out)] = sm_mat[s_in][s_out];
                        t[(3, 0, s_in, s_out)] = sz_mat[s_in][s_out];
                        t[(4, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * sz_mat[s_in][s_out];
                    }
                }
            } else {
                // Bulk sites: chi_L = chi_R = 5
                // W[wL, wR]:
                // Row 0: I, 0, 0, 0, 0
                // Row 1: S+, 0, 0, 0, 0
                // Row 2: S-, 0, 0, 0, 0
                // Row 3: Sz, 0, 0, 0, 0
                // Row 4: -h*Sz, Jxy/2*S-, Jxy/2*S+, Jz*Sz, I
                for s_in in 0..d {
                    for s_out in 0..d {
                        // Row 0
                        t[(0, 0, s_in, s_out)] = i_mat[s_in][s_out];
                        for wr in 1..5 {
                            t[(0, wr, s_in, s_out)] = zero_mat[s_in][s_out];
                        }
                        // Row 1
                        t[(1, 0, s_in, s_out)] = sp_mat[s_in][s_out];
                        for wr in 1..5 {
                            t[(1, wr, s_in, s_out)] = zero_mat[s_in][s_out];
                        }
                        // Row 2
                        t[(2, 0, s_in, s_out)] = sm_mat[s_in][s_out];
                        for wr in 1..5 {
                            t[(2, wr, s_in, s_out)] = zero_mat[s_in][s_out];
                        }
                        // Row 3
                        t[(3, 0, s_in, s_out)] = sz_mat[s_in][s_out];
                        for wr in 1..5 {
                            t[(3, wr, s_in, s_out)] = zero_mat[s_in][s_out];
                        }
                        // Row 4
                        t[(4, 0, s_in, s_out)] = C64::new(-self.h, 0.0) * sz_mat[s_in][s_out];
                        t[(4, 1, s_in, s_out)] =
                            C64::new(self.jxy / 2.0, 0.0) * sm_mat[s_in][s_out];
                        t[(4, 2, s_in, s_out)] =
                            C64::new(self.jxy / 2.0, 0.0) * sp_mat[s_in][s_out];
                        t[(4, 3, s_in, s_out)] = C64::new(self.jz, 0.0) * sz_mat[s_in][s_out];
                        t[(4, 4, s_in, s_out)] = i_mat[s_in][s_out];
                    }
                }
            }

            tensors.push(t);
        }

        Mpo::new(tensors, d).expect("HeisenbergXXZ::to_mpo: MPO construction failed")
    }
}

impl HamiltonianSystem for HeisenbergXXZ {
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
// Internal helpers
// ---------------------------------------------------------------------------

/// Build I^{⊗i} ⊗ op ⊗ I^{⊗(n-i-1)}.
fn single_site_op(n: usize, site: usize, op: &Operator) -> Operator {
    let mut result = identity(1);
    for k in 0..n {
        let local = if k == site { op.clone() } else { identity(2) };
        result = kron(&result, &local);
    }
    result
}

/// Build I^{⊗i} ⊗ op_a ⊗ op_b ⊗ I^{⊗(n-i-2)} for site i and i+1.
fn site_pair_op(n: usize, site: usize, op_a: &Operator, op_b: &Operator) -> Operator {
    let mut result = identity(1);
    for k in 0..n {
        let local = if k == site {
            op_a.clone()
        } else if k == site + 1 {
            op_b.clone()
        } else {
            identity(2)
        };
        result = kron(&result, &local);
    }
    result
}

/// Convert a 2×2 `Operator` to a fixed-size array of `C64`.
fn make_op_array(op: Operator) -> [[C64; 2]; 2] {
    let data = op.data();
    [[data[(0, 0)], data[(0, 1)]], [data[(1, 0)], data[(1, 1)]]]
}

/// Convert a 2×2 `Operator` scaled by `scale` to a fixed-size array.
fn make_op_array_scaled(op: Operator, scale: f64) -> [[C64; 2]; 2] {
    let data = op.data();
    [
        [data[(0, 0)] * scale, data[(0, 1)] * scale],
        [data[(1, 0)] * scale, data[(1, 1)] * scale],
    ]
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_heisenberg_hermitian() {
        let model = HeisenbergXXZ::heisenberg(4, 1.0);
        let h = model.full_hamiltonian();
        assert!(
            h.is_hermitian(1e-10),
            "Heisenberg Hamiltonian must be Hermitian"
        );
    }

    #[test]
    fn test_heisenberg_mpo_expectation() {
        use ndarray::Array1;
        use quantars_tensor::Mps;

        // Neel state |0101> for 4-site isotropic Heisenberg
        let model = HeisenbergXXZ::heisenberg(4, 1.0);
        let mpo = model.to_mpo();

        let s0 = Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
        let s1 = Array1::from(vec![C64::new(0.0, 0.0), C64::new(1.0, 0.0)]);
        let mps = Mps::product_state(&[s0.clone(), s1.clone(), s0.clone(), s1.clone()]);

        let energy = mpo.expectation(&mps).unwrap();
        // Check it's real (Hermitian MPO)
        assert!(
            energy.im.abs() < 1e-10,
            "Energy must be real, got im={}",
            energy.im
        );
    }

    #[test]
    fn test_xxz_full_and_mpo_agree() {
        use ndarray::Array1;
        use quantars_tensor::Mps;

        let model = HeisenbergXXZ::xxz(3, 1.0, 0.5);
        let mpo = model.to_mpo();

        let s0 = Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
        let s1 = Array1::from(vec![C64::new(0.0, 0.0), C64::new(1.0, 0.0)]);

        // |010> state
        let mps = Mps::product_state(&[s0.clone(), s1.clone(), s0.clone()]);
        let mpo_energy = mpo.expectation(&mps).unwrap().re;

        // Compute via full Hamiltonian
        let h = model.full_hamiltonian();
        let psi = mps.to_state_vector();
        let ket = quantars_core::Ket::new(psi.clone()).unwrap();
        let exp_full = h.expectation(&ket).unwrap().re;

        assert!(
            (mpo_energy - exp_full).abs() < 1e-9,
            "MPO energy {} != full H energy {}",
            mpo_energy,
            exp_full
        );
    }
}
