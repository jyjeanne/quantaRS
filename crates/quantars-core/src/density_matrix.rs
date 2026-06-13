use ndarray::Array2;

use crate::error::{QuantaError, Result};
use crate::ket::Ket;
use crate::operator::Operator;
use crate::scalar::C64;

/// A density matrix rho representing a (possibly mixed) quantum state.
/// For a normalized pure state |psi>, rho = |psi><psi|.
/// For a valid density matrix: rho = rho†, Tr(rho) = 1, rho >= 0.
#[derive(Debug, Clone)]
pub struct DensityMatrix {
    data: Array2<C64>,
}

impl DensityMatrix {
    // ---- Constructors -------------------------------------------------------

    /// Build a density matrix from a pure ket: rho = |psi><psi| / <psi|psi>.
    pub fn from_pure(ket: &Ket) -> Self {
        let n = ket.dim();
        let norm_sq = ket.norm_sq();
        let mut data = Array2::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                data[[i, j]] = ket.data()[i] * ket.data()[j].conj() / norm_sq;
            }
        }
        Self { data }
    }

    /// Build a density matrix from an Operator, validating that it is
    /// Hermitian (within 1e-10) and has non-negative diagonal (positive
    /// semidefinite check via diagonal — a full eigendecomposition is left to
    /// higher-level utilities).
    pub fn from_operator(op: Operator) -> Result<Self> {
        if !op.is_hermitian(1e-10) {
            return Err(QuantaError::InvalidState(
                "density matrix must be Hermitian".to_string(),
            ));
        }
        // Lightweight PSD check: all diagonal elements must have non-negative
        // real part (necessary but not sufficient; full check is expensive).
        let data = op.data().clone();
        let n = data.nrows();
        for i in 0..n {
            if data[[i, i]].re < -1e-10 {
                return Err(QuantaError::InvalidState(format!(
                    "density matrix is not positive semidefinite: diagonal[{}] = {}",
                    i,
                    data[[i, i]].re
                )));
            }
        }
        Ok(Self { data })
    }

    /// Wrap a raw matrix without Hermiticity/positivity validation.
    ///
    /// Intended for numerical integrators (e.g. Lindblad solvers) whose
    /// intermediate states can carry O(dt⁴) violations of positivity that
    /// would fail `from_operator`'s checks despite being physically sound.
    pub fn unchecked(data: Array2<C64>) -> Self {
        Self { data }
    }

    // ---- Accessors ----------------------------------------------------------

    /// Hilbert-space dimension (side length of the matrix).
    pub fn dim(&self) -> usize {
        self.data.nrows()
    }

    /// Reference to the underlying matrix data.
    pub fn data(&self) -> &Array2<C64> {
        &self.data
    }

    // ---- Physical quantities ------------------------------------------------

    /// Trace of rho (should be 1 for a normalised density matrix).
    pub fn trace(&self) -> C64 {
        let n = self.dim();
        (0..n).map(|i| self.data[[i, i]]).sum()
    }

    /// Purity Tr(rho^2).  Equal to 1 for pure states, < 1 for mixed states.
    pub fn purity(&self) -> f64 {
        let n = self.dim();
        // Tr(rho^2) = sum_{i,j} |rho_{ij}|^2  (since rho is Hermitian)
        let mut val = C64::new(0.0, 0.0);
        for i in 0..n {
            for j in 0..n {
                val += self.data[[i, j]] * self.data[[j, i]];
            }
        }
        val.re
    }

    /// Expectation value of an observable: Tr(rho * obs).
    pub fn expectation(&self, obs: &Operator) -> Result<C64> {
        let (ro, co) = obs.shape();
        let n = self.dim();
        if ro != n || co != n {
            return Err(QuantaError::DimensionMismatch {
                expected: n,
                got: ro,
            });
        }
        // Tr(rho * obs) = sum_i (rho * obs)_{ii} = sum_{i,k} rho_{ik} * obs_{ki}
        let mut val = C64::new(0.0, 0.0);
        for i in 0..n {
            for k in 0..n {
                val += self.data[[i, k]] * obs.data()[[k, i]];
            }
        }
        Ok(val)
    }

    /// Partial trace over the second subsystem.
    ///
    /// The full system has dimension `total_first * total_second` where
    /// `total_second = self.dim() / total_first`.  The resulting density matrix
    /// acts on the first subsystem of dimension `keep_first`.
    ///
    /// # Arguments
    /// * `keep_first`  – Hilbert-space dimension of the first (kept) subsystem.
    /// * `total_first` – Same value (kept for API symmetry with potential
    ///   future use); must equal `keep_first`.
    pub fn partial_trace(&self, keep_first: usize, total_first: usize) -> Result<DensityMatrix> {
        if keep_first != total_first {
            return Err(QuantaError::InvalidState(
                "keep_first must equal total_first in this implementation".to_string(),
            ));
        }
        let dim_total = self.dim();
        if !dim_total.is_multiple_of(total_first) {
            return Err(QuantaError::DimensionMessage(format!(
                "total dimension {} is not divisible by first subsystem dimension {}",
                dim_total, total_first
            )));
        }
        let dim_second = dim_total / total_first;
        let d1 = keep_first;
        let d2 = dim_second;

        // rho_A[i1, i2] = sum_j rho[i1*d2 + j, i2*d2 + j]
        let mut out = Array2::<C64>::zeros((d1, d1));
        for i1 in 0..d1 {
            for i2 in 0..d1 {
                for j in 0..d2 {
                    out[[i1, i2]] += self.data[[i1 * d2 + j, i2 * d2 + j]];
                }
            }
        }
        Ok(DensityMatrix { data: out })
    }
}
