use std::ops::Deref;

use crate::error::{QuantaError, Result};
use crate::ket::Ket;
use crate::operator::Operator;
use crate::scalar::C64;

/// A Hermitian operator representing the energy observable of a quantum system.
///
/// Enforces Hermiticity so that physical constraints (real eigenvalues, unitary
/// time evolution) are guaranteed by construction.
#[derive(Debug, Clone)]
pub struct Hamiltonian {
    op: Operator,
}

impl Hamiltonian {
    // ---- Constructors -------------------------------------------------------

    /// Create a Hamiltonian from an Operator, validating Hermiticity within
    /// a tolerance of 1e-10.
    pub fn new(op: Operator) -> Result<Self> {
        if !op.is_hermitian(1e-10) {
            return Err(QuantaError::InvalidState(
                "Hamiltonian must be Hermitian".to_string(),
            ));
        }
        Ok(Self { op })
    }

    /// Create a Hamiltonian without validation. Intended for internal use where
    /// Hermiticity is guaranteed by construction.
    pub fn unchecked(op: Operator) -> Self {
        Self { op }
    }

    /// Create an n×n Hamiltonian via a closure `f(row, col) -> C64`.
    /// No Hermiticity validation is performed; the caller is responsible.
    pub fn from_fn(n: usize, f: impl Fn(usize, usize) -> C64) -> Self {
        Self {
            op: Operator::from_fn(n, f),
        }
    }

    // ---- Accessors ----------------------------------------------------------

    /// Return a reference to the underlying Operator.
    pub fn operator(&self) -> &Operator {
        &self.op
    }

    /// Hilbert-space dimension.
    pub fn dim(&self) -> usize {
        self.op.dim()
    }

    // ---- Operations ---------------------------------------------------------

    /// Apply the Hamiltonian to a ket: H |ket>.
    pub fn apply(&self, ket: &Ket) -> Result<Ket> {
        self.op.apply(ket)
    }

    /// Kronecker (tensor) product of two Hamiltonians.
    /// H_A ⊗ H_B is Hermitian whenever H_A and H_B are Hermitian.
    pub fn kron(&self, other: &Hamiltonian) -> Hamiltonian {
        Hamiltonian::unchecked(self.op.kron(&other.op))
    }

    /// Add two Hamiltonians of the same dimension.
    /// The sum of two Hermitian operators is Hermitian.
    pub fn add(&self, other: &Hamiltonian) -> Result<Hamiltonian> {
        if self.dim() != other.dim() {
            return Err(QuantaError::DimensionMismatch {
                expected: self.dim(),
                got: other.dim(),
            });
        }
        let combined = self.op.add_scaled(&other.op, C64::new(1.0, 0.0))?;
        Ok(Hamiltonian::unchecked(combined))
    }

    /// Scale the Hamiltonian by a real factor.
    /// Scaling by a real number preserves Hermiticity.
    pub fn scale(&self, factor: f64) -> Hamiltonian {
        Hamiltonian::unchecked(self.op.clone() * factor)
    }
}

// ---- Deref ------------------------------------------------------------------

impl Deref for Hamiltonian {
    type Target = Operator;

    fn deref(&self) -> &Operator {
        &self.op
    }
}
