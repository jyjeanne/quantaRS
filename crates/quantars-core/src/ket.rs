use ndarray::Array1;
use num_complex::ComplexFloat;
use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

use crate::bra::Bra;
use crate::error::{QuantaError, Result};
use crate::operator::Operator;
use crate::scalar::C64;

/// A quantum state vector (column vector) in a finite-dimensional Hilbert space.
#[derive(Debug, Clone)]
pub struct Ket {
    data: Array1<C64>,
}

impl Ket {
    /// Create a Ket from an ndarray Array1. Validates non-zero length.
    pub fn new(data: Array1<C64>) -> Result<Self> {
        if data.is_empty() {
            return Err(QuantaError::InvalidState(
                "ket must have non-zero dimension".to_string(),
            ));
        }
        Ok(Self { data })
    }

    /// Create a zero ket of the given dimension.
    pub fn zero(dim: usize) -> Self {
        Self {
            data: Array1::zeros(dim),
        }
    }

    /// Create a computational basis ket |index> in a dim-dimensional space.
    pub fn basis(dim: usize, index: usize) -> Self {
        let mut data = Array1::zeros(dim);
        data[index] = C64::new(1.0, 0.0);
        Self { data }
    }

    /// Create a Ket from a Vec<C64>.
    pub fn from_vec(v: Vec<C64>) -> Result<Self> {
        if v.is_empty() {
            return Err(QuantaError::InvalidState(
                "ket must have non-zero dimension".to_string(),
            ));
        }
        Ok(Self {
            data: Array1::from_vec(v),
        })
    }

    /// Return the dimension of this ket.
    pub fn dim(&self) -> usize {
        self.data.len()
    }

    /// Return a reference to the underlying data array.
    pub fn data(&self) -> &Array1<C64> {
        &self.data
    }

    /// Return a mutable reference to the underlying data array.
    pub fn data_mut(&mut self) -> &mut Array1<C64> {
        &mut self.data
    }

    /// Compute the squared norm: sum of |c_i|^2.
    pub fn norm_sq(&self) -> f64 {
        self.data.iter().map(|c| c.norm_sqr()).sum()
    }

    /// Compute the norm: sqrt(sum of |c_i|^2).
    pub fn norm(&self) -> f64 {
        self.norm_sq().sqrt()
    }

    /// Normalize the ket in place. Fails if the norm is zero.
    pub fn normalize(&mut self) -> Result<()> {
        let n = self.norm();
        if n < f64::EPSILON {
            return Err(QuantaError::NumericalError(
                "cannot normalize a zero ket".to_string(),
            ));
        }
        self.data.mapv_inplace(|c| c / n);
        Ok(())
    }

    /// Compute the inner product <self|other> = sum_i conj(self_i) * other_i.
    pub fn inner(&self, other: &Ket) -> Result<C64> {
        if self.dim() != other.dim() {
            return Err(QuantaError::DimensionMismatch {
                expected: self.dim(),
                got: other.dim(),
            });
        }
        let val = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a.conj() * b)
            .sum();
        Ok(val)
    }

    /// Compute the outer product |self><other|, yielding an Operator.
    pub fn outer(&self, other: &Ket) -> Result<Operator> {
        let m = self.dim();
        let n = other.dim();
        let mut mat = ndarray::Array2::zeros((m, n));
        for i in 0..m {
            for j in 0..n {
                mat[[i, j]] = self.data[i] * other.data[j].conj();
            }
        }
        Ok(Operator::new_rect(mat))
    }

    /// Compute the tensor (Kronecker) product of this ket with another.
    pub fn tensor_product(&self, other: &Ket) -> Ket {
        let m = self.dim();
        let n = other.dim();
        let mut data = Array1::zeros(m * n);
        for i in 0..m {
            for j in 0..n {
                data[i * n + j] = self.data[i] * other.data[j];
            }
        }
        Ket { data }
    }

    /// Convert to the dual Bra (complex conjugate of each component).
    pub fn to_bra(&self) -> Bra {
        Bra::from_ket(self)
    }
}

// ---- Display ----------------------------------------------------------------

impl fmt::Display for Ket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "|ψ⟩ = [")?;
        for (i, c) in self.data.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "({:.4}+{:.4}i)", c.re, c.im)?;
        }
        write!(f, "]")
    }
}

// ---- Arithmetic operators ---------------------------------------------------

impl Add for Ket {
    type Output = Ket;
    fn add(self, rhs: Ket) -> Ket {
        Ket {
            data: self.data + rhs.data,
        }
    }
}

impl Add for &Ket {
    type Output = Ket;
    fn add(self, rhs: &Ket) -> Ket {
        Ket {
            data: &self.data + &rhs.data,
        }
    }
}

impl Sub for Ket {
    type Output = Ket;
    fn sub(self, rhs: Ket) -> Ket {
        Ket {
            data: self.data - rhs.data,
        }
    }
}

impl Sub for &Ket {
    type Output = Ket;
    fn sub(self, rhs: &Ket) -> Ket {
        Ket {
            data: &self.data - &rhs.data,
        }
    }
}

impl Mul<C64> for Ket {
    type Output = Ket;
    fn mul(self, scalar: C64) -> Ket {
        Ket {
            data: self.data.mapv(|c| c * scalar),
        }
    }
}

impl Mul<C64> for &Ket {
    type Output = Ket;
    fn mul(self, scalar: C64) -> Ket {
        Ket {
            data: self.data.mapv(|c| c * scalar),
        }
    }
}

impl Mul<f64> for Ket {
    type Output = Ket;
    fn mul(self, scalar: f64) -> Ket {
        Ket {
            data: self.data.mapv(|c| c * scalar),
        }
    }
}

impl Neg for Ket {
    type Output = Ket;
    fn neg(self) -> Ket {
        Ket {
            data: self.data.mapv(|c| -c),
        }
    }
}

// ---- QuantumState trait -----------------------------------------------------

impl crate::traits::QuantumState for Ket {
    fn dim(&self) -> usize {
        self.dim()
    }

    fn norm(&self) -> f64 {
        self.norm()
    }

    fn normalize(&mut self) -> Result<()> {
        self.normalize()
    }
}
