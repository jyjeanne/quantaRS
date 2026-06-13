use ndarray::Array2;
use std::ops::{Add, Mul, Neg};

use crate::error::{QuantaError, Result};
use crate::ket::Ket;
use crate::scalar::C64;

/// A linear operator on a finite-dimensional Hilbert space, represented as a
/// complex matrix.  Square matrices are the common case; `new_rect` allows
/// non-square matrices for intermediate computations such as outer products.
#[derive(Debug, Clone)]
pub struct Operator {
    data: Array2<C64>,
}

impl Operator {
    // ---- Constructors -------------------------------------------------------

    /// Create an Operator from a square matrix. Returns an error if the matrix
    /// is not square.
    pub fn new(data: Array2<C64>) -> Result<Self> {
        let (r, c) = data.dim();
        if r != c {
            return Err(QuantaError::DimensionMessage(format!(
                "operator matrix must be square, got {}x{}",
                r, c
            )));
        }
        Ok(Self { data })
    }

    /// Create an Operator from an arbitrary (potentially non-square) matrix.
    /// Intended for internal use (e.g., outer products).
    pub fn new_rect(data: Array2<C64>) -> Self {
        Self { data }
    }

    /// Create an n×n zero matrix.
    pub fn zeros(n: usize) -> Self {
        Self {
            data: Array2::zeros((n, n)),
        }
    }

    /// Create an n×n identity matrix.
    pub fn eye(n: usize) -> Self {
        let mut data = Array2::zeros((n, n));
        for i in 0..n {
            data[[i, i]] = C64::new(1.0, 0.0);
        }
        Self { data }
    }

    /// Create an n×n operator via a closure `f(row, col) -> C64`.
    pub fn from_fn(n: usize, f: impl Fn(usize, usize) -> C64) -> Self {
        let data = Array2::from_shape_fn((n, n), |(i, j)| f(i, j));
        Self { data }
    }

    // ---- Accessors ----------------------------------------------------------

    /// Return the side length for square matrices, or the number of rows for
    /// non-square matrices.
    pub fn dim(&self) -> usize {
        self.data.nrows()
    }

    /// Return the (rows, cols) shape.
    pub fn shape(&self) -> (usize, usize) {
        self.data.dim()
    }

    /// Return a reference to the underlying matrix data.
    pub fn data(&self) -> &Array2<C64> {
        &self.data
    }

    // ---- Core operations ----------------------------------------------------

    /// Apply the operator to a ket: |out> = O |ket>.
    pub fn apply(&self, ket: &Ket) -> Result<Ket> {
        let (r, c) = self.data.dim();
        if c != ket.dim() {
            return Err(QuantaError::DimensionMismatch {
                expected: c,
                got: ket.dim(),
            });
        }
        let mut out = ndarray::Array1::<C64>::zeros(r);
        for i in 0..r {
            out[i] = (0..c).map(|j| self.data[[i, j]] * ket.data()[j]).sum();
        }
        Ket::new(out)
    }

    /// Matrix product: self * other.
    pub fn compose(&self, other: &Operator) -> Result<Operator> {
        let (r1, c1) = self.data.dim();
        let (r2, c2) = other.data.dim();
        if c1 != r2 {
            return Err(QuantaError::DimensionMismatch {
                expected: c1,
                got: r2,
            });
        }
        let mut out = Array2::zeros((r1, c2));
        for i in 0..r1 {
            for j in 0..c2 {
                out[[i, j]] = (0..c1)
                    .map(|k| self.data[[i, k]] * other.data[[k, j]])
                    .sum();
            }
        }
        Ok(Operator::new_rect(out))
    }

    /// Conjugate transpose (adjoint / dagger) of the operator.
    pub fn adjoint(&self) -> Operator {
        let (r, c) = self.data.dim();
        let mut out = Array2::zeros((c, r));
        for i in 0..r {
            for j in 0..c {
                out[[j, i]] = self.data[[i, j]].conj();
            }
        }
        Operator::new_rect(out)
    }

    /// Trace: sum of diagonal elements.
    pub fn trace(&self) -> C64 {
        let n = self.data.nrows().min(self.data.ncols());
        (0..n).map(|i| self.data[[i, i]]).sum()
    }

    /// Check whether the operator is Hermitian: ||A - A†||_F < tol.
    pub fn is_hermitian(&self, tol: f64) -> bool {
        let (r, c) = self.data.dim();
        if r != c {
            return false;
        }
        let adj = self.adjoint();
        let diff = &self.data - &adj.data;
        let frob_sq: f64 = diff.iter().map(|x| x.norm_sqr()).sum();
        frob_sq.sqrt() < tol
    }

    /// Kronecker (tensor) product of two operators.
    pub fn kron(&self, other: &Operator) -> Operator {
        let (m, n) = self.data.dim();
        let (p, q) = other.data.dim();
        let mut out = Array2::zeros((m * p, n * q));
        for i in 0..m {
            for j in 0..n {
                for k in 0..p {
                    for l in 0..q {
                        out[[i * p + k, j * q + l]] = self.data[[i, j]] * other.data[[k, l]];
                    }
                }
            }
        }
        Operator::new_rect(out)
    }

    /// Expectation value <ket|O|ket>.
    pub fn expectation(&self, ket: &Ket) -> Result<C64> {
        let o_ket = self.apply(ket)?;
        ket.inner(&o_ket)
    }

    /// Compute self + scale * other, requiring matching dimensions.
    pub fn add_scaled(&self, other: &Operator, scale: C64) -> Result<Operator> {
        let (r1, c1) = self.data.dim();
        let (r2, c2) = other.data.dim();
        if r1 != r2 || c1 != c2 {
            return Err(QuantaError::DimensionMessage(format!(
                "add_scaled: shape mismatch {}x{} vs {}x{}",
                r1, c1, r2, c2
            )));
        }
        let out = &self.data + &other.data.mapv(|x| x * scale);
        Ok(Operator::new_rect(out))
    }
}

// ---- Arithmetic operators ---------------------------------------------------

impl Add for Operator {
    type Output = Operator;
    fn add(self, rhs: Operator) -> Operator {
        Operator::new_rect(&self.data + &rhs.data)
    }
}

impl Add for &Operator {
    type Output = Operator;
    fn add(self, rhs: &Operator) -> Operator {
        Operator::new_rect(&self.data + &rhs.data)
    }
}

impl Mul for Operator {
    type Output = Operator;
    fn mul(self, rhs: Operator) -> Operator {
        self.compose(&rhs)
            .expect("Operator Mul: dimension mismatch")
    }
}

impl Mul for &Operator {
    type Output = Operator;
    fn mul(self, rhs: &Operator) -> Operator {
        self.compose(rhs).expect("Operator Mul: dimension mismatch")
    }
}

impl Mul<C64> for Operator {
    type Output = Operator;
    fn mul(self, scalar: C64) -> Operator {
        Operator::new_rect(self.data.mapv(|x| x * scalar))
    }
}

impl Mul<C64> for &Operator {
    type Output = Operator;
    fn mul(self, scalar: C64) -> Operator {
        Operator::new_rect(self.data.mapv(|x| x * scalar))
    }
}

impl Mul<f64> for Operator {
    type Output = Operator;
    fn mul(self, scalar: f64) -> Operator {
        Operator::new_rect(self.data.mapv(|x| x * scalar))
    }
}

impl Neg for Operator {
    type Output = Operator;
    fn neg(self) -> Operator {
        Operator::new_rect(self.data.mapv(|x| -x))
    }
}
