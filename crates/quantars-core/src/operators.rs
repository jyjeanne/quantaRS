use crate::error::Result;
use crate::operator::Operator;
use crate::scalar::C64;

// ---- Pauli matrices ---------------------------------------------------------

/// Pauli-X (bit-flip) operator: [[0,1],[1,0]].
pub fn pauli_x() -> Operator {
    Operator::from_fn(2, |i, j| match (i, j) {
        (0, 1) | (1, 0) => C64::new(1.0, 0.0),
        _ => C64::new(0.0, 0.0),
    })
}

/// Pauli-Y operator: [[0,-i],[i,0]].
pub fn pauli_y() -> Operator {
    Operator::from_fn(2, |i, j| match (i, j) {
        (0, 1) => C64::new(0.0, -1.0),
        (1, 0) => C64::new(0.0, 1.0),
        _ => C64::new(0.0, 0.0),
    })
}

/// Pauli-Z (phase-flip) operator: [[1,0],[0,-1]].
pub fn pauli_z() -> Operator {
    Operator::from_fn(2, |i, j| match (i, j) {
        (0, 0) => C64::new(1.0, 0.0),
        (1, 1) => C64::new(-1.0, 0.0),
        _ => C64::new(0.0, 0.0),
    })
}

/// 2×2 identity operator (often written as sigma_0 or I_2).
pub fn pauli_i() -> Operator {
    Operator::eye(2)
}

/// Raising operator sigma_+ = (X + iY)/2 = [[0,1],[0,0]].
pub fn pauli_plus() -> Operator {
    Operator::from_fn(2, |i, j| match (i, j) {
        (0, 1) => C64::new(1.0, 0.0),
        _ => C64::new(0.0, 0.0),
    })
}

/// Lowering operator sigma_- = (X - iY)/2 = [[0,0],[1,0]].
pub fn pauli_minus() -> Operator {
    Operator::from_fn(2, |i, j| match (i, j) {
        (1, 0) => C64::new(1.0, 0.0),
        _ => C64::new(0.0, 0.0),
    })
}

// ---- General utilities ------------------------------------------------------

/// n×n identity operator.
pub fn identity(n: usize) -> Operator {
    Operator::eye(n)
}

/// Kronecker (tensor) product of two operators.
///
/// For an m×m operator `a` and an n×n operator `b`, the result is an
/// (mn)×(mn) operator where entry `(i*n+k, j*n+l) = a[i,j] * b[k,l]`.
pub fn kron(a: &Operator, b: &Operator) -> Operator {
    a.kron(b)
}

/// Commutator [A, B] = AB - BA.
pub fn commutator(a: &Operator, b: &Operator) -> Result<Operator> {
    let ab = a.compose(b)?;
    let ba = b.compose(a)?;
    ab.add_scaled(&ba, C64::new(-1.0, 0.0))
}

/// Anti-commutator {A, B} = AB + BA.
pub fn anticommutator(a: &Operator, b: &Operator) -> Result<Operator> {
    let ab = a.compose(b)?;
    let ba = b.compose(a)?;
    ab.add_scaled(&ba, C64::new(1.0, 0.0))
}
