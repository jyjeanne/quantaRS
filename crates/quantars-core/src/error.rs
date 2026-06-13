#[derive(Debug, thiserror::Error)]
pub enum QuantaError {
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("dimension mismatch: {0}")]
    DimensionMessage(String),
    #[error("did not converge after {0} iterations")]
    ConvergenceFailure(usize),
    #[error("invalid state: {0}")]
    InvalidState(String),
    #[error("numerical error: {0}")]
    NumericalError(String),
    #[error("index out of bounds: index {index} for size {size}")]
    IndexOutOfBounds { index: usize, size: usize },
}

pub type Result<T> = std::result::Result<T, QuantaError>;
