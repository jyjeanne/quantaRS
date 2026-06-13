//! # quantars-wasm
//!
//! WebAssembly bindings for interactive educational tools, built with
//! `wasm-bindgen`. All exported types use plain `f64`/`Vec<f64>` interfaces
//! so they plug directly into JavaScript plotting libraries.
//!
//! Exposed demos (per the spec's application list):
//! - [`QubitState`] — single qubit with Bloch-sphere coordinates and gates
//! - [`WavePacket1D`] — analytic free Gaussian wave-packet spreading
//! - [`IsingQuenchDemo`] — live TEBD quench of a transverse-field Ising
//!   chain: site magnetizations and mid-chain entanglement growth
//!
//! Build for the browser with:
//! ```sh
//! wasm-pack build crates/quantars-wasm --target web
//! # or: cargo build -p quantars-wasm --target wasm32-unknown-unknown
//! ```
//!
//! The same code compiles natively, so the physics is unit-tested with plain
//! `cargo test`.

use ndarray::Array1;
use quantars_core::C64;
use quantars_manybody::Ising1D;
use quantars_manybody::algorithms::tebd::TebdGates;
use quantars_tensor::Mps;
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Bloch sphere
// ---------------------------------------------------------------------------

/// A single qubit |ψ⟩ = α|0⟩ + β|1⟩ for Bloch-sphere visualization.
///
/// Bloch vector: x = 2·Re(α*‾·β), y = 2·Im(α*‾·β), z = |α|² − |β|².
#[wasm_bindgen]
pub struct QubitState {
    alpha: C64,
    beta: C64,
}

#[wasm_bindgen]
impl QubitState {
    /// Start in |0⟩ (north pole).
    #[wasm_bindgen(constructor)]
    pub fn new() -> QubitState {
        QubitState {
            alpha: C64::new(1.0, 0.0),
            beta: C64::new(0.0, 0.0),
        }
    }

    /// Bloch x = ⟨X⟩.
    pub fn bloch_x(&self) -> f64 {
        2.0 * (self.alpha.conj() * self.beta).re
    }

    /// Bloch y = ⟨Y⟩.
    pub fn bloch_y(&self) -> f64 {
        2.0 * (self.alpha.conj() * self.beta).im
    }

    /// Bloch z = ⟨Z⟩.
    pub fn bloch_z(&self) -> f64 {
        self.alpha.norm_sqr() - self.beta.norm_sqr()
    }

    /// Measurement probabilities [P(0), P(1)].
    pub fn probabilities(&self) -> Vec<f64> {
        vec![self.alpha.norm_sqr(), self.beta.norm_sqr()]
    }

    /// Pauli-X gate (bit flip).
    pub fn apply_x(&mut self) {
        std::mem::swap(&mut self.alpha, &mut self.beta);
    }

    /// Pauli-Y gate.
    pub fn apply_y(&mut self) {
        let (a, b) = (self.alpha, self.beta);
        self.alpha = C64::new(0.0, -1.0) * b;
        self.beta = C64::new(0.0, 1.0) * a;
    }

    /// Pauli-Z gate (phase flip).
    pub fn apply_z(&mut self) {
        self.beta = -self.beta;
    }

    /// Hadamard gate.
    pub fn apply_h(&mut self) {
        let inv = 1.0 / 2f64.sqrt();
        let (a, b) = (self.alpha, self.beta);
        self.alpha = (a + b) * inv;
        self.beta = (a - b) * inv;
    }

    /// Rotation about the x axis: exp(−i·θ/2·X).
    pub fn rotate_x(&mut self, theta: f64) {
        let (c, s) = ((theta / 2.0).cos(), (theta / 2.0).sin());
        let (a, b) = (self.alpha, self.beta);
        self.alpha = a * c + b * C64::new(0.0, -s);
        self.beta = a * C64::new(0.0, -s) + b * c;
    }

    /// Rotation about the y axis: exp(−i·θ/2·Y).
    pub fn rotate_y(&mut self, theta: f64) {
        let (c, s) = ((theta / 2.0).cos(), (theta / 2.0).sin());
        let (a, b) = (self.alpha, self.beta);
        self.alpha = a * c - b * s;
        self.beta = a * s + b * c;
    }

    /// Rotation about the z axis: exp(−i·θ/2·Z).
    pub fn rotate_z(&mut self, theta: f64) {
        let half = theta / 2.0;
        self.alpha *= C64::new(half.cos(), -half.sin());
        self.beta *= C64::new(half.cos(), half.sin());
    }
}

impl Default for QubitState {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Wave packet
// ---------------------------------------------------------------------------

/// Free Gaussian wave packet on a 1D grid (ħ = m = 1).
///
/// Analytic evolution: a packet with initial width σ₀, centre x₀ and momentum
/// k₀ has |ψ(x,t)|² = N(x₀ + k₀·t, σ(t)²) with σ(t)² = σ₀² + (t/(2σ₀))².
#[wasm_bindgen]
pub struct WavePacket1D {
    x0: f64,
    k0: f64,
    sigma0: f64,
    x_min: f64,
    dx: f64,
    n_points: usize,
}

#[wasm_bindgen]
impl WavePacket1D {
    #[wasm_bindgen(constructor)]
    pub fn new(x0: f64, k0: f64, sigma0: f64, x_min: f64, x_max: f64, n_points: usize) -> Self {
        let n = n_points.max(2);
        WavePacket1D {
            x0,
            k0,
            sigma0: sigma0.abs().max(1e-6),
            x_min,
            dx: (x_max - x_min) / (n - 1) as f64,
            n_points: n,
        }
    }

    /// Spatial grid points.
    pub fn grid(&self) -> Vec<f64> {
        (0..self.n_points)
            .map(|i| self.x_min + i as f64 * self.dx)
            .collect()
    }

    /// Probability density |ψ(x, t)|² on the grid.
    pub fn density_at(&self, t: f64) -> Vec<f64> {
        let centre = self.x0 + self.k0 * t;
        let var = self.sigma0 * self.sigma0 + (t / (2.0 * self.sigma0)).powi(2);
        let norm = 1.0 / (2.0 * std::f64::consts::PI * var).sqrt();
        (0..self.n_points)
            .map(|i| {
                let x = self.x_min + i as f64 * self.dx;
                norm * (-(x - centre).powi(2) / (2.0 * var)).exp()
            })
            .collect()
    }

    /// Packet width σ(t).
    pub fn width_at(&self, t: f64) -> f64 {
        (self.sigma0 * self.sigma0 + (t / (2.0 * self.sigma0)).powi(2)).sqrt()
    }
}

// ---------------------------------------------------------------------------
// Entanglement exploration: live Ising quench
// ---------------------------------------------------------------------------

/// Interactive TEBD quench of a transverse-field Ising chain.
///
/// Starts from the all-up product state and evolves under
/// H = −J Σ Z·Z − h Σ X; each [`IsingQuenchDemo::step`] advances one Trotter
/// step. Magnetization and entanglement entropy are exposed for plotting —
/// the textbook demonstration of linear entanglement growth after a quench.
#[wasm_bindgen]
pub struct IsingQuenchDemo {
    mps: Option<Mps>,
    gates: TebdGates,
    config: quantars_manybody::TebdConfig,
    n_sites: usize,
    time: f64,
}

#[wasm_bindgen]
impl IsingQuenchDemo {
    #[wasm_bindgen(constructor)]
    pub fn new(n_sites: usize, j: f64, h: f64, dt: f64, chi_max: usize) -> IsingQuenchDemo {
        let n = n_sites.max(2);
        let model = Ising1D::new(n, j, h);
        let gates = TebdGates::from_ising(&model, dt, false);

        let s0 = Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
        let mps = Mps::product_state(&vec![s0; n]);

        IsingQuenchDemo {
            mps: Some(mps),
            gates,
            config: quantars_manybody::TebdConfig {
                dt,
                n_steps: 1,
                chi_max,
                tol: 1e-10,
                imaginary_time: false,
            },
            n_sites: n,
            time: 0.0,
        }
    }

    /// Advance one Trotter step of size `dt`.
    pub fn step(&mut self) {
        if let Some(state) = self.mps.take() {
            match quantars_manybody::tebd(state, &self.gates, &self.config) {
                Ok(result) => {
                    self.mps = Some(result.state);
                    self.time += self.config.dt;
                }
                Err(_) => {
                    // Keep the demo alive: reset to the initial product state.
                    let s0 = Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
                    self.mps = Some(Mps::product_state(&vec![s0; self.n_sites]));
                    self.time = 0.0;
                }
            }
        }
    }

    /// Current evolved time.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// ⟨Z_i⟩ for every site (length `n_sites`).
    pub fn magnetization(&self) -> Vec<f64> {
        let z = ndarray::array![
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            [C64::new(0.0, 0.0), C64::new(-1.0, 0.0)]
        ];
        match &self.mps {
            Some(mps) => (0..self.n_sites)
                .map(|i| {
                    mps.expectation_single_site(i, &z)
                        .map(|v| v.re)
                        .unwrap_or(f64::NAN)
                })
                .collect(),
            None => vec![f64::NAN; self.n_sites],
        }
    }

    /// Mid-chain von Neumann entanglement entropy.
    pub fn entanglement_entropy_mid(&mut self) -> f64 {
        let bond = self.n_sites / 2;
        match &mut self.mps {
            Some(mps) => mps.entanglement_entropy(bond).unwrap_or(f64::NAN),
            None => f64::NAN,
        }
    }

    /// Current maximum MPS bond dimension.
    pub fn max_bond_dim(&self) -> usize {
        self.mps.as_ref().map(|m| m.max_bond_dim()).unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Tests (run natively: the physics is target-independent)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bloch_vector_gates() {
        let mut q = QubitState::new();
        // |0⟩ → north pole.
        assert!((q.bloch_z() - 1.0).abs() < 1e-12);

        // H|0⟩ = |+⟩ → +x axis.
        q.apply_h();
        assert!((q.bloch_x() - 1.0).abs() < 1e-12);
        assert!(q.bloch_z().abs() < 1e-12);

        // Z|+⟩ = |−⟩ → −x axis.
        q.apply_z();
        assert!((q.bloch_x() + 1.0).abs() < 1e-12);

        // Rotations preserve the norm.
        q.rotate_x(0.7);
        q.rotate_y(1.3);
        q.rotate_z(2.1);
        let p = q.probabilities();
        assert!((p[0] + p[1] - 1.0).abs() < 1e-12);
        let r = q.bloch_x().powi(2) + q.bloch_y().powi(2) + q.bloch_z().powi(2);
        assert!(
            (r - 1.0).abs() < 1e-12,
            "pure state must stay on the sphere"
        );
    }

    #[test]
    fn test_wave_packet_normalized_and_spreading() {
        let wp = WavePacket1D::new(0.0, 2.0, 1.0, -30.0, 50.0, 2000);
        let dx = (50.0 - (-30.0)) / 1999.0;

        for &t in &[0.0, 1.0, 3.0] {
            let total: f64 = wp.density_at(t).iter().sum::<f64>() * dx;
            assert!((total - 1.0).abs() < 1e-6, "norm at t={}: {}", t, total);
        }
        // Width grows monotonically; centre moves with k0.
        assert!(wp.width_at(2.0) > wp.width_at(0.0));
        let d = wp.density_at(2.0);
        let grid = wp.grid();
        let peak = grid[d
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0];
        assert!((peak - 4.0).abs() < 0.1, "peak at {} (expected ≈ 4)", peak);
    }

    #[test]
    fn test_ising_quench_entropy_grows() {
        let mut demo = IsingQuenchDemo::new(8, 1.0, 1.0, 0.05, 16);

        let s_initial = demo.entanglement_entropy_mid();
        assert!(
            s_initial.abs() < 1e-10,
            "product state entropy: {}",
            s_initial
        );

        let m0 = demo.magnetization();
        assert!((m0[0] - 1.0).abs() < 1e-10);

        for _ in 0..20 {
            demo.step();
        }
        assert!((demo.time() - 1.0).abs() < 1e-12);

        let s_final = demo.entanglement_entropy_mid();
        assert!(
            s_final > 0.1,
            "entropy must grow after the quench, got {}",
            s_final
        );
        let m = demo.magnetization();
        assert!(m[0] < 1.0 && m[0] > -1.0 && m[0].is_finite());
    }
}
