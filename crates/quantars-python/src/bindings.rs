//! PyO3 class and function definitions for the `quantars` Python module.

use ndarray::Array2;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use quantars_core::C64;
use quantars_manybody::{DmrgConfig, TdvpConfig, dmrg, tdvp};
use quantars_tensor::Mps;

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn pauli_z_matrix() -> Array2<C64> {
    let mut z = Array2::<C64>::zeros((2, 2));
    z[(0, 0)] = C64::new(1.0, 0.0);
    z[(1, 1)] = C64::new(-1.0, 0.0);
    z
}

/// Ground state returned by `dmrg()` — wraps the optimized MPS together with
/// the converged energy.
#[pyclass(name = "GroundState")]
pub struct PyGroundState {
    #[pyo3(get)]
    energy: f64,
    #[pyo3(get)]
    energies: Vec<f64>,
    #[pyo3(get)]
    sweeps_done: usize,
    state: Mps,
}

#[pymethods]
impl PyGroundState {
    /// Maximum MPS bond dimension of the optimized state.
    #[getter]
    fn max_bond_dim(&self) -> usize {
        self.state.max_bond_dim()
    }

    /// Von Neumann entanglement entropy across the bond between sites
    /// `bond−1` and `bond`.
    fn entanglement_entropy(&mut self, bond: usize) -> PyResult<f64> {
        self.state.entanglement_entropy(bond).map_err(err)
    }

    /// Normalized ⟨Z_site⟩ expectation value.
    fn expectation_z(&self, site: usize) -> PyResult<f64> {
        let z = pauli_z_matrix();
        Ok(self
            .state
            .expectation_single_site(site, &z)
            .map_err(err)?
            .re)
    }

    /// Normalized two-point correlator ⟨Z_i Z_j⟩ (i < j).
    fn correlation_zz(&self, i: usize, j: usize) -> PyResult<f64> {
        let z = pauli_z_matrix();
        Ok(self.state.correlation(i, &z, j, &z).map_err(err)?.re)
    }

    fn __repr__(&self) -> String {
        format!(
            "GroundState(energy={:.12}, sweeps={}, chi={})",
            self.energy,
            self.sweeps_done,
            self.state.max_bond_dim()
        )
    }
}

/// 1D transverse-field Ising model: H = −J Σ Z_i Z_{i+1} − h Σ X_i.
#[pyclass(name = "Ising1D")]
pub struct PyIsing1D {
    inner: quantars_manybody::Ising1D,
}

#[pymethods]
impl PyIsing1D {
    #[new]
    #[pyo3(signature = (n_sites, j=1.0, h=1.0))]
    fn new(n_sites: usize, j: f64, h: f64) -> Self {
        PyIsing1D {
            inner: quantars_manybody::Ising1D::new(n_sites, j, h),
        }
    }

    #[getter]
    fn n_sites(&self) -> usize {
        self.inner.n_sites
    }

    /// Two-site DMRG ground-state search.
    #[pyo3(signature = (chi_max=32, n_sweeps=10, tol=1e-10))]
    fn dmrg(&self, chi_max: usize, n_sweeps: usize, tol: f64) -> PyResult<PyGroundState> {
        let config = DmrgConfig {
            chi_max,
            n_sweeps,
            tol,
            ..Default::default()
        };
        let result = dmrg(&self.inner.to_mpo(), &config).map_err(err)?;
        Ok(PyGroundState {
            energy: result.energy,
            energies: result.energies,
            sweeps_done: result.sweeps_done,
            state: result.state,
        })
    }

    /// Real-time evolution of the all-up product state with two-site TDVP;
    /// returns ⟨Z_i⟩ at the final time for every site.
    #[pyo3(signature = (t_final, dt=0.01, chi_max=32))]
    fn tdvp_quench_z(&self, t_final: f64, dt: f64, chi_max: usize) -> PyResult<Vec<f64>> {
        let n_steps = (t_final / dt).round().max(1.0) as usize;
        let n = self.inner.n_sites;

        let s0 = ndarray::Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
        let initial = Mps::product_state(&vec![s0; n]);

        let config = TdvpConfig {
            dt,
            n_steps,
            chi_max,
            ..Default::default()
        };
        let result = tdvp(initial, &self.inner.to_mpo(), &config).map_err(err)?;

        let z = pauli_z_matrix();
        (0..n)
            .map(|i| Ok(result.state.expectation_single_site(i, &z).map_err(err)?.re))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Ising1D(n_sites={}, j={}, h={})",
            self.inner.n_sites, self.inner.j, self.inner.h
        )
    }
}

/// 1D XXZ Heisenberg model:
/// H = Σ [Jxy/2 (S⁺S⁻ + S⁻S⁺) + Jz SzSz] − h Σ Sz.
#[pyclass(name = "HeisenbergXXZ")]
pub struct PyHeisenbergXXZ {
    inner: quantars_manybody::HeisenbergXXZ,
}

#[pymethods]
impl PyHeisenbergXXZ {
    #[new]
    #[pyo3(signature = (n_sites, jxy=1.0, jz=1.0, h=0.0))]
    fn new(n_sites: usize, jxy: f64, jz: f64, h: f64) -> Self {
        PyHeisenbergXXZ {
            inner: quantars_manybody::HeisenbergXXZ::new(n_sites, jxy, jz, h),
        }
    }

    /// Isotropic Heisenberg chain (Jxy = Jz = j, h = 0).
    #[staticmethod]
    fn heisenberg(n_sites: usize, j: f64) -> Self {
        PyHeisenbergXXZ {
            inner: quantars_manybody::HeisenbergXXZ::heisenberg(n_sites, j),
        }
    }

    #[getter]
    fn n_sites(&self) -> usize {
        self.inner.n_sites
    }

    /// Two-site DMRG ground-state search.
    #[pyo3(signature = (chi_max=32, n_sweeps=10, tol=1e-10))]
    fn dmrg(&self, chi_max: usize, n_sweeps: usize, tol: f64) -> PyResult<PyGroundState> {
        let config = DmrgConfig {
            chi_max,
            n_sweeps,
            tol,
            ..Default::default()
        };
        let result = dmrg(&self.inner.to_mpo(), &config).map_err(err)?;
        Ok(PyGroundState {
            energy: result.energy,
            energies: result.energies,
            sweeps_done: result.sweeps_done,
            state: result.state,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "HeisenbergXXZ(n_sites={}, jxy={}, jz={}, h={})",
            self.inner.n_sites, self.inner.jxy, self.inner.jz, self.inner.h
        )
    }
}

/// The `quantars` Python module.
#[pymodule]
fn quantars(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyIsing1D>()?;
    m.add_class::<PyHeisenbergXXZ>()?;
    m.add_class::<PyGroundState>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
