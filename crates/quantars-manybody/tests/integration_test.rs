//! Cross-crate integration tests: models → MPO → DMRG/TEBD → observables.

use ndarray::Array1;
use quantars_core::C64;
use quantars_manybody::algorithms::tebd::{TebdConfig, TebdGates, tebd};
use quantars_manybody::{DmrgConfig, HeisenbergXXZ, Ising1D, dmrg};
use quantars_tensor::Mps;

fn exact_ground_energy(h: &quantars_core::Operator) -> f64 {
    quantars_linalg::eigh(h.data()).unwrap().eigenvalues[0]
}

#[test]
fn ising_full_hamiltonian_is_hermitian() {
    let model = Ising1D::new(4, 1.0, 0.7);
    assert!(model.full_hamiltonian().is_hermitian(1e-12));
}

#[test]
fn dmrg_energy_decreases_with_larger_chi() {
    // For a critical chain (h = J), a larger bond dimension must not give a
    // higher variational energy.
    let model = Ising1D::new(8, 1.0, 1.0);
    let mpo = model.to_mpo();

    let e_small = dmrg(
        &mpo,
        &DmrgConfig {
            chi_max: 2,
            n_sweeps: 8,
            ..Default::default()
        },
    )
    .unwrap()
    .energy;

    let e_large = dmrg(
        &mpo,
        &DmrgConfig {
            chi_max: 16,
            n_sweeps: 8,
            ..Default::default()
        },
    )
    .unwrap()
    .energy;

    assert!(
        e_large <= e_small + 1e-9,
        "chi=16 energy {} should be <= chi=2 energy {}",
        e_large,
        e_small
    );
}

#[test]
fn dmrg_matches_exact_diagonalization_ising() {
    let model = Ising1D::new(6, 1.0, 0.8);
    let exact = exact_ground_energy(&model.full_hamiltonian());
    let result = dmrg(
        &model.to_mpo(),
        &DmrgConfig {
            chi_max: 16,
            n_sweeps: 12,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (result.energy - exact).abs() < 1e-6,
        "DMRG {} vs exact {}",
        result.energy,
        exact
    );
}

#[test]
fn dmrg_matches_exact_diagonalization_heisenberg() {
    let model = HeisenbergXXZ::xxz(6, 1.0, 0.5);
    let exact = exact_ground_energy(&model.full_hamiltonian());
    let result = dmrg(
        &model.to_mpo(),
        &DmrgConfig {
            chi_max: 16,
            n_sweeps: 12,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (result.energy - exact).abs() < 1e-6,
        "DMRG {} vs exact {}",
        result.energy,
        exact
    );
}

#[test]
fn mps_state_vector_roundtrip() {
    // Random-ish normalized 3-qubit state.
    let raw = [0.1, -0.4, 0.3, 0.2, -0.1, 0.5, 0.25, -0.35];
    let norm: f64 = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
    let psi = Array1::from(
        raw.iter()
            .map(|&v| C64::new(v / norm, 0.0))
            .collect::<Vec<_>>(),
    );

    let mps = Mps::from_state_vector(&psi, 3, 2, 8).unwrap();
    let psi2 = mps.to_state_vector();
    for (a, b) in psi.iter().zip(psi2.iter()) {
        assert!((a - b).norm() < 1e-10, "roundtrip mismatch: {} vs {}", a, b);
    }
}

#[test]
fn imaginary_tebd_approaches_dmrg_ground_state() {
    let model = Ising1D::new(6, 1.0, 0.5);
    let mpo = model.to_mpo();

    let dmrg_energy = dmrg(
        &mpo,
        &DmrgConfig {
            chi_max: 16,
            n_sweeps: 10,
            ..Default::default()
        },
    )
    .unwrap()
    .energy;

    let dt = 0.05;
    let gates = TebdGates::from_ising(&model, dt, true);
    let s0 = Array1::from(vec![C64::new(1.0, 0.0), C64::new(0.0, 0.0)]);
    let initial = Mps::product_state(&vec![s0; 6]);
    let result = tebd(
        initial,
        &gates,
        &TebdConfig {
            dt,
            n_steps: 600,
            chi_max: 16,
            tol: 1e-12,
            imaginary_time: true,
        },
    )
    .unwrap();

    let tebd_energy = mpo.expectation(&result.state).unwrap().re / result.state.norm_sq();
    assert!(
        (tebd_energy - dmrg_energy).abs() < 1e-2,
        "TEBD {} vs DMRG {}",
        tebd_energy,
        dmrg_energy
    );
}
