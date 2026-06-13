//! Ground state of the 1D transverse-field Ising model via two-site DMRG.
//!
//! Run with: cargo run --release -p quantars-manybody --example ising_dmrg

use quantars_manybody::{DmrgConfig, Ising1D, dmrg};

fn main() {
    // 8-site chain, H = -J Σ Z_i Z_{i+1} - h Σ X_i with J = 1, h = 0.5.
    let model = Ising1D::new(8, 1.0, 0.5);
    let mpo = model.to_mpo();

    let config = DmrgConfig {
        chi_max: 16,
        n_sweeps: 10,
        tol: 1e-10,
        ..Default::default()
    };

    let result = dmrg(&mpo, &config).expect("DMRG failed");

    println!(
        "Transverse-field Ising chain: N = {}, J = {}, h = {}",
        model.n_sites, model.j, model.h
    );
    println!("Sweeps performed: {}", result.sweeps_done);
    for (i, e) in result.energies.iter().enumerate() {
        println!("  sweep {:2}: E = {:.12}", i + 1, e);
    }
    println!("Ground-state energy:        E0   = {:.12}", result.energy);
    println!(
        "Energy density:             E0/N = {:.12}",
        result.energy / model.n_sites as f64
    );
    println!(
        "Final MPS max bond dim:     {}",
        result.state.max_bond_dim()
    );
}
