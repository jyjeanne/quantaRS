//! Basic quantum states and operators with quantars-core.
//!
//! Run with: cargo run -p quantars-core --example basic_states

use quantars_core::{C64, Ket, pauli_x, pauli_y, pauli_z};

fn main() {
    // Computational basis states |0> and |1>.
    let ket0 = Ket::basis(2, 0);
    let ket1 = Ket::basis(2, 1);
    println!("|0> = {:?}", ket0.data().to_vec());
    println!("|1> = {:?}", ket1.data().to_vec());

    // Superposition |+> = (|0> + |1>)/sqrt(2).
    let mut plus = &ket0 + &ket1;
    plus.normalize().unwrap();
    println!("|+> = {:?}", plus.data().to_vec());

    // Inner products.
    println!("<0|1>  = {}", ket0.inner(&ket1).unwrap());
    println!("<+|0>  = {}", plus.inner(&ket0).unwrap());

    // Pauli operators.
    let (x, y, z) = (pauli_x(), pauli_y(), pauli_z());

    // X|0> = |1>.
    let x0 = x.apply(&ket0).unwrap();
    println!("X|0>   = {:?}", x0.data().to_vec());
    println!("<X|0> after X equals |1>: {}", x0.inner(&ket1).unwrap());

    // Expectation values on |+>: <X> = 1, <Y> = 0, <Z> = 0.
    println!("<+|X|+> = {}", x.expectation(&plus).unwrap());
    println!("<+|Y|+> = {}", y.expectation(&plus).unwrap());
    println!("<+|Z|+> = {}", z.expectation(&plus).unwrap());

    // Two-qubit entangled state via tensor products:
    // |Bell> = (|00> + |11>)/sqrt(2)
    let mut bell = Ket::from_vec(vec![
        C64::new(1.0, 0.0),
        C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),
        C64::new(1.0, 0.0),
    ])
    .unwrap();
    bell.normalize().unwrap();
    println!("|Bell> = {:?}", bell.data().to_vec());
    println!("norm   = {}", bell.norm());
}
