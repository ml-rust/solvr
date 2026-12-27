//! Discrete systems with several inputs and outputs, and the shapes they refuse.
use numr::prelude::*;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use solvr::signal::filter::*;

type T = Tensor<CpuRuntime>;

fn tensor(values: &[f64], shape: &[usize]) -> T {
    T::from_slice(values, shape, &CpuDevice::new()).unwrap()
}

/// Two states, two inputs and three outputs.
fn system() -> StateSpace<CpuRuntime> {
    StateSpace::new(
        tensor(&[0.5, 1.0, 0.0, 0.25], &[2, 2]),
        tensor(&[1.0, 2.0, 0.0, 4.0], &[2, 2]),
        tensor(&[1.0, 0.0, 0.0, 1.0, 1.0, -1.0], &[3, 2]),
        tensor(&[0.0, 0.0, 0.0, 0.0, 3.0, 5.0], &[3, 2]),
    )
}

#[test]
fn every_input_and_output_counts() {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    let u = tensor(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[3, 2]);
    let x0 = tensor(&[0.0, 8.0], &[2]);
    let run = client.dlsim_ss(&system(), &u, Some(&x0), &device).unwrap();
    // x1 = (0 + 8 + 1, 2 + 0), x2 = (4.5 + 2 + 2, 0.5 + 4).
    assert_eq!(run.x.shape(), [3, 2]);
    assert_eq!(run.x.to_vec::<f64>(), [0.0, 8.0, 9.0, 2.0, 8.5, 4.5]);
    // The third output is x[0] - x[1] + 3 u[0] + 5 u[1].
    assert_eq!(run.y.shape(), [3, 3]);
    assert_eq!(
        run.y.to_vec::<f64>(),
        [0.0, 8.0, -5.0, 9.0, 2.0, 12.0, 8.5, 4.5, 4.0]
    );
}

#[test]
fn a_gain_without_states_mixes_its_inputs() {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    let none = |shape: &[usize]| T::zeros(shape, DType::F64, &device).unwrap();
    let gain = StateSpace::new(
        none(&[0, 0]),
        none(&[0, 2]),
        none(&[1, 0]),
        tensor(&[2.0, 3.0], &[1, 2]),
    );
    let u = tensor(&[1.0, 1.0, 0.0, 2.0], &[2, 2]);
    let run = client.dlsim_ss(&gain, &u, None, &device).unwrap();
    assert_eq!(run.y.to_vec::<f64>(), [5.0, 6.0]);
}

#[test]
fn shapes_that_do_not_fit_are_refused() {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    let run = |ss: &StateSpace<CpuRuntime>, u: &T| client.dlsim_ss(ss, u, None, &device);
    // One column for two inputs, and a flat signal.
    assert!(run(&system(), &tensor(&[1.0; 4], &[4, 1])).is_err());
    assert!(run(&system(), &tensor(&[1.0; 4], &[4])).is_err());
    let mut wrong = system();
    wrong.c = tensor(&[1.0; 3], &[3, 1]);
    assert!(run(&wrong, &tensor(&[1.0; 4], &[2, 2])).is_err());
    // One transfer function cannot hold two inputs.
    assert!(client.ss2tf(&system()).is_err());
    let empty = TransferFunction::new(tensor(&[], &[0]), tensor(&[1.0], &[1]));
    assert!(client.tf2ss(&empty).is_err());
    assert!(client.impulse(&empty, 4, &device).is_err());
}
