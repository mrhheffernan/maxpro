#[cfg(test)]
use crate::lhd::generate_lhd;
#[cfg(test)]
use hegel::TestCase;
#[cfg(test)]
use hegel::generators as gs;
#[cfg(feature = "pyo3-bindings")]
use pyo3::PyResult;
#[cfg(feature = "pyo3-bindings")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "pyo3-bindings")]
use pyo3::prelude::*;
#[cfg(test)]
use rand::SeedableRng;
#[cfg(test)]
use rand::rngs::StdRng;
use rayon::prelude::*;

/// Helper function to calculate the internal sum term of the MaxPro criterion (psi(D)).
/// This sum is the term that is directly minimized in the optimization
/// process.
/// The minimized term is: sum_{i<j} [ 1 / product_{l=1}^{d} (x_il - x_jl)^2 ]
///
/// Arguments:
///     design (&Vec<Vec<f64>>): Design for which to calculate the metric
///
/// Returns:
///     f64: Maxpro inner sum value
///
/// Panics:
///     design.len() == 0: Design cannot be empty
fn maxpro_sum(design: &Vec<Vec<f64>>) -> f64 {
    let n: usize = design.len();
    assert!(n > 0, "Cannot pass an empty design");
    if n < 2 {
        return 0.0;
    }

    // Small constant to prevent division by zero
    let epsilon: f64 = 1e-12;

    // Parallelize over all pairs of rows instead of nested iteration
    // Each (i, j) pair where i < j is independent work, enabling true parallelism
    
    use rayon::prelude::*;
    
    // Iterate over each row i, then map over valid j values for parallel processing
    let result: f64 = (0..n)
        .into_par_iter()
        .map(|i| {
            // For this row i, iterate over all j > i
            (i + 1..n)
                .into_par_iter()
                .map(|j| {
                    let row_i = &design[i];
                    let row_j = &design[j];
                    let mut prod: f64 = 1.0;
                    // Process all dimensions for this pair of rows
                    for l in (i + 1)..n {
                        let diff: f64 = row_i[l] - row_j[l];
                        let diff_sq: f64 = diff * diff;
                        prod *= diff_sq;
                        prod += epsilon;
                    }
                    1.0 / prod
                })
                .map(|x| x as f64)
                .sum::<f64>()
        })
        .map(|acc| acc as f64)
        .sum::<f64>();

    result
}

/// Calculates the full, complete MaxPro criterion
///
/// Arguments:
///     design (&Vec<Vec<f64>>): Design for which to calculate the criterion
///
/// Returns:
///     f64: Value of the maximum projection criterion
///
/// Panics:
///     design.len() == 0: Cannot pass an empty design
pub fn maxpro_criterion(design: &Vec<Vec<f64>>) -> f64 {
    let n: usize = design.len();
    assert!(n > 0, "Cannot pass an empty design");
    if n < 2 {
        return 0.0;
    }
    let d: usize = design[0].len();
    assert!(d > 0, "Must have finite, positive number of dimensions");
    let inverse_product_sum: f64 = maxpro_sum(design);
    let n_pairs: f64 = n as f64 * (n as f64 - 1.0) / 2.0;
    (inverse_product_sum / n_pairs).powf(1.0 / d as f64)
}

#[cfg(feature = "pyo3-bindings")]
/// Calculate the maximum projection (maxpro) criterion for an input design
///
/// Args:
///     design (list[list[float]]): Design of interest
///
/// Returns:
///     float: Maximum projection criterion value
#[pyfunction(name = "maxpro_criterion")]
pub fn py_maxpro_criterion(design: Vec<Vec<f64>>) -> PyResult<f64> {
    if design.is_empty() {
        return Err(PyValueError::new_err("Design cannot be empty"));
    }
    Ok(maxpro_criterion(&design))
}

#[cfg(test)]
#[hegel::test(test_cases = 1000)]
/// Ensures maxpro criterion is well-conditioned over randomized inputs
fn test_maxpro_criterion(tc: TestCase) {
    let n_samples: u64 = tc.draw(gs::integers::<u64>().min_value(2).max_value(100));
    let n_dim: u64 = tc.draw(gs::integers::<u64>().min_value(1).max_value(10));
    let seed: u64 = 12345;
    let mut rng: StdRng = SeedableRng::seed_from_u64(seed);

    let lhd = generate_lhd(n_samples, n_dim, &mut rng);
    let maxpro_metric: f64 = maxpro_criterion(&lhd);
    assert!(maxpro_metric >= 0.0);
    assert!(maxpro_metric < f64::INFINITY)
}

#[cfg(test)]
#[hegel::test(test_cases = 100)]
/// Test that the maxpro criterion is well-defined for a generated n×n design
/// whose entries are all bounded in [0, 1]
fn test_maxpro_criterion_square_uniform(tc: TestCase) {
    let n: u64 = tc.draw(gs::integers::<u64>().min_value(2).max_value(50));
    let n_index: usize = n as usize;

    let row = gs::vecs(gs::floats::<f64>().min_value(0.0).max_value(1.0))
        .min_size(n_index)
        .max_size(n_index);
    let design: Vec<Vec<f64>> = tc.draw(gs::vecs(row).min_size(n_index).max_size(n_index));

    let maxpro_metric: f64 = maxpro_criterion(&design);
    assert!(maxpro_metric >= 0.0);
    assert!(maxpro_metric < f64::INFINITY);
}

#[test]
/// Test that the value matches expectations to high tolerance
fn test_maxpro_criterion_value_1() {
    let design = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
    let maxpro_value = maxpro_criterion(&design);
    let expected_value = 1.0;
    assert!((maxpro_value - expected_value).abs() < 10.0_f64.powf(-9.0))
}

#[test]
/// Test that the value matches expectations to high tolerance
fn test_maxpro_criterion_value_2() {
    let design = vec![vec![0.0, 2.0], vec![1.0, 0.0]];
    let maxpro_value = maxpro_criterion(&design);
    let expected_value = 0.5;
    assert!((maxpro_value - expected_value).abs() < 10.0_f64.powf(-9.0))
}
