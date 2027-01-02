#![allow(clippy::type_complexity)]

use burn::module::Module;
use burn::tensor::{Shape, Tensor, TensorData, Tolerance};
use named_tensor::typed::NamedTensor;
use named_tensor::typed::nn::{LayerNorm, Linear};
use named_tensor::{dim, dims};

dim!(Batch, SeqLen, Hidden, FF, Head, HeadDim);

fn dev() -> burn::prelude::Device {
    Default::default()
}

fn floats(values: impl IntoIterator<Item = f32>, shape: impl Into<Shape>) -> TensorData {
    TensorData::new(values.into_iter().collect::<Vec<f32>>(), shape)
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32 * 0.1 - 1.0).collect()
}

#[test]
fn linear_projects_the_feature_axis_in_place() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, Hidden, SeqLen], 3> =
        NamedTensor::from_data(floats(ramp(2 * 4 * 3), [2usize, 4, 3]), &dev);
    let weight: NamedTensor<dims![Hidden, FF], 2> =
        NamedTensor::from_data(floats(ramp(4 * 5), [4usize, 5]), &dev);
    let bias: NamedTensor<dims![FF], 1> = NamedTensor::from_data(floats(ramp(5), [5usize]), &dev);

    let expected: Tensor<3> = burn::tensor::module::linear(
        x.inner.clone().permute([0, 2, 1]),
        weight.inner.clone(),
        Some(bias.inner.clone()),
    )
    .permute([0, 2, 1]);

    let layer = Linear::<Hidden, FF>::from_named(weight, Some(bias));
    let y: NamedTensor<dims![Batch, FF, SeqLen], 3> = layer.forward(x);

    // `Hidden` was axis 1 and `FF` takes exactly that slot; `SeqLen` stays put.
    assert_eq!(y.dim_names(), &["Batch", "FF", "SeqLen"]);
    assert_eq!(y.shape().to_vec(), [2, 5, 3]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn linear_last_axis_matches_the_reference() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
        NamedTensor::from_data(floats(ramp(2 * 3 * 4), [2usize, 3, 4]), &dev);
    let weight: NamedTensor<dims![Hidden, FF], 2> =
        NamedTensor::from_data(floats(ramp(4 * 5), [4usize, 5]), &dev);

    let expected: Tensor<3> =
        burn::tensor::module::linear(x.inner.clone(), weight.inner.clone(), None::<Tensor<1>>);

    let layer = Linear::<Hidden, FF>::from_named(weight, None);
    let y: NamedTensor<dims![Batch, SeqLen, FF], 3> = layer.forward(x);

    assert_eq!(y.dim_names(), &["Batch", "SeqLen", "FF"]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn linear_handles_a_rank_one_input() {
    let dev = dev();
    let x: NamedTensor<dims![Hidden], 1> = NamedTensor::from_data(floats(ramp(4), [4usize]), &dev);
    let weight: NamedTensor<dims![Hidden, FF], 2> =
        NamedTensor::from_data(floats(ramp(4 * 5), [4usize, 5]), &dev);

    let expected: Tensor<1> =
        burn::tensor::module::linear(x.inner.clone(), weight.inner.clone(), None::<Tensor<1>>);

    let layer = Linear::<Hidden, FF>::from_named(weight, None);
    let y: NamedTensor<dims![FF], 1> = layer.forward(x);

    assert_eq!(y.dim_names(), &["FF"]);
    assert_eq!(y.shape().to_vec(), [5]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn linear_keeps_the_parameter_names() {
    let dev = dev();
    let weight: NamedTensor<dims![Hidden, FF], 2> =
        NamedTensor::from_data(floats(ramp(4 * 5), [4usize, 5]), &dev);
    let bias: NamedTensor<dims![FF], 1> = NamedTensor::from_data(floats(ramp(5), [5usize]), &dev);
    let layer = Linear::<Hidden, FF>::from_named(weight, Some(bias));

    assert_eq!(layer.named_weight().dim_names(), &["Hidden", "FF"]);
    assert_eq!(layer.named_bias().unwrap().dim_names(), &["FF"]);
    assert_eq!(layer.num_params(), 4 * 5 + 5);
}

#[test]
#[should_panic(expected = "already carries 'FF'")]
fn linear_rejects_an_input_that_already_has_the_output_dim() {
    let dev = dev();
    let layer = Linear::<Hidden, FF>::init(4, 5, true, &dev);
    let x: NamedTensor<dims![Batch, FF, Hidden], 3> =
        NamedTensor::from_data(floats(ramp(2 * 5 * 4), [2usize, 5, 4]), &dev);
    let _: NamedTensor<dims![Batch, FF, FF], 3> = layer.forward(x);
}

#[test]
#[should_panic(expected = "bias has 3 entries")]
fn linear_rejects_a_bias_that_does_not_match_the_weight() {
    let dev = dev();
    let weight: NamedTensor<dims![Hidden, FF], 2> =
        NamedTensor::from_data(floats(ramp(4 * 5), [4usize, 5]), &dev);
    let bias: NamedTensor<dims![FF], 1> = NamedTensor::from_data(floats(ramp(3), [3usize]), &dev);
    let _ = Linear::<Hidden, FF>::from_named(weight, Some(bias));
}

#[test]
fn layer_norm_matches_burn_on_the_last_axis() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
        NamedTensor::from_data(floats(ramp(2 * 3 * 4), [2usize, 3, 4]), &dev);
    let gamma: NamedTensor<dims![Hidden], 1> =
        NamedTensor::from_data(floats([1.0, 0.5, 2.0, 1.5], [4usize]), &dev);
    let beta: NamedTensor<dims![Hidden], 1> =
        NamedTensor::from_data(floats([0.1, -0.2, 0.0, 0.3], [4usize]), &dev);

    let expected = burn::tensor::module::layer_norm(
        x.inner.clone(),
        gamma.inner.clone(),
        Some(beta.inner.clone()),
        1e-5,
    );

    let norm = LayerNorm::<dims![Hidden]>::from_named(gamma, Some(beta), 1e-5);
    let y: NamedTensor<dims![Batch, SeqLen, Hidden], 3> = norm.forward(x);

    assert_eq!(y.dim_names(), &["Batch", "SeqLen", "Hidden"]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn layer_norm_normalizes_a_non_last_axis() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, Hidden, SeqLen], 3> =
        NamedTensor::from_data(floats(ramp(2 * 4 * 3), [2usize, 4, 3]), &dev);
    let gamma: NamedTensor<dims![Hidden], 1> =
        NamedTensor::from_data(floats([1.0, 0.5, 2.0, 1.5], [4usize]), &dev);

    let expected = burn::tensor::module::layer_norm(
        x.inner.clone().permute([0, 2, 1]),
        gamma.inner.clone(),
        None::<Tensor<1>>,
        1e-5,
    )
    .permute([0, 2, 1]);

    let norm = LayerNorm::<dims![Hidden]>::from_named(gamma, None, 1e-5);
    let y: NamedTensor<dims![Batch, Hidden, SeqLen], 3> = norm.forward(x);

    assert_eq!(y.dim_names(), &["Batch", "Hidden", "SeqLen"]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn layer_norm_normalizes_several_dims_at_once() {
    let dev = dev();
    // Normalize each token over its two head axes, leaving Batch and SeqLen alone.
    let x: NamedTensor<dims![Batch, SeqLen, Head, HeadDim], 4> =
        NamedTensor::from_data(floats(ramp(2 * 3 * 2 * 4), [2usize, 3, 2, 4]), &dev);
    let gamma: NamedTensor<dims![Head, HeadDim], 2> =
        NamedTensor::from_data(floats(ramp(2 * 4), [2usize, 4]), &dev);
    let beta: NamedTensor<dims![Head, HeadDim], 2> =
        NamedTensor::from_data(floats(vec![0.25; 8], [2usize, 4]), &dev);

    let expected_flat = burn::tensor::module::layer_norm(
        x.inner.clone().reshape([6usize, 8]),
        gamma.inner.clone().reshape([8usize]),
        Some(beta.inner.clone().reshape([8usize])),
        1e-5,
    )
    .reshape([2usize, 3, 2, 4]);

    let norm = LayerNorm::<dims![Head, HeadDim]>::from_named(gamma, Some(beta), 1e-5);
    let y: NamedTensor<dims![Batch, SeqLen, Head, HeadDim], 4> = norm.forward(x);

    assert_eq!(y.dim_names(), &["Batch", "SeqLen", "Head", "HeadDim"]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected_flat.to_data(), Tolerance::default());
}

#[test]
fn layer_norm_normalizes_interleaved_dims() {
    let dev = dev();
    // `Norm` is positions 0 and 2, so the permutation is not just a rotation.
    let x: NamedTensor<dims![Head, Batch, HeadDim, SeqLen], 4> =
        NamedTensor::from_data(floats(ramp(2 * 3 * 2 * 4), [2usize, 3, 2, 4]), &dev);
    let gamma: NamedTensor<dims![Head, HeadDim], 2> =
        NamedTensor::from_data(floats(ramp(2 * 2), [2usize, 2]), &dev);

    // Move the normalized axes to the front, flatten the rest into the batch
    // axis burn's layer_norm expects, then put everything back.
    let grouped: Tensor<2> = x
        .inner
        .clone()
        .permute([0, 2, 1, 3])
        .reshape([4usize, 12])
        .transpose();
    let expected = burn::tensor::module::layer_norm(
        grouped,
        gamma.inner.clone().reshape([4usize]),
        None::<Tensor<1>>,
        1e-5,
    )
    .reshape([3usize, 4, 2, 2])
    .permute([2, 0, 3, 1]);

    let norm = LayerNorm::<dims![Head, HeadDim]>::from_named(gamma, None, 1e-5);
    let y: NamedTensor<dims![Head, Batch, HeadDim, SeqLen], 4> = norm.forward(x);

    assert_eq!(y.dim_names(), &["Head", "Batch", "HeadDim", "SeqLen"]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn layer_norm_keeps_the_parameter_names_and_count() {
    let dev = dev();
    let gamma: NamedTensor<dims![Head, HeadDim], 2> =
        NamedTensor::from_data(floats(vec![1.0; 8], [2usize, 4]), &dev);
    let beta: NamedTensor<dims![Head, HeadDim], 2> =
        NamedTensor::from_data(floats(vec![0.0; 8], [2usize, 4]), &dev);
    let norm = LayerNorm::<dims![Head, HeadDim]>::from_named(gamma, Some(beta), 1e-12);

    assert_eq!(norm.epsilon(), 1e-12);
    assert_eq!(norm.num_params(), 8 + 8);
    assert_eq!(norm.gamma.val().dims(), [8]);
}

#[test]
fn layers_move_between_devices() {
    let a = dev();
    let b = dev();
    let linear = Linear::<Hidden, FF>::init(4, 5, true, &a).to_device(&b);
    let norm = LayerNorm::<dims![Hidden]>::init(&[4], 1e-5, true, &a).to_device(&b);
    assert_eq!(linear.weight.val().dims(), [4, 5]);
    assert_eq!(norm.gamma.val().dims(), [4]);
}

#[test]
#[should_panic(expected = "gamma has 3 entries")]
fn layer_norm_rejects_a_gamma_of_the_wrong_width() {
    let dev = dev();
    let norm = LayerNorm::<dims![Hidden]>::init(&[3], 1e-5, true, &dev);
    let x: NamedTensor<dims![Batch, Hidden], 2> =
        NamedTensor::from_data(floats(ramp(2 * 4), [2usize, 4]), &dev);
    let _ = norm.forward(x);
}
