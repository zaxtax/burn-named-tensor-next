use burn::module::Module;
use burn::tensor::{Shape, Tensor, TensorData, Tolerance};
use named_tensor::untyped::nn::{LayerNorm, Linear};
use named_tensor::untyped::{Axis, NamedTensor};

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
fn linear_projects_the_named_axis_in_place() {
    let dev = dev();
    let x: NamedTensor<3> = NamedTensor::from_data(
        ["Batch", "Hidden", "SeqLen"],
        floats(ramp(2 * 4 * 3), [2usize, 4, 3]),
        &dev,
    );
    let weight: NamedTensor<2> =
        NamedTensor::from_data(["Hidden", "FF"], floats(ramp(4 * 5), [4usize, 5]), &dev);
    let bias: NamedTensor<1> = NamedTensor::from_data(["FF"], floats(ramp(5), [5usize]), &dev);

    let expected: Tensor<3> = burn::tensor::module::linear(
        x.inner.clone().permute([0, 2, 1]),
        weight.inner.clone(),
        Some(bias.inner.clone()),
    )
    .permute([0, 2, 1]);

    let layer = Linear::from_named(weight, Some(bias));
    assert_eq!(layer.in_axis(), &Axis::new("Hidden", 4));
    assert_eq!(layer.out_axis(), &Axis::new("FF", 5));
    let y = layer.forward(x);

    assert_eq!(y.names(), &["Batch", "FF", "SeqLen"]);
    assert_eq!(y.shape().to_vec(), [2, 5, 3]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn linear_rank_one_keeps_rank_one() {
    let dev = dev();
    let x: NamedTensor<1> = NamedTensor::from_data(["Hidden"], floats(ramp(4), [4usize]), &dev);
    let weight: NamedTensor<2> =
        NamedTensor::from_data(["Hidden", "FF"], floats(ramp(4 * 5), [4usize, 5]), &dev);

    let expected: Tensor<1> =
        burn::tensor::module::linear(x.inner.clone(), weight.inner.clone(), None::<Tensor<1>>);

    let layer = Linear::from_named(weight, None);
    let y = layer.forward(x);

    assert_eq!(y.names(), &["FF"]);
    assert_eq!(y.shape().to_vec(), [5]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn linear_last_axis_matches_the_reference() {
    let dev = dev();
    let x: NamedTensor<3> = NamedTensor::from_data(
        ["Batch", "SeqLen", "Hidden"],
        floats(ramp(2 * 3 * 4), [2usize, 3, 4]),
        &dev,
    );
    let weight: NamedTensor<2> =
        NamedTensor::from_data(["Hidden", "FF"], floats(ramp(4 * 5), [4usize, 5]), &dev);

    let expected: Tensor<3> =
        burn::tensor::module::linear(x.inner.clone(), weight.inner.clone(), None::<Tensor<1>>);

    let layer = Linear::from_named(weight, None);
    let y = layer.forward(x);

    assert_eq!(y.names(), &["Batch", "SeqLen", "FF"]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn linear_init_names_the_parameters() {
    let layer = Linear::init(Axis::new("Hidden", 4), Axis::new("FF", 5), true, &dev());

    assert_eq!(layer.in_dim(), "Hidden");
    assert_eq!(layer.out_dim(), "FF");
    assert_eq!(layer.in_axis(), &Axis::new("Hidden", 4));
    assert_eq!(layer.out_axis(), &Axis::new("FF", 5));
    assert_eq!(layer.named_weight().names(), &["Hidden", "FF"]);
    assert_eq!(layer.named_bias().unwrap().names(), &["FF"]);
    assert_eq!(layer.num_params(), 4 * 5 + 5);
}

#[test]
#[should_panic(expected = "dim 'Hidden' is not present")]
fn linear_rejects_an_input_without_the_projected_dim() {
    let layer = Linear::init(Axis::new("Hidden", 4), Axis::new("FF", 5), false, &dev());
    let x: NamedTensor<1> = NamedTensor::new(["Batch"], Tensor::ones(Shape::new([2usize]), &dev()));
    let _ = layer.forward(x);
}

#[test]
#[should_panic(expected = "already carries 'FF' on another axis")]
fn linear_rejects_an_input_that_already_has_the_output_dim() {
    let layer = Linear::init(Axis::new("Hidden", 4), Axis::new("FF", 5), false, &dev());
    let x: NamedTensor<2> = NamedTensor::new(
        ["Hidden", "FF"],
        Tensor::ones(Shape::new([4usize, 5]), &dev()),
    );
    let _ = layer.forward(x);
}

#[test]
#[should_panic(expected = "dim 'Hidden' has size 3, but the weight maps 4 inputs")]
fn linear_rejects_a_size_mismatch() {
    let layer = Linear::init(Axis::new("Hidden", 4), Axis::new("FF", 5), false, &dev());
    let x: NamedTensor<2> = NamedTensor::new(
        ["Batch", "Hidden"],
        Tensor::ones(Shape::new([2usize, 3]), &dev()),
    );
    let _ = layer.forward(x);
}

#[test]
fn layer_norm_last_axis_matches_the_reference() {
    let dev = dev();
    let x: NamedTensor<2> =
        NamedTensor::from_data(["Batch", "Hidden"], floats(ramp(2 * 4), [2usize, 4]), &dev);
    let gamma: NamedTensor<1> = NamedTensor::from_data(["Hidden"], floats(ramp(4), [4usize]), &dev);
    let beta: NamedTensor<1> = NamedTensor::from_data(["Hidden"], floats(ramp(4), [4usize]), &dev);

    let expected = burn::tensor::module::layer_norm(
        x.inner.clone(),
        gamma.inner.clone(),
        Some(beta.inner.clone()),
        1e-5,
    );

    let norm = LayerNorm::from_named(gamma, Some(beta), 1e-5);
    assert_eq!(norm.norm_axes(), &[Axis::new("Hidden", 4)]);
    let y = norm.forward(x);

    assert_eq!(y.names(), &["Batch", "Hidden"]);
    assert_eq!(y.shape().to_vec(), [2, 4]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
fn layer_norm_handles_interleaved_dims() {
    let dev = dev();
    let x: NamedTensor<4> = NamedTensor::from_data(
        ["Head", "Batch", "HeadDim", "SeqLen"],
        floats(ramp(2 * 3 * 4 * 5), [2usize, 3, 4, 5]),
        &dev,
    );
    let gamma: NamedTensor<2> =
        NamedTensor::from_data(["Head", "HeadDim"], floats(ramp(2 * 4), [2usize, 4]), &dev);
    let beta: NamedTensor<2> =
        NamedTensor::from_data(["Head", "HeadDim"], floats(ramp(2 * 4), [2usize, 4]), &dev);

    // Move the normalized axes to the end in norm order and flatten them.
    let moved: Tensor<4> = x.inner.clone().permute([1, 3, 0, 2]);
    let flat: Tensor<2> = moved.clone().reshape([3 * 5, 2 * 4]);
    let normed = burn::tensor::module::layer_norm(
        flat,
        gamma.inner.clone().reshape([8]),
        Some(beta.inner.clone().reshape([8])),
        1e-5,
    );
    let restored: Tensor<4> = normed.reshape([3usize, 5, 2, 4]);
    let expected: Tensor<4> = restored.permute([2, 0, 3, 1]);

    let norm = LayerNorm::from_named(gamma, Some(beta), 1e-5);
    let y = norm.forward(x);

    assert_eq!(y.names(), &["Head", "Batch", "HeadDim", "SeqLen"]);
    assert_eq!(y.shape().to_vec(), [2, 3, 4, 5]);
    y.inner
        .to_data()
        .assert_approx_eq::<f32>(&expected.to_data(), Tolerance::default());
}

#[test]
#[should_panic(expected = "appears twice in the normalized dims")]
fn layer_norm_init_rejects_repeated_norm_dims() {
    let _ = LayerNorm::init(
        &[Axis::new("Hidden", 4), Axis::new("Hidden", 4)],
        1e-5,
        true,
        &dev(),
    );
}

#[test]
fn layer_norm_init_names_the_parameters() {
    let layer = LayerNorm::init(
        &[Axis::new("Head", 2), Axis::new("HeadDim", 4)],
        1e-5,
        true,
        &dev(),
    );

    assert_eq!(
        layer.norm_axes(),
        &[Axis::new("Head", 2), Axis::new("HeadDim", 4)]
    );
    assert_eq!(layer.norm_dims().collect::<Vec<_>>(), ["Head", "HeadDim"]);
    assert_eq!(layer.gamma.val().dims(), [8]);
    assert_eq!(layer.num_params(), 8 + 8);
}

#[test]
#[should_panic(expected = "dim 'Hidden' has size 3, but the layer was built for 4")]
fn layer_norm_rejects_an_input_axis_of_the_wrong_width() {
    let layer = LayerNorm::init(&[Axis::new("Hidden", 4)], 1e-5, true, &dev());
    let x: NamedTensor<2> = NamedTensor::new(
        ["Batch", "Hidden"],
        Tensor::ones(Shape::new([2usize, 3]), &dev()),
    );
    let _ = layer.forward(x);
}

#[test]
#[should_panic(expected = "dim 'Head' has size 4, but the layer was built for 2")]
fn layer_norm_rejects_swapped_axis_extents_even_when_the_product_matches() {
    let layer = LayerNorm::init(
        &[Axis::new("Head", 2), Axis::new("HeadDim", 4)],
        1e-5,
        true,
        &dev(),
    );
    let x: NamedTensor<2> = NamedTensor::new(
        ["Head", "HeadDim"],
        Tensor::ones(Shape::new([4usize, 2]), &dev()),
    );
    let _ = layer.forward(x);
}

#[test]
#[should_panic(expected = "dim 'Hidden' is not present")]
fn layer_norm_rejects_an_input_without_a_normalized_dim() {
    let layer = LayerNorm::init(&[Axis::new("Hidden", 4)], 1e-5, true, &dev());
    let x: NamedTensor<1> = NamedTensor::new(["Batch"], Tensor::ones(Shape::new([2usize]), &dev()));
    let _ = layer.forward(x);
}

#[test]
#[should_panic(expected = "'Hidden' appears twice")]
fn layer_norm_rejects_repeated_input_names() {
    let layer = LayerNorm::init(&[Axis::new("Hidden", 4)], 1e-5, true, &dev());
    let x: NamedTensor<2> = NamedTensor::new(
        ["Hidden", "Hidden"],
        Tensor::ones(Shape::new([4usize, 4]), &dev()),
    );
    let _ = layer.forward(x);
}

#[test]
#[should_panic(expected = "bias is named")]
fn linear_from_named_rejects_a_badly_named_bias() {
    let dev = dev();
    let weight: NamedTensor<2> =
        NamedTensor::from_data(["Hidden", "FF"], floats(ramp(4 * 5), [4usize, 5]), &dev);
    let bias: NamedTensor<1> = NamedTensor::from_data(["Hidden"], floats(ramp(5), [5usize]), &dev);
    let _ = Linear::from_named(weight, Some(bias));
}

#[test]
fn axes_read_the_current_shape() {
    let x: NamedTensor<2> =
        NamedTensor::from_floats(["Batch", "Hidden"], ramp(8), [2usize, 4], &dev());

    assert_eq!(x.axes(), [Axis::new("Batch", 2), Axis::new("Hidden", 4)]);
}
