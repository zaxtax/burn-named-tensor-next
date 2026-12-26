#![allow(clippy::type_complexity)]

use burn::tensor::{DType, Int, Shape, Tensor, TensorData};
use named_tensor::typed::{
    NamedTensor, ScalarTensor, add, align_as, align_to, concat, div, dot, matmul, mul, permute,
    rename, stack, sub, sum,
};
use named_tensor::{dim, dims, merge_dims, s, split_dims};

dim!(
    Batch, M, K, K2, N, Features, SeqLen, Hidden, Classes, Layer, H
);

fn dev() -> burn::prelude::Device {
    Default::default()
}

#[test]
fn add_same_shape() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c: NamedTensor<dims![M, N], 2> = add(a, b);
    assert_eq!(c.dim_names(), &["M", "N"]);
    assert_eq!(c.shape().to_vec(), [3, 5]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4, "expected mean 3.0, got {mean}");
}

#[test]
fn from_data_and_from_floats() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> = NamedTensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2usize, 2]),
        &dev,
    );
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::from_floats(vec![1.0f32, 2.0, 3.0, 4.0], [2usize, 2], &dev);
    assert_eq!(a.dim_names(), &["M", "N"]);
    assert_eq!(b.dim_names(), &["M", "N"]);
    assert_eq!(a.shape().to_vec(), [2, 2]);
    a.inner.into_data().assert_eq(&b.inner.into_data(), true);
}

#[test]
fn add_with_plus_operator() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c = a + b;
    assert_eq!(c.dim_names(), &["M", "N"]);
    assert_eq!(c.shape().to_vec(), [3, 5]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4, "expected mean 3.0, got {mean}");
}

#[test]
fn add_rank2_rank1_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new((1..=15).map(|x| x as f32).collect::<Vec<_>>(), [3usize, 5]),
        &dev,
    ));
    let bias: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([0.1f32, 0.2, 0.3, 0.4, 0.5], &dev));
    let out: NamedTensor<dims![M, N], 2> = add(mat, bias);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);
}

#[test]
fn add_disjoint_dims() {
    let dev = dev();
    let row: NamedTensor<dims![M], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 2.0, 3.0], &dev));
    let col: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([10.0f32, 20.0, 30.0, 40.0, 50.0], &dev));
    let out: NamedTensor<dims![M, N], 2> = add(row, col);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);
}

#[test]
fn add_commuted_order() {
    let dev = dev();
    let bias: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 1.0, 1.0, 1.0, 1.0], &dev));
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let out: NamedTensor<dims![N, M], 2> = add(bias, mat);
    assert_eq!(out.dim_names(), &["N", "M"]);
    assert_eq!(out.shape().to_vec(), [5, 3]);
    let mean: f32 = out.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4, "expected mean 3.0, got {mean}");
}

#[test]
fn matmul_2d_standard() {
    let dev = dev();
    let lhs_data: Vec<f32> = (0..3).flat_map(|r| vec![(r + 1) as f32; 4]).collect();
    let lhs: NamedTensor<dims![M, K], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(lhs_data, [3usize, 4]),
        &dev,
    ));
    let rhs_data: Vec<f32> = (0..4)
        .flat_map(|_| (1..=5).map(|c| c as f32 * 0.1).collect::<Vec<_>>())
        .collect();
    let rhs: NamedTensor<dims![K, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(rhs_data, [4usize, 5]),
        &dev,
    ));
    let c: NamedTensor<dims![M, N], 2> = matmul(lhs, rhs);
    assert_eq!(c.dim_names(), &["M", "N"]);
    assert_eq!(c.shape().to_vec(), [3, 5]);
}

#[test]
fn matmul_2d_k_nonstandard() {
    let dev = dev();
    let lhs: NamedTensor<dims![K, M], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new((1..=12).map(|x| x as f32).collect::<Vec<_>>(), [4usize, 3]),
        &dev,
    ));
    let rhs: NamedTensor<dims![N, K], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=20).map(|x| x as f32 * 0.1).collect::<Vec<_>>(),
            [5usize, 4],
        ),
        &dev,
    ));
    let c: NamedTensor<dims![M, N], 2> = matmul(lhs, rhs);
    assert_eq!(c.dim_names(), &["M", "N"]);
    assert_eq!(c.shape().to_vec(), [3, 5]);
}

#[test]
fn matmul_3d_batched() {
    let dev = dev();
    let lhs: NamedTensor<dims![Batch, M, K], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=24).map(|x| x as f32).collect::<Vec<_>>(),
            [2usize, 3, 4],
        ),
        &dev,
    ));
    let rhs: NamedTensor<dims![Batch, K, N], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=40).map(|x| x as f32 * 0.1).collect::<Vec<_>>(),
            [2usize, 4, 5],
        ),
        &dev,
    ));
    let out: NamedTensor<dims![Batch, M, N], 3> = matmul(lhs, rhs);
    assert_eq!(out.dim_names(), &["Batch", "M", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 3, 5]);
}

#[test]
#[should_panic(expected = "matmul: batch dim 'Batch' size mismatch")]
fn matmul_batch_size_mismatch() {
    let dev = dev();
    let lhs: NamedTensor<dims![Batch, M, K], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 3, 4]), &dev));
    let rhs: NamedTensor<dims![Batch, K, N], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([5usize, 4, 6]), &dev));
    let _: NamedTensor<dims![Batch, M, N], 3> = matmul(lhs, rhs);
}

#[test]
#[should_panic(expected = "`K` appears twice")]
fn matmul_rejects_a_repeated_dim_in_one_operand() {
    let dev = dev();
    // A square weight is where this shows up: `[in, out]` with both extents
    // equal is one dim written twice, so the name no longer says which copy is
    // the one being summed away.
    let lhs: NamedTensor<dims![Batch, M, K], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 3, 4]), &dev));
    let rhs: NamedTensor<dims![K, K], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([4usize, 4]), &dev));
    let _: NamedTensor<dims![Batch, M, K], 3> = matmul(lhs, rhs);
}

#[test]
fn matmul_3d_k_middle() {
    let dev = dev();
    let lhs: NamedTensor<dims![M, K, Batch], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=24).map(|x| x as f32).collect::<Vec<_>>(),
            [3usize, 4, 2],
        ),
        &dev,
    ));
    let rhs: NamedTensor<dims![Batch, K, N], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=40).map(|x| x as f32 * 0.1).collect::<Vec<_>>(),
            [2usize, 4, 5],
        ),
        &dev,
    ));
    let out: NamedTensor<dims![M, Batch, N], 3> = matmul(lhs, rhs);
    assert_eq!(out.dim_names(), &["M", "Batch", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 2, 5]);
}

#[test]
fn matmul_mixed_rank() {
    let dev = dev();
    let lhs: NamedTensor<dims![M, K], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new((1..=6).map(|x| x as f32).collect::<Vec<_>>(), [3usize, 2]),
        &dev,
    ));
    let rhs: NamedTensor<dims![K, N, Batch], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=40).map(|x| x as f32 * 0.1).collect::<Vec<_>>(),
            [2usize, 5, 4],
        ),
        &dev,
    ));
    let out: NamedTensor<dims![M, N, Batch], 3> = matmul(lhs, rhs);
    assert_eq!(out.dim_names(), &["M", "N", "Batch"]);
    assert_eq!(out.shape().to_vec(), [3, 5, 4]);
}

#[test]
fn matmul_multi_contract() {
    let dev = dev();
    // Contract over two dims (K and K2) simultaneously
    let lhs: NamedTensor<dims![M, K, K2], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=24).map(|x| x as f32).collect::<Vec<_>>(),
            [2usize, 3, 4],
        ),
        &dev,
    ));
    let rhs: NamedTensor<dims![K, K2, N], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=60).map(|x| x as f32 * 0.01).collect::<Vec<_>>(),
            [3usize, 4, 5],
        ),
        &dev,
    ));
    let out: NamedTensor<dims![M, N], 2> = matmul(lhs, rhs);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 5]);
}

#[test]
fn matmul_to_scalar() {
    let dev = dev();
    let lhs: NamedTensor<dims![K], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 2.0, 3.0], &dev));
    let rhs: NamedTensor<dims![K], 1> =
        NamedTensor::new(Tensor::from_data([4.0f32, 5.0, 6.0], &dev));
    let s: ScalarTensor = matmul(lhs, rhs);
    assert_eq!(s.into_scalar::<f32>(), 32.0);
}

#[test]
fn dot_scalar() {
    let dev = dev();
    let u: NamedTensor<dims![Features], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 2.0, 3.0, 4.0], &dev));
    let v: NamedTensor<dims![Features], 1> =
        NamedTensor::new(Tensor::from_data([0.25f32, 0.5, 0.75, 1.0], &dev));
    let s: ScalarTensor = dot(u, v);
    assert_eq!(s.into_scalar::<f32>(), 7.5);
}

#[test]
fn dot_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![Batch, Features], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            vec![
                1.0f32, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0,
            ],
            [3usize, 4],
        ),
        &dev,
    ));
    let bias: NamedTensor<dims![Features], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 2.0, 3.0, 4.0], &dev));
    let out: NamedTensor<dims![Batch], 1> = dot(mat, bias);
    assert_eq!(out.dim_names(), &["Batch"]);
    assert_eq!(out.shape().to_vec(), [3]);
    let mean: f32 = out.inner.mean().into_scalar();
    assert!((mean - 20.0).abs() < 1e-4, "expected mean 20.0, got {mean}");
}

#[test]
fn dot_partial_contraction() {
    // lhs: (Batch=2, Features=3), rhs: (Features=3, Classes=4)
    // shared: Features → contracted; output: (Batch=2, Classes=4)
    let dev = dev();
    let lhs: NamedTensor<dims![Batch, Features], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            vec![1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0], // 2×3 identity-ish
            [2usize, 3],
        ),
        &dev,
    ));
    // rhs is 3×4 where each column j is filled with (j+1)
    let rhs: NamedTensor<dims![Features, Classes], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            vec![
                1.0f32, 2.0, 3.0, 4.0, // row 0
                1.0, 2.0, 3.0, 4.0, // row 1
                1.0, 2.0, 3.0, 4.0, // row 2
            ],
            [3usize, 4],
        ),
        &dev,
    ));
    let out: NamedTensor<dims![Batch, Classes], 2> = dot(lhs, rhs);
    assert_eq!(out.dim_names(), &["Batch", "Classes"]);
    assert_eq!(out.shape().to_vec(), [2, 4]);
    // row 0 of lhs is [1,0,0], dot with each rhs column → [1,2,3,4]
    // row 1 of lhs is [0,1,0], dot with each rhs column → [1,2,3,4]
    let data: Vec<f32> = out.inner.try_to_vec_as::<f32>().unwrap();
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn dot_partial_contraction_reversed_output() {
    // Same as above but output dims in reverse order: (Classes, Batch)
    let dev = dev();
    let lhs: NamedTensor<dims![Batch, Features], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    let rhs: NamedTensor<dims![Features, Classes], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0], [3usize, 2]),
        &dev,
    ));
    // lhs×rhs = [[1,2],[4,5]] in (Batch, Classes) order
    // Transposed to (Classes, Batch): [[1,4],[2,5]]
    let out: NamedTensor<dims![Classes, Batch], 2> = dot(lhs, rhs);
    assert_eq!(out.dim_names(), &["Classes", "Batch"]);
    assert_eq!(out.shape().to_vec(), [2, 2]);
    let data: Vec<f32> = out.inner.try_to_vec_as::<f32>().unwrap();
    assert_eq!(data, vec![1.0, 4.0, 2.0, 5.0]);
}

#[test]
fn permute_dims() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, M, N], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=30).map(|x| x as f32).collect::<Vec<_>>(),
            [2usize, 3, 5],
        ),
        &dev,
    ));
    assert_eq!(t.shape().to_vec(), [2, 3, 5]);
    let t2: NamedTensor<dims![N, Batch, M], 3> = permute(t);
    assert_eq!(t2.dim_names(), &["N", "Batch", "M"]);
    assert_eq!(t2.shape().to_vec(), [5, 2, 3]);
}

#[test]
fn sum_and_rename() {
    let dev = dev();
    let t: NamedTensor<dims![SeqLen, Features], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([4usize, 8]), &dev));
    let s: NamedTensor<dims![Features], 1> = t.sum_dims::<dims![SeqLen], _, _>();
    assert_eq!(s.dim_names(), &["Features"]);
    assert_eq!(s.shape().to_vec(), [8]);
    let h: NamedTensor<dims![Hidden], 1> = rename::<Features, Hidden, _, _, _, 1>(s);
    assert_eq!(h.dim_names(), &["Hidden"]);
}

#[test]
fn rename_method_computes_the_output_list() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, M, K], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 5, 3]), &dev));
    let r: NamedTensor<dims![Batch, N, K], 3> = t.clone().rename::<M, N, _>();
    assert_eq!(r.dim_names(), &["Batch", "N", "K"]);
    // The computed list is what a following op checks, so a wrong `Out` in the
    // annotation is an ordinary type error, not a panic.
    let back: NamedTensor<dims![Batch, M, K], 3> = r.rename::<N, M, _>();
    assert_eq!(back.dim_names(), &["Batch", "M", "K"]);
    assert_eq!(back.shape().to_vec(), [2, 5, 3]);
}

#[test]
fn rename_last_replaces_only_the_final_dim() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 4, 6]), &dev));
    let r: NamedTensor<dims![Batch, SeqLen, Hidden], 3> = t.clone().rename_last::<Hidden>();
    assert_eq!(r.dim_names(), &["Batch", "SeqLen", "Hidden"]);
    let r: NamedTensor<dims![Batch, SeqLen, Features], 3> = t.rename_last::<Features>();
    assert_eq!(r.dim_names(), &["Batch", "SeqLen", "Features"]);
    assert_eq!(r.sizes(), [2, 4, 6]);
}

#[test]
fn rename_last_handles_a_dim_that_appears_twice() {
    // `rename` cannot express this: both axes are `Hidden`, so both impls of
    // `ReplaceFirst` apply and the call is ambiguous. The right end is decided.
    let dev = dev();
    let w: NamedTensor<dims![Hidden, Hidden], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([6usize, 4]), &dev));
    let r: NamedTensor<dims![Hidden, Features], 2> = w.rename_last::<Features>();
    assert_eq!(r.dim_names(), &["Hidden", "Features"]);
    assert_eq!(r.sizes(), [6, 4]);
}

#[test]
fn map_inner_keeps_every_name() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
        NamedTensor::from_floats(vec![1.0f32, 2.0, 3.0, 4.0], [1usize, 2, 2], &dev);
    let doubled = t.clone().map_inner(|x| x * 2.0);
    assert_eq!(doubled.dim_names(), t.dim_names());
    assert_eq!(doubled.sizes(), [1, 2, 2]);
    assert_eq!(doubled.to_vec::<f32>(), vec![2.0, 4.0, 6.0, 8.0]);
    // and the claim is checked where a rank change would be caught: `new`
    assert_eq!(t.to_vec::<f32>(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn sizes_reads_axis_lengths_in_order() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
        NamedTensor::new(Tensor::zeros(Shape::new([2usize, 5, 7]), &dev));
    assert_eq!(t.sizes(), [2, 5, 7]);
    // the same fact `shape` reports, without the intermediate `Vec`
    assert_eq!(t.sizes()[1], t.shape().dims::<3>()[1]);
}

#[test]
fn to_vec_reads_row_major_and_names_the_tensor_when_the_dtype_is_wrong() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> =
        NamedTensor::from_floats(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3], &dev);
    assert_eq!(t.to_vec::<f32>(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(t.to_data().dtype(), DType::F32);
    assert_eq!(t.clone().into_data().dtype(), DType::F32);
    let err = std::panic::catch_unwind(|| t.to_vec::<i64>()).unwrap_err();
    let msg = match err.downcast_ref::<String>() {
        Some(m) => m.clone(),
        None => err.downcast_ref::<&str>().unwrap().to_string(),
    };
    assert!(
        msg.starts_with("named-tensor: cannot read (M,N)"),
        "unexpected message: {msg}"
    );
}

#[test]
fn sum_to_scalar() {
    let dev = dev();
    let t: NamedTensor<dims![SeqLen, Features], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([4usize, 8]), &dev));
    let s: NamedTensor<dims![Features], 1> = t.sum_dims::<dims![SeqLen], _, _>();
    let h: NamedTensor<dims![Hidden], 1> = rename::<Features, Hidden, _, _, _, 1>(s);
    let total: ScalarTensor = sum(h);
    assert_eq!(total.into_scalar::<f32>(), 32.0);
}

#[test]
fn mean_reduce() {
    let dev = dev();
    let t: NamedTensor<dims![SeqLen, Features], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2usize, 4]),
        &dev,
    ));
    let m: NamedTensor<dims![Features], 1> = t.mean_dims::<dims![SeqLen], _, _>();
    assert_eq!(m.dim_names(), &["Features"]);
    assert_eq!(m.shape().to_vec(), [4]);
    let val: f32 = m.inner.mean().into_scalar();
    assert!((val - 4.5).abs() < 1e-4, "expected 4.5, got {val}");
}

#[test]
fn mean_to_scalar() {
    let dev = dev();
    let t: NamedTensor<dims![Features], 1> =
        NamedTensor::new(Tensor::from_data([2.0f32, 4.0, 6.0, 8.0], &dev));
    let s: ScalarTensor = t.mean();
    assert_eq!(s.into_scalar::<f32>(), 5.0);
}

#[test]
fn mean_multi_dim() {
    let dev = dev();
    let t: NamedTensor<dims![SeqLen, Features], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [2usize, 4]),
        &dev,
    ));
    let s: ScalarTensor = t.mean();
    assert_eq!(s.into_scalar::<f32>(), 4.5);
}

#[test]
fn mean_multi_dim_partial() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, SeqLen, Features], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (1..=24).map(|x| x as f32).collect::<Vec<_>>(),
            [2usize, 3, 4],
        ),
        &dev,
    ));
    let m: NamedTensor<dims![Features], 1> = t.mean_dims::<dims![Batch, SeqLen], _, _>();
    assert_eq!(m.dim_names(), &["Features"]);
    assert_eq!(m.shape().to_vec(), [4]);
    // mean over Batch and SeqLen for each of the 4 features
    let val: f32 = m.inner.mean().into_scalar();
    assert!((val - 12.5).abs() < 1e-4, "expected 12.5, got {val}");
}

#[test]
fn every_dim_at_once_gives_a_scalar_tensor() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::from_data([[1.0f32, 2.0], [3.0, 4.0]], &dev));
    assert_eq!(t.clone().sum().into_scalar::<f32>(), 10.0);
    assert_eq!(t.clone().mean().into_scalar::<f32>(), 2.5);
    assert_eq!(t.clone().max().into_scalar::<f32>(), 4.0);
    assert_eq!(t.clone().min().into_scalar::<f32>(), 1.0);
    assert_eq!(t.clone().prod().into_scalar::<f32>(), 24.0);
    // The free functions need no annotation either.
    let total: ScalarTensor = sum(t);
    assert!(total.dim_names().is_empty());
    assert_eq!(total.into_scalar::<f32>(), 10.0);
}

#[test]
fn sub_same_shape() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 5.0);
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c: NamedTensor<dims![M, N], 2> = sub(a, b);
    assert_eq!(c.dim_names(), &["M", "N"]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4, "expected mean 3.0, got {mean}");
}

#[test]
fn sub_with_minus_operator() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 5.0);
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c = a - b;
    assert_eq!(c.dim_names(), &["M", "N"]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4, "expected mean 3.0, got {mean}");
}

#[test]
fn sub_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 10.0);
    let bias: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 2.0, 3.0, 4.0, 5.0], &dev));
    let out: NamedTensor<dims![M, N], 2> = sub(mat, bias);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);
}

#[test]
fn mul_same_shape() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 3.0);
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c: NamedTensor<dims![M, N], 2> = mul(a, b);
    assert_eq!(c.dim_names(), &["M", "N"]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 6.0).abs() < 1e-4, "expected mean 6.0, got {mean}");
}

#[test]
fn mul_with_star_operator() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 3.0);
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c = a * b;
    assert_eq!(c.dim_names(), &["M", "N"]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 6.0).abs() < 1e-4, "expected mean 6.0, got {mean}");
}

#[test]
fn mul_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 4.0);
    let scale: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([2.0f32, 2.0, 2.0, 2.0, 2.0], &dev));
    let out: NamedTensor<dims![M, N], 2> = mul(mat, scale);
    assert_eq!(out.dim_names(), &["M", "N"]);
    let mean: f32 = out.inner.mean().into_scalar();
    assert!((mean - 8.0).abs() < 1e-4, "expected mean 8.0, got {mean}");
}

#[test]
fn div_same_shape() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 6.0);
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c: NamedTensor<dims![M, N], 2> = div(a, b);
    assert_eq!(c.dim_names(), &["M", "N"]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4, "expected mean 3.0, got {mean}");
}

#[test]
fn div_with_slash_operator() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 6.0);
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);
    let c = a / b;
    assert_eq!(c.dim_names(), &["M", "N"]);
    let mean: f32 = c.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4, "expected mean 3.0, got {mean}");
}

#[test]
fn div_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 10.0);
    let scale: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([2.0f32, 2.0, 2.0, 2.0, 2.0], &dev));
    let out: NamedTensor<dims![M, N], 2> = div(mat, scale);
    assert_eq!(out.dim_names(), &["M", "N"]);
    let mean: f32 = out.inner.mean().into_scalar();
    assert!((mean - 5.0).abs() < 1e-4, "expected mean 5.0, got {mean}");
}

#[test]
fn add_operator_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    let bias: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 2.0, 3.0, 4.0, 5.0], &dev));
    let out = mat.add(bias);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);
}

#[test]
fn sub_operator_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 10.0);
    let bias: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([1.0f32, 2.0, 3.0, 4.0, 5.0], &dev));
    let out = mat - bias;
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);
}

#[test]
fn mul_operator_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 4.0);
    let scale: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([2.0f32, 2.0, 2.0, 2.0, 2.0], &dev));
    let out = mat * scale;
    assert_eq!(out.dim_names(), &["M", "N"]);
    let mean: f32 = out.inner.mean().into_scalar();
    assert!((mean - 8.0).abs() < 1e-4, "expected mean 8.0, got {mean}");
}

#[test]
fn div_operator_broadcast() {
    let dev = dev();
    let mat: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 10.0);
    let scale: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::from_data([2.0f32, 2.0, 2.0, 2.0, 2.0], &dev));
    let out = mat / scale;
    assert_eq!(out.dim_names(), &["M", "N"]);
    let mean: f32 = out.inner.mean().into_scalar();
    assert!((mean - 5.0).abs() < 1e-4, "expected mean 5.0, got {mean}");
}

#[test]
fn scalar_operators_keep_dims() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 3]), &dev));

    let outs = [
        a.clone() + 1.0,
        a.clone() - 1.0,
        a.clone() * 2.0,
        a.clone() / 2.0,
    ];
    for out in outs {
        assert_eq!(out.dim_names(), &["M", "N"]);
        assert_eq!(out.inner.shape(), Shape::new([2, 3]));
    }

    let mean: f32 = (a.clone() + 1.0).inner.mean().into_scalar();
    assert!((mean - 2.0).abs() < 1e-6, "expected mean 2.0, got {mean}");
    let mean: f32 = (a * 4.0).inner.mean().into_scalar();
    assert!((mean - 4.0).abs() < 1e-6, "expected mean 4.0, got {mean}");
}

#[test]
fn scalar_operator_takes_any_element_type() {
    let dev = dev();
    let a: NamedTensor<dims![M], 1> = NamedTensor::new(Tensor::ones(Shape::new([4usize]), &dev));

    let mean = |t: NamedTensor<dims![M], 1>| -> f32 {
        let m: f32 = t.inner.mean().into_scalar();
        m
    };
    assert!((mean(a.clone() * 2.0f32) - 2.0).abs() < 1e-6);
    assert!((mean(a.clone() * 3.0f64) - 3.0).abs() < 1e-6);
    assert!((mean(a.clone() * 5i32) - 5.0).abs() < 1e-6);
    assert!((mean(a.clone() / 2u32) - 0.5).abs() < 1e-6);
    // An untyped literal falls back to i32 / f64 and still converts.
    assert!((mean(a.clone() * 2) - 2.0).abs() < 1e-6);
    assert!((mean(a + 0.5) - 1.5).abs() < 1e-6);
}

#[test]
fn scalar_operator_still_resolves_tensor_operand() {
    let dev = dev();
    let a: NamedTensor<dims![M], 1> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize]), &dev) * 2.0);
    let b: NamedTensor<dims![M], 1> = NamedTensor::new(Tensor::ones(Shape::new([3usize]), &dev));
    // Both impls are live: the rhs type decides, and the result is the same dims.
    let sum = a * b;
    assert_eq!(sum.dim_names(), &["M"]);
    let mean: f32 = sum.inner.mean().into_scalar();
    assert!((mean - 2.0).abs() < 1e-6, "expected mean 2.0, got {mean}");
}

#[test]
fn untyped_roundtrip() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 3.0);

    let u = a.untyped();
    assert_eq!(u.names(), &["M".to_string(), "N".to_string()]);

    let back: NamedTensor<dims![M, N], 2> = u.to_named();
    assert_eq!(back.dim_names(), &["M", "N"]);
    assert_eq!(back.shape().to_vec(), [3, 5]);
    let mean: f32 = back.inner.mean().into_scalar();
    assert!((mean - 3.0).abs() < 1e-4);
}

#[test]
fn untyped_roundtrip_permuted() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));

    let u = a.untyped();
    let back: NamedTensor<dims![N, M], 2> = u.to_named();
    assert_eq!(back.dim_names(), &["N", "M"]);
    assert_eq!(back.shape().to_vec(), [3, 2]);
}

fn arange_mn(dev: &burn::prelude::Device) -> NamedTensor<dims![M, N], 2> {
    NamedTensor::new(Tensor::from_data(
        TensorData::new((0..24).map(|x| x as f32).collect::<Vec<_>>(), [4usize, 6]),
        dev,
    ))
}

#[test]
fn slice_resolves_dims_by_name_in_any_order() {
    let t = arange_mn(&dev());
    let out = t.slice(s![N => 1..3, M => 2..4]);
    assert_eq!(out.shape().to_vec(), [2, 2]);
    out.inner
        .into_data()
        .assert_eq(&TensorData::from([[13.0f32, 14.0], [19.0, 20.0]]), true);
}

#[test]
fn slice_keeps_unmentioned_dims_whole() {
    let t = arange_mn(&dev());
    let out = t.slice(s![N => 0..2]);
    assert_eq!(out.shape().to_vec(), [4, 2]);
    assert_eq!(out.dim_names(), &["M", "N"]);
}

#[test]
fn slice_supports_steps_and_negative_indices() {
    let t = arange_mn(&dev());
    let out = t.slice(s![N => 0..6;2, M => -1..]);
    assert_eq!(out.shape().to_vec(), [1, 3]);
    out.inner
        .into_data()
        .assert_eq(&TensorData::from([[18.0f32, 20.0, 22.0]]), true);
}

#[test]
fn slice_spec_is_reusable_across_layouts() {
    let a = arange_mn(&dev());
    let b: NamedTensor<dims![N, M], 2> = permute(a.clone());

    let spec = s![M => 0..2, N => 0..3];
    let sa = a.slice(spec.clone());
    let sb = b.slice(spec);

    // Positions resolved per-tensor: M is axis 0 in `a` but axis 1 in `b`.
    assert_eq!(sa.shape().to_vec(), [2, 3]);
    assert_eq!(sb.shape().to_vec(), [3, 2]);
    let sb_mn: NamedTensor<dims![M, N], 2> = permute(sb);
    sb_mn
        .inner
        .into_data()
        .assert_eq(&sa.inner.into_data(), true);
}

#[test]
fn slice_by_slices_a_single_named_dim() {
    let t = arange_mn(&dev());
    let out = t.slice_by(N, s![1..4]);
    assert_eq!(out.shape().to_vec(), [4, 3]);
}

#[test]
fn slice_assign_writes_the_named_region() {
    let dev = dev();
    let t = arange_mn(&dev);
    let values: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::zeros(Shape::new([2usize, 2]), &dev));
    let out = t.slice_assign(s![N => 1..3, M => 2..4], values);
    out.inner.into_data().assert_eq(
        &TensorData::from([
            [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0],
            [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            [12.0, 0.0, 0.0, 15.0, 16.0, 17.0],
            [18.0, 0.0, 0.0, 21.0, 22.0, 23.0],
        ]),
        true,
    );
}

#[test]
fn slice_fill_fills_the_named_region() {
    let t = arange_mn(&dev());
    let out = t.slice_fill(s![M => 0..1], -1.0);
    out.inner.into_data().assert_eq(
        &TensorData::from([
            [-1.0f32, -1.0, -1.0, -1.0, -1.0, -1.0],
            [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            [18.0, 19.0, 20.0, 21.0, 22.0, 23.0],
        ]),
        true,
    );
}

#[test]
fn isel_by_drops_the_named_dim() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, SeqLen, Hidden], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (0..24).map(|x| x as f32).collect::<Vec<_>>(),
            [2usize, 3, 4],
        ),
        &dev,
    ));

    let out: NamedTensor<dims![Batch, Hidden], 2> = t.clone().isel_by(SeqLen, 1);
    assert_eq!(out.dim_names(), &["Batch", "Hidden"]);
    out.inner.into_data().assert_eq(
        &TensorData::from([[4.0f32, 5.0, 6.0, 7.0], [16.0, 17.0, 18.0, 19.0]]),
        true,
    );

    // Negative indices count from the end.
    let last: NamedTensor<dims![Batch, SeqLen], 2> = t.isel_by(Hidden, -1);
    last.inner.into_data().assert_eq(
        &TensorData::from([[3.0f32, 7.0, 11.0], [15.0, 19.0, 23.0]]),
        true,
    );

    // Selecting along the only dim leaves rank 0.
    let v: NamedTensor<dims![N], 1> = NamedTensor::new(Tensor::from_data([7.0f32, 8.0], &dev));
    let scalar: ScalarTensor = v.isel_by(N, -1);
    assert_eq!(scalar.into_scalar::<f32>(), 8.0);
}

#[test]
fn isel_drops_every_dim_the_spec_names() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, SeqLen, Hidden], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(
            (0..24).map(|x| x as f32).collect::<Vec<_>>(),
            [2usize, 3, 4],
        ),
        &dev,
    ));

    // The same numbers as the `isel_by` chain above, in one call.
    let row: NamedTensor<dims![Hidden], 1> = t.clone().isel(s![Batch => 0, SeqLen => 2]);
    assert_eq!(row.dim_names(), &["Hidden"]);
    assert_eq!(row.to_vec::<f32>(), vec![8.0, 9.0, 10.0, 11.0]);

    // Entries may be written in any order, and negative indices count from the end.
    let row: NamedTensor<dims![Hidden], 1> = t.clone().isel(s![SeqLen => -1, Batch => 1]);
    assert_eq!(row.to_vec::<f32>(), vec![20.0, 21.0, 22.0, 23.0]);

    // Dims the spec does not name stay, extents and all.
    let slab: NamedTensor<dims![SeqLen, Hidden], 2> = t.isel(s![Batch => 1]);
    assert_eq!(slab.dim_names(), &["SeqLen", "Hidden"]);
    assert_eq!(slab.sizes(), [3, 4]);
}

#[test]
fn isel_drops_by_position_not_by_extent() {
    // A kept dim of size 1 survives: only the axes the spec names are dropped.
    let dev = dev();
    let t: NamedTensor<dims![M, N, K], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [1usize, 1, 4]),
        &dev,
    ));
    let out: NamedTensor<dims![N, K], 2> = t.isel(s![M => 0]);
    assert_eq!(out.dim_names(), &["N", "K"]);
    assert_eq!(out.sizes(), [1, 4]);
}

#[test]
fn an_index_entry_still_narrows_when_sliced() {
    // `s![Batch => 1]` builds an index entry; `slice` honours it as extent 1.
    let dev = dev();
    let t: NamedTensor<dims![Batch, SeqLen], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new((0..6).map(|x| x as f32).collect::<Vec<_>>(), [2usize, 3]),
        &dev,
    ));
    let out: NamedTensor<dims![Batch, SeqLen], 2> = t.slice(s![Batch => 1]);
    assert_eq!(out.sizes(), [1, 3]);
    assert_eq!(out.to_vec::<f32>(), vec![3.0, 4.0, 5.0]);
}

#[test]
fn concat_along_named_dim() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2usize, 2]),
        &dev,
    ));
    let b: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![5.0f32, 6.0, 7.0, 8.0], [2usize, 2]),
        &dev,
    ));
    // concat along M (axis 0): rows stack
    let out: NamedTensor<dims![M, N], 2> = concat(vec![a, b], M);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [4, 2]);
    out.inner.into_data().assert_eq(
        &TensorData::from([[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
        true,
    );
}

#[test]
fn concat_along_second_named_dim() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2usize, 2]),
        &dev,
    ));
    let b: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![5.0f32, 6.0, 7.0, 8.0], [2usize, 2]),
        &dev,
    ));
    // concat along N (axis 1): columns stack
    let out: NamedTensor<dims![M, N], 2> = concat(vec![a, b], N);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 4]);
    out.inner.into_data().assert_eq(
        &TensorData::from([[1.0f32, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]]),
        true,
    );
}

#[test]
fn stack_prepends_a_new_named_dim() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2usize, 2]),
        &dev,
    ));
    let b: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![5.0f32, 6.0, 7.0, 8.0], [2usize, 2]),
        &dev,
    ));
    // stack along a new dim `Layer` → dims![Layer, M, N]
    let out: NamedTensor<dims![Layer, M, N], 3> = stack::<_, Layer, 2, 3>(vec![a, b], Layer);
    assert_eq!(out.dim_names(), &["Layer", "M", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 2, 2]);
    out.inner.into_data().assert_eq(
        &TensorData::from([[[1.0f32, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]),
        true,
    );
}

#[test]
fn stack_then_isel_roundtrips() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [2usize, 2]),
        &dev,
    ));
    let b: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![5.0f32, 6.0, 7.0, 8.0], [2usize, 2]),
        &dev,
    ));
    let stacked: NamedTensor<dims![Layer, M, N], 3> =
        stack::<_, Layer, 2, 3>(vec![a.clone(), b], Layer);
    // isel_by(Layer, 0) recovers the first input
    let first: NamedTensor<dims![M, N], 2> = stacked.isel_by(Layer, 0);
    first
        .inner
        .into_data()
        .assert_eq(&a.inner.into_data(), true);
}

#[test]
fn squeeze_dim_removes_a_unit_dim() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, M, N], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([1usize, 3, 5]), &dev));
    let out: NamedTensor<dims![M, N], 2> = t.squeeze_dim(Batch);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);

    // Removing the only dim gives a rank-0 tensor.
    let t: NamedTensor<dims![Batch], 1> = NamedTensor::new(Tensor::from_data([4.0f32], &dev));
    let scalar: ScalarTensor = t.squeeze_dim(Batch);
    assert_eq!(scalar.into_scalar::<f32>(), 4.0);
}

#[test]
#[should_panic(expected = "cannot squeeze dim 'M' of shape [3, 5]: size is 3, not 1")]
fn squeeze_dim_panics_on_non_unit_dim() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    let _: NamedTensor<dims![N], 1> = t.squeeze_dim(M);
}

#[test]
fn squeeze_removes_the_listed_dims() {
    let dev = dev();
    let t: NamedTensor<dims![Batch, M, K, N], 4> =
        NamedTensor::new(Tensor::ones(Shape::new([1usize, 3, 1, 5]), &dev));
    let out: NamedTensor<dims![M, N], 2> = t.squeeze::<dims![Batch, K], _, _, 2>();
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);
}

#[test]
fn squeeze_every_dim_gives_a_rank0_tensor() {
    let dev = dev();
    let inner: Tensor<2> = Tensor::from_data([[2.5f32]], &dev);
    let t: NamedTensor<dims![Batch, K], 2> = NamedTensor::new(inner.cast(DType::F64));
    let out: ScalarTensor = t.squeeze::<dims![Batch, K], _, _, 0>();
    assert!(out.dim_names().is_empty());
    assert!(out.shape().to_vec().is_empty());
    assert_eq!(out.dtype(), DType::F64);
    assert_eq!(out.clone().into_scalar::<f64>(), 2.5);
    assert_eq!(
        out.inner.clone().into_data().try_to_vec::<f64>().unwrap(),
        vec![2.5]
    );
    // Rank-0 formatting underflows in burn, so this covers our Display guard.
    assert!(format!("{out}").contains("2.5"));
}

#[test]
#[should_panic(expected = "cannot squeeze dim 'M' of shape [3, 5]: size is 3, not 1")]
fn squeeze_every_dim_panics_on_non_unit_dim() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    let _: ScalarTensor = t.squeeze::<dims![M, N], _, _, 0>();
}

#[test]
fn align_to_adds_size1_dims() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // Insert a new dim `K` in the middle: dims![M, K, N]
    let out: NamedTensor<dims![M, K, N], 3> = align_to(t);
    assert_eq!(out.dim_names(), &["M", "K", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 1, 3]);
    out.inner.into_data().assert_eq(
        &TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 1, 3]),
        true,
    );
}

#[test]
fn align_to_permutes() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // Reorder to dims![N, M]
    let out: NamedTensor<dims![N, M], 2> = align_to(t);
    assert_eq!(out.dim_names(), &["N", "M"]);
    assert_eq!(out.shape().to_vec(), [3, 2]);
    out.inner.into_data().assert_eq(
        &TensorData::new(vec![1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0], [3usize, 2]),
        true,
    );
}

#[test]
fn align_to_method_form() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    let out: NamedTensor<dims![N, K, M], 3> = t.align_to();
    assert_eq!(out.dim_names(), &["N", "K", "M"]);
    assert_eq!(out.shape().to_vec(), [3, 1, 2]);
}

#[test]
fn align_as_matches_other() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    let other: NamedTensor<dims![N, K, M], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 1, 2]), &dev));
    let out: NamedTensor<dims![N, K, M], 3> = align_as(t, &other);
    assert_eq!(out.dim_names(), &["N", "K", "M"]);
    assert_eq!(out.shape().to_vec(), [3, 1, 2]);
}

#[test]
fn align_as_method_form() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    let other: NamedTensor<dims![N, K, M], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 1, 2]), &dev));
    let out: NamedTensor<dims![N, K, M], 3> = t.align_as(&other);
    assert_eq!(out.dim_names(), &["N", "K", "M"]);
    assert_eq!(out.shape().to_vec(), [3, 1, 2]);
}

#[test]
fn align_to_identity_is_noop() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // Target equals source: no permute, no insert.
    let out: NamedTensor<dims![M, N], 2> = align_to(t);
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 3]);
    out.inner.into_data().assert_eq(
        &TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        true,
    );
}

#[test]
fn align_to_prepends_new_dim() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // New dim `K` at the front.
    let out: NamedTensor<dims![K, M, N], 3> = align_to(t);
    assert_eq!(out.dim_names(), &["K", "M", "N"]);
    assert_eq!(out.shape().to_vec(), [1, 2, 3]);
    out.inner.into_data().assert_eq(
        &TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [1usize, 2, 3]),
        true,
    );
}

#[test]
fn align_to_adds_multiple_dims() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // Two new dims, one at the front and one in the middle.
    let out: NamedTensor<dims![K, M, H, N], 4> = align_to(t);
    assert_eq!(out.dim_names(), &["K", "M", "H", "N"]);
    assert_eq!(out.shape().to_vec(), [1, 2, 1, 3]);
    out.inner.into_data().assert_eq(
        &TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [1usize, 2, 1, 3]),
        true,
    );
}

#[test]
fn align_as_verifies_data() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    let other: NamedTensor<dims![N, K, M], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 1, 2]), &dev));
    // Combined permute (M,N → N,M) + insert (K): flat data is the transpose.
    let out: NamedTensor<dims![N, K, M], 3> = align_as(t, &other);
    out.inner.into_data().assert_eq(
        &TensorData::new(vec![1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0], [3usize, 1, 2]),
        true,
    );
}

#[test]
fn align_to_rank1() {
    let dev = dev();
    let t: NamedTensor<dims![M], 1> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0], [3usize]),
        &dev,
    ));
    let out: NamedTensor<dims![K, M], 2> = align_to(t);
    assert_eq!(out.dim_names(), &["K", "M"]);
    assert_eq!(out.shape().to_vec(), [1, 3]);
    out.inner
        .into_data()
        .assert_eq(&TensorData::new(vec![1.0f32, 2.0, 3.0], [1usize, 3]), true);
}

#[test]
fn cumsum_along_named_dim() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // cumsum along N (axis 1): running total within each row
    let out = t.cumsum::<dims![N], _>();
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 3]);
    out.inner.into_data().assert_eq(
        &TensorData::from([[1.0f32, 3.0, 6.0], [4.0, 9.0, 15.0]]),
        true,
    );
}

#[test]
fn cumsum_prefix_sum() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // prefix sum over both M and N: corner sums
    let out = t.cumsum::<dims![M, N], _>();
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [2, 3]);
    out.inner.into_data().assert_eq(
        &TensorData::from([[1.0f32, 3.0, 6.0], [5.0, 12.0, 21.0]]),
        true,
    );
}

// `t.add(rhs)` / `.sub()` / `.mul()` / `.div()` require `rhs`'s dims to be a
// subset of `t`'s dims, proven at compile time by the `Subset` witness. Passing
// a rhs-only dim (`a.add(b)` with `dims![B, S]` and `dims![S, H]`) is a type
// error, whereas `a + b` can only reject it at runtime.

#[test]
fn checked_method_matches_operator() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    let b: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev) * 2.0);

    let out = a.clone().add(b.clone());
    assert_eq!(out.dim_names(), &["M", "N"]);
    assert_eq!(out.shape().to_vec(), [3, 5]);
    out.inner
        .into_data()
        .assert_eq(&(a + b).inner.into_data(), true);
}

#[test]
fn checked_method_aligns_rank1_rhs() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, SeqLen, Features], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 4, 8]), &dev));
    let bias: NamedTensor<dims![Features], 1> =
        NamedTensor::new(Tensor::ones(Shape::new([8]), &dev) * 3.0);

    let out = x.add(bias);
    assert_eq!(out.dim_names(), &["Batch", "SeqLen", "Features"]);
    assert_eq!(out.shape().to_vec(), [2, 4, 8]);
    out.inner
        .into_data()
        .assert_eq(&TensorData::full([2usize, 4, 8], 4.0f32), true);
}

#[test]
fn checked_method_chain_without_annotations() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, SeqLen, Features], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 4, 8]), &dev));
    let y: NamedTensor<dims![Batch, SeqLen, Features], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 4, 8]), &dev) * 2.0);
    let z: NamedTensor<dims![SeqLen], 1> =
        NamedTensor::new(Tensor::ones(Shape::new([4]), &dev) * 5.0);
    let w: NamedTensor<dims![Batch], 1> = NamedTensor::new(Tensor::ones(Shape::new([2]), &dev));

    // 1 + 2*5 - 1 = 10
    let out = x.add(y.mul(z)).sub(w);
    assert_eq!(out.dim_names(), &["Batch", "SeqLen", "Features"]);
    assert_eq!(out.shape().to_vec(), [2, 4, 8]);
    out.inner
        .into_data()
        .assert_eq(&TensorData::full([2usize, 4, 8], 10.0f32), true);
}

#[test]
fn checked_method_permutes_rhs() {
    let dev = dev();
    let t: NamedTensor<dims![M, N], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2usize, 3]),
        &dev,
    ));
    // rhs dims in a different order are permuted to match lhs
    let other: NamedTensor<dims![N, M], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0], [3usize, 2]),
        &dev,
    ));
    let out = t.add(other);
    assert_eq!(out.dim_names(), &["M", "N"]);
    out.inner.into_data().assert_eq(
        &TensorData::from([[11.0f32, 32.0, 53.0], [24.0, 45.0, 66.0]]),
        true,
    );
}

#[test]
fn operator_panics_on_rhs_only_dim() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    // `K` is only on the rhs: operators keep the lhs dim list, so it cannot be
    // broadcast into the output and must be rejected rather than dropped.
    let b: NamedTensor<dims![N, K], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([5usize, 7]), &dev));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a + b));
    let msg = *res.unwrap_err().downcast::<String>().unwrap();
    assert!(
        msg.contains("rhs dims [\"K\"] are not present in lhs dims"),
        "got: {msg}"
    );
    assert!(
        msg.contains("`.add()`"),
        "panic should point at the checked method: {msg}"
    );
    assert!(
        msg.contains("`dims![M, N, K]`"),
        "panic should name the output to write: {msg}"
    );
}

#[test]
fn operator_panic_names_the_incompatible_dim() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 5]), &dev));
    let b: NamedTensor<dims![M], 1> = NamedTensor::new(Tensor::ones(Shape::new([3usize]), &dev));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a + b));
    let msg = *res.unwrap_err().downcast::<String>().unwrap();
    // reports the dim name and both sizes, not burn's positional `dimension '0'`
    assert!(
        msg.contains("dim `M` has incompatible sizes (lhs 2, rhs 3)"),
        "got: {msg}"
    );
}

#[test]
fn neg_preserves_names() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> = NamedTensor::from_data(
        TensorData::new(vec![1.0f32, -2.0, 3.0, -4.0], [2usize, 2]),
        &dev,
    );
    let b = -a;
    assert_eq!(b.dim_names(), &["M", "N"]);
    assert_eq!(b.shape().to_vec(), [2, 2]);
    b.inner
        .into_data()
        .assert_eq(&TensorData::from([[-1.0f32, 2.0], [-3.0, 4.0]]), true);
}

#[test]
fn neg_rank1_and_roundtrip() {
    let dev = dev();
    let a: NamedTensor<dims![Features], 1> =
        NamedTensor::from_floats(vec![1.5f32, -2.5, 0.0], [3usize], &dev);
    let b = -a;
    assert_eq!(b.dim_names(), &["Features"]);
    let back = -b;
    assert_eq!(back.dim_names(), &["Features"]);
    back.inner
        .into_data()
        .assert_eq(&TensorData::new(vec![1.5f32, -2.5, 0.0], [3usize]), true);
}

#[test]
fn isel_can_reach_rank_zero() {
    let dev = dev();
    let v: NamedTensor<dims![N], 1> = NamedTensor::new(Tensor::from_data([7.0f32, 8.0], &dev));
    let scalar: ScalarTensor = v.isel(s![N => -1]);
    assert_eq!(scalar.into_scalar::<f32>(), 8.0);
}

#[test]
fn an_int_tensor_can_carry_names_too() {
    let dev = dev();
    let ids: NamedTensor<dims![Batch, SeqLen], 2, Int> = NamedTensor::new(
        Tensor::<2, Int>::from_data(TensorData::from([[1i32, 2, 0]]), &dev),
    );
    assert_eq!(ids.dim_names(), &["Batch", "SeqLen"]);
    assert_eq!(ids.sizes(), [1, 3]);

    // The names outlive the kind, so the mask keeps them: an id of 0 is padding.
    let keep: NamedTensor<dims![Batch, SeqLen], 2> = ids.map_inner(|t| t.not_equal_elem(0).float());
    assert_eq!(keep.dim_names(), &["Batch", "SeqLen"]);
    keep.inner
        .into_data()
        .assert_eq(&TensorData::from([[1.0f32, 1.0, 0.0]]), true);
}

#[test]
fn split_dims_replaces_one_dim_with_a_run() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 3, 12]), &dev));
    let split: NamedTensor<dims![Batch, SeqLen, H, K], 4> =
        split_dims!(x, Hidden => [H, K], H = 4, K = 3);
    assert_eq!(split.dim_names(), &["Batch", "SeqLen", "H", "K"]);
    assert_eq!(split.sizes(), [2, 3, 4, 3]);
}

#[test]
fn split_then_merge_round_trips_the_names() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, Hidden], 2> =
        NamedTensor::new(Tensor::arange(0..24, &dev).float().reshape([2, 12]));
    let before = x.inner.to_data();
    let split: NamedTensor<dims![Batch, H, K], 3> = split_dims!(x, Hidden => [H, K], H = 4, K = 3);
    let merged: NamedTensor<dims![Batch, Hidden], 2> = merge_dims!(split, [H, K] => Hidden);
    assert_eq!(merged.dim_names(), &["Batch", "Hidden"]);
    merged.inner.into_data().assert_eq(&before, true);
}

#[test]
fn merge_takes_the_run_wherever_it_sits() {
    let dev = dev();
    let x: NamedTensor<dims![H, K, Batch], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([4usize, 3, 2]), &dev));
    let merged: NamedTensor<dims![Hidden, Batch], 2> = merge_dims!(x, [H, K] => Hidden);
    assert_eq!(merged.dim_names(), &["Hidden", "Batch"]);
    assert_eq!(merged.sizes(), [12, 2]);
}

#[test]
#[should_panic(expected = "named-tensor: split of 'Hidden' expects 4 × 3 but that dim is 8")]
fn split_extents_must_multiply_to_the_source_dim() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, Hidden], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 8]), &dev));
    let _: NamedTensor<dims![Batch, H, K], 3> = split_dims!(x, Hidden => [H, K], H = 4, K = 3);
}

#[test]
#[should_panic(
    expected = "named-tensor: computed dim list `[Batch, H, K]` is not the annotated one"
)]
fn split_output_must_be_the_annotated_list() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, Hidden], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 12]), &dev));
    // The extents are right, the names are in the wrong order.
    let _: NamedTensor<dims![Batch, K, H], 3> = split_dims!(x, Hidden => [H, K], H = 4, K = 3);
}

#[test]
#[should_panic(expected = "named-tensor: dim 'Hidden' not found in")]
fn split_names_the_dim_it_does_not_have() {
    let dev = dev();
    let x: NamedTensor<dims![Batch, Features], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 12]), &dev));
    let _: NamedTensor<dims![H, K, Features], 3> = split_dims!(x, Hidden => [H, K], H = 4, K = 3);
}

#[test]
#[should_panic(expected = "named-tensor: dims [\"H\", \"K\"] are not adjacent in order in")]
fn merge_needs_the_run_adjacent_and_in_order() {
    let dev = dev();
    let x: NamedTensor<dims![H, Batch, K], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([4usize, 2, 3]), &dev));
    let _: NamedTensor<dims![Hidden, Batch], 2> = merge_dims!(x, [H, K] => Hidden);
}
