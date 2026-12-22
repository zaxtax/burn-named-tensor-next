#![allow(clippy::type_complexity)]

// Law tests: shape transformations have to compose the way the functor laws say
// they do. Each case compares values, not just names and shapes, because the
// name-to-axis bookkeeping is where these operations can go quietly wrong.

use burn::tensor::{Shape, Tensor, TensorData};
use named_tensor::typed::{NamedTensor, align_as, align_to, permute, rename};
use named_tensor::untyped::NamedTensor as U;
use named_tensor::{dim, dims, untyped};

dim!(A, B, C, D, Q);

fn dev() -> burn::prelude::Device {
    Default::default()
}

fn perms(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for p in perms(n - 1) {
        for at in 0..=p.len() {
            let mut q = p.clone();
            q.insert(at, n - 1);
            out.push(q);
        }
    }
    out
}

fn arange(n: usize) -> Vec<f32> {
    (0..n).map(|x| x as f32).collect()
}

/// Asking for any order, then asking for the original order, restores the values.
#[test]
fn permute_roundtrips_over_all_orders() {
    let dev = dev();
    let names = ["A", "B", "C", "D"];
    let shape = [2usize, 3, 5, 7];
    let data = arange(210);
    let base = U::<4>::new(
        names,
        Tensor::from_data(TensorData::new(data.clone(), shape), &dev),
    );

    let orders = perms(4);
    assert_eq!(orders.len(), 24);
    for p in orders {
        let order: [&str; 4] = std::array::from_fn(|i| names[p[i]]);
        let there = untyped::permute(base.clone(), order);
        let back = untyped::permute(there, names);

        let got: Vec<&str> = back.names().iter().map(String::as_str).collect();
        assert_eq!(got, names, "order {p:?} did not restore the dim names");
        back.inner
            .into_data()
            .assert_eq(&TensorData::new(data.clone(), shape), true);
    }
}

/// Three permutations that cycle back to the start are the identity on values.
#[test]
fn permute_composes() {
    let dev = dev();
    let shape = [2usize, 3, 5];
    let data = arange(30);
    let t: NamedTensor<dims![A, B, C], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(data.clone(), shape),
        &dev,
    ));

    let x: NamedTensor<dims![C, A, B], 3> = permute(t);
    let y: NamedTensor<dims![B, C, A], 3> = permute(x);
    let z: NamedTensor<dims![A, B, C], 3> = permute(y);

    z.inner
        .into_data()
        .assert_eq(&TensorData::new(data, shape), true);
}

/// Aligning to the dim list the tensor already has changes nothing.
#[test]
fn align_to_own_list_is_identity() {
    let dev = dev();
    let shape = [2usize, 3, 5];
    let data = arange(30);
    let t: NamedTensor<dims![A, B, C], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(data.clone(), shape),
        &dev,
    ));

    let same: NamedTensor<dims![A, B, C], 3> = align_to(t.clone());
    same.inner
        .into_data()
        .assert_eq(&TensorData::new(data.clone(), shape), true);

    // And the same holds when the source has been permuted away first.
    let away: NamedTensor<dims![B, C, A], 3> = permute(t);
    let back: NamedTensor<dims![A, B, C], 3> = align_to(away);
    back.inner
        .into_data()
        .assert_eq(&TensorData::new(data, shape), true);
}

/// A target dim the tensor does not have becomes a size-1 axis, with the values
/// untouched.
#[test]
fn align_to_inserts_size_one_dims() {
    let dev = dev();
    let data = arange(6);
    let t: NamedTensor<dims![A, B], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(data.clone(), [2usize, 3]),
        &dev,
    ));

    let out: NamedTensor<dims![A, C, B], 3> = align_to(t);
    assert_eq!(out.dim_names(), &["A", "C", "B"]);
    assert_eq!(out.shape().to_vec(), [2, 1, 3]);
    out.inner
        .reshape::<2, _>([2, 3])
        .into_data()
        .assert_eq(&TensorData::new(data, [2usize, 3]), true);
}

/// Renaming is a relabelling only, so two renames back is the identity.
#[test]
fn rename_twice_is_identity() {
    let dev = dev();
    let data = arange(6);
    let t: NamedTensor<dims![A, B], 2> = NamedTensor::new(Tensor::from_data(
        TensorData::new(data.clone(), [2usize, 3]),
        &dev,
    ));

    let mid: NamedTensor<dims![Q, B], 2> = rename::<A, Q, _, _, _, 2>(t);
    assert_eq!(mid.dim_names(), &["Q", "B"]);
    let back: NamedTensor<dims![A, B], 2> = rename::<Q, A, _, _, _, 2>(mid);
    assert_eq!(back.dim_names(), &["A", "B"]);
    back.inner
        .into_data()
        .assert_eq(&TensorData::new(data, [2usize, 3]), true);
}

/// Aligning to another tensor's order and back is the identity on values.
#[test]
fn align_as_roundtrips() {
    let dev = dev();
    let shape = [2usize, 3, 5];
    let data = arange(30);
    let t: NamedTensor<dims![A, B, C], 3> = NamedTensor::new(Tensor::from_data(
        TensorData::new(data.clone(), shape),
        &dev,
    ));
    let by_cab: NamedTensor<dims![C, A, B], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([5usize, 2, 3]), &dev));
    let by_abc: NamedTensor<dims![A, B, C], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2usize, 3, 5]), &dev));

    let turned: NamedTensor<dims![C, A, B], 3> = align_as(t, &by_cab);
    assert_eq!(turned.dim_names(), &["C", "A", "B"]);
    assert_eq!(turned.shape().to_vec(), [5, 2, 3]);

    let back: NamedTensor<dims![A, B, C], 3> = align_as(turned, &by_abc);
    back.inner
        .into_data()
        .assert_eq(&TensorData::new(data, shape), true);
}
