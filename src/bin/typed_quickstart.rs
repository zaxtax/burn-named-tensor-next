// Every annotation here is a dim list; aliasing them away would hide the point.
#![allow(clippy::type_complexity)]

use burn::tensor::{Shape, Tensor};
use named_tensor::typed::{NamedTensor, ScalarTensor, matmul, sum_dims};
use named_tensor::{dim, dims, s};

dim!(Batch, SeqLen, Hidden, Vocab);

fn main() {
    let dev = Default::default();

    // Create named tensors: the type *is* the documentation
    let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
        NamedTensor::new(Tensor::ones(Shape::new([2, 10, 64]), &dev));
    let w: NamedTensor<dims![Hidden, Vocab], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([64, 1000]), &dev));

    // matmul contracts over `Hidden` (shared, not in output), so the result is dims![Batch, SeqLen, Vocab]
    let logits: NamedTensor<dims![Batch, SeqLen, Vocab], 3> = matmul(x, w);

    // Element-wise ops align the rhs into the lhs dim list by name and keep the
    // lhs dims as the output, so `bias` broadcasts into the trailing `Vocab` axis
    let bias: NamedTensor<dims![Vocab], 1> =
        NamedTensor::new(Tensor::zeros(Shape::new([1000]), &dev));
    let out: NamedTensor<dims![Batch, SeqLen, Vocab], 3> = logits + bias; // broadcasts Vocab into the output

    // `.add()` is the same rule, but proved at compile time instead of at runtime
    let _checked: NamedTensor<dims![Batch, SeqLen, Vocab], 3> = out.clone().add(out.clone());

    // Index by name: slice keeps the dims, isel_by drops one
    let recent = out.clone().slice(s![SeqLen => 5..10]);
    let head = out.clone().slice_by(SeqLen, 0..4);
    let first: NamedTensor<dims![SeqLen, Vocab], 2> = out.clone().isel_by(Batch, 0);

    // Reduce over named dims: the summed dims leave the type, the rest stays
    let summed: NamedTensor<dims![Batch, Vocab], 2> =
        sum_dims::<dims![SeqLen], _, _, _, _, _>(out.clone());

    // Reduce over every dim: nothing to name, so no turbofish, and the result is rank 0
    let total: ScalarTensor = out.clone().sum();
    let n: f32 = total.into_scalar(); // one device read; the element type is chosen here

    // Write to named regions: fill with a scalar, or assign another tensor
    let masked = out.slice_fill(s![SeqLen => 5..10], 0.0);
    let patched = masked.slice_assign(s![SeqLen => 5..10], recent.clone());

    println!(
        "dims: {:?}, shape: {:?}",
        recent.dim_names(),
        recent.shape()
    );
    println!("dims: {:?}, shape: {:?}", head.dim_names(), head.shape());
    println!("dims: {:?}, shape: {:?}", first.dim_names(), first.shape());
    println!(
        "dims: {:?}, shape: {:?}",
        patched.dim_names(),
        patched.shape()
    );
    println!(
        "dims: {:?}, shape: {:?}",
        summed.dim_names(),
        summed.shape()
    );
    println!("scalar: {n}");
}
