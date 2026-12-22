use burn::tensor::{Shape, Tensor};
use named_tensor::typed::NamedTensor;
use named_tensor::{checked_ops, dim, dims};

dim!(M, N, K);

fn dev() -> burn::prelude::Device {
    Default::default()
}

#[checked_ops]
fn add_infix(
    a: NamedTensor<dims![M, N], 2>,
    b: NamedTensor<dims![N], 1>,
) -> NamedTensor<dims![M, N], 2> {
    a + b
}

#[test]
fn infix_is_the_checked_add() {
    let dev = dev();
    let a: NamedTensor<dims![M, N], 2> =
        NamedTensor::new(Tensor::ones(Shape::new([3usize, 5]), &dev));
    let b: NamedTensor<dims![N], 1> =
        NamedTensor::new(Tensor::ones(Shape::new([5usize]), &dev) * 2.0);
    let want = a.clone().add(b.clone());
    let got = add_infix(a, b);
    assert_eq!(got.dim_names(), &["M", "N"]);
    assert_eq!(got.shape().to_vec(), [3, 5]);
    got.inner
        .into_data()
        .assert_eq(&want.inner.into_data(), true);
}

#[checked_ops]
fn mixed(a: f32, b: f32, s: String) -> (f32, String, usize) {
    const N: usize = 2 + 2;
    let sum = a + b;
    let product: &f32 = &(a * b);
    let diff = match a - b {
        x => x,
    };
    let text = s + "!";
    let array = [0u8; 2 + 2];
    let nested = const { 1 + 1 };
    let mut count = 1usize;
    count += N;
    (
        sum + *product + diff + nested as f32,
        text,
        count + array.len(),
    )
}

#[test]
fn non_tensor_arithmetic_is_unchanged() {
    let (number, text, count) = mixed(1.5, 2.0, String::from("hi"));
    assert!((number - 8.0).abs() < 1e-6, "{number}");
    assert_eq!(text, "hi!");
    assert_eq!(count, 9);
}

struct Holder {
    value: f32,
}

#[checked_ops]
impl Holder {
    fn plus(&self, other: &Holder) -> f32 {
        self.value + other.value
    }
}

#[test]
fn methods_are_rewritten() {
    let a = Holder { value: 1.5 };
    let b = Holder { value: 2.5 };
    assert!((a.plus(&b) - 4.0).abs() < 1e-6);
}

#[checked_ops]
mod inline {
    pub fn twice(x: u8) -> u8 {
        x + x
    }
}

#[test]
fn inline_modules_are_rewritten() {
    assert_eq!(inline::twice(3), 6);
}
