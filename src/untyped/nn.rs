//! Runtime-named `Linear` and `LayerNorm`.
//!
//! These are the untyped counterparts of [`crate::typed::nn`]. The stored
//! parameters are still burn's positional `Param`s; the dim names and the
//! extents they were built for are held by the layer, and every constraint is
//! checked when the layer runs:
//!
//! | Layer | Runtime constraint | What it means |
//! |---|---|---|
//! | [`Linear`] | the input carries `in_axis` | there must be an axis to project |
//! | `Linear::forward` | the input does not carry `out_axis` elsewhere | the projection must not leave two axes with one name |
//! | `Linear::forward` | the input's extent matches the weight | the weight maps that many inputs |
//! | [`LayerNorm`] | every `norm` axis is in the input at its configured size | there must be axes to normalize over, with the widths the layer was built for |
//! | `LayerNorm::forward` | gamma and beta hold the product of those extents | the scale and shift have one element per normalized position |
//!
//! As on the typed side, the dims need not be the last axes. `Linear` moves
//! `in_axis` to the end, applies the weight, and puts `out_axis` back in that
//! slot. `LayerNorm` moves all normalized dims to the end as one block,
//! normalizes over their product, and moves the axes back.
//!
//! ```rust
//! use burn::tensor::{Shape, Tensor};
//! use named_tensor::untyped::nn::{Axis, LayerNorm, Linear};
//! use named_tensor::untyped::NamedTensor;
//!
//! let dev = Default::default();
//!
//! let up = Linear::init(Axis::new("Hidden", 64), Axis::new("FF", 256), true, &dev);
//! let x: NamedTensor<3> = NamedTensor::new(
//!     ["Batch", "SeqLen", "Hidden"],
//!     Tensor::ones(Shape::new([2usize, 10, 64]), &dev),
//! );
//!
//! let y = up.forward(x);
//! assert_eq!(y.names(), &["Batch", "SeqLen", "FF"]);
//!
//! let norm = LayerNorm::init(&[Axis::new("FF", 256)], 1e-5, true, &dev);
//! let z = norm.forward(y);
//! assert_eq!(z.names(), &["Batch", "SeqLen", "FF"]);
//! ```

pub use super::axis::Axis;
use burn::module::{Param, ParamId};
use burn::nn::Initializer;
use burn::prelude::*;

use super::ops::{permute_by, to_array};
use super::tensor::NamedTensor;

/// `y = x W + b`, with `W` named `[in_axis, out_axis]` and optional `b` named
/// `[out_axis]`.
///
/// Storage is exactly burn's [`burn::nn::Linear`]. The difference is that the
/// layer remembers which axes the weight maps between, so [`forward`](Self::forward)
/// can find `in_axis` by name and derive the output names instead of asking for
/// them.
#[derive(Module, Debug)]
pub struct Linear {
    /// The weight, with axes `in_axis` and `out_axis` in that order.
    pub weight: Param<Tensor<2>>,
    /// The bias over `out_axis`, when the layer has one.
    pub bias: Option<Param<Tensor<1>>>,
    #[module(skip)]
    in_axis: Axis,
    #[module(skip)]
    out_axis: Axis,
}

impl Linear {
    /// Initialize a layer whose weight axes are `in_axis` and `out_axis`.
    ///
    /// Each axis carries its extent, so the weight has shape
    /// `[in_axis.size, out_axis.size]`.
    pub fn init(in_axis: Axis, out_axis: Axis, bias: bool, device: &Device) -> Self {
        let layer = burn::nn::LinearConfig::new(in_axis.size, out_axis.size)
            .with_bias(bias)
            .init(device);
        Self {
            weight: layer.weight,
            bias: layer.bias,
            in_axis,
            out_axis,
        }
    }

    /// Wrap a weight named `[in_axis, out_axis]` and a bias named `[out_axis]`.
    ///
    /// The axes and their extents are read from `weight`, and the bias's name
    /// and extent are checked against them here.
    pub fn from_named(weight: NamedTensor<2>, bias: Option<NamedTensor<1>>) -> Self {
        let [in_axis, out_axis] = weight.axes();
        if let Some(b) = &bias {
            assert_eq!(
                b.names(),
                std::slice::from_ref(&out_axis.name),
                "Linear<{} -> {}>: bias is named {:?}, expected [{:?}]",
                in_axis.name,
                out_axis.name,
                b.names(),
                out_axis.name,
            );
            let [bias_len] = b.shape().dims();
            assert_eq!(
                bias_len, out_axis.size,
                "Linear<{} -> {}>: weight maps to {} outputs but the bias has {bias_len} entries",
                in_axis.name, out_axis.name, out_axis.size,
            );
        }
        Self {
            weight: Param::initialized(ParamId::new(), weight.into_inner()),
            bias: bias.map(|b| Param::initialized(ParamId::new(), b.into_inner())),
            in_axis,
            out_axis,
        }
    }

    /// The axis this layer projects from, including its extent.
    pub fn in_axis(&self) -> &Axis {
        &self.in_axis
    }

    /// The axis this layer projects to, including its extent.
    pub fn out_axis(&self) -> &Axis {
        &self.out_axis
    }

    /// The name of the axis this layer projects from.
    pub fn in_dim(&self) -> &str {
        &self.in_axis.name
    }

    /// The name of the axis this layer projects to.
    pub fn out_dim(&self) -> &str {
        &self.out_axis.name
    }

    /// The stored weight, named `[in_axis, out_axis]`.
    pub fn named_weight(&self) -> NamedTensor<2> {
        NamedTensor::new(
            [self.in_axis.name.as_str(), self.out_axis.name.as_str()],
            self.weight.val(),
        )
    }

    /// The stored bias, named `[out_axis]`, if the layer has one.
    pub fn named_bias(&self) -> Option<NamedTensor<1>> {
        self.bias
            .as_ref()
            .map(|b| NamedTensor::new([self.out_axis.name.as_str()], b.val()))
    }

    /// Apply the layer along `in_axis`, leaving every other dim where it is.
    ///
    /// The input must carry `in_axis` exactly once, with the extent the layer
    /// was built for, and must not already carry `out_axis` on another axis.
    /// The result has the input's names with `in_axis` replaced by `out_axis`
    /// in place.
    pub fn forward<const D: usize>(&self, x: NamedTensor<D>) -> NamedTensor<D> {
        let what = format!("Linear<{} -> {}>", self.in_axis.name, self.out_axis.name);
        let names = x.names().clone();
        let axis = unique_dim(&names, &self.in_axis.name, &what);

        if self.in_axis.name != self.out_axis.name {
            assert!(
                !names
                    .iter()
                    .enumerate()
                    .any(|(i, n)| i != axis && n == &self.out_axis.name),
                "{what}: the input already carries '{}' on another axis ({names:?}); \
                 the projection would leave two axes with that name",
                self.out_axis.name,
            );
        }

        let weight = self.weight.val();
        let [d_in, d_out] = weight.dims();
        assert_eq!(
            self.in_axis.size, d_in,
            "{what}: the layer was built for an input of {} but the weight maps {d_in} inputs",
            self.in_axis.size,
        );
        assert_eq!(
            self.out_axis.size, d_out,
            "{what}: the layer was built for an output of {} but the weight maps to {d_out} outputs",
            self.out_axis.size,
        );

        let in_size = x.shape().to_vec()[axis];
        assert_eq!(
            in_size, d_in,
            "{what}: dim '{}' has size {in_size}, but the weight maps {d_in} inputs",
            self.in_axis.name,
        );
        if let Some(bias) = &self.bias {
            let [bias_len] = bias.val().dims();
            assert_eq!(
                bias_len, d_out,
                "{what}: the weight maps to {d_out} outputs, but the bias has {bias_len} entries",
            );
        }

        let to_last: Vec<usize> = (0..D).filter(|&i| i != axis).chain([axis]).collect();
        let moved = permute_by(x.into_inner(), &to_last);
        let out = burn::tensor::module::linear(moved, weight, self.bias.as_ref().map(|b| b.val()));

        // The feature axis is now last; put it back in the slot `in_axis` had.
        let mut from_last: Vec<usize> = (0..D - 1).collect();
        from_last.insert(axis, D - 1);

        let mut names = names;
        names[axis] = self.out_axis.name.clone();
        NamedTensor::from_parts(to_array(names.to_vec()), permute_by(out, &from_last))
    }
}

/// Layer normalization over the runtime-named dims `norm`.
///
/// `gamma` and `beta` are stored flat, one element per normalized position, in
/// the order the layer's dims were given.
#[derive(Module, Debug)]
pub struct LayerNorm {
    /// The learnable scale, flat over the normalized dims in order.
    pub gamma: Param<Tensor<1>>,
    /// The learnable shift, flat over the normalized dims in order, when present.
    pub beta: Option<Param<Tensor<1>>>,
    epsilon: f64,
    #[module(skip)]
    norm: Vec<Axis>,
}

impl LayerNorm {
    /// Initialize `gamma = 1` and `beta = 0` over the named dims and extents.
    ///
    /// The extents are values, so their product is what gets stored.
    pub fn init(norm: &[Axis], epsilon: f64, bias: bool, device: &Device) -> Self {
        assert!(
            !norm.is_empty(),
            "LayerNorm needs at least one normalized dim; an empty list normalizes nothing",
        );
        assert_unique_axes(norm, "LayerNorm", "normalized dims");
        let len: usize = norm.iter().map(|axis| axis.size).product();
        let gamma = Initializer::Ones.init([len], device);
        let beta = bias.then(|| Initializer::Zeros.init([len], device));
        Self {
            gamma,
            beta,
            epsilon,
            norm: norm.to_vec(),
        }
    }

    /// Wrap a `gamma` (and optional `beta`) whose axes are the normalized dims.
    ///
    /// The names and extents are read from `gamma`, and `beta`'s names and
    /// shape are checked against them here.
    pub fn from_named<const N: usize>(
        gamma: NamedTensor<N>,
        beta: Option<NamedTensor<N>>,
        epsilon: f64,
    ) -> Self {
        assert!(
            N > 0,
            "LayerNorm needs at least one normalized dim; an empty gamma normalizes nothing",
        );
        let norm = gamma.axes().to_vec();
        assert_unique_axes(&norm, "LayerNorm", "normalized dims");
        let norm_names: Vec<&str> = norm.iter().map(|axis| axis.name.as_str()).collect();
        let sizes = gamma.shape().to_vec();
        if let Some(b) = &beta {
            let beta_names: Vec<&str> = b.names().iter().map(String::as_str).collect();
            assert_eq!(
                beta_names,
                norm_names,
                "LayerNorm<[{}]>: beta names {:?} differ from gamma names {:?}",
                norm_names.join(", "),
                beta_names,
                norm_names,
            );
            assert_eq!(
                b.shape().to_vec(),
                sizes,
                "LayerNorm<[{}]>: beta shape {:?} differs from gamma shape {:?}",
                norm_names.join(", "),
                b.shape().to_vec(),
                sizes,
            );
        }
        let len: usize = sizes.iter().product();
        let gamma: Tensor<1> = gamma.into_inner().reshape([len]);
        let beta = beta.map(|b| {
            let flat: Tensor<1> = b.into_inner().reshape([len]);
            Param::initialized(ParamId::new(), flat)
        });
        Self {
            gamma: Param::initialized(ParamId::new(), gamma),
            beta,
            epsilon,
            norm,
        }
    }

    /// The axes this layer normalizes over, in order, including their extents.
    pub fn norm_axes(&self) -> &[Axis] {
        &self.norm
    }

    /// The names of the axes this layer normalizes over, in order.
    pub fn norm_dims(&self) -> impl Iterator<Item = &str> + '_ {
        self.norm.iter().map(|axis| axis.name.as_str())
    }

    /// The numerical-stability constant added to the variance.
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Normalize over the stored dims, leaving the input's names and order
    /// unchanged.
    ///
    /// Every normalized dim must appear exactly once in the input, at the
    /// extent the layer was built for. The input's names must also be unique,
    /// because matching axes by name has no answer when a name occurs twice.
    pub fn forward<const D: usize>(&self, x: NamedTensor<D>) -> NamedTensor<D> {
        let what = format!(
            "LayerNorm<[{}]>",
            self.norm
                .iter()
                .map(|axis| axis.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let names = x.names().clone();
        assert_unique(&names, &what, "input dims");

        let sizes = x.shape().to_vec();
        let norm_axes: Vec<usize> = self
            .norm
            .iter()
            .map(|axis| {
                let i = unique_dim(&names, &axis.name, &what);
                assert_eq!(
                    sizes[i], axis.size,
                    "{what}: dim '{}' has size {}, but the layer was built for {}",
                    axis.name, sizes[i], axis.size,
                );
                i
            })
            .collect();

        // Move the normalized axes to the end in `norm` order, keeping the
        // other axes in their original order.
        let split = D - norm_axes.len();
        let target_axes: Vec<usize> = (0..D)
            .filter(|axis| !norm_axes.contains(axis))
            .chain(norm_axes.iter().copied())
            .collect();
        let moved_sizes: Vec<usize> = target_axes.iter().map(|&axis| sizes[axis]).collect();
        let outer: usize = moved_sizes[..split].iter().product();
        let len: usize = moved_sizes[split..].iter().product();

        let gamma_len = self.gamma.val().dims()[0];
        assert_eq!(
            gamma_len, len,
            "{what}: gamma has {gamma_len} entries but those dims of the input hold {len}",
        );
        if let Some(beta) = &self.beta {
            let beta_len = beta.val().dims()[0];
            assert_eq!(
                beta_len, len,
                "{what}: beta has {beta_len} entries but those dims of the input hold {len}",
            );
        }

        let moved = permute_by(x.into_inner(), &target_axes);
        let flat: Tensor<2> = moved.reshape([outer, len]);
        let y = burn::tensor::module::layer_norm(
            flat,
            self.gamma.val(),
            self.beta.as_ref().map(|b| b.val()),
            self.epsilon,
        );
        let y: Tensor<D> = y.reshape(std::array::from_fn(|i| moved_sizes[i]));

        let mut from_target = vec![0; D];
        for (position, &axis) in target_axes.iter().enumerate() {
            from_target[axis] = position;
        }
        NamedTensor::from_parts(names, permute_by(y, &from_target))
    }
}

/// The one axis called `dim`, with the layer name in the error.
fn unique_dim(names: &[String], dim: &str, what: &str) -> usize {
    let mut hits = names.iter().enumerate().filter(|(_, n)| n.as_str() == dim);
    let Some((axis, _)) = hits.next() else {
        panic!("{what}: dim '{dim}' is not present in {names:?}");
    };
    assert!(
        hits.next().is_none(),
        "{what}: dim '{dim}' appears more than once in {names:?}",
    );
    axis
}

/// Reject a list with a repeated name, since named axis selection is ambiguous.
fn assert_unique(names: &[String], what: &str, which: &str) {
    for (i, name) in names.iter().enumerate() {
        assert!(
            !names[..i].contains(name),
            "{what}: '{name}' appears twice in the {which} {names:?}",
        );
    }
}

/// Reject axes with a repeated name, since named axis selection is ambiguous.
fn assert_unique_axes(axes: &[Axis], what: &str, which: &str) {
    for (i, axis) in axes.iter().enumerate() {
        assert!(
            !axes[..i].iter().any(|previous| previous.name == axis.name),
            "{what}: '{}' appears twice in the {which} {:?}",
            axis.name,
            axes.iter()
                .map(|axis| axis.name.as_str())
                .collect::<Vec<_>>(),
        );
    }
}
