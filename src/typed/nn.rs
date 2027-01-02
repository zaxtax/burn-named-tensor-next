//! Named `Linear` and `LayerNorm`.
//!
//! Both layers are the stock burn modules with the axis they act on moved into
//! the type, so the constraints the operation is defined by become bounds:
//!
//! | Layer | Constraint | What it means |
//! |---|---|---|
//! | [`Linear<In, Out>`] | weight is `[In, Out]`, bias is `[Out]` | the parameter axes are named, and a transposed weight does not type-check |
//! | `Linear::forward` | `S: Contains<In>` | the input must carry the dim being projected |
//! | `Linear::forward` | result is `S` with `In` replaced by `Out` (`ReplaceFirst`) | every other dim passes through untouched, in place; the output list is computed, never written |
//! | [`LayerNorm<Norm>`] | gamma and beta live over exactly `Norm` | the learnable scale and shift have one element per normalized position, no more and no less |
//! | `LayerNorm::forward` | `Norm: Subset<S>` | the input must carry every dim normalized over |
//! | `LayerNorm::forward` | result is `S` | normalization renames nothing and drops nothing |
//!
//! The dims need not be the last axis of the input. `Linear` moves `In` to the
//! end, applies the weight, and moves `Out` back to the slot `In` occupied;
//! `LayerNorm` moves `Norm` to the end as one block, normalizes over it, and
//! moves it back. In both cases the operation is defined by the names, and a
//! tensor whose axis order differs needs no annotation or transpose at the call
//! site.
//!
//! Parameter storage stays positional, as everywhere else in burn: the layer's
//! type parameters are the claim that the stored axes mean `In`/`Out` (or
//! `Norm`). Sizes are still runtime values, so the extents are checked when the
//! layer runs; the names are a type fact.
//!
//! ```rust
//! use burn::tensor::{Shape, Tensor};
//! use named_tensor::typed::nn::{LayerNorm, Linear};
//! use named_tensor::typed::NamedTensor;
//! use named_tensor::{dim, dims};
//!
//! dim!(Batch, SeqLen, Hidden, FF);
//!
//! let dev = Default::default();
//!
//! // `Hidden -> FF`: the weight's axes are the two type parameters, in order.
//! let up = Linear::<Hidden, FF>::init(64, 256, true, &dev);
//!
//! let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
//!     NamedTensor::new(Tensor::ones(Shape::new([2usize, 10, 64]), &dev));
//!
//! // The input carries `Hidden`, so it can be projected; `SeqLen` is untouched
//! // and stays in place. The output list is computed by `ReplaceFirst`.
//! let y: NamedTensor<dims![Batch, SeqLen, FF], 3> = up.forward(x);
//!
//! // LayerNorm names the dims it normalizes, so it cannot silently run over
//! // `SeqLen` instead of `FF`.
//! let norm = LayerNorm::<dims![FF]>::init(&[256], 1e-5, true, &dev);
//! let z: NamedTensor<dims![Batch, SeqLen, FF], 3> = norm.forward(y);
//! ```
//!
//! A weight whose axes are the other way round is a compile error at the
//! constructor:
//!
//! ```compile_fail,E0308
//! use burn::tensor::{Shape, Tensor};
//! use named_tensor::typed::nn::Linear;
//! use named_tensor::typed::NamedTensor;
//! use named_tensor::{dim, dims};
//!
//! dim!(Hidden, FF);
//!
//! let dev = Default::default();
//! // `[Out, In]`, the layout HuggingFace stores; `Linear` wants `[In, Out]`.
//! let weight: NamedTensor<dims![FF, Hidden], 2> =
//!     NamedTensor::new(Tensor::ones(Shape::new([256usize, 64]), &dev));
//! let _ = Linear::<Hidden, FF>::from_named(weight, None);
//! ```
//!
//! A projection whose source dim the input does not carry is a compile error:
//!
//! ```compile_fail,E0277
//! use burn::tensor::{Shape, Tensor};
//! use named_tensor::typed::nn::Linear;
//! use named_tensor::typed::NamedTensor;
//! use named_tensor::{dim, dims};
//!
//! dim!(Batch, Hidden, FF);
//!
//! let dev = Default::default();
//! let up = Linear::<Hidden, FF>::init(64, 256, true, &dev);
//! let x: NamedTensor<dims![Batch], 1> =
//!     NamedTensor::new(Tensor::ones(Shape::new([2usize]), &dev));
//! // `Batch` is the only dim; there is no `Hidden` to project.
//! let _ = up.forward(x);
//! ```
//!
//! And so is a `LayerNorm` that names a dim the input does not have:
//!
//! ```compile_fail,E0277
//! use burn::tensor::{Shape, Tensor};
//! use named_tensor::typed::nn::LayerNorm;
//! use named_tensor::typed::NamedTensor;
//! use named_tensor::{dim, dims};
//!
//! dim!(Batch, Hidden);
//!
//! let dev = Default::default();
//! let norm = LayerNorm::<dims![Hidden]>::init(&[64], 1e-5, true, &dev);
//! let x: NamedTensor<dims![Batch], 1> =
//!     NamedTensor::new(Tensor::ones(Shape::new([2usize]), &dev));
//! let _ = norm.forward(x);
//! ```
//!
//! `LayerNorm` also normalizes over one or several dims, which burn's own
//! layer cannot express: `LayerNorm<dims![Head, HeadDim]>` normalizes over the
//! head and head-dim axes together, for example per token of a
//! `dims![Batch, SeqLen, Head, HeadDim]` tensor.

use burn::module::{Param, ParamId};
use burn::nn::Initializer;
use burn::prelude::*;
use std::marker::PhantomData;

use super::dims::*;
use super::tensor::NamedTensor;
use crate::dims;

/// `y = x W + b`, with `W: [In, Out]` and optional `b: [Out]`.
///
/// Storage is exactly burn's [`burn::nn::Linear`]: a `[d_input, d_output]`
/// weight and an optional `d_output` bias. The difference is that `In` and
/// `Out` name those axes, so [`forward`](Self::forward) is checked against them
/// and the output dim list is computed rather than annotated.
///
/// # Dims and sizes
///
/// `In`/`Out` are names, so they say which axis is which, not how wide it is.
/// The widths stay in [`Param`]s and are checked when the layer runs. The
/// constructor is where the names bind to the weight's axes:
/// [`from_named`](Self::from_named) takes the weight already named `[In, Out]`,
/// so a transposed `[Out, In]` weight is rejected by the type system, and
/// [`init`](Self::init) builds a weight of that shape.
#[derive(Module, Debug)]
pub struct Linear<In, Out> {
    /// `[d_input, d_output]`, i.e. the axes `In` and `Out` in that order.
    pub weight: Param<Tensor<2>>,
    /// `[d_output]`, i.e. the axis `Out`, when the layer has a bias.
    pub bias: Option<Param<Tensor<1>>>,
    #[module(skip)]
    dims: PhantomData<fn() -> (In, Out)>,
}

impl<In: DimName, Out: DimName> Linear<In, Out> {
    /// Initialize a `d_input -> d_output` layer with burn's usual weight and
    /// bias initialization.
    pub fn init(d_input: usize, d_output: usize, bias: bool, device: &Device) -> Self {
        let layer = burn::nn::LinearConfig::new(d_input, d_output)
            .with_bias(bias)
            .init(device);
        Self {
            weight: layer.weight,
            bias: layer.bias,
            dims: PhantomData,
        }
    }

    /// Wrap a weight named `[In, Out]` and a bias named `[Out]`.
    ///
    /// The names are the point: `weight` has to be `dims![In, Out]`, so a
    /// weight whose axes are the other way round does not compile. The bias's
    /// extent is checked against the weight's `Out` extent here.
    pub fn from_named(
        weight: NamedTensor<dims![In, Out], 2>,
        bias: Option<NamedTensor<dims![Out], 1>>,
    ) -> Self {
        let [_, d_out] = weight.sizes();
        if let Some(b) = &bias {
            let [bias_len] = b.sizes();
            assert_eq!(
                bias_len,
                d_out,
                "Linear<{} -> {}>: weight maps to {d_out} outputs but the bias has {bias_len} entries",
                In::NAME,
                Out::NAME,
            );
        }
        Self {
            weight: Param::initialized(ParamId::new(), weight.into_inner()),
            bias: bias.map(|b| Param::initialized(ParamId::new(), b.into_inner())),
            dims: PhantomData,
        }
    }

    /// The stored weight, named `[In, Out]`.
    pub fn named_weight(&self) -> NamedTensor<dims![In, Out], 2> {
        NamedTensor::new(self.weight.val())
    }

    /// The stored bias, named `[Out]`, if the layer has one.
    pub fn named_bias(&self) -> Option<NamedTensor<dims![Out], 1>> {
        self.bias.as_ref().map(|b| NamedTensor::new(b.val()))
    }

    /// Apply the layer along `In`, leaving every other dim where it is.
    ///
    /// The input must carry `In` (`Contains`), and the result's dim list is the
    /// input's with `In` replaced by `Out` (`ReplaceFirst`), so the only
    /// output annotation that type-checks is the one the operation implies.
    /// `In` may be any axis, not just the last; the layer moves it to the end,
    /// applies the weight, and moves it back.
    ///
    /// Because the result is a rename, a tensor that already carries `Out` on
    /// another axis is rejected: the projection would leave two axes with the
    /// same name, which nothing downstream could tell apart. A tensor that
    /// names `In` twice is rejected by `Contains`/`ReplaceFirst` themselves,
    /// since there is no telling which of the two axes is the feature axis.
    ///
    /// ```rust
    /// use burn::tensor::{Shape, Tensor};
    /// use named_tensor::typed::nn::Linear;
    /// use named_tensor::typed::NamedTensor;
    /// use named_tensor::{dim, dims};
    ///
    /// dim!(Batch, Hidden, FF);
    ///
    /// let dev = Default::default();
    /// let up = Linear::<Hidden, FF>::init(64, 256, true, &dev);
    /// let x: NamedTensor<dims![Batch, Hidden], 2> =
    ///     NamedTensor::new(Tensor::ones(Shape::new([2usize, 64]), &dev));
    /// let y: NamedTensor<dims![Batch, FF], 2> = up.forward(x);
    /// assert_eq!(y.shape().to_vec(), [2, 256]);
    /// ```
    pub fn forward<S, I, const D: usize>(
        &self,
        x: NamedTensor<S, D>,
    ) -> NamedTensor<<S as ReplaceFirst<In, Out, I>>::Output, D>
    where
        S: NameList + Rank + Contains<In, I> + ReplaceFirst<In, Out, I>,
        <S as ReplaceFirst<In, Out, I>>::Output: NameList + Rank,
    {
        let names = S::names();
        let axis = find_axis(&names, In::NAME);

        // The projection renames `In` to `Out`. If `Out` is already on some
        // other axis, the result would name two axes alike.
        if In::NAME != Out::NAME {
            assert!(
                !names
                    .iter()
                    .enumerate()
                    .any(|(i, &n)| i != axis && n == Out::NAME),
                "Linear<{} -> {}>: the input already carries '{}' on another axis ({names:?}); \
                 the projection would leave two axes with that name",
                In::NAME,
                Out::NAME,
                Out::NAME,
            );
        }

        let weight = self.weight.val();
        let [d_in, d_out] = weight.dims();
        let in_size = x.sizes()[axis];
        assert_eq!(
            in_size,
            d_in,
            "Linear<{} -> {}>: dim '{}' has size {in_size}, but the weight maps {d_in} inputs",
            In::NAME,
            Out::NAME,
            In::NAME,
        );
        if let Some(bias) = &self.bias {
            let bias = bias.val();
            let [bias_len] = bias.dims();
            assert_eq!(
                bias_len,
                d_out,
                "Linear<{} -> {}>: the weight maps to {d_out} outputs, but the bias has {bias_len} entries",
                In::NAME,
                Out::NAME,
            );
        }

        // `burn`'s linear reads the feature axis at the end, so put it there.
        let mut to_last: Vec<usize> = (0..D).filter(|&i| i != axis).collect();
        to_last.push(axis);
        let moved = permute_if_needed(x.into_inner(), &to_last);

        let out = burn::tensor::module::linear(moved, weight, self.bias.as_ref().map(|b| b.val()));

        // The feature axis is now last; move it back into the slot `In` had.
        let from_last: Vec<usize> = (0..D)
            .map(|i| match i.cmp(&axis) {
                std::cmp::Ordering::Less => i,
                std::cmp::Ordering::Equal => D - 1,
                std::cmp::Ordering::Greater => i - 1,
            })
            .collect();
        NamedTensor::new(permute_if_needed(out, &from_last))
    }
}

/// Layer normalization over the named dims `Norm`.
///
/// `y = (x - mean) / sqrt(var + eps) * gamma + beta`, where `mean` and `var`
/// are taken over every dim in `Norm` and `gamma`/`beta` live over exactly
/// those dims. The input's dim list is unchanged: normalization renames
/// nothing and drops nothing.
///
/// # Dims and sizes
///
/// `Norm` may name one axis (`LayerNorm<dims![Hidden]>`) or several
/// (`LayerNorm<dims![Head, HeadDim]>`), and they need not be the last axes.
/// `gamma` and `beta` are stored flat, one element per normalized position, in
/// `Norm`'s order; [`from_named`](Self::from_named) takes them already shaped
/// `Norm` and flattens them, so their axes are tied to the type.
#[derive(Module, Debug)]
pub struct LayerNorm<Norm> {
    /// The learnable scale, flat over `Norm` in order.
    pub gamma: Param<Tensor<1>>,
    /// The learnable shift, flat over `Norm` in order, when present.
    pub beta: Option<Param<Tensor<1>>>,
    epsilon: f64,
    #[module(skip)]
    norm: PhantomData<fn() -> Norm>,
}

impl<Norm: NameList + Rank> LayerNorm<Norm> {
    /// Initialize `gamma = 1` and `beta = 0` over dims whose extents are
    /// `sizes`, in `Norm`'s order.
    ///
    /// The extents are values, so their product is what gets stored; `sizes`
    /// must have one entry per dim in `Norm`.
    pub fn init(sizes: &[usize], epsilon: f64, bias: bool, device: &Device) -> Self {
        assert!(
            Norm::RANK > 0,
            "LayerNorm needs at least one normalized dim; an empty `Norm` list normalizes nothing",
        );
        assert_eq!(
            sizes.len(),
            Norm::RANK,
            "LayerNorm<[{}]>: {} normalized dims but {} sizes",
            Norm::names().join(", "),
            Norm::RANK,
            sizes.len(),
        );
        let len: usize = sizes.iter().product();
        let gamma = Initializer::Ones.init([len], device);
        let beta = bias.then(|| Initializer::Zeros.init([len], device));
        Self {
            gamma,
            beta,
            epsilon,
            norm: PhantomData,
        }
    }

    /// Wrap a `gamma` (and optional `beta`) named over `Norm`.
    ///
    /// The ranks, dim lists, and shapes must agree; `gamma`'s and `beta`'s
    /// names are the layer's `Norm`, so a scale over the wrong axis does not
    /// compile.
    pub fn from_named<const N: usize>(
        gamma: NamedTensor<Norm, N>,
        beta: Option<NamedTensor<Norm, N>>,
        epsilon: f64,
    ) -> Self {
        assert!(
            Norm::RANK > 0,
            "LayerNorm needs at least one normalized dim; an empty `Norm` list normalizes nothing",
        );
        let sizes = gamma.sizes();
        let len: usize = sizes.iter().product();
        if let Some(b) = &beta {
            assert_eq!(
                b.sizes(),
                sizes,
                "LayerNorm<[{}]>: beta shape {:?} differs from gamma shape {:?}",
                Norm::names().join(", "),
                b.sizes(),
                sizes,
            );
        }
        let gamma: Tensor<1> = gamma.into_inner().reshape([len]);
        let beta = beta.map(|b| {
            let flat: Tensor<1> = b.into_inner().reshape([len]);
            Param::initialized(ParamId::new(), flat)
        });
        Self {
            gamma: Param::initialized(ParamId::new(), gamma),
            beta,
            epsilon,
            norm: PhantomData,
        }
    }

    /// The numerical-stability constant added to the variance.
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Normalize over `Norm`, leaving the input's dim list (and order) unchanged.
    ///
    /// Every dim in `Norm` must be present (`Subset`), and the result is the
    /// input type itself. The normalized axes may be anywhere in the list and
    /// there may be more than one of them.
    ///
    /// The input's names must be unique, and so must `Norm`'s. Both the
    /// permutation and the flat `gamma` layout need one axis per name, so a
    /// repeated name is rejected when the layer runs.
    ///
    /// ```rust
    /// use burn::tensor::{Shape, Tensor};
    /// use named_tensor::typed::nn::LayerNorm;
    /// use named_tensor::typed::NamedTensor;
    /// use named_tensor::{dim, dims};
    ///
    /// dim!(Batch, Hidden);
    ///
    /// let dev = Default::default();
    /// let norm = LayerNorm::<dims![Hidden]>::init(&[64], 1e-5, true, &dev);
    /// let x: NamedTensor<dims![Batch, Hidden], 2> =
    ///     NamedTensor::new(Tensor::ones(Shape::new([2usize, 64]), &dev) * 3.0);
    /// let y: NamedTensor<dims![Batch, Hidden], 2> = norm.forward(x);
    /// assert_eq!(y.shape().to_vec(), [2, 64]);
    /// ```
    pub fn forward<S, I, const D: usize>(&self, x: NamedTensor<S, D>) -> NamedTensor<S, D>
    where
        Norm: Subset<S, I>,
        S: NameList + Rank,
    {
        let names = S::names();
        let norm = Norm::names();

        // Matching axes by name has no answer when a name occurs twice; both
        // the permutation and the gamma layout need exactly one axis per name.
        for (label, list) in [
            ("input", names.as_slice()),
            ("normalized dims", norm.as_slice()),
        ] {
            for (i, name) in list.iter().enumerate() {
                assert!(
                    !list[..i].contains(name),
                    "LayerNorm<[{}]>: '{name}' appears twice in the {label} {list:?}, \
                     so the axes to normalize over cannot be told apart",
                    norm.join(", "),
                );
            }
        }

        let sizes = x.sizes();
        let norm_sizes: Vec<usize> = norm.iter().map(|n| sizes[find_axis(&names, n)]).collect();
        let len: usize = norm_sizes.iter().product();
        let gamma_len = self.gamma.val().dims()[0];
        assert_eq!(
            gamma_len,
            len,
            "LayerNorm<[{}]>: gamma has {gamma_len} entries but those dims of the input hold {len}",
            norm.join(", "),
        );
        if let Some(beta) = &self.beta {
            let beta_len = beta.val().dims()[0];
            assert_eq!(
                beta_len,
                len,
                "LayerNorm<[{}]>: beta has {beta_len} entries but those dims of the input hold {len}",
                norm.join(", "),
            );
        }

        // Put the normalized axes last, as one contiguous block in `Norm`'s
        // order, so burn's last-axis layer_norm normalizes over their product.
        // `gamma` and `beta` are flat in that same order.
        let target: Vec<&'static str> = names
            .iter()
            .copied()
            .filter(|n| !norm.contains(n))
            .chain(norm.iter().copied())
            .collect();
        let moved = permute_if_needed(x.into_inner(), &build_perm(&names, &target));

        // burn's layer_norm is last-axis only, so flatten the trailing normalized
        // block into one axis and restore the rank afterwards.
        let outer: usize = names
            .iter()
            .enumerate()
            .filter(|(_, name)| !norm.contains(name))
            .map(|(axis, _)| sizes[axis])
            .product();
        let flat: Tensor<2> = moved.reshape([outer, len]);
        let y = burn::tensor::module::layer_norm(
            flat,
            self.gamma.val(),
            self.beta.as_ref().map(|b| b.val()),
            self.epsilon,
        );
        let moved_sizes: Vec<usize> = target.iter().map(|n| sizes[find_axis(&names, n)]).collect();
        let y: Tensor<D> = y.reshape(std::array::from_fn(|i| moved_sizes[i]));

        // Undo the permutation: the result's dim list is the input's, in order.
        let back = build_perm(&target, &names);
        NamedTensor::new(permute_if_needed(y, &back))
    }
}
