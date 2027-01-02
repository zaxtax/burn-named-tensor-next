use burn::prelude::*;
use burn::tensor::{Element, Shape, Slice, activation};
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::axis::Axis;
use super::ops::{align, axis_of, perm_of, permute_by, to_array, unique_axis};

pub struct NamedTensor<const D: usize> {
    pub inner: Tensor<D>,
    pub names: [String; D],
}

impl<const D: usize> NamedTensor<D> {
    pub fn new(names: [&str; D], inner: Tensor<D>) -> Self {
        Self {
            inner,
            names: names.map(String::from),
        }
    }
    pub fn from_parts(names: [String; D], inner: Tensor<D>) -> Self {
        Self { inner, names }
    }

    /// Build from raw data, mirroring [`Tensor::from_data`].
    pub fn from_data<T: Into<TensorData>>(names: [&str; D], data: T, device: &Device) -> Self {
        Self::new(names, Tensor::from_data(data, device))
    }

    /// Build from a flat `Vec` of elements and a shape.
    pub fn from_floats<E: Element>(
        names: [&str; D],
        data: Vec<E>,
        shape: impl Into<Shape>,
        device: &Device,
    ) -> Self {
        Self::new(
            names,
            Tensor::from_data(TensorData::new(data, shape), device),
        )
    }

    pub fn into_inner(self) -> Tensor<D> {
        self.inner
    }
    pub fn shape(&self) -> Shape {
        self.inner.shape()
    }
    pub fn names(&self) -> &[String; D] {
        &self.names
    }

    /// The axes as name and extent pairs, read from the current shape.
    ///
    /// The result is a view: it is rebuilt each call, so it cannot go stale
    /// when the tensor changes.
    pub fn axes(&self) -> [Axis; D] {
        let shape = self.shape().to_vec();
        std::array::from_fn(|i| Axis::new(self.names[i].clone(), shape[i]))
    }

    /// Mean-reduce over the given dims.
    pub fn mean_dims<C: super::ops::IntoContract, const D_OUT: usize>(
        self,
        dims: C,
    ) -> NamedTensor<D_OUT> {
        let contract = dims.into_contract();
        assert_eq!(
            D_OUT + contract.len(),
            D,
            "mean_dims: D_OUT ({D_OUT}) must equal D ({D}) minus contracted dims ({})",
            contract.len()
        );
        let mut inner = self.inner;
        for d in &contract {
            let axis = axis_of(&self.names, d);
            inner = inner.mean_dim(axis);
        }
        let out_names: Vec<String> = self
            .names
            .iter()
            .filter(|n| !contract.contains(n))
            .cloned()
            .collect();
        let shape = inner.shape().to_vec();
        let kept: Vec<usize> = self
            .names
            .iter()
            .enumerate()
            .filter(|(_, n)| !contract.contains(n))
            .map(|(i, _)| shape[i])
            .collect();
        let out_shape: [usize; D_OUT] = std::array::from_fn(|i| kept[i]);
        let prod: usize = out_shape.iter().product::<usize>().max(1);
        let flat: Tensor<1> = inner.reshape([prod]);
        let result: Tensor<D_OUT> = flat.reshape(out_shape);
        NamedTensor::from_parts(to_array(out_names), result)
    }

    /// Sum over every dim, giving a rank-0 tensor.
    pub fn sum(self) -> NamedTensor<0> {
        super::ops::sum(self)
    }

    /// Mean over every dim, giving a rank-0 tensor.
    pub fn mean(self) -> NamedTensor<0> {
        super::ops::mean(self)
    }

    /// Max over every dim, giving a rank-0 tensor.
    pub fn max(self) -> NamedTensor<0> {
        super::ops::max(self)
    }

    /// Min over every dim, giving a rank-0 tensor.
    pub fn min(self) -> NamedTensor<0> {
        super::ops::min(self)
    }

    /// Product over every dim, giving a rank-0 tensor.
    pub fn prod(self) -> NamedTensor<0> {
        super::ops::prod(self)
    }

    /// Returns a view restricted to the extents of a named slice spec built
    /// with [`s!`](crate::s): dims in any order, unmentioned dims kept whole.
    /// Both string-keyed (`s!["M" => 0..2]`) and typed (`s![M => 0..2]`)
    /// specs work; panics if a spec dim is not present.
    pub fn slice<Spec: crate::slice::UntypedSliceSpec>(self, spec: Spec) -> Self {
        let mut slices = vec![Slice::full(); D];
        spec.write(&self.names, &mut slices);
        Self::from_parts(self.names, self.inner.slice(&slices))
    }

    /// Slice along the single dim `dim`, keeping rank. Accepts anything
    /// convertible to a [`Slice`], including `s![0..24;2]` for stepped
    /// extents.
    pub fn slice_by<Sl: Into<Slice>>(self, dim: &str, slice: Sl) -> Self {
        let axis = axis_of(&self.names, dim);
        Self::from_parts(self.names, self.inner.slice_dim(axis, slice))
    }

    /// Assigns `values` to the region selected by a named slice spec and
    /// returns the updated tensor. `values` is aligned by dim name first, so
    /// its axes may be in a different order.
    pub fn slice_assign<Spec: crate::slice::UntypedSliceSpec>(
        self,
        spec: Spec,
        values: NamedTensor<D>,
    ) -> Self {
        let mut slices = vec![Slice::full(); D];
        spec.write(&self.names, &mut slices);
        let v = permute_by(values.inner, &perm_of(&values.names, &self.names));
        Self::from_parts(self.names, self.inner.slice_assign(&slices, v))
    }

    /// Fills the region selected by a named slice spec with `value` and
    /// returns the updated tensor.
    pub fn slice_fill<Spec, E>(self, spec: Spec, value: E) -> Self
    where
        Spec: crate::slice::UntypedSliceSpec,
        E: burn::tensor::Element,
    {
        let mut slices = vec![Slice::full(); D];
        spec.write(&self.names, &mut slices);
        Self::from_parts(self.names, self.inner.slice_fill(&slices, value))
    }

    /// Selects a single index along `dim`, removing that dim from the result
    /// (xarray's `isel` semantics for integer indexers). Negative indices
    /// count from the end.
    pub fn isel_by<const D_OUT: usize>(self, dim: &str, index: isize) -> NamedTensor<D_OUT> {
        assert_eq!(D_OUT + 1, D, "isel_by: D_OUT must equal D-1");
        let axis = axis_of(&self.names, dim);
        let sliced = self.inner.slice_dim(axis, index);
        let shape = sliced.shape().to_vec();
        let sizes: [usize; D_OUT] =
            std::array::from_fn(|i| shape[if i < axis { i } else { i + 1 }]);
        let mut names = self.names.to_vec();
        names.remove(axis);
        NamedTensor::from_parts(to_array(names), sliced.reshape::<D_OUT, _>(sizes))
    }

    /// Removes `dim` from the tensor. Panics if it is missing or its size is
    /// not 1; use [`isel_by`](Self::isel_by) to pick an index along a larger
    /// dim.
    pub fn squeeze_dim<const D_OUT: usize>(self, dim: &str) -> NamedTensor<D_OUT> {
        assert_eq!(D_OUT + 1, D, "squeeze_dim: D_OUT must equal D-1");
        let axis = axis_of(&self.names, dim);
        let mut names = self.names.to_vec();
        names.remove(axis);
        let shape = self.inner.shape().to_vec();
        assert_eq!(
            shape[axis], 1,
            "squeeze_dim: cannot squeeze dim '{dim}' of shape {shape:?}: size is {}, not 1",
            shape[axis],
        );
        // Reshape rather than call burn's `squeeze_dim`, which refuses rank 0.
        let sizes: [usize; D_OUT] =
            std::array::from_fn(|i| shape[if i < axis { i } else { i + 1 }]);
        NamedTensor::from_parts(to_array(names), self.inner.reshape::<D_OUT, _>(sizes))
    }

    /// Replaces `dim` with the dims `new` and their sizes, in that order, which the
    /// typed side spells `split_dims!` and checks against a bound. The sizes must
    /// multiply to `dim`'s size.
    pub fn split_dims<const D_OUT: usize, const N: usize>(
        self,
        dim: &str,
        new: [(&str, usize); N],
    ) -> NamedTensor<D_OUT> {
        assert_eq!(
            D_OUT + 1,
            D + N,
            "split_dims: D_OUT must equal D-1+N ({D_OUT} vs {D} - 1 + {N})"
        );
        let axis = unique_axis(&self.names, dim);
        let sizes = self.inner.shape().to_vec();
        let product: usize = new.iter().map(|(_, size)| *size).product();
        assert_eq!(
            sizes[axis],
            product,
            "named-tensor: split of '{dim}' expects {} but that dim is {}",
            new.iter()
                .map(|(_, size)| size.to_string())
                .collect::<Vec<_>>()
                .join(" × "),
            sizes[axis],
        );
        let mut shape = sizes;
        shape.splice(axis..=axis, new.iter().map(|(_, size)| *size));
        let mut names = self.names.to_vec();
        names.splice(axis..=axis, new.iter().map(|(name, _)| (*name).to_string()));
        NamedTensor::from_parts(
            to_array(names),
            self.inner.reshape::<D_OUT, _>(to_array(shape)),
        )
    }

    /// Replaces the adjacent dims `run` with one dim named `dim`, of their
    /// product. Panics if the run is not adjacent and in the order written.
    pub fn merge_dims<const D_OUT: usize, const N: usize>(
        self,
        run: [&str; N],
        dim: &str,
    ) -> NamedTensor<D_OUT> {
        assert_eq!(
            D_OUT + N,
            D + 1,
            "merge_dims: D_OUT must equal D+1-N ({D_OUT} vs {D} + 1 - {N})"
        );
        assert!(N > 0, "named-tensor: merge needs at least one dim");
        let sizes = self.inner.shape().to_vec();
        let axis = self
            .names
            .windows(N)
            .position(|w| w.iter().map(String::as_str).eq(run.iter().copied()))
            .unwrap_or_else(|| {
                panic!(
                    "named-tensor: dims {run:?} are not adjacent in order in {:?}",
                    self.names
                )
            });
        let merged: usize = sizes[axis..axis + N].iter().product();
        let mut shape = sizes;
        shape.splice(axis..axis + N, [merged]);
        let mut names = self.names.to_vec();
        names.splice(axis..axis + N, [dim.to_string()]);
        NamedTensor::from_parts(
            to_array(names),
            self.inner.reshape::<D_OUT, _>(to_array(shape)),
        )
    }

    /// Removes every dim of size 1, like burn's `squeeze`. Panics if the
    /// number of remaining dims doesn't match `D_OUT`.
    ///
    /// `D_OUT = 0` is allowed: every dim was size 1, so the result is a rank-0
    /// tensor holding exactly one element.
    pub fn squeeze<const D_OUT: usize>(self) -> NamedTensor<D_OUT> {
        let shape = self.inner.shape().to_vec();
        let kept: Vec<usize> = (0..D).filter(|&axis| shape[axis] != 1).collect();
        assert_eq!(
            kept.len(),
            D_OUT,
            "squeeze: {} dims of size > 1 in {:?}, expected D_OUT={D_OUT}",
            kept.len(),
            self.names,
        );
        let names: Vec<String> = kept.iter().map(|&axis| self.names[axis].clone()).collect();
        let sizes: [usize; D_OUT] = std::array::from_fn(|i| shape[kept[i]]);
        // Reshape rather than call burn's `squeeze`, which refuses to reach rank 0.
        NamedTensor::from_parts(to_array(names), self.inner.reshape::<D_OUT, _>(sizes))
    }

    /// Align to the target dim list `target`, permuting axes and adding size-1
    /// dims for any target dim not present in `self`. Every dim of `self` must
    /// appear in `target`; `target` may contain extra dims.
    ///
    /// Fails if a dim of `self` is missing from `target`.
    pub fn try_align_to<const D_OUT: usize>(
        self,
        target: [&str; D_OUT],
    ) -> Result<NamedTensor<D_OUT>, crate::DimMismatch> {
        super::ops::try_align_to::<D, D_OUT>(self, target)
    }

    /// [`Self::try_align_to`], panicking if a dim of `self` is missing from
    /// `target`.
    pub fn align_to<const D_OUT: usize>(self, target: [&str; D_OUT]) -> NamedTensor<D_OUT> {
        super::ops::align_to::<D, D_OUT>(self, target)
    }

    /// Align to the dim list of `other`, permuting axes and adding size-1 dims
    /// for any of `other`'s dims not present in `self`. `other` is borrowed only
    /// for its names.
    ///
    /// Fails if a dim of `self` is missing from `other`.
    pub fn try_align_as<const DR: usize>(
        self,
        other: &NamedTensor<DR>,
    ) -> Result<NamedTensor<DR>, crate::DimMismatch> {
        super::ops::try_align_as::<D, DR>(self, other)
    }

    /// [`Self::try_align_as`], panicking if a dim of `self` is missing from
    /// `other`.
    pub fn align_as<const DR: usize>(self, other: &NamedTensor<DR>) -> NamedTensor<DR> {
        super::ops::align_as::<D, DR>(self, other)
    }

    /// Convert to a typed [`crate::typed::NamedTensor`], permuting axes to match
    /// the target dim order.
    ///
    /// Fails unless the two name sets are equal.
    pub fn try_to_named<S: crate::typed::NameList + crate::typed::Rank>(
        self,
    ) -> Result<crate::typed::NamedTensor<S, D>, crate::DimMismatch> {
        let from: Vec<String> = self.names.to_vec();
        let to: Vec<String> = S::names().iter().map(|s| s.to_string()).collect();
        let mismatch = super::ops::name_mismatch(&from, &to);
        if !mismatch.extra.is_empty() || !mismatch.missing.is_empty() {
            return Err(mismatch);
        }
        let inner = permute_by(self.inner, &perm_of(&from, &to));
        Ok(crate::typed::NamedTensor::new(inner))
    }

    /// [`Self::try_to_named`], panicking unless the two name sets are equal.
    pub fn to_named<S: crate::typed::NameList + crate::typed::Rank>(
        self,
    ) -> crate::typed::NamedTensor<S, D> {
        self.try_to_named()
            .unwrap_or_else(|e| panic!("to_named: {e}"))
    }

    /// Element-wise rectified linear unit: `max(0, x)`.
    pub fn relu(self) -> Self {
        Self::from_parts(self.names, activation::relu(self.inner))
    }
    /// Element-wise Gaussian Error Linear Unit.
    pub fn gelu(self) -> Self {
        Self::from_parts(self.names, activation::gelu(self.inner))
    }
    /// Element-wise sigmoid: `1 / (1 + exp(-x))`.
    pub fn sigmoid(self) -> Self {
        Self::from_parts(self.names, activation::sigmoid(self.inner))
    }
    /// Element-wise SiLU / swish: `x * sigmoid(x)`.
    pub fn silu(self) -> Self {
        Self::from_parts(self.names, activation::silu(self.inner))
    }
    /// Softmax along the named dim `dim`.
    pub fn softmax(self, dim: &str) -> Self {
        let axis = axis_of(&self.names, dim);
        Self::from_parts(self.names, activation::softmax(self.inner, axis))
    }
    /// Log-softmax along the named dim `dim`.
    pub fn log_softmax(self, dim: &str) -> Self {
        let axis = axis_of(&self.names, dim);
        Self::from_parts(self.names, activation::log_softmax(self.inner, axis))
    }

    /// Element-wise exponential: `e^x`.
    pub fn exp(self) -> Self {
        Self::from_parts(self.names, self.inner.exp())
    }
    /// Element-wise natural logarithm: `ln(x)`.
    pub fn log(self) -> Self {
        Self::from_parts(self.names, self.inner.log())
    }
    /// Element-wise `ln(x + 1)`.
    pub fn log1p(self) -> Self {
        Self::from_parts(self.names, self.inner.log1p())
    }
    /// Element-wise square root.
    pub fn sqrt(self) -> Self {
        Self::from_parts(self.names, self.inner.sqrt())
    }
    /// Element-wise square: `x * x`.
    pub fn square(self) -> Self {
        Self::from_parts(self.names, self.inner.square())
    }
    /// Element-wise reciprocal: `1 / x`.
    pub fn recip(self) -> Self {
        Self::from_parts(self.names, self.inner.recip())
    }

    /// Element-wise absolute value.
    pub fn abs(self) -> Self {
        Self::from_parts(self.names, self.inner.abs())
    }
    /// Element-wise negation: `-x`.
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        <Self as Neg>::neg(self)
    }
    /// Element-wise sign: `1`, `0`, or `-1`.
    pub fn sign(self) -> Self {
        Self::from_parts(self.names, self.inner.sign())
    }

    /// Element-wise sine.
    pub fn sin(self) -> Self {
        Self::from_parts(self.names, self.inner.sin())
    }
    /// Element-wise cosine.
    pub fn cos(self) -> Self {
        Self::from_parts(self.names, self.inner.cos())
    }
    /// Element-wise tangent.
    pub fn tan(self) -> Self {
        Self::from_parts(self.names, self.inner.tan())
    }
    /// Element-wise hyperbolic sine.
    pub fn sinh(self) -> Self {
        Self::from_parts(self.names, self.inner.sinh())
    }
    /// Element-wise hyperbolic cosine.
    pub fn cosh(self) -> Self {
        Self::from_parts(self.names, self.inner.cosh())
    }
    /// Element-wise hyperbolic tangent.
    pub fn tanh(self) -> Self {
        Self::from_parts(self.names, self.inner.tanh())
    }

    /// Element-wise error function.
    pub fn erf(self) -> Self {
        Self::from_parts(self.names, self.inner.erf())
    }
    /// Element-wise round to nearest (half-to-even).
    pub fn round(self) -> Self {
        Self::from_parts(self.names, self.inner.round())
    }
    /// Element-wise floor.
    pub fn floor(self) -> Self {
        Self::from_parts(self.names, self.inner.floor())
    }
    /// Element-wise ceil.
    pub fn ceil(self) -> Self {
        Self::from_parts(self.names, self.inner.ceil())
    }

    /// Clamp all elements to `[min, max]`.
    pub fn clamp<E: burn::tensor::ElementConversion>(self, min: E, max: E) -> Self {
        Self::from_parts(self.names, self.inner.clamp(min, max))
    }
    /// Clamp all elements to `[min, +∞)`.
    pub fn clamp_min<E: burn::tensor::ElementConversion>(self, min: E) -> Self {
        Self::from_parts(self.names, self.inner.clamp_min(min))
    }
    /// Clamp all elements to `(-∞, max]`.
    pub fn clamp_max<E: burn::tensor::ElementConversion>(self, max: E) -> Self {
        Self::from_parts(self.names, self.inner.clamp_max(max))
    }

    /// Reverse along the named dim `dim`.
    pub fn flip(self, dim: &str) -> Self {
        let axis = axis_of(&self.names, dim);
        Self::from_parts(self.names, self.inner.flip([axis as isize]))
    }

    /// Cumulative sum over `dims`, keeping rank and dim list. Accepts a single
    /// dim (`"N"`) or a list (`["M", "N"]`) via [`IntoContract`]: over
    /// multiple dims this is the N-dimensional prefix sum (the "corner" sum,
    /// order-independent because cumsum is linear), mirroring xarray's
    /// `cumsum(dim=[...])`.
    ///
    /// [`IntoContract`]: super::ops::IntoContract
    pub fn cumsum<C: super::ops::IntoContract>(self, dims: C) -> Self {
        let mut inner = self.inner;
        for d in dims.into_contract() {
            let axis = axis_of(&self.names, &d);
            inner = inner.cumsum(axis);
        }
        Self::from_parts(self.names, inner)
    }
}

impl<const D: usize> Clone for NamedTensor<D> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            names: self.names.clone(),
        }
    }
}
impl<const D: usize> std::fmt::Debug for NamedTensor<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamedTensor")
            .field("names", &self.names)
            .field("inner", &self.inner)
            .finish()
    }
}

impl<const D: usize> std::fmt::Display for NamedTensor<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if D == 0 {
            // burn's rank-0 formatting computes `dims.len() - 1` and underflows.
            let one = self.inner.clone().reshape::<1, _>([1]);
            return write!(f, "{:?} {}", self.names, one);
        }
        write!(f, "{:?} {}", self.names, self.inner)
    }
}

/// A scalar-*shaped* tensor: one element, no dims. Not a number, since the element
/// type stays runtime. Get one by squeezing or reducing every dim, then read it.
pub type ScalarTensor = NamedTensor<0>;

impl NamedTensor<0> {
    /// The single element. Shape `[]` means exactly one, so this cannot fail.
    pub fn into_scalar<E: Element>(self) -> E {
        self.inner.into_scalar::<E>()
    }
}

// Operators use lhs as the output type, so a rhs-only dim is rejected rather
// than silently dropped. For union broadcasting use the free `add`/`sub`/`mul`/`div`.
macro_rules! impl_op {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<const DL: usize, const DR: usize> $trait<NamedTensor<DR>>
            for NamedTensor<DL>
        {
            type Output = NamedTensor<DL>;

            #[track_caller]
            fn $method(self, rhs: NamedTensor<DR>) -> Self::Output {
                let extra: Vec<&str> = rhs
                    .names
                    .iter()
                    .filter(|n| !self.names.contains(n))
                    .map(String::as_str)
                    .collect();
                if !extra.is_empty() {
                    let union: Vec<&str> = self
                        .names
                        .iter()
                        .map(String::as_str)
                        .chain(extra.iter().copied())
                        .collect();
                    panic!(
                        concat!(
                            "operator `",
                            stringify!($op),
                            "`: rhs dims {:?} are not present in lhs dims {:?}. ",
                            "The smallest output both operands align to is ",
                            "`dims![{}]`; the free `",
                            stringify!($method),
                            "` broadcasts to that list."
                        ),
                        extra,
                        self.names,
                        union.join(", "),
                    );
                }

                let r = align::<DR, DL>(rhs.inner, &rhs.names, &self.names);

                let lhs_shape = self.inner.shape();
                let rhs_shape = r.shape();
                for axis in 0..DL {
                    let (l, r_size) = (lhs_shape[axis], rhs_shape[axis]);
                    assert!(
                        l == r_size || l == 1 || r_size == 1,
                        concat!(
                            "operator `",
                            stringify!($op),
                            "`: dim `{}` has incompatible sizes (lhs {}, rhs {}) and ",
                            "cannot broadcast: sizes must be equal, or one of them 1. ",
                            "Lhs dims {:?}, rhs dims {:?}."
                        ),
                        self.names[axis],
                        l,
                        r_size,
                        self.names,
                        rhs.names,
                    );
                }

                NamedTensor::from_parts(self.names, self.inner $op r)
            }
        }
    };
}

impl_op!(Add, add, +);
impl_op!(Sub, sub, -);
impl_op!(Mul, mul, *);
impl_op!(Div, div, /);

// Scalar operands, as in the typed module: a scalar has no dims, so there is
// nothing to align and nothing to check, and the names pass through untouched.
macro_rules! impl_scalar_op {
    ($trait:ident, $method:ident, $burn:ident) => {
        impl<const D: usize, E: burn::tensor::ElementConversion> $trait<E> for NamedTensor<D> {
            type Output = Self;

            fn $method(self, rhs: E) -> Self::Output {
                NamedTensor {
                    inner: self.inner.$burn(rhs),
                    names: self.names,
                }
            }
        }
    };
}

impl_scalar_op!(Add, add, add_scalar);
impl_scalar_op!(Sub, sub, sub_scalar);
impl_scalar_op!(Mul, mul, mul_scalar);
impl_scalar_op!(Div, div, div_scalar);

impl<const D: usize> Neg for NamedTensor<D> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        NamedTensor::from_parts(self.names, self.inner.neg())
    }
}
