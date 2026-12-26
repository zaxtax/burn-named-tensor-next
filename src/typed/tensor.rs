use burn::prelude::*;
use burn::tensor::kind::Basic;
use burn::tensor::{DType, Element, Slice, activation};
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::dims::*;
use super::ops::NamedOut;

pub struct NamedTensor<S, const D: usize, K = Float>
where
    K: Basic,
{
    pub inner: Tensor<D, K>,
    pub names: Vec<&'static str>,
    _s: PhantomData<fn() -> S>,
}

// Inherent and compile-time checked; these shadow `std::ops::Add::add`, so
// `x.add(y)` is the checked path and `x + y` is the operator path below. The
// subset witness `Idx` has to be a method generic: as an impl parameter it
// would be unconstrained (E0207), which is why `+` validates at runtime.
macro_rules! def_checked_binop {
    ($name:ident, $verb:expr, $op:tt) => {
        #[doc = concat!("Element-wise ", $verb, " with `self`'s dim list as the output.")]
        ///
        /// Every dim of `rhs` must also appear in `self`, checked at compile
        /// time; extra dims in `rhs` are a type error. Output order follows
        /// `self`, and `rhs` is permuted and padded to match. For an output
        /// holding dims from both sides, use the free function of the same name.
        // Shadowing `Add::add` is deliberate: this is the checked variant.
        #[allow(clippy::should_implement_trait)]
        pub fn $name<Rhs, Idx, const DR: usize>(self, rhs: NamedTensor<Rhs, DR>) -> Self
        where
            Rhs: Subset<S, Idx> + NameList + Rank,
            S: NameList + Rank,
        {
            let r = super::ops::align_to::<S, Rhs, Idx, DR, D>(rhs);
            NamedTensor::new(self.inner $op r.inner)
        }
    };
}

impl<S: NameList + Rank, const D: usize, K: Basic> NamedTensor<S, D, K> {
    pub fn new(t: Tensor<D, K>) -> Self {
        assert!(
            D == S::RANK,
            "named-tensor: declared rank {D} but dim list `[{}]` has {} dims",
            S::names().join(", "),
            S::RANK,
        );
        Self {
            inner: t,
            names: S::names(),
            _s: PhantomData,
        }
    }

    /// Build from `inner`, asserting that `names` is exactly the list `S` declares.
    ///
    /// The dim-shape macros compute the output list at runtime from the input's
    /// names, so the annotation is what has to agree with them.
    pub(crate) fn checked(inner: Tensor<D, K>, names: Vec<&'static str>) -> Self {
        assert_eq!(
            names.len(),
            S::RANK,
            "named-tensor: computed {} dims but dim list `[{}]` has {}",
            names.len(),
            S::names().join(", "),
            S::RANK,
        );
        assert_eq!(
            names,
            S::names(),
            "named-tensor: computed dim list `[{}]` is not the annotated one",
            names.join(", "),
        );
        Self {
            inner,
            names: S::names(),
            _s: PhantomData,
        }
    }

    /// Build from raw data, mirroring [`Tensor::from_data`]. Dim names come
    /// from the type `S`.
    pub fn from_data<T: Into<TensorData>>(data: T, device: &Device) -> Self {
        Self::new(Tensor::from_data(data, device))
    }

    pub fn into_inner(self) -> Tensor<D, K> {
        self.inner
    }

    /// Run `f` on the numbers and keep every dim name: the seam for a stock burn
    /// module or any shape-preserving edit. `f` may return a different kind, since
    /// converting numbers does not move an axis, but not a different rank.
    ///
    /// The caller claims that `f` returns a tensor with the same axes, in the same
    /// order, because names are exactly what the closure cannot see. Anything that
    /// moves, adds or drops an axis belongs in the named operations
    /// ([`rename`](Self::rename), [`align_to`](Self::align_to),
    /// [`permute`](super::ops::permute)), or at the seam, via [`NamedTensor::new`].
    ///
    /// ```ignore
    /// fn layer_norm(x: Stream, ln: &LayerNorm) -> Stream {
    ///     x.map_inner(|t| ln.forward(t))
    /// }
    /// ```
    pub fn map_inner<F, K2: Basic>(self, f: F) -> NamedTensor<S, D, K2>
    where
        F: FnOnce(Tensor<D, K>) -> Tensor<D, K2>,
    {
        NamedTensor::new(f(self.inner))
    }

    /// Axis lengths in order, the named counterpart of `shape().to_vec()`.
    pub fn sizes(&self) -> [usize; D] {
        self.inner.dims()
    }
    /// Copy the values to the host, as burn's own data type.
    pub fn to_data(&self) -> TensorData {
        self.inner.to_data()
    }
    /// Consume the tensor and hand over burn's own data type.
    pub fn into_data(self) -> TensorData {
        self.inner.into_data()
    }
    /// Read the elements out as a flat `Vec`, row-major.
    ///
    /// Panics if the stored dtype is not `E`; the message names the dims, so a
    /// wrong read says which tensor it was.
    pub fn to_vec<E: Element>(&self) -> Vec<E> {
        let data = self.inner.to_data();
        let dtype = data.dtype();
        data.try_to_vec::<E>().unwrap_or_else(|err| {
            panic!(
                "named-tensor: cannot read {} as {dtype:?}: {err}",
                self.dims_str()
            )
        })
    }
    pub fn shape(&self) -> burn::tensor::Shape {
        self.inner.shape()
    }
    pub fn dim_names(&self) -> &[&'static str] {
        &self.names
    }
    pub fn dims_str(&self) -> String {
        format!("({})", self.names.join(","))
    }
}

/// Everything that adds, multiplies or reduces, on the default `Float` kind.
///
/// Burn would allow most of it on `Int` too (its sums, slices and shapes are
/// kind-agnostic), but only the activations and transcendentals are genuinely
/// float-only. Splitting this block by kind is separate work; until then the
/// arithmetic is what `NamedTensor<S, D>` without a kind means.
impl<S: NameList + Rank, const D: usize> NamedTensor<S, D> {
    /// Build from a flat `Vec` of elements and a shape.
    pub fn from_floats<E: Element>(data: Vec<E>, shape: impl Into<Shape>, device: &Device) -> Self {
        Self::new(Tensor::from_data(TensorData::new(data, shape), device))
    }

    /// Reduce over named dims `Ks`, keeping the rest in order. `Out` is computed
    /// by `RemoveAll`, so the caller names only the dims that go:
    /// `x.sum_dims::<dims![SeqLen], _, _>()`. `D_OUT` is the rank left.
    pub fn sum_dims<Ks, Idx, const D_OUT: usize>(
        self,
    ) -> <<S as RemoveAll<Ks, Idx>>::Output as NamedOut<D_OUT>>::Out
    where
        Ks: NameList,
        S: RemoveAll<Ks, Idx>,
        <S as RemoveAll<Ks, Idx>>::Output: NamedOut<D_OUT>,
    {
        super::ops::sum_dims::<Ks, _, S, Idx, D, D_OUT>(self)
    }

    /// Mean over named dims `Ks`, keeping the rest in order.
    pub fn mean_dims<Ks, Idx, const D_OUT: usize>(
        self,
    ) -> <<S as RemoveAll<Ks, Idx>>::Output as NamedOut<D_OUT>>::Out
    where
        Ks: NameList,
        S: RemoveAll<Ks, Idx>,
        <S as RemoveAll<Ks, Idx>>::Output: NamedOut<D_OUT>,
    {
        super::ops::mean_dims::<Ks, _, S, Idx, D, D_OUT>(self)
    }

    /// Max over named dims `Ks`, keeping the rest in order.
    pub fn max_dims<Ks, Idx, const D_OUT: usize>(
        self,
    ) -> <<S as RemoveAll<Ks, Idx>>::Output as NamedOut<D_OUT>>::Out
    where
        Ks: NameList,
        S: RemoveAll<Ks, Idx>,
        <S as RemoveAll<Ks, Idx>>::Output: NamedOut<D_OUT>,
    {
        super::ops::max_dims::<Ks, _, S, Idx, D, D_OUT>(self)
    }

    /// Min over named dims `Ks`, keeping the rest in order.
    pub fn min_dims<Ks, Idx, const D_OUT: usize>(
        self,
    ) -> <<S as RemoveAll<Ks, Idx>>::Output as NamedOut<D_OUT>>::Out
    where
        Ks: NameList,
        S: RemoveAll<Ks, Idx>,
        <S as RemoveAll<Ks, Idx>>::Output: NamedOut<D_OUT>,
    {
        super::ops::min_dims::<Ks, _, S, Idx, D, D_OUT>(self)
    }

    /// Product over named dims `Ks`, keeping the rest in order.
    pub fn prod_dims<Ks, Idx, const D_OUT: usize>(
        self,
    ) -> <<S as RemoveAll<Ks, Idx>>::Output as NamedOut<D_OUT>>::Out
    where
        Ks: NameList,
        S: RemoveAll<Ks, Idx>,
        <S as RemoveAll<Ks, Idx>>::Output: NamedOut<D_OUT>,
    {
        super::ops::prod_dims::<Ks, _, S, Idx, D, D_OUT>(self)
    }

    /// Reduce over every dim, giving a [`ScalarTensor`].
    pub fn sum<Idx>(self) -> ScalarTensor
    where
        S: RemoveAll<S, Idx, Output = DNil>,
    {
        super::ops::sum::<S, Idx, D>(self)
    }

    /// Reduce over every dim, giving a [`ScalarTensor`].
    pub fn mean<Idx>(self) -> ScalarTensor
    where
        S: RemoveAll<S, Idx, Output = DNil>,
    {
        super::ops::mean::<S, Idx, D>(self)
    }

    /// Reduce over every dim, giving a [`ScalarTensor`].
    pub fn max<Idx>(self) -> ScalarTensor
    where
        S: RemoveAll<S, Idx, Output = DNil>,
    {
        super::ops::max::<S, Idx, D>(self)
    }

    /// Reduce over every dim, giving a [`ScalarTensor`].
    pub fn min<Idx>(self) -> ScalarTensor
    where
        S: RemoveAll<S, Idx, Output = DNil>,
    {
        super::ops::min::<S, Idx, D>(self)
    }

    /// Reduce over every dim, giving a [`ScalarTensor`].
    pub fn prod<Idx>(self) -> ScalarTensor
    where
        S: RemoveAll<S, Idx, Output = DNil>,
    {
        super::ops::prod::<S, Idx, D>(self)
    }

    /// Drop to an untyped [`crate::untyped::NamedTensor`] for runtime-checked operations.
    pub fn untyped(self) -> crate::untyped::NamedTensor<D> {
        let names: [String; D] = std::array::from_fn(|i| self.names[i].to_string());
        crate::untyped::NamedTensor::from_parts(names, self.inner)
    }

    /// Returns a view restricted to the extents of a named slice spec built
    /// with [`s!`](crate::s): dims in any order, unmentioned dims kept whole.
    /// Rank and dim names are unchanged; every dim in the spec is checked at
    /// compile time.
    pub fn slice<Spec, Idx>(self, spec: Spec) -> Self
    where
        Spec: crate::slice::SliceSpec<S, Idx>,
    {
        let mut slices = vec![Slice::full(); D];
        spec.write(&self.names, &mut slices);
        NamedTensor::new(self.inner.slice(&slices))
    }

    /// Slice along the single dim `dim`, keeping rank. Accepts anything
    /// convertible to a [`Slice`], including `s![0..24;2]` for stepped
    /// extents.
    pub fn slice_by<Dm, I, Sl>(self, _dim: Dm, slice: Sl) -> Self
    where
        Dm: DimName,
        S: Contains<Dm, I>,
        Sl: Into<Slice>,
    {
        let axis = find_axis(&self.names, Dm::NAME);
        NamedTensor::new(self.inner.slice_dim(axis, slice))
    }

    /// Assigns `values` to the region selected by a named slice spec and
    /// returns the updated tensor.
    pub fn slice_assign<Spec, Idx>(self, spec: Spec, values: Self) -> Self
    where
        Spec: crate::slice::SliceSpec<S, Idx>,
    {
        let mut slices = vec![Slice::full(); D];
        spec.write(&self.names, &mut slices);
        NamedTensor::new(self.inner.slice_assign(&slices, values.inner))
    }

    /// Fills the region selected by a named slice spec with `value` and
    /// returns the updated tensor.
    pub fn slice_fill<Spec, Idx, E>(self, spec: Spec, value: E) -> Self
    where
        Spec: crate::slice::SliceSpec<S, Idx>,
        E: burn::tensor::Element,
    {
        let mut slices = vec![Slice::full(); D];
        spec.write(&self.names, &mut slices);
        NamedTensor::new(self.inner.slice_fill(&slices, value))
    }

    /// Selects a single index along dim `Dm`, removing that dim from the
    /// result (xarray's `isel` semantics for integer indexers). Negative
    /// indices count from the end.
    pub fn isel_by<Dm, I, Out, const D_OUT: usize>(
        self,
        _dim: Dm,
        index: isize,
    ) -> NamedTensor<Out, D_OUT>
    where
        Dm: DimName,
        S: Contains<Dm, I> + Remove<Dm, I, Output = Out>,
        Out: NameList + Rank,
    {
        let axis = find_axis(&self.names, Dm::NAME);
        let sliced = self.inner.slice_dim(axis, index);
        let shape = sliced.shape().to_vec();
        let sizes: [usize; D_OUT] =
            std::array::from_fn(|i| shape[if i < axis { i } else { i + 1 }]);
        NamedTensor::new(sliced.reshape::<D_OUT, _>(sizes))
    }

    /// Selects one index along each of the dims its spec names, and removes all
    /// of them: `x.isel(s![Batch => 0, Head => 0])` (xarray's `isel` with a dict
    /// of integer indexers).
    ///
    /// The output dim list is `RemoveAll`-computed from the spec, so one
    /// annotation sees the whole drop. Entries must be integers, which the type
    /// system enforces: a range entry builds a [`DimSlice`](crate::DimSlice),
    /// which only narrows, and this method does not accept it.
    ///
    /// ```compile_fail,E0277
    /// # use burn::prelude::*;
    /// # use named_tensor::typed::NamedTensor;
    /// # use named_tensor::{dim, dims, s};
    /// # dim!(Head, Queries, Keys);
    /// # fn f(x: NamedTensor<dims![Head, Queries, Keys], 3>) {
    /// // A range narrows and keeps the dim: no such `isel`.
    /// let _: NamedTensor<dims![Queries, Keys], 2> = x.isel(s![Head => 0..2]);
    /// # }
    /// ```
    pub fn isel<Spec, Idx, KIdx, Out, const D_OUT: usize>(
        self,
        spec: Spec,
    ) -> NamedTensor<Out, D_OUT>
    where
        Spec: crate::slice::IndexSpec<S, Idx>,
        S: RemoveAll<<Spec as crate::slice::IndexSpec<S, Idx>>::Dims, KIdx, Output = Out>
            + NameList
            + Rank,
        Out: NameList + Rank,
    {
        let mut slices = vec![Slice::full(); D];
        let mut dropped = Vec::new();
        spec.write(&self.names, &mut slices, &mut dropped);
        let shape = self.inner.shape().to_vec();
        let kept: Vec<usize> = (0..D).filter(|axis| !dropped.contains(axis)).collect();
        let sizes: [usize; D_OUT] = std::array::from_fn(|i| shape[kept[i]]);
        NamedTensor::new(self.inner.slice(&slices).reshape::<D_OUT, _>(sizes))
    }

    /// Removes dim `Dm` from the tensor. Panics if its size is not 1; use
    /// [`isel_by`](Self::isel_by) to pick an index along a larger dim.
    pub fn squeeze_dim<Dm, I, Out, const D_OUT: usize>(self, _dim: Dm) -> NamedTensor<Out, D_OUT>
    where
        Dm: DimName,
        S: Contains<Dm, I> + Remove<Dm, I, Output = Out>,
        Out: NameList + Rank,
    {
        let name = Dm::NAME;
        let axis = find_axis(&self.names, name);
        let shape = self.inner.shape().to_vec();
        assert_eq!(
            shape[axis], 1,
            "named-tensor: cannot squeeze dim '{name}' of shape {shape:?}: size is {}, not 1",
            shape[axis],
        );
        // Reshape rather than call burn's `squeeze_dim`, which refuses rank 0.
        let sizes: [usize; D_OUT] =
            std::array::from_fn(|i| shape[if i < axis { i } else { i + 1 }]);
        NamedTensor::new(self.inner.reshape::<D_OUT, _>(sizes))
    }

    /// Removes the dims listed in `Ks`, e.g. `t.squeeze::<dims![M, K], _, _, 1>()`.
    /// Panics if any of them has a size other than 1.
    ///
    /// Unlike burn's `squeeze`, the dims to drop are named explicitly rather
    /// than inferred from runtime sizes: which dims disappear must be known
    /// at compile time, since they are removed from the type.
    ///
    /// Listing every dim gives `D_OUT = 0`, a [`ScalarTensor`] holding exactly one
    /// element; see its `into_scalar`.
    pub fn squeeze<Ks, Out, Idx, const D_OUT: usize>(self) -> NamedTensor<Out, D_OUT>
    where
        Ks: NameList,
        S: RemoveAll<Ks, Idx, Output = Out>,
        Out: NameList + Rank,
    {
        let squeezed = Ks::names();
        let names = self.names;
        let shape = self.inner.shape().to_vec();
        for &name in &squeezed {
            let axis = find_axis(&names, name);
            assert_eq!(
                shape[axis], 1,
                "named-tensor: cannot squeeze dim '{name}' of shape {shape:?}: size is {}, not 1",
                shape[axis],
            );
        }
        // Reshape rather than call burn's `squeeze_dims`, which refuses to reach rank 0.
        let mut kept = (0..names.len())
            .filter(|&axis| !squeezed.contains(&names[axis]))
            .map(|axis| shape[axis]);
        let sizes: [usize; D_OUT] = std::array::from_fn(|_| {
            kept.next()
                .expect("named-tensor: D_OUT does not match the dims left by squeeze")
        });
        NamedTensor::new(self.inner.reshape::<D_OUT, _>(sizes))
    }

    /// Align to the target dim list `Out`, permuting axes and adding size-1
    /// dims for any target dim not present in `self`. Every dim of `self` must
    /// appear in `Out` (checked at compile time); `Out` may contain extra dims.
    ///
    /// ```ignore
    /// let y: NamedTensor<dims![N, H, M], 3> = x.align_to();
    /// ```
    pub fn align_to<Out, Idx, const D_OUT: usize>(self) -> NamedTensor<Out, D_OUT>
    where
        S: Subset<Out, Idx> + NameList + Rank,
        Out: NameList + Rank,
    {
        super::ops::align_to::<Out, S, Idx, D, D_OUT>(self)
    }

    /// Rename dim `Old` to `New`, zero cost. The new dim list is computed
    /// (`ReplaceFirst`), so the caller only names the two dims:
    /// `x.rename::<SeqLen, Queries, _>()`. An expected type checks the result.
    pub fn rename<Old, New, Idx>(self) -> NamedTensor<<S as ReplaceFirst<Old, New, Idx>>::Output, D>
    where
        Old: DimName,
        New: DimName,
        S: Contains<Old, Idx> + ReplaceFirst<Old, New, Idx>,
        <S as ReplaceFirst<Old, New, Idx>>::Output: NameList + Rank,
    {
        super::ops::rename::<Old, New, <S as ReplaceFirst<Old, New, Idx>>::Output, S, Idx, D>(self)
    }

    /// Rename the last dim to `New`, zero cost: `x.rename_last::<Keys>()`.
    ///
    /// The right-end sibling of [`rename`](Self::rename), for the one axis a
    /// positional caller (a stock module, a `reshape`) can name, and the one place a
    /// dim can be replaced without an index argument. Unlike `rename` it is also
    /// well defined when a dim appears twice, since the last occurrence is the one
    /// meant.
    pub fn rename_last<New>(self) -> NamedTensor<<S as ReplaceLast<New>>::Output, D>
    where
        New: DimName,
        S: ReplaceLast<New>,
    {
        NamedTensor::new(self.inner)
    }

    /// Align to the dim list of `other`, permuting axes and adding size-1 dims
    /// for any of `other`'s dims not present in `self`. `other` is borrowed only
    /// for its type.
    pub fn align_as<SR, Idx, const DR: usize>(
        self,
        other: &NamedTensor<SR, DR>,
    ) -> NamedTensor<SR, DR>
    where
        S: Subset<SR, Idx> + NameList + Rank,
        SR: NameList + Rank,
    {
        super::ops::align_as::<S, SR, Idx, D, DR>(self, other)
    }

    /// Element-wise rectified linear unit: `max(0, x)`.
    pub fn relu(self) -> Self {
        NamedTensor::new(activation::relu(self.inner))
    }
    /// Element-wise Gaussian Error Linear Unit.
    pub fn gelu(self) -> Self {
        NamedTensor::new(activation::gelu(self.inner))
    }
    /// Element-wise sigmoid: `1 / (1 + exp(-x))`.
    pub fn sigmoid(self) -> Self {
        NamedTensor::new(activation::sigmoid(self.inner))
    }
    /// Element-wise SiLU / swish: `x * sigmoid(x)`.
    pub fn silu(self) -> Self {
        NamedTensor::new(activation::silu(self.inner))
    }
    /// Softmax along the named dim `Dm`.
    pub fn softmax<Dm, I>(self, _dim: Dm) -> Self
    where
        Dm: DimName,
        S: Contains<Dm, I>,
    {
        let axis = find_axis(&self.names, Dm::NAME);
        NamedTensor::new(activation::softmax(self.inner, axis))
    }
    /// Log-softmax along the named dim `Dm`.
    pub fn log_softmax<Dm, I>(self, _dim: Dm) -> Self
    where
        Dm: DimName,
        S: Contains<Dm, I>,
    {
        let axis = find_axis(&self.names, Dm::NAME);
        NamedTensor::new(activation::log_softmax(self.inner, axis))
    }

    /// Element-wise exponential: `e^x`.
    pub fn exp(self) -> Self {
        NamedTensor::new(self.inner.exp())
    }
    /// Element-wise natural logarithm: `ln(x)`.
    pub fn log(self) -> Self {
        NamedTensor::new(self.inner.log())
    }
    /// Element-wise `ln(x + 1)`.
    pub fn log1p(self) -> Self {
        NamedTensor::new(self.inner.log1p())
    }
    /// Element-wise square root.
    pub fn sqrt(self) -> Self {
        NamedTensor::new(self.inner.sqrt())
    }
    /// Element-wise square: `x * x`.
    pub fn square(self) -> Self {
        NamedTensor::new(self.inner.square())
    }
    /// Element-wise reciprocal: `1 / x`.
    pub fn recip(self) -> Self {
        NamedTensor::new(self.inner.recip())
    }

    /// Element-wise absolute value.
    pub fn abs(self) -> Self {
        NamedTensor::new(self.inner.abs())
    }
    /// Element-wise negation: `-x`.
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        <Self as Neg>::neg(self)
    }
    /// Element-wise sign: `1`, `0`, or `-1`.
    pub fn sign(self) -> Self {
        NamedTensor::new(self.inner.sign())
    }

    /// Element-wise sine.
    pub fn sin(self) -> Self {
        NamedTensor::new(self.inner.sin())
    }
    /// Element-wise cosine.
    pub fn cos(self) -> Self {
        NamedTensor::new(self.inner.cos())
    }
    /// Element-wise tangent.
    pub fn tan(self) -> Self {
        NamedTensor::new(self.inner.tan())
    }
    /// Element-wise hyperbolic sine.
    pub fn sinh(self) -> Self {
        NamedTensor::new(self.inner.sinh())
    }
    /// Element-wise hyperbolic cosine.
    pub fn cosh(self) -> Self {
        NamedTensor::new(self.inner.cosh())
    }
    /// Element-wise hyperbolic tangent.
    pub fn tanh(self) -> Self {
        NamedTensor::new(self.inner.tanh())
    }

    /// Element-wise error function.
    pub fn erf(self) -> Self {
        NamedTensor::new(self.inner.erf())
    }
    /// Element-wise round to nearest (half-to-even).
    pub fn round(self) -> Self {
        NamedTensor::new(self.inner.round())
    }
    /// Element-wise floor.
    pub fn floor(self) -> Self {
        NamedTensor::new(self.inner.floor())
    }
    /// Element-wise ceil.
    pub fn ceil(self) -> Self {
        NamedTensor::new(self.inner.ceil())
    }

    /// Clamp all elements to `[min, max]`.
    pub fn clamp<E: burn::tensor::ElementConversion>(self, min: E, max: E) -> Self {
        NamedTensor::new(self.inner.clamp(min, max))
    }
    /// Clamp all elements to `[min, +∞)`.
    pub fn clamp_min<E: burn::tensor::ElementConversion>(self, min: E) -> Self {
        NamedTensor::new(self.inner.clamp_min(min))
    }
    /// Clamp all elements to `(-∞, max]`.
    pub fn clamp_max<E: burn::tensor::ElementConversion>(self, max: E) -> Self {
        NamedTensor::new(self.inner.clamp_max(max))
    }

    /// Reverse along the named dim `Dm`.
    pub fn flip<Dm, I>(self, _dim: Dm) -> Self
    where
        Dm: DimName,
        S: Contains<Dm, I>,
    {
        let axis = find_axis(&self.names, Dm::NAME);
        NamedTensor::new(self.inner.flip([axis as isize]))
    }

    /// Cumulative sum over the named dims in `Ks`, keeping rank and dim list.
    /// Over a single dim this is a running sum; over several it is the
    /// N-dimensional prefix sum (the "corner" sum, order-independent because
    /// cumsum is linear), mirroring xarray's `cumsum(dim=[...])`.
    ///
    /// ```ignore
    /// let a: NamedTensor<dims![N], 1>    = t.cumsum::<dims![N], _>();
    /// let b: NamedTensor<dims![M, N], 2> = t.cumsum::<dims![M, N], _>();
    /// ```
    pub fn cumsum<Ks, Idx>(self) -> Self
    where
        Ks: NameList,
        Ks: Subset<S, Idx>,
    {
        let mut inner = self.inner;
        for k in Ks::names() {
            inner = inner.cumsum(find_axis(&self.names, k));
        }
        NamedTensor::new(inner)
    }

    /// Private single-dim variant of [`cumsum`], kept for call sites that
    /// hold a concrete dim marker `Dm` rather than a dim list.
    #[allow(dead_code)]
    fn cumsum_dim<Dm, I>(self, _dim: Dm) -> Self
    where
        Dm: DimName,
        S: Contains<Dm, I>,
    {
        let axis = find_axis(&self.names, Dm::NAME);
        NamedTensor::new(self.inner.cumsum(axis))
    }

    def_checked_binop!(add, "add", +);
    def_checked_binop!(sub, "subtract", -);
    def_checked_binop!(mul, "multiply", *);
    def_checked_binop!(div, "divide", /);
}

impl<S, const D: usize, K: Basic> Clone for NamedTensor<S, D, K>
where
    Tensor<D, K>: Clone,
{
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            names: self.names.clone(),
            _s: PhantomData,
        }
    }
}
impl<S, const D: usize, K: Basic> std::fmt::Debug for NamedTensor<S, D, K>
where
    Tensor<D, K>: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}
impl<S, const D: usize, K: Basic> std::fmt::Display for NamedTensor<S, D, K>
where
    Tensor<D, K>: std::fmt::Display,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if D == 0 {
            // burn's rank-0 formatting computes `dims.len() - 1` and underflows.
            return self.inner.clone().reshape::<1, _>([1]).fmt(f);
        }
        self.inner.fmt(f)
    }
}

/// A scalar-*shaped* tensor: one element, no dims. Not a number, since the element
/// type stays runtime. Get one by squeezing or reducing every dim, then read it.
pub type ScalarTensor = NamedTensor<DNil, 0>;

impl ScalarTensor {
    /// The single element. Shape `[]` means exactly one, so this cannot fail.
    pub fn into_scalar<E: Element>(self) -> E {
        self.inner.into_scalar::<E>()
    }

    /// Element type, to check before reading.
    pub fn dtype(&self) -> DType {
        self.inner.dtype()
    }
}

// Operators use lhs as the output type, so a rhs-only dim is rejected rather
// than silently dropped, and a size clash is reported by dim name instead of by
// axis position. Both checks are runtime: the subset witness cannot be an impl
// parameter (E0207). For union broadcasting use the free `add`/`sub`/`mul`/`div`.
macro_rules! impl_op {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<SL, SR, const DL: usize, const DR: usize> $trait<NamedTensor<SR, DR>>
            for NamedTensor<SL, DL>
        where
            SL: NameList + Rank,
            SR: NameList + Rank,
        {
            type Output = NamedTensor<SL, DL>;

            #[track_caller]
            fn $method(self, rhs: NamedTensor<SR, DR>) -> Self::Output {
                let extra: Vec<&'static str> = rhs
                    .names
                    .iter()
                    .copied()
                    .filter(|n| !self.names.contains(n))
                    .collect();
                if !extra.is_empty() {
                    let union: Vec<&str> = self
                        .names
                        .iter()
                        .copied()
                        .chain(extra.iter().copied())
                        .collect();
                    panic!(
                        concat!(
                            "operator `",
                            stringify!($op),
                            "`: rhs dims {:?} are not present in lhs dims {:?}. ",
                            "The smallest output both operands align to is ",
                            "`dims![{}]`; annotate that on the free `",
                            stringify!($method),
                            "`, or align the rhs first and use `.",
                            stringify!($method),
                            "()`."
                        ),
                        extra,
                        self.names,
                        union.join(", "),
                    );
                }

                let r = align_to_impl(rhs.inner, &rhs.names, &self.names);

                // burn reports the axis position; report the dim name instead.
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

                NamedTensor::new(self.inner $op r)
            }
        }
    };
}

impl_op!(Add, add, +);
impl_op!(Sub, sub, -);
impl_op!(Mul, mul, *);
impl_op!(Div, div, /);

// Scalar operands: `t + 1.0`, `t - 1.0`, `t * 2.0`, `t / 2.0`. A scalar carries no
// dims, so there is nothing to align and nothing to check: the dim list passes
// through untouched and these impls are total, unlike the tensor-tensor
// operators above. One generic `E` covers the whole burn scalar set (`f32`,
// `f64`, `i32`, `i64`, `u32`, `u64`) and anything else convertible, matching
// burn's own `Mul<E> for Tensor<D, K>`; `E` cannot become a `NamedTensor`, so it
// cannot collide with the tensor-tensor impl above.
macro_rules! impl_scalar_op {
    ($trait:ident, $method:ident, $burn:ident) => {
        impl<S, const D: usize, E: burn::tensor::ElementConversion> $trait<E>
            for NamedTensor<S, D>
        {
            type Output = Self;

            fn $method(self, rhs: E) -> Self::Output {
                NamedTensor {
                    inner: self.inner.$burn(rhs),
                    names: self.names,
                    _s: PhantomData,
                }
            }
        }
    };
}

impl_scalar_op!(Add, add, add_scalar);
impl_scalar_op!(Sub, sub, sub_scalar);
impl_scalar_op!(Mul, mul, mul_scalar);
impl_scalar_op!(Div, div, div_scalar);

impl<S, const D: usize> Neg for NamedTensor<S, D> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        NamedTensor {
            inner: self.inner.neg(),
            names: self.names,
            _s: PhantomData,
        }
    }
}
