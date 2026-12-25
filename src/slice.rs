//! Named slicing, xarray-style: dims are addressed by name, in any order,
//! and unmentioned dims are kept whole. Specs are built with the [`s!`](crate::s)
//! macro and applied with `slice`/`slice_assign`/`slice_fill` on both the
//! typed and untyped [`NamedTensor`](crate::typed::NamedTensor)s.

use crate::typed::{DimName, NameList};
use std::marker::PhantomData;

pub use burn::tensor::Slice;

/// A slice bound to a compile-time dim name; which axis it applies to is
/// decided only when the spec meets a tensor.
#[derive(Clone, Debug)]
pub struct DimSlice<D> {
    pub(crate) slice: Slice,
    _dim: PhantomData<D>,
}

impl<D: DimName> DimSlice<D> {
    pub fn new<S: Into<Slice>>(_dim: D, slice: S) -> Self {
        Self {
            slice: slice.into(),
            _dim: PhantomData,
        }
    }
}

/// An index bound to a compile-time dim name: the entry that
/// [`isel`](crate::typed::NamedTensor::isel) lowers with.
///
/// Kept distinct from [`DimSlice`] so that narrowing and dropping cannot be
/// confused. `s![Batch => 0]` builds a `DimIndex` and `s![Batch => 0..1]` builds
/// a `DimSlice`; [`slice`](crate::typed::NamedTensor::slice) takes either (an
/// index narrows to extent 1) and `isel` takes only the former.
#[derive(Clone, Debug)]
pub struct DimIndex<D> {
    pub(crate) index: isize,
    _dim: PhantomData<D>,
}

impl<D: DimName> DimIndex<D> {
    pub fn new(_dim: D, index: isize) -> Self {
        Self {
            index,
            _dim: PhantomData,
        }
    }
}

/// A slice bound to a runtime dim name, for untyped tensors.
#[derive(Clone, Debug)]
pub struct StrSlice {
    pub(crate) name: String,
    pub(crate) slice: Slice,
}

impl StrSlice {
    pub fn new<N: Into<String>, S: Into<Slice>>(name: N, slice: S) -> Self {
        Self {
            name: name.into(),
            slice: slice.into(),
        }
    }
}

/// A named slice spec applicable to the typed dim list `S`.
///
/// Built by [`s!`](crate::s) as a cons list `(DimSlice<A>, (DimSlice<B>, ()))`. Each
/// entry is checked against `S` at compile time via
/// [`Contains`](crate::typed::Contains); the axis itself is resolved at
/// runtime from the tensor's dim names.
#[diagnostic::on_unimplemented(
    message = "not a valid named slice spec for this tensor",
    label = "expected `s![Dim => range, …]` entries with dims from this tensor",
    note = "string-keyed entries (`s![\"M\" => …]`) only work on untyped tensors; typed tensors need markers (`s![M => …]`)"
)]
pub trait SliceSpec<S, Idx> {
    /// Overwrite the entries of `slices` this spec constrains.
    fn write(self, names: &[&'static str], slices: &mut [Slice]);
}

impl<S> SliceSpec<S, ()> for () {
    fn write(self, _names: &[&'static str], _slices: &mut [Slice]) {}
}

/// The axis `D` occupies, by name. The compile-time half of the lookup is the
/// caller's [`Contains`](crate::typed::Contains) bound.
fn typed_axis<D: DimName>(names: &[&'static str]) -> usize {
    names
        .iter()
        .position(|&n| n == D::NAME)
        .unwrap_or_else(|| panic!("named-tensor: dim '{}' not found in {names:?}", D::NAME))
}

impl<S, D, I, Rest, IRest> SliceSpec<S, (I, IRest)> for (DimSlice<D>, Rest)
where
    D: DimName,
    S: crate::typed::Contains<D, I>,
    Rest: SliceSpec<S, IRest>,
{
    fn write(self, names: &[&'static str], slices: &mut [Slice]) {
        slices[typed_axis::<D>(names)] = self.0.slice;
        self.1.write(names, slices);
    }
}

impl<S, D, I, Rest, IRest> SliceSpec<S, (I, IRest)> for (DimIndex<D>, Rest)
where
    D: DimName,
    S: crate::typed::Contains<D, I>,
    Rest: SliceSpec<S, IRest>,
{
    fn write(self, names: &[&'static str], slices: &mut [Slice]) {
        slices[typed_axis::<D>(names)] = Slice::index(self.0.index);
        self.1.write(names, slices);
    }
}

/// A named *index* spec: every entry picks one index, so every dim it names is
/// dropped. Built by [`s!`](crate::s) as `(DimIndex<A>, (DimIndex<B>, ()))`.
///
/// The dim list is carried as an associated type, which is what lets
/// [`RemoveAll`](crate::typed::RemoveAll) fold the whole list away and compute
/// the output dim list from a single spec.
#[diagnostic::on_unimplemented(
    message = "not a valid named index spec for this tensor",
    label = "expected `s![Dim => 0, …]` index entries with dims from this tensor",
    note = "a range entry (`s![Dim => 0..2]`) narrows and keeps the dim; only an integer entry drops it"
)]
pub trait IndexSpec<S, Idx> {
    /// The dims this spec names, in the order written.
    type Dims: NameList;
    /// Write `Slice::index` into each named axis, recording the axis numbers in
    /// `dropped` so the caller drops exactly those and not every extent-1 dim.
    fn write(self, names: &[&'static str], slices: &mut [Slice], dropped: &mut Vec<usize>);
}

impl<S> IndexSpec<S, ()> for () {
    type Dims = crate::DNil;
    fn write(self, _names: &[&'static str], _slices: &mut [Slice], _dropped: &mut Vec<usize>) {}
}

impl<S, D, I, Rest, IRest> IndexSpec<S, (I, IRest)> for (DimIndex<D>, Rest)
where
    D: DimName,
    S: crate::typed::Contains<D, I>,
    Rest: IndexSpec<S, IRest>,
    <Rest as IndexSpec<S, IRest>>::Dims: NameList,
{
    type Dims = crate::DCons<D, <Rest as IndexSpec<S, IRest>>::Dims>;
    fn write(self, names: &[&'static str], slices: &mut [Slice], dropped: &mut Vec<usize>) {
        let axis = typed_axis::<D>(names);
        slices[axis] = Slice::index(self.0.index);
        dropped.push(axis);
        self.1.write(names, slices, dropped);
    }
}

/// A named slice spec applicable to an untyped tensor: dims are resolved by
/// runtime name lookup, panicking on a missing dim. Both string-keyed and
/// typed entries qualify, so a typed `s![M => …]` spec can slice an untyped
/// tensor too.
#[diagnostic::on_unimplemented(
    message = "not a valid named slice spec",
    label = "expected `s![\"dim\" => range, …]` or `s![Dim => range, …]` entries"
)]
pub trait UntypedSliceSpec {
    /// Overwrite the entries of `slices` this spec constrains.
    fn write(self, names: &[String], slices: &mut [Slice]);
}

impl UntypedSliceSpec for () {
    fn write(self, _names: &[String], _slices: &mut [Slice]) {}
}

impl<Rest: UntypedSliceSpec> UntypedSliceSpec for (StrSlice, Rest) {
    fn write(self, names: &[String], slices: &mut [Slice]) {
        let axis = crate::untyped::axis_of(names, &self.0.name);
        slices[axis] = self.0.slice;
        self.1.write(names, slices);
    }
}

impl<D: DimName, Rest: UntypedSliceSpec> UntypedSliceSpec for (DimSlice<D>, Rest) {
    fn write(self, names: &[String], slices: &mut [Slice]) {
        let axis = crate::untyped::axis_of(names, D::NAME);
        slices[axis] = self.0.slice;
        self.1.write(names, slices);
    }
}

/// Named slice spec constructor, xarray-style: dims are addressed by name, in
/// any order, and unmentioned dims are kept whole.
///
/// * `s![Batch => 0..16, SeqLen => 5..10]`: typed spec (compile-checked
///   against the tensor's dim list)
/// * `s!["Batch" => 0..16]`: string-keyed spec for untyped tensors
///   (runtime-checked)
/// * `s![Batch => 0, Head => 0]`: typed index entries, which `isel` drops
/// * `s![Batch => 0..16;2]`: per-dim step, like burn's `s!`
/// * `s![0..24;2]`: single bare extent, producing a plain [`Slice`] for
///   name-taking methods like `slice_by`
///
/// Ranges support negative indices counting from the end, as in burn's `s!`.
/// Positional multi-dim specs (`s![0..16, 5..10]`) are rejected: on a named
/// tensor every extent must be bound to a dim name.
#[macro_export]
macro_rules! s {
    // String-keyed entry (untyped tensors), with and without step. These
    // rules must precede the typed ones: `literal` also matches `expr`.
    ($name:literal => $range:expr; $step:expr $(, $($rest:tt)*)?) => {
        (
            $crate::StrSlice::new($name, $crate::Slice::from_range_stepped($range, $step as isize)),
            $crate::s!($($($rest)*)?),
        )
    };
    ($name:literal => $range:expr $(, $($rest:tt)*)?) => {
        (
            $crate::StrSlice::new($name, $range),
            $crate::s!($($($rest)*)?),
        )
    };
    // Typed index entry: picks one index and drops the dim (see `isel`).
    ($dim:expr => - $i:literal $(, $($rest:tt)*)?) => {
        (
            $crate::DimIndex::new($dim, -$i),
            $crate::s!($($($rest)*)?),
        )
    };
    ($dim:expr => $i:literal $(, $($rest:tt)*)?) => {
        (
            $crate::DimIndex::new($dim, $i as isize),
            $crate::s!($($($rest)*)?),
        )
    };
    // Typed entry (dim marker), with and without step.
    ($dim:expr => $range:expr; $step:expr $(, $($rest:tt)*)?) => {
        (
            $crate::DimSlice::new($dim, $crate::Slice::from_range_stepped($range, $step as isize)),
            $crate::s!($($($rest)*)?),
        )
    };
    ($dim:expr => $range:expr $(, $($rest:tt)*)?) => {
        (
            $crate::DimSlice::new($dim, $range),
            $crate::s!($($($rest)*)?),
        )
    };
    // Bare single extent (with/without step): a plain `Slice`, no dim binding.
    ($range:expr; $step:expr) => {
        $crate::Slice::from_range_stepped($range, $step as isize)
    };
    ($range:expr) => {
        $crate::Slice::from($range)
    };
    // Positional multi-dim specs are a named-tensor foot-gun; reject with help.
    ($range:expr; $step:expr, $($rest:tt)+) => {
        compile_error!(
            "positional multi-dim slicing is not supported on named tensors; \
             bind each extent to a dim name: s![Batch => 0..4, SeqLen => ..]"
        )
    };
    ($range:expr, $($rest:tt)+) => {
        compile_error!(
            "positional multi-dim slicing is not supported on named tensors; \
             bind each extent to a dim name: s![Batch => 0..4, SeqLen => ..]"
        )
    };
    // Recursion terminator (also makes `s![]` an empty spec: full view).
    () => { () };
}
