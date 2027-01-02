use burn::prelude::*;
use std::marker::PhantomData;

pub trait DimName {
    const NAME: &'static str;
}

#[macro_export]
macro_rules! dim {
    ($($name:ident),+ $(,)?) => {
        $(
            #[derive(Clone, Copy, Debug)]
            pub struct $name;
            impl $crate::DimName for $name {
                const NAME: &'static str = stringify!($name);
            }
        )+
    };
}

pub struct Here;
pub struct There<I>(PhantomData<I>);

/// Marker: this dim is shared with the other tensor (will be contracted).
pub struct IsShared;
/// Marker: this dim is exclusive to this tensor (will be kept).
pub struct IsExclusive;

#[derive(Clone, Copy, Debug)]
pub struct DNil;
#[derive(Clone, Copy, Debug)]
pub struct DCons<H, T>(PhantomData<(H, T)>);

#[macro_export]
macro_rules! dims {
    ()                  => { $crate::DNil };
    ($h:ty)             => { $crate::DCons<$h, $crate::DNil> };
    ($h:ty, $($t:ty),+) => { $crate::DCons<$h, $crate::dims![$($t),+]> };
}

pub trait Rank {
    const RANK: usize;
}
impl Rank for DNil {
    const RANK: usize = 0;
}
impl<H, T: Rank> Rank for DCons<H, T> {
    const RANK: usize = 1 + T::RANK;
}

pub trait NameList {
    fn names() -> Vec<&'static str>;
}
impl NameList for DNil {
    fn names() -> Vec<&'static str> {
        vec![]
    }
}
impl<H: DimName, T: NameList> NameList for DCons<H, T> {
    fn names() -> Vec<&'static str> {
        let mut v = vec![H::NAME];
        v.extend(T::names());
        v
    }
}

#[diagnostic::on_unimplemented(
    message = "dim `{D}` is not present in this tensor's dimension list",
    label = "dim `{D}` missing here",
    note = "`{D}` must appear in the tensor's `dims![…]` list"
)]
pub trait Contains<D, Idx> {}
impl<D, T> Contains<D, Here> for DCons<D, T> {}
// Recursive step only: the base impl stays recommendable so rustc blames this
// trait, which can name the dim; marking the base impl loses the name at `Subset`.
#[diagnostic::do_not_recommend]
impl<H, D, T, I> Contains<D, There<I>> for DCons<H, T> where T: Contains<D, I> {}

#[diagnostic::on_unimplemented(
    message = "cannot remove dim `{D}`: it is not present in the dimension list",
    note = "reported alongside `Contains<{D}, _>`; fixing the missing dim resolves both"
)]
pub trait Remove<D, Idx> {
    type Output;
}
impl<D, T> Remove<D, Here> for DCons<D, T> {
    type Output = T;
}
#[diagnostic::do_not_recommend]
impl<H, D, T, I> Remove<D, There<I>> for DCons<H, T>
where
    T: Remove<D, I>,
{
    type Output = DCons<H, <T as Remove<D, I>>::Output>;
}

#[diagnostic::on_unimplemented(
    message = "dim list `{Ks}` is not fully contained in `{Self}`",
    note = "every dim in `{Ks}` must appear in `{Self}` so it can be removed"
)]
pub trait RemoveAll<Ks, Idx> {
    type Output;
}
impl<S> RemoveAll<DNil, ()> for S {
    type Output = S;
}
#[diagnostic::do_not_recommend]
impl<S, KH, KT, IH, IT> RemoveAll<DCons<KH, KT>, (IH, IT)> for S
where
    S: Remove<KH, IH>,
    <S as Remove<KH, IH>>::Output: RemoveAll<KT, IT>,
{
    type Output = <<S as Remove<KH, IH>>::Output as RemoveAll<KT, IT>>::Output;
}

/// Partitions `Self` relative to `Other`, using `Out` (the expected output dim
/// list) to disambiguate: a **shared** dim appears in `Other` (and is
/// contracted away), while an **exclusive** dim appears in `Out` (and is kept).
///
/// The compiler can always pick exactly one branch because:
/// - A shared dim is in `Other` but *not* in `Out` → only `IsShared` applies.
/// - An exclusive dim is in `Out` but *not* in `Other` → only `IsExclusive` applies.
/// - If a dim is in *both* `Other` and `Out`, the user's output annotation is
///   wrong (a contracted dim shouldn't survive); the compiler reports ambiguity.
/// - If a dim is in *neither*, the output is missing a required dim; the
///   compiler reports an unsatisfied bound.
#[diagnostic::on_unimplemented(
    message = "cannot partition `{Self}` into shared/exclusive dims given `{Other}` and output `{Out}`",
    note = "each dim must be shared with `{Other}` (contracted) or listed in `{Out}` (kept), not both"
)]
pub trait Exclusive<Other, Out, Idx> {
    type Output;
}
impl<Other, Out> Exclusive<Other, Out, ()> for DNil {
    type Output = DNil;
}
/// Dim `H` is shared with `Other`: contracted away, not in output.
#[diagnostic::do_not_recommend]
impl<H, T, Other, Out, IH, IT> Exclusive<Other, Out, (IsShared, IH, IT)> for DCons<H, T>
where
    Other: Contains<H, IH>,
    T: Exclusive<Other, Out, IT>,
{
    type Output = <T as Exclusive<Other, Out, IT>>::Output;
}
/// Dim `H` is exclusive to `Self`: kept in output.
#[diagnostic::do_not_recommend]
impl<H, T, Other, Out, IO, IT> Exclusive<Other, Out, (IsExclusive, IO, IT)> for DCons<H, T>
where
    Out: Covers<H, IO>,
    T: Exclusive<Other, Out, IT>,
{
    type Output = DCons<H, <T as Exclusive<Other, Out, IT>>::Output>;
}

/// The inverse of [`Contains`]: `Self` is the target dim list, `D` a dim that
/// must survive into it. Separate so the error names the list that is short.
#[diagnostic::on_unimplemented(
    message = "dim `{D}` is missing from the dim list",
    label = "`{D}` cannot be removed implicitly"
)]
pub trait Covers<D, Idx> {}
impl<D, T> Covers<D, Here> for DCons<D, T> {}
#[diagnostic::do_not_recommend]
impl<H, D, T, I> Covers<D, There<I>> for DCons<H, T> where T: Covers<D, I> {}

#[diagnostic::on_unimplemented(
    message = "dimension list `{Self}` is not a subset of `{Out}`",
    label = "some dim in `{Self}` is missing from `{Out}`",
    note = "every dim in `{Self}` must appear in `{Out}`, in any order"
)]
pub trait Subset<Out, Idx> {}
impl<Out> Subset<Out, ()> for DNil {}
impl<H, T, Out, IC, IT> Subset<Out, (IC, IT)> for DCons<H, T>
where
    Out: Covers<H, IC>,
    T: Subset<Out, IT>,
{
}

#[diagnostic::on_unimplemented(
    message = "output dims `{Self}` are not a valid union of `{SL}` and `{SR}`",
    label = "output `{Self}` must contain every dim from both inputs"
)]
pub trait IsUnionOf<SL, SR, Idx> {}
impl<Out, SL, SR, LIdx, RIdx> IsUnionOf<SL, SR, (LIdx, RIdx)> for Out
where
    SL: Subset<Out, LIdx>,
    SR: Subset<Out, RIdx>,
{
}

#[diagnostic::on_unimplemented(
    message = "cannot rename dim `{Old}` to `{New}`: `{Old}` is not present in the dimension list",
    note = "`rename` swaps an existing dim; it cannot introduce a new one"
)]
pub trait ReplaceFirst<Old, New, Idx> {
    type Output;
}
impl<Old, New, T> ReplaceFirst<Old, New, Here> for DCons<Old, T> {
    type Output = DCons<New, T>;
}
#[diagnostic::do_not_recommend]
impl<H, Old, New, T, I> ReplaceFirst<Old, New, There<I>> for DCons<H, T>
where
    T: ReplaceFirst<Old, New, I>,
{
    type Output = DCons<H, <T as ReplaceFirst<Old, New, I>>::Output>;
}

/// `Self` with its last dim replaced by `New`: the same rename as [`ReplaceFirst`],
/// anchored at the right end.
///
/// Where [`ReplaceFirst`] needs an index witness, this one does not, because the
/// two impls are told apart by the *tail's* constructor (`DNil` or `DCons`) rather
/// than by the head, so coherence is satisfied without the frunk trick. That is also
/// why a dim that appears twice is no problem here: the last occurrence is decided,
/// whereas `ReplaceFirst` has two applicable impls and cannot be resolved at all.
#[diagnostic::on_unimplemented(
    message = "dimension list `{Self}` has no last dim to rename",
    note = "`rename_last` needs a non-empty dim list; a `ScalarTensor` has none"
)]
pub trait ReplaceLast<New> {
    type Output: NameList + Rank;
}
impl<H: DimName, New: DimName> ReplaceLast<New> for DCons<H, DNil> {
    type Output = DCons<New, DNil>;
}
impl<H, T, TN, New> ReplaceLast<New> for DCons<H, DCons<T, TN>>
where
    H: DimName,
    New: DimName,
    DCons<T, TN>: ReplaceLast<New>,
{
    type Output = DCons<H, <DCons<T, TN> as ReplaceLast<New>>::Output>;
}

pub(crate) fn find_axis(list: &[&'static str], name: &'static str) -> usize {
    list.iter()
        .position(|&n| n == name)
        .unwrap_or_else(|| panic!("named-tensor: dim '{name}' not found in {list:?}"))
}

pub(crate) fn build_perm(from: &[&'static str], to: &[&'static str]) -> Vec<usize> {
    to.iter().map(|name| find_axis(from, name)).collect()
}

pub(crate) fn is_identity(perm: &[usize]) -> bool {
    perm.iter().enumerate().all(|(i, &p)| i == p)
}

pub(crate) fn permute_if_needed<const D: usize>(t: Tensor<D>, perm: &[usize]) -> Tensor<D> {
    if is_identity(perm) {
        return t;
    }
    let arr: [isize; D] = std::array::from_fn(|i| perm[i] as isize);
    t.permute(arr)
}

pub(crate) fn align_to_impl<const D_IN: usize, const D_OUT: usize>(
    t: Tensor<D_IN>,
    operand_names: &[&'static str],
    target_names: &[&'static str],
) -> Tensor<D_OUT> {
    assert!(
        D_OUT == target_names.len(),
        "named-tensor: output rank {D_OUT} does not match the {} dims in {target_names:?}",
        target_names.len(),
    );
    let missing: Vec<isize> = (0..D_OUT as isize)
        .filter(|&i| !operand_names.contains(&target_names[i as usize]))
        .collect();

    let expanded: Tensor<D_OUT> = t.unsqueeze_dims(&missing);

    let mut src = operand_names.iter().copied();
    let current: Vec<&'static str> = (0..D_OUT)
        .map(|i| {
            if missing.contains(&(i as isize)) {
                target_names[i]
            } else {
                src.next().unwrap()
            }
        })
        .collect();

    permute_if_needed(expanded, &build_perm(&current, target_names))
}
