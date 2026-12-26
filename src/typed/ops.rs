use burn::prelude::*;
use burn::tensor::kind::Basic;

use super::dims::*;
use super::tensor::{NamedTensor, ScalarTensor};

/// `DNil` → [`ScalarTensor`], any non-empty dim list → `NamedTensor<Self, D>`.
pub trait NamedOut<const D: usize>: Sized {
    type Out;
    fn assemble(flat: Tensor<1>, shape: [usize; D]) -> Self::Out;
}

impl NamedOut<0> for DNil {
    type Out = NamedTensor<DNil, 0>;
    fn assemble(flat: Tensor<1>, shape: [usize; 0]) -> Self::Out {
        NamedTensor::new(flat.reshape(shape))
    }
}

impl<H: DimName, T, const D: usize> NamedOut<D> for DCons<H, T>
where
    DCons<H, T>: NameList + Rank,
{
    type Out = NamedTensor<Self, D>;
    fn assemble(flat: Tensor<1>, shape: [usize; D]) -> Self::Out {
        NamedTensor::new(flat.reshape(shape))
    }
}

pub type Named<S, const D: usize> = <S as NamedOut<D>>::Out;

/// Inverse of [`NamedOut`]: given a concrete result type
/// (`NamedTensor<S, D>`, including the rank-0 [`ScalarTensor`]), recovers the
/// dimension list and knows how to assemble the value from a flat tensor.
///
/// This lets generic functions use the *return-type annotation* to drive
/// trait-solver inference: the solver resolves `Ret` first (it's the
/// return type), then reads `Ret::Dims` to feed into downstream bounds
/// like [`Exclusive`].
pub trait IntoNamedResult: Sized {
    type Dims: NameList + Rank;
    fn assemble(flat: Tensor<1>, raw_shape: &[usize], raw_names: &[&'static str]) -> Self;
}

impl<S: NameList + Rank, const D: usize> IntoNamedResult for NamedTensor<S, D> {
    type Dims = S;
    fn assemble(flat: Tensor<1>, raw_shape: &[usize], raw_names: &[&'static str]) -> Self {
        let shape: [usize; D] = std::array::from_fn(|i| raw_shape[i]);
        let tensor: Tensor<D> = flat.reshape(shape);
        let out_names = S::names();
        let perm = build_perm(raw_names, &out_names);
        NamedTensor::new(permute_if_needed(tensor, &perm))
    }
}

macro_rules! def_binop {
    ($name:ident, $verb:expr, $op:tt) => {
        #[doc = concat!("Element-wise ", $verb, " with union broadcasting. Inputs may differ in rank.")]
        pub fn $name<Out, SL, SR, UIdx, const DL: usize, const DR: usize, const D_OUT: usize>(
            lhs: NamedTensor<SL, DL>,
            rhs: NamedTensor<SR, DR>,
        ) -> NamedTensor<Out, D_OUT>
        where
            Out: IsUnionOf<SL, SR, UIdx> + NameList + Rank,
            SL: NameList + Rank,
            SR: NameList + Rank,
        {
            let out_names = Out::names();
            let l = align_to_impl(lhs.inner, &lhs.names, &out_names);
            let r = align_to_impl(rhs.inner, &rhs.names, &out_names);
            NamedTensor::new(l $op r)
        }
    };
}

def_binop!(add, "add", +);
def_binop!(sub, "subtract", -);
def_binop!(mul, "multiply", *);
def_binop!(div, "divide", /);

/// Tensor contraction over shared dims not present in the output.
///
/// Shared dims that **are** in the output become batch dims; shared dims
/// that are **not** in the output are contracted. The return type drives
/// inference; annotate as `NamedTensor<dims![…], D>` for a partial
/// contraction or `ScalarTensor` for a full one.
///
/// ```text
/// lhs: dims![Batch, M, K]
/// rhs: dims![Batch, K, N]
///   → contracted = K (in both inputs, not in output)
///   → batch      = Batch (in both inputs and output)
///   → output     = dims![Batch, M, N]
/// ```
///
/// The contraction set is derived, never written down, because a dim shared by
/// both operands and absent from the output can only mean one thing. Stating it
/// would be redundancy the derivation already forces, and swapping the operands
/// is harmless: `assemble` permutes the raw result back to the dim list of the
/// return type, so `matmul(k, q)` and `matmul(q, k)` return the same tensor.
pub fn matmul<SL, SR, Ret, const DL: usize, const DR: usize>(
    lhs: NamedTensor<SL, DL>,
    rhs: NamedTensor<SR, DR>,
) -> Ret
where
    Ret: IntoNamedResult,
    Ret::Dims: NameList + Rank,
    SL: NameList + Rank,
    SR: NameList + Rank,
{
    let lhs_names = SL::names();
    let rhs_names = SR::names();
    let out_names = Ret::Dims::names();

    // Derived, not given: a shared dim the output drops is contracted.
    let contracted: Vec<&'static str> = lhs_names
        .iter()
        .copied()
        .filter(|n| rhs_names.contains(n) && !out_names.contains(n))
        .collect();
    contract_impl(lhs, rhs, &contracted)
}

/// The body of [`matmul`], with `contracted` already derived from the dim lists.
fn contract_impl<SL, SR, Ret, const DL: usize, const DR: usize>(
    lhs: NamedTensor<SL, DL>,
    rhs: NamedTensor<SR, DR>,
    contracted: &[&'static str],
) -> Ret
where
    Ret: IntoNamedResult,
    SL: NameList + Rank,
    SR: NameList + Rank,
{
    let lhs_names = SL::names();
    let rhs_names = SR::names();
    let out_names = Ret::Dims::names();

    // Everything below matches axes by name, and `find_axis` takes the first
    // occurrence, so an operand that names one dim twice has no defined answer.
    // The alternative, a positional rule, is what `burn::nn::Linear` does and is
    // why a parameter can be applied without naming its axes at all.
    for names in [&lhs_names, &rhs_names] {
        for (i, name) in names.iter().enumerate() {
            assert!(
                !names[..i].contains(name),
                "matmul: `{name}` appears twice in {names:?}, so there is no telling \
                 the two axes apart; give one of them its own name",
            );
        }
    }

    assert!(
        !contracted.is_empty(),
        "matmul: no dims to contract between {lhs_names:?} and {rhs_names:?} given output {out_names:?}; \
         an outer product is what `align_to` already does",
    );

    let batch: Vec<&'static str> = lhs_names
        .iter()
        .copied()
        .filter(|n| rhs_names.contains(n) && out_names.contains(n))
        .collect();
    let m: Vec<&'static str> = lhs_names
        .iter()
        .copied()
        .filter(|n| !rhs_names.contains(n))
        .collect();
    let n: Vec<&'static str> = rhs_names
        .iter()
        .copied()
        .filter(|n| !lhs_names.contains(n))
        .collect();

    for &d in &lhs_names {
        assert!(
            rhs_names.contains(&d) || out_names.contains(&d),
            "matmul: lhs dim '{d}' is neither in rhs nor kept in the output",
        );
    }
    for &d in &rhs_names {
        assert!(
            lhs_names.contains(&d) || out_names.contains(&d),
            "matmul: rhs dim '{d}' is neither in lhs nor kept in the output",
        );
    }
    for &d in &out_names {
        assert!(
            lhs_names.contains(&d) || rhs_names.contains(&d),
            "matmul: output dim '{d}' is in neither input",
        );
    }
    for &k in contracted {
        let l_size = lhs.inner.shape().to_vec()[find_axis(&lhs_names, k)];
        let r_size = rhs.inner.shape().to_vec()[find_axis(&rhs_names, k)];
        assert_eq!(l_size, r_size, "matmul: contracted dim '{k}' size mismatch");
    }
    for &d in &batch {
        let l_size = lhs.inner.shape().to_vec()[find_axis(&lhs_names, d)];
        let r_size = rhs.inner.shape().to_vec()[find_axis(&rhs_names, d)];
        assert_eq!(l_size, r_size, "matmul: batch dim '{d}' size mismatch");
    }

    // lhs → [batch..., m..., contracted...]
    let lhs_target: Vec<&'static str> = batch.iter().chain(&m).chain(contracted).copied().collect();
    // rhs → [batch..., contracted..., n...]
    let rhs_target: Vec<&'static str> = batch.iter().chain(contracted).chain(&n).copied().collect();

    let lhs_p = permute_if_needed(lhs.inner, &build_perm(&lhs_names, &lhs_target));
    let rhs_p = permute_if_needed(rhs.inner, &build_perm(&rhs_names, &rhs_target));

    let lhs_shape = lhs_p.shape().to_vec();
    let rhs_shape = rhs_p.shape().to_vec();
    let batch_sizes: Vec<usize> = lhs_shape[..batch.len()].to_vec();
    let m_sizes: Vec<usize> = lhs_shape[batch.len()..batch.len() + m.len()].to_vec();
    let n_sizes: Vec<usize> = rhs_shape[batch.len() + contracted.len()..].to_vec();

    let prod = |xs: &[usize]| xs.iter().product::<usize>().max(1);
    let (batch_prod, m_prod, n_prod) = (prod(&batch_sizes), prod(&m_sizes), prod(&n_sizes));
    let k_prod: usize = lhs_shape[batch.len() + m.len()..]
        .iter()
        .product::<usize>()
        .max(1);

    let lhs3: Tensor<3> = lhs_p.reshape([batch_prod, m_prod, k_prod]);
    let rhs3: Tensor<3> = rhs_p.reshape([batch_prod, k_prod, n_prod]);
    let raw3: Tensor<3> = lhs3.matmul(rhs3);

    let raw_names: Vec<&'static str> = batch.iter().chain(&m).chain(&n).copied().collect();
    let raw_shape: Vec<usize> = batch_sizes
        .iter()
        .chain(&m_sizes)
        .chain(&n_sizes)
        .copied()
        .collect();

    let total: usize = raw_shape.iter().product::<usize>().max(1);
    let flat: Tensor<1> = raw3.reshape([total]);

    Ret::assemble(flat, &raw_shape, &raw_names)
}

/// Contraction over every shared dim between `lhs` and `rhs`.
///
/// Each side may carry dims the other does not. Shared dims are contracted
/// (summed out); exclusive dims from both sides are kept in the output.
///
/// The contraction set is never written down: it is derived from the names the
/// operands share. This is xarray's `xr.dot(a, b)` with `dim` left unspecified
/// ("all the common dimensions are summed over") and Rush's `namedtensor`
/// `contract`, except that the surviving dims and their order come from the
/// return type rather than from argument order.
///
/// At compile time, [`Exclusive`] checks that every dim in each input is either
/// **shared** (present in the other input, contracted away) or **exclusive**
/// (present in the output dims, kept). If a dim appears in both the other input
/// AND the output, the compiler reports ambiguity, since a contracted dim shouldn't
/// survive. If a dim is in neither, it reports an unsatisfied bound.
///
/// The return type drives inference: annotate as [`ScalarTensor`] for a full
/// contraction (all dims shared) or as `NamedTensor<dims![…], D>` for a partial one.
///
/// ```text
/// lhs: dims![Batch, Features]
/// rhs: dims![Features, Classes]
///   → shared = Features (contracted)
///   → output = dims![Batch, Classes]
/// ```
pub fn dot<SL, SR, Ret, LIdx, RIdx, const DL: usize, const DR: usize>(
    lhs: NamedTensor<SL, DL>,
    rhs: NamedTensor<SR, DR>,
) -> Ret
where
    Ret: IntoNamedResult,
    SL: NameList + Rank + Exclusive<SR, Ret::Dims, LIdx>,
    SR: NameList + Rank + Exclusive<SL, Ret::Dims, RIdx>,
{
    let lhs_names = SL::names();
    let rhs_names = SR::names();

    let shared: Vec<&'static str> = lhs_names
        .iter()
        .copied()
        .filter(|n| rhs_names.contains(n))
        .collect();
    let m: Vec<&'static str> = lhs_names
        .iter()
        .copied()
        .filter(|n| !rhs_names.contains(n))
        .collect();
    let n: Vec<&'static str> = rhs_names
        .iter()
        .copied()
        .filter(|n| !lhs_names.contains(n))
        .collect();

    // Runtime size check for shared dims
    for &k in &shared {
        let l_size = lhs.inner.shape().to_vec()[find_axis(&lhs_names, k)];
        let r_size = rhs.inner.shape().to_vec()[find_axis(&rhs_names, k)];
        assert_eq!(l_size, r_size, "dot: shared dim '{k}' size mismatch");
    }

    // Permute lhs to [m..., shared...] and rhs to [shared..., n...]
    let lhs_target: Vec<&'static str> = m.iter().chain(&shared).copied().collect();
    let rhs_target: Vec<&'static str> = shared.iter().chain(&n).copied().collect();

    let lhs_p = permute_if_needed(lhs.inner, &build_perm(&lhs_names, &lhs_target));
    let rhs_p = permute_if_needed(rhs.inner, &build_perm(&rhs_names, &rhs_target));

    let lhs_shape = lhs_p.shape().to_vec();
    let rhs_shape = rhs_p.shape().to_vec();

    let m_sizes: Vec<usize> = lhs_shape[..m.len()].to_vec();
    let n_sizes: Vec<usize> = rhs_shape[shared.len()..].to_vec();
    let shared_prod: usize = shared
        .iter()
        .enumerate()
        .map(|(i, _)| lhs_shape[m.len() + i])
        .product::<usize>()
        .max(1);

    let m_prod: usize = m_sizes.iter().product::<usize>().max(1);
    let n_prod: usize = n_sizes.iter().product::<usize>().max(1);

    // Contract via batched matmul: [m_prod, shared_prod] × [shared_prod, n_prod]
    let lhs2: Tensor<2> = lhs_p.reshape([m_prod, shared_prod]);
    let rhs2: Tensor<2> = rhs_p.reshape([shared_prod, n_prod]);
    let result2: Tensor<2> = lhs2.matmul(rhs2);

    let total = m_prod * n_prod;
    let flat: Tensor<1> = result2.reshape([total]);

    let raw_shape: Vec<usize> = m_sizes.iter().chain(&n_sizes).copied().collect();
    let raw_names: Vec<&'static str> = m.iter().chain(&n).copied().collect();

    Ret::assemble(flat, &raw_shape, &raw_names)
}

fn reduce_impl<Ks, Out, S, Idx, const D: usize, const D_OUT: usize>(
    t: NamedTensor<S, D>,
    mut f: impl FnMut(Tensor<D>, usize) -> Tensor<D>,
) -> <Out as NamedOut<D_OUT>>::Out
where
    Ks: NameList,
    S: NameList + Rank + RemoveAll<Ks, Idx, Output = Out>,
    Out: NamedOut<D_OUT>,
{
    let s_names = S::names();
    let k_names = Ks::names();
    let mut inner = t.inner;
    for k in &k_names {
        inner = f(inner, find_axis(&s_names, k));
    }
    let shape = inner.shape().to_vec();
    let kept: Vec<usize> = s_names
        .iter()
        .enumerate()
        .filter(|(_, n)| !k_names.contains(n))
        .map(|(i, _)| shape[i])
        .collect();
    let out_shape: [usize; D_OUT] = std::array::from_fn(|i| kept[i]);
    let prod: usize = out_shape.iter().product::<usize>().max(1);
    let flat: Tensor<1> = inner.reshape([prod]);
    <Out as NamedOut<D_OUT>>::assemble(flat, out_shape)
}

macro_rules! def_reduce {
    ($name:ident, $dim_op:ident) => {
        #[doc = concat!(stringify!($dim_op), "-reduce over named dims `Ks`.")]
        pub fn $name<Ks, Out, S, Idx, const D: usize, const D_OUT: usize>(
            t: NamedTensor<S, D>,
        ) -> <Out as NamedOut<D_OUT>>::Out
        where
            Ks: NameList,
            S: NameList + Rank + RemoveAll<Ks, Idx, Output = Out>,
            Out: NamedOut<D_OUT>,
        {
            reduce_impl::<Ks, Out, S, Idx, D, D_OUT>(t, |inner, axis| inner.$dim_op(axis))
        }
    };
}

def_reduce!(sum_dims, sum_dim);
def_reduce!(max_dims, max_dim);
def_reduce!(min_dims, min_dim);
def_reduce!(prod_dims, prod_dim);
def_reduce!(mean_dims, mean_dim);

macro_rules! def_reduce_all {
    ($name:ident, $dims_op:ident) => {
        #[doc = "Reduce over every dim, giving a [`ScalarTensor`]."]
        pub fn $name<S, Idx, const D: usize>(t: NamedTensor<S, D>) -> ScalarTensor
        where
            S: NameList + Rank + RemoveAll<S, Idx, Output = DNil>,
        {
            $dims_op::<S, _, _, _, D, 0>(t)
        }
    };
}

def_reduce_all!(sum, sum_dims);
def_reduce_all!(max, max_dims);
def_reduce_all!(min, min_dims);
def_reduce_all!(prod, prod_dims);
def_reduce_all!(mean, mean_dims);

/// Argmax over named dim `C`. Returns a plain `Tensor<D_OUT, Int>` of indices.
pub fn argmax<C, S, Idx, const D: usize, const D_OUT: usize>(
    t: NamedTensor<S, D>,
) -> Tensor<D_OUT, burn::tensor::Int>
where
    C: DimName,
    S: NameList + Rank + Contains<C, Idx>,
{
    let axis = find_axis(&S::names(), C::NAME);
    t.inner.argmax(axis).squeeze_dim(axis)
}

/// Permute dims to a new order. `Out` must be a permutation of `S`.
pub fn permute<Out, S, FIdx, BIdx, const D: usize>(t: NamedTensor<S, D>) -> NamedTensor<Out, D>
where
    S: Subset<Out, FIdx> + NameList + Rank,
    Out: Subset<S, BIdx> + NameList + Rank,
{
    let from = S::names();
    let to = Out::names();
    let perm = build_perm(&from, &to);
    NamedTensor::new(permute_if_needed(t.inner, &perm))
}

/// Align `t` to the target dim list `Out`, permuting axes and adding size-1
/// dims for any target dim not present in `t`.
///
/// Every dim of `t` must appear in `Out` (checked at compile time via
/// [`Subset`]); `Out` may contain extra dims, which become size-1. This is the
/// named-tensor analogue of `unsqueeze` + `permute` (and, once the new dims are
/// expanded, `broadcast_to`): you name the *target* dim list and the operation
/// inserts/permutes to match it.
///
/// ```text
/// t:    dims![M, N]      shape [3, 5]
/// Out:  dims![N, H, M]   → shape [5, 1, 3]  (H added as size-1)
/// ```
pub fn align_to<Out, S, Idx, const D: usize, const D_OUT: usize>(
    t: NamedTensor<S, D>,
) -> NamedTensor<Out, D_OUT>
where
    S: Subset<Out, Idx> + NameList + Rank,
    Out: NameList + Rank,
{
    let target = Out::names();
    let inner = align_to_impl(t.inner, &t.names, &target);
    NamedTensor::new(inner)
}

/// Align `t` to the dim list of `other`, permuting axes and adding size-1 dims
/// for any of `other`'s dims not present in `t`. Equivalent to
/// `align_to::<SR>()` where `SR` is `other`'s dim list.
///
/// `other` is borrowed only for its type; its data is not read.
pub fn align_as<S, SR, Idx, const D: usize, const DR: usize>(
    t: NamedTensor<S, D>,
    _other: &NamedTensor<SR, DR>,
) -> NamedTensor<SR, DR>
where
    S: Subset<SR, Idx> + NameList + Rank,
    SR: NameList + Rank,
{
    align_to::<SR, S, Idx, D, DR>(t)
}

/// Concatenate tensors along the existing dim `Dm`. All inputs share the
/// same dim list `S` (and thus the same axis order), so no alignment is
/// needed: the dim to grow is named, eliminating the positional `dim=`
/// foot-gun. The output has the same dim list `S`; the concat dim's size is
/// the sum of the inputs' sizes along it.
///
/// Panics if `tensors` is empty, or if any non-concat dim has mismatched
/// sizes across inputs.
pub fn concat<S, Dm, I, const D: usize>(
    tensors: Vec<NamedTensor<S, D>>,
    _dim: Dm,
) -> NamedTensor<S, D>
where
    Dm: DimName,
    S: NameList + Rank + Contains<Dm, I>,
{
    let axis = find_axis(&S::names(), Dm::NAME);
    let inners: Vec<Tensor<D>> = tensors.into_iter().map(|t| t.inner).collect();
    NamedTensor::new(Tensor::cat(inners, axis))
}

/// Stack tensors along a *new* dim `New`, prepended to the front of the dim
/// list. All inputs share the same dim list `S`; the output is
/// `DCons<New, S>`, so the new dim gets a semantic name, unlike positional
/// `stack` where it is an anonymous axis 0.
///
/// `D_OUT` must equal `D + 1` (the new dim adds one rank). To place the new
/// dim elsewhere, `permute` the result.
///
/// Panics if `tensors` is empty, or if the inputs' shapes differ.
pub fn stack<S, New, const D: usize, const D_OUT: usize>(
    tensors: Vec<NamedTensor<S, D>>,
    _dim: New,
) -> NamedTensor<DCons<New, S>, D_OUT>
where
    New: DimName,
    S: NameList + Rank,
{
    debug_assert_eq!(D_OUT, D + 1, "stack: D_OUT must equal D + 1");
    let inners: Vec<Tensor<D>> = tensors.into_iter().map(|t| t.inner).collect();
    NamedTensor::new(Tensor::stack::<D_OUT>(inners, 0))
}

/// Rename dim `Old` to `New`, zero cost.
///
/// The method [`NamedTensor::rename`] is the usual entry point: it computes the
/// output list, so only the two dim names are written.
pub fn rename<Old, New, Out, S, Idx, const D: usize>(t: NamedTensor<S, D>) -> NamedTensor<Out, D>
where
    S: Contains<Old, Idx> + ReplaceFirst<Old, New, Idx, Output = Out>,
    Out: NameList + Rank,
{
    NamedTensor::new(t.inner)
}

/// Call a typed reduction with only the dims to reduce specified; all other
/// type parameters are inferred from the input and return type.
///
/// ```ignore
/// let x: NamedTensor<dims![C], 1> = reduce!(sum_dims, t, [H, W]);
/// let x: NamedTensor<dims![B, C], 2> = reduce!(max_dims, t, [H]);
/// ```
#[macro_export]
macro_rules! reduce {
    ($func:ident, $t:expr, [$($dim:ident),* $(,)?] $(,)?) => {
        $crate::typed::ops::$func::<$crate::dims![$($dim),*], _, _, _, _, _>($t)
    };
}

/// Replace dim `Src` with the run `Run`, whose extents are given in that order.
///
/// A split is a reshape, so the extents are values, not type facts: their product
/// is checked against `Src`'s extent, and the computed list against the annotation.
/// That `Src` is present is a bound, so a name the tensor does not carry is a
/// compile error. The `split_dims!` macro is the spelling that reads like a shape.
///
/// ```compile_fail,E0277
/// # use named_tensor::typed::NamedTensor;
/// # use named_tensor::{dim, dims, split_dims};
/// # dim!(Batch, Features, H, K);
/// # fn f(x: NamedTensor<dims![Batch, Features], 2>) {
/// // `Hidden` is not a dim of `x`.
/// let _: NamedTensor<dims![Batch, H, K], 3> = split_dims!(x, Hidden => [H, K], H = 4, K = 3);
/// # }
/// ```
pub fn split_dims<Src, Run, S, Out, Idx, const D: usize, const D_OUT: usize, K: Basic>(
    t: NamedTensor<S, D, K>,
    extents: &[usize],
) -> NamedTensor<Out, D_OUT, K>
where
    Src: DimName,
    Run: NameList,
    S: NameList + Rank + Contains<Src, Idx>,
    Out: NameList + Rank,
{
    let new = Run::names();
    assert_eq!(
        new.len(),
        extents.len(),
        "named-tensor: split of '{}' names {} dims but gives {} extents",
        Src::NAME,
        new.len(),
        extents.len(),
    );
    let axis = unique_axis(t.dim_names(), Src::NAME);
    let expected: usize = extents.iter().product();
    let mut sizes = t.sizes().to_vec();
    assert_eq!(
        sizes[axis],
        expected,
        "named-tensor: split of '{}' expects {} but that dim is {}",
        Src::NAME,
        fmt_product(extents),
        sizes[axis],
    );
    sizes.splice(axis..=axis, extents.iter().copied());
    let mut names = t.dim_names().to_vec();
    names.splice(axis..=axis, new);
    let sizes = to_array(sizes);
    NamedTensor::checked(t.into_inner().reshape(sizes), names)
}

/// Replace the adjacent run `Run` with the dim `Dst`, whose extent is their product.
///
/// Adjacency and order are positions, not type facts, so they are checked here;
/// that every dim of `Run` exists is a bound, so it is a compile error. The
/// `merge_dims!` macro is the spelling that reads like a shape.
///
/// ```compile_fail,E0277
/// # use named_tensor::typed::NamedTensor;
/// # use named_tensor::{dim, dims, merge_dims};
/// # dim!(Batch, H, K, Hidden);
/// # fn f(x: NamedTensor<dims![Batch, Hidden], 2>) {
/// // `H` and `K` are not dims of `x`.
/// let _: NamedTensor<dims![Batch, Hidden], 2> = merge_dims!(x, [H, K] => Hidden);
/// # }
/// ```
pub fn merge_dims<Run, Dst, S, Out, Idx, const D: usize, const D_OUT: usize, K: Basic>(
    t: NamedTensor<S, D, K>,
) -> NamedTensor<Out, D_OUT, K>
where
    Run: NameList + Subset<S, Idx>,
    Dst: DimName,
    S: NameList + Rank,
    Out: NameList + Rank,
{
    let run = Run::names();
    assert!(
        !run.is_empty(),
        "named-tensor: merge needs at least one dim"
    );
    let names = t.dim_names();
    let axis = names
        .windows(run.len())
        .position(|w| w == run.as_slice())
        .unwrap_or_else(|| {
            panic!("named-tensor: dims {run:?} are not adjacent in order in {names:?}")
        });
    let sizes = t.sizes();
    let merged: usize = sizes[axis..axis + run.len()].iter().product();
    let mut sizes = sizes.to_vec();
    sizes.splice(axis..axis + run.len(), [merged]);
    let mut names = names.to_vec();
    names.splice(axis..axis + run.len(), [Dst::NAME]);
    let sizes = to_array(sizes);
    NamedTensor::checked(t.into_inner().reshape(sizes), names)
}

/// The one axis called `name`. That it exists is a bound elsewhere; a repeated dim
/// would leave the choice open, and no type rules that out.
fn unique_axis(names: &[&'static str], name: &'static str) -> usize {
    let axis = find_axis(names, name);
    assert!(
        names.iter().filter(|n| **n == name).count() == 1,
        "named-tensor: dim '{name}' appears twice in {names:?}",
    );
    axis
}

fn fmt_product(extents: &[usize]) -> String {
    extents
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" × ")
}

fn to_array<const N: usize>(v: Vec<usize>) -> [usize; N] {
    let len = v.len();
    v.try_into()
        .unwrap_or_else(|_| panic!("named-tensor: {N} dims expected but the shape has {len}"))
}

/// Split one named dim into a run of named dims, extents given in that order.
///
/// ```ignore
/// let split: TokHead<Tok> =
///     split_dims!(x, Hidden => [Head, HeadDim], Head = 12, HeadDim = 32);
/// ```
#[macro_export]
macro_rules! split_dims {
    ($t:expr, $src:ident => [$($new:ident),+ $(,)?] $(, $extent:ident = $value:expr)* $(,)?) => {
        $crate::typed::ops::split_dims::<$src, $crate::dims![$($new),+], _, _, _, _, _, _>(
            $t,
            &[$($value),+],
        )
    };
}

/// Merge a run of adjacent named dims into one, by name.
///
/// ```ignore
/// let stream: Stream = merge_dims!(together, [Head, HeadDim] => Hidden);
/// ```
#[macro_export]
macro_rules! merge_dims {
    ($t:expr, [$($run:ident),+ $(,)?] => $dst:ident $(,)?) => {
        $crate::typed::ops::merge_dims::<$crate::dims![$($run),+], $dst, _, _, _, _, _, _>($t)
    };
}
