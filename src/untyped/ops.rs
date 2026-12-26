use burn::prelude::*;
use std::collections::HashSet;

use super::tensor::NamedTensor;
use crate::DimMismatch;

pub(crate) fn axis_of(names: &[String], name: &str) -> usize {
    names
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("named-tensor: dim '{name}' not found in {names:?}"))
}

/// The one axis called `name`, since a repeated dim would leave the choice open.
pub(crate) fn unique_axis(names: &[String], name: &str) -> usize {
    let axis = axis_of(names, name);
    assert!(
        names.iter().filter(|n| *n == name).count() == 1,
        "named-tensor: dim '{name}' appears twice in {names:?}",
    );
    axis
}

pub(crate) fn perm_of(from: &[String], to: &[String]) -> Vec<usize> {
    to.iter().map(|n| axis_of(from, n)).collect()
}

pub(crate) fn permute_by<const D: usize>(t: Tensor<D>, perm: &[usize]) -> Tensor<D> {
    if perm.iter().enumerate().all(|(i, &p)| i == p) {
        return t;
    }
    let arr: [isize; D] = std::array::from_fn(|i| perm[i] as isize);
    t.permute(arr)
}

pub(crate) fn to_array<T, const D: usize>(v: Vec<T>) -> [T; D] {
    v.try_into().ok().expect("length mismatch")
}

fn union_names<const D_OUT: usize>(ln: &[String], rn: &[String]) -> Vec<String> {
    let in_l = |n: &String| ln.contains(n);
    let in_r = |n: &String| rn.contains(n);

    let out: Vec<String> = ln
        .iter()
        .filter(|n| in_r(n))
        .chain(ln.iter().filter(|n| !in_r(n)))
        .chain(rn.iter().filter(|n| !in_l(n)))
        .cloned()
        .collect();
    assert_eq!(
        out.len(),
        D_OUT,
        "binary op: union has {} dims, expected D_OUT={D_OUT}",
        out.len()
    );
    out
}

macro_rules! def_binop {
    ($name:ident, $verb:expr, $op:tt) => {
        #[doc = concat!("Element-wise ", $verb, " with union broadcasting. Inputs may differ in rank.")]
        pub fn $name<const DL: usize, const DR: usize, const D_OUT: usize>(
            lhs: NamedTensor<DL>,
            rhs: NamedTensor<DR>,
        ) -> NamedTensor<D_OUT> {
            let out = union_names::<D_OUT>(&lhs.names, &rhs.names);
            let l = align::<DL, D_OUT>(lhs.inner, &lhs.names, &out);
            let r = align::<DR, D_OUT>(rhs.inner, &rhs.names, &out);
            NamedTensor::from_parts(to_array(out), l $op r)
        }
    };
}

def_binop!(add, "add", +);
def_binop!(sub, "subtract", -);
def_binop!(mul, "multiply", *);
def_binop!(div, "divide", /);

pub(crate) fn align<const DI: usize, const DO: usize>(
    t: Tensor<DI>,
    from: &[String],
    to: &[String],
) -> Tensor<DO> {
    let missing: Vec<isize> = to
        .iter()
        .enumerate()
        .filter(|(_, n)| !from.contains(n))
        .map(|(i, _)| i as isize)
        .collect();
    let expanded: Tensor<DO> = t.unsqueeze_dims(&missing);

    let mut cur = Vec::with_capacity(DO);
    let mut src = 0;
    for (i, to_name) in to.iter().enumerate().take(DO) {
        if missing.contains(&(i as isize)) {
            cur.push(to_name.clone());
        } else {
            cur.push(from[src].clone());
            src += 1;
        }
    }
    permute_by(expanded, &perm_of(&cur, to))
}

pub trait IntoContract {
    fn into_contract(self) -> Vec<String>;
}
impl IntoContract for &str {
    fn into_contract(self) -> Vec<String> {
        vec![self.to_string()]
    }
}
impl IntoContract for &[&str] {
    fn into_contract(self) -> Vec<String> {
        self.iter().map(|s| s.to_string()).collect()
    }
}
impl<const N: usize> IntoContract for [&str; N] {
    fn into_contract(self) -> Vec<String> {
        self.iter().map(|s| s.to_string()).collect()
    }
}
impl IntoContract for Vec<String> {
    fn into_contract(self) -> Vec<String> {
        self
    }
}

/// Tensor contraction over one or more named dims. Ranks may differ.
/// See [`dot`] for the variant that derives the contracted dims from the names.
pub fn matmul<C: IntoContract, const DL: usize, const DR: usize, const D_OUT: usize>(
    lhs: NamedTensor<DL>,
    rhs: NamedTensor<DR>,
    contract: C,
) -> NamedTensor<D_OUT> {
    contract_impl(lhs, rhs, contract.into_contract(), "matmul")
}

fn contract_impl<const DL: usize, const DR: usize, const D_OUT: usize>(
    lhs: NamedTensor<DL>,
    rhs: NamedTensor<DR>,
    ks: Vec<String>,
    op: &'static str,
) -> NamedTensor<D_OUT> {
    let ln: Vec<String> = lhs.names.to_vec();
    let rn: Vec<String> = rhs.names.to_vec();

    for k in &ks {
        let kl = axis_of(&ln, k);
        let kr = axis_of(&rn, k);
        assert_eq!(
            lhs.inner.shape().to_vec()[kl],
            rhs.inner.shape().to_vec()[kr],
            "{op}: K='{k}' size mismatch",
        );
    }

    let is_k = |n: &str| ks.iter().any(|k| k == n);
    let in_r = |n: &str| rn.iter().any(|x| x == n);
    let in_l = |n: &str| ln.iter().any(|x| x == n);

    let batch: Vec<String> = ln.iter().filter(|n| !is_k(n) && in_r(n)).cloned().collect();
    let m: Vec<String> = ln
        .iter()
        .filter(|n| !is_k(n) && !in_r(n))
        .cloned()
        .collect();
    let nn: Vec<String> = rn
        .iter()
        .filter(|n| !is_k(n) && !in_l(n))
        .cloned()
        .collect();

    let lhs_tgt: Vec<String> = batch
        .iter()
        .chain(m.iter())
        .chain(ks.iter())
        .cloned()
        .collect();
    let rhs_tgt: Vec<String> = batch
        .iter()
        .chain(ks.iter())
        .chain(nn.iter())
        .cloned()
        .collect();

    let lp = permute_by(lhs.inner, &perm_of(&ln, &lhs_tgt));
    let rp = permute_by(rhs.inner, &perm_of(&rn, &rhs_tgt));

    let lp_shape = lp.shape().to_vec();
    let rp_shape = rp.shape().to_vec();
    let batch_sizes: Vec<usize> = lp_shape[..batch.len()].to_vec();
    let m_sizes: Vec<usize> = lp_shape[batch.len()..batch.len() + m.len()].to_vec();
    let k_sizes: Vec<usize> = lp_shape[batch.len() + m.len()..].to_vec();
    let n_sizes: Vec<usize> = rp_shape[batch.len() + ks.len()..].to_vec();

    let prod = |xs: &[usize]| xs.iter().product::<usize>();
    let (batch_prod, m_prod, k_prod, n_prod) = (
        prod(&batch_sizes),
        prod(&m_sizes),
        prod(&k_sizes),
        prod(&n_sizes),
    );

    let lhs3: Tensor<3> = lp.reshape([batch_prod, m_prod, k_prod]);
    let rhs3: Tensor<3> = rp.reshape([batch_prod, k_prod, n_prod]);
    let raw3: Tensor<3> = lhs3.matmul(rhs3);

    let out_names: Vec<String> = batch
        .iter()
        .chain(m.iter())
        .chain(nn.iter())
        .cloned()
        .collect();
    assert_eq!(
        out_names.len(),
        D_OUT,
        "{op}: surviving dims {out_names:?} do not fit D_OUT={D_OUT}",
    );
    let out_shape: [usize; D_OUT] = std::array::from_fn(|i| {
        if i < batch.len() {
            batch_sizes[i]
        } else if i < batch.len() + m.len() {
            m_sizes[i - batch.len()]
        } else {
            n_sizes[i - batch.len() - m.len()]
        }
    });
    let result: Tensor<D_OUT> = raw3.reshape(out_shape);

    NamedTensor::from_parts(to_array(out_names), result)
}

/// Contraction over whichever dim names both operands share, keeping the rest.
///
/// The contraction set is derived from the names rather than written down, so
/// `dot` is [`matmul`] with the contract list equal to the shared dims. Surviving
/// dims keep lhs order first, then rhs-only dims in rhs order.
///
/// The return type states the surviving rank: `NamedTensor<0>` (also spelled
/// [`ScalarTensor`](crate::untyped::ScalarTensor)) when every dim is shared, so
/// read it with `into_scalar::<E>()`; `NamedTensor<2>` for a matrix product; and
/// so on.
///
/// ```ignore
/// let s: ScalarTensor = dot(u, v);      // [I] × [I]
/// let o: NamedTensor<2> = dot(a, b);    // [M, K] × [K, N]
/// ```
pub fn dot<const DL: usize, const DR: usize, const D_OUT: usize>(
    lhs: NamedTensor<DL>,
    rhs: NamedTensor<DR>,
) -> NamedTensor<D_OUT> {
    let ks: Vec<String> = lhs
        .names()
        .iter()
        .filter(|n| rhs.names().contains(n))
        .cloned()
        .collect();
    contract_impl(lhs, rhs, ks, "dot")
}

fn reduce_impl<C, const D: usize, const D_OUT: usize>(
    t: NamedTensor<D>,
    dims: C,
    mut f: impl FnMut(Tensor<D>, usize) -> Tensor<D>,
) -> NamedTensor<D_OUT>
where
    C: IntoContract,
{
    let contract = dims.into_contract();
    assert_eq!(
        D_OUT + contract.len(),
        D,
        "reduce: D_OUT ({D_OUT}) must equal D ({D}) minus contracted dims ({})",
        contract.len()
    );
    let mut inner = t.inner;
    for d in &contract {
        inner = f(inner, axis_of(&t.names, d));
    }
    let out_names: Vec<String> = t
        .names
        .iter()
        .filter(|n| !contract.contains(n))
        .cloned()
        .collect();
    let shape = inner.shape().to_vec();
    let kept: Vec<usize> = t
        .names
        .iter()
        .enumerate()
        .filter(|(_, n)| !contract.contains(n))
        .map(|(i, _)| shape[i])
        .collect();
    let out_shape: [usize; D_OUT] = std::array::from_fn(|i| kept[i]);
    let prod: usize = out_shape.iter().product::<usize>().max(1);
    let flat: Tensor<1> = inner.reshape([prod]);
    NamedTensor::from_parts(to_array(out_names), flat.reshape(out_shape))
}

macro_rules! def_reduce {
    ($name:ident, $dim_op:ident) => {
        #[doc = concat!(stringify!($dim_op), "-reduce over the given dims.")]
        pub fn $name<C: IntoContract, const D: usize, const D_OUT: usize>(
            t: NamedTensor<D>,
            dims: C,
        ) -> NamedTensor<D_OUT> {
            reduce_impl::<C, D, D_OUT>(t, dims, |inner, axis| inner.$dim_op(axis))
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
        #[doc = concat!(stringify!($name), ": reduce over every dim, giving a rank-0 tensor.")]
        pub fn $name<const D: usize>(t: NamedTensor<D>) -> NamedTensor<0> {
            let dims = t.names.to_vec();
            $dims_op::<Vec<String>, D, 0>(t, dims)
        }
    };
}

def_reduce_all!(sum, sum_dims);
def_reduce_all!(max, max_dims);
def_reduce_all!(min, min_dims);
def_reduce_all!(prod, prod_dims);
def_reduce_all!(mean, mean_dims);

/// Argmax over `dim`. Returns a plain `Tensor<D_OUT, Int>` of indices.
pub fn argmax<const D: usize, const D_OUT: usize>(
    t: NamedTensor<D>,
    dim: &str,
) -> Tensor<D_OUT, burn::tensor::Int> {
    assert_eq!(D_OUT + 1, D, "argmax: D_OUT must equal D-1");
    let axis = axis_of(&t.names, dim);
    t.inner.argmax(axis).squeeze_dim(axis)
}

/// Permute dims to `new_order`.
pub fn permute<const D: usize>(t: NamedTensor<D>, new_order: [&str; D]) -> NamedTensor<D> {
    let from = t.names.to_vec();
    let to: Vec<String> = new_order.iter().map(|s| s.to_string()).collect();
    let fs: HashSet<&str> = from.iter().map(String::as_str).collect();
    let ts: HashSet<&str> = to.iter().map(String::as_str).collect();
    assert_eq!(
        fs, ts,
        "permute: new order {to:?} is not a permutation of {from:?}"
    );
    let inner = permute_by(t.inner, &perm_of(&from, &to));
    NamedTensor::from_parts(to_array(to), inner)
}

/// The dims of `from` that `to` does not have, and the dims of `to` that `from`
/// does not have.
pub(crate) fn name_mismatch(from: &[String], to: &[String]) -> DimMismatch {
    DimMismatch {
        extra: from.iter().filter(|n| !to.contains(n)).cloned().collect(),
        missing: to.iter().filter(|n| !from.contains(n)).cloned().collect(),
        actual: from.to_vec(),
        target: to.to_vec(),
    }
}

/// Align `t` to the target dim list `target`, permuting axes and adding size-1
/// dims for any target dim not present in `t`. Every dim of `t` must appear in
/// `target`; `target` may contain extra dims, which become size-1.
///
/// Fails if a dim of `t` is missing from `target`.
pub fn try_align_to<const D: usize, const D_OUT: usize>(
    t: NamedTensor<D>,
    target: [&str; D_OUT],
) -> Result<NamedTensor<D_OUT>, DimMismatch> {
    let from = t.names.to_vec();
    let to: Vec<String> = target.iter().map(|s| s.to_string()).collect();
    let mismatch = name_mismatch(&from, &to);
    if !mismatch.extra.is_empty() {
        return Err(mismatch);
    }
    let inner = align::<D, D_OUT>(t.inner, &from, &to);
    Ok(NamedTensor::from_parts(to_array(to), inner))
}

/// [`try_align_to`], panicking if a dim of `t` is missing from `target`.
pub fn align_to<const D: usize, const D_OUT: usize>(
    t: NamedTensor<D>,
    target: [&str; D_OUT],
) -> NamedTensor<D_OUT> {
    try_align_to(t, target).unwrap_or_else(|e| panic!("align_to: {e}"))
}

/// Align `t` to the dim list of `other`, permuting axes and adding size-1 dims
/// for any of `other`'s dims not present in `t`. `other` is borrowed only for
/// its names.
///
/// Fails if a dim of `t` is missing from `other`.
pub fn try_align_as<const D: usize, const DR: usize>(
    t: NamedTensor<D>,
    other: &NamedTensor<DR>,
) -> Result<NamedTensor<DR>, DimMismatch> {
    let target: [&str; DR] = std::array::from_fn(|i| other.names[i].as_str());
    try_align_to::<D, DR>(t, target)
}

/// [`try_align_as`], panicking if a dim of `t` is missing from `other`.
pub fn align_as<const D: usize, const DR: usize>(
    t: NamedTensor<D>,
    other: &NamedTensor<DR>,
) -> NamedTensor<DR> {
    try_align_as(t, other).unwrap_or_else(|e| panic!("align_as: {e}"))
}

/// Rename dim `old` to `new`.
pub fn rename<const D: usize>(mut t: NamedTensor<D>, old: &str, new: &str) -> NamedTensor<D> {
    let axis = axis_of(&t.names, old);
    t.names[axis] = new.to_string();
    t
}

/// Concatenate tensors along the existing dim `dim`. All inputs must share
/// the same dim *set*; each is permuted to the first tensor's order before
/// concatenation, so differing axis orders are tolerated. The output keeps
/// the first tensor's dim order.
///
/// Panics if `tensors` is empty, if a tensor is missing a dim, or if any
/// non-concat dim has mismatched sizes across inputs.
pub fn concat<const D: usize>(tensors: Vec<NamedTensor<D>>, dim: &str) -> NamedTensor<D> {
    let target = tensors[0].names.clone();
    let axis = axis_of(&target, dim);
    let inners: Vec<Tensor<D>> = tensors
        .into_iter()
        .map(|t| permute_by(t.inner, &perm_of(&t.names, &target)))
        .collect();
    NamedTensor::from_parts(target, Tensor::cat(inners, axis))
}

/// Stack tensors along a *new* dim `dim`, prepended to the front of the dim
/// list. All inputs must share the same dim *set*; each is permuted to the
/// first tensor's order first. `D_OUT` must equal `D + 1`.
///
/// Panics if `tensors` is empty, if a tensor is missing a dim, or if the
/// inputs' shapes differ.
pub fn stack<const D: usize, const D_OUT: usize>(
    tensors: Vec<NamedTensor<D>>,
    dim: &str,
) -> NamedTensor<D_OUT> {
    debug_assert_eq!(D_OUT, D + 1, "stack: D_OUT must equal D + 1");
    let target = tensors[0].names.clone();
    let inners: Vec<Tensor<D>> = tensors
        .into_iter()
        .map(|t| permute_by(t.inner, &perm_of(&t.names, &target)))
        .collect();
    let mut names = vec![dim.to_string()];
    names.extend(target);
    NamedTensor::from_parts(to_array(names), Tensor::stack::<D_OUT>(inners, 0))
}
