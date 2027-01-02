# How the type-level machinery works

## 1. Dimension markers via `DimName`

The `dim!` macro creates zero-sized types implementing `DimName`:

```rust
pub trait DimName {
    const NAME: &'static str;
}

dim!(Batch, SeqLen, Hidden);
// expands to:
// pub struct Batch;
// impl DimName for Batch { const NAME: &'static str = "Batch"; }
// ... etc.
```

These are [zero-sized types](https://doc.rust-lang.org/nomicon/exotic-sizes.html#zero-sized-types-zsts): they carry no runtime data and are erased during compilation.

## 2. Type-level dimension lists (`DCons` / `DNil`)

Dimension names are collected into a heterogeneous type-level list, analogous to [`frunk::HList`](https://docs.rs/frunk/latest/frunk/hlist/index.html), a Rust port of Haskell's [HList](https://hackage.haskell.org/package/HList) idiom for [heterogeneous collections at the type level](https://okmij.org/ftp/Haskell/HList-ext.pdf):

```rust
pub struct DNil;                          // empty list
pub struct DCons<H, T>(PhantomData<...>); // head + tail

// dims![Batch, SeqLen, Hidden] expands to:
// DCons<Batch, DCons<SeqLen, DCons<Hidden, DNil>>>
```

`Rank` is computed structurally: `DNil` has rank 0, each `DCons` adds 1. This connects the type-level list to burn's `const D: usize` generic.

## 3. The "frunk index trick" for overlapping impls

The key challenge: given `DCons<Batch, DCons<SeqLen, DNil>>`, how does the compiler know that `SeqLen` is contained in this list? A naive `Contains` trait would have overlapping impls (is `SeqLen` the head? or in the tail?).

The solution uses **index witness types** `Here` and `There<I>`, type-level [Peano numerals](https://en.wikipedia.org/wiki/Peano_axioms) (`Here` = zero, `There<I>` = successor). This is the same technique used by [frunk's index resolution](https://docs.rs/frunk/latest/frunk/indices/index.html):

```rust
pub struct Here;
pub struct There<I>(PhantomData<I>);

pub trait Contains<D, Idx> {}

// D is the head → index is Here
impl<D, T> Contains<D, Here> for DCons<D, T> {}

// D is in the tail → index is There<I>
impl<H, D, T, I> Contains<D, There<I>> for DCons<H, T>
where T: Contains<D, I> {}
```

The `Idx` parameter disambiguates the two impls. The compiler infers the index automatically: users never write `Here` or `There` directly. For `DCons<Batch, DCons<SeqLen, DNil>>`:
- `Contains<Batch, Here>`: Batch is at position 0
- `Contains<SeqLen, There<Here>>`: SeqLen is at position 1

If you try to use a dim that isn't in the list, **there is no valid `Idx` and compilation fails**.

`Covers` is the same ladder with the roles swapped: `Self` is the target dim
list and `D` is a dim that must survive into it. A separate trait so the error
names the list that is short, not the tensor that holds the dim.

## 4. `Remove`: type-level list deletion

```rust
pub trait Remove<D, Idx> { type Output; }
```

Removes a named dim from the list, producing a new list type. Used by `matmul` to express "the output has all dims from both inputs *except* the contracted dim":

```rust
// If SL = dims![M, K] and we Remove<K, _>, Output = dims![M]
```

## 5. `Subset` and `IsUnionOf`: broadcasting constraints

`add` needs to express: "the output dims are the union of the two inputs' dims." This is encoded as:

```rust
pub trait Subset<Out, Idx> {}   // every dim in Self is also in Out
pub trait IsUnionOf<SL, SR, Idx> {}  // Out ⊇ SL and Out ⊇ SR
```

The compiler checks that both inputs' dimension lists are subsets of the output's list. If you annotate the wrong output type, the subset check fails at compile time.

## 6. `ReplaceFirst`: zero-cost renaming

```rust
pub trait ReplaceFirst<Old, New, Idx> { type Output; }
```

Swaps one dim marker for another in the type-level list. The `rename` function uses this: it changes the type but emits zero machine code:

```rust
let s: NamedTensor<dims![Features], 1> = t.sum_dims::<dims![SeqLen], _, _>();
let h: NamedTensor<dims![Hidden], 1> = s.rename::<Features, Hidden, _>();
// No runtime work, just a type change. The new list is computed, so the
// method takes the two dim names and nothing else.
```

The right-anchored sibling needs neither an index nor a `Contains` bound:

```rust
pub trait ReplaceLast<New> { type Output: NameList + Rank; }
```

Its impls are told apart by the *tail's* constructor (`DNil` or `DCons`) instead
of the head, so the index trick from §3 is not needed and the call takes one
generic argument: `x.rename_last::<Features>()`. That is the end of a list a
positional API (a stock module, a `reshape`) points at, so it is what names the
result of one. It also resolves when a dim appears twice, where `ReplaceFirst`
has two applicable impls and the call is ambiguous.

## 7. `SliceSpec`: slice specs as type-level lists

Indexing reuses the same machinery. The `s!` macro builds slice specs as
heterogeneous cons lists, mirroring the dim lists themselves:

```rust
s![M => 0..2, N => 1..]
// has type: (DimSlice<M>, (DimSlice<N>, ()))
```

Applying a spec walks the list with the index trick from §3: each entry
requires `S: Contains<D, Idx>`, so a spec that names a dim the tensor
doesn't carry has no valid index and fails to compile. The axis *position*
is then resolved at runtime by name, which is what lets a single spec value
slice tensors with different dim orders. Dim-dropping operations
(`isel`, `isel_by`, `squeeze_dim`, `squeeze`) compute their output dim lists
with `Remove`/`RemoveAll` from §4, exactly like `sum_dims` and `mean_dims`.
`isel` takes the whole spec at once, so the same list machinery removes a
list of dims rather than one at a time.

