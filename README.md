# named-tensor-typed

Type-level [named tensors](https://nlp.seas.harvard.edu/NamedTensor) for Rust, built on [burn](https://github.com/tracel-ai/burn). Dimension names are zero-sized marker types, and all constraints (which dims a tensor carries, how operations combine them, which dim to contract over) are enforced **at compile time** through trait bounds on type-level lists.

The idea of named tensor axes was popularized by [Sasha Rush's "Tensor Considered Harmful"](https://nlp.seas.harvard.edu/NamedTensor) (2019) and has appeared in [PyTorch named tensors](https://pytorch.org/docs/stable/named_tensor.html), [tsensor](https://github.com/parrt/tensor-sensor), and Haskell's [Naperian functors](https://www.cs.ox.ac.uk/people/jeremy.gibbons/publications/aplicative.pdf). This crate takes the approach even further: dimension constraints are checked entirely by the Rust type system, with zero runtime overhead for the naming layer itself.

## Core idea

Instead of tracking tensor axes by position (`Tensor<3>` with axis 0 = batch, axis 1 = sequence, etc.), each axis gets a named marker type. The compiler rejects programs that misuse dimensions: no runtime errors, no transposition bugs.

```rust
use named_tensor::{dim, dims};
use named_tensor::typed::NamedTensor;

dim!(Batch, SeqLen, Hidden);

// The type *is* the documentation:
let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> = NamedTensor::new(raw_tensor);
```

## Quick start

### Typed API: compile-time checked

Dimension names are zero-sized marker types. The compiler rejects mismatched dims before your code ever runs:

```rust
use burn::tensor::{Shape, Tensor};
use named_tensor::typed::{matmul, NamedTensor, ScalarTensor};
use named_tensor::{dim, dims, s};

dim!(Batch, SeqLen, Hidden, Vocab);

let dev = Default::default();

// Create named tensors: the type *is* the documentation
let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
    NamedTensor::new(Tensor::ones(Shape::new([2, 10, 64]), &dev));
let w: NamedTensor<dims![Hidden, Vocab], 2> =
    NamedTensor::new(Tensor::ones(Shape::new([64, 1000]), &dev));

// matmul contracts over `Hidden` (shared, not in output); result is dims![Batch, SeqLen, Vocab]
let logits: NamedTensor<dims![Batch, SeqLen, Vocab], 3> =
    matmul(x, w);

// Element-wise ops check that the rhs dims are a subset of the lhs dims,
// at compile time. Output keeps the lhs dim list; rhs is permuted/padded.
let bias: NamedTensor<dims![Vocab], 1> =
    NamedTensor::new(Tensor::zeros(Shape::new([1000]), &dev));
let out: NamedTensor<dims![Batch, SeqLen, Vocab], 3> =
    logits.add(bias);

// Index by name: slice keeps the dims, isel drops the ones it names
let recent = out.clone().slice(s![SeqLen => 5..10]);          // same type, SeqLen now 5
let head = out.clone().slice_by(SeqLen, 0..4);                // single-dim shorthand
let first: NamedTensor<dims![SeqLen, Vocab], 2> =
    out.clone().isel(s![Batch => 0]);                         // Batch gone from the type

// Reduce over named dims: the summed dims leave the type, the rest stays
let summed: NamedTensor<dims![Batch, Vocab], 2> =
    out.clone().sum_dims::<dims![SeqLen], _, _>();

// Reduce over every dim: nothing to name, so no turbofish, and the result is rank 0
let total: ScalarTensor = out.clone().sum();
let n: f32 = total.into_scalar(); // one device read; the element type is chosen here

// Write to named regions: fill with a scalar, or assign another tensor
let masked = out.slice_fill(s![SeqLen => 5..10], 0.0);
let patched = masked.slice_assign(s![SeqLen => 5..10], recent);
```

### Untyped API: runtime checked

The same operations with `&str` dim names, checked at runtime. Useful when dim names are only known at runtime, or as a gentler on-ramp:

```rust
use burn::tensor::{Shape, Tensor};
use named_tensor::s;
use named_tensor::untyped::*;

let dev = Default::default();

let x = NamedTensor::<3>::new(
    ["Batch", "SeqLen", "Hidden"],
    Tensor::ones(Shape::new([2, 10, 64]), &dev),
);
let w = NamedTensor::<2>::new(
    ["Hidden", "Vocab"],
    Tensor::ones(Shape::new([64, 1000]), &dev),
);

let logits: NamedTensor<3> = matmul(x, w, "Hidden");
let bias = NamedTensor::<1>::new(
    ["Vocab"],
    Tensor::zeros(Shape::new([1000]), &dev),
);
let out: NamedTensor<3> = logits + bias;

// Index by name at runtime: slice keeps the dims, squeeze drops a size-1 dim
let recent = out.clone().slice(s!["SeqLen" => 5..10]);
let head = out.clone().slice_by("SeqLen", 0..4);
let first: NamedTensor<2> = out.clone().slice_by("Batch", 0..1).squeeze();

// Reduce over named dims: strings in, surviving rank in the annotation
let summed: NamedTensor<2> = sum_dims(out.clone(), "SeqLen");

// Reduce over every dim: no arguments, rank-0 result
let total: ScalarTensor = out.clone().sum();
let n: f32 = total.into_scalar(); // one device read; the element type is chosen here

// Write to named regions; slice_assign aligns `values` axes by dim name
let masked = out.slice_fill(s!["SeqLen" => 5..10], 0.0);
let patched = masked.slice_assign(s!["SeqLen" => 5..10], recent);
```

### Typed vs. untyped

The two APIs share the same high-level operations, but they are **not**
interchangeable. The untyped module has no type-level dimension information, so
nothing is checked at compile time and the surviving rank is always stated in
the annotation. Where the names do not determine the operation (`matmul`,
reductions), the dims must also be supplied explicitly at runtime; `dot`
derives its contraction set from the shared names, exactly as the typed side
does.

| Capability | Typed (`named_tensor::typed`) | Untyped (`named_tensor`) |
|---|---|---|
| **Struct** | `NamedTensor<S, D, K = Float>`: dim list `S` is in the type, `K` is burn's kind | `NamedTensor<D>`: dims stored as strings at runtime |
| **Import** | `use named_tensor::typed::*;` | `use named_tensor::untyped::*;`; also re-exported at the crate root for `use named_tensor::*;` |
| **`matmul`** | Contracted dims inferred from the return-type annotation | Contracted dim(s) passed explicitly: `matmul(x, w, "Hidden")` |
| **`dot`** | Contracts every shared dim name; return type selects `ScalarTensor` or `NamedTensor` | Same rule; surviving rank stated in the annotation: `let s: ScalarTensor = dot(u, v)`, `let o: NamedTensor<2> = dot(a, b)` |
| **`sum_dims`** | Reduced dims named in the turbofish, output list computed by `RemoveAll`: `t.sum_dims::<dims![SeqLen], _, _>()` | Explicit string: `sum_dims(t, "SeqLen")` |
| **`mean_dims`** | Reduced dims named in the turbofish, output list computed by `RemoveAll`: `t.mean_dims::<dims![SeqLen], _, _>()` | Explicit argument to the method: `t.mean_dims(["SeqLen"])` |
| **`sum`, `mean`, `max`, `min`, `prod`** | Every dim at once, nothing to annotate: `sum(t)` / `t.sum()` gives a `ScalarTensor` | Every dim at once: `sum(t)` / `t.sum()` gives `NamedTensor<0>` |
| **`squeeze`** | Dims to drop named explicitly: `t.squeeze::<dims![Batch], _, _, 2>()`, or one at a time with `t.squeeze_dim(Batch)` | Drops all size-1 dims: `t.squeeze::<2>()`, or one by name: `t.squeeze_dim("Batch")` |
| **`slice`** | Spec dims compile-checked: `t.slice(s![SeqLen => 5..10])` | String keys, runtime-checked: `t.slice(s!["SeqLen" => 5..10])` |
| **`isel_by`** | Output dim list computed by `Remove`: `t.isel_by(SeqLen, -1)` | Output rank annotated: `let r: NamedTensor<2> = t.isel_by("SeqLen", -1)` |
| **`isel`** | One spec, output list computed by `RemoveAll`: `t.isel(s![Batch => 0, SeqLen => -1])` | Not implemented; `s!["Batch" => 0]` narrows to extent 1, so a drop is `slice` + `squeeze` |
| **`split_dims`, `merge_dims`** | `split_dims!(x, Hidden => [H, K], H = 4, K = 3)` and `merge_dims!(x, [H, K] => Hidden)`, with the source dim checked by a bound | Same computation, no bound: `x.split_dims::<3, _>("Hidden", [("H", 4), ("K", 3)])` and `x.merge_dims::<2, _>(["H", "K"], "Hidden")` |

The kind parameter has a default, so `NamedTensor<S, D>` means floats and every
spelling from before this existed still resolves. A dim list and its rank are
the same fact whatever the numbers are, and burn already parameterises its own
`Tensor<D, K>` the same way, so the names reach tensors of ids as well:

```rust,ignore
type Ids = NamedTensor<dims![Batch, SeqLen], 2, Int>;
type Keep = NamedTensor<dims![Batch, SeqLen], 2>;

let keep: Keep = ids.map_inner(|t| t.not_equal_elem(0).float());
```

`map_inner` keeps the dim names and may change the kind, since a conversion does
not move an axis. Changing the rank is still a seam, as it is for floats. The
methods that add, multiply or reduce live in one block on the default kind, so
an `Int` named tensor can be built, read, printed and converted, but not added
or reduced. Burn would allow most of that on ids too; splitting the block by
kind is the next step, not something this change already does.

Element-wise arithmetic has four entry points in the typed module, trading
annotation cost against how much the compiler can prove:

| Form | Dims checked |
|---|---|
| `t.add(rhs)` / `.sub()` / `.mul()` / `.div()` | rhs dims must be a subset of `t`'s dims, **at compile time** (`Subset`) |
| `t + rhs` (and `-`, `*`, `/`) | same rule, **at runtime**: panics naming the offending dim and the output list to write |
| `add(lhs, rhs)` (free function) | output must contain both inputs' dims, at compile time |
| `t * 2.0` (and `+`, `-`, `/` with a scalar) | nothing to check: a scalar has no dims, so the dim list passes through untouched |

Operators and methods differ only in *when* the subset relation is proved. Both
align the rhs into the lhs dim list by name, and both use the lhs dim list as
the output. `t.add(rhs)` proves the subset at compile time; `t + rhs` cannot,
because the witness would be an unconstrained impl parameter (`E0207`), so it
rejects a rhs-only dim with a panic instead of silently dropping it, reports a
size clash by dim name (`dim B: lhs 2, rhs 3`) rather than by axis position, and
names the output list that would have made the expression legal. Use `+` when
you write the expression by hand, `.add()` when you want the compiler to prove
the dims, and the free functions when the output should hold dims from both
sides.

The free-function check is containment, not an exact union: an annotated output
is also allowed to introduce a dim that appears in neither input, which then
becomes a size-1 axis rather than an error.

Scalar operands are the exception to all of the above: `t * 2.0` has no rhs dims to
align, so it is the one operator form with no witness, no runtime check and no
possible panic. The scalar type is generic over burn's `ElementConversion`, so
`f32`, `f64`, `i32`, `i64`, `u32` and `u64` all work against any tensor dtype.

## A real model, not just shapes

`examples/minilm_encoder.rs` runs `sentence-transformers/all-MiniLM-L6-v2` end to
end: WordPiece tokenization, six BERT layers, masked mean pooling, and a cosine
similarity search over a dozen sentences. The weights load into stock `burn::nn`
modules, so the named layer only ever sees the forward pass.

```sh
examples/fetch_minilm.sh     # about 91 MB into models/
cargo run --release --example minilm_encoder
cargo run --release --example minilm_encoder --features gpu   # on a GPU
```

Its 4 × 12 similarity matrix agrees with `sentence-transformers` to `2e-7`, which
is float32 noise. The same forward pass written with plain positional `Tensor`s
lands within `4e-7` of it and costs the same. Timed on 24 cores, both versions
in one binary sharing the loaded weights, same inputs, median of a warm run:

| tokens | named (ms) | plain burn (ms) | torch (ms) |
| -----: | ---------: | --------------: | ---------: |
| 8 (one sentence) | 7.2 | 7.2 | 1.3 |
| 144 (the demo) | 17.7 | 16.8 | 3.5 |
| 512 | 93 | 93 | 14 |
| 2048 | 203 | 200 | 44 |

The torch column is the best of several thread counts, because it varies more
across them than the first two columns vary against each other. Phase by phase
the layer measures the same either way (the projections, the two matmuls, the
softmax, the feed-forward block, both norms, the pooling, all within a few
percent), so what is left is drift within a run rather than anything the names
do.

What the table will not tell you on its own is how much of a naive A/B at these
sizes is allocator state. burn's ndarray backend allocates multi-megabyte
temporaries per op, and whether glibc serves them from `mmap` or the heap swings
either implementation by 20 to 25%, in whichever direction the process happened
to warm up: the same pair of programs, unchanged, put the named version 21%
ahead in one session and 22% behind in the next. `MALLOC_MMAP_MAX_=0` removes the
mmap churn and leaves the numbers above.

The engine is the loud term, not the dims. torch runs the 2048-token batch four
times faster than burn's ndarray backend at the same thread count, because it
links MKL and burn's CPU backend is a reference implementation. Named dims are a
compile-time check and do not decide the speed of anything here.

### On a GPU

Nothing in the crate names a backend. burn 0.22 tensors are backend-erased and
`Device` is a dispatch enum, so the same example runs on a GPU after turning on a
backend feature and changing nothing else. Same binary, same inputs, warm
medians: burn's numbers copy the result back to the host every iteration, torch's
are CUDA-event timings over a hundred iterations.

| tokens | CPU `flex` | Vulkan `wgpu` | CUDA | torch CUDA fp32 | torch CUDA bf16 |
| -----: | ---------: | ------------: | ---: | --------------: | ---------------: |
| 8 | 8.2 | 2.8 | 2.4 | 0.88 | 0.98 |
| 144 | 18.1 | 3.2 | 2.7 | 0.97 | 1.06 |
| 512 | 134 | 5.0 | 2.4 | 1.95 | 1.02 |
| 2048 | 267 | 13.1 | 4.1 | 5.35 | 1.46 |

All six columns are milliseconds for the same six layers and the same inputs, on
an RTX 5090 Laptop; the torch columns are `transformers` 4.57 with torch 2.10,
timed with CUDA events, fp32 without TF32. torch's eager fp32 wins at every size
but the largest, where burn is 30% ahead; `torch.compile` in fp32 lands on 1.60
and 4.06 on the last two rows, so a fused torch is level with burn rather than
ahead. bf16 is the big lever and burn has no equivalent here, since the example
loads fp32 weights.

The same comparison against a hand-written positional version of this example,
rather than against torch, shows no difference at all. With both implementations
in one process, 31 iterations each and the order of the pair flipped in a second
pass, the fastest pass at 2048 tokens is 4.41-4.57 ms for the named code against
4.37-4.55 ms for the positional one, and at 512 tokens 1.90-2.00 against
1.89-1.99. That is the expected result: the names exist only in the type system,
so both compile to the same sequence of kernels. A single cross-process run
easily invents a 2% difference out of drift, which is what this measurement did
before it was paired.

The reason the small rows are flat is dispatch, not arithmetic. Submitting one
kernel costs 15 µs for a 12 × 384 matmul and 11 µs for an elementwise add through
cubecl, against 4.6 and 2.9 through torch, and the forward pass is roughly 150
kernel launches: 2.3 ms of floor for burn against 0.7 ms for torch, which is the
gap in the table at 8 to 512 tokens. At 2048 tokens the arithmetic finally exceeds
it and the two engines converge.

```sh
cargo run --release --example minilm_encoder --features gpu           # Vulkan
CUDA_PATH=… cargo run --release --example minilm_encoder --features cuda
```

Both are crate features that only forward to burn's own (`gpu = ["burn/wgpu"]`,
`cuda = ["burn/cuda"]`), so neither line is a code change. The Vulkan build is
self-contained. The CUDA build needed two fixes here, and neither is an LLVM
upgrade:

* `pliron-llvm 0.19` imports `LLVM_InitializeAll*` unconditionally, while
  `llvm-sys 231.0.6` started gating those declarations behind
  `disable-alltargets-init`, a feature `cubecl-llvm` turns on. Pinning
  `llvm-sys` to `231.0.0` (what `Cargo.lock` carries) resolves it: in that
  release the feature is a no-op and the wrappers are always compiled. This is a
  version skew between two crates, so `cargo update -p llvm-sys` will undo it.
* The kernels call `erf` and `exp`, so cubecl needs
  `nvvm/libdevice/libdevice.10.bc` and there is no system CUDA install here, so
  `CUDA_PATH` points at a directory holding it. The copy inside torch's `triton`
  works; without it the first kernel that is not already in cubecl's cache fails
  with "libdevice.10.bc was not found".

Neither fix is about the machine's LLVM, because the CUDA path uses none. cubecl
hands `llvm-sys` the `no-llvm-linking` feature, and with that set its build script
returns before it ever looks for `llvm-config`: the LLVM 18/19 installed here was
never consulted, and there is nothing to upgrade. Kernels are compiled through
`nvrtc` at run time instead, which is why the only toolkit piece needed is
`libdevice.10.bc`.

The other thing to know before timing any of it is kernel compilation. A wgpu
backend JITs a shader per operation and the first pass over the encoder takes
about 16 s; CUDA takes about 0.4 s. A single naive run therefore looks far slower
than steady state on either, which is why the example warms up for three passes
before printing its timing line. Accuracy moves with the backend too, and only in
the last digits: reordered float32 sums leave the similarities a few `1e-6` apart,
while the printed rankings come out the same on either backend.

## How the type-level machinery works

### 1. Dimension markers via `DimName`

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

### 2. Type-level dimension lists (`DCons` / `DNil`)

Dimension names are collected into a heterogeneous type-level list, analogous to [`frunk::HList`](https://docs.rs/frunk/latest/frunk/hlist/index.html), a Rust port of Haskell's [HList](https://hackage.haskell.org/package/HList) idiom for [heterogeneous collections at the type level](https://okmij.org/ftp/Haskell/HList-ext.pdf):

```rust
pub struct DNil;                          // empty list
pub struct DCons<H, T>(PhantomData<...>); // head + tail

// dims![Batch, SeqLen, Hidden] expands to:
// DCons<Batch, DCons<SeqLen, DCons<Hidden, DNil>>>
```

`Rank` is computed structurally: `DNil` has rank 0, each `DCons` adds 1. This connects the type-level list to burn's `const D: usize` generic.

### 3. The "frunk index trick" for overlapping impls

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

### 4. `Remove`: type-level list deletion

```rust
pub trait Remove<D, Idx> { type Output; }
```

Removes a named dim from the list, producing a new list type. Used by `matmul` to express "the output has all dims from both inputs *except* the contracted dim":

```rust
// If SL = dims![M, K] and we Remove<K, _>, Output = dims![M]
```

### 5. `Subset` and `IsUnionOf`: broadcasting constraints

`add` needs to express: "the output dims are the union of the two inputs' dims." This is encoded as:

```rust
pub trait Subset<Out, Idx> {}   // every dim in Self is also in Out
pub trait IsUnionOf<SL, SR, Idx> {}  // Out ⊇ SL and Out ⊇ SR
```

The compiler checks that both inputs' dimension lists are subsets of the output's list. If you annotate the wrong output type, the subset check fails at compile time.

### 6. `ReplaceFirst`: zero-cost renaming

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

### 7. `SliceSpec`: slice specs as type-level lists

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

## What the compiler catches

### Mismatched dimensions in element-wise ops

```rust
dim!(M, N, P);

let a: NamedTensor<dims![M, N], 2> = ...;
let b: NamedTensor<dims![M, P], 2> = ...;

// ERROR: dim `P` is missing from the dim list
// (`IsUnionOf` needs the output `dims![M, N]` to cover both inputs)
let c: NamedTensor<dims![M, N], 2> = add(a, b);
```

### RHS-only dims in element-wise methods

```rust
let a: NamedTensor<dims![Batch, SeqLen], 2> = ...;
let b: NamedTensor<dims![SeqLen, Hidden], 2> = ...;

// ERROR: dim `Hidden` is missing from the dim list
// (`Covers<Hidden, _>` is not implemented for `DNil`, i.e. for
// dims![Batch, SeqLen]): `a.add(b)` is checked against `a`'s dims, not guessed
let c = a.add(b);

// The operator form compiles but panics, naming both dim lists and pointing
// at `.add()`, instead of silently dropping `Hidden`:
// let c = a + b;
```

### Dot product on different dims

```rust
dim!(Features, Time);

let u: NamedTensor<dims![Features], 1> = ...;
let v: NamedTensor<dims![Time], 1> = ...;

// ERROR: dim `Features` is missing from the dim list
// (`Ret = ScalarTensor` makes the output `DNil`, and `Features` is not shared
// with `v`; `Time` errors too)
let _: ScalarTensor = dot(u, v);
```

### Removing a dim that doesn't exist

```rust
let t: NamedTensor<dims![M, N], 2> = ...;

// ERROR: cannot remove dim `K`: it is not present in the dimension list
// (the `Ks` argument is a dim list, not a single dim)
let s = t.sum_dims::<dims![K], _, _>();
```

### Slicing by a dim the tensor doesn't have

```rust
let t: NamedTensor<dims![M, N], 2> = ...;

// ERROR: dim `K` is not present in this tensor's dimension list
let s = t.slice(s![K => 0..1]);
```

Positional specs are rejected outright: `s![0..2, 1..3]` is a compile
error telling you to bind each extent to a dim name, so slicing can never
silently target the wrong axis.

### Aligning to a target that drops a dim

```rust
let t: NamedTensor<dims![M, N], 2> = ...;

// ERROR: dim `M` is missing from the dim list
let out: NamedTensor<dims![N, K], 2> = align_to(t);
```

`align_to` / `align_as` can only permute and add size-1 dims, never drop one;
the `Subset` bound rejects any target that omits a source dim at compile time.

## Operations and their type-level contracts

| Operation | Constraint | What it means |
|-----------|-----------|---------------|
| `add(lhs, rhs)` | `Out: IsUnionOf<SL, SR>` | Output dims must be the union of both inputs |
| `t.add(rhs)` | `SR: Subset<S>` | rhs dims must all be in `t`'s dims; output keeps `S` |
| `lhs + rhs` | (runtime) | Same rule as `t.add(rhs)`, checked at runtime: panics on a rhs-only dim |
| `t + 1.0` / `-` / `*` / `/` | `E: ElementConversion` | Element-wise against a scalar. Total: no name alignment, no runtime check, output dims unchanged. Any of burn's scalar types converts to the tensor's dtype |
| `matmul(lhs, rhs)` | `SL: NameList`, `SR: NameList`, `Ret: IntoNamedResult` | Shared dims not in output are contracted; shared dims in output are batched. Supports multi-dim contraction and a `ScalarTensor` return for full contraction |
| `dot(a, b)` | `SL: Exclusive<SR, Out>`, `SR: Exclusive<SL, Out>` | All shared dims are contracted; result driven by return type (`ScalarTensor` or `NamedTensor`) |
| `t.sum_dims::<Ks>()` | `S: RemoveAll<Ks, Output=Out>` | The reduced dims must all exist; output type has them removed, so it is computed rather than named. Shared by `mean_dims`, `max_dims`, `min_dims`, `prod_dims` |
| `sum(t)` / `t.sum()` | `S: RemoveAll<S, Output=DNil>` | Reduces every dim, giving a `ScalarTensor`. Shared by `mean`, `max`, `min`, `prod` |
| `t.rename::<Old, New>()` | `S: Contains<Old>`, `S: ReplaceFirst<Old, New, Output=Out>` | Old dim must exist; output type has it swapped in place, so the new list is computed |
| `t.rename_last::<New>()` | `S: ReplaceLast<New, Output=Out>` | Swaps the last dim, with no index argument and no `Contains` check; the only rename that resolves when a dim appears twice |
| `t.map_inner(f)` | `f: Tensor<D> -> Tensor<D>` | Runs `f` on the numbers and keeps the dim list: the seam for a stock `burn` module. That the axes did not move is the caller's claim |
| `t.sizes()` | (none) | Axis lengths in order, `[usize; D]`, the named `shape().to_vec()` |
| `t.to_data()` / `t.into_data()` | (none) | burn's `TensorData`, borrowed or consumed |
| `t.to_vec::<E>()` | (none) | Host `Vec<E>` in row-major order; panics naming the dims if the stored dtype is not `E` |
| `align_to(t)` | `S: Subset<Out>` | Every dim of `t` must be in the target `Out`; extra target dims become size-1 (named `unsqueeze` + `permute`) |
| `align_as(t, other)` | `S: Subset<SR>` | Align `t` to `other`'s dim list; extra dims become size-1 |
| `t.slice(spec)` | per entry: `S: Contains<D>` | Every dim in the spec must exist; rank and dim list unchanged |
| `t.isel_by(D, i)` | `S: Contains<D>`, `S: Remove<D, Output=Out>` | Indexed dim must exist; output type has it removed |
| `t.isel(s![D => 0, …])` | per entry: `S: Contains<D>`, then `S: RemoveAll<Spec::Dims, Output=Out>` | Indexes several dims at once and removes all of them; output list computed from the spec. Integer entries only: a range entry builds a `DimSlice`, which `isel` rejects |
| `t.squeeze_dim(D)` | `S: Contains<D>`, `S: Remove<D, Output=Out>` | Dim must exist (and be size 1 at runtime); output type has it removed |
| `t.squeeze::<Ks>()` | `S: RemoveAll<Ks, Output=Out>` | Listed dims must exist (and be size 1 at runtime); output type has them removed |
| `split_dims!(t, D => [A, B], A = 2, B = 3)` | `S: Contains<D>` | `D` must be a dim of `t`. The sizes are values, so their product is checked at runtime against `D`'s size, and the list the macro computes against the annotated `Out` |
| `merge_dims!(t, [A, B] => D)` | every dim of the run: `Run: Subset<S>` | Fuses an adjacent run into one dim, of size equal to the product; adjacency and order are positions, so they are runtime checks |

Slice specs are name-bound by construction: positional specs like
`s![0..16, 5..10]` are rejected at compile time, so a slice can never
silently target the wrong axis.

## Reshaping: the step a name cannot check

Permuting and broadcasting are name operations, and so are reductions. Splitting
one axis into two or fusing several into one is not: the rank changes, and the new
dims' sizes are in no name (`Hidden` does not say `12 × 32`). Two macros state the
new shape, and check the parts a type cannot:

```rust
// [Batch, SeqLen, Hidden] -> [Batch, SeqLen, Head, HeadDim]
let split: NamedTensor<dims![Batch, SeqLen, Head, HeadDim], 4> =
    split_dims!(x, Hidden => [Head, HeadDim], Head = 12, HeadDim = 32);
// [Batch, SeqLen, Head, HeadDim] -> [Batch, SeqLen, Hidden]
let merged: NamedTensor<dims![Batch, SeqLen, Hidden], 3> =
    merge_dims!(split, [Head, HeadDim] => Hidden);
```

The sizes are values, so they cannot be type facts. What a name can state is stated
by a bound: `split_dims!` requires its source dim to be in the tensor's list and
`merge_dims!` requires every dim of its run, so a mistyped or absent dim is a compile
error naming it. What is left is checked at runtime: `split_dims!` multiplies the
sizes and asserts the product is the source's size, both macros
compare the list they compute against the annotation on the `let` (so a transposed
pair like `[HeadDim, Head]` is rejected), and `merge_dims!` checks that the run it
was given is adjacent and in the order written. `examples/minilm_encoder.rs` uses
both, for its head split and its head merge.

## How this differs from prior work

Most existing approaches to compile-time tensor safety rely on **dependent type systems** (Haskell's `DataKinds`/type families, Idris, Coq). This crate works on **stable Rust** with no language extensions, no procedural macros, and no dependent types. It encodes dimension names as zero-sized marker types and resolves overlapping trait impls via the frunk index trick.

- **[TensorSafe](https://dl.acm.org/doi/10.1145/3355378.3355379)** (Cedroni & Uchoa, SBLP 2019; [Hackage](https://hackage.haskell.org/package/tensor-safe)): validates DNN layer shapes at compile time in Haskell using `DataKinds` and type families. Operates on *positional* shapes (`'[28, 28, 1]`), not named dimensions, and targets network architecture validation rather than individual tensor operations.
- **[Hasktorch typed tensors](https://hasktorch.github.io/tutorial/07-typed-tensors.html)** ([repo](https://github.com/hasktorch/hasktorch)): lifts shape, dtype, and device into Haskell's type system via `DataKinds`. Shapes are positional `Nat` lists, not named axes. Requires GHC extensions (`DataKinds`, `TypeFamilies`, `GADTs`) that have no Rust equivalent.
- **[Gradual Tensor Shape Checking](https://arxiv.org/abs/2203.08402)** (Castagna et al., ESOP 2023): proves that general tensor shape inference is *undecidable* and proposes a gradual typing approach: infer what you can statically, insert dynamic checks for the rest. This crate sidesteps undecidability by requiring the user to annotate output dimension lists explicitly; the compiler then *verifies* the annotation rather than inferring it.
- **[torchtyping](https://github.com/patrick-kidger/torchtyping)** (Kidger): Python runtime annotations for tensor shape, dtype, and axis names. Checks happen at runtime via `typeguard`; errors are caught during execution, not compilation.

## See also

- [Tensor Considered Harmful](https://nlp.seas.harvard.edu/NamedTensor): Sasha Rush's original named tensor manifesto (2019)
- [PyTorch Named Tensors](https://pytorch.org/docs/stable/named_tensor.html): runtime named dimensions in PyTorch
- [Naperian Functors](https://www.cs.ox.ac.uk/people/jeremy.gibbons/publications/aplicative.pdf): Gibbons (2016), the Haskell-side theory of shape-indexed containers
- [frunk](https://github.com/lloydmeta/frunk): the Rust HList library whose index trick this crate adapts
- [typenum](https://docs.rs/typenum): type-level arithmetic in Rust, a complementary approach to compile-time dimension checking
- [Strongly Typed Heterogeneous Collections](https://okmij.org/ftp/Haskell/HList-ext.pdf): Kiselyov, Lammel, Schupke (2004), the foundational HList paper
