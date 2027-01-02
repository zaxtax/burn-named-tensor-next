# named-tensor-typed

Type-level [named tensors](https://nlp.seas.harvard.edu/NamedTensor) for Rust, built on [burn](https://github.com/tracel-ai/burn). Dimension names are zero-sized marker types, and all constraints (which dims a tensor carries, how operations combine them, which dim to contract over) are enforced **at compile time** through trait bounds on type-level lists.

The idea of named tensor axes was popularized by [Sasha Rush's "Tensor Considered Harmful"](https://nlp.seas.harvard.edu/NamedTensor) (2019) and has appeared in [PyTorch named tensors](https://pytorch.org/docs/stable/named_tensor.html), [tsensor](https://github.com/parrt/tensor-sensor), and Haskell's [Naperian functors](https://www.cs.ox.ac.uk/people/jeremy.gibbons/publications/aplicative.pdf). This crate takes the approach even further: dimension constraints are checked entirely by the Rust type system, with zero runtime overhead for the naming layer itself.

## Core idea

Instead of tracking tensor axes by position (`Tensor<3>` with axis 0 = batch, axis 1 = sequence, etc.), each axis gets a named marker type. The compiler rejects programs that misuse dimensions: no runtime errors, no transposition bugs.

```rust
use named_tensor::typed::NamedTensor;
use named_tensor::{dim, dims};

dim!(Batch, SeqLen, Hidden);

// The type *is* the documentation:
let x: NamedTensor<dims![Batch, SeqLen, Hidden], 3> = NamedTensor::new(raw_tensor);
```

## Install

```toml
[dependencies]
named-tensor = "0.1"
burn = { version = "0.22", features = ["flex"] }
```

`flex` is burn's reference backend; use another backend feature if you prefer. This crate's `gpu` feature forwards to `burn/wgpu`, and `cuda` forwards to `burn/cuda`.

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

## What the compiler catches

- Contracting over a dim that is not shared, or naming a reduction dim the tensor does not carry.
- Adding a tensor with a dim the left-hand side does not have, in the checked `.add()` form.
- Naming a `Linear<In, Out>` input axis the tensor lacks, or passing a transposed weight.
- Normalizing a `LayerNorm<Norm>` over an axis the input does not carry.

Element-wise operators (`+`, `*`, and so on) check the same subset rule at runtime, because the compiler cannot infer the witness. They panic with the offending dim names instead of dropping an axis. The [error gallery](docs/errors.md) shows each rejection, and [Named layers](docs/named-layers.md) has the layer constraints.

## Documentation

The reference and design chapters are in [`docs/`](docs/README.md):

- [Named layers](docs/named-layers.md): `Linear` and `LayerNorm` in both APIs.
- [Operations and contracts](docs/reference.md): bounds and runtime checks.
- [Reshaping](docs/limits.md): `split_dims!`, `merge_dims!`, and why names stop here.
- [Error gallery](docs/errors.md): what each failed constraint looks like.
- [How the machinery works](docs/internals.md): `DCons`, index witnesses, `ReplaceFirst`.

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
