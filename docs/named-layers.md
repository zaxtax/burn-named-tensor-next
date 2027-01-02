# Named layers: `Linear` and `LayerNorm`

Both APIs have named versions of burn's two workhorse layers:
`named_tensor::typed::nn` carries the axes in the type, and
`named_tensor::untyped::nn` carries the same names as `Axis` values, each
pairing a name with the extent it was built for. Parameter storage stays burn's (`Param`s, `Module` derive, records, device moves), so
loading and saving are unchanged; the axis each layer acts on moves into the
layer.

## Typed

```rust
use named_tensor::typed::nn::{LayerNorm, Linear};
use named_tensor::{dim, dims};

dim!(Batch, SeqLen, Hidden, FF);

// Weight is dims![Hidden, FF], bias is dims![FF]: the constructor takes them named.
let up = Linear::<Hidden, FF>::init(384, 1536, true, &dev);

// The input must carry `Hidden`; the result's dim list is computed, not annotated.
let wide: NamedTensor<dims![Batch, SeqLen, FF], 3> = up.forward(x);

// LayerNorm names the dims it normalizes over, one or several.
let norm = LayerNorm::<dims![Hidden]>::init(&[384], 1e-12, true, &dev);
let normed: NamedTensor<dims![Batch, SeqLen, Hidden], 3> = norm.forward(x);
```

| Call | Constraint | What it means |
|---|---|---|
| `Linear::<In, Out>::from_named(w, b)` | `w: dims![In, Out]`, `b: dims![Out]` | The weight's axes are the two type parameters, so a transposed `[Out, In]` weight is a type error rather than a wrong result |
| `linear.forward(x)` | `S: Contains<In>` | There must be an `In` axis to project; a tensor without it does not compile |
| `linear.forward(x)` | result is `S` with `In` replaced by `Out` (`ReplaceFirst`) | Every other dim, and its position, passes through untouched; the output list is derived from that fact |
| `LayerNorm::<Norm>::from_named(g, b)` | `g`, `b` are `dims![Norm]` | The scale and shift have exactly the normalized dims, in that order |
| `norm.forward(x)` | `Norm: Subset<S>` | Every dim normalized over must be present; the result is `S`, so normalization renames and drops nothing |

`from_named` is where the type parameters bind to the stored axes.
`Linear::from_named` takes a weight already named `dims![In, Out]`, so the
transposed layout HuggingFace stores is rejected at the constructor.
`LayerNorm::from_named` takes gamma and beta over `Norm` and flattens them.
`init` builds parameters of the shapes the type parameters imply.

## Untyped

The untyped layers remember an `Axis` per dim: a name plus the extent the layer
was built for. `Linear::init` takes the input and output axes, and
`LayerNorm::init` takes the normalized axes. `from_named` reads the axes from the
weight or gamma instead. A tensor's axes are available as a view through
`NamedTensor::axes`, computed from its names and shape.

```rust
use named_tensor::untyped::nn::{Axis, LayerNorm, Linear};
use named_tensor::untyped::NamedTensor;

let up = Linear::init(Axis::new("Hidden", 384), Axis::new("FF", 1536), true, &dev);
let wide: NamedTensor<3> = up.forward(x);

let norm = LayerNorm::init(&[Axis::new("Hidden", 384)], 1e-12, true, &dev);
let normed: NamedTensor<3> = norm.forward(x);
```

`Linear::forward` checks that `in_axis` occurs exactly once at the configured
extent, that `out_axis` does not already occur on another axis, and that the
weight and bias extents agree with the axes. The result's names are the input's
with `in_axis` replaced by `out_axis`, in place. `LayerNorm::forward` checks
that every normalized axis occurs exactly once at its configured extent, that
the input's names are unique, and that gamma and beta hold the product of the
normalized extents. Its result keeps the input's names and order. Every failure
is a panic naming the layer and the dims.

`Linear::in_axis` and `Linear::out_axis` return the stored axes;
`LayerNorm::norm_axes` returns the normalized ones. The name-only accessors
`in_dim`, `out_dim`, and `norm_dims` are still available.

## Shared behavior

Neither layer requires its dims to be the last axes. `Linear` moves the input
dim to the end, applies the weight, and puts the output dim back in the slot the
input dim occupied; `LayerNorm` moves all normalized dims to the end as one
block, normalizes, and moves them back. So `Linear<Hidden, FF>` on
`dims![Batch, Hidden, SeqLen]` gives `dims![Batch, FF, SeqLen]` with no call-site
transpose, and `LayerNorm<dims![Head, HeadDim]>` normalizes over one or several
axes, which burn's own last-axis layer cannot express.

What a type cannot say is how wide a dim is, so sizes remain runtime values on
both sides: the typed layers take them as constructor arguments, and the
untyped layers store them in `Axis` values. On the untyped side that also lets
`LayerNorm` check each normalized dim's extent separately, so two axes whose
sizes are merely exchanged are rejected even when their product is unchanged.
The typed checks report by dim name, for example
`Linear<Hidden -> FF>: dim 'Hidden' has size 384, but the weight maps 512
inputs`. A tensor whose input already carries `Out` on another axis is
rejected, because the projection would leave two axes with the same name; a
tensor naming `In` twice fails to type-check at all, since
`Contains`/`ReplaceFirst` cannot tell the two axes apart. The same uniqueness
rules apply at runtime to `LayerNorm`'s dims, and to both layers on the
untyped side.
