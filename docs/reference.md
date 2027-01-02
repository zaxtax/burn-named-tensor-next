# Operations and their contracts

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
| `t.map_inner(f)` | `f: Tensor<D> -> Tensor<D>` | Runs `f` on the numbers and keeps the dim list: the seam for a stock `burn` module. That the axes did not move is the caller's claim; `Linear` and `LayerNorm` are the two cases where the claim is checked instead |
| `typed::Linear::forward(x)` | `S: Contains<In>`, `S: ReplaceFirst<In, Out>` | Projects the named `In` axis to `Out`, in place; every other dim passes through. See [Named layers](named-layers.md) |
| `typed::LayerNorm::forward(x)` | `Norm: Subset<S>` | Normalizes over the named dims `Norm` (one or several, any position); the result's dim list is unchanged |
| `untyped::Linear::forward(x)` | (runtime) | `in_axis` must occur once at its configured extent, `out_axis` must not occur elsewhere, and the weight and bias must agree with the axes; the result's names replace `in_axis` with `out_axis` in place |
| `untyped::LayerNorm::forward(x)` | (runtime) | Every axis in `norm_axes` must occur once in the input at its configured extent; gamma and beta must hold the product of those extents; the result's names are unchanged |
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

