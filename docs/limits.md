# Reshaping: the step a name cannot check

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

