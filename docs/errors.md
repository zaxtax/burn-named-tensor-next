# What the compiler catches

## Mismatched dimensions in element-wise ops

```rust
dim!(M, N, P);

let a: NamedTensor<dims![M, N], 2> = ...;
let b: NamedTensor<dims![M, P], 2> = ...;

// ERROR: dim `P` is missing from the dim list
// (`IsUnionOf` needs the output `dims![M, N]` to cover both inputs)
let c: NamedTensor<dims![M, N], 2> = add(a, b);
```

## RHS-only dims in element-wise methods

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

## Dot product on different dims

```rust
dim!(Features, Time);

let u: NamedTensor<dims![Features], 1> = ...;
let v: NamedTensor<dims![Time], 1> = ...;

// ERROR: dim `Features` is missing from the dim list
// (`Ret = ScalarTensor` makes the output `DNil`, and `Features` is not shared
// with `v`; `Time` errors too)
let _: ScalarTensor = dot(u, v);
```

## Removing a dim that doesn't exist

```rust
let t: NamedTensor<dims![M, N], 2> = ...;

// ERROR: cannot remove dim `K`: it is not present in the dimension list
// (the `Ks` argument is a dim list, not a single dim)
let s = t.sum_dims::<dims![K], _, _>();
```

## Slicing by a dim the tensor doesn't have

```rust
let t: NamedTensor<dims![M, N], 2> = ...;

// ERROR: dim `K` is not present in this tensor's dimension list
let s = t.slice(s![K => 0..1]);
```

Positional specs are rejected outright: `s![0..2, 1..3]` is a compile
error telling you to bind each extent to a dim name, so slicing can never
silently target the wrong axis.

## Aligning to a target that drops a dim

```rust
let t: NamedTensor<dims![M, N], 2> = ...;

// ERROR: dim `M` is missing from the dim list
let out: NamedTensor<dims![N, K], 2> = align_to(t);
```

`align_to` / `align_as` can only permute and add size-1 dims, never drop one;
the `Subset` bound rejects any target that omits a source dim at compile time.

