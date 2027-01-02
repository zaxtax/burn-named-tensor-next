# The named-tensor guide

The chapters that do not fit in the [project README](../README.md). The README
has the tour and the prior-art notes; these are the reference and design
chapters.

1. [Named layers](named-layers.md): `Linear` and `LayerNorm`, and the dims they require.
2. [Operations and their contracts](reference.md): bounds and runtime checks.
3. [Reshaping](limits.md): `split_dims!` and `merge_dims!`, the step a name cannot check.
4. [What the compiler catches](errors.md): the error gallery.
5. [How the type-level machinery works](internals.md): `DCons`, witnesses, and `ReplaceFirst`.

The reference chapters (2 and 3) are meant to be looked up. The internals
chapter (5) explains how the constraints are implemented; it is not needed to
use the crate.
