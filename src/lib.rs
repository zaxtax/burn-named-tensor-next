pub mod error;
pub mod slice;
pub mod typed;
pub mod untyped;

pub use error::DimMismatch;
pub use untyped::*;

// Re-export types needed by the `dim!` and `dims!` macros.
pub use typed::{DCons, DNil, DimName};

// Re-export types needed by the `s!` macro.
pub use slice::{DimIndex, DimSlice, IndexSpec, Slice, StrSlice};

/// Rewrite infix `+`, `-`, `*`, and `/` into the compile-time checked methods
/// of the same name.
///
/// The operators on `NamedTensor` can only check dim names at runtime, so this
/// attribute rewrites the operators in the annotated item to `add`, `sub`,
/// `mul`, and `div`, which reject a right-hand side dim that the left-hand side
/// does not have.
///
/// ```
/// use named_tensor::typed::NamedTensor;
/// use named_tensor::{checked_ops, dim, dims};
///
/// dim!(M, N);
///
/// #[checked_ops]
/// fn align(
///     a: NamedTensor<dims![M, N], 2>,
///     b: NamedTensor<dims![N], 1>,
/// ) -> NamedTensor<dims![M, N], 2> {
///     a + b
/// }
/// ```
///
/// A right-hand side dim that the left-hand side does not have is a compile
/// error that names the dim:
///
/// ```compile_fail,E0277
/// use named_tensor::typed::NamedTensor;
/// use named_tensor::{checked_ops, dim, dims};
///
/// dim!(M, N, K);
///
/// #[checked_ops]
/// fn align(
///     a: NamedTensor<dims![M, N], 2>,
///     b: NamedTensor<dims![K], 1>,
/// ) -> NamedTensor<dims![M, N], 2> {
///     a + b
/// }
/// ```
pub use named_tensor_macros::checked_ops;
