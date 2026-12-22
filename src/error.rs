//! The name mismatch reported by the fallible alignment entry points.

/// Two dim lists that were being matched against each other, and the dims that
/// had no counterpart.
///
/// [`NamedTensor::try_align_to`](crate::untyped::NamedTensor::try_align_to)
/// fails only on `extra`, because a target may name dims the tensor does not
/// have (they become size-1). Conversions that require the lists to match as
/// sets fail on either field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimMismatch {
    /// Dims the tensor has that the target does not use.
    pub extra: Vec<String>,
    /// Dims the target needs that the tensor does not have.
    pub missing: Vec<String>,
    /// The tensor's own dim list.
    pub actual: Vec<String>,
    /// The dim list it was matched against.
    pub target: Vec<String>,
}

fn tick(names: &[String]) -> String {
    names
        .iter()
        .map(|n| format!("`{n}`"))
        .collect::<Vec<_>>()
        .join(", ")
}

impl std::fmt::Display for DimMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.extra.is_empty() {
            write!(
                f,
                "dim {} is not in target `dims![{}]`",
                tick(&self.extra),
                self.target.join(", ")
            )?;
        }
        if !self.missing.is_empty() {
            if !self.extra.is_empty() {
                write!(f, "; ")?;
            }
            write!(
                f,
                "target dim {} is not in the dim list `dims![{}]`",
                tick(&self.missing),
                self.actual.join(", ")
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for DimMismatch {}
