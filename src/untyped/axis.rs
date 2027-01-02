//! A dim name paired with the extent it has in a tensor or layer.
//!
//! This is a description, not a stored part of [`NamedTensor`](super::NamedTensor).
//! A tensor's extents stay in burn's `Tensor`; [`crate::untyped::NamedTensor::axes`] reads them
//! out on demand. Layers store `Axis` values because their parameters are flat
//! and the layer must remember the extents it was built for.

use std::fmt;

/// A named axis: a dim name and its extent.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Axis {
    /// The dim name, such as `"Hidden"`.
    pub name: String,
    /// The extent along that dim.
    pub size: usize,
}

impl Axis {
    /// Pair a dim name with its extent.
    pub fn new(name: impl Into<String>, size: usize) -> Self {
        Self {
            name: name.into(),
            size,
        }
    }

    /// The dim name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The extent along the dim.
    pub fn size(&self) -> usize {
        self.size
    }
}

impl fmt::Display for Axis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}({})", self.name, self.size)
    }
}

impl<S: Into<String>> From<(S, usize)> for Axis {
    fn from((name, size): (S, usize)) -> Self {
        Self::new(name, size)
    }
}

#[cfg(test)]
mod tests {
    use super::Axis;

    #[test]
    fn an_axis_keeps_its_name_and_size_together() {
        let axis = Axis::new("Hidden", 384);
        assert_eq!(axis.name(), "Hidden");
        assert_eq!(axis.size(), 384);
        assert_eq!(axis.to_string(), "Hidden(384)");
    }

    #[test]
    fn a_tuple_converts_to_an_axis() {
        assert_eq!(Axis::from(("FF", 1536)), Axis::new("FF", 1536));
    }
}
