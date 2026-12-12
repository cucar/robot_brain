use serde::{Deserialize, Serialize};

/// The activation dimensions a channel or activation is laid out over (D3):
/// time (`0`) always, plus sorted spatial activation dimensions (`1..`).
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct ActivationDimensions {
    space: Vec<usize>,
}

impl ActivationDimensions {
    pub fn time() -> ActivationDimensions {
        ActivationDimensions { space: Vec::new() }
    }

    pub fn from_indices(indices: &[usize]) -> ActivationDimensions {
        let mut space: Vec<usize> = indices.iter().copied().filter(|&d| d > 0).collect();
        space.sort_unstable();
        space.dedup();
        ActivationDimensions { space }
    }

    #[inline]
    pub fn has(&self, activation_dimension: usize) -> bool {
        activation_dimension == 0 || self.space.contains(&activation_dimension)
    }

    #[inline]
    pub fn space(&self) -> &[usize] {
        &self.space
    }

    pub fn count(&self) -> usize {
        1 + self.space.last().copied().unwrap_or(0)
    }

    pub fn union(&self, other: &ActivationDimensions) -> ActivationDimensions {
        let mut space = self.space.clone();
        space.extend_from_slice(&other.space);
        space.sort_unstable();
        space.dedup();
        ActivationDimensions { space }
    }
}
