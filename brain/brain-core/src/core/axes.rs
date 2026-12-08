use serde::{Deserialize, Serialize};

/// The activation dimensions a channel is laid out over (D3): time (`0`) always, plus sorted spatial axes.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct Axes {
    space: Vec<usize>,
}

impl Axes {
    pub fn time() -> Axes {
        Axes { space: Vec::new() }
    }

    pub fn from_dims(dimensions: &[usize]) -> Axes {
        let mut space: Vec<usize> = dimensions.iter().copied().filter(|&d| d > 0).collect();
        space.sort_unstable();
        space.dedup();
        Axes { space }
    }

    #[inline]
    pub fn has(&self, dimension: usize) -> bool {
        dimension == 0 || self.space.contains(&dimension)
    }

    #[inline]
    pub fn space(&self) -> &[usize] {
        &self.space
    }

    pub fn count(&self) -> usize {
        1 + self.space.last().copied().unwrap_or(0)
    }

    pub fn union(&self, other: &Axes) -> Axes {
        let mut space = self.space.clone();
        space.extend_from_slice(&other.space);
        space.sort_unstable();
        space.dedup();
        Axes { space }
    }
}
