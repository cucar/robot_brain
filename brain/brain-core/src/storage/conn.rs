use serde::{Deserialize, Serialize};

/// One apex-to-apex connection (D25, R31): strength (exposures) and cumulative earnings.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Conn {
    pub strength: f64,
    pub earnings: f64,
}

impl Conn {
    #[inline]
    pub fn estimate(&self) -> f64 {
        if self.strength > 0.0 {
            self.earnings / self.strength
        } else {
            0.0
        }
    }
}
