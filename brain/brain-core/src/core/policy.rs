use serde::{Deserialize, Serialize};

use crate::types::{ActionPolicy, NeuronKind};

/// The neighborhood policy (D50) and the action policy (D51).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Policy {
    /// `past[holder][target]`: may a target of that kind be adjacent to a holder of that kind.
    pub past: [[bool; 3]; 3],
    /// `future[holder][target]`: may a holder of that kind connect to a target of that kind.
    pub future: [[bool; 3]; 3],
    pub action: ActionPolicy,
}

impl Policy {
    pub fn all_on() -> Self {
        Policy { past: [[true; 3]; 3], future: [[true; 3]; 3], action: ActionPolicy::LeastBad }
    }

    /// The stocks/MNIST policy: no action is anyone's neighbor; only events and interneurons
    /// connect, and only to actions (algorithm-stocks.md §1).
    pub fn events_to_actions() -> Self {
        let mut past = [[true; 3]; 3];
        for k in 0..3 {
            past[k][NeuronKind::Action as usize] = false;
            past[NeuronKind::Action as usize][k] = false;
        }
        let mut future = [[false; 3]; 3];
        future[NeuronKind::Event as usize][NeuronKind::Action as usize] = true;
        future[NeuronKind::Inter as usize][NeuronKind::Action as usize] = true;
        Policy { past, future, action: ActionPolicy::LeastBad }
    }
}
