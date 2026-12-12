/// The top-level `Brain` and its per-frame stages: outcome recording, reap, select, and expansion.
mod brain;
mod connect;
mod death;
mod expansion;
mod selection;
mod types;

pub use brain::{Brain, DEFAULT_T};
pub use types::{DictionaryEntry, FrameStats, Output};
