/// The top-level `Brain` and its per-frame stages: connect, infer, reap, select, and expansion.
mod brain;
mod connect;
mod death;
mod expansion;
mod selection;
mod types;

pub use brain::Brain;
pub use types::{DictionaryEntry, FrameStats, Winner};
