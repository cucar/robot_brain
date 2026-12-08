/// N-API bindings for `brain-core`: exposes the `Brain` class to Node.js (`apps/`).

mod convert;
mod js_brain;
mod types;

pub use js_brain::JsBrain;
pub use types::*;
