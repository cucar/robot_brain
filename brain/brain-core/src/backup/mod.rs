/// Lossless headerless CSV backup / restore for `Brain` durable state and ephemeral `Board` context.
///
/// Backups are written to `<job_dir>/backups/<label>/` as relational headerless CSV tables
/// (`brain.csv`, `activation_dimensions.csv`, `channels.csv`, `neuron_dimensions.csv`,
/// `neurons.csv`, `functions.csv`, `function_relations.csv`, `observations.csv`,
/// `observation_edges.csv`, `observation_inner.csv`, `observation_rewards.csv`, `ledger.csv`)
/// that load directly into MySQL via `LOAD DATA LOCAL INFILE`.
/// Contexts are written to `<job_dir>/contexts/<label>/` (`context.csv`, `frames.csv`,
/// `activations.csv`, `edges.csv`, `pending_weak.csv`).
/// When `label == "latest"`, timestamped folders are created and pruned to `MAX_BACKUPS`.
mod backup;
mod brain_csv;
mod codec;
mod context_csv;

pub(crate) use backup::BackupFolder;
pub(crate) use brain_csv::BrainCsv;
pub(crate) use context_csv::ContextCsv;
