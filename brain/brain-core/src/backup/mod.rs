/// Lossless JSON backup / restore for `Brain` durable state and ephemeral `Board` context.
///
/// Backups are written to `<job_dir>/backups/<label>/brain.json` and contexts to
/// `<job_dir>/contexts/<label>/context.json`. When `label == "latest"`, timestamped folders are
/// created and pruned to the newest `MAX_BACKUPS` entries.
mod backup;
mod neuron_dump;
mod types;
