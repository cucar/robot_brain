use std::fs;
use std::path::{Path, PathBuf};

use super::brain_csv::BrainCsv;
use super::context_csv::ContextCsv;
use crate::brain::Brain;

/// Maximum number of timestamped `"latest"` backup or context folders retained under a job directory.
const MAX_BACKUPS: usize = 10;

/// Directory management for labeled and timestamped `"latest"` backup / context folders.
struct BackupFolder;

impl BackupFolder {
    /// Create a fresh output folder under `root` for `label` (timestamped when `label == "latest"`).
    fn make(root: &Path, label: &str) -> Result<PathBuf, String> {

        // Resolve the destination folder and clear any prior named snapshot before recreating it.
        fs::create_dir_all(root).map_err(|err| format!("Failed to create {}: {}", root.display(), err))?;
        let folder = if label == "latest" {
            root.join(Self::format_timestamp())
        }
        else {
            root.join(label)
        };
        if label != "latest" && folder.exists() {
            fs::remove_dir_all(&folder).map_err(|err| format!("Failed to clear {}: {}", folder.display(), err))?;
        }
        fs::create_dir_all(&folder).map_err(|err| format!("Failed to create {}: {}", folder.display(), err))?;
        Ok(folder)
    }

    /// Locate an existing folder under `root` for `label` (the newest timestamped folder when `label == "latest"`).
    fn find(root: &Path, label: &str) -> Result<PathBuf, String> {

        // Resolve a named label directly when `label != "latest"`.
        if label != "latest" {
            return Self::find_named(root, label);
        }

        // Otherwise pick the lexicographically newest timestamped directory under `root`.
        let mut stamped = Self::list_timestamps(root);
        stamped.sort();
        stamped
            .last()
            .map(|name| root.join(name))
            .ok_or_else(|| format!("no timestamped backup in {}", root.display()))
    }

    /// Resolve an explicit non-`"latest"` folder name under `root`, erroring if absent.
    fn find_named(root: &Path, label: &str) -> Result<PathBuf, String> {
        let named = root.join(label);
        if !named.exists() {
            return Err(format!("no backup {}: {} does not exist", label, named.display()));
        }
        Ok(named)
    }

    /// Remove the oldest timestamped folders under `root` beyond `MAX_BACKUPS`.
    fn prune(root: &Path) {

        // Sort timestamped folder names ascending and remove the oldest excess entries.
        let mut stamped = Self::list_timestamps(root);
        stamped.sort();
        let stale = stamped.len().saturating_sub(MAX_BACKUPS);
        for name in stamped.iter().take(stale) {
            let _ = fs::remove_dir_all(root.join(name));
        }
    }

    /// List all `YYYY-MM-DD_HH-MM-SS` subdirectory names directly inside `root`.
    fn list_timestamps(root: &Path) -> Vec<String> {

        // Read directory entries and keep only subdirectories matching the timestamp format.
        let Ok(entries) = fs::read_dir(root) else {
            return Vec::new();
        };
        entries
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false))
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| Self::is_timestamp(name))
            .collect()
    }

    /// True iff `name` matches `YYYY-MM-DD_HH-MM-SS`.
    fn is_timestamp(name: &str) -> bool {

        // Verify fixed separator positions and ASCII digits at every remaining position.
        if name.len() != 19 {
            return false;
        }
        let bytes = name.as_bytes();
        bytes[4] == b'-'
            && bytes[7] == b'-'
            && bytes[10] == b'_'
            && bytes[13] == b'-'
            && bytes[16] == b'-'
            && bytes
                .iter()
                .enumerate()
                .filter(|&(idx, _)| ![4, 7, 10, 13, 16].contains(&idx))
                .all(|(_, ch)| ch.is_ascii_digit())
    }

    /// Format the current UTC wall-clock time as `YYYY-MM-DD_HH-MM-SS`.
    fn format_timestamp() -> String {

        // Convert Unix epoch seconds to civil UTC date-time components.
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let (days, time_of_day) = (secs / 86400, secs % 86400);
        let z = days as i64 + 719468;
        let era = z / 146097;
        let day_of_era = z - era * 146097;
        let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36524 - day_of_era / 146096) / 365;
        let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
        let month_part = (5 * day_of_year + 2) / 153;
        let day = day_of_year - (153 * month_part + 2) / 5 + 1;
        let month = if month_part < 10 { month_part + 3 } else { month_part - 9 };
        let year = year_of_era + era * 400 + if month <= 2 { 1 } else { 0 };
        format!(
            "{:04}-{:02}-{:02}_{:02}-{:02}-{:02}",
            year,
            month,
            day,
            time_of_day / 3600,
            (time_of_day % 3600) / 60,
            time_of_day % 60
        )
    }
}

impl Brain {
    /// Save the brain's durable state as headerless CSV tables under `<job_dir>/backups/<label>/`.
    pub fn save(&mut self, job_dir: &Path, label: &str) -> Result<PathBuf, String> {

        // Prepare the output directory, write all 12 durable CSV tables, and prune old `"latest"` folders.
        let root = job_dir.join("backups");
        let folder = BackupFolder::make(&root, label)?;
        BrainCsv::save(self, &folder)?;
        if label == "latest" {
            BackupFolder::prune(&root);
        }
        Ok(folder)
    }

    /// Load durable brain state from headerless CSV tables under `<job_dir>/backups/<label>/` into a fresh brain.
    pub fn load(&mut self, job_dir: &Path, label: &str) -> Result<(), String> {

        // Guard against loading into an already-initialized brain, locate the folder, and load all CSV tables.
        if self.frame_no != 0 || !self.thalamus.registry.is_empty() {
            return Err("a backup loads only into a brain that has not run".into());
        }
        let folder = BackupFolder::find(&job_dir.join("backups"), label)?;
        BrainCsv::load(self, &folder)
    }

    /// Save the active board context as headerless CSV tables under `<job_dir>/contexts/<label>/`.
    pub fn save_context(&self, job_dir: &Path, label: &str) -> Result<PathBuf, String> {

        // Prepare the output directory, write all 5 context CSV tables, and prune old `"latest"` folders.
        let root = job_dir.join("contexts");
        let folder = BackupFolder::make(&root, label)?;
        ContextCsv::save(self, &folder)?;
        if label == "latest" {
            BackupFolder::prune(&root);
        }
        Ok(folder)
    }

    /// Load an active board context from headerless CSV tables under `<job_dir>/contexts/<label>/`.
    pub fn load_context(&mut self, job_dir: &Path, label: &str) -> Result<(), String> {

        // Locate the context folder and reconstruct the live board, indexes, and edge relation matches.
        let folder = BackupFolder::find(&job_dir.join("contexts"), label)?;
        ContextCsv::load(self, &folder)
    }
}
