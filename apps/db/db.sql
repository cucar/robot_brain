-- UCAR v2 (Wavefront) Brain Database Schema
-- Matches the 12 headerless CSV files produced by `Brain::save` (`brain/brain-core/src/backup/`)
-- and round-tripped by `apps/db/import.js` and `apps/db/export.js`.
CREATE DATABASE IF NOT EXISTS machine_intelligence;
USE machine_intelligence;

-- Drop legacy v1 tables if present
DROP TABLE IF EXISTS neuron_error_stats;
DROP TABLE IF EXISTS contexts;
DROP TABLE IF EXISTS patterns;
DROP TABLE IF EXISTS connections;
DROP TABLE IF EXISTS base_neurons;
DROP TABLE IF EXISTS dimensions;

-- Drop v2 tables in reverse order before recreating
DROP TABLE IF EXISTS ledger;
DROP TABLE IF EXISTS observation_rewards;
DROP TABLE IF EXISTS observation_inner;
DROP TABLE IF EXISTS observation_edges;
DROP TABLE IF EXISTS observations;
DROP TABLE IF EXISTS function_relations;
DROP TABLE IF EXISTS functions;
DROP TABLE IF EXISTS neurons;
DROP TABLE IF EXISTS neuron_dimensions;
DROP TABLE IF EXISTS channels;
DROP TABLE IF EXISTS activation_dimensions;
DROP TABLE IF EXISTS brain;

-- Top-level scalar brain metadata (`h`, `policy_past`, `policy_future`, `action_policy`,
-- `same_channel_tiebreak`, `frame_no`, `alive`, `base_count`).
CREATE TABLE brain (
    k VARCHAR(64) PRIMARY KEY,
    v VARCHAR(255) NOT NULL
);

-- Board activation dimensions in order (`idx = 0` is time, `1..` are spatial axes).
CREATE TABLE activation_dimensions (
    idx INT UNSIGNED PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    radius INT NOT NULL,
    size INT NOT NULL
);

-- Declared channels and their event/action neuron dimension IDs and spatial axis indices.
CREATE TABLE channels (
    id INT UNSIGNED PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    event_dim INT UNSIGNED NULL,
    action_dim INT UNSIGNED NULL,
    axes VARCHAR(255) NOT NULL
);

-- Declared base neuron dimensions (event or action alphabets, `kind`: 0=Event, 1=Action, 2=Inter).
CREATE TABLE neuron_dimensions (
    id INT UNSIGNED PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    channel_id INT UNSIGNED NOT NULL,
    kind TINYINT UNSIGNED NOT NULL,
    resolution INT UNSIGNED NOT NULL,
    first_neuron_id INT UNSIGNED NOT NULL,
    INDEX idx_channel (channel_id)
);

-- All neurons (base and interneuron), combining Registry facts and per-neuron monotonic counters.
CREATE TABLE neurons (
    id INT UNSIGNED PRIMARY KEY,
    kind TINYINT UNSIGNED NOT NULL,
    neuron_dimension_id INT UNSIGNED NULL,
    bucket INT UNSIGNED NOT NULL,
    channel_id INT UNSIGNED NULL,
    alive TINYINT UNSIGNED NOT NULL,
    h INT UNSIGNED NOT NULL,
    next_phase_id INT UNSIGNED NOT NULL,
    next_relation_id INT UNSIGNED NOT NULL,
    next_observation_id BIGINT UNSIGNED NOT NULL,
    INDEX idx_kind_alive (kind, alive),
    INDEX idx_channel (channel_id),
    INDEX idx_dim_bucket (neuron_dimension_id, bucket)
);

-- Owned functions on living interneurons (`phases`: space-separated PhaseId sequence).
CREATE TABLE functions (
    interneuron_id INT UNSIGNED PRIMARY KEY,
    is_cycle TINYINT UNSIGNED NOT NULL,
    is_closed_shape TINYINT UNSIGNED NOT NULL,
    phases TEXT NOT NULL
);

-- Directed relations along each function's thread or loop (`end_a`/`end_b`: space-separated `neuron:phase:lap`).
CREATE TABLE function_relations (
    interneuron_id INT UNSIGNED NOT NULL,
    seq_idx INT UNSIGNED NOT NULL,
    relation_id INT UNSIGNED NOT NULL,
    offset VARCHAR(255) NOT NULL,
    end_a TEXT NOT NULL,
    end_b TEXT NOT NULL,
    PRIMARY KEY (interneuron_id, seq_idx)
);

-- Bounded H-history observations per neuron (oldest first by observation_id).
CREATE TABLE observations (
    neuron_id INT UNSIGNED NOT NULL,
    observation_id BIGINT UNSIGNED NOT NULL,
    activation_id BIGINT UNSIGNED NOT NULL,
    phase_id INT UNSIGNED NOT NULL,
    covered_by INT UNSIGNED NULL,
    PRIMARY KEY (neuron_id, observation_id),
    INDEX idx_covered_by (covered_by)
);

-- Outside (`is_absorbed = 0`) and absorbed (`is_absorbed = 1`) edge snapshots on each observation.
CREATE TABLE observation_edges (
    neuron_id INT UNSIGNED NOT NULL,
    observation_id BIGINT UNSIGNED NOT NULL,
    is_absorbed TINYINT UNSIGNED NOT NULL,
    seq_idx INT UNSIGNED NOT NULL,
    edge_id BIGINT UNSIGNED NOT NULL,
    offset VARCHAR(255) NOT NULL,
    end_a TEXT NOT NULL,
    end_b TEXT NOT NULL,
    PRIMARY KEY (neuron_id, observation_id, is_absorbed, seq_idx)
);

-- Inner relation hit/miss scores on Call observations.
CREATE TABLE observation_inner (
    neuron_id INT UNSIGNED NOT NULL,
    observation_id BIGINT UNSIGNED NOT NULL,
    seq_idx INT UNSIGNED NOT NULL,
    relation_id INT UNSIGNED NOT NULL,
    score DOUBLE NOT NULL,
    PRIMARY KEY (neuron_id, observation_id, seq_idx)
);

-- Recorded apex reward outcomes (`target_kind`: 0=Neuron(target_id, target_phase), 1=Silent(target_id)).
CREATE TABLE observation_rewards (
    neuron_id INT UNSIGNED NOT NULL,
    observation_id BIGINT UNSIGNED NOT NULL,
    seq_idx INT UNSIGNED NOT NULL,
    holder_phase INT UNSIGNED NOT NULL,
    target_kind TINYINT UNSIGNED NOT NULL,
    target_id INT UNSIGNED NOT NULL,
    target_phase INT UNSIGNED NOT NULL,
    offset VARCHAR(255) NOT NULL,
    frame BIGINT NOT NULL,
    reward DOUBLE NOT NULL,
    PRIMARY KEY (neuron_id, observation_id, seq_idx),
    INDEX idx_target (target_kind, target_id)
);

-- Pending retired interneurons awaiting decommissioning.
CREATE TABLE ledger (
    seq_idx INT UNSIGNED PRIMARY KEY,
    neuron_id INT UNSIGNED NOT NULL
);
