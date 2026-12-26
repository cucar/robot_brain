/**
 * Database export utility — dumps the v2 MySQL brain tables to a headerless CSV backup folder.
 *
 * Usage:
 *   node apps/db/export.js [output-path]
 *
 * If output-path is provided, writes directly to that folder (creating it if
 * needed). Otherwise falls back to `./backups/<timestamp>/` in cwd.
 *
 * Output layout matches `Brain::save` (12 headerless CSV files, comma-separated):
 *   brain.csv, activation_dimensions.csv, channels.csv, neuron_dimensions.csv,
 *   neurons.csv, functions.csv, function_relations.csv, observations.csv,
 *   observation_edges.csv, observation_inner.csv, observation_rewards.csv, ledger.csv
 *
 * Each table is streamed row-by-row from MySQL straight to its CSV file in
 * clustered PRIMARY KEY order, so multi-GB tables export in bounded memory
 * with zero filesort overhead.
 */
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import getMySQLConnection from './database.js';

const TABLES = [
	{
		file: 'brain.csv',
		query: 'SELECT k, v FROM brain ORDER BY k',
	},
	{
		file: 'activation_dimensions.csv',
		query: 'SELECT idx, name, radius, size FROM activation_dimensions ORDER BY idx',
	},
	{
		file: 'channels.csv',
		query: 'SELECT id, name, event_dim, action_dim, axes FROM channels ORDER BY id',
	},
	{
		file: 'neuron_dimensions.csv',
		query: 'SELECT id, name, channel_id, kind, resolution, first_neuron_id FROM neuron_dimensions ORDER BY id',
	},
	{
		file: 'neurons.csv',
		query: 'SELECT id, kind, neuron_dimension_id, bucket, channel_id, alive, h, next_phase_id, next_relation_id, next_observation_id FROM neurons ORDER BY id',
	},
	{
		file: 'functions.csv',
		query: 'SELECT interneuron_id, is_cycle, is_closed_shape, phases FROM functions ORDER BY interneuron_id',
	},
	{
		file: 'function_relations.csv',
		query: 'SELECT interneuron_id, seq_idx, relation_id, offset, end_a, end_b FROM function_relations ORDER BY interneuron_id, seq_idx',
	},
	{
		file: 'observations.csv',
		query: 'SELECT neuron_id, observation_id, activation_id, phase_id, covered_by FROM observations ORDER BY neuron_id, observation_id',
	},
	{
		file: 'observation_edges.csv',
		query: 'SELECT neuron_id, observation_id, is_absorbed, seq_idx, edge_id, offset, end_a, end_b FROM observation_edges ORDER BY neuron_id, observation_id, is_absorbed, seq_idx',
	},
	{
		file: 'observation_inner.csv',
		query: 'SELECT neuron_id, observation_id, seq_idx, relation_id, score FROM observation_inner ORDER BY neuron_id, observation_id, seq_idx',
	},
	{
		file: 'observation_rewards.csv',
		query: 'SELECT neuron_id, observation_id, seq_idx, holder_phase, target_kind, target_id, target_phase, offset, frame, reward FROM observation_rewards ORDER BY neuron_id, observation_id, seq_idx',
	},
	{
		file: 'ledger.csv',
		query: 'SELECT seq_idx, neuron_id FROM ledger ORDER BY seq_idx',
	},
];

/**
 * Build a `YYYY-MM-DD_HH-mm-ss` timestamp for the export folder name.
 */
function formatTimestamp(d) {
	const pad = n => String(n).padStart(2, '0');
	return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}_${pad(d.getHours())}-${pad(d.getMinutes())}-${pad(d.getSeconds())}`;
}

/**
 * Escape a single CSV cell matching RFC-4180 and `CsvCodec::escape_field`.
 * NULL / undefined coerce to the empty string so nullable columns round-trip cleanly.
 */
function escapeField(value) {
	const s = value === null || value === undefined ? '' : String(value);
	if (s.includes(',') || s.includes('"') || s.includes('\n') || s.includes('\r')) {
		return `"${s.replace(/"/g, '""')}"`;
	}
	return s;
}

/**
 * Open a MySQL connection, stream every brain table to headerless CSVs in the target folder,
 * and close the connection.
 */
async function main() {
	const conn = await getMySQLConnection();

	const folder = process.argv[2]
		? path.resolve(process.argv[2])
		: path.join(process.cwd(), 'backups', formatTimestamp(new Date()));
	fs.mkdirSync(folder, { recursive: true });
	console.log(`📤 Exporting brain to: ${folder}`);

	for (const { file, query } of TABLES) {
		const filepath = path.join(folder, file);
		const queryStream = conn.connection.query(query).stream();

		let colNames = null;
		queryStream.on('fields', fields => { colNames = fields.map(f => f.name); });

		let rowCount = 0;
		const toCsv = new Transform({
			writableObjectMode: true,
			transform(row, _enc, cb) {
				const cols = colNames ?? Object.keys(row);
				rowCount++;
				cb(null, cols.map(c => escapeField(row[c])).join(',') + '\n');
			},
		});

		await pipeline(queryStream, toCsv, fs.createWriteStream(filepath));
		console.log(`   ${file}: ${rowCount} rows`);
	}

	await conn.end();
	console.log('✅ Export complete');
}

main().catch(err => { console.error(err); process.exit(1); });
