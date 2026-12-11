/**
 * Brain entry point — loads the Rust native addon via N-API.
 */

import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

// `--addon <file>` loads that build of the addon instead, to compare two builds side by side
const addonAt = process.argv.indexOf('--addon');
const nativePath = addonAt !== -1 ? path.resolve(process.argv[addonAt + 1]) : path.resolve(__dirname, '../brain-napi/brain-napi.node');
const native = require(nativePath);
const Brain = native.Brain;

export default Brain;
