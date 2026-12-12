/**
 * One drawn 2, white on a black 14×14 image, in ten variations that each differ from it by one or two pixels, shown
 * in turn, round after round.
 * Each showing is the image, then the digit 2 with a reward of +1, then the context is reset.
 * After each image the report reads the apex: how many calls stand on it, and the call that stands for the most of the
 * image's white pixels, with its interneuron.
 * The question the test asks: does one interneuron stand for the 2 in every variation?
 *
 * usage: node apps/shapes/jobs/varied-two.js [rounds=30] [--no-background] [--dictionary] [--until-settled]
 * With --no-background the black pixels report nothing, so an image is its white pixels alone.
 * With --until-settled each variation is shown alone, again and again, until three showings in a row start no
 * function, then the next; a relation starts a function once it has held three times, so three showings is how long a
 * new one takes to appear.
 * After the tenth, every variation is shown once more and the apex read.
 * With --dictionary every function is printed at the end.
 */
import { Job, runJob, readPositionals } from 'robot-brain';

/* ---------- The images ---------- */

const SIZE = 14;

// where the 2's top left pixel stands
const LEFT = 4;
const TOP = 3;

// the 2, five pixels wide and seven high: W white, a space black
const TWO = ['WWWWW', '    W', '    W', 'WWWWW', 'W    ', 'W    ', 'WWWWW'];

// the ten variations: the pixels each takes off the 2 and the pixels it adds, as [x, y] from the 2's top left pixel
const VARIATIONS = [
	{ name: 'top left corner off', off: [[0, 0]], on: [] },
	{ name: 'top right corner off', off: [[4, 0]], on: [] },
	{ name: 'one pixel more under the top bar', off: [], on: [[3, 1]] },
	{ name: 'a gap in the middle bar', off: [[2, 3]], on: [] },
	{ name: 'one pixel more beside the lower stroke', off: [], on: [[1, 4]] },
	{ name: 'bottom bar one shorter', off: [[4, 6]], on: [] },
	{ name: 'bottom bar one longer', off: [], on: [[5, 6]] },
	{ name: 'top bar two shorter', off: [[0, 0], [1, 0]], on: [] },
	{ name: 'top and bottom bars one longer', off: [], on: [[5, 0], [5, 6]] },
	{ name: 'one pixel of the upper stroke moved left', off: [[4, 1]], on: [[3, 1]] },
];

/**
 * The image of a variation: rows of W and B.
 */
function drawImage(variation) {
	const rows = Array.from({ length: SIZE }, () => Array(SIZE).fill('B'));
	TWO.forEach((line, dy) => [...line].forEach((pixel, dx) => {
		if (pixel === 'W') rows[TOP + dy][LEFT + dx] = 'W';
	}));
	for (const [dx, dy] of variation.off) rows[TOP + dy][LEFT + dx] = 'B';
	for (const [dx, dy] of variation.on) rows[TOP + dy][LEFT + dx] = 'W';
	return rows.map(row => row.join(''));
}

/**
 * How many white pixels an image has.
 */
function countWhite(rows) {
	return rows.join('').split('').filter(p => p === 'W').length;
}

/* ---------- The job ---------- */

class VariedTwoJob extends Job {

	constructor() {
		super();
		const [rounds] = readPositionals();
		this.rounds = rounds ? parseInt(rounds) : 30;
		this.reportsBackground = !process.argv.includes('--no-background');
	}

	getBrainOptions() {
		return {
			h: 2048,
			policy: 'eventsToActions',
			activationDimensions: [{ name: 'x', size: SIZE }, { name: 'y', size: SIZE }],
		};
	}

	declareChannels() {
		this.brain.declareChannel({ name: 'image', event: { name: 'pixel', resolution: 2 }, activationDimensions: [1, 2] });
		this.brain.declareChannel({ name: 'digit', action: { name: 'digit', resolution: 10 } });
	}

	async executeJob() {
		this.pixelDim = this.channels.get('image').eventDim;
		this.digitDim = this.channels.get('digit').actionDim;
		this.digitChannel = this.channels.get('digit').channelId;
		this.white = new Map();
		const images = VARIATIONS.map(drawImage);
		console.log(`the 2 in ${VARIATIONS.length} variations, ${SIZE}x${SIZE}, ${this.reportsBackground ? 'black pixels reported' : 'black pixels report nothing'}, ${this.rounds} rounds`);
		images.forEach((rows, i) => {
			console.log(`variation ${i + 1}, ${VARIATIONS[i].name}:`);
			for (const row of rows.slice(TOP - 1, TOP + TWO.length + 1)) console.log(`    ${row.slice(LEFT - 1, LEFT + 7)}`);
		});
		let last = [];
		if (process.argv.includes('--until-settled')) {
			images.forEach((rows, i) => {
				const before = this.brain.countFunctions();
				let showings = 0;
				let quiet = 0;
				while (quiet < 3 && showings < 200) {
					const count = this.brain.countFunctions();
					this.showImage(rows, i);
					showings++;
					quiet = this.brain.countFunctions() === count ? quiet + 1 : 0;
				}
				console.log(`  variation ${String(i + 1).padStart(2)}, ${VARIATIONS[i].name}: ${quiet < 3 ? 'NOT SETTLED after ' : ''}${showings} showings | functions ${before} -> ${this.brain.countFunctions()}`);
			});
			const count = this.brain.countFunctions();
			last = images.map((rows, i) => this.showImage(rows, i));
			console.log(`every variation shown once more: functions ${count} -> ${this.brain.countFunctions()}`);
		}
		else for (let round = 1; round <= this.rounds; round++) {
			last = images.map((rows, i) => this.showImage(rows, i));
			const whole = last.filter(r => r.best && r.best.white === r.total && r.best.black === 0);
			const tops = [...new Set(last.filter(r => r.best).map(r => r.best.neuron))];
			console.log(`  round ${String(round).padStart(2)}: said 2 at ${last.filter(r => r.said === 2).length} of ${last.length} | one call for the whole image at ${whole.length} of ${last.length} | interneurons of the largest calls: ${tops.map(n => `#${n}`).join(' ') || 'none'} | functions ${this.brain.countFunctions()}`);
		}
		console.log('the last round, variation by variation:');
		for (const r of last) {
			const best = r.best ? `#${r.best.neuron} ${r.best.pose} of f${r.best.func}, standing for ${r.best.white} of ${r.total} white pixels` : 'no call';
			console.log(`  ${String(r.index + 1).padStart(2)} ${VARIATIONS[r.index].name}: said ${r.said ?? '-'} | calls on the apex ${r.calls} | bare pixels on the apex ${r.bare} | levels ${r.levels} | the largest call: ${best}`);
		}
		if (process.argv.includes('--dictionary')) {
			console.log('the dictionary:');
			for (const f of this.brain.getDictionary()) console.log(`  ${f.description}`);
		}
		// the interneurons with a call in more than one variation, with the white pixels their calls stand for
		const shared = new Map();
		for (const r of last) for (const [neuron, white] of r.inters) shared.set(neuron, [...(shared.get(neuron) ?? []), `${r.index + 1}:${white}`]);
		console.log('interneurons with a call in the image, on the apex or under a call (variation:white pixels its call stands for):');
		for (const [neuron, list] of [...shared.entries()].sort((a, b) => b[1].length - a[1].length || a[0] - b[0])) {
			if (list.length > 1) console.log(`  #${neuron} in ${list.length} of ${last.length}: ${list.join(' ')}`);
		}
		const tops = new Map();
		for (const r of last) if (r.best) tops.set(r.best.neuron, (tops.get(r.best.neuron) ?? 0) + 1);
		const most = [...tops.entries()].sort((a, b) => b[1] - a[1])[0];
		const whole = last.filter(r => r.best && r.best.white === r.total && r.best.black === 0);
		console.log(`RESULT the largest call is of the same interneuron in ${most ? most[1] : 0} of ${last.length} variations${most ? ` (#${most[0]})` : ''} | different interneurons among the largest calls: ${tops.size} | one call for the whole image at ${whole.length} of ${last.length} | functions ${this.brain.countFunctions()}`);
	}

	/**
	 * Each pixel that reports something, at its position.
	 */
	makeInputs(rows) {
		const inputs = [];
		rows.forEach((row, y) => [...row].forEach((pixel, x) => {
			if (pixel === 'W' || this.reportsBackground) inputs.push({ dim: this.pixelDim, bucket: pixel === 'W' ? 1 : 0, position: [x, y] });
		}));
		return inputs;
	}

	/**
	 * Whether a pixel neuron is the white one, read once.
	 */
	isWhite(neuron) {
		if (!this.white.has(neuron)) this.white.set(neuron, this.brain.readNeurons([neuron])[0].bucket === 1);
		return this.white.get(neuron);
	}

	/**
	 * One showing: the image, the apex read, then the digit 2 with a reward of +1, and the context reset.
	 */
	showImage(rows, index) {
		const winners = this.brain.processFrame(this.makeInputs(rows), []);
		const said = winners.find(w => w.dim === this.digitDim)?.bucket ?? null;
		const read = this.readApex();
		this.brain.processFrame([{ dim: this.digitDim, bucket: 2 }], [{ reward: 1, channels: [this.digitChannel], frames: 1 }]);
		this.brain.resetContext();
		return { index, said, total: countWhite(rows), ...read };
	}

	/**
	 * The apex after the image frame: its calls, its bare pixels, and the call that stands for the most white pixels.
	 */
	readApex() {
		const frames = this.brain.getBoard(true);
		const byFrame = new Map(frames.map(frame => [frame.frame, frame.activations]));
		const activations = byFrame.get(this.brain.getFrameNumber()) ?? [];
		const standing = activations.filter(a => a.onApex && a.kind !== 'action');
		const calls = standing.filter(a => a.kind === 'inter');
		let best = null;
		for (const call of calls) {
			const { white, black } = this.countPixels(call, byFrame);
			if (!best || white > best.white || (white === best.white && black < best.black)) best = { neuron: call.neuron, pose: call.poseText, white, black, func: call.firedBy, numbers: call.numbers };
		}
		// every interneuron with a call in the image, on the apex or under a call, with the most white pixels a call of it stands for
		const inters = new Map();
		const stack = calls.slice();
		const seen = new Set();
		while (stack.length > 0) {
			const call = stack.pop();
			if (call.kind !== 'inter' || seen.has(call)) continue;
			seen.add(call);
			inters.set(call.neuron, Math.max(inters.get(call.neuron) ?? 0, this.countPixels(call, byFrame).white));
			for (const ref of call.covers) {
				const covered = byFrame.get(ref.frame)?.[ref.index];
				if (covered) stack.push(covered);
			}
		}
		return { calls: calls.length, bare: standing.length - calls.length, levels: this.brain.getStats().levels, best, inters };
	}

	/**
	 * The white and the black pixels a call stands for, followed down through what it covers.
	 */
	countPixels(call, byFrame) {
		const seen = new Map();
		const stack = [...call.covers];
		while (stack.length > 0) {
			const ref = stack.pop();
			const covered = byFrame.get(ref.frame)?.[ref.index];
			if (!covered) continue;
			if (covered.kind === 'event') seen.set(covered.position.join(','), this.isWhite(covered.neuron));
			stack.push(...covered.covers);
		}
		const white = [...seen.values()].filter(Boolean).length;
		return { white, black: seen.size - white };
	}
}

await runJob(import.meta, VariedTwoJob);
