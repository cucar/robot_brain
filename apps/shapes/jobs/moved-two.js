/**
 * One drawn 2, white on a black 14×14 image, shown at ten positions in turn, round after round.
 * Each showing is the image, then the digit 2 with a reward of +1, then the context is reset.
 * After each image the report reads the apex: how many calls stand on it, and the call that stands for the most of the
 * 2's white pixels, with its interneuron.
 * The question the test asks: does one interneuron stand for the whole 2 at every position?
 *
 * usage: node apps/shapes/jobs/moved-two.js [rounds=30] [--no-background]
 * With --no-background the black pixels report nothing, so an image is the 2 alone.
 */
import { Job, runJob, readPositionals } from 'robot-brain';

/* ---------- The images ---------- */

const SIZE = 14;

// the 2, five pixels wide and seven high: W white, a space black
const TWO = ['WWWWW', '    W', '    W', 'WWWWW', 'W    ', 'W    ', 'WWWWW'];

// where its top left pixel stands in each of the ten images
const POSITIONS = [[1, 1], [4, 1], [8, 1], [1, 4], [4, 4], [8, 4], [1, 6], [4, 6], [8, 6], [6, 3]];

/**
 * The image with the 2 at a position: rows of W and B.
 */
function drawImage([left, top]) {
	const rows = Array.from({ length: SIZE }, () => Array(SIZE).fill('B'));
	TWO.forEach((line, dy) => [...line].forEach((pixel, dx) => {
		if (pixel === 'W') rows[top + dy][left + dx] = 'W';
	}));
	return rows.map(row => row.join(''));
}

/**
 * How many white pixels the 2 has.
 */
function countWhite() {
	return TWO.join('').split('').filter(p => p === 'W').length;
}

/* ---------- The job ---------- */

class MovedTwoJob extends Job {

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
		const images = POSITIONS.map(drawImage);
		console.log(`the 2 at ${POSITIONS.length} positions, ${SIZE}x${SIZE}, ${this.reportsBackground ? 'black pixels reported' : 'black pixels report nothing'}, ${this.rounds} rounds`);
		console.log('the first image:');
		for (const row of images[0]) console.log(`    ${row}`);
		let last = [];
		for (let round = 1; round <= this.rounds; round++) {
			last = images.map((rows, i) => this.showImage(rows, i));
			const whole = last.filter(r => r.best && r.best.white === countWhite() && r.best.black === 0);
			const neurons = [...new Set(whole.map(r => r.best.neuron))];
			console.log(`  round ${String(round).padStart(2)}: said 2 at ${last.filter(r => r.said === 2).length} of ${last.length} | one call for the whole 2 at ${whole.length} of ${last.length} positions | interneurons of those calls: ${neurons.map(n => `#${n}`).join(' ') || 'none'} | functions ${this.brain.countFunctions()}`);
		}
		console.log('the last round, position by position:');
		for (const r of last) {
			const best = r.best ? `#${r.best.neuron} ${r.best.pose}, standing for ${r.best.white} of ${countWhite()} white pixels and ${r.best.black} black` : 'no call';
			console.log(`  2 at (${POSITIONS[r.index].join(', ')}): said ${r.said ?? '-'} | calls on the apex ${r.calls} | bare pixels on the apex ${r.bare} | levels ${r.levels} | the call over the most white pixels: ${best}`);
		}
		const whole = last.filter(r => r.best && r.best.white === countWhite() && r.best.black === 0);
		const neurons = [...new Set(whole.map(r => r.best.neuron))];
		console.log(`RESULT one call stands for the whole 2 and nothing else at ${whole.length} of ${last.length} positions | interneurons: ${neurons.map(n => `#${n}`).join(' ') || 'none'} | functions ${this.brain.countFunctions()}`);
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
		return { index, said, ...read };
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
			if (!best || white > best.white || (white === best.white && black < best.black)) best = { neuron: call.neuron, pose: call.poseText, white, black };
		}
		return { calls: calls.length, bare: standing.length - calls.length, levels: this.brain.getStats().levels, best };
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

await runJob(import.meta, MovedTwoJob);
