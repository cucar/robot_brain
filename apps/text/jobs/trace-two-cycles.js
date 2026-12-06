/**
 * Temporary: two letter channels, each repeating its own letters for the whole run, the second beginning two frames
 * after the first. Prints the calls on the apex over the last frames, the dictionary with the channels each function
 * stands over, and the functions that stand over both channels.
 *
 * usage: node apps/text/jobs/trace-two-cycles.js <letters of the first> <letters of the second> <frames>
 */
import { Job, runJob, readPositionals } from 'robot-brain';

class TraceTwoCyclesJob extends Job {

	constructor() {
		super();
		this.lines = [];
		// per frame, whether a call that stands over both channels was on the apex
		this.framesWithBoth = 0;
		this.frames = 0;
	}

	getBrainOptions() {
		return { h: 64, policy: 'allOn' };
	}

	declareChannels() {
		this.brain.declareChannel({ name: 'first', event: { name: 'first-letter', resolution: 26 } });
		this.brain.declareChannel({ name: 'second', event: { name: 'second-letter', resolution: 26 } });
	}

	async executeJob() {
		const [first, second, frameArg] = readPositionals();
		this.frames = parseInt(frameArg);
		this.firstDim = this.channels.get('first').eventDim;
		this.secondDim = this.channels.get('second').eventDim;
		for (let k = 0; k < this.frames; k++) {
			const inputs = [{ dim: this.firstDim, bucket: first.charCodeAt(k % first.length) - 97 }];
			if (k >= 2) inputs.push({ dim: this.secondDim, bucket: second.charCodeAt((k - 2) % second.length) - 97 });
			this.brain.processFrame(inputs, []);
			this.measure(k + 1);
		}
	}

	/**
	 * The channels a neuron stands over: its own for a letter, and for an interneuron those of its functions' nodes.
	 */
	listChannelsOver(neuron, open = new Set()) {
		const facts = this.brain.readNeurons([neuron])[0];
		if (facts.kind !== 'inter') return new Set([facts.dim === this.firstDim ? 'first' : 'second']);
		const found = new Set();
		if (open.has(neuron)) return found;
		open.add(neuron);
		for (const f of this.brain.describeFunctions(this.brain.listFunctionsOf(neuron))) {
			for (const node of f.nodes) for (const channel of this.listChannelsOver(node, open)) found.add(channel);
		}
		open.delete(neuron);
		return found;
	}

	measure(frame) {
		const last = this.brain.getLastFrame();
		const calls = last.activations.filter(a => a.kind === 'inter' && a.onApex && a.strong);
		const both = calls.filter(a => this.listChannelsOver(a.neuron).size === 2);
		if (both.length > 0) this.framesWithBoth++;
		this.lines.push(`f${String(frame).padStart(3)} | ${calls.map(a => `${a.poseText} numbers ${a.numbers}${this.listChannelsOver(a.neuron).size === 2 ? ' (both)' : ''}`).join(' | ')}`);
	}

	async showResults() {
		for (const line of this.lines.slice(-14)) console.log(line);
		console.log(`frames with a call over both channels on the apex: ${this.framesWithBoth} of ${this.frames}`);
		console.log(`neurons ${this.brain.countLivingNeurons()} | functions ${this.brain.countFunctions()}`);
		const functions = this.brain.getDictionary();
		const over = f => { const found = new Set(); for (const node of f.nodes) for (const channel of this.listChannelsOver(node)) found.add(channel); return found; };
		console.log('functions over both channels:');
		for (const f of functions.filter(g => over(g).size === 2)) console.log(`  ${f.description}`);
		console.log('functions over one channel:');
		for (const f of functions.filter(g => over(g).size < 2)) console.log(`  ${[...over(f)][0]} | ${f.description}`);
	}
}

await runJob(import.meta, TraceTwoCyclesJob);
