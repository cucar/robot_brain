/**
 * Phases: one function for every line, one for every corner. The working companion of algorithm-phases.md,
 * in one file with no dependencies.
 *
 *   node docs/algorithm-phases.js           opens the visual in a browser, served from this machine alone
 *   node docs/algorithm-phases.js check     re-runs every whole-number check the document quotes
 *   node docs/algorithm-phases.js brain     shows lines and corners to today's brain (libs/node has to be built)
 *   <script src="algorithm-phases.js">      in any page: builds the visual in the element with id "phases",
 *                                           or in the body when there is none
 *
 * Everything works in whole numbers: no angle, no sine and no rounding takes part in drawing a line, in
 * turning it, or in reading it back from its pixels.
 */
(function () {
	'use strict';

	// -----------------------------------------------------------------------------------------------------------
	// 1. The ring, the phase and the pair
	// -----------------------------------------------------------------------------------------------------------

	/** The 8 steps of the grid, numbered round a ring: direction k + 1 is an eighth of a turn on from direction k. */
	const DIRS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
	const ARROWS = ['→', '↗', '↑', '↖', '←', '↙', '↓', '↘'];

	const gcd = (a, b) => { a = Math.abs(a); b = Math.abs(b); while (b) { const t = a % b; a = b; b = t; } return a; };
	const idiv = (p, q) => (p - (p % q)) / q;
	const cross = (u, v) => u[0] * v[1] - u[1] * v[0];
	const dot = (u, v) => u[0] * v[0] + u[1] * v[1];
	const prim = v => { const g = gcd(v[0], v[1]) || 1; return [v[0] / g, v[1] / g]; };
	const next = k => (k + 1) % 8;
	const prev = k => (k + 7) % 8;
	const back = k => (k + 4) % 8;

	/** Fractions are [top, bottom] with bottom > 0, and are compared by cross-multiplying. */
	const less = (p, q) => p[0] * q[1] < q[0] * p[1];
	const lessEq = (p, q) => p[0] * q[1] <= q[0] * p[1];

	/**
	 * A phase is k + a/b: of every b steps, a go in direction k + 1 and the rest in direction k.
	 * The same phase as a pair of whole numbers: (b - a) steps of direction k plus a steps of direction k + 1.
	 */
	const pairOf = (k, a, b) => [(b - a) * DIRS[k][0] + a * DIRS[next(k)][0], (b - a) * DIRS[k][1] + a * DIRS[next(k)][1]];

	/** The phase [k, a, b] of a pair, in lowest terms. Two neighbouring directions always have cross product 1. */
	function phaseOf(v) {
		v = prim(v);
		for (let k = 0; k < 8; k++) {
			const turned = cross(DIRS[k], v), straight = cross(v, DIRS[next(k)]);
			if (turned >= 0 && straight > 0) return [k, turned, turned + straight];
		}
		return null;
	}

	const show = p => (p ? (p[1] === 0 ? String(p[0]) : p[0] + ' + ' + p[1] + '/' + p[2]) : 'none');
	const samePhase = (p, q) => !!p && !!q && p[0] === q[0] && p[1] === q[1] && p[2] === q[2];
	const sameDir = (u, v) => cross(u, v) === 0 && dot(u, v) > 0;

	/** Turning in whole numbers: the pair u turned by the pair w, and the pair v as seen from the pair u. */
	const turnBy = (u, w) => [u[0] * w[0] - u[1] * w[1], u[0] * w[1] + u[1] * w[0]];
	const seenFrom = (u, v) => [dot(u, v), cross(u, v)];

	// -----------------------------------------------------------------------------------------------------------
	// 2. Drawing: the step rule
	// -----------------------------------------------------------------------------------------------------------

	/** The n steps of a line at phase k + a/b that starts with remainder e0. */
	function stepsOf(k, a, b, n, e0) {
		const out = [];
		let e = e0 || 0;
		for (let i = 0; i < n; i++) {
			e += a;
			if (e >= b) { e -= b; out.push(next(k)); } else out.push(k);
		}
		return out;
	}

	/** The pixels a chain of steps passes through, from (0, 0). */
	function pointsOf(steps) {
		const pts = [[0, 0]];
		for (const d of steps) { const p = pts[pts.length - 1]; pts.push([p[0] + DIRS[d][0], p[1] + DIRS[d][1]]); }
		return pts;
	}

	// -----------------------------------------------------------------------------------------------------------
	// 3. Turning: the notches
	// -----------------------------------------------------------------------------------------------------------

	/** Every fraction from 0/1 to 1/1 with bottom number up to n, in order, each made from the two before it. */
	function farey(n) {
		const out = [[0, 1]];
		let a = 0, b = 1, c = 1, d = n;
		while (c <= n) {
			const k = idiv(n + b, d), e = k * c - a, f = k * d - b;
			a = c; b = d; c = e; d = f;
			out.push([a, b]);
		}
		return out;
	}

	/** Every phase a line of n steps can show, all the way round: the notches of its rotation. */
	function ringOf(n) {
		const f = farey(n), ring = [];
		for (let k = 0; k < 8; k++) for (let i = 0; i < f.length - 1; i++) ring.push([k, f[i][0], f[i][1]]);
		return ring;
	}

	// -----------------------------------------------------------------------------------------------------------
	// 4. Reading one line
	// -----------------------------------------------------------------------------------------------------------

	/**
	 * What a call of line holds while it reads. n steps so far. While every step has gone the same way, d0 is
	 * that direction and k is -1. After that k is the octant, the phase is k + a/b, and each pixel has the
	 * remainder r = a * x - b * y, where x counts its steps and y those of them that went in direction k + 1.
	 * m is the lowest remainder allowed. UF and UL are the first and last pixel with remainder m (they have
	 * turned most), LF and LL the first and last with remainder m + b - 1 (they have turned least).
	 */
	function newReader() {
		return { n: 0, d0: -1, k: -1, a: 0, b: 1, m: 0, x: 0, y: 0, UF: [0, 0], UL: [0, 0], LF: [0, 0], LL: [0, 0] };
	}

	/** One more step. True when a line still fits; false, with the reader untouched, when none does. */
	function feed(s, dir) {
		if (s.n === 0) { s.d0 = dir; s.n = 1; return true; }
		if (s.k < 0) {
			if (dir === s.d0) { s.n++; return true; }
			const n = s.n;
			if (dir === next(s.d0)) {
				// the steps so far went straight on: n steps, none turned
				s.k = s.d0; s.a = 0; s.b = 1; s.m = 0; s.x = n; s.y = 0;
				s.UF = [0, 0]; s.LF = [0, 0]; s.UL = [n, 0]; s.LL = [n, 0];
			} else if (dir === prev(s.d0)) {
				// the steps so far were the turned ones: n steps, all turned
				s.k = dir; s.a = 1; s.b = 1; s.m = 0; s.x = n; s.y = n;
				s.UF = [0, 0]; s.LF = [0, 0]; s.UL = [n, n]; s.LL = [n, n];
			} else return false;
		} else if (dir !== s.k && dir !== next(s.k)) return false;
		const x = s.x + 1, y = s.y + (dir === s.k ? 0 : 1);
		const r = s.a * x - s.b * y;
		if (r >= s.m && r < s.m + s.b) {
			if (r === s.m) s.UL = [x, y];
			if (r === s.m + s.b - 1) s.LL = [x, y];
		} else if (r === s.m - 1) {
			// one place out on the side that has turned most: the same line, finer
			s.LF = s.LL; s.UL = [x, y];
			s.a = y - s.UF[1]; s.b = x - s.UF[0]; s.m = s.a * x - s.b * y;
		} else if (r === s.m + s.b) {
			// one place out on the side that has turned least: the same line, finer
			s.UF = s.UL; s.LL = [x, y];
			s.a = y - s.LF[1]; s.b = x - s.LF[0]; s.m = s.a * x - s.b * y - s.b + 1;
		} else return false;
		s.x = x; s.y = y; s.n++;
		return true;
	}

	/** The phase held: the simplest one that fits the pixels so far. */
	const heldPhase = s => (s.k < 0 ? [s.d0, 0, 1] : [s.k, s.a, s.b]);

	/** Every phase that fits the pixels so far lies strictly between these two pairs. Read off the four pixels. */
	function heldRange(s) {
		if (s.k < 0) {
			const d = DIRS[s.d0], lo = DIRS[prev(s.d0)], hi = DIRS[next(s.d0)], n = s.n - 1;
			return [[n * d[0] + lo[0], n * d[1] + lo[1]], [n * d[0] + hi[0], n * d[1] + hi[1]]];
		}
		return [
			pairOf(s.k, s.UL[1] - s.LF[1] - 1, s.UL[0] - s.LF[0]),
			pairOf(s.k, s.LL[1] - s.UF[1] + 1, s.LL[0] - s.UF[0]),
		];
	}

	const pieceOf = s => { const p = heldPhase(s); return { n: s.n, k: p[0], a: p[1], b: p[2], range: heldRange(s) }; };

	/** A chain of steps read as one line: its length, phase and range, or null when no line fits. */
	function readSteps(steps) {
		const s = newReader();
		for (const d of steps) if (!feed(s, d)) return null;
		return pieceOf(s);
	}

	/** The fraction with the smallest bottom number strictly between lo and hi. */
	function simplestBetween(lo, hi) {
		if (lo[0] < 0) return [0, 1];
		let L = [0, 1], R = [1, 0];
		for (;;) {
			const M = [L[0] + R[0], L[1] + R[1]];
			if (lessEq(M, lo)) L = M;
			else if (lessEq(hi, M)) R = M;
			else return M;
		}
	}

	// -----------------------------------------------------------------------------------------------------------
	// 5. Reading a corner between two lines
	// -----------------------------------------------------------------------------------------------------------

	/**
	 * The corner zone of a chain of steps. Pixel i is where step i ends. The first line, read from the start,
	 * reaches pixel f. The second line, read from the end, reaches back to pixel g. Pixels g to f could belong
	 * to either line.
	 */
	function zoneOf(steps) {
		const N = steps.length;
		let s = newReader(), f = 0;
		while (f < N && feed(s, steps[f])) f++;
		s = newReader();
		let g = N;
		while (g > 0 && feed(s, back(steps[g - 1]))) g--;
		return { f, g };
	}

	/** Every turn that fits both lines lies strictly between these two pairs. */
	const turnRange = (p1, p2) => [seenFrom(p1.range[1], p2.range[0]), seenFrom(p1.range[0], p2.range[1])];
	const within = (range, w) => cross(range[0], w) > 0 && cross(w, range[1]) > 0;

	/** The simplest turn that fits both lines: a whole direction when one fits, else the simplest fraction. */
	function simplestTurn(p1, p2) {
		const range = turnRange(p1, p2), whole = [];
		for (let d = 0; d < 8; d++) if (within(range, DIRS[d])) whole.push(d);
		if (whole.length === 1) return [whole[0], 0, 1];
		if (whole.length > 1) {
			// several whole turns fit: the one nearest the turn between the two phases held
			const hint = seenFrom(pairOf(p1.k, p1.a, p1.b), pairOf(p2.k, p2.a, p2.b));
			let best = -1, bt = 0, bb = 1;
			for (const d of whole) {
				const along = dot(DIRS[d], hint), top = along <= 0 ? -1 : along * along, bottom = dot(DIRS[d], DIRS[d]);
				if (best < 0 || top * bb > bt * bottom) { best = d; bt = top; bb = bottom; }
			}
			return [best, 0, 1];
		}
		for (let k = 0; k < 8; k++) {
			const A = DIRS[k], D = DIRS[next(k)];
			const inside = t => cross(A, t) >= 0 && cross(t, D) >= 0;
			if (inside(range[0]) && inside(range[1])) {
				const share = t => [cross(A, t), cross(A, t) + cross(t, D)];
				const s = simplestBetween(share(range[0]), share(range[1]));
				return [k, s[0], s[1]];
			}
		}
		return null;
	}

	/** A chain of steps read as one line, or as two lines with the corner between them. */
	function readCorner(steps) {
		const N = steps.length, z = zoneOf(steps);
		if (z.f === N) return { lines: 1, line: readSteps(steps) };
		if (z.g > z.f) return { lines: 3 };
		const first = readSteps(steps.slice(0, z.g)), second = readSteps(steps.slice(z.f));
		return { lines: 2, f: z.f, g: z.g, first, second, range: turnRange(first, second), turn: simplestTurn(first, second) };
	}

	const core = {
		DIRS, ARROWS, pairOf, phaseOf, show, turnBy, seenFrom, stepsOf, pointsOf, farey, ringOf,
		newReader, feed, heldPhase, heldRange, readSteps, simplestBetween, zoneOf, turnRange, within, simplestTurn, readCorner,
	};

	// -----------------------------------------------------------------------------------------------------------
	// 6. The visual (browser)
	// -----------------------------------------------------------------------------------------------------------

	const CSS = `
body.ph-body{margin:0;background:#fff}
.ph{--ink:#1f1e1d;--bg:#fff;--panel:#f3f2ec;--line:#d6d4cb;--muted:#6b6a64;--accent:#1f6feb;--moved:#7f77dd;--zone:#ef9f27;--foot:#888780;
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg);max-width:960px;margin:0 auto;padding:24px 16px 72px}
@media (prefers-color-scheme:dark){body.ph-body{background:#1b1b1a}
.ph{--ink:#ecebe6;--bg:#1b1b1a;--panel:#272725;--line:#3d3d39;--muted:#a5a49c;--accent:#6ea8fe}}
.ph h1{font-size:24px;font-weight:600;margin:0 0 6px}
.ph h2{font-size:18px;font-weight:600;margin:44px 0 6px}
.ph p{margin:0 0 12px;color:var(--muted);max-width:74ch}
.ph code{font-family:ui-monospace,Consolas,monospace;font-size:13px;color:var(--ink)}
.ph-row{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap}
.ph-grid{flex:none;background:var(--bg);border:1px solid var(--line)}
.ph-gl{stroke:var(--line);stroke-width:.5;fill:none}
.ph-ink{fill:var(--ink)}.ph-foot{fill:var(--foot)}.ph-moved{fill:var(--moved)}.ph-zone{fill:var(--zone)}
.ph-side{flex:1;min-width:260px}
.ph-cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.ph-card{background:var(--panel);border-radius:8px;padding:10px 12px}
.ph-k{font-size:13px;color:var(--muted);margin-top:12px}
.ph-card .ph-k{margin-top:0}
.ph-v{font-size:21px;font-weight:600}
.ph-steps,.ph-rems{display:grid;font-family:ui-monospace,Consolas,monospace;text-align:center}
.ph-steps{font-size:16px;margin-top:4px}.ph-rems{font-size:12px;color:var(--muted)}
.ph-turned{color:var(--accent);font-weight:700}
.ph-legend{font-size:12px;color:var(--muted);margin-top:14px}
.ph-ctl{display:flex;align-items:center;gap:12px;margin:12px 0}
.ph-ctl input[type=range]{flex:1;accent-color:var(--accent)}
.ph-ctl label,.ph-ctl span{font-size:14px;color:var(--muted)}
.ph-ctl span{min-width:24px;color:var(--ink);font-weight:600}
.ph button,.ph select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:4px 12px;cursor:pointer}
.ph select{flex:1;padding:6px 8px}
.ph button:hover{border-color:var(--muted)}
`;

	const controls = (p, label, min, max, value) => `
<div class="ph-ctl"><button id="ph-${p}-prev" aria-label="Previous notch">◀</button><input type="range" id="ph-${p}-notch" min="0" max="1" value="0" step="1" aria-label="Notch"><button id="ph-${p}-next" aria-label="Next notch">▶</button><button id="ph-${p}-play" style="min-width:76px">Play</button></div>
<div class="ph-ctl"><label for="ph-${p}-len">${label}</label><input type="range" id="ph-${p}-len" min="${min}" max="${max}" value="${value}" step="1"><span id="ph-${p}-lenv">${value}</span></div>`;
	const card = (id, label) => `<div class="ph-card"><div class="ph-k">${label}</div><div class="ph-v" id="ph-${id}"></div></div>`;
	const svg = (id, label) => `<svg class="ph-grid" id="ph-${id}" width="324" height="324" viewBox="0 0 324 324" role="img" aria-label="${label}"></svg>`;

	const HTML = `
<h1>Phases: lines and corners in whole numbers</h1>
<p>The pictures that go with <code>docs/algorithm-phases.md</code>. Every line here is drawn, turned and read back from its pixels with whole numbers alone.</p>

<h2>1. A line, turned one notch at a time</h2>
<p>A call of <code>line(X, laps, phase)</code>. The phase is <code>k + a/b</code>: of every <code>b</code> steps, <code>a</code> go in direction <code>k + 1</code> and the rest in direction <code>k</code>. Turning takes the next fraction. Press Play and watch which pixels move.</p>
<div class="ph-row">${svg('l-svg', 'Pixel grid with the line')}
<div class="ph-side">
<div class="ph-cards">${card('l-phase', 'Phase')}${card('l-notchv', 'Notch')}</div>
<div class="ph-k">The phase as a pair of whole numbers</div><div id="ph-l-pair"></div>
<div class="ph-k">Steps, with the remainder under each</div>
<div class="ph-steps" id="ph-l-steps"></div><div class="ph-rems" id="ph-l-rems"></div>
<div class="ph-k">Moved from the notch before</div><div id="ph-l-moved"></div>
<div class="ph-k">What a call holds as it reads these pixels</div><div id="ph-l-read"></div>
<div class="ph-k">At the end it fits any phase between</div><div id="ph-l-range"></div>
<div class="ph-legend">Gray is the foot. Purple pixels moved from the notch before. Blue steps are where the remainder came round and the line stepped sideways.</div>
</div></div>
${controls('l', 'Steps in the line', 3, 13, 13)}

<h2>2. A corner, turned one notch at a time</h2>
<p>Two calls of <code>line</code> and one number between them, the turn. Both lines change at every notch. The turn read from the pixels stays the same.</p>
<div class="ph-row">${svg('c-svg', 'Pixel grid with the corner')}
<div class="ph-side">
<div class="ph-cards">${card('c-read', 'Turn read')}${card('c-drawn', 'Turn drawn')}${card('c-first', 'First line reads')}${card('c-second', 'Second line reads')}</div>
<div class="ph-k">The turn fits anything between</div><div id="ph-c-range"></div>
<div class="ph-k">Corner zone</div><div id="ph-c-zone"></div>
<div class="ph-legend">Dark pixels can only be the first line, purple only the second. Amber is the corner zone, which either line could claim.</div>
</div></div>
<div class="ph-ctl"><label for="ph-c-turn">Turn</label><select id="ph-c-turn">
<option value="0,1">2 (a quarter turn left)</option>
<option value="1,1">1 (an eighth left)</option>
<option value="-1,1">3 (three eighths left)</option>
<option value="0,-1">6 (a quarter turn right)</option>
<option value="1,-1">7 (an eighth right)</option>
<option value="-1,-1">5 (three eighths right)</option>
<option value="2,1">0 + 1/2</option>
<option value="1,2">1 + 1/2</option>
<option value="3,1">0 + 1/3</option>
<option value="3,2">0 + 2/3</option>
<option value="4,1">0 + 1/4</option>
</select></div>
${controls('c', 'Steps in each line', 5, 13, 13)}

<h2>3. A square: four lines, each a quarter turn on from the last</h2>
<p>One loop: <code>line</code>, turn 2, four laps. A quarter turn maps the grid onto itself, so the four sides are the same pattern and the loop closes exactly at every notch.</p>
<div class="ph-row">${svg('s-svg', 'Pixel grid with the square')}
<div class="ph-side">
<div class="ph-cards">${card('s-phase', 'First side, phase')}${card('s-turns', 'Corners read')}</div>
<div class="ph-k">The four sides, as phases</div><div id="ph-s-sides"></div>
<div class="ph-k">The four sides, as pairs</div><div id="ph-s-pairs"></div>
<div class="ph-k">The loop</div><div id="ph-s-closed"></div>
<div class="ph-legend">Amber pixels are the four corners. The sides alternate dark and purple.</div>
</div></div>
${controls('s', 'Steps in each side', 3, 12, 8)}
`;

	function buildVisual(root) {
		const C = 12, G = 27, O = 13, W = C * G;
		if (root === document.body) document.body.classList.add('ph-body');
		const style = document.createElement('style');
		style.textContent = CSS;
		document.head.appendChild(style);
		const wrap = document.createElement('div');
		wrap.className = 'ph';
		wrap.innerHTML = HTML;
		root.appendChild(wrap);
		const $ = id => wrap.querySelector('#ph-' + id);

		let gridPath = '';
		for (let i = 0; i <= G; i++) gridPath += 'M' + i * C + ' 0V' + W + 'M0 ' + i * C + 'H' + W;
		const grid = id => { const el = $(id); el.innerHTML = '<path class="ph-gl" d="' + gridPath + '"/><g></g>'; return el.lastChild; };
		const rect = (x, y, cls) => '<rect class="' + cls + '" x="' + (O + x) * C + '" y="' + (O - y) * C + '" width="' + C + '" height="' + C + '"/>';

		/** One turning control: a ring of notches for the chosen length, a slider, two arrows and Play. */
		function turner(p, draw) {
			const len = $(p + '-len'), slider = $(p + '-notch');
			const st = { n: +len.value, ring: ringOf(+len.value), t: 0 };
			let timer = null;
			const go = x => { st.t = ((x % st.ring.length) + st.ring.length) % st.ring.length; slider.value = st.t; draw(st); };
			slider.max = st.ring.length - 1;
			slider.addEventListener('input', () => go(+slider.value));
			$(p + '-prev').addEventListener('click', () => go(st.t - 1));
			$(p + '-next').addEventListener('click', () => go(st.t + 1));
			$(p + '-play').addEventListener('click', e => {
				if (timer) { clearInterval(timer); timer = null; e.target.textContent = 'Play'; }
				else { timer = setInterval(() => go(st.t + 1), 150); e.target.textContent = 'Pause'; }
			});
			len.addEventListener('input', () => {
				// keep the notch nearest the phase it had, compared as fractions
				const cur = st.ring[st.t], X = cur[0] * cur[2] + cur[1], Y = cur[2];
				st.n = +len.value;
				$(p + '-lenv').textContent = st.n;
				st.ring = ringOf(st.n);
				slider.max = st.ring.length - 1;
				let best = 0, bt = -1, bb = 1;
				st.ring.forEach((r, i) => {
					const top = Math.abs(X * r[2] - (r[0] * r[2] + r[1]) * Y), bottom = r[2];
					if (bt < 0 || top * bb < bt * bottom) { best = i; bt = top; bb = bottom; }
				});
				go(best);
			});
			st.redraw = () => draw(st);
			go(0);
			return st;
		}

		// 1. the line
		const lineG = grid('l-svg');
		turner('l', st => {
			const [k, a, b] = st.ring[st.t], before = st.ring[(st.t + st.ring.length - 1) % st.ring.length];
			const steps = stepsOf(k, a, b, st.n, 0), pts = pointsOf(steps);
			const old = pointsOf(stepsOf(before[0], before[1], before[2], st.n, 0)), moved = [];
			let h = '';
			pts.forEach((q, i) => {
				const mv = q[0] !== old[i][0] || q[1] !== old[i][1];
				if (mv) moved.push(i);
				h += rect(q[0], q[1], i === 0 ? 'ph-foot' : mv ? 'ph-moved' : 'ph-ink');
			});
			lineG.innerHTML = h;
			$('l-phase').textContent = show([k, a, b]);
			$('l-notchv').textContent = st.t + ' of ' + st.ring.length;
			$('l-pair').textContent = '(' + pairOf(k, a, b).join(', ') + ')';
			let e = 0, sh = '', rh = '';
			for (let i = 0; i < st.n; i++) {
				e += a;
				const turned = e >= b;
				if (turned) e -= b;
				sh += '<span' + (turned ? ' class="ph-turned"' : '') + '>' + ARROWS[steps[i]] + '</span>';
				rh += '<span>' + e + '</span>';
			}
			const cols = 'repeat(' + st.n + ',minmax(0,1fr))';
			$('l-steps').style.gridTemplateColumns = cols;
			$('l-rems').style.gridTemplateColumns = cols;
			$('l-steps').innerHTML = sh;
			$('l-rems').innerHTML = rh;
			$('l-moved').textContent = moved.length === 0 ? 'nothing'
				: moved.length === st.n ? 'every pixel, one place each'
				: (moved.length === 1 ? 'pixel ' : 'pixels ') + moved.join(', ') + (moved.length > 1 ? ' (every ' + b + 'th)' : '') + ', one place';
			const s = newReader(), heldList = [];
			let last = '';
			steps.forEach((d, i) => {
				feed(s, d);
				const now = show(heldPhase(s));
				if (now !== last) { heldList.push(i === 0 ? now : now + ' from step ' + (i + 1)); last = now; }
			});
			$('l-read').textContent = heldList.join(', then ');
			const r = heldRange(s);
			$('l-range').textContent = show(phaseOf(r[0])) + '  and  ' + show(phaseOf(r[1]));
		});

		// 2. the corner
		const cornerG = grid('c-svg'), turnSel = $('c-turn');
		const cornerSt = turner('c', st => {
			const [k, a, b] = st.ring[st.t], w = turnSel.value.split(',').map(Number);
			const p2 = phaseOf(turnBy(pairOf(k, a, b), w));
			const steps = stepsOf(k, a, b, st.n, 0).concat(stepsOf(p2[0], p2[1], p2[2], st.n, 0)), pts = pointsOf(steps);
			const c = readCorner(steps), cx = pts[st.n][0], cy = pts[st.n][1];
			let h = '';
			pts.forEach((q, i) => { h += rect(q[0] - cx, q[1] - cy, c.lines !== 2 || i < c.g ? 'ph-ink' : i > c.f ? 'ph-moved' : 'ph-zone'); });
			cornerG.innerHTML = h;
			$('c-drawn').textContent = show(phaseOf(w));
			if (c.lines === 2) {
				$('c-read').textContent = show(c.turn);
				$('c-first').textContent = show([c.first.k, c.first.a, c.first.b]);
				$('c-second').textContent = show([c.second.k, c.second.a, c.second.b]);
				$('c-range').textContent = show(phaseOf(c.range[0])) + '  and  ' + show(phaseOf(c.range[1]));
				const width = c.f - c.g + 1;
				$('c-zone').textContent = width === 1 ? '1 pixel: the corner is exact' : width + ' pixels could be the corner';
			} else {
				$('c-read').textContent = c.lines === 1 ? 'one line' : 'three lines';
				$('c-first').textContent = c.lines === 1 ? show([c.line.k, c.line.a, c.line.b]) : '-';
				$('c-second').textContent = '-';
				$('c-range').textContent = '-';
				$('c-zone').textContent = c.lines === 1 ? 'at this length the bend reads as one straight line' : '-';
			}
		});
		turnSel.addEventListener('change', () => cornerSt.redraw());

		// 3. the square
		const squareG = grid('s-svg');
		turner('s', st => {
			const [k, a, b] = st.ring[st.t], n = st.n;
			const side = stepsOf(k, a, b, n, 0), sides = [0, 1, 2, 3].map(j => side.map(d => (d + 2 * j) % 8));
			const pts = pointsOf(sides[0].concat(sides[1], sides[2], sides[3])), v = pts[n];
			const cx = Math.floor((v[0] - v[1]) / 2), cy = Math.floor((v[0] + v[1]) / 2);
			let h = '';
			for (let i = 0; i < 4 * n; i++) h += rect(pts[i][0] - cx, pts[i][1] - cy, i % n === 0 ? 'ph-zone' : idiv(i, n) % 2 ? 'ph-moved' : 'ph-ink');
			squareG.innerHTML = h;
			const turns = [0, 1, 2, 3].map(j => {
				const c = readCorner(sides[j].concat(sides[(j + 1) % 4]));
				return c.lines === 2 ? show(c.turn) : c.lines === 1 ? 'one line' : 'three lines';
			});
			$('s-phase').textContent = show([k, a, b]);
			$('s-turns').textContent = turns.join(', ');
			$('s-sides').textContent = [0, 1, 2, 3].map(j => show([(k + 2 * j) % 8, a, b])).join(',   ');
			const pair = pairOf(k, a, b), pairs = [pair];
			for (let j = 1; j < 4; j++) pairs.push(turnBy(pairs[j - 1], [0, 1]));
			$('s-pairs').textContent = pairs.map(q => '(' + q.join(', ') + ')').join('   ');
			const end = pts[4 * n];
			$('s-closed').textContent = end[0] === 0 && end[1] === 0 ? 'closes exactly: the last step lands on the first pixel' : 'does not close';
		});
	}

	// -----------------------------------------------------------------------------------------------------------
	// 7. The checks (node)
	// -----------------------------------------------------------------------------------------------------------

	function runChecks() {
		const out = s => console.log(s);
		const pad = (v, n) => String(v).padStart(n);
		const pct = (x, of) => (of ? ((100 * x) / of).toFixed(1) + '%' : '-');
		const started = Date.now();

		/**
		 * Brute force, the reference for everything below. turned[i] is 1 where step i went in direction k + 1.
		 * The slopes s for which some start c gives y = floor(s * x + c) at every pixel form the open range
		 * (lo, hi), and the pattern is straight exactly when lo < hi.
		 */
		function bruteRange(turned) {
			const y = [0];
			for (const t of turned) y.push(y[y.length - 1] + t);
			let lo = [-1, 1], hi = [2, 1];
			for (let i = 0; i < y.length; i++) for (let j = i + 1; j < y.length; j++) {
				const l = [y[j] - y[i] - 1, j - i], h = [y[j] - y[i] + 1, j - i];
				if (less(lo, l)) lo = l;
				if (less(h, hi)) hi = h;
			}
			return { lo, hi, straight: less(lo, hi) };
		}
		/** Any two stretches of the same length differ by at most one turned step. */
		function balanced(turned) {
			const pre = [0];
			for (const t of turned) pre.push(pre[pre.length - 1] + t);
			for (let L = 1; L <= turned.length; L++) {
				let mn = 1e9, mx = -1;
				for (let i = 0; i + L <= turned.length; i++) { const c = pre[i + L] - pre[i]; if (c < mn) mn = c; if (c > mx) mx = c; }
				if (mx - mn > 1) return false;
			}
			return true;
		}
		/** The reference piece for a chain of steps: phase and range from brute force, or null. */
		const refMemo = new Map();
		function refPiece(steps) {
			const key = steps.join('');
			if (refMemo.has(key)) return refMemo.get(key);
			const n = steps.length, set = [...new Set(steps)];
			let res = null;
			if (set.length === 1) {
				const d = set[0], ones = bruteRange(new Array(n).fill(1)), zeros = bruteRange(new Array(n).fill(0));
				res = { n, k: d, a: 0, b: 1, range: [pairOf(prev(d), ones.lo[0], ones.lo[1]), pairOf(d, zeros.hi[0], zeros.hi[1])] };
			} else if (set.length === 2) {
				const k = next(set[0]) === set[1] ? set[0] : next(set[1]) === set[0] ? set[1] : -1;
				if (k >= 0) {
					const ref = bruteRange(steps.map(d => (d === k ? 0 : 1)));
					if (ref.straight) {
						const s = simplestBetween(ref.lo, ref.hi);
						res = { n, k, a: s[0], b: s[1], range: [pairOf(k, ref.lo[0], ref.lo[1]), pairOf(k, ref.hi[0], ref.hi[1])] };
					}
				}
			}
			refMemo.set(key, res);
			return res;
		}
		const samePiece = (p, q) => (!p && !q) || (!!p && !!q && p.k === q.k && p.a === q.a && p.b === q.b && sameDir(p.range[0], q.range[0]) && sameDir(p.range[1], q.range[1]));

		out('PHASES: every check in whole numbers\n');

		// ---- 1. reading one line -------------------------------------------------------------------------------
		const N = 13;
		const phi = n => { let c = 0; for (let i = 1; i <= n; i++) if (gcd(i, n) === 1) c++; return c; };
		const c1 = { words: 0, accept: 0, held: 0, bottom: 0, edges: 0, range: 0, redraw: 0, other: 0, balanced: 0, count: 0 };
		const byLength = [];
		for (let n = 1; n <= N; n++) {
			let straightHere = 0;
			for (let bits = 0; bits < (1 << n); bits++) {
				const turned = [];
				for (let i = 0; i < n; i++) turned.push((bits >> i) & 1);
				const ref = bruteRange(turned);
				if (ref.straight) straightHere++;
				if (balanced(turned) !== ref.straight) c1.balanced++;
				for (let k = 0; k < 8; k++) {
					c1.words++;
					const steps = turned.map(t => (t ? next(k) : k));
					const s = newReader();
					let ok = true;
					for (const d of steps) if (!feed(s, d)) { ok = false; break; }
					if (ok !== ref.straight) { c1.accept++; continue; }
					if (!ok) continue;
					const got = pieceOf(s), want = refPiece(steps);
					if (got.k !== want.k || got.a !== want.a || got.b !== want.b) c1.held++;
					if (got.b > n) c1.bottom++;
					if (!sameDir(got.range[0], want.range[0]) || !sameDir(got.range[1], want.range[1])) c1.range++;
					if (s.k >= 0) {
						// the four pixels kept, against their definition
						const pts = [[0, 0]];
						for (const t of turned) { const p = pts[pts.length - 1]; pts.push([p[0] + 1, p[1] + (s.k === k ? t : 1 - t)]); }
						const rs = pts.map(p => s.a * p[0] - s.b * p[1]), mn = Math.min(...rs);
						const U = pts.filter((p, i) => rs[i] === mn), L = pts.filter((p, i) => rs[i] === mn + s.b - 1);
						const eq = (p, q) => p[0] === q[0] && p[1] === q[1];
						if (mn !== s.m || !L.length || !eq(U[0], s.UF) || !eq(U[U.length - 1], s.UL) || !eq(L[0], s.LF) || !eq(L[L.length - 1], s.LL)) c1.edges++;
					}
					// the phase held, with the start remainder -m, draws the same pixels again
					if (stepsOf(got.k, got.a, got.b, n, -s.m).join('') !== steps.join('')) c1.redraw++;
					// the same pixels read from the other end
					const s2 = newReader();
					let ok2 = true;
					for (let i = n - 1; i >= 0; i--) if (!feed(s2, back(steps[i]))) { ok2 = false; break; }
					const other = ok2 ? pieceOf(s2) : null;
					if (!other || other.k !== back(got.k) || other.a !== got.a || other.b !== got.b
						|| !sameDir(other.range[0], [-got.range[0][0], -got.range[0][1]]) || !sameDir(other.range[1], [-got.range[1][0], -got.range[1][1]])) c1.other++;
				}
			}
			let expect = 1;
			for (let i = 1; i <= n; i++) expect += (n - i + 1) * phi(i);
			if (expect !== straightHere) c1.count++;
			byLength.push(straightHere);
		}
		out('1. READING ONE LINE: every pattern of 1 to ' + N + ' steps over two neighbouring directions, in each of the 8 octants');
		out('   patterns tried: ' + c1.words + ' (' + c1.words / 8 + ' in each octant)');
		out('   straight patterns by length 1..' + N + ': ' + byLength.join(' '));
		out('   of the ' + (1 << N) + ' patterns of ' + N + ' steps, straight: ' + byLength[N - 1]);
		out('   the reader takes a pattern that is not straight, or stops on one that is: ' + c1.accept);
		out('   the phase held is not the simplest one that fits: ' + c1.held);
		out('   the bottom number of the phase held is larger than the steps so far: ' + c1.bottom);
		out('   the four pixels the reader keeps differ from their definition: ' + c1.edges);
		out('   the range of fitting phases read off those four pixels differs from brute force: ' + c1.range);
		out('   the phase held, drawn again from the start remainder the reader holds, gives other pixels: ' + c1.redraw);
		out('   reading from the other end gives another phase or range: ' + c1.other);
		out('   "equal stretches differ by at most one turned step" disagrees with brute force: ' + c1.balanced);
		out('   count of straight patterns differs from 1 + sum of (n - i + 1) * phi(i): ' + c1.count);

		// ---- 2. drawing and turning ----------------------------------------------------------------------------
		out('\n2. DRAWING AND TURNING: a line of n steps at every notch, all the way round');
		out('   steps  notches   moved pixels are not "every d-th, one place"   read back as another notch');
		for (const n of [3, 5, 8, 13]) {
			const ring = ringOf(n);
			let badMove = 0, badRead = 0;
			for (let t = 0; t < ring.length; t++) {
				const [k, a, b] = ring[t], [k2, a2, b2] = ring[(t + 1) % ring.length];
				const steps = stepsOf(k, a, b, n, 0), p = pointsOf(steps), q = pointsOf(stepsOf(k2, a2, b2, n, 0)), moved = [];
				for (let i = 0; i <= n; i++) if (p[i][0] !== q[i][0] || p[i][1] !== q[i][1]) moved.push(i);
				const d = a2 === 0 ? 1 : b2, expect = [];
				for (let i = d; i <= n; i += d) expect.push(i);
				if (moved.join() !== expect.join()) badMove++;
				for (const i of moved) if (Math.abs(p[i][0] - q[i][0]) + Math.abs(p[i][1] - q[i][1]) !== 1) badMove++;
				const piece = readSteps(steps);
				if (!piece || !samePhase([piece.k, piece.a, piece.b], [k, a, b])) badRead++;
			}
			out('   ' + pad(n, 5) + pad(ring.length, 9) + pad(badMove, 30) + pad(badRead, 38));
		}
		out('   the same lines entered at every place in their period (every starting remainder):');
		out('   steps    lines   not straight   drawn phase outside the range held   read back as the notch drawn');
		for (const n of [3, 5, 8, 13]) {
			let lines = 0, notStraight = 0, outside = 0, exact = 0;
			for (const [k, a, b] of ringOf(n)) for (let e0 = 0; e0 < b; e0++) {
				lines++;
				const piece = readSteps(stepsOf(k, a, b, n, e0));
				if (!piece) { notStraight++; continue; }
				if (!within(piece.range, pairOf(k, a, b))) outside++;
				if (samePhase([piece.k, piece.a, piece.b], [k, a, b])) exact++;
			}
			out('   ' + pad(n, 5) + pad(lines, 9) + pad(notStraight, 15) + pad(outside, 25) + pad(exact + ' (' + pct(exact, lines) + ')', 35));
		}
		{
			const seen = new Set();
			let wrong = 0;
			const word = (a, b) => stepsOf(0, a, b, b, 0).join('');
			for (let n = 1; n <= N; n++) {
				const F = farey(n);
				for (let i = 0; i + 1 < F.length; i++) {
					const [a, b] = F[i], [c, d] = F[i + 1], key = a + '/' + b + ' ' + c + '/' + d;
					if (seen.has(key)) continue;
					seen.add(key);
					if (word(a + c, b + d) !== word(a, b) + word(c, d)) wrong++;
				}
			}
			out('   joining rule, the pattern of (a+c)/(b+d) is the pattern of a/b followed by that of c/d:');
			out('   neighbouring notches tried (bottom numbers up to ' + N + '): ' + seen.size + '; wrong: ' + wrong);
		}

		// ---- 3. corners ----------------------------------------------------------------------------------------
		const TURNS = [[0, 1], [1, 1], [-1, 1], [0, -1], [1, -1], [-1, -1], [2, 1], [1, 2], [2, -1], [3, 1], [3, 2], [1, 3], [4, 1], [5, 2], [5, 1]];
		out('\n3. CORNERS: line, turn, line. The first line at every notch and every starting remainder, the second at three');
		out('   "zone left out": each line is read from the pixels only it can claim. "first line greedy": the first line takes the zone.');
		out('   "corner known": the two lines are cut at the pixel the corner was drawn at, which a reader cannot know.');
		const total = { two: 0, fit: 0, one: 0, three: 0, cases: 0, pieces: 0, pieceDiff: 0 };
		const checked = new Set();
		const piece = steps => {
			const p = readSteps(steps), key = steps.join('');
			if (!checked.has(key)) { checked.add(key); total.pieces++; if (!samePiece(p, refPiece(steps))) total.pieceDiff++; }
			return p;
		};
		for (const n of [5, 8, 13]) {
			out('\n   LINES OF ' + n + ' STEPS EACH');
			out('   turn drawn   corners  one line  3 lines |  zone left out: fits   exact | first line greedy: fits   exact | corner known: exact | zone pixels avg / max');
			for (const w of TURNS) {
				const want = phaseOf(w);
				const c = { cases: 0, one: 0, three: 0, fitC: 0, exC: 0, fitF: 0, exF: 0, exT: 0, zsum: 0, zmax: 0 };
				for (const [k, a, b] of ringOf(n)) {
					const [k2, a2, b2] = phaseOf(turnBy(pairOf(k, a, b), w));
					const starts = [...new Set([0, idiv(b2, 3), idiv(2 * b2, 3)])];
					for (let e0 = 0; e0 < b; e0++) for (const e2 of starts) {
						const st = stepsOf(k, a, b, n, e0).concat(stepsOf(k2, a2, b2, n, e2));
						c.cases++;
						const z = zoneOf(st);
						if (z.f === st.length) { c.one++; continue; }
						if (z.g > z.f) { c.three++; continue; }
						const width = z.f - z.g + 1;
						c.zsum += width;
						if (width > c.zmax) c.zmax = width;
						const p1 = piece(st.slice(0, z.g)), p2 = piece(st.slice(z.f)), q1 = piece(st.slice(0, z.f));
						if (within(turnRange(p1, p2), w)) c.fitC++;
						if (samePhase(simplestTurn(p1, p2), want)) c.exC++;
						if (within(turnRange(q1, p2), w)) c.fitF++;
						if (samePhase(simplestTurn(q1, p2), want)) c.exF++;
						if (samePhase(simplestTurn(piece(st.slice(0, n)), piece(st.slice(n))), want)) c.exT++;
					}
				}
				const two = c.cases - c.one - c.three;
				total.cases += c.cases; total.two += two; total.fit += c.fitC; total.one += c.one; total.three += c.three;
				out('   ' + show(want).padEnd(10) + pad(c.cases, 10) + pad(c.one, 10) + pad(c.three, 9) + ' |' + pad(c.fitC + '/' + two, 21) + pad(pct(c.exC, two), 8)
					+ ' |' + pad(pct(c.fitF, two), 24) + pad(pct(c.exF, two), 8) + ' |' + pad(pct(c.exT, two), 20) + ' |' + pad((c.zsum / (two || 1)).toFixed(2) + ' / ' + c.zmax, 15));
			}
		}
		out('\n   corners drawn: ' + total.cases + '; read as two lines: ' + total.two + '; as one line: ' + total.one + '; as three: ' + total.three);
		out('   with the zone left out, the drawn turn lies inside the range read: ' + total.fit + ' of ' + total.two);
		out('   stretches read as a line on the way (up to 26 steps): ' + total.pieces + '; differing from brute force: ' + total.pieceDiff);

		// ---- 4. squares ----------------------------------------------------------------------------------------
		out('\n4. SQUARES: line, turn 2, four laps. Every notch and every starting remainder');
		out('   steps a side   squares   loop does not close   corners   corners not read as turn 2');
		for (const n of [5, 8, 13]) {
			let squares = 0, open = 0, corners = 0, bad = 0;
			for (const [k, a, b] of ringOf(n)) for (let e0 = 0; e0 < b; e0++) {
				squares++;
				const side = stepsOf(k, a, b, n, e0), sides = [0, 1, 2, 3].map(j => side.map(d => (d + 2 * j) % 8));
				const end = pointsOf(sides[0].concat(sides[1], sides[2], sides[3]))[4 * n];
				if (end[0] !== 0 || end[1] !== 0) open++;
				for (let j = 0; j < 4; j++) {
					corners++;
					const c = readCorner(sides[j].concat(sides[(j + 1) % 4]));
					if (c.lines !== 2 || !samePhase(c.turn, [2, 0, 1])) bad++;
				}
			}
			out('   ' + pad(n, 12) + pad(squares, 10) + pad(open, 22) + pad(corners, 10) + pad(bad, 28));
		}

		// ---- 5. the examples the document quotes ---------------------------------------------------------------
		out('\n5. EXAMPLES');
		const arrows = st => st.map(d => ARROWS[d]).join(' ');
		const rems = (a, b, n) => { let e = 0; const r = []; for (let i = 0; i < n; i++) { e += a; if (e >= b) e -= b; r.push(e); } return r.join('  '); };
		out('   phase 0 + 2/5    remainder: ' + rems(2, 5, 5) + '    steps: ' + arrows(stepsOf(0, 2, 5, 5, 0)));
		out('   phase 2 + 2/5    remainder: ' + rems(2, 5, 5) + '    steps: ' + arrows(stepsOf(2, 2, 5, 5, 0)));
		out('   one period of each notch a line of 5 steps can show in octant 0:');
		for (const [a, b] of farey(5)) out('      0 + ' + (a + '/' + b).padEnd(5) + arrows(stepsOf(0, a, b, b, 0)));
		out('   a 14-pixel upright line turned notch by notch; each digit is how far that pixel has moved sideways, foot first:');
		{
			const ring = ringOf(13).filter(r => r[0] === 2);
			let before = null;
			ring.forEach((r, t) => {
				const pts = pointsOf(stepsOf(r[0], r[1], r[2], 13, 0)), moved = [];
				if (before) pts.forEach((p, i) => { if (p[0] !== before[i][0]) moved.push(i); });
				before = pts;
				if (t <= 12 || t === ring.length - 1) out('      notch ' + pad(t, 2) + '  ' + (r[1] + '/' + r[2]).padEnd(6) + pts.map(p => -p[0]).join('') + (moved.length ? '   moved: ' + moved.join(', ') : ''));
				if (t === 13) out('      ...');
			});
			out('      notch 58  1/1   ' + pointsOf(stepsOf(3, 0, 1, 13, 0)).map(p => (-p[0]).toString(36)).join('') + '   every pixel (a = 10, b = 11, c = 12, d = 13)');
		}
		function trace(title, steps) {
			out('\n   ' + title + '\n   steps: ' + arrows(steps));
			const s = newReader();
			let last = '';
			for (let i = 0; i < steps.length; i++) {
				if (!feed(s, steps[i])) { out('     step ' + pad(i + 1, 2) + ' ' + ARROWS[steps[i]] + '  no line fits: the call ends at the pixel before'); break; }
				const held = show(heldPhase(s)), r = heldRange(s);
				out('     step ' + pad(i + 1, 2) + ' ' + ARROWS[steps[i]] + '  holds ' + held.padEnd(9) + (held !== last ? '<- new' : '      ')
					+ '  fits between ' + show(phaseOf(r[0])) + ' and ' + show(phaseOf(r[1])) + (s.k >= 0 ? '   a/b ' + s.a + '/' + s.b + ', m ' + s.m + ', UF ' + s.UF + ' UL ' + s.UL + ' LF ' + s.LF + ' LL ' + s.LL : ''));
				last = held;
			}
		}
		trace('a line at 0 + 5/13', stepsOf(0, 5, 13, 13, 0));
		trace('a line at 0 + 2/5', stepsOf(0, 2, 5, 13, 0));
		trace('upright with the top pixel moved', stepsOf(2, 1, 13, 13, 0));
		trace('upright with the top pixel moved one way and the bottom pixel the other', [3].concat(new Array(11).fill(2), [3]));
		trace('a line at 0 + 1/3 that turns a corner', [0, 0, 1, 0, 0, 1, 1, 1, 1]);
		{
			const F = farey(13), i = F.findIndex(f => f[0] === 2 && f[1] === 5);
			const p = pointsOf(stepsOf(0, 2, 5, 13, 0)), q = pointsOf(stepsOf(0, F[i + 1][0], F[i + 1][1], 13, 0)), moved = [];
			for (let j = 0; j <= 13; j++) if (p[j][1] !== q[j][1]) moved.push(j);
			out('\n   the notches either side of 2/5 on a 13-step line: ' + F[i - 1].join('/') + ' and ' + F[i + 1].join('/') + '; from 2/5 to ' + F[i + 1].join('/') + ' the pixels that move: ' + moved.join(', '));
		}
		out('\n   turning pairs');
		for (const [u, w] of [[[5, 2], [0, 1]], [[5, 2], [1, 1]], [[4, 1], [2, 1]], [[3, 1], [1, 2]]]) {
			const v = turnBy(u, w);
			out('      (' + u + ') at phase ' + show(phaseOf(u)) + ', turned by (' + w + ') which is turn ' + show(phaseOf(w)) + ', gives (' + v + ') at phase ' + show(phaseOf(v))
				+ '; read back, the second seen from the first is (' + prim(seenFrom(u, v)) + ')');
		}
		function explain(title, steps) {
			out('\n   ' + title + '\n   steps: ' + arrows(steps));
			const c = readCorner(steps);
			if (c.lines !== 2) { out('     reads as ' + (c.lines === 1 ? 'one line at ' + show([c.line.k, c.line.a, c.line.b]) : 'three lines')); return; }
			out('     the first line reaches pixel ' + c.f + '; the second reaches back to pixel ' + c.g + '; zone: pixels ' + c.g + ' to ' + c.f);
			out('     first line, from the pixels only it can claim: ' + c.first.n + ' steps, holds ' + show([c.first.k, c.first.a, c.first.b]) + ', fits between (' + prim(c.first.range[0]) + ') and (' + prim(c.first.range[1]) + ')');
			out('     second line, from the pixels only it can claim: ' + c.second.n + ' steps, holds ' + show([c.second.k, c.second.a, c.second.b]) + ', fits between (' + prim(c.second.range[0]) + ') and (' + prim(c.second.range[1]) + ')');
			out('     the turn fits between (' + prim(c.range[0]) + ') and (' + prim(c.range[1]) + '), which is ' + show(phaseOf(c.range[0])) + ' and ' + show(phaseOf(c.range[1])) + '; the simplest turn is ' + show(c.turn));
		}
		explain('flat, then the diagonal', [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
		explain('a line at 0 + 1/3, then the same line a quarter turn on', stepsOf(0, 1, 3, 9, 0).concat(stepsOf(2, 1, 3, 9, 0)));
		{ const p = phaseOf(turnBy(pairOf(0, 2, 5), [1, 1])); explain('a line at 0 + 2/5, then turned an eighth, to ' + show(p), stepsOf(0, 2, 5, 13, 0).concat(stepsOf(p[0], p[1], p[2], 13, 0))); }
		{ const p = phaseOf(turnBy(pairOf(0, 1, 4), [2, 1])); explain('a line at 0 + 1/4, then turned by 0 + 1/2, to ' + show(p), stepsOf(0, 1, 4, 13, 0).concat(stepsOf(p[0], p[1], p[2], 13, 0))); }
		out('\ndone in ' + ((Date.now() - started) / 1000).toFixed(1) + ' s');
	}

	// -----------------------------------------------------------------------------------------------------------
	// 8. Today's brain (node, with libs/node built)
	// -----------------------------------------------------------------------------------------------------------

	async function runBrain() {
		const path = await import('node:path'), url = await import('node:url'), fs = await import('node:fs');
		const lib = path.resolve(path.dirname(path.resolve(process.argv[1])), '..', 'libs', 'node', 'index.js');
		if (!fs.existsSync(lib)) { console.log('libs/node/index.js was not found. Build the brain first.'); return; }
		let Brain;
		try { ({ Brain } = await import(url.pathToFileURL(lib).href)); }
		catch (e) { console.log('The brain could not be loaded: ' + e.message + '\nBuild libs/node first.'); return; }

		/** A fresh brain that sees a picture of pixels, and a way to show it frames and print what it built. */
		function fresh() {
			const brain = new Brain({ h: 256, policy: 'eventsToActions' });
			const x = brain.declareAxis('x'), y = brain.declareAxis('y');
			const dim = brain.declareChannel({ name: 'image', event: { name: 'pixel', resolution: 4 }, axes: [x, y] }).eventDim;
			brain.declareChannel({ name: 'digit', action: { name: 'digit', resolution: 10 } });
			let known = new Set();
			return {
				px: (colour, pts) => pts.map(([X, Y]) => ({ dim, bucket: colour, position: [X, Y] })),
				show(label, frames) {
					let stats;
					const apex = [];
					for (const f of frames) { brain.processFrame(f, []); stats = brain.getStats(); apex.push(stats.apexActivations); brain.resetContext(); }
					const now = new Set(brain.getDictionary().map(f => f.description));
					console.log(label + ': ' + frames.length + ' shows -> functions ' + stats.functions + ', apex per show [' + apex.join(' ') + ']');
					for (const d of now) if (!known.has(d)) console.log('     + ' + d);
					for (const d of known) if (!now.has(d)) console.log('     - ' + d);
					known = now;
				},
				dictionary() { console.log('\nDICTIONARY'); for (const f of brain.getDictionary()) console.log('  ' + f.description); },
			};
		}
		const run = (len, dx, dy, ox, oy) => Array.from({ length: len }, (_, i) => [ox + i * dx, oy + i * dy]);
		const lens = [3, 4, 5, 6, 7, 8];

		console.log('The board has +y pointing down. Offsets are printed as [time, x, y].\n');
		console.log('LINES: what today\'s brain builds when it is shown straight lines');
		{
			const b = fresh(), at = k => [2 + (k % 3), 3 + (k % 2)];
			// a staircase: runs of the given lengths, each one pixel down and right of the last one's end
			const stair = (runs, ox, oy) => { const p = []; let X = ox; runs.forEach((k, r) => { for (let i = 0; i < k; i++) p.push([X + i, oy + r]); X += k; }); return p; };
			b.show('flat, colour 1', lens.map((n, k) => b.px(1, run(n, 1, 0, ...at(k)))));
			b.show('flat, colour 2', lens.map((n, k) => b.px(2, run(n, 1, 0, ...at(k)))));
			b.show('flat, colour 3', lens.map((n, k) => b.px(3, run(n, 1, 0, ...at(k)))));
			b.show('upright, colour 1', lens.map((n, k) => b.px(1, run(n, 0, 1, ...at(k)))));
			b.show('diagonal down-right, colour 1', lens.map((n, k) => b.px(1, run(n, 1, 1, ...at(k)))));
			b.show('diagonal up-right, colour 1', lens.map((n, k) => b.px(1, run(n, 1, -1, 2 + (k % 3), 12 + (k % 2)))));
			const counts = [3, 4, 5, 3, 4, 5];
			for (const k of [3, 4, 2, 5]) b.show('staircase, runs of ' + k + ', colour 1', counts.map((n, i) => b.px(1, stair(new Array(n).fill(k), ...at(i)))));
			b.show('staircase, runs of 3, again', counts.map((n, i) => b.px(1, stair(new Array(n).fill(3), ...at(i)))));
			b.show('staircase, runs of 3, 6 to 8 runs', [6, 7, 8, 6, 7, 8].map((n, i) => b.px(1, stair(new Array(n).fill(3), ...at(i)))));
			b.show('staircase, mixed runs 3,4,3,4', counts.map((n, i) => b.px(1, stair(Array.from({ length: n }, (_, j) => 3 + (j % 2)), ...at(i)))));
			b.show('staircase, runs of 3, colour 2', counts.map((n, i) => b.px(2, stair(new Array(n).fill(3), ...at(i)))));
			b.dictionary();
		}
		console.log('\nCORNERS: what today\'s brain builds when it is shown corners');
		{
			const b = fresh(), at = k => [4 + (k % 3), 4 + (k % 2)];
			// two arms: n1 pixels in direction d1, then n2 more pixels in direction d2 from the corner pixel
			const bend = (n1, d1, n2, d2, ox, oy) => {
				const p = run(n1, d1[0], d1[1], ox, oy), [cx, cy] = p[p.length - 1];
				for (let i = 1; i <= n2; i++) p.push([cx + i * d2[0], cy + i * d2[1]]);
				return p;
			};
			const R = [1, 0], Dn = [0, 1], L = [-1, 0], DR = [1, 1];
			b.show('flat', lens.map((n, k) => b.px(1, run(n, 1, 0, ...at(k)))));
			b.show('upright', lens.map((n, k) => b.px(1, run(n, 0, 1, ...at(k)))));
			b.show('diagonal', lens.map((n, k) => b.px(1, run(n, 1, 1, ...at(k)))));
			b.show('corner flat 5 then down 5', lens.map((_, k) => b.px(1, bend(5, R, 5, Dn, ...at(k)))));
			b.show('corner flat 5 then down 5, again', lens.map((_, k) => b.px(1, bend(5, R, 5, Dn, ...at(k)))));
			b.show('corner flat 7 then down 7', lens.map((_, k) => b.px(1, bend(7, R, 7, Dn, ...at(k)))));
			b.show('corner flat 5 then down 3..8', lens.map((n, k) => b.px(1, bend(5, R, n, Dn, ...at(k)))));
			b.show('corner flat 3..8 then down 5', lens.map((n, k) => b.px(1, bend(n, R, 5, Dn, ...at(k)))));
			b.show('same corner turned a quarter: down 5 then left 5', lens.map((_, k) => b.px(1, bend(5, Dn, 5, L, 12 + (k % 3), 4 + (k % 2)))));
			b.show('corner flat 5 then diagonal 5', lens.map((_, k) => b.px(1, bend(5, R, 5, DR, ...at(k)))));
			b.dictionary();
		}
	}

	// -----------------------------------------------------------------------------------------------------------
	// 9. Serving the visual (node)
	// -----------------------------------------------------------------------------------------------------------

	async function serve(open) {
		const http = await import('node:http'), fs = await import('node:fs'), path = await import('node:path'), child = await import('node:child_process');
		const file = path.resolve(process.argv[1]);
		const page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
			+ '<title>Phases: lines and corners in whole numbers</title></head><body><script src="/algorithm-phases.js"></' + 'script></body></html>';
		const server = http.createServer((req, res) => {
			const where = (req.url || '/').split('?')[0];
			if (where === '/') { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' }); res.end(page); }
			else if (where === '/algorithm-phases.js') { res.writeHead(200, { 'content-type': 'text/javascript; charset=utf-8', 'cache-control': 'no-store' }); res.end(fs.readFileSync(file)); }
			else { res.writeHead(404); res.end(); }
		});
		server.on('error', e => { if (e.code === 'EADDRINUSE') server.listen(0, '127.0.0.1'); else throw e; });
		server.on('listening', () => {
			const address = 'http://127.0.0.1:' + server.address().port + '/';
			console.log('The visual is at ' + address + '\nPress Ctrl+C to stop.');
			if (!open) return;
			const command = process.platform === 'win32' ? 'start "" "' + address + '"' : process.platform === 'darwin' ? 'open "' + address + '"' : 'xdg-open "' + address + '"';
			child.exec(command, () => {});
		});
		server.listen(Number(process.env.PORT) || 8377, '127.0.0.1');
	}

	// -----------------------------------------------------------------------------------------------------------
	// Entry
	// -----------------------------------------------------------------------------------------------------------

	if (typeof document !== 'undefined') {
		const start = () => buildVisual(document.getElementById('phases') || document.body);
		if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
		else start();
	} else if (typeof process !== 'undefined') {
		const commonjs = typeof module !== 'undefined' && !!module && typeof require !== 'undefined';
		if (commonjs) module.exports = core;
		if (!commonjs || require.main === module) {
			const args = process.argv.slice(2), mode = args.find(a => !a.startsWith('--')) || 'show';
			const failed = e => { console.error(e); process.exitCode = 1; };
			if (mode === 'check') runChecks();
			else if (mode === 'brain') runBrain().catch(failed);
			else if (mode === 'show') serve(!args.includes('--no-open')).catch(failed);
			else console.log('Usage: node docs/algorithm-phases.js [show | check | brain] [--no-open]');
		}
	}
})();
