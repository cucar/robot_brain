/**
 * Phases: one function for every line, one for every corner, one rule for every curve. The working companion
 * of algorithm-phases.md, in one file with no dependencies.
 *
 *   node docs/algorithm-phases.js           opens the visual in a browser, served from this machine alone
 *   node docs/algorithm-phases.js check     re-runs every whole-number check the document quotes
 *   node docs/algorithm-phases.js brain     shows lines, corners, circles and a face to today's brain (libs/node
 *                                           has to be built)
 *   node docs/algorithm-phases.js lines     shows a line at every slope of a 14 by 14 grid to the brain with
 *                                           variables on, and prints the two functions it ends with and each line
 *                                           as one call (--brief leaves out the row for each line)
 *   <script src="algorithm-phases.js">      in any page: builds the visual in the element with id "phases",
 *                                           or in the body when there is none
 *
 * Everything works in whole numbers: no angle, no sine and no rounding takes part in drawing a line, an arc or
 * a circle, in turning a line, or in reading a line or an arc back from its pixels.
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

	// -----------------------------------------------------------------------------------------------------------
	// 6. Strokes: a line that turns its own pair
	// -----------------------------------------------------------------------------------------------------------

	/** A pair turned a quarter of the way round the ring. */
	const quarter = s => [-s[1], s[0]];

	/**
	 * The octant of a pair: the direction k with the pair between direction k and direction k + 1. A pair that
	 * lies on a ring direction belongs to the octant the stroke is turning into: the one that starts there for a
	 * line and for a stroke that goes round to the left (way 1), the one that ends there for a stroke that goes
	 * round to the right (way -1). That makes a stroke to the right the mirror image of the stroke to the left.
	 */
	const octantOf = (v, way) => {
		for (let k = 0; k < 8; k++) {
			const a = cross(DIRS[k], v), b = cross(v, DIRS[next(k)]);
			if (way < 0 ? a > 0 && b >= 0 : a >= 0 && b > 0) return k;
		}
		return -1;
	};

	/**
	 * A measure says how long a step is, and what a quarter turn of it is. It is three whole numbers [a, h, c]:
	 * a step s measures a·sx² + 2h·sx·sy + c·sy², and turned a quarter it is (−h·sx − c·sy, a·sx + h·sy).
	 * [0, 0, 0] is a line: nothing turns. [g, 0, g] is a circle of bend g: g times s·s, and g times s turned a
	 * quarter. Any other measure is a circle seen in a frame of two pairs, an oval (see measureOf).
	 */
	const sized = (m, s) => m[0] * s[0] * s[0] + 2 * m[1] * s[0] * s[1] + m[2] * s[1] * s[1];
	const turned = (m, s) => [-m[1] * s[0] - m[2] * s[1], m[0] * s[0] + m[1] * s[1]];
	const bendOf = g => [g, 0, g];

	/** The way a measure goes round: 1 to the left, and for a line; -1 to the right. */
	const wayOf = m => (m[0] + m[2] < 0 ? -1 : 1);

	/**
	 * One lap of a stroke. The call holds a pair w and a remainder H. Of the two ring directions either side of
	 * the pair it takes the one that leaves the remainder nearest 0, and then turns the pair by that step.
	 * Returns [direction taken, pair, remainder].
	 */
	function lapOf(w, m, H) {
		const way = wayOf(m), k = octantOf(w, way), s1 = DIRS[k], s2 = DIRS[next(k)];
		const H1 = H - 2 * cross(w, s1) + sized(m, s1), H2 = H - 2 * cross(w, s2) + sized(m, s2);
		const A1 = Math.abs(H1), A2 = Math.abs(H2);
		const straight = A1 < A2 || (A1 === A2 && way * H1 > way * H2), t = turned(m, straight ? s1 : s2);
		return [straight ? k : next(k), [w[0] + t[0], w[1] + t[1]], straight ? H1 : H2];
	}

	/** The steps of a stroke from pair w and remainder H, lap by lap until stop(pair, remainder, laps, end) says so. */
	function strokeOf(w, m, H, stop, max) {
		const steps = [];
		let end = [0, 0];
		while (steps.length < (max || 100000) && !stop(w, H, steps.length, end)) {
			const r = lapOf(w, m, H);
			steps.push(r[0]); w = r[1]; H = r[2];
			end = [end[0] + DIRS[r[0]][0], end[1] + DIRS[r[0]][1]];
		}
		return { steps, w, H, end };
	}

	/** A stroke that goes all the way round: it stops when it is back on its first pixel. */
	function roundOf(w, m, H, max) {
		const r = strokeOf(w, m, H, (w_, H_, laps, end) => laps > 0 && end[0] === 0 && end[1] === 0, max);
		return { steps: r.steps, closed: r.end[0] === 0 && r.end[1] === 0 && r.w[0] === w[0] && r.w[1] === w[1] && r.H === H };
	}

	/** The circle of radius squared T about a pixel, from its rightmost pixel, which is x0 from the centre. */
	function circleOf(T) {
		let x0 = 0;
		while ((x0 + 1) * (x0 + 1) <= T) x0++;
		if ((x0 + 1) * (x0 + 1) - T < T - x0 * x0) x0++;
		const r = roundOf([0, x0], bendOf(1), x0 * x0 - T, 16 * x0 + 64);
		return { x0, steps: r.steps, closed: r.closed };
	}

	/** True when a closed chain is `parts` equal parts, each the one before turned `by` ring places. */
	const repeats = (steps, parts, by) => steps.length % parts === 0 && steps.every((d, i) => steps[(i + steps.length / parts) % steps.length] === (d + by) % 8);

	/** A chain of steps read as lines, each taking every step it can: where it starts and ends, its phase and its range. */
	function linesOf(steps) {
		const lines = [];
		for (let i = 0; i < steps.length;) {
			const s = newReader();
			let j = i;
			while (j < steps.length && feed(s, steps[j])) j++;
			lines.push({ from: i, to: j, phase: heldPhase(s), range: heldRange(s) });
			i = j;
		}
		return lines;
	}

	// -----------------------------------------------------------------------------------------------------------
	// 7. Reading an arc
	// -----------------------------------------------------------------------------------------------------------

	/*
	 * A stroke with a bend takes the outer of its two steps exactly when the point half way between the two
	 * pixels they lead to is inside the circle of radius squared R² − 1/4, or on it. So each step read says of
	 * one such point that it is inside, or that it is outside, and a centre fits when every inside point is
	 * nearer to it than every outside point. "Nearer to a than to b" is one side of a straight line, so what is
	 * left for the centre is cut out by straight lines, and every test is the sign of a whole number.
	 *
	 * Coordinates in this section are doubled, so that half-way points are whole numbers. A line is [A, B, C]
	 * and keeps the points with A·x + B·y + C <= 0.
	 */

	/** No centre is looked for further off than this. A shape that reaches it has no limit. */
	const FAR = 1 << 22;

	const det3 = (a, b, c) => a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);

	/** The side of line L on which lines p and q cross: -1 kept, 0 on the line, 1 cut off. */
	const sideAt = (p, q, L) => Math.sign(det3(p, q, L)) * Math.sign(p[0] * q[1] - q[0] * p[1]);

	/**
	 * A shape is what is left for the centre: an area with its edge lines in order round it, a stretch of one
	 * line between two others, or the point where two lines cross. These are the sides of line L at its corners.
	 */
	function sidesAt(shape, L) {
		if (shape.kind === 'area') return shape.lines.map((M, i) => Math.sign(det3(M, shape.lines[(i + 1) % shape.lines.length], L)));
		if (shape.kind === 'stretch') return [sideAt(shape.line, shape.a, L), sideAt(shape.line, shape.b, L)];
		return [sideAt(shape.p, shape.q, L)];
	}

	/** What line L leaves of a shape, or null when it leaves nothing. */
	function cut(shape, L) {
		const s = sidesAt(shape, L);
		if (!s.some(v => v > 0)) return shape;
		if (shape.kind === 'point') return null;
		if (shape.kind === 'stretch') {
			if (s[0] > 0 && s[1] > 0) return null;
			if (s[0] > 0) return s[1] === 0 ? { kind: 'point', p: shape.line, q: shape.b } : { kind: 'stretch', line: shape.line, a: L, b: shape.b };
			return s[0] === 0 ? { kind: 'point', p: shape.line, q: shape.a } : { kind: 'stretch', line: shape.line, a: shape.a, b: L };
		}
		const lines = shape.lines, m = lines.length;
		if (!s.some(v => v < 0)) {
			// no corner is clear of the line: one corner on it is left, or the edge between two
			const on = [];
			for (let i = 0; i < m; i++) if (s[i] === 0) on.push(i);
			if (!on.length) return null;
			if (on.length === 1) return { kind: 'point', p: lines[on[0]], q: lines[(on[0] + 1) % m] };
			const i = (on[0] + 1) % m === on[1] ? on[0] : on[1];
			return { kind: 'stretch', line: lines[(i + 1) % m], a: lines[i], b: lines[(i + 2) % m] };
		}
		// corner i is where lines i and i + 1 cross. The corners cut off are one run, from a to b.
		let a = 0;
		while (!(s[a] > 0 && !(s[(a + m - 1) % m] > 0))) a++;
		let b = a;
		while (s[(b + 1) % m] > 0) b = (b + 1) % m;
		// lines b + 1 round to a keep a part; one whose part is a single point on L goes
		const from = s[(b + 1) % m] === 0 ? (b + 2) % m : (b + 1) % m, to = s[(a + m - 1) % m] === 0 ? (a + m - 1) % m : a, kept = [];
		for (let j = from; ; j = (j + 1) % m) { kept.push(lines[j]); if (j === to) break; }
		kept.push(L);
		return { kind: 'area', lines: kept };
	}

	/** The corners of a shape, in pixels. */
	function cornersOf(shape) {
		const at = (L, M) => { const W = L[0] * M[1] - M[0] * L[1]; return [(L[1] * M[2] - M[1] * L[2]) / W / 2, (M[0] * L[2] - L[0] * M[2]) / W / 2]; };
		if (shape.kind === 'area') return shape.lines.map((L, i) => at(L, shape.lines[(i + 1) % shape.lines.length]));
		if (shape.kind === 'stretch') return [at(shape.line, shape.a), at(shape.line, shape.b)];
		return [at(shape.p, shape.q)];
	}

	/** The axis step that leads inward from a pixel whose pair is in octant k. */
	const inwardOf = (k, way) => { const a = DIRS[k], b = DIRS[next(k)]; return way > 0 ? [b[0] - a[0], b[1] - a[1]] : [a[0] - b[0], a[1] - b[1]]; };

	/**
	 * The two lines that keep the centre where the pair at pixel P is in octant k. The pair may lie on the ring
	 * direction the stroke comes from, so the first line may be met; the second may not.
	 */
	function coneOf(P, k, way) {
		const a = DIRS[k], b = DIRS[next(k)], pa = dot(a, P), pb = dot(b, P);
		return way > 0 ? [[a[0], a[1], -pa], [-b[0], -b[1], pb]] : [[b[0], b[1], -pb], [-a[0], -a[1], pa]];
	}

	/** The line that keeps the centre nearer to point a than to point b. */
	const nearer = (a, b) => [b[0] - a[0], b[1] - a[1], (dot(a, a) - dot(b, b)) / 2];

	/**
	 * A new reading of an arc that goes round to the left (way 1) or to the right (way -1). It holds the steps
	 * read, the pixel it is on, and one case for each run of octants the pairs at the pixels could have been in.
	 * A case holds what is left for the centre (its shape), every line that touches that shape with whether the
	 * line itself is shut out, and the inside and outside points that still matter.
	 */
	const newArc = way => ({ way, P: [0, 0], steps: [], cases: null });

	/** One more line for a case. A line that is itself shut out leaves nothing of a stretch or point that lies on it. */
	function addLine(c, L, shut) {
		if (!c.shape || sidesAt(c.shape, L).every(v => v < 0)) return;
		c.lines.push([L, shut]);
		c.shape = cut(c.shape, L);
		if (c.shape && c.shape.kind !== 'area' && c.lines.some(([M, sh]) => sh && sidesAt(c.shape, M).every(v => v === 0))) c.shape = null;
	}

	/**
	 * One more point that has to be inside the circle (addIn) or outside it (addOut). A point is left out when
	 * another of its kind says more wherever the centre may still be: an inside point when another is further
	 * from every such centre, an outside point when another is nearer to every one.
	 */
	const everywhere = (shape, L) => sidesAt(shape, L).every(v => v <= 0);
	function addIn(c, a) {
		if (!c.shape || c.ins.some(o => everywhere(c.shape, nearer(a, o)))) return;
		c.ins = c.ins.filter(o => !everywhere(c.shape, nearer(o, a)));
		c.ins.push(a);
		for (const b of c.outs) addLine(c, nearer(a, b), true);
	}
	function addOut(c, b) {
		if (!c.shape || c.outs.some(o => everywhere(c.shape, nearer(o, b)))) return;
		c.outs = c.outs.filter(o => !everywhere(c.shape, nearer(b, o)));
		c.outs.push(b);
		for (const a of c.ins) addLine(c, nearer(a, b), true);
	}

	/** One more step of an arc. Returns false, and changes nothing, when no circle draws the steps any more. */
	function feedArc(st, d) {
		const P = st.P, way = st.way, cases = [];
		const grow = (c, k, first) => {
			const cone = coneOf(P, k, way), n = inwardOf(k, way);
			addLine(c, cone[0], false);
			addLine(c, cone[1], true);
			// the first pixel is the pixel of its row or column that the circle passes nearest
			if (first) { addIn(c, [P[0] + n[0], P[1] + n[1]]); addOut(c, [P[0] - n[0], P[1] - n[1]]); }
			// the point half way between the two pixels this pixel can step to
			const M = [P[0] + DIRS[k][0] + DIRS[next(k)][0], P[1] + DIRS[k][1] + DIRS[next(k)][1]];
			if (d === (way > 0 ? k : next(k))) addIn(c, M); else addOut(c, M);
			if (c.shape) { c.k = k; cases.push(c); }
		};
		if (!st.cases) {
			for (const k of [d, prev(d)]) grow({ k, shape: { kind: 'area', lines: [[1, 0, -FAR], [0, 1, -FAR], [-1, 0, -FAR], [0, -1, -FAR]] }, lines: [], ins: [], outs: [] }, k, true);
		} else for (const c of st.cases) {
			// the pair at the next pixel is in the same octant, or in the next one the way the arc goes round
			for (const k of [c.k, way > 0 ? next(c.k) : prev(c.k)]) if (d === k || d === next(k)) grow({ k, shape: c.shape, lines: c.lines.slice(), ins: c.ins.slice(), outs: c.outs.slice() }, k, false);
		}
		if (!cases.length) return false;
		st.cases = cases;
		st.steps.push(d);
		st.P = [P[0] + 2 * DIRS[d][0], P[1] + 2 * DIRS[d][1]];
		return true;
	}

	/** True when a reading still has room for the centre C / den, in pixels from the first pixel. */
	const keeps = (st, C, den) => !!st.cases && st.cases.some(c => c.lines.every(([L, shut]) => { const v = 2 * (L[0] * C[0] + L[1] * C[1]) + L[2] * den; return shut ? v < 0 : v <= 0; }));

	/**
	 * The circles about one centre that draw the steps, worked out directly. The centre is C / den from the
	 * first pixel, in pixels. Returns null when there is none, or [lo, hi]: twice the remainder at the first
	 * pixel may be any whole number from lo to hi, for the stroke with pair way·(Cy, −Cx) and bend way·den.
	 */
	function arcAt(steps, way, C, den) {
		let maxIn = -Infinity, minOut = Infinity, px = 0, py = 0;
		// how far the doubled point (mx, my) is from the centre, squared, in units of 1 / (2·den)
		const far = (mx, my) => { const x = den * mx - 2 * C[0], y = den * my - 2 * C[1]; return x * x + y * y; };
		for (let i = 0; i < steps.length; i++) {
			const u = [den * px - C[0], den * py - C[1]], d = steps[i];
			let k = -1;
			for (let j = 0; j < 8 && k < 0; j++) {
				const a = dot(u, DIRS[j]), b = dot(u, DIRS[next(j)]);
				if (way > 0 ? a >= 0 && b < 0 : a < 0 && b >= 0) k = j;
			}
			if (k < 0 || (d !== k && d !== next(k))) return null;
			const n = inwardOf(k, way), mx = 2 * px + DIRS[k][0] + DIRS[next(k)][0], my = 2 * py + DIRS[k][1] + DIRS[next(k)][1];
			if (i === 0) { maxIn = Math.max(maxIn, far(n[0], n[1])); minOut = Math.min(minOut, far(-n[0], -n[1])); }
			if (d === (way > 0 ? k : next(k))) maxIn = Math.max(maxIn, far(mx, my)); else minOut = Math.min(minOut, far(mx, my));
			px += DIRS[d][0]; py += DIRS[d][1];
		}
		if (!(maxIn < minOut)) return null;
		const base = 4 * dot(C, C) - den * den, hi = (base - maxIn) / (2 * den), lo = (base - minOut) / (2 * den);
		return way > 0 ? [lo + 1, hi] : [-hi, -lo - 1];
	}

	/** The lines whose meeting is a shape: a stretch lies on its line, a point on two. */
	function linesOfShape(s) {
		const neg = L => [-L[0], -L[1], -L[2]];
		return s.kind === 'area' ? s.lines : s.kind === 'stretch' ? [s.line, neg(s.line), s.a, s.b] : [s.p, neg(s.p), s.q, neg(s.q)];
	}

	/**
	 * The simplest circle that draws the steps read: the smallest bend that has a centre left on its grid, then
	 * the shortest pair, then the remainder nearest 0. Returns the stroke { w, g, H } that draws the steps
	 * again, with its centre C / den from the first pixel, its radius, and the range of twice the remainder.
	 * Returns null when no centre is found within `reach` pixels, up to bend `maxBend`. The corners of the room,
	 * in fractions, only say which rows to look in: every centre taken is tested in whole numbers by arcAt.
	 */
	function simplestArc(st, maxBend, reach) {
		const way = st.way;
		reach = reach || 512;
		for (let den = 1; den <= (maxBend || 16); den++) {
			let best = null;
			for (const c of st.cases) {
				const lines = linesOfShape(c.shape), ys = cornersOf(c.shape).map(p => p[1]);
				const j0 = Math.max(-reach * den, Math.ceil(Math.min(...ys) * den) - 1), j1 = Math.min(reach * den, Math.floor(Math.max(...ys) * den) + 1);
				for (let j = j0; j <= j1; j++) {
					// the stretch of row j inside the shape: 2·A·i <= rest for every line
					let lo = -reach * den, hi = reach * den;
					for (const L of lines) {
						const rest = -(2 * L[1] * j + L[2] * den);
						if (L[0] > 0) hi = Math.min(hi, Math.floor(rest / (2 * L[0])));
						else if (L[0] < 0) lo = Math.max(lo, Math.ceil(rest / (2 * L[0])));
						else if (rest < 0) hi = lo - 1;
					}
					for (let i = lo; i <= hi; i++) {
						const size = i * i + j * j;
						if (best && size > best.size) continue;
						const range = arcAt(st.steps, way, [i, j], den);
						if (!range) continue;
						const N = range[0] > 0 ? range[0] : range[1] < 0 ? range[1] : 0;
						if (!best || size < best.size || Math.abs(N) < Math.abs(best.N)) best = { size, N, C: [i, j], range };
					}
				}
			}
			if (!best) continue;
			// a whole remainder at this bend when the range has one; else the same circle at twice the bend
			let N = best.N;
			const even = N > 0 ? N + 1 : N - 1;
			if (N % 2 !== 0 && best.range[0] <= even && even <= best.range[1]) N = even;
			const w = [way * best.C[1], -way * best.C[0]], radius = Math.sqrt(best.size / (den * den) - N / (2 * way * den));
			return N % 2 === 0 ? { w, g: way * den, H: N / 2, C: best.C, den, radius, range: best.range }
				: { w: [2 * w[0], 2 * w[1]], g: 2 * way * den, H: N, C: best.C, den, radius, range: best.range };
		}
		return null;
	}

	/**
	 * The radius left: no circle that still fits is smaller than the first number or larger than the second,
	 * and the second is Infinity when there is no limit. These are bounds taken from the corners of what is left
	 * for the centre, in fractions of a pixel. They are for showing, and take no part in reading.
	 */
	function radiusOf(st) {
		const toEdge = (p, a, b) => {
			const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy, t = L2 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2)) : 0;
			return (a[0] + t * dx - p[0]) ** 2 + (a[1] + t * dy - p[1]) ** 2;
		};
		let lo = Infinity, hi = 0, open = false;
		for (const c of st.cases) {
			const cs = cornersOf(c.shape), n = cs.length;
			if (cs.some(p => Math.abs(p[0]) >= FAR / 4 || Math.abs(p[1]) >= FAR / 4)) open = true;
			// every inside point is inside, so the radius is at least as far as the nearest the centre can be to it
			let least = 0, most = Infinity;
			for (const a of c.ins) {
				let d = Infinity;
				for (let i = 0; i < n; i++) d = Math.min(d, toEdge([a[0] / 2, a[1] / 2], cs[i], cs[(i + 1) % n]));
				least = Math.max(least, d);
			}
			// every outside point is outside, so the radius is less than the furthest the centre can be from it
			for (const b of c.outs) most = Math.min(most, Math.max(...cs.map(p => (b[0] / 2 - p[0]) ** 2 + (b[1] / 2 - p[1]) ** 2)));
			lo = Math.min(lo, Math.sqrt(least + 0.25));
			hi = Math.max(hi, Math.sqrt(most + 0.25));
		}
		return [lo, open ? Infinity : hi];
	}

	/**
	 * A chain of steps read as strokes, each taking every step it can. A stroke is a line when the line reader
	 * of section 4 takes all of its steps, and an arc otherwise. An arc carries the way it goes round, the
	 * simplest circle that draws its steps, and the radius left.
	 */
	function strokesOf(steps, maxBend) {
		return splitOf(steps).map(p => (p.line
			? { kind: 'line', from: p.from, to: p.to, phase: heldPhase(p.line), range: heldRange(p.line) }
			: { kind: 'arc', from: p.from, to: p.to, way: p.arc.way, circle: simplestArc(p.arc, maxBend), radius: radiusOf(p.arc) }));
	}

	/** Where each stroke of a chain starts and ends, with the reading that took it. */
	function splitOf(steps) {
		const out = [];
		for (let i = 0; i < steps.length;) {
			const line = newReader(), arcs = [newArc(1), newArc(-1)], on = [true, true, true], to = [i, i, i];
			for (let j = i; j < steps.length && (on[0] || on[1] || on[2]); j++) {
				if (on[0]) { if (feed(line, steps[j])) to[0] = j + 1; else on[0] = false; }
				for (const q of [1, 2]) if (on[q]) { if (feedArc(arcs[q - 1], steps[j])) to[q] = j + 1; else on[q] = false; }
			}
			const end = Math.max(...to);
			out.push(to[0] === end ? { from: i, to: end, line } : { from: i, to: end, arc: arcs[to[1] === end ? 0 : 1] });
			i = end;
		}
		return out;
	}

	/**
	 * A closed chain read as strokes. Where the reading starts is free on a closed chain. When one stroke goes
	 * all the way round, that is the reading. Otherwise, when the chain is 4 or 2 equal parts, each the one
	 * before turned round the ring, one part is read and the rest are laps of it. The reading starts at the
	 * first pixel that leaves the fewest strokes. Returns the start, the laps, the ring places each lap is turned
	 * by, and the strokes of one lap.
	 */
	function loopOf(steps, maxBend) {
		const n = steps.length, from = s0 => steps.slice(s0).concat(steps.slice(0, s0));
		let laps = 1, by = 0;
		for (const p of [4, 2]) for (const q of [8 / p, 8 - 8 / p]) if (laps === 1 && repeats(steps, p, q)) { laps = p; by = q; }
		const whole = [];
		for (let s0 = 0; s0 < n / laps; s0++) {
			const count = splitOf(from(s0)).length;
			if (count === 1) return { start: s0, laps: 1, by: 0, strokes: strokesOf(from(s0), maxBend) };
			whole.push(count);
		}
		const parts = laps === 1 ? whole : whole.map((c, s0) => splitOf(from(s0).slice(0, n / laps)).length), start = parts.indexOf(Math.min(...parts));
		return { start, laps, by, strokes: strokesOf(from(start).slice(0, n / laps), maxBend) };
	}

	// -----------------------------------------------------------------------------------------------------------
	// 8. Frames and shares
	// -----------------------------------------------------------------------------------------------------------

	/** A point as shares of a frame of two pairs: [share of the first pair, share of the second, the bottom of both]. */
	const sharesOf = (p, e1, e2) => [cross(p, e2), cross(e1, p), cross(e1, e2)];

	/** The measure of a frame: a point p lies on the frame's circle when it measures cross(e1, e2)². */
	const measureOf = (e1, e2) => [e1[1] * e1[1] + e2[1] * e2[1], -(e1[0] * e1[1] + e2[0] * e2[1]), e1[0] * e1[0] + e2[0] * e2[0]];

	/** The circle of a frame, from the end of its first pair. It is a plain circle when the second pair is the first turned a quarter. */
	function ovalOf(e1, e2, max) {
		const m = measureOf(e1, e2);
		return roundOf(turned(m, e1), m, 0, max || 4000);
	}

	/**
	 * A face held as shares of a frame: the outline is the frame's circle, the eyes sit at shares (−1/3, 1/3) and
	 * (1/3, 1/3), and the mouth is the line from (−1/3, −1/3) to (1/3, −1/3). Pixels about the centre. Both pairs
	 * have to be whole multiples of 3, so that every share lands on a pixel.
	 */
	function faceOf(e1, e2) {
		const at = (s, t) => [idiv(s * e1[0] + t * e2[0], 3), idiv(s * e1[1] + t * e2[1], 3)];
		const oval = ovalOf(e1, e2), from = at(-1, -1), to = at(1, -1), d = [to[0] - from[0], to[1] - from[1]];
		const n = Math.max(Math.abs(d[0]), Math.abs(d[1])), line = strokeOf(d, [0, 0, 0], 0, (w, H, laps) => laps >= n);
		return {
			outline: pointsOf(oval.steps).slice(0, -1).map(p => [p[0] + e1[0], p[1] + e1[1]]),
			eyes: [at(-1, 1), at(1, 1)],
			mouth: pointsOf(line.steps).map(p => [p[0] + from[0], p[1] + from[1]]),
			whole: oval.closed && line.end[0] === d[0] && line.end[1] === d[1],
		};
	}

	/** Ten frames for the one face: its name, its first pair and its second. */
	const FRAMES = [
		['upright', [6, 0], [0, 6]], ['turned, a little larger', [6, 3], [-3, 6]], ['half size', [3, 0], [0, 3]], ['larger', [9, 0], [0, 9]],
		['slanted', [6, 0], [3, 6]], ['stretched', [6, 0], [0, 9]], ['squeezed', [9, 0], [0, 6]], ['turned and slanted', [9, 3], [-3, 6]],
		['a quarter turn on', [0, 6], [-6, 0]], ['upside down', [-6, 0], [0, -6]],
	];

	const core = {
		DIRS, ARROWS, pairOf, phaseOf, show, turnBy, seenFrom, stepsOf, pointsOf, farey, ringOf,
		newReader, feed, heldPhase, heldRange, readSteps, simplestBetween, zoneOf, turnRange, within, simplestTurn, readCorner,
		quarter, octantOf, sized, turned, bendOf, wayOf, lapOf, strokeOf, roundOf, circleOf, repeats, linesOf,
		newArc, feedArc, keeps, arcAt, simplestArc, radiusOf, strokesOf, loopOf, cut, cornersOf, inwardOf,
		sharesOf, measureOf, ovalOf, faceOf, FRAMES,
	};

	// -----------------------------------------------------------------------------------------------------------
	// 9. The visual (browser)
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
.ph-ink{fill:var(--ink)}.ph-foot{fill:var(--foot)}.ph-moved{fill:var(--moved)}.ph-zone{fill:var(--zone)}.ph-rest{fill:var(--line)}
.ph-room{fill:var(--zone);fill-opacity:.4;stroke:var(--zone);stroke-width:1.5;stroke-linejoin:round;stroke-linecap:round}
.ph-dot{fill:var(--accent)}.ph-ring{fill:none;stroke:var(--moved);stroke-width:2}
.ph-chain{font-family:ui-monospace,Consolas,monospace;font-size:15px;word-break:break-all;margin-top:4px}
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
<h1>Phases: lines, corners and curves in whole numbers</h1>
<p>The pictures that go with <code>docs/algorithm-phases.md</code>. Every line, arc and circle here is drawn and read back from its pixels with whole numbers alone, and every oval is drawn with them.</p>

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

<h2>4. A stroke: a line that turns its own pair</h2>
<p>The rule of panel 1 and one thing more: after each step the pair turns by that step, times the bend. Bend 0 leaves the pair alone, and that is the line. Any other bend goes round, at a radius of the pair's length divided by the bend.</p>
<div class="ph-row">${svg('k-svg', 'Pixel grid with the stroke')}
<div class="ph-side">
<div class="ph-cards">${card('k-pair', 'Pair at the start')}${card('k-rad', 'Radius')}${card('k-laps', 'Laps')}${card('k-lines', 'Read as lines')}</div>
<div class="ph-k" id="ph-k-what">Steps, with the remainder under each</div>
<div class="ph-steps" id="ph-k-steps"></div><div class="ph-rems" id="ph-k-rems"></div>
<div class="ph-k">The pair after those steps</div><div id="ph-k-after"></div>
<div class="ph-k">All the way round</div><div id="ph-k-closed"></div>
<div class="ph-legend">Gray is the first pixel. The quarters of a circle alternate dark and purple. Blue steps went one direction further round.</div>
</div></div>
<div class="ph-ctl"><label for="ph-k-bend">Bend</label><select id="ph-k-bend">
<option value="0">0 (a line)</option>
<option value="1" selected>1</option>
<option value="2">2 (half the radius)</option>
<option value="3">3 (a third of the radius)</option>
<option value="-1">−1 (round the other way)</option>
</select></div>
${controls('k', 'Steps in the pair', 2, 9, 6)}

<h2>5. One shape in a frame of two pairs</h2>
<p>A face held as shares of a frame. The outline is the frame's circle. The eyes sit at shares (−1/3, 1/3) and (1/3, 1/3) of the two pairs, and the mouth is the line from (−1/3, −1/3) to (1/3, −1/3). Nothing else is held. Turning, scaling, slanting and stretching are each a change of frame.</p>
<div class="ph-row">${svg('f-svg', 'Pixel grid with the face')}
<div class="ph-side">
<div class="ph-cards">${card('f-e1', 'First pair')}${card('f-e2', 'Second pair')}</div>
<div class="ph-k">Eyes</div><div id="ph-f-eyes"></div>
<div class="ph-k">Mouth</div><div id="ph-f-mouth"></div>
<div class="ph-k">Outline</div><div id="ph-f-out"></div>
<div class="ph-k">A point on the outline</div><div id="ph-f-rule"></div>
<div class="ph-legend">The outline is dark, the mouth purple, the eyes amber. The two gray pixels are the ends of the frame's two pairs.</div>
</div></div>
<div class="ph-ctl"><label for="ph-f-frame">Frame</label><select id="ph-f-frame">${FRAMES.map((f, i) => '<option value="' + i + '">' + f[0] + ': (' + f[1].join(', ') + ') and (' + f[2].join(', ') + ')</option>').join('')}</select></div>

<h2>6. Reading an arc: each step leaves less room for the centre</h2>
<p>A stroke with a bend, read back from its pixels. Each step says of one point, half way between two pixels, that it is inside the circle or outside it. Every inside point has to be nearer the centre than every outside point, and each such pair cuts the room left for the centre with one straight line. Read more steps and watch the room close in.</p>
<div class="ph-row">${svg('a-svg', 'Pixel grid with the arc and the room left for its centre')}
<div class="ph-side">
<div class="ph-cards">${card('a-read', 'Steps read')}${card('a-rad', 'Radius left')}${card('a-line', 'A line also fits')}${card('a-cases', 'Cases held')}</div>
<div class="ph-k">The steps read</div><div class="ph-chain" id="ph-a-steps"></div>
<div class="ph-k">The simplest circle that draws them</div><div id="ph-a-simple"></div>
<div class="ph-k">Left for the centre</div><div id="ph-a-left"></div>
<div class="ph-legend">The strong pixels are the steps read, from the gray one. The faint pixels are the rest of the circle drawn. Amber is where the centre can still be. The blue dot is the centre of the circle drawn, the purple ring the centre of the simplest circle that draws the same steps.</div>
</div></div>
<div class="ph-ctl"><label for="ph-a-circle">Circle drawn</label><select id="ph-a-circle">
<option value="0">radius 10 about a pixel</option>
<option value="1">radius 5 about a pixel</option>
<option value="2">radius 8 about a pixel</option>
<option value="3">radius 12 about a pixel</option>
<option value="4">radius 6½, centre half way between two pixels (bend 2)</option>
<option value="5">radius 9½, centre half way between two pixels (bend 2)</option>
<option value="6">radius 9, round to the right (bend −1)</option>
</select></div>
<div class="ph-ctl"><label for="ph-a-len">Steps read</label><input type="range" id="ph-a-len" min="1" max="56" value="8" step="1"><span id="ph-a-lenv">8</span></div>
<div class="ph-ctl"><label for="ph-a-start">First pixel</label><input type="range" id="ph-a-start" min="0" max="55" value="0" step="1"><span id="ph-a-startv">1</span></div>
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

		// 4. the stroke
		const strokeG = grid('k-svg'), bendSel = $('k-bend');
		const strokeSt = turner('k', st => {
			const [k, a, b] = st.ring[st.t], g = +bendSel.value, m = bendOf(g), times = idiv(st.n, b), unit = pairOf(k, a, b), w = [unit[0] * times, unit[1] * times];
			const round = g !== 0, r = round ? roundOf(w, m, 0, 400) : strokeOf(w, m, 0, (v, H, laps) => laps >= st.n), steps = r.steps, pts = pointsOf(steps);
			// a line is put about the middle of the grid, a circle about its own centre
			const end = pts[pts.length - 1], ox = round ? idiv(w[1], g) : -idiv(end[0], 2), oy = round ? -idiv(w[0], g) : -idiv(end[1], 2);
			const part = round && steps.length % 4 === 0 ? steps.length / 4 : steps.length;
			let h = '';
			pts.slice(0, round ? -1 : pts.length).forEach((q, i) => { h += rect(q[0] + ox, q[1] + oy, i === 0 ? 'ph-foot' : idiv(i, part) % 2 ? 'ph-moved' : 'ph-ink'); });
			strokeG.innerHTML = h;
			$('k-pair').textContent = '(' + w.join(', ') + ')';
			$('k-rad').textContent = round ? '√' + dot(w, w) + (Math.abs(g) > 1 ? ' ÷ ' + Math.abs(g) : '') : 'none';
			$('k-laps').textContent = steps.length;
			$('k-lines').textContent = linesOf(steps).length;
			$('k-what').textContent = (!round ? 'Steps' : part < steps.length ? 'The first quarter of the steps' : 'Steps, all the way round') + ', with the remainder under each';
			let v = w, H = 0, sh = '', rh = '';
			for (let i = 0; i < part; i++) {
				const oct = octantOf(v, wayOf(m)), lap = lapOf(v, m, H);
				sh += '<span' + (lap[0] !== (g < 0 ? next(oct) : oct) ? ' class="ph-turned"' : '') + '>' + ARROWS[lap[0]] + '</span>';
				rh += '<span>' + lap[2] + '</span>';
				v = lap[1]; H = lap[2];
			}
			const cols = 'repeat(' + part + ',minmax(0,1fr))';
			$('k-steps').style.gridTemplateColumns = cols;
			$('k-rems').style.gridTemplateColumns = cols;
			$('k-steps').innerHTML = sh;
			$('k-rems').innerHTML = rh;
			$('k-after').textContent = '(' + v.join(', ') + ')' + (!round ? ': unchanged' : sameDir(v, quarter(w)) && dot(v, v) === dot(w, w) ? ': the first pair turned a quarter' : sameDir(v, quarter(quarter(quarter(w)))) ? ': the first pair turned a quarter the other way' : ': the first pair again');
			$('k-closed').textContent = !round ? 'a line does not come back'
				: !r.closed ? 'does not come back'
				: 'back on the first pixel with the same pair and remainder' + (repeats(steps, 4, g > 0 ? 2 : 6) ? '; four quarters, each the one before two ring places on' : '');
		});
		bendSel.addEventListener('change', () => strokeSt.redraw());

		// 5. a shape in a frame
		const faceG = grid('f-svg'), frameSel = $('f-frame');
		const drawFace = () => {
			const [, e1, e2] = FRAMES[+frameSel.value], f = faceOf(e1, e2), det = cross(e1, e2);
			let h = '';
			f.outline.forEach(q => { h += rect(q[0], q[1], (q[0] === e1[0] && q[1] === e1[1]) || (q[0] === e2[0] && q[1] === e2[1]) ? 'ph-foot' : 'ph-ink'); });
			f.mouth.forEach(q => { h += rect(q[0], q[1], 'ph-moved'); });
			f.eyes.forEach(q => { h += rect(q[0], q[1], 'ph-zone'); });
			faceG.innerHTML = h;
			$('f-e1').textContent = '(' + e1.join(', ') + ')';
			$('f-e2').textContent = '(' + e2.join(', ') + ')';
			$('f-eyes').textContent = 'at (' + f.eyes[0].join(', ') + ') and (' + f.eyes[1].join(', ') + ') from the centre';
			$('f-mouth').textContent = f.mouth.length + ' pixels, from (' + f.mouth[0].join(', ') + ') to (' + f.mouth[f.mouth.length - 1].join(', ') + ')';
			$('f-out').textContent = f.outline.length + ' pixels' + (sameDir(e2, quarter(e1)) && dot(e1, e1) === dot(e2, e2) ? ', a plain circle: the second pair is the first turned a quarter' : ', an oval');
			$('f-rule').textContent = '(p × second)² + (first × p)² = ' + det * det + ', as near as a pixel can be';
		};
		frameSel.addEventListener('change', drawFace);
		drawFace();

		// 6. reading an arc
		const arcG = grid('a-svg'), arcSel = $('a-circle'), arcLen = $('a-len'), arcStart = $('a-start');
		const ARCS = [[[0, 10], 1], [[0, 5], 1], [[0, 8], 1], [[0, 12], 1], [[0, 13], 2], [[0, 19], 2], [[0, -9], -1]];
		const drawArc = () => {
			const [w0, g] = ARCS[+arcSel.value], way = g > 0 ? 1 : -1, den = Math.abs(g), m = bendOf(g), full = roundOf(w0, m, 0, 400).steps, n = full.length;
			arcLen.max = n; arcStart.max = n - 1;
			const len = Math.min(+arcLen.value, n), s0 = Math.min(+arcStart.value, n - 1);
			$('a-lenv').textContent = len; $('a-startv').textContent = s0 + 1;
			// the round is put about its own centre; the pair and remainder at the first pixel read are kept
			const ox = idiv(w0[1], g), oy = -idiv(w0[0], g), pts = pointsOf(full).slice(0, n).map(p => [p[0] + ox, p[1] + oy]);
			let w = w0, H = 0;
			for (let i = 0; i < s0; i++) { const lap = lapOf(w, m, H); w = lap[1]; H = lap[2]; }
			const st = newArc(way), steps = [];
			for (let i = 0; i < len && feedArc(st, full[(s0 + i) % n]); i++) steps.push(full[(s0 + i) % n]);
			const p0 = pts[s0], X = (x, y) => ((O + x + 0.5) * C).toFixed(1) + ',' + ((O - y + 0.5) * C).toFixed(1), xy = (x, y) => { const q = X(x, y).split(','); return ' cx="' + q[0] + '" cy="' + q[1] + '"'; };
			// what is left for the centre, cut to the picture
			const view = [[1, 0, -(27 - 2 * p0[0])], [-1, 0, -(27 + 2 * p0[0])], [0, 1, -(27 - 2 * p0[1])], [0, -1, -(27 + 2 * p0[1])]], kinds = { area: 0, stretch: 0, point: 0 };
			let h = '';
			for (const c of st.cases) {
				kinds[c.shape.kind]++;
				let shape = c.shape;
				for (const L of view) if (shape) shape = cut(shape, L);
				if (!shape) continue;
				const cs = cornersOf(shape).map(q => X(p0[0] + q[0], p0[1] + q[1]));
				h += cs.length > 2 ? '<polygon class="ph-room" points="' + cs.join(' ') + '"/>' : cs.length === 2 ? '<polyline class="ph-room" points="' + cs.join(' ') + '"/>' : '<circle class="ph-room" r="2.5"' + xy(p0[0] + cornersOf(shape)[0][0], p0[1] + cornersOf(shape)[0][1]) + '/>';
			}
			pts.forEach((q, i) => { const at = (i - s0 + n) % n; h += rect(q[0], q[1], at === 0 ? 'ph-foot' : at <= steps.length ? 'ph-ink' : 'ph-rest'); });
			const own = [-way * w[1], way * w[0]], sim = simplestArc(st, 8, 64), range = radiusOf(st), at = arcAt(steps, way, own, den);
			h += '<circle class="ph-dot" r="3"' + xy(p0[0] + own[0] / den, p0[1] + own[1] / den) + '/>';
			if (sim) h += '<circle class="ph-ring" r="5.5"' + xy(p0[0] + sim.C[0] / sim.den, p0[1] + sim.C[1] / sim.den) + '/>';
			arcG.innerHTML = h;
			$('a-read').textContent = steps.length + ' of ' + n;
			$('a-rad').textContent = range[0].toFixed(1) + (range[1] === Infinity ? ' and up' : ' to ' + range[1].toFixed(1));
			$('a-line').textContent = readSteps(steps) ? 'yes' : 'no';
			$('a-cases').textContent = st.cases.length;
			$('a-steps').textContent = steps.map(d => ARROWS[d]).join('') + (steps.length < len ? '   no circle fits the next step' : '');
			$('a-simple').textContent = !sim ? 'none found up to bend 8' : 'pair (' + sim.w.join(', ') + '), bend ' + sim.g + ', remainder ' + sim.H + ': radius ' + sim.radius.toFixed(2)
				+ (sim.den === den && sim.C[0] === own[0] && sim.C[1] === own[1] ? ', about the centre drawn' : ', about another centre');
			const names = [['area', 'area', 'areas'], ['stretch', 'stretch of a line', 'stretches of a line'], ['point', 'single point', 'single points']];
			$('a-left').textContent = names.filter(q => kinds[q[0]]).map(q => kinds[q[0]] + ' ' + q[kinds[q[0]] > 1 ? 2 : 1]).join(', ')
				+ (keeps(st, own, den) && at && at[0] <= 2 * H && 2 * H <= at[1] ? '; the circle drawn is among them' : '; the circle drawn is not among them');
		};
		arcSel.addEventListener('change', drawArc);
		arcLen.addEventListener('input', drawArc);
		arcStart.addEventListener('input', drawArc);
		drawArc();
	}

	// -----------------------------------------------------------------------------------------------------------
	// 10. The checks (node)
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

		// ---- 5. strokes ----------------------------------------------------------------------------------------
		out('\n5. STROKES: the pair stays (a line), or turns by each step (an arc)');
		{
			let strokes = 0, notLine = 0, misread = 0, pairs = 0, notEnd = 0;
			for (const [k, a, b] of ringOf(13)) for (let H0 = -b + 1; H0 <= b; H0++) {
				strokes++;
				const n = 3 * b + 2, st = strokeOf(pairOf(k, a, b), [0, 0, 0], H0, (w, H, laps) => laps >= n).steps;
				let same = false;
				for (let e0 = 0; e0 < b && !same; e0++) same = stepsOf(k, a, b, n, e0).every((d, i) => d === st[i]);
				if (!same) notLine++;
				const r = readSteps(st);
				if (!r || r.k !== k || r.a * b !== a * r.b) misread++;
			}
			for (let x = -20; x <= 20; x++) for (let y = -20; y <= 20; y++) if (x || y) {
				pairs++;
				const n = Math.max(Math.abs(x), Math.abs(y)), r = strokeOf([x, y], [0, 0, 0], 0, (w, H, laps) => laps >= n);
				if (r.end[0] !== x || r.end[1] !== y || r.H !== 0) notEnd++;
			}
			out('   bend 0, every notch of a 13-step line and every start remainder: ' + strokes + ' strokes of three periods; not a line of section 2: ' + notLine + '; read back as another phase: ' + misread);
			out('   bend 0 from remainder 0, every pair up to 20 each way: ' + pairs + ' strokes; does not end on its own pair with remainder 0: ' + notEnd);

			// the classic midpoint circle, written apart, as the definition to compare with
			const midpoint = R => {
				const set = new Set();
				let x = R, y = 0, d = 1 - R;
				while (x >= y) {
					for (const [X, Y] of [[x, y], [y, x], [-x, y], [-y, x], [x, -y], [y, -x], [-x, -y], [-y, -x]]) set.add(X + ',' + Y);
					y++;
					if (d < 0) d += 2 * y + 1; else { x--; d += 2 * (y - x) + 1; }
				}
				return set;
			};
			let differ = 0, far = 0;
			for (let R = 1; R <= 120; R++) {
				const c = circleOf(R * R), pts = pointsOf(c.steps), ref = midpoint(R), mine = new Set(pts.slice(0, -1).map(p => (p[0] + c.x0) + ',' + p[1]));
				if (mine.size !== ref.size || [...mine].some(p => !ref.has(p))) differ++;
				for (const p of pts) if (Math.abs(Math.hypot(p[0] + c.x0, p[1]) - R) > 0.5 + 1e-9) far++;
			}
			out('   bend 1, radius 1 to 120 about a pixel: differs from the midpoint circle: ' + differ + '; pixels more than half a pixel from the true circle: ' + far);
			let open = 0, uneven = 0;
			const sizes = new Map();
			for (let T = 1; T <= 3600; T++) {
				const c = circleOf(T), key = c.steps.join('');
				if (!c.closed) open++;
				if (!repeats(c.steps, 4, 2)) uneven++;
				if (sizes.has(key)) sizes.get(key)[1] = T; else sizes.set(key, [T, T]);
			}
			out('   every radius squared from 1 to 3600 about a pixel: does not come back to its start: ' + open + '; quarters not alike: ' + uneven + '; different circles: ' + sizes.size);
			out('   one circle for a range of radius: ' + [3, 5, 10, 20, 40].map(R => { const q = sizes.get(circleOf(R * R).steps.join('')); return 'radius ' + R + ' is radius squared ' + q[0] + ' to ' + q[1]; }).join('; '));
			let corner = 0, cornerBad = 0;
			for (let T = 2; T <= 14400; T++) {
				// centre on a pixel corner: the first pixel is (d/2, 1/2) from it, d odd, and T is four times the radius squared.
				// Of two pixels equally near, the circle passes through the outer one, as in the rule's own tie.
				let d = 1;
				while ((d + 2) * (d + 2) + 1 <= T) d += 2;
				if (Math.abs((d + 2) * (d + 2) + 1 - T) <= Math.abs(d * d + 1 - T)) d += 2;
				const r = roundOf([-2, 2 * d], [4, 0, 4], d * d + 1 - T, 16 * d + 64);
				corner++;
				if (!r.closed || !repeats(r.steps, 4, 2)) cornerBad++;
			}
			out('   centre on a pixel corner, four times the radius squared from 2 to 14400: ' + corner + ' circles; does not come back, or quarters not alike: ' + cornerBad);
			out('   any start pair up to 30 each way, remainder 0 (radius 2 and up):');
			out('      bend   circles   does not come back with the same pair and remainder   furthest pixel from the true circle');
			let all = 0;
			for (const g of [1, 2, 3, 5, -1, -2, -3, -5]) {
				let n = 0, bad = 0, worst = 0;
				for (let wx = -30; wx <= 30; wx++) for (let wy = -30; wy <= 30; wy++) {
					const rad = Math.hypot(wx, wy) / Math.abs(g);
					if (rad < 2) continue;
					n++;
					const r = roundOf([wx, wy], bendOf(g), 0, Math.ceil(8 * rad) + 60);
					if (!r.closed) { bad++; continue; }
					for (const p of pointsOf(r.steps)) worst = Math.max(worst, Math.abs(Math.hypot(p[0] + wy / g, p[1] - wx / g) - rad));
				}
				all += n;
				out('      ' + pad(g, 4) + pad(n, 10) + pad(bad, 30) + pad(worst.toFixed(3), 46));
			}
			out('      in all ' + all + ' circles');
			// the mirror image of the stroke (w, g, H) is the stroke ((-wx, wy), -g, -H), with every direction d become 4 - d
			let rings = 0, unlike = 0, runs = 0, unlikeRuns = 0;
			const mirrors = (left, right) => left.length === right.length && left.every((d, i) => right[i] === (12 - d) % 8);
			for (const g of [1, 2, 3, 5]) for (let wx = -30; wx <= 30; wx++) for (let wy = -30; wy <= 30; wy++) {
				const rad = Math.hypot(wx, wy) / g;
				if (rad < 2) continue;
				rings++;
				if (!mirrors(roundOf([wx, wy], bendOf(g), 0, Math.ceil(8 * rad) + 60).steps, roundOf([-wx, wy], bendOf(-g), 0, Math.ceil(8 * rad) + 60).steps)) unlike++;
				if (Math.max(Math.abs(wx), Math.abs(wy)) > 12) continue;
				const X = Math.abs(cross([wx, wy], inwardOf(octantOf([wx, wy], 1), 1)));
				for (let H = -X - g; H <= X; H++) {
					runs++;
					if (!mirrors(strokeOf([wx, wy], bendOf(g), H, (w, h, laps) => laps >= 24).steps, strokeOf([-wx, wy], bendOf(-g), -H, (w, h, laps) => laps >= 24).steps)) unlikeRuns++;
				}
			}
			out('   a stroke round to the right against the mirror image of the stroke round to the left, bends 1, 2, 3 and 5:');
			out('      whole rounds from remainder 0, every start pair up to 30 each way: ' + rings + ' pairs of circles; not mirror images: ' + unlike);
			out('      24 laps from every remainder within a pixel of the circle, start pairs up to 12 each way: ' + runs + ' pairs of strokes; not mirror images: ' + unlikeRuns);
		}

		// ---- 6. circles read as lines --------------------------------------------------------------------------
		out('\n6. CIRCLES READ BY THE LINE READER');
		{
			out('   radius   pixels   lines   longest line, steps   over the square root of the radius');
			let lines = 0, outside = 0, worst = 0, worstAt = 0, joints = 0, backward = 0, disorder = 0;
			for (let R = 2; R <= 200; R++) {
				const c = circleOf(R * R), n = c.steps.length;
				// begin at the first step of the upright run that holds the rightmost pixel
				let h = 0;
				while (h < n && c.steps[n - 1 - h] === 2) h++;
				const steps = c.steps.slice(n - h).concat(c.steps.slice(0, n - h)), pts = pointsOf(steps), L = linesOf(steps);
				let longest = 0, before = null, last = null;
				for (const l of L) {
					lines++;
					longest = Math.max(longest, l.to - l.from);
					// the circle's own direction at a pixel is the spoke to that pixel, turned a quarter
					let held = false;
					for (let i = l.from; i <= l.to && !held; i++) { const v = quarter([R + pts[i][0], pts[i][1] - h]); held = cross(l.range[0], v) >= 0 && cross(v, l.range[1]) >= 0; }
					if (!held) outside++;
					const pair = pairOf(l.phase[0], l.phase[1], l.phase[2]);
					// in order: the range of the next line never lies wholly before the range of the line before it
					if (before) { joints++; if (cross(before, pair) < 0) backward++; if (cross(last[0], l.range[1]) < 0) disorder++; }
					before = pair; last = l.range;
				}
				if (longest / Math.sqrt(R) > worst) { worst = longest / Math.sqrt(R); worstAt = R; }
				if ([2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 20, 40, 100, 200].includes(R)) out('   ' + pad(R, 6) + pad(n, 9) + pad(L.length, 8) + pad(longest, 22) + pad((longest / Math.sqrt(R)).toFixed(2), 37));
			}
			out('   radius 2 to 200: lines read: ' + lines + '; lines whose range holds the circle\'s own direction at none of their pixels: ' + outside);
			out('   the longest line is at most ' + worst.toFixed(2) + ' times the square root of the radius (at radius ' + worstAt + ')');
			out('   joints between two lines: ' + joints + '; the next line\'s range lies wholly before the last line\'s: ' + disorder + '; the simplest phase of the next line is an earlier one: ' + backward);
			{
				// the small circles, the sizes a 14 by 14 board can hold
				let few = 99, most = 0, over = 0, count = 0;
				for (let T = 2; T <= 56; T++) {
					const c = circleOf(T), n = c.steps.length;
					let h = 0;
					while (h < n && c.steps[n - 1 - h] === 2) h++;
					const L = linesOf(c.steps.slice(n - h).concat(c.steps.slice(0, n - h))).length;
					count++; few = Math.min(few, L); most = Math.max(most, L); if (L > 8) over++;
				}
				out('   every radius squared from 2 to 56 about a pixel, radius 1.4 to 7.5: ' + count + ' circles; lines read: ' + few + ' to ' + most + '; more than 8 lines: ' + over);
			}

			out('   every notch of an n-step line, one period each, laid end to end in ring order:');
			for (const n of [3, 5, 8, 13]) {
				const ring = ringOf(n), corners = [];
				let P = [0, 0], pixels = 0;
				for (const [k, a, b] of ring) { corners.push(P); const v = pairOf(k, a, b); P = [P[0] + v[0], P[1] + v[1]]; pixels += b; }
				const cx = corners.reduce((t, p) => t + p[0], 0) / corners.length, cy = corners.reduce((t, p) => t + p[1], 0) / corners.length;
				const far = corners.map(p => Math.hypot(p[0] - cx, p[1] - cy));
				out('      ' + pad(n, 2) + ' steps: ' + pad(ring.length, 3) + ' notches, ' + pad(pixels, 4) + ' pixels round; ' + (P[0] === 0 && P[1] === 0 ? 'closes exactly' : 'DOES NOT CLOSE')
					+ '; its nearest corner is ' + (Math.min(...far) / Math.max(...far)).toFixed(3) + ' of its furthest from the middle');
			}

			/**
			 * Brute force: every circle about a pixel that passes through the first pixel and then draws exactly these
			 * steps. w is the pair at the first pixel. Returns the smallest and largest radius squared, or null.
			 * A circle of radius squared T passes through a pixel when that pixel is the nearest to it in its row
			 * or column; it takes the outer of two steps when 2T is at least the sum of their two distances squared.
			 */
			function circlesThrough(steps, W) {
				let lo = Infinity, hi = -Infinity;
				for (let wx = -W; wx <= W; wx++) for (let wy = -W; wy <= W; wy++) {
					if (!wx && !wy) continue;
					let w = [wx, wy];
					const n0 = dot(w, w), m0 = Math.max(Math.abs(wx), Math.abs(wy));
					let lo2 = 2 * n0 - 2 * m0 + 1, hi2 = 2 * n0 + 2 * m0 + 1, fits = true;       // lo2 <= 2T < hi2
					for (const d of steps) {
						const k = octantOf(w), other = d === k ? next(k) : d === next(k) ? k : -1;
						if (other < 0) { fits = false; break; }
						const a = [w[0] - DIRS[d][1], w[1] + DIRS[d][0]], b = [w[0] - DIRS[other][1], w[1] + DIRS[other][0]], na = dot(a, a), nb = dot(b, b);
						if (na > nb) lo2 = Math.max(lo2, na + nb); else hi2 = Math.min(hi2, na + nb);
						if (lo2 >= hi2) { fits = false; break; }
						w = a;
					}
					if (!fits) continue;
					const tLo = Math.max(1, Math.ceil(lo2 / 2)), tHi = Math.ceil(hi2 / 2) - 1;
					if (tLo > tHi) continue;
					lo = Math.min(lo, tLo); hi = Math.max(hi, tHi);
				}
				return lo <= hi ? [lo, hi] : null;
			}
			const middle = list => list.slice().sort((p, q) => p - q)[Math.floor(list.length / 2)];
			out('   what a stretch of a circle says of its radius, among circles about a pixel (every start in one quarter):');
			out('      radius   steps read   smallest that fits   largest that fits: middle case; widest case   also a straight line   the drawn radius fits');
			for (const [R, lens] of [[10, [8, 13, 21]], [20, [13, 21, 34]]]) for (const len of lens) {
				const c = circleOf(R * R), n = c.steps.length, W = 5 * R + 20, los = [], his = [];
				let straight = 0, drawn = 0, starts = 0;
				for (let i = 0; i < n / 4; i++) {
					const st = [];
					for (let j = 0; j < len; j++) st.push(c.steps[(i + j) % n]);
					const fit = circlesThrough(st, W);
					starts++;
					if (!fit) continue;
					los.push(fit[0]); his.push(fit[1]);
					if (fit[0] <= R * R && R * R <= fit[1]) drawn++;
					if (readSteps(st)) straight++;
				}
				const big = T => (Math.sqrt(T) >= W - 3 ? 'no limit' : Math.sqrt(T).toFixed(1));
				out('      ' + pad(R, 6) + pad(len, 13) + pad(Math.sqrt(middle(los)).toFixed(1), 21) + pad(big(middle(his)) + '; ' + big(Math.max(...his)), 47) + pad(straight + ' of ' + starts, 23) + pad(drawn + ' of ' + starts, 24));
			}

			out('   what the lines alone say: centres on a pixel that agree with every line read (a line agrees when its range holds the circle\'s direction at one of its pixels):');
			out('      radius   lines read   pixels in them   centres that agree (middle case)   radius of those centres');
			for (const [R, counts] of [[10, [2, 4]], [20, [2, 4, 6]]]) for (const m of counts) {
				const c = circleOf(R * R), n = c.steps.length, pts = pointsOf(c.steps), W = 3 * R + 6, found = [], los = [], his = [], pix = [];
				for (let st = 0; st < n / 4; st += Math.max(1, Math.floor(n / 28))) {
					const L = [];
					let i = st;
					for (let q = 0; q < m; q++) {
						const s = newReader();
						let j = i;
						while (j - st < n && feed(s, c.steps[j % n])) j++;
						L.push({ from: i, to: j, range: heldRange(s) });
						i = j;
					}
					if (i - st > n / 2) continue;
					const at = t => { const p = pts[t % n], lap = t >= n ? pts[n] : [0, 0]; return [p[0] + lap[0], p[1] + lap[1]]; }, p0 = at(st);
					let count = 0, lo = Infinity, hi = 0;
					for (let cx = p0[0] - W; cx <= p0[0] + W; cx++) for (let cy = p0[1] - W; cy <= p0[1] + W; cy++) {
						let agrees = true;
						for (const l of L) {
							let held = false;
							for (let t = l.from; t <= l.to && !held; t++) { const p = at(t), v = quarter([p[0] - cx, p[1] - cy]); held = (v[0] !== 0 || v[1] !== 0) && cross(l.range[0], v) >= 0 && cross(v, l.range[1]) >= 0; }
							if (!held) { agrees = false; break; }
						}
						if (!agrees) continue;
						count++;
						const rad = Math.hypot(p0[0] - cx, p0[1] - cy);
						lo = Math.min(lo, rad); hi = Math.max(hi, rad);
					}
					found.push(count); los.push(lo); his.push(hi); pix.push(i - st + 1);
				}
				out('      ' + pad(R, 6) + pad(m, 13) + pad(middle(pix), 17) + pad(middle(found), 35) + pad(middle(los).toFixed(1) + ' to ' + (middle(his) > 3 * R ? 'no limit' : middle(his).toFixed(1)), 26));
			}
		}

		// ---- 7. arcs read back ---------------------------------------------------------------------------------
		out('\n7. ARCS READ BACK');
		{
			const until = n => (w, H, laps) => laps >= n;
			let most = 0;
			const reading = (way, steps) => {
				const st = newArc(way);
				for (const d of steps) { if (!feedArc(st, d)) return null; most = Math.max(most, st.cases.length); }
				return st;
			};

			/**
			 * Every stroke of n steps whose first pixel is the nearest of its row or column to the circle: from
			 * every centre on the grids of bends 1 to G that is 2.5 to RMAX pixels from the first pixel, both ways
			 * round, and from every remainder that keeps the first pixel the nearest. Returns the chains drawn, each
			 * with the centres that drew it, and counts the cases where the reading at the centre (arcAt) is not
			 * exactly the remainders that drew the chain.
			 */
			function drawnFrom(G, n, RMAX) {
				const chains = new Map(), centres = [];
				let strokes = 0, wrong = 0;
				for (let den = 1; den <= G; den++) for (let cx = -RMAX * den; cx <= RMAX * den; cx++) for (let cy = -RMAX * den; cy <= RMAX * den; cy++) {
					const r2 = (cx * cx + cy * cy) / (den * den);
					if (r2 < 6.25 || r2 > RMAX * RMAX) continue;
					centres.push([den, cx, cy]);
					for (const way of [1, -1]) {
						const w = [way * cy, -way * cx], g = way * den, X = Math.abs(cross(w, inwardOf(octantOf(w, way), way))), found = new Map();
						for (let N = -2 * X - den + 1; N <= 2 * X - den; N++) {
							// twice the remainder is way·N: a whole remainder at bend g when it is even, else the same circle at bend 2g
							const T = way * N, st = T % 2 === 0 ? strokeOf(w, bendOf(g), T / 2, until(n)) : strokeOf([2 * w[0], 2 * w[1]], bendOf(2 * g), T, until(n)), key = st.steps.join('');
							strokes++;
							if (!found.has(key)) found.set(key, []);
							found.get(key).push(T);
						}
						for (const [key, list] of found) {
							const r = arcAt(key.split('').map(Number), way, [cx, cy], den), lo = Math.min(...list), hi = Math.max(...list);
							if (!r || r[0] !== lo || r[1] !== hi || list.length !== hi - lo + 1) wrong++;
							const ck = way + ':' + key;
							if (!chains.has(ck)) chains.set(ck, new Set());
							chains.get(ck).add(den + ',' + cx + ',' + cy);
						}
					}
				}
				return { chains, centres, strokes, wrong };
			}

			/** The reader against every centre of the grids: a centre that draws a chain is kept, and a centre that is kept draws it. */
			function against(set, every) {
				let read = 0, room = 0, noRoom = 0, missed = 0, extra = 0;
				const kinds = { area: 0, stretch: 0, point: 0 };
				const one = (way, steps, drew) => {
					read++;
					const st = reading(way, steps);
					if (!st) { if (drew.size) noRoom++; missed += drew.size; return; }
					room++;
					for (const c of st.cases) kinds[c.shape.kind]++;
					for (const [den, cx, cy] of set.centres) {
						const kept = keeps(st, [cx, cy], den), draws = drew.has(den + ',' + cx + ',' + cy);
						if (draws && !kept) missed++;
						if (kept && !draws) extra++;
					}
				};
				if (!every) for (const [key, drew] of set.chains) { const [way, st] = key.split(':'); one(+way, st.split('').map(Number), drew); }
				else for (const way of [1, -1]) for (let code = 0; code < 8 ** every; code++) {
					const steps = [];
					for (let i = 0, c = code; i < every; i++) { steps.push(c % 8); c = Math.floor(c / 8); }
					one(way, steps, set.chains.get(way + ':' + steps.join('')) || new Set());
				}
				return { read, room, noRoom, missed, extra, kinds };
			}

			out('   strokes drawn from every centre on the grids of bends 1 to G, 2.5 to 7 pixels off (6 for the last row), both ways round, from every remainder that keeps the first pixel the nearest of its row or column:');
			out('      G   steps   strokes drawn   chains   the reading at the centre is not the remainders that drew it   chains read   no room left   centres that draw a chain and are not kept   centres kept that do not draw it');
			const sets = {};
			for (const [G, n, RMAX] of [[3, 5, 7], [3, 8, 7], [2, 14, 6]]) {
				const set = drawnFrom(G, n, RMAX), a = against(set, 0);
				sets[n] = set;
				out('      ' + G + pad(n, 8) + pad(set.strokes, 16) + pad(set.chains.size, 9) + pad(set.wrong, 40) + pad(a.read, 36) + pad(a.noRoom, 15) + pad(a.missed, 28) + pad(a.extra, 40));
			}
			{
				const a = against(sets[5], 5);
				out('   every chain of 5 steps over the 8 directions, read both ways round: ' + a.read + ' readings; a circle fits ' + a.room + '; centres that draw a chain and are not kept: ' + a.missed + '; centres kept that do not draw it: ' + a.extra);
			}

			// larger circles, against a brute force written apart: it works from the pairs, as the rule of section 6 does
			{
				const brute = (steps, wx, wy) => {
					let w = [wx, wy];
					const n0 = dot(w, w), m0 = Math.max(Math.abs(wx), Math.abs(wy));
					let lo2 = 2 * n0 - 2 * m0 + 1, hi2 = 2 * n0 + 2 * m0 + 1;       // lo2 <= twice the radius squared < hi2
					for (const d of steps) {
						const k = octantOf(w), other = d === k ? next(k) : d === next(k) ? k : -1;
						if (other < 0) return null;
						const a = [w[0] - DIRS[d][1], w[1] + DIRS[d][0]], b = [w[0] - DIRS[other][1], w[1] + DIRS[other][0]], na = dot(a, a), nb = dot(b, b);
						if (na > nb) lo2 = Math.max(lo2, na + nb); else hi2 = Math.min(hi2, na + nb);
						if (lo2 >= hi2) return null;
						w = a;
					}
					const tLo = Math.max(1, Math.ceil(lo2 / 2)), tHi = Math.ceil(hi2 / 2) - 1;
					return tLo <= tHi ? [tLo, tHi] : null;
				};
				let stretches = 0, tried = 0, some = 0, differ = 0;
				for (const [R, lens] of [[10, [8, 13, 21]], [20, [13, 21, 34]], [33, [20, 40]]]) for (const len of lens) {
					const full = circleOf(R * R).steps, n = full.length, W = 3 * R + 10;
					for (let i = 0; i < n; i += 3) {
						const steps = [];
						for (let j = 0; j < len; j++) steps.push(full[(i + j) % n]);
						stretches++;
						for (let wx = -W; wx <= W; wx++) for (let wy = -W; wy <= W; wy++) {
							if (wx * wx + wy * wy < 9) continue;
							tried++;
							// the pair (wx, wy) puts the centre at (-wy, wx); a whole radius squared is |w|² less a whole remainder
							const a = brute(steps, wx, wy), r = arcAt(steps, 1, [-wy, wx], 1), size = wx * wx + wy * wy;
							let b = null;
							if (r) { const hLo = Math.ceil(r[0] / 2), hHi = Math.floor(r[1] / 2); if (hLo <= hHi) b = [Math.max(1, size - hHi), size - hLo]; }
							if (a || b) some++;
							if ((a ? a.join() : '') !== (b ? b.join() : '')) differ++;
						}
					}
				}
				out('   stretches of circles of radius 10, 20 and 33, against a brute force written apart, at every centre on a pixel within reach: ' + stretches + ' stretches, ' + tried + ' centres tried; either finds a circle at ' + some + '; the two give different radii: ' + differ);
			}

			// whole rounds
			let rounds = 0, broken = 0, lost = 0, laps = 0, longest = 0, other = 0;
			const kinds = { area: 0, stretch: 0, point: 0 };
			const whole = (w, g, H, simplest) => {
				const way = g > 0 ? 1 : -1, den = Math.abs(g), r = roundOf(w, bendOf(g), H, 4000);
				if (!r.closed) return;
				rounds++; laps += r.steps.length; longest = Math.max(longest, r.steps.length);
				const st = reading(way, r.steps), C = [-way * w[1], way * w[0]];
				if (!st) { broken++; return; }
				const at = arcAt(r.steps, way, C, den);
				if (!keeps(st, C, den) || !at || 2 * H < at[0] || 2 * H > at[1]) lost++;
				for (const c of st.cases) kinds[c.shape.kind]++;
				if (simplest) { const sim = simplestArc(st); if (!sim || sim.den !== den || sim.C[0] !== C[0] || sim.C[1] !== C[1]) other++; }
			};
			const start = T => { let x0 = 0; while ((x0 + 1) * (x0 + 1) <= T) x0++; if ((x0 + 1) * (x0 + 1) - T < T - x0 * x0) x0++; return x0; };
			out('   whole rounds read as one arc:');
			out('      rounds                                                       number   steps   not read as one arc   own circle not kept   the simplest circle has another centre');
			const row = (title, run, simplest) => {
				const before = [rounds, laps, broken, lost, other];
				run();
				out('      ' + title.padEnd(60) + pad(rounds - before[0], 7) + pad(laps - before[1], 8) + pad(broken - before[2], 22) + pad(lost - before[3], 22) + pad(simplest ? other - before[4] : 'not looked for', 41));
			};
			row('about a pixel, every radius squared from 4 to 150', () => { for (let T = 4; T <= 150; T++) whole([0, start(T)], 1, start(T) * start(T) - T, true); }, true);
			row('about a pixel, every 7th radius squared from 151 to 3600', () => { for (let T = 151; T <= 3600; T += 7) whole([0, start(T)], 1, start(T) * start(T) - T, false); }, false);
			for (const g of [2, 3, -1, -2, -3]) row('bend ' + g + ', every start pair of radius 3 to 7, remainder 0', () => {
				for (let wx = -7 * Math.abs(g); wx <= 7 * Math.abs(g); wx++) for (let wy = -7 * Math.abs(g); wy <= 7 * Math.abs(g); wy++) { const r2 = (wx * wx + wy * wy) / (g * g); if (r2 >= 9 && r2 <= 49) whole([wx, wy], g, 0, false); }
			}, false);
			out('      in all ' + rounds + ' rounds, ' + laps + ' steps, the longest ' + longest + ' steps; left for the centre at the end: areas ' + kinds.area + ', stretches of a line ' + kinds.stretch + ', single points ' + kinds.point);

			// stretches cut from a round
			const middle = list => list.slice().sort((p, q) => p - q)[Math.floor(list.length / 2)], rad = x => (x === Infinity ? 'no limit' : x.toFixed(1));
			out('   stretches cut from a circle about a pixel, from every pixel of its round:');
			out('      radius   steps read   part of the round   the drawn circle is kept   a line also fits   radius left: middle case; widest case   simplest circle has the drawn centre   it draws the steps again');
			for (const [R, lens] of [[5, [4, 7, 10, 14, 28]], [10, [8, 13, 21, 28, 56]], [20, [13, 21, 34, 56, 112]], [40, [21, 34, 55, 114, 228]]]) {
				const full = roundOf([0, R], bendOf(1), 0, 4000).steps, n = full.length, states = [];
				{ let w = [0, R], H = 0; for (let i = 0; i < n; i++) { states.push([w, H]); const r = lapOf(w, bendOf(1), H); w = r[1]; H = r[2]; } }
				for (const len of lens) {
					let kept = 0, alsoLine = 0, same = 0, again = 0;
					const los = [], his = [];
					for (let s0 = 0; s0 < n; s0++) {
						const steps = [];
						for (let i = 0; i < len; i++) steps.push(full[(s0 + i) % n]);
						const st = reading(1, steps), [w, H] = states[s0], C = [-w[1], w[0]];
						if (!st) continue;
						const at = arcAt(steps, 1, C, 1), range = radiusOf(st), line = !!readSteps(steps);
						if (keeps(st, C, 1) && at && at[0] <= 2 * H && 2 * H <= at[1]) kept++;
						los.push(range[0]); his.push(range[1]);
						if (line) { alsoLine++; continue; }
						const sim = simplestArc(st, 4);
						if (!sim) continue;
						if (sim.den === 1 && sim.C[0] === C[0] && sim.C[1] === C[1]) same++;
						if (strokeOf(sim.w, bendOf(sim.g), sim.H, until(len)).steps.join('') === steps.join('')) again++;
					}
					out('      ' + pad(R, 6) + pad(len, 13) + pad((len / n).toFixed(2), 20) + pad(kept + ' of ' + n, 27) + pad(alsoLine + ' of ' + n, 19) + pad(rad(middle(los)) + ' to ' + rad(middle(his)) + '; ' + rad(Math.min(...los)) + ' to ' + rad(Math.max(...his)), 40)
						+ pad(same + ' of ' + (n - alsoLine), 39) + pad(again + ' of ' + (n - alsoLine), 27));
				}
			}

			// finer bends: is the circle that drew a stretch among those the reading keeps?
			out('   a quarter of a round cut from every pixel of every round, start pairs of radius 3 to 7, remainder 0:');
			out('      bend   rounds   stretches   no circle fits   the drawn circle is kept   first pixel not the nearest of its row or column');
			for (const g of [1, 2, 3, -2]) {
				const way = g > 0 ? 1 : -1, den = Math.abs(g);
				let count = 0, cuts = 0, kept = 0, off = 0, none = 0;
				for (let wx = -7 * den; wx <= 7 * den; wx++) for (let wy = -7 * den; wy <= 7 * den; wy++) {
					const r2 = (wx * wx + wy * wy) / (g * g);
					if (r2 < 9 || r2 > 49) continue;
					const full = roundOf([wx, wy], bendOf(g), 0, 4000);
					if (!full.closed) continue;
					const n = full.steps.length, len = Math.max(4, n >> 2);
					count++;
					let w = [wx, wy], H = 0;
					for (let s0 = 0; s0 < n; s0++) {
						const steps = [];
						for (let i = 0; i < len; i++) steps.push(full.steps[(s0 + i) % n]);
						const X = Math.abs(cross(w, inwardOf(octantOf(w, way), way))), N = 2 * H * way, st = reading(way, steps);
						cuts++;
						if (!(-2 * X - den < N && N <= 2 * X - den)) off++;
						if (!st) none++;
						else { const at = arcAt(steps, way, [-way * w[1], way * w[0]], den); if (at && at[0] <= 2 * H && 2 * H <= at[1]) kept++; }
						const r = lapOf(w, bendOf(g), H);
						w = r[1]; H = r[2];
					}
				}
				out('      ' + pad(g, 4) + pad(count, 9) + pad(cuts, 12) + pad(none, 17) + pad(kept + ' (' + (100 * kept / cuts).toFixed(2) + '%)', 27) + pad(off, 30));
			}

			// arcs with wrong steps: whatever the reader takes, and finds a simplest circle for, that circle draws again
			{
				let seed = 987654321, tried = 0, fits = 0, found = 0, again = 0;
				const rnd = n => { seed = (seed * 48271) % 2147483647; return seed % n; };
				for (let it = 0; it < 20000; it++) {
					const g = [1, 1, 2, 3, -1, -2][rnd(6)], den = Math.abs(g), R = 3 + rnd(12), wx = rnd(2 * R * den + 1) - R * den, wy = rnd(2 * R * den + 1) - R * den;
					if ((wx * wx + wy * wy) / (g * g) < 6.25) continue;
					const len = 6 + rnd(30), steps = strokeOf([wx, wy], bendOf(g), 0, until(len)).steps;
					for (let q = rnd(3); q > 0; q--) { const i = rnd(len); steps[i] = (steps[i] + (rnd(2) ? 1 : 7)) % 8; }
					tried++;
					const st = reading(g > 0 ? 1 : -1, steps);
					if (!st) continue;
					fits++;
					const sim = simplestArc(st, 12, 200);
					if (!sim) continue;
					found++;
					if (strokeOf(sim.w, bendOf(sim.g), sim.H, until(len)).steps.join('') === steps.join('')) again++;
				}
				out('   arcs of 6 to 35 steps drawn at random, then given up to two wrong steps (random cases): ' + tried + ' chains; a circle fits ' + fits + '; a simplest circle is found for ' + found + ' (up to bend 12, within 200 pixels); it does not draw the steps again: ' + (found - again));
			}
			out('   most cases held at once, in every reading of this section: ' + most);
		}

		// ---- 8. frames and shares ------------------------------------------------------------------------------
		out('\n8. FRAMES AND SHARES');
		{
			let seed = 12345;
			const rnd = n => { seed = (seed * 48271) % 2147483647; return seed % n; }, rp = m => [rnd(2 * m + 1) - m, rnd(2 * m + 1) - m];
			const N = 200000;
			let wrongTurn = 0, wrongSkew = 0;
			for (let i = 0; i < N; i++) {
				const u = rp(40), v = rp(40), z = rp(25), was = seenFrom(u, v), now = seenFrom(turnBy(u, z), turnBy(v, z)), zz = dot(z, z);
				if (now[0] !== zz * was[0] || now[1] !== zz * was[1]) wrongTurn++;
				const M = [rp(9), rp(9)], by = p => [M[0][0] * p[0] + M[0][1] * p[1], M[1][0] * p[0] + M[1][1] * p[1]], e1 = rp(30), e2 = rp(30), p = rp(60), det = cross(M[0], M[1]);
				const a = sharesOf(p, e1, e2), b = sharesOf(by(p), by(e1), by(e2));
				if (b[0] !== det * a[0] || b[1] !== det * a[1] || b[2] !== det * a[2]) wrongSkew++;
			}
			out('   turned and scaled by a pair z: one pair seen from another is the same two numbers, both times |z|²: wrong in ' + wrongTurn + ' of ' + N);
			out('   under any whole-number skew M: the three numbers of a share are the same, all times det M: wrong in ' + wrongSkew + ' of ' + N);

			let frames = 0, plain = 0, tight = 0, open = 0, uneven = 0, missed = 0, worst = 0;
			for (let a = -10; a <= 10; a++) for (let b = -10; b <= 10; b++) for (let c = -10; c <= 10; c += 2) for (let d = -10; d <= 10; d += 2) {
				const e1 = [a, b], e2 = [c, d], det = cross(e1, e2);
				if (det <= 0) continue;
				// left out when the oval's sharpest bend is tighter than a circle of radius 2
				const sum = a * a + b * b + c * c + d * d, root = Math.sqrt(sum * sum - 4 * det * det), minor = (sum - root) / 2, major = (sum + root) / 2;
				if (minor / Math.sqrt(major) < 2) { tight++; continue; }
				frames++;
				if (c === -b && d === a) plain++;
				const o = ovalOf(e1, e2);
				if (!o.closed) { open++; continue; }
				if (!repeats(o.steps, 2, 4)) uneven++;
				const pts = pointsOf(o.steps).map(p => [p[0] + a, p[1] + b]), has = q => pts.some(p => p[0] === q[0] && p[1] === q[1]);
				if (!has(e2) || !has([-a, -b]) || !has([-c, -d])) missed++;
				const m = measureOf(e1, e2);
				for (const p of pts) worst = Math.max(worst, Math.abs(sized(m, p) - det * det) / (2 * Math.hypot(m[0] * p[0] + m[1] * p[1], m[1] * p[0] + m[2] * p[1])));
			}
			out('   the circle of a frame of two pairs: ' + frames + ' frames (' + plain + ' of them plain circles; ' + tight + ' left out, their sharpest bend tighter than radius 2)');
			out('      does not come back to its start: ' + open + '; halves not alike: ' + uneven + '; misses one of the frame\'s own four points: ' + missed + '; furthest pixel from the true curve: about ' + worst.toFixed(2));
			out('   one face in ten frames:');
			for (const [name, e1, e2] of FRAMES) {
				const f = faceOf(e1, e2);
				out('      ' + name.padEnd(22) + ('(' + e1 + ' | ' + e2 + ')').padEnd(18) + (f.whole ? 'whole' : 'BROKEN') + '; outline ' + pad(f.outline.length, 2) + ' pixels; eyes at (' + f.eyes[0] + ') and (' + f.eyes[1] + '); mouth ' + f.mouth.length + ' pixels from (' + f.mouth[0] + ') to (' + f.mouth[f.mouth.length - 1] + ')');
			}
		}

		// ---- 9. the examples the document quotes ---------------------------------------------------------------
		out('\n9. EXAMPLES');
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
		out('\n   a quarter of the circle of radius 5, lap by lap, from its rightmost pixel');
		{
			let w = [0, 5], H = 0;
			out('     lap   pair before   remainder after a step in k   after a step in k + 1   step taken   remainder');
			for (let i = 0; i < 7; i++) {
				const k = octantOf(w), r = lapOf(w, bendOf(1), H), after = d => H - 2 * cross(w, DIRS[d]) + sized(bendOf(1), DIRS[d]);
				out('     ' + pad(i + 1, 3) + pad('(' + w + ')', 14) + pad(ARROWS[k] + ' ' + pad(after(k), 3), 24) + pad(ARROWS[next(k)] + ' ' + pad(after(next(k)), 3), 22) + pad(ARROWS[r[0]], 12) + pad(r[2], 13));
				w = r[1]; H = r[2];
			}
			out('     the pair is now (' + w + '): the first pair turned a quarter');
			const up = strokeOf([-5, 0], bendOf(1), 0, (v, H_, laps) => laps > 0 && v[0] === 5 && v[1] === 0), down = strokeOf(up.w, bendOf(-1), 0, (v, H_, laps) => laps > 0 && v[0] === -5 && v[1] === 0);
			out('\n   an S: bend +1 from the pair (-5,0) until the pair is (5,0), ' + up.steps.length + ' laps; then bend -1 until it is (-5,0) again, ' + down.steps.length + ' laps');
			out('     ' + up.steps.map(d => ARROWS[d]).join('') + ' | ' + down.steps.map(d => ARROWS[d]).join(''));
		}
		function traceArc(title, steps) {
			out('\n   ' + title + '\n   steps: ' + arrows(steps));
			out('     step       cases   left for the centre       radius left        a line still fits   simplest circle: pair, bend, remainder');
			const st = newArc(1), line = newReader();
			let straight = true;
			for (let i = 0; i < steps.length; i++) {
				if (!feedArc(st, steps[i])) { out('     step ' + pad(i + 1, 2) + ' ' + ARROWS[steps[i]] + '  no circle fits: the call ends at the pixel before'); break; }
				straight = straight && feed(line, steps[i]);
				const kinds = { area: 0, stretch: 0, point: 0 }, r = radiusOf(st), sim = simplestArc(st, 8, 64);
				for (const c of st.cases) kinds[c.shape.kind]++;
				const left = [kinds.area && kinds.area + (kinds.area > 1 ? ' areas' : ' area'), kinds.stretch && kinds.stretch + (kinds.stretch > 1 ? ' stretches' : ' stretch'), kinds.point && kinds.point + (kinds.point > 1 ? ' points' : ' point')].filter(Boolean).join(', ');
				out('     step ' + pad(i + 1, 2) + ' ' + ARROWS[steps[i]] + pad(st.cases.length, 7) + '   ' + left.padEnd(26) + (r[0].toFixed(1) + ' to ' + (r[1] === Infinity ? 'no limit' : r[1].toFixed(1))).padEnd(19) + (straight ? 'yes' : 'no').padEnd(20)
					+ (sim ? '(' + sim.w + '), ' + sim.g + ', ' + sim.H + '   radius ' + sim.radius.toFixed(2) : 'none within 64 pixels'));
			}
		}
		traceArc('a circle of radius 10, read from its rightmost pixel', circleOf(100).steps.slice(0, 24));
		function tell(title, steps, closed) {
			const read = closed ? loopOf(steps) : { start: 0, laps: 1, strokes: strokesOf(steps) }, turnedSteps = steps.slice(read.start).concat(steps.slice(0, read.start)), pts = pointsOf(steps);
			out('\n   ' + title + ': ' + steps.length + ' steps' + (closed ? ', closed, read from step ' + (read.start + 1) : '') + '\n   ' + turnedSteps.map(d => ARROWS[d]).join(''));
			if (read.laps > 1) out('     ' + read.laps + ' laps of the strokes below, each lap turned ' + read.by + ' ring places from the one before');
			const frac = (v, den) => (v % den === 0 ? String(v / den) : (v / den).toFixed(2));
			for (const k of read.strokes) {
				const where = 'steps ' + pad(k.from + 1, 2) + ' to ' + pad(k.to, 2);
				if (k.kind === 'line') { out('     line   ' + where + '   phase ' + show(k.phase)); continue; }
				const c = k.circle, p = pts[(k.from + read.start) % steps.length], r = k.radius;
				const again = c && strokeOf(c.w, bendOf(c.g), c.H, (w, H, laps) => laps >= k.to - k.from).steps.join('') === turnedSteps.slice(k.from, k.to).join('');
				out('     arc    ' + where + '   to the ' + (k.way > 0 ? 'left ' : 'right') + '   radius left ' + (r[0].toFixed(1) + ' to ' + (r[1] === Infinity ? 'no limit' : r[1].toFixed(1))).padEnd(16)
					+ (c ? '   simplest: centre (' + frac(p[0] * c.den + c.C[0], c.den) + ', ' + frac(p[1] * c.den + c.C[1], c.den) + '), radius ' + c.radius.toFixed(2) + ', as pair (' + c.w + '), bend ' + c.g + ', remainder ' + c.H + (again ? '' : '   DOES NOT DRAW THE STEPS AGAIN') : '   no simple circle within reach'));
			}
		}
		{
			const until = (g, to) => (v, H_, laps) => laps > 0 && sameDir(v, to), arc = (w, g, to) => strokeOf(w, bendOf(g), 0, until(g, to)).steps, side = (k, n) => stepsOf(k, 0, 1, n, 0);
			out('\n   curves read as strokes, each stroke taking every step it can (positions are in pixels from the first pixel of the chain as drawn)');
			for (const T of [9, 21, 25, 100]) tell('the circle of radius squared ' + T + ' about a pixel', circleOf(T).steps, true);
			tell('an S: a half circle of radius 5 to the left, then one to the right', arc([-5, 0], 1, [5, 0]).concat(arc([5, 0], -1, [-5, 0])), false);
			tell('an S: a half circle of radius 12 to the left, then one to the right', arc([-12, 0], 1, [12, 0]).concat(arc([12, 0], -1, [-12, 0])), false);
			tell('a 3: a half circle of radius 4 over one of radius 5, both to the right', arc([4, 0], -1, [-4, 0]).concat(arc([5, 0], -1, [-5, 0])), false);
			tell('a hook: 12 steps down, then a half circle of radius 4 to the left', side(6, 12).concat(arc([0, -4], 1, [0, 4])), false);
			tell('a square, 8 steps a side', [0, 2, 4, 6].flatMap(k => side(k, 8)), true);
			const rounded = (n, r) => [0, 1, 2, 3].flatMap(q => side(2 * q, n).concat(arc([[r, 0], [0, r], [-r, 0], [0, -r]][q], 1, [[0, r], [-r, 0], [0, -r], [r, 0]][q])));
			tell('a square with round corners: sides of 8 steps, corners of radius 4', rounded(8, 4), true);
			tell('a square with round corners: sides of 20 steps, corners of radius 8', rounded(20, 8), true);
			tell('an oval: the circle of the frame (9,0) and (0,6)', ovalOf([9, 0], [0, 6]).steps, true);
			tell('a slanted oval: the circle of the frame (6,0) and (3,6)', ovalOf([6, 0], [3, 6]).steps, true);
			tell('a line at 0 + 2/5', stepsOf(0, 2, 5, 20, 0), false);
			tell('a corner: a line at 0 + 1/3, then the same line a quarter turn on', stepsOf(0, 1, 3, 9, 0).concat(stepsOf(2, 1, 3, 9, 0)), false);
		}
		out('\n   one face in four frames (# outline, o eyes, = mouth)');
		{
			const blocks = [0, 1, 4, 2].map(i => {
				const f = faceOf(FRAMES[i][1], FRAMES[i][2]), mark = new Map();
				f.outline.forEach(p => mark.set(p + '', '#')); f.eyes.forEach(p => mark.set(p + '', 'o')); f.mouth.forEach(p => mark.set(p + '', '='));
				const xs = f.outline.map(p => p[0]), ys = f.outline.map(p => p[1]), rows = [];
				for (let y = Math.max(...ys); y >= Math.min(...ys); y--) { let r = ''; for (let x = Math.min(...xs) - 1; x <= Math.max(...xs) + 1; x++) r += mark.get(x + ',' + y) || '.'; rows.push(r); }
				return rows;
			});
			const tall = Math.max(...blocks.map(b => b.length));
			for (let i = 0; i < tall; i++) out('     ' + blocks.map(b => (i >= tall - b.length ? b[i - tall + b.length] : ' '.repeat(b[0].length))).join('   '));
		}
		out('\ndone in ' + ((Date.now() - started) / 1000).toFixed(1) + ' s');
	}

	// -----------------------------------------------------------------------------------------------------------
	// 11. Today's brain (node, with libs/node built)
	// -----------------------------------------------------------------------------------------------------------

	/** The Brain class of libs/node, or null with the reason printed. */
	async function loadBrain() {
		const path = await import('node:path'), url = await import('node:url'), fs = await import('node:fs');
		const lib = path.resolve(path.dirname(path.resolve(process.argv[1])), '..', 'libs', 'node', 'index.js');
		if (!fs.existsSync(lib)) { console.log('libs/node/index.js was not found. Build the brain first.'); return null; }
		try { return (await import(url.pathToFileURL(lib).href)).Brain; }
		catch (e) { console.log('The brain could not be loaded: ' + e.message + '\nBuild libs/node first.'); return null; }
	}

	async function runBrain() {
		const Brain = await loadBrain();
		if (!Brain) return;

		/** A fresh brain that sees a picture of pixels, and a way to show it frames and print what it built. */
		function fresh() {
			const brain = new Brain({ h: 256, policy: 'eventsToActions' });
			const x = brain.declareAxis('x'), y = brain.declareAxis('y');
			const dim = brain.declareChannel({ name: 'image', event: { name: 'pixel', resolution: 4 }, axes: [x, y] }).eventDim;
			brain.declareChannel({ name: 'digit', action: { name: 'digit', resolution: 10 } });
			let known = new Set();
			return {
				px: (colour, pts) => pts.map(([X, Y]) => ({ dim, bucket: colour, position: [X, Y] })),
				show(label, frames, brief) {
					let stats;
					const apex = [];
					for (const f of frames) { brain.processFrame(f, []); stats = brain.getStats(); apex.push(stats.apexActivations); brain.resetContext(); }
					const now = new Set(brain.getDictionary().map(f => f.description)), added = [...now].filter(d => !known.has(d)), gone = [...known].filter(d => !now.has(d));
					console.log(label + ': ' + frames.length + (frames.length === 1 ? ' show' : ' shows') + ' -> functions ' + stats.functions + (brief ? ' (' + added.length + ' new, ' + gone.length + ' gone)' : '') + ', apex per show [' + apex.join(' ') + ']');
					if (!brief) { for (const d of added) console.log('     + ' + d); for (const d of gone) console.log('     - ' + d); }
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
		// a circle of radius R about the pixel (ox, oy), drawn by the stroke rule from its rightmost pixel
		const circle = (R, ox, oy) => pointsOf(circleOf(R * R).steps).slice(0, -1).map(p => [p[0] + R + ox, p[1] + oy]);
		const places = k => [14 + (k % 3), 14 + ((k >> 1) % 3)], eight = draw => Array.from({ length: 8 }, (_, k) => draw(...places(k)));
		console.log('\nCIRCLES: what today\'s brain builds when it is shown circles, one radius after another');
		{
			const b = fresh();
			for (const R of [3, 4, 5, 6, 8, 10]) b.show('radius ' + R + ', ' + circle(R, 0, 0).length + ' pixels', eight((ox, oy) => b.px(1, circle(R, ox, oy))), true);
			for (const R of [3, 4, 5, 6, 8, 10]) b.show('radius ' + R + ' again', [b.px(1, circle(R, ...places(1)))], true);
			for (const R of [7, 9]) b.show('radius ' + R + ', never shown', [b.px(1, circle(R, ...places(1)))], true);
		}
		console.log('\nA FACE: an outline, two eyes and a mouth that do not touch');
		{
			const b = fresh(), eyes = [[-3, 2], [-3, 3], [3, 2], [3, 3]], mouth = [[-2, -3], [-1, -3], [0, -3], [1, -3], [2, -3]], upright = [[0, -5], [0, -4], [0, -3], [0, -2], [0, -1]];
			const put = (pts, ox, oy) => pts.map(p => [p[0] + ox, p[1] + oy]), face = (e, m) => (ox, oy) => b.px(1, circle(7, ox, oy).concat(put(e, ox, oy), put(m, ox, oy)));
			b.show('the outline alone', eight((ox, oy) => b.px(1, circle(7, ox, oy))), true);
			b.show('the whole face', Array.from({ length: 10 }, (_, k) => face(eyes, mouth)(...places(k))), true);
			b.show('the outline alone, again', [b.px(1, circle(7, ...places(2)))], true);
			b.show('the eyes and the mouth alone', [b.px(1, put(eyes.concat(mouth), ...places(2)))], true);
			b.show('the face with the eyes one pixel higher', [face(eyes.map(p => [p[0], p[1] + 1]), mouth)(...places(2))], true);
			b.show('the face with the mouth turned upright', [face(eyes, upright)(...places(2))], true);
		}
	}

	// -----------------------------------------------------------------------------------------------------------
	// 12. A line at every slope, shown to the brain with variables on (node, with libs/node built)
	// -----------------------------------------------------------------------------------------------------------

	async function runLines(brief) {
		const Brain = await loadBrain();
		if (!Brain) return;
		const SIDE = 14, STEPS = SIDE - 1, SHOWS = 2;

		// Every slope the grid has, each once: the phases k + a/b of half the ring, with one line of 14 pixels at each.
		const lines = [];
		for (let k = 0; k < 4; k++) for (const [a, b] of farey(STEPS)) {
			if (a === b) continue;
			const pts = pointsOf(stepsOf(k, a, b, STEPS, b >> 1)).map(p => [p[0], -p[1]]), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
			const ox = idiv(STEPS - (Math.max(...xs) - Math.min(...xs)), 2) - Math.min(...xs), oy = idiv(STEPS - (Math.max(...ys) - Math.min(...ys)), 2) - Math.min(...ys);
			lines.push({ phase: [k, a, b], pixels: pts.map(p => [p[0] + ox, p[1] + oy]) });
		}

		/**
		 * A fresh brain with variables on that sees white pixels, shown every line SHOWS times, and a way to show it
		 * one more picture. The order of the lines changes from one showing to the next, and is the same on every run.
		 */
		function taught() {
			let seed = 1;
			const mixed = () => lines.map(l => [(seed = (seed * 48271) % 2147483647), l]).sort((p, q) => p[0] - q[0]).map(p => p[1]);
			const brain = new Brain({ h: 256, policy: 'eventsToActions', variables: true });
			const x = brain.declareAxis('x'), y = brain.declareAxis('y');
			const dim = brain.declareChannel({ name: 'image', event: { name: 'pixel', resolution: 2 }, axes: [x, y] }).eventDim;
			const show = pixels => {
				brain.processFrame(pixels.map(([X, Y]) => ({ dim, bucket: 1, position: [X, Y] })), []);
				const acts = brain.getLastFrame().activations;
				brain.resetContext();
				return acts;
			};
			for (let i = 0; i < SHOWS; i++) for (const l of mixed()) show(l.pixels);
			return { show, dictionary: brain.getDictionary() };
		}

		const frac = (top, bottom) => (bottom === 1 ? String(top) : top + '/' + bottom);
		// an offset of the board is [time, x, y] with +y down; the arrows point the way it looks in the pictures
		const arrow = o => (o ? ARROWS[DIRS.findIndex(d => d[0] === o[1] && d[1] === -o[2])] : '?');

		/** What stands on the apex for one line: how many calls, and when it is one call, the call in plain words. */
		function read(acts, [, a, b], ids) {
			const apex = acts.filter(x => x.onApex);
			if (apex.length !== 1) return { calls: apex.length, text: apex.length + ' calls' };
			const call = apex[0];
			if (call.neuron === ids.run) return { calls: 1, kind: 'run', text: 'run(n = ' + call.numbers[1] + ')', runs: '', range: '', way: arrow(call.bound) };
			if (call.neuron !== ids.line || !call.ratio) return { calls: 1, kind: 'other', text: 'a call of #' + call.neuron };
			const [low, lowOver, high, highOver, n, nOver] = call.ratio, open = highOver === 0;
			const first = call.covers.map(r => acts.find(x => x.index === r.index)).find(x => x && x.bound);
			// the line was drawn with `big` laps of a run for every `small` steps from one run to the next
			const big = Math.max(a, b - a), small = Math.min(a, b - a);
			return {
				calls: 1, kind: 'line',
				text: 'line(n = ' + frac(n, nOver) + (open ? ' or more' : '') + ', m = ' + call.numbers[1] + ')',
				runs: call.laps.join(' '),
				range: open ? 'over ' + frac(low, lowOver) : frac(low, lowOver) + ' to ' + frac(high, highOver),
				way: arrow(first && first.bound) + ' then ' + arrow(call.bound),
				drawn: frac(big, small),
				holds: low * small < big * lowOver && (open || big * highOver < high * small),
			};
		}

		const now = taught();
		const ids = { run: -1, line: -1 };
		for (const f of now.dictionary) { if (f.description.includes('(last)')) ids.line = f.interneuron; else ids.run = f.interneuron; }
		const rows = lines.map(l => ({ line: l, acts: now.show(l.pixels) }));
		if (!rows.length || !rows[0].acts.length || !('laps' in rows[0].acts[0])) { console.log('This build of the brain has no variables switch. Build the brain again.'); return; }
		for (const r of rows) r.call = read(r.acts, r.line.phase, ids);

		console.log('A LINE AT EVERY SLOPE of a ' + SIDE + ' by ' + SIDE + ' grid: ' + lines.length + ' slopes, each line ' + SIDE + ' pixels, each shown ' + SHOWS + ' times, then once more to read it');
		console.log('The phase is the document\'s: k + a/b is direction k, with a of every b steps in direction k + 1.');
		if (!brief) {
			console.log('\nEVERY LINE as the brain holds it (n can be: what the ' + SIDE + ' pixels allow)\n');
			console.log('  ' + 'phase'.padEnd(11) + 'the call'.padEnd(30) + 'laps of each run'.padEnd(29) + 'n can be'.padEnd(16) + 'drawn with n'.padEnd(14) + 'a run goes, then one step');
			for (const { line, call } of rows) {
				console.log(('  ' + show(line.phase).padEnd(11) + call.text.padEnd(30) + (call.runs || '').padEnd(29) + (call.range || '').padEnd(16) + (call.drawn || '').padEnd(14) + (call.way || '')
					+ (call.kind === 'line' && !call.holds ? '   NOT THE SLOPE IT WAS DRAWN WITH' : '')).trimEnd());
			}
		}

		console.log('\nSIX OF THEM DRAWN, each with its call\n');
		const picked = [[0, 1, 13], [0, 2, 5], [0, 1, 2], [1, 2, 5], [2, 1, 4], [3, 3, 4]].map(p => rows.find(r => samePhase(r.line.phase, p)));
		for (let at = 0; at < picked.length; at += 3) {
			const three = picked.slice(at, at + 3), wide = 34;
			const grids = three.map(r => { const g = Array.from({ length: SIDE }, () => new Array(SIDE).fill('.')); for (const [X, Y] of r.line.pixels) g[Y][X] = '#'; return g.map(row => row.join('')); });
			for (let y = 0; y < SIDE; y++) console.log(('  ' + grids.map(g => g[y].padEnd(wide)).join('')).trimEnd());
			console.log(('  ' + three.map(r => ('phase ' + show(r.line.phase)).padEnd(wide)).join('')).trimEnd());
			console.log(('  ' + three.map(r => r.call.text.padEnd(wide)).join('')).trimEnd());
			console.log(('  ' + three.map(r => ('runs of ' + r.call.runs + ' laps').padEnd(wide)).join('')).trimEnd() + '\n');
		}

		console.log('THE DICTIONARY: ' + now.dictionary.length + (now.dictionary.length === 1 ? ' function' : ' functions'));
		for (const f of now.dictionary) {
			console.log('  ' + f.description);
			if (f.interneuron === ids.run) console.log('      run(n): a pixel, then the next pixel one step on, the same step every lap. n laps.');
			if (f.interneuron === ids.line) {
				console.log('      line(n, m): a run, then one step from its last pixel to the first pixel of the next run. m laps.');
				console.log('      n is the laps of a run for each lap of the line, and can be a fraction: runs of 2 1 2 1 laps are n = 3/2.');
			}
		}

		const count = test => rows.filter(test).length, lineCalls = count(r => r.call.kind === 'line');
		console.log('\nTHE COUNT');
		console.log('  ' + now.dictionary.length + ' functions. ' + count(r => r.call.calls === 1) + ' of ' + rows.length + ' lines stand as one call: '
			+ lineCalls + ' as one call of line, ' + count(r => r.call.kind === 'run') + ' as one call of run (flat, upright and the two diagonals are one run)');
		console.log('  the n a line was drawn with is among those its call allows: ' + count(r => r.call.kind === 'line' && r.call.holds) + ' of ' + lineCalls);
	}

	// -----------------------------------------------------------------------------------------------------------
	// 13. Serving the visual (node)
	// -----------------------------------------------------------------------------------------------------------

	async function serve(open) {
		const http = await import('node:http'), fs = await import('node:fs'), path = await import('node:path'), child = await import('node:child_process');
		const file = path.resolve(process.argv[1]);
		const page = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
			+ '<title>Phases: lines, corners and curves in whole numbers</title></head><body><script src="/algorithm-phases.js"></' + 'script></body></html>';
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
			else if (mode === 'lines') runLines(args.includes('--brief')).catch(failed);
			else if (mode === 'show') serve(!args.includes('--no-open')).catch(failed);
			else console.log('Usage: node docs/algorithm-phases.js [show | check | brain | lines] [--no-open] [--brief]');
		}
	}
})();
