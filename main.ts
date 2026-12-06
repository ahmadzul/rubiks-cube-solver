// Axis — a two-phase (Kociemba-style) Rubik's Cube solver, written for make.fun's
// "Build the best Rubik's Cube solver" bounty (rubiks-cube-solver-01-run-20261206).
//
// Design, in one paragraph: the solver reads each /input/<id>/cube.txt, parses the 54-letter
// facelet string into a cubie cube, and attacks it with Herbert Kociemba's two-phase
// algorithm — phase 1 brings the cube into the subgroup <U, D, R2, F2, L2, B2>, phase 2
// solves it inside that subgroup — guided by coordinate pruning tables built at startup.
// Where a plain two-phase stops at its first solution, this one keeps searching under a
// fixed node budget (never the clock, so two runs answer byte for byte the same), and it
// searches six views of every cube: the cube conjugated by each of the three whole-cube
// rotations that put a different axis vertical, each view also solved through the inverse
// cube. The shortest solution found wins, and a final pass squeezes out moves that cancel
// after commuting opposite faces. Everything below is derived from a small 3D model of the
// cube's facelets: the face turns, the rotations and the move tables all come out of it.
//
// The program never reads the wall clock and never uses randomness: its work is metered in
// search nodes only, which is what makes its output deterministic.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// The cube as 54 stickers in space. Each sticker has a position (x, y, z) with
// coordinates in {-1, 0, 1} on the surface of the cube and an outward normal.
// Face order in the string is U, R, F, D, L, B, nine stickers a face, row by row
// as the net is drawn in the task: U's first row touches B, D's first row
// touches F, B is drawn as seen from behind, and so on.
// ---------------------------------------------------------------------------

const FACE_NAMES = 'URFDLB';
const FACE_NORMALS = [
  [0, 1, 0], // U
  [1, 0, 0], // R
  [0, 0, 1], // F
  [0, -1, 0], // D
  [-1, 0, 0], // L
  [0, 0, -1], // B
];

/** Position of sticker (row, col) of the given face, in the net's drawing. */
function stickerPlace(face, row, col) {
  switch (face) {
    case 0: return [col - 1, 1, row - 1]; // U: rows run B -> F
    case 1: return [1, 1 - row, 1 - col]; // R: cols run F -> B
    case 2: return [col - 1, 1 - row, 1]; // F
    case 3: return [col - 1, -1, 1 - row]; // D: rows run F -> B
    case 4: return [-1, 1 - row, col - 1]; // L: cols run B -> F
    default: return [1 - col, 1 - row, -1]; // B: cols run R -> L
  }
}

const STICKERS = []; // 54 x { p: [x,y,z], n: [x,y,z] }
for (let f = 0; f < 6; f++)
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) STICKERS.push({ p: stickerPlace(f, r, c), n: FACE_NORMALS[f] });

const stickerIndex = new Map();
STICKERS.forEach((s, i) => stickerIndex.set(s.p.join(',') + '|' + s.n.join(','), i));

/** Rotate a vector by a quarter turn about an axis: dir +1 is +90 degrees (right-hand rule). */
function quarterTurn(v, axis, dir) {
  const [x, y, z] = v;
  if (axis === 0) return dir > 0 ? [x, -z, y] : [x, z, -y];
  if (axis === 1) return dir > 0 ? [z, y, -x] : [-z, y, x];
  return dir > 0 ? [-y, x, z] : [y, -x, z];
}

/**
 * The sticker permutation of a rigid motion: a quarter turn about `axis` in direction
 * `dir`, applied either to the whole cube (layer === null) or to one layer only
 * (the stickers whose position along `axis` equals `layer`). perm[t] is the sticker
 * that lands on t.
 */
function motionPerm(axis, dir, layer) {
  const perm = new Array(54);
  for (let t = 0; t < 54; t++) {
    const s = STICKERS[t];
    // The sticker now at t came from the inverse motion applied to t.
    const inLayer = layer === null || s.p[axis] === layer;
    const sp = inLayer ? quarterTurn(s.p, axis, -dir) : s.p;
    const sn = inLayer ? quarterTurn(s.n, axis, -dir) : s.n;
    perm[t] = stickerIndex.get(sp.join(',') + '|' + sn.join(','));
  }
  return perm;
}

/** Apply a sticker permutation to a facelet string: out[t] = s[perm[t]]. */
function permuteString(s, perm) {
  let out = '';
  for (let t = 0; t < 54; t++) out += s[perm[t]];
  return out;
}

// The six face turns, clockwise as seen looking at the face: a quarter turn of the
// layer about the face's own axis, against the right-hand-rule direction.
// [face, axis, layer, dir]
const FACE_TURNS = [
  [0, 1, 1, -1], // U
  [1, 0, 1, -1], // R
  [2, 2, 1, -1], // F
  [3, 1, -1, 1], // D
  [4, 0, -1, 1], // L
  [5, 2, -1, 1], // B
];
const FACE_TURN_PERM = FACE_TURNS.map(([, axis, layer, dir]) => motionPerm(axis, dir, layer));

// ---------------------------------------------------------------------------
// Cubies. Corners in the order URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB and edges
// UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR — the order the facelet format
// itself fixes. A cube is { cp, co, ep, eo }: cp[i] is the corner cubie sitting
// at corner position i, co[i] its twist, and likewise for the edges.
// ---------------------------------------------------------------------------

const CORNER_STICKERS = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_STICKERS = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_HOME = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_HOME = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const SOLVED_STRING = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

function identityCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

/** The cubie cube a facelet string names, or null when it names no legal cube. */
function parseFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let f = 0; f < 6; f++) if (s[9 * f + 4] !== FACE_NAMES[f]) return null;
  const cube = identityCube();
  const seenC = new Set();
  const seenE = new Set();
  for (let i = 0; i < 8; i++) {
    // A corner's twist counts how far its U/D-coloured sticker sits from the U/D slot.
    let ori = 0;
    while (ori < 3 && s[CORNER_STICKERS[i][ori]] !== 'U' && s[CORNER_STICKERS[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const want = s[CORNER_STICKERS[i][ori]] + s[CORNER_STICKERS[i][(ori + 1) % 3]] + s[CORNER_STICKERS[i][(ori + 2) % 3]];
    const j = CORNER_HOME.indexOf(want);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cube.cp[i] = j;
    cube.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_STICKERS[i][0]];
    const b = s[EDGE_STICKERS[i][1]];
    let j = EDGE_HOME.indexOf(a + b);
    let ori = 0;
    if (j < 0) {
      j = EDGE_HOME.indexOf(b + a);
      ori = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    cube.ep[i] = j;
    cube.eo[i] = ori;
  }
  return cube;
}

/** The facelet string of a cubie cube (the inverse of parseFacelets). */
function toFacelets(cube) {
  const out = new Array(54);
  for (let f = 0; f < 6; f++) out[9 * f + 4] = FACE_NAMES[f];
  for (let i = 0; i < 8; i++)
    for (let n = 0; n < 3; n++) out[CORNER_STICKERS[i][(n + cube.co[i]) % 3]] = CORNER_HOME[cube.cp[i]][n];
  for (let i = 0; i < 12; i++)
    for (let n = 0; n < 2; n++) out[EDGE_STICKERS[i][(n + cube.eo[i]) % 2]] = EDGE_HOME[cube.ep[i]][n];
  return out.join('');
}

/** In-place: cube := cube * m (apply m's turns after cube's). */
function multiplyInto(cube, m) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const from = m.cp[i];
    cp[i] = cube.cp[from];
    co[i] = (cube.co[from] + m.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const from = m.ep[i];
    ep[i] = cube.ep[from];
    eo[i] = (cube.eo[from] + m.eo[i]) % 2;
  }
  cube.cp = cp; cube.co = co; cube.ep = ep; cube.eo = eo;
  return cube;
}

// The six clockwise face turns as cubie cubes, read off the sticker model: turn the
// solved cube's stickers and parse where every cubie went.
const BASIC_MOVES = FACE_TURN_PERM.map((perm) => parseFacelets(permuteString(SOLVED_STRING, perm)));

// All 18 moves, numbered face * 3 + power (0 clockwise, 1 half, 2 counter-clockwise).
const MOVES = [];
for (let f = 0; f < 6; f++) {
  const once = BASIC_MOVES[f];
  const twice = multiplyInto(multiplyInto(identityCube(), once), once);
  const thrice = multiplyInto(multiplyInto(identityCube(), twice), once);
  MOVES.push(once, twice, thrice);
}

function applyMoves(cube, moves) {
  for (const m of moves) multiplyInto(cube, MOVES[m]);
  return cube;
}

function isSolved(cube) {
  for (let i = 0; i < 8; i++) if (cube.cp[i] !== i || cube.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (cube.ep[i] !== i || cube.eo[i] !== 0) return false;
  return true;
}

/** The inverse cube: the state that undoes `cube`. */
function invertCube(cube) {
  const inv = identityCube();
  for (let i = 0; i < 8; i++) {
    inv.cp[cube.cp[i]] = i;
    inv.co[cube.cp[i]] = (3 - cube.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    inv.ep[cube.ep[i]] = i;
    inv.eo[cube.ep[i]] = cube.eo[i];
  }
  return inv;
}

const moveName = (m) => FACE_NAMES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------------------
// Coordinates. The two-phase search works on small integer coordinates of the
// cubie cube, each with a move table (what every one of the 18 moves does to
// the coordinate) and, for the search heuristics, a pruning table (the exact
// distance of every coordinate value from the solved value, found by BFS).
//
//   twist     2187   corner twists
//   flip      2048   edge flips
//   frToBr    11880  where the four middle-layer edges (FR, FL, BL, BR) sit:
//                    a combination rank (495) times their order (24). Its
//                    "slice" part, coord / 24, says which positions they hold.
//   urfToDlf  20160  where the six U/D-layer corners (URF..DLF) sit, the same
//                    combination-times-order shape over the 8 corner positions
//   urToDf    20160  the six U/D-face edges (UR..DF) inside the eight U/D edge
//                    positions; only meaningful inside the phase-2 subgroup,
//                    which is the only place it is used
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const Cnk = (n, k) => (k < 0 || k > n ? 0 : FACT[n] / (FACT[k] * FACT[n - k]));

// --- twist / flip -----------------------------------------------------------

function twistOf(cube) {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + cube.co[i];
  return v;
}
function cubeFromTwist(v) {
  const cube = identityCube();
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    cube.co[i] = v % 3;
    sum += cube.co[i];
    v = (v / 3) | 0;
  }
  cube.co[7] = (3 - (sum % 3)) % 3;
  return cube;
}
function flipOf(cube) {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + cube.eo[i];
  return v;
}
function cubeFromFlip(v) {
  const cube = identityCube();
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    cube.eo[i] = v % 2;
    sum += cube.eo[i];
    v = (v / 2) | 0;
  }
  cube.eo[11] = (2 - (sum % 2)) % 2;
  return cube;
}

// --- combination-times-order coordinates ------------------------------------
// For cubies lo..hi watched among n positions of a permutation array, the
// coordinate is combRank * (k!) + orderRank, where combRank ranks the SET of
// positions the watched cubies occupy and orderRank is the Lehmer rank of the
// cubies in position order. Two scan directions are used, matching the two
// classical coordinates: from the front (urfToDlf) and from the back (frToBr).

function lehmerRank(seq, lo) {
  let rank = 0;
  const k = seq.length;
  for (let i = 0; i < k; i++) {
    let smaller = 0;
    for (let j = i + 1; j < k; j++) if (seq[j] < seq[i]) smaller++;
    rank += smaller * FACT[k - 1 - i];
  }
  return rank;
}
function lehmerUnrank(rank, lo, k) {
  const pool = [];
  for (let i = 0; i < k; i++) pool.push(lo + i);
  const seq = [];
  for (let i = 0; i < k; i++) {
    const f = FACT[k - 1 - i];
    const pick = (rank / f) | 0;
    rank -= pick * f;
    seq.push(pool.splice(pick, 1)[0]);
  }
  return seq;
}

/** Front-scanned coordinate (urfToDlf over the corners). perm: position -> cubie. */
function combFrontOf(perm, lo, hi, n) {
  const k = hi - lo + 1;
  let a = 0;
  let x = 0;
  const seq = [];
  for (let j = 0; j < n; j++) {
    const c = perm[j];
    if (c >= lo && c <= hi) {
      a += Cnk(j, x + 1);
      seq.push(c);
      x++;
    }
  }
  return a * FACT[k] + lehmerRank(seq, lo);
}
function combFrontCube(coord, lo, hi, n, corners) {
  const k = hi - lo + 1;
  const a0 = (coord / FACT[k]) | 0;
  const seq = lehmerUnrank(coord % FACT[k], lo, k);
  // Unrank the position set: pos[t] is the position of the t-th watched cubie.
  let a = a0;
  const pos = new Array(k);
  for (let t = k - 1; t >= 0; t--) {
    let p = t;
    while (Cnk(p + 1, t + 1) <= a) p++;
    pos[t] = p;
    a -= Cnk(p, t + 1);
  }
  const cube = identityCube();
  const perm = corners ? cube.cp : cube.ep;
  const used = new Set(pos);
  let next = 0;
  for (let j = 0; j < n; j++) {
    if (used.has(j)) continue;
    while (next >= lo && next <= hi) next++;
    perm[j] = next++;
  }
  for (let t = 0; t < k; t++) perm[pos[t]] = seq[t];
  return cube;
}

/** Back-scanned coordinate (frToBr over the edges). */
function combBackOf(perm, lo, hi, n) {
  const k = hi - lo + 1;
  let a = 0;
  let x = 0;
  const seq = new Array(k);
  for (let j = n - 1; j >= 0; j--) {
    const c = perm[j];
    if (c >= lo && c <= hi) {
      a += Cnk(n - 1 - j, x + 1);
      seq[k - 1 - x] = c;
      x++;
    }
  }
  return a * FACT[k] + lehmerRank(seq, lo);
}
function combBackCube(coord, lo, hi, n, corners) {
  const k = hi - lo + 1;
  const a0 = (coord / FACT[k]) | 0;
  const seq = lehmerUnrank(coord % FACT[k], lo, k);
  // Positions from the right: the x-th watched cubie met scanning down from
  // position n-1 sits at distance q[x] from the right edge.
  let a = a0;
  const q = new Array(k);
  for (let x = k - 1; x >= 0; x--) {
    let d = x;
    while (Cnk(d + 1, x + 1) <= a) d++;
    q[x] = d;
    a -= Cnk(d, x + 1);
  }
  const pos = q.map((d, x) => n - 1 - d).sort((u, v) => u - v);
  // seq is in ascending position order; q[x] belongs to the x-th from the right,
  // which is seq[k - 1 - x]'s slot — but seq was built in ascending order, and
  // pos ascending pairs with seq ascending directly.
  const cube = identityCube();
  const perm = corners ? cube.cp : cube.ep;
  const used = new Set(pos);
  let next = 0;
  for (let j = 0; j < n; j++) {
    if (used.has(j)) continue;
    while (next >= lo && next <= hi) next++;
    perm[j] = next++;
  }
  for (let t = 0; t < k; t++) perm[pos[t]] = seq[t];
  return cube;
}

const frToBrOf = (cube) => combBackOf(cube.ep, 8, 11, 12);
const cubeFromFrToBr = (v) => combBackCube(v, 8, 11, 12, false);
const urfToDlfOf = (cube) => combFrontOf(cube.cp, 0, 5, 8);
const cubeFromUrfToDlf = (v) => combFrontCube(v, 0, 5, 8, true);

// --- urToDf, defined on phase-2 positions only -------------------------------
// Within the subgroup the eight U/D edge positions hold the eight U/D edges;
// urToDf ranks where cubies 0..5 sit among those eight positions (28 ways)
// times their order (720).

function urToDfOf(cube) {
  let a = 0;
  let x = 0;
  const seq = [];
  for (let j = 0; j < 8; j++) {
    const c = cube.ep[j];
    if (c <= 5) {
      a += Cnk(j, x + 1);
      seq.push(c);
      x++;
    }
  }
  return a * 720 + lehmerRank(seq, 0);
}
function cubeFromUrToDf(coord) {
  const cube = identityCube();
  let a = (coord / 720) | 0;
  const seq = lehmerUnrank(coord % 720, 0, 6);
  const pos = new Array(6);
  for (let t = 5; t >= 0; t--) {
    let p = t;
    while (Cnk(p + 1, t + 1) <= a) p++;
    pos[t] = p;
    a -= Cnk(p, t + 1);
  }
  const used = new Set(pos);
  let next = 6;
  for (let j = 0; j < 8; j++) {
    if (used.has(j)) continue;
    cube.ep[j] = next++;
  }
  for (let t = 0; t < 6; t++) cube.ep[pos[t]] = seq[t];
  return cube;
}

function cornerParity(cube) {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) s++;
  return s % 2;
}

// --- tables -------------------------------------------------------------------

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FR_TO_BR = 11880;
const N_SLICE = 495;
const N_URF_TO_DLF = 20160;
const N_UR_TO_DF = 20160;

/** Phase 2's move set: U, U2, U', R2, F2, D, D2, D', L2, B2. */
const PHASE2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IS_PHASE2_MOVE = new Uint8Array(18);
for (const m of PHASE2_MOVES) IS_PHASE2_MOVE[m] = 1;

/**
 * Moves worth trying after a move of face `last` (6 = none yet): never the same
 * face twice in a row, and of an opposite pair only in the order U before D,
 * R before L, F before B — every shortest solution has a form obeying this.
 */
function nextMoves(moves) {
  const table = [];
  for (let last = 0; last <= 6; last++) {
    const out = [];
    for (const m of moves) {
      const f = (m / 3) | 0;
      if (last === 6 || (f !== last && f !== last - 3)) out.push(m);
    }
    table.push(Int8Array.from(out));
  }
  return table;
}
const NEXT1 = nextMoves(Array.from({ length: 18 }, (_, m) => m));
const NEXT2 = nextMoves(PHASE2_MOVES);

function buildMoveTable(size, toCube, coordOf) {
  const table = new Int32Array(size * 18);
  for (let i = 0; i < size; i++) {
    for (let m = 0; m < 18; m++) {
      const cube = toCube(i);
      multiplyInto(cube, MOVES[m]);
      table[i * 18 + m] = coordOf(cube);
    }
  }
  return table;
}

/** Exact distances from the solved coordinate, by breadth-first search. */
function buildPruning(size, step) {
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    for (let m = 0; m < 18; m++) {
      const nxt = step(cur, m);
      if (nxt >= 0 && dist[nxt] === 255) {
        dist[nxt] = d;
        queue[tail++] = nxt;
      }
    }
  }
  return dist;
}

let MT = null; // move tables
let PT = null; // pruning tables

function initTables() {
  if (MT) return;
  const twist = buildMoveTable(N_TWIST, cubeFromTwist, twistOf);
  const flip = buildMoveTable(N_FLIP, cubeFromFlip, flipOf);
  const frToBr = buildMoveTable(N_FR_TO_BR, cubeFromFrToBr, frToBrOf);
  const urfToDlf = buildMoveTable(N_URF_TO_DLF, cubeFromUrfToDlf, urfToDlfOf);
  const urToDf = buildMoveTable(N_UR_TO_DF, cubeFromUrToDf, urToDfOf);
  MT = { twist, flip, frToBr, urfToDlf, urToDf };

  const sliceOf = (frToBrCoord) => (frToBrCoord / 24) | 0;
  const pruneFlipSlice = buildPruning(N_FLIP * N_SLICE, (i, m) => {
    const fl = (i / N_SLICE) | 0;
    const sl = i % N_SLICE;
    return flip[fl * 18 + m] * N_SLICE + sliceOf(frToBr[sl * 24 * 18 + m]);
  });
  const pruneTwistSlice = buildPruning(N_TWIST * N_SLICE, (i, m) => {
    const tw = (i / N_SLICE) | 0;
    const sl = i % N_SLICE;
    return twist[tw * 18 + m] * N_SLICE + sliceOf(frToBr[sl * 24 * 18 + m]);
  });
  // Phase-2 pruning: BFS over the phase-2 moves only, from the solved state.
  const step2 = (table) => (i, m) => {
    if (!IS_PHASE2_MOVE[m]) return -1;
    const parity = i % 2;
    const rest = (i / 2) | 0;
    const fr = rest % 24;
    const coord = (rest / 24) | 0;
    const flipParity = m % 3 === 1 ? 0 : 1; // every quarter turn is an odd corner permutation
    return (table[coord * 18 + m] * 24 + frToBr[fr * 18 + m]) * 2 + (parity ^ flipParity);
  };
  const pruneCorners2 = buildPruning(N_URF_TO_DLF * 24 * 2, step2(urfToDlf));
  const pruneEdges2 = buildPruning(N_UR_TO_DF * 24 * 2, step2(urToDf));
  PT = { pruneFlipSlice, pruneTwistSlice, pruneCorners2, pruneEdges2 };
}

const dist1 = (flip, twist, slice) =>
  Math.max(PT.pruneFlipSlice[flip * N_SLICE + slice], PT.pruneTwistSlice[twist * N_SLICE + slice]);
const dist2 = (urToDf, urfToDlf, frToBr, parity) =>
  Math.max(
    PT.pruneCorners2[(urfToDlf * 24 + frToBr) * 2 + parity],
    PT.pruneEdges2[(urToDf * 24 + frToBr) * 2 + parity],
  );

// ---------------------------------------------------------------------------
// Search. Iterative-deepening A* over the two phases, sharing one path buffer
// and one node counter. A search is bounded either by a node cap or by
// "first solution wins"; both bounds are pure functions of the input cube, so
// repeated runs produce identical output.
// ---------------------------------------------------------------------------

const pathBuf = new Int8Array(48);
let bestBuf = null; // Int8Array copy of the best solution's moves
let bestLen = 0;
let nodeCount = 0;
let nodeCap = 0;
let stopped = false;
let stopAtFirst = false;

function recordSolution(length) {
  bestLen = length;
  bestBuf = Int8Array.from(pathBuf.subarray(0, length));
  if (stopAtFirst) stopped = true;
}

/** Try to finish the current phase-1 prefix (length d1) inside phase 2. */
function completePhase2(d1, base) {
  const frToBr = frToBrOf(base);
  const urfToDlf = urfToDlfOf(base);
  const urToDf = urToDfOf(base);
  const parity = cornerParity(base);
  const d2min = dist2(urToDf, urfToDlf, frToBr, parity);
  for (let d2 = d2min; d1 + d2 < bestLen && !stopped; d2++) {
    if (phase2(d1, d2, urToDf, urfToDlf, frToBr, parity, 6)) {
      recordSolution(d1 + d2);
      return;
    }
  }
}

function phase2(depth, togo, urToDf, urfToDlf, frToBr, parity, lastFace) {
  if (++nodeCount > nodeCap) {
    stopped = true;
    return false;
  }
  if (togo === 0) return dist2(urToDf, urfToDlf, frToBr, parity) === 0;
  if (dist2(urToDf, urfToDlf, frToBr, parity) > togo) return false;
  for (const m of NEXT2[lastFace]) {
    pathBuf[depth] = m;
    const solved = phase2(
      depth + 1,
      togo - 1,
      MT.urToDf[urToDf * 18 + m],
      MT.urfToDlf[urfToDlf * 18 + m],
      MT.frToBr[frToBr * 18 + m],
      parity ^ (m % 3 === 1 ? 0 : 1),
      (m / 3) | 0,
    );
    if (solved) return true;
    if (stopped) return false;
  }
  return false;
}

function phase1(depth, togo, flip, twist, slice, lastFace, base) {
  if (++nodeCount > nodeCap) {
    stopped = true;
    return;
  }
  if (dist1(flip, twist, slice) > togo) return;
  if (togo === 0) {
    // In the subgroup. The two-phase split is only canonical when the phase-1
    // part does not end with a phase-2 move (that move would belong to phase 2).
    if (depth === 0 || !IS_PHASE2_MOVE[pathBuf[depth - 1]]) {
      const reached = identityCube();
      reached.cp = base.cp.slice();
      reached.co = base.co.slice();
      reached.ep = base.ep.slice();
      reached.eo = base.eo.slice();
      for (let i = 0; i < depth; i++) multiplyInto(reached, MOVES[pathBuf[i]]);
      completePhase2(depth, reached);
    }
    return;
  }
  for (const m of NEXT1[lastFace]) {
    pathBuf[depth] = m;
    phase1(
      depth + 1,
      togo - 1,
      MT.flip[flip * 18 + m],
      MT.twist[twist * 18 + m],
      (MT.frToBr[slice * 24 * 18 + m] / 24) | 0,
      (m / 3) | 0,
      base,
    );
    if (stopped) return;
  }
}

/**
 * Solve one cubie cube by two-phase search, accepting only solutions shorter
 * than `limit`. With `first` set, the search stops at its first solution;
 * otherwise it keeps the shortest solution the node cap affords.
 */
function solveView(cube, limit, cap, first) {
  bestBuf = null;
  bestLen = limit;
  nodeCount = 0;
  nodeCap = cap;
  stopped = false;
  stopAtFirst = first;
  const flip = flipOf(cube);
  const twist = twistOf(cube);
  const slice = (frToBrOf(cube) / 24) | 0;
  for (let d1 = 0; d1 < bestLen && !stopped; d1++) {
    phase1(0, d1, flip, twist, slice, 6, cube);
  }
  return bestBuf ? Array.from(bestBuf) : null;
}

// ---------------------------------------------------------------------------
// Views. A whole-cube rotation conjugates a cube: solve the rotated cube and
// the solution, carried back through the rotation, solves the original. The
// three rotations used here put the U/D, F/B and L/R axis vertical in turn.
// Solving the inverse cube is the other classical view: invert the solution of
// the inverse and it solves the original.
// ---------------------------------------------------------------------------

const ROTATIONS = [
  { perm: null, rho: [0, 1, 2, 3, 4, 5] }, // identity
  { perm: motionPerm(0, -1, null), rho: null }, // tip forward: F axis vertical
  { perm: motionPerm(2, 1, null), rho: null }, // tip sideways: R axis vertical
];
for (const rot of ROTATIONS) {
  if (!rot.perm) continue;
  // rho[g] = the face that g's centre sticker moves to under the rotation.
  const rho = new Array(6);
  for (let f = 0; f < 6; f++) rho[(rot.perm[f * 9 + 4] / 9) | 0] = f;
  rot.rho = rho;
}

function conjugateString(s, rot) {
  if (!rot.perm) return s;
  let out = '';
  for (let t = 0; t < 54; t++) out += FACE_NAMES[rot.rho[FACE_NAMES.indexOf(s[rot.perm[t]])]];
  return out;
}

function invertSolution(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(((m / 3) | 0) * 3 + [2, 1, 0][m % 3]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Squeeze: adjacent same-face moves merge, and an opposite-face move sitting
// between two moves of one face commutes past one of them, which often exposes
// another merge. The result is verified against the original cube before use.
// ---------------------------------------------------------------------------

const faceOf = (m) => (m / 3) | 0;
const quartersOf = (m) => (m % 3) + 1;

function squeeze(moves) {
  const ms = moves.slice();
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i + 1 < ms.length; i++) {
      if (faceOf(ms[i]) === faceOf(ms[i + 1])) {
        const q = (quartersOf(ms[i]) + quartersOf(ms[i + 1])) % 4;
        if (q === 0) ms.splice(i, 2);
        else ms.splice(i, 2, faceOf(ms[i]) * 3 + (q - 1));
        changed = true;
        break;
      }
      if (
        i + 2 < ms.length &&
        Math.abs(faceOf(ms[i]) - faceOf(ms[i + 1])) === 3 &&
        faceOf(ms[i]) === faceOf(ms[i + 2])
      ) {
        const t = ms[i + 1];
        ms[i + 1] = ms[i + 2];
        ms[i + 2] = t;
        changed = true;
        break;
      }
    }
  }
  return ms;
}

// Search budgets, in nodes. Stage A guarantees a solution; stage B polishes it
// from six views. The caps are work budgets, not time budgets.
const STAGE_A_CAP = 4_000_000;
const STAGE_B_CAP = 3_000_000;

/** Solve one facelet string; returns a move list (possibly empty). */
function solveCube(facelets) {
  const original = parseFacelets(facelets);
  if (!original) return [];
  const first = solveView(original, 23, STAGE_A_CAP, true);
  let best = first;
  if (!best) best = solveView(original, 25, Infinity, true);
  if (!best) best = solveView(original, 27, Infinity, true);
  if (!best) return [];
  for (const rot of ROTATIONS) {
    for (const inv of [false, true]) {
      if (!rot.perm && !inv) {
        // The identity view again, this time hunting for shorter solutions.
        const sol = solveView(original, best.length, STAGE_B_CAP, false);
        if (sol && sol.length < best.length) best = sol;
        continue;
      }
      const view = parseFacelets(conjugateString(facelets, rot));
      if (!view) continue;
      const target = inv ? invertCube(view) : view;
      let sol = solveView(target, best.length, STAGE_B_CAP, false);
      if (!sol) continue;
      if (inv) sol = invertSolution(sol);
      if (rot.perm) {
        // rho maps original faces to view faces; a view move on face f turns
        // the layer whose centre came from face backFace[f].
        const backFace = new Array(6);
        for (let g = 0; g < 6; g++) backFace[rot.rho[g]] = g;
        sol = sol.map((m) => backFace[faceOf(m)] * 3 + (m % 3));
      }
      if (sol.length < best.length) best = sol;
    }
  }
  const squeezed = squeeze(best);
  if (squeezed.length < best.length) {
    const check = identityCube();
    check.cp = original.cp.slice();
    check.co = original.co.slice();
    check.ep = original.ep.slice();
    check.eo = original.eo.slice();
    applyMoves(check, squeezed);
    if (isSolved(check)) best = squeezed;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Driver: every instance directory under the input dir gets a solution.txt.
// ---------------------------------------------------------------------------

function main() {
  initTables();
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  for (const id of ids) {
    const raw = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8');
    const facelets = raw.replace(/[^URFDLB]/g, '');
    const moves = solveCube(facelets);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}

main();
