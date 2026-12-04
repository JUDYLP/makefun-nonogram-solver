// Nonogram solver: exact line deduction (forward/backward placement DP per row and column)
// propagated to a fixed point, then depth-first search over the cells propagation leaves open.
// Deterministic by construction: fixed instance order, fixed branching order, a work budget
// counted in search nodes, and no clock reads anywhere.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

/** puzzle.txt: "<width> <height>", then height row clues, then width column clues; "0" is an empty clue. */
function readPuzzle(text: string) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

/**
 * Deduce every forced cell of one line. cells holds UNKNOWN/EMPTY/FILLED and is updated in place.
 * Returns the number of cells changed, or -1 when the line admits no placement (contradiction).
 *
 * Method: pre[j][i] says blocks 0..j-1 fit inside cells[0..i-1]; can[j][i] says blocks j..k-1 fit
 * inside cells[i..n-1] given cell i-1 is empty or i is 0. A cell can be filled iff some block of
 * some globally consistent placement covers it, and empty iff some placement leaves it bare.
 */
function deduceLine(cells: Int8Array, clue: number[]): number {
  const n = cells.length;
  const k = clue.length;
  if (k === 0) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return -1;
      if (cells[i] === UNKNOWN) {
        cells[i] = EMPTY;
        changed++;
      }
    }
    return changed;
  }
  // Prefix counts of known EMPTY cells, for O(1) "no empty cell inside [s, s+len)" tests.
  const prefEmpty = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) prefEmpty[i + 1] = prefEmpty[i]! + (cells[i] === EMPTY ? 1 : 0);
  const blockFits = (s: number, len: number) =>
    s + len <= n && prefEmpty[s + len]! - prefEmpty[s]! === 0;

  const W = n + 1;
  const pre = new Uint8Array((k + 1) * W);
  const can = new Uint8Array((k + 1) * W);
  pre[0] = 1;
  for (let i = 1; i <= n; i++) pre[i] = cells[i - 1] !== FILLED && pre[i - 1] ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i >= 1 && cells[i - 1] !== FILLED && pre[j * W + i - 1]) v = 1;
      const s = i - len;
      if (s >= 0 && blockFits(s, len)) {
        if (s === 0 ? j === 1 : cells[s - 1] !== FILLED && pre[(j - 1) * W + s - 1]) v = 1;
      }
      pre[j * W + i] = v;
    }
  }
  can[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) can[k * W + i] = cells[i] !== FILLED && can[k * W + i + 1] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && cells[i] !== FILLED && can[j * W + i + 1]) v = 1;
      if (blockFits(i, len)) {
        const e = i + len;
        if (e === n ? j + 1 === k : cells[e] !== FILLED && can[(j + 1) * W + e + 1]) v = 1;
      }
      can[j * W + i] = v;
    }
  }
  if (!can[0]) return -1;

  // canFill[i]: some consistent placement covers cell i with a block.
  const canFill = new Uint8Array(n);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (!blockFits(s, len)) continue;
      const prefixOk = s === 0 ? j === 0 : cells[s - 1] !== FILLED && pre[j * W + s - 1];
      if (!prefixOk) continue;
      const e = s + len;
      const suffixOk = e === n ? j + 1 === k : cells[e] !== FILLED && can[(j + 1) * W + e + 1];
      if (!suffixOk) continue;
      for (let i = s; i < e; i++) canFill[i] = 1;
    }
  }
  let changed = 0;
  for (let i = 0; i < n; i++) {
    // canEmpty[i]: some split of the clue at cell i leaves it bare.
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (pre[j * W + i] && can[j * W + i + 1]) {
        canEmpty = 1;
        break;
      }
    }
    if (cells[i] === FILLED && !canFill[i]) return -1;
    if (cells[i] === EMPTY && !canEmpty) return -1;
    if (cells[i] === UNKNOWN) {
      if (!canFill[i] && !canEmpty) return -1;
      if (!canFill[i]) {
        cells[i] = EMPTY;
        changed++;
      } else if (!canEmpty) {
        cells[i] = FILLED;
        changed++;
      }
    }
  }
  return changed;
}

type Puzzle = ReturnType<typeof readPuzzle>;

/**
 * Propagate line deductions to a fixed point. Lines are numbered 0..height-1 (rows) and
 * height..height+width-1 (columns); a cell change dirties its row and its column.
 * seed lists the lines to start from (the rest are already at their fixed point, as in a
 * search child whose parent was fully propagated); without it every line starts dirty.
 * Returns false on contradiction. Mutates grid.
 */
function propagate(p: Puzzle, grid: Int8Array, seed?: number[]): boolean {
  const { width, height, rows, cols } = p;
  const lineCount = height + width;
  const dirty = new Uint8Array(lineCount);
  if (seed) for (const li of seed) dirty[li] = 1;
  else dirty.fill(1);
  const line = new Int8Array(Math.max(width, height));
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let li = 0; li < lineCount; li++) {
      if (!dirty[li]) continue;
      dirty[li] = 0;
      const isRow = li < height;
      const len = isRow ? width : height;
      const clue = isRow ? rows[li]! : cols[li - height]!;
      const fixed = isRow ? li : li - height; // the row's y, or the column's x
      for (let t = 0; t < len; t++) line[t] = grid[isRow ? li * width + t : t * width + fixed]!;
      const changed = deduceLine(line.subarray(0, len), clue);
      if (changed < 0) return false;
      if (changed > 0) {
        anyDirty = true;
        for (let t = 0; t < len; t++) {
          const idx = isRow ? li * width + t : t * width + fixed;
          if (grid[idx] !== line[t]) {
            grid[idx] = line[t]!;
            dirty[isRow ? height + t : t] = 1; // the crossing column (for a row) or row (for a column)
          }
        }
      }
    }
  }
  return true;
}

/**
 * Solve one puzzle with a portfolio of three phases, each bounded by a work budget counted
 * in nodes or probes (never by the clock, so both executions of a set agree byte for byte):
 *   1. a quick depth-first search over propagation (catches loosely coupled puzzles);
 *   2. probing rounds: tentatively set each open cell both ways and propagate — a value that
 *      contradicts is refuted, so the opposite value is fixed (catches tightly coupled ones);
 *   3. a deeper search over whatever the probing left open.
 * If every phase exhausts its budget, the propagated partial grid is the answer: well-formed,
 * with open cells written empty.
 */
function solve(p: Puzzle): Int8Array {
  const { width, height } = p;
  const cells = width * height;
  const big = cells > 2500;
  const quickCap = big ? 1000 : 3000;
  const probeCap = big ? 10000 : 30000;
  const deepCap = big ? 1500 : 20000;

  const root = new Int8Array(cells).fill(UNKNOWN);
  if (!propagate(p, root)) return root;

  let nodes = 0;
  let nodeCap = quickCap;

  function dfs(grid: Int8Array, seed?: number[]): Int8Array | null {
    if (!propagate(p, grid, seed)) return null;
    // Branch on an unknown cell of the most constrained line (fewest unknowns in its row or column).
    const rowOpen = new Int32Array(height).fill(0);
    const colOpen = new Int32Array(width).fill(0);
    let open = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (grid[y * width + x] === UNKNOWN) {
          rowOpen[y]!++;
          colOpen[x]!++;
          open++;
        }
      }
    }
    if (open === 0) return grid;
    let cell = -1;
    let best = Infinity;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (grid[idx] !== UNKNOWN) continue;
        const score = Math.min(rowOpen[y]!, colOpen[x]!);
        if (score < best) {
          best = score;
          cell = idx;
        }
      }
    }
    const cx = cell % width;
    const cy = (cell - cx) / width;
    for (const v of [FILLED, EMPTY]) {
      if (++nodes > nodeCap) return null;
      const next = Int8Array.from(grid);
      next[cell] = v;
      const solved = dfs(next, [cy, height + cx]);
      if (solved) return solved;
    }
    return null;
  }

  // Phase 1: quick search on a copy (the root stays clean for probing).
  const quick = dfs(Int8Array.from(root));
  if (quick) return quick;

  // Phase 2: probing rounds on the root itself.
  let probes = 0;
  for (let round = 0; round < 64; round++) {
    let open = 0;
    for (let i = 0; i < cells; i++) if (root[i] === UNKNOWN) open++;
    if (open === 0) return root;
    let fixed = 0;
    let capped = false;
    for (let cell = 0; cell < cells; cell++) {
      if (root[cell] !== UNKNOWN) continue;
      const cx = cell % width;
      const cy = (cell - cx) / width;
      for (const v of [FILLED, EMPTY]) {
        if (++probes > probeCap) {
          capped = true;
          break;
        }
        const trial = Int8Array.from(root);
        trial[cell] = v;
        if (!propagate(p, trial, [cy, height + cx])) {
          root[cell] = v === FILLED ? EMPTY : FILLED;
          if (!propagate(p, root, [cy, height + cx])) return root;
          fixed++;
          break;
        }
      }
      if (capped) break;
    }
    if (fixed === 0 || capped) break;
  }
  {
    let open = 0;
    for (let i = 0; i < cells; i++) if (root[i] === UNKNOWN) open++;
    if (open === 0) return root;
  }

  // Phase 3: deeper search over the probed residue.
  nodes = 0;
  nodeCap = deepCap;
  const deep = dfs(Int8Array.from(root));
  if (deep) return deep;
  return root;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solve(p);
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
