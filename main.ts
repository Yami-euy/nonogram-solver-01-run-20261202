// Nonogram solver for nonogram-solver-01-run-20261202, written fresh in this session.
//
// How it works, in three layers:
//   1. Exact line deduction. For one row or column, a forward pass and a
//      backward pass over the clue's blocks mark every placement that can
//      still fit; a cell is forced when every surviving placement agrees
//      on it. Deduction runs over dirty lines only until nothing moves.
//   2. Probing. When deduction stalls, every unknown cell is tried both
//      ways on a scratch copy. A value that dead-ends is discarded, and
//      any cell both trials settle the same way is kept.
//   3. Depth-first search. Branch on the line with the fewest open cells,
//      walking its consistent placements one by one (a single cell when a
//      line has too many placements to list). Order is fixed throughout,
//      so the program is fully deterministic.
//
// Every limit is counted in work (line deductions and search nodes), never
// in wall-clock time, so two runs write byte-identical files. Node 22,
// standard library only, no network, no randomness, no clock reads.
//
// Output rules honoured here: only per-puzzle subdirectories are created
// below MAKEFUN_OUTPUT_DIR; the output directory itself is never removed,
// moved, renamed or chmod-ed. Paths are used exactly as given, because the
// grader runs with cwd / rather than the repository directory.

import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states inside a working grid.
const OPEN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input.
// ---------------------------------------------------------------------------

interface PuzzleSpec {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function readPuzzle(text: string): PuzzleSpec {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const parseClue = (line: string): number[] =>
    line.trim() === '0' ? [] : line.trim().split(/\s+/).map(Number);
  return {
    width: width!,
    height: height!,
    rowClues: lines.slice(1, 1 + height!).map(parseClue),
    colClues: lines.slice(1 + height!, 1 + height! + width!).map(parseClue),
  };
}

// Block lengths of one line of cells, in order.
function runsOf(cells: Int8Array): number[] {
  const runs: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      runs.push(run);
      run = 0;
    }
  }
  if (run > 0) runs.push(run);
  return runs;
}

function cluesEqual(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

// True when the whole grid satisfies every row and column clue.
function gridSatisfies(spec: PuzzleSpec, grid: Int8Array): boolean {
  const { width: w, height: h } = spec;
  const line = new Int8Array(Math.max(w, h));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) line[x] = grid[y * w + x]!;
    if (!cluesEqual(runsOf(line.subarray(0, w)), spec.rowClues[y]!)) return false;
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) line[y] = grid[y * w + x]!;
    if (!cluesEqual(runsOf(line.subarray(0, h)), spec.colClues[x]!)) return false;
  }
  return true;
}

function countOpen(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === OPEN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Exact deduction for a single line.
// ---------------------------------------------------------------------------

// Scratch tables sized once for the longest line / most blocks in the
// puzzle, then reused for every deduction so no allocation happens inside
// the hot loop.
class LineDeducer {
  private stride: number;
  private prefixFit: Uint8Array; // prefixFit[b][i]: first b blocks fit in cells [0, i)
  private suffixFit: Uint8Array; // suffixFit[b][i]: blocks b.. fit in cells [i, L)
  private emptyBefore: Int32Array; // prefix counts of EMPTY cells
  private filledBefore: Int32Array; // prefix counts of FILLED cells
  private mayEmpty: Uint8Array;
  private fillCover: Int32Array; // difference array over filled ranges

  constructor(maxLen: number, maxBlocks: number) {
    this.stride = maxLen + 1;
    const rows = maxBlocks + 1;
    this.prefixFit = new Uint8Array(rows * this.stride);
    this.suffixFit = new Uint8Array(rows * this.stride);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.mayEmpty = new Uint8Array(maxLen);
    this.fillCover = new Int32Array(maxLen + 1);
  }

  // Fill `out` with the values this line forces (OPEN where nothing is
  // forced). Returns false when no placement fits the clue at all, or a
  // cell already fixed contradicts every placement.
  deduce(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const S = this.stride;
    const { prefixFit: pre, suffixFit: suf, emptyBefore, filledBefore, mayEmpty, fillCover } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const hasNoEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    const hasNoFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

    // Forward table: how many blocks fit in a prefix of the line.
    for (let i = 0; i <= L; i++) pre[i] = hasNoFilled(0, i) ? 1 : 0;
    for (let b = 1; b <= k; b++) {
      const len = clue[b - 1]!;
      const base = b * S;
      const prev = (b - 1) * S;
      pre[base] = 0;
      for (let i = 1; i <= L; i++) {
        let fits = pre[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!fits) {
          const s = i - len;
          if (s >= 0 && hasNoEmpty(s, i)) {
            fits =
              b === 1
                ? pre[s] === 1
                : s >= 1 && line[s - 1] !== FILLED && pre[prev + s - 1] === 1;
          }
        }
        pre[base + i] = fits ? 1 : 0;
      }
    }
    if (pre[k * S + L] !== 1) return false;

    // Backward table: how many blocks fit in a suffix of the line.
    for (let i = 0; i <= L; i++) suf[k * S + i] = hasNoFilled(i, L) ? 1 : 0;
    for (let b = k - 1; b >= 0; b--) {
      const len = clue[b]!;
      const base = b * S;
      const next = (b + 1) * S;
      suf[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let fits = line[i] !== FILLED && suf[base + i + 1] === 1;
        if (!fits) {
          const e = i + len;
          if (e <= L && hasNoEmpty(i, e)) {
            fits =
              b === k - 1
                ? suf[k * S + e] === 1
                : e < L && line[e] !== FILLED && suf[next + e + 1] === 1;
          }
        }
        suf[base + i] = fits ? 1 : 0;
      }
    }

    // A cell can stay empty when some split of the blocks leaves it out.
    for (let c = 0; c < L; c++) {
      let ok = 0;
      for (let b = 0; b <= k; b++) {
        if (pre[b * S + c] === 1 && suf[b * S + c + 1] === 1) {
          ok = 1;
          break;
        }
      }
      mayEmpty[c] = ok;
    }
    // A cell can be filled when some block can cover it: mark every such
    // block span in a difference array and sweep it once.
    for (let c = 0; c <= L; c++) fillCover[c] = 0;
    for (let b = 0; b < k; b++) {
      const len = clue[b]!;
      const preBase = b * S;
      const sufBase = (b + 1) * S;
      for (let s = 0; s + len <= L; s++) {
        if (!hasNoEmpty(s, s + len)) continue;
        const leftOk =
          b === 0
            ? pre[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && pre[preBase + s - 1] === 1;
        if (!leftOk) continue;
        const e = s + len;
        const rightOk =
          b === k - 1
            ? suf[k * S + e] === 1
            : e < L && line[e] !== FILLED && suf[sufBase + e + 1] === 1;
        if (!rightOk) continue;
        fillCover[s]!++;
        fillCover[e]!--;
      }
    }
    let covering = 0;
    for (let c = 0; c < L; c++) {
      covering += fillCover[c]!;
      const fillable = covering > 0;
      const emptiable = mayEmpty[c] === 1;
      const current = line[c]!;
      if (current === FILLED) {
        if (!fillable) return false;
        out[c] = FILLED;
      } else if (current === EMPTY) {
        if (!emptiable) return false;
        out[c] = EMPTY;
      } else {
        if (!fillable && !emptiable) return false;
        out[c] = fillable && emptiable ? OPEN : fillable ? FILLED : EMPTY;
      }
    }
    return true;
  }
}

// List every full placement of `clue` on `line`, stopping after `cap`.
// A placement is a complete line of FILLED/EMPTY values.
function listPlacements(
  line: Int8Array,
  clue: number[],
  cap: number,
): { found: Int8Array[]; capped: boolean } {
  const L = line.length;
  const k = clue.length;
  const found: Int8Array[] = [];
  const current = new Int8Array(L).fill(EMPTY);
  let capped = false;
  const filledInside = (a: number, b: number): boolean => {
    for (let i = a; i < b; i++) if (line[i] === FILLED) return true;
    return false;
  };
  const walk = (block: number, from: number): void => {
    if (capped) return;
    if (block === k) {
      if (filledInside(from, L)) return;
      found.push(current.slice());
      if (found.length >= cap) capped = true;
      return;
    }
    const len = clue[block]!;
    for (let s = from; s + len <= L; s++) {
      if (capped) return;
      if (filledInside(from, s)) break;
      if (block > 0 && line[s - 1] === FILLED) continue;
      let blocked = false;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      for (let i = s; i < s + len; i++) current[i] = FILLED;
      walk(block + 1, s + len + 1);
      for (let i = s; i < s + len; i++) current[i] = EMPTY;
      if (capped) return;
    }
  };
  walk(0, 0);
  return { found, capped };
}

// ---------------------------------------------------------------------------
// Solver for one puzzle.
// ---------------------------------------------------------------------------

type Phase = 'solved' | 'open' | 'clash' | 'spent';

interface BranchChoice {
  isRow: boolean;
  index: number;
  options: Int8Array[] | null; // null: fall back to branching on one cell
  cell: number;
}

class PuzzleSolver {
  private spec: PuzzleSpec;
  private deducer: LineDeducer;
  private rowLine: Int8Array;
  private rowOut: Int8Array;
  private colLine: Int8Array;
  private colOut: Int8Array;
  private work = 0;
  private limit: number;
  private nodes = 0;
  private best: Int8Array | null = null;
  private bestGap = Infinity;
  private found: Int8Array | null = null;

  constructor(spec: PuzzleSpec, limit: number) {
    this.spec = spec;
    const longest = Math.max(spec.width, spec.height);
    let mostBlocks = 0;
    for (const c of [...spec.rowClues, ...spec.colClues]) mostBlocks = Math.max(mostBlocks, c.length);
    this.deducer = new LineDeducer(longest, Math.max(mostBlocks, 1));
    this.rowLine = new Int8Array(spec.width);
    this.rowOut = new Int8Array(spec.width);
    this.colLine = new Int8Array(spec.height);
    this.colOut = new Int8Array(spec.height);
    this.limit = limit;
  }

  // Deduce one row; returns -1 on contradiction, else the number of cells
  // it settled. `trail` collects the cells it changed (when given).
  private deduceRow(
    grid: Int8Array,
    y: number,
    dirtyCols: Uint8Array,
    trail: number[] | null,
  ): number {
    const { width: w } = this.spec;
    let open = 0;
    for (let x = 0; x < w; x++) {
      this.rowLine[x] = grid[y * w + x]!;
      if (this.rowLine[x] === OPEN) open++;
    }
    if (open === 0) return 0;
    if (++this.work > this.limit) return 0;
    if (!this.deducer.deduce(this.rowLine, this.spec.rowClues[y]!, this.rowOut)) return -1;
    let changed = 0;
    for (let x = 0; x < w; x++) {
      if (this.rowOut[x] !== this.rowLine[x]) {
        grid[y * w + x] = this.rowOut[x]!;
        dirtyCols[x] = 1;
        changed++;
        if (trail) trail.push(y * w + x);
      }
    }
    return changed;
  }

  private deduceCol(
    grid: Int8Array,
    x: number,
    dirtyRows: Uint8Array,
    trail: number[] | null,
  ): number {
    const { width: w, height: h } = this.spec;
    let open = 0;
    for (let y = 0; y < h; y++) {
      this.colLine[y] = grid[y * w + x]!;
      if (this.colLine[y] === OPEN) open++;
    }
    if (open === 0) return 0;
    if (++this.work > this.limit) return 0;
    if (!this.deducer.deduce(this.colLine, this.spec.colClues[x]!, this.colOut)) return -1;
    let changed = 0;
    for (let y = 0; y < h; y++) {
      if (this.colOut[y] !== this.colLine[y]) {
        grid[y * w + x] = this.colOut[y]!;
        dirtyRows[y] = 1;
        changed++;
        if (trail) trail.push(y * w + x);
      }
    }
    return changed;
  }

  // Run deduction over the dirty lines until a fixed point. The grid must
  // already be settled outside the dirty lines. `trail` collects every
  // cell settled during the run (when given).
  private settle(
    grid: Int8Array,
    dirtyRows: Uint8Array,
    dirtyCols: Uint8Array,
    trail: number[] | null = null,
  ): Phase {
    const { width: w, height: h } = this.spec;
    for (;;) {
      let moved = 0;
      for (let y = 0; y < h; y++) {
        if (!dirtyRows[y]) continue;
        dirtyRows[y] = 0;
        if (this.work >= this.limit) return 'spent';
        const c = this.deduceRow(grid, y, dirtyCols, trail);
        if (c < 0) return 'clash';
        moved += c;
      }
      for (let x = 0; x < w; x++) {
        if (!dirtyCols[x]) continue;
        dirtyCols[x] = 0;
        if (this.work >= this.limit) return 'spent';
        const c = this.deduceCol(grid, x, dirtyRows, trail);
        if (c < 0) return 'clash';
        moved += c;
      }
      if (moved === 0) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === OPEN) return 'open';
    return gridSatisfies(this.spec, grid) ? 'solved' : 'clash';
  }

  private freshDirty(): { rows: Uint8Array; cols: Uint8Array } {
    return {
      rows: new Uint8Array(this.spec.height).fill(1),
      cols: new Uint8Array(this.spec.width).fill(1),
    };
  }

  // One trial: copy `grid`, set `cell` to `value`, settle from just that
  // cell's row and column. A spent budget reads as 'open' (unproven).
  private tryValue(
    grid: Int8Array,
    cell: number,
    value: number,
  ): { copy: Int8Array; phase: Phase; trail: number[] } {
    const { width: w, height: h } = this.spec;
    const copy = grid.slice();
    copy[cell] = value;
    const dirtyRows = new Uint8Array(h);
    const dirtyCols = new Uint8Array(w);
    dirtyRows[(cell / w) | 0] = 1;
    dirtyCols[cell % w] = 1;
    const trail: number[] = [];
    const phase = this.settle(copy, dirtyRows, dirtyCols, trail);
    return { copy, phase: phase === 'spent' ? 'open' : phase, trail };
  }

  // Probe every open cell both ways, in place. A value that clashes is
  // ruled out; cells both trials settle identically are kept. Repeats
  // while a pass still moves something.
  private probeAll(grid: Int8Array): Phase {
    const { width: w, height: h } = this.spec;
    for (let pass = 0; pass < 100; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== OPEN) continue;
        if (this.work >= this.limit) return 'spent';
        const filled = this.tryValue(grid, cell, FILLED);
        if (filled.phase === 'solved') {
          grid.set(filled.copy);
          return 'solved';
        }
        const emptied = this.tryValue(grid, cell, EMPTY);
        if (emptied.phase === 'solved') {
          grid.set(emptied.copy);
          return 'solved';
        }
        if (filled.phase === 'clash' && emptied.phase === 'clash') return 'clash';
        if (filled.phase === 'clash') {
          grid.set(emptied.copy);
          moved = true;
        } else if (emptied.phase === 'clash') {
          grid.set(filled.copy);
          moved = true;
        } else if (filled.trail.length > 0 && emptied.trail.length > 0) {
          // Cells both trials settled the same way are forced. Only cells
          // the filled trial changed can qualify, so scan that short list.
          const rows = new Uint8Array(h);
          const cols = new Uint8Array(w);
          let changed = 0;
          for (const i of filled.trail) {
            if (grid[i] === OPEN && filled.copy[i] !== OPEN && filled.copy[i] === emptied.copy[i]) {
              grid[i] = filled.copy[i]!;
              rows[(i / w) | 0] = 1;
              cols[i % w] = 1;
              changed++;
            }
          }
          if (changed > 0) {
            moved = true;
            const phase = this.settle(grid, rows, cols);
            if (phase !== 'open') return phase;
          }
        }
        if (this.work >= this.limit) return 'spent';
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === OPEN) return 'open';
    return gridSatisfies(this.spec, grid) ? 'solved' : 'clash';
  }

  // The line with the fewest open cells (rows before columns on ties),
  // plus its placements when few enough to list.
  private pickBranch(grid: Int8Array): BranchChoice | null {
    const { width: w, height: h } = this.spec;
    let fewest = Infinity;
    let isRow = true;
    let index = -1;
    for (let y = 0; y < h; y++) {
      let n = 0;
      for (let x = 0; x < w; x++) if (grid[y * w + x] === OPEN) n++;
      if (n > 0 && n < fewest) {
        fewest = n;
        isRow = true;
        index = y;
      }
    }
    for (let x = 0; x < w; x++) {
      let n = 0;
      for (let y = 0; y < h; y++) if (grid[y * w + x] === OPEN) n++;
      if (n > 0 && n < fewest) {
        fewest = n;
        isRow = false;
        index = x;
      }
    }
    if (index < 0) return null;
    let cell = -1;
    if (isRow) {
      for (let x = 0; x < w; x++) {
        if (grid[index * w + x] === OPEN) {
          cell = index * w + x;
          break;
        }
      }
      for (let x = 0; x < w; x++) this.rowLine[x] = grid[index * w + x]!;
      const { found, capped } = listPlacements(this.rowLine, this.spec.rowClues[index]!, 64);
      return { isRow: true, index, options: capped ? null : found, cell };
    }
    for (let y = 0; y < h; y++) {
      if (grid[y * w + index] === OPEN) {
        cell = y * w + index;
        break;
      }
    }
    for (let y = 0; y < h; y++) this.colLine[y] = grid[y * w + index]!;
    const { found, capped } = listPlacements(this.colLine, this.spec.colClues[index]!, 64);
    return { isRow: false, index, options: capped ? null : found, cell };
  }

  private dig(grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): boolean {
    if (this.found) return true;
    if (++this.nodes > 200000) return false;
    if (this.work >= this.limit) return false;
    let phase = this.settle(grid, dirtyRows, dirtyCols);
    if (phase === 'solved') {
      this.found = grid.slice();
      return true;
    }
    if (phase === 'open') {
      phase = this.probeAll(grid);
      if (phase === 'solved') {
        this.found = grid.slice();
        return true;
      }
    }
    if (phase !== 'open') return false;
    const gap = countOpen(grid);
    if (gap < this.bestGap) {
      this.bestGap = gap;
      this.best = grid.slice();
    }
    const branch = this.pickBranch(grid);
    if (!branch) return false;
    const { width: w, height: h } = this.spec;
    if (branch.options && branch.options.length > 1) {
      for (const placement of branch.options) {
        const copy = grid.slice();
        const rows = new Uint8Array(h);
        const cols = new Uint8Array(w);
        if (branch.isRow) {
          rows[branch.index] = 1;
          for (let x = 0; x < w; x++) {
            if (copy[branch.index * w + x] !== placement[x]) cols[x] = 1;
            copy[branch.index * w + x] = placement[x]!;
          }
        } else {
          cols[branch.index] = 1;
          for (let y = 0; y < h; y++) {
            if (copy[y * w + branch.index] !== placement[y]) rows[y] = 1;
            copy[y * w + branch.index] = placement[y]!;
          }
        }
        if (this.dig(copy, rows, cols)) return true;
        if (this.found || this.work >= this.limit || this.nodes > 200000) return false;
      }
      return false;
    }
    // Fallback: branch on a single cell, filled first.
    for (const value of [FILLED, EMPTY]) {
      const copy = grid.slice();
      copy[branch.cell] = value;
      const rows = new Uint8Array(h);
      const cols = new Uint8Array(w);
      rows[(branch.cell / w) | 0] = 1;
      cols[branch.cell % w] = 1;
      if (this.dig(copy, rows, cols)) return true;
      if (this.found || this.work >= this.limit || this.nodes > 200000) return false;
    }
    return false;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.spec.width * this.spec.height);
    const { rows, cols } = this.freshDirty();
    this.dig(grid, rows, cols);
    if (this.found) return this.found;
    // Best partial grid seen (fewest open cells); open cells print as '.'.
    return this.best ?? grid;
  }
}

// ---------------------------------------------------------------------------
// Output and driver.
// ---------------------------------------------------------------------------

function gridText(grid: Int8Array, width: number, height: number): string {
  const lines: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// Work budget per puzzle, counted in line deductions. Small puzzles finish
// in a few hundred deductions and never feel the cap. Mid-size puzzles get a
// generous cap: on extra generated sets one 44x42 puzzle needed between
// 200k and 300k deductions to finish, so 400k covers that with margin.
// The largest tier is capped low on purpose — its search never comes close
// even at many times the budget (a 10x-budget run barely dented it), so a
// low cap only saves wall time for the rest of the set.
function limitFor(cells: number): number {
  return cells <= 2500 ? 400000 : 60000;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    const spec = readPuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const solver = new PuzzleSolver(spec, limitFor(spec.width * spec.height));
    const grid = solver.solve();
    // Only ever create per-puzzle subdirectories below the output dir, and
    // never remove, move or chmod the output dir itself. Modes are set
    // explicitly (writeFileSync's mode is masked by the umask, so a plain
    // write could land at 0640 under a strict umask).
    const dir = join(outputDir, id);
    mkdirSync(dir, { recursive: true });
    chmodSync(dir, 0o755);
    const file = join(dir, 'solution.txt');
    writeFileSync(file, gridText(grid, spec.width, spec.height), { mode: 0o644 });
    chmodSync(file, 0o644);
  }
}

main();
