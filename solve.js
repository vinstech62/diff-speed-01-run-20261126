// Faster drop-in for makefun-diff 1.0.0.
//
// Same answer as makefun-diff on every input, computed with the same
// Myers greedy search and the same tie-break (deletion wins a tie),
// but with none of the reference's per-step object allocation:
//
//  - lines are interned once to small integers (Map<string, number>),
//    so every line comparison in the search is one integer compare;
//  - the search keeps only V, the furthest x reached on each diagonal,
//    in one flat Int32Array (row d starts at d*d, diagonal k at k+d),
//    instead of a linked-list path object per (d, k) step;
//  - the edit script is rebuilt by walking those V rows backwards,
//    re-applying the forward choice rule at each step, which yields
//    exactly the forward path (same tie-break, same snakes);
//  - the patch is then rendered exactly as makefun-diff renders it:
//    same header, same hunk grouping (3 context lines, runs at most
//    6 kept lines apart share a hunk), same "%" marker for a line
//    with no trailing newline.
//
// Kind codes: 0 = keep, 1 = delete, 2 = insert.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** A text's lines, each with its "\n" (the last one without, when the text does not end in one). */
function tokenize(text) {
  const parts = text.split('\n');
  const lines = [];
  const last = parts.length - 1;
  for (let i = 0; i < last; i++) lines.push(parts[i] + '\n');
  if (parts[last] !== '') lines.push(parts[last]);
  return lines;
}

/**
 * The edit runs of the middle slices A[aOff .. aOff+aLen) into
 * B[bOff .. bOff+bLen), as [{kind, count}], by Myers's greedy search
 * with makefun-diff's tie-break. A and B hold interned line ids.
 */
function editRuns(A, aOff, aLen, B, bOff, bLen) {
  if (aLen === 0) return bLen === 0 ? [] : [{ kind: INSERT, count: bLen }];
  if (bLen === 0) return [{ kind: DELETE, count: aLen }];

  // Flat V snapshots: row d occupies Vs[d*d .. d*d + 2*d], diagonal k
  // at Vs[d*d + k + d]; -1 means "no path on that diagonal".
  // Grows by doubling; a case here needs about D*D ints (D ~ 4k).
  let Vs = new Int32Array(1 << 20);
  const ensure = (d) => {
    const need = (d + 1) * (d + 1);
    if (need <= Vs.length) return;
    let size = Vs.length;
    while (size < need) size *= 2;
    const grown = new Int32Array(size);
    grown.set(Vs);
    Vs = grown;
  };

  // d = 0: the opening snake from (0, 0).
  let x = 0;
  let y = 0;
  while (x < aLen && y < bLen && A[aOff + x] === B[bOff + y]) { x++; y++; }
  Vs[0] = x;
  let D = -1;
  let finalK = 0;
  if (x === aLen && y === bLen) {
    D = 0;
  } else {
    outer: for (let d = 1; d <= aLen + bLen; d++) {
      ensure(d);
      const base = d * d;
      const prevBase = (d - 1) * (d - 1);
      for (let k = -d; k <= d; k += 2) {
        const idx = base + k + d;
        // Deletion candidate: one old line past V[d-1][k-1].
        let xDel = -1;
        let canDel = false;
        if (k > -d) {
          const xp = Vs[prevBase + k + d - 2];
          if (xp >= 0 && xp < aLen) { canDel = true; xDel = xp + 1; }
        }
        // Insertion candidate: V[d-1][k+1], same x, one new line on.
        let xIns = -1;
        let canIns = false;
        if (k < d) {
          const xp = Vs[prevBase + k + d];
          if (xp >= 0 && xp - (k + 1) < bLen) { canIns = true; xIns = xp; }
        }
        if (!canDel && !canIns) { Vs[idx] = -1; continue; }
        // Deletion wins the tie, exactly as makefun-diff does.
        let xx = canDel && (!canIns || xDel >= xIns) ? xDel : xIns;
        let yy = xx - k;
        while (xx < aLen && yy < bLen && A[aOff + xx] === B[bOff + yy]) { xx++; yy++; }
        Vs[idx] = xx;
        if (xx === aLen && yy === bLen) { D = d; finalK = k; break outer; }
      }
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Walk the V rows backwards, re-applying the forward choice at
  // each step, collecting (snake, edit) segments in reverse order.
  const ops = [];
  let k = finalK;
  for (let d = D; d >= 1; d--) {
    const base = d * d;
    const prevBase = (d - 1) * (d - 1);
    const xEnd = Vs[base + k + d];
    let xDel = -1;
    let canDel = false;
    if (k > -d) {
      const xp = Vs[prevBase + k + d - 2];
      if (xp >= 0 && xp < aLen) { canDel = true; xDel = xp + 1; }
    }
    let xIns = -1;
    let canIns = false;
    if (k < d) {
      const xp = Vs[prevBase + k + d];
      if (xp >= 0 && xp - (k + 1) < bLen) { canIns = true; xIns = xp; }
    }
    let isDel;
    let xStart;
    let kPrev;
    if (canDel && (!canIns || xDel >= xIns)) {
      isDel = true; xStart = xDel; kPrev = k - 1;
    } else {
      isDel = false; xStart = xIns; kPrev = k + 1;
    }
    const snake = xEnd - xStart;
    if (snake > 0) ops.push([KEEP, snake]);
    ops.push([isDel ? DELETE : INSERT, 1]);
    k = kPrev;
  }
  const x0 = Vs[0];
  if (x0 > 0) ops.push([KEEP, x0]);
  ops.reverse();

  // Merge neighbouring segments of the same kind.
  const runs = [];
  for (const [kind, count] of ops) {
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  }
  return runs;
}

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? op + line : op + line + '\n%\n';
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const a = tokenize(input.old);
  const b = tokenize(input.new);
  const n = a.length;
  const m = b.length;

  // Intern lines once, shared across both texts, so equal lines
  // (newline included) get the same id.
  const ids = new Map();
  const ai = new Int32Array(n);
  const bi = new Int32Array(m);
  for (let i = 0; i < n; i++) {
    const line = a[i];
    let id = ids.get(line);
    if (id === undefined) { id = ids.size; ids.set(line, id); }
    ai[i] = id;
  }
  for (let i = 0; i < m; i++) {
    const line = b[i];
    let id = ids.get(line);
    if (id === undefined) { id = ids.size; ids.set(line, id); }
    bi[i] = id;
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && ai[prefix] === bi[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && ai[n - 1 - suffix] === bi[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...editRuns(ai, prefix, n - prefix - suffix, bi, prefix, m - prefix - suffix));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * 3 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', a[at]));
  }
  return out.join('');
}
