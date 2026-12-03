// Nonogram solver v2: loopy belief propagation (exact-DP line factor) + batch
// decimation + DFS. Deterministic (fixed work budget, no clock/random).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const U = 0, F = 1, E = 2, CL = 12, NODES = 200;
const parse = t => {
  const L = t.split('\n'), [W, H] = L[0].trim().split(/\s+/).map(Number), r = [], c = [];
  const cv = s => { s = s.trim(); return s === '0' || s === '' ? [] : s.split(/\s+/).map(Number); };
  for (let y = 0; y < H; y++) r.push(cv(L[1 + y]));
  for (let x = 0; x < W; x++) c.push(cv(L[1 + H + x]));
  return { W, H, rows: r, cols: c };
};
const lineOk = (l, k) => {
  const b = []; let n = 0;
  for (let i = 0; i < l.length; i++) { if (l[i] === F) n++; else { if (n) b.push(n); n = 0; } }
  if (n) b.push(n);
  return b.length === k.length && b.every((v, j) => v === k[j]);
};
class X {
  constructor(p) {
    this.W = p.W; this.H = p.H; this.rows = p.rows; this.cols = p.cols; this.work = 0; this.limit = 1e9;
    this.maxL = Math.max(p.W, p.H); this.maxK = 0;
    for (const c of p.rows) this.maxK = Math.max(this.maxK, c.length);
    for (const c of p.cols) this.maxK = Math.max(this.maxK, c.length);
    const S = (this.maxK + 1) * (this.maxL + 2);
    this.fwd = new Int32Array(S); this.bwd = new Int32Array(S);
    this.line = new Int8Array(this.maxL); this.out = new Int8Array(this.maxL);
    this.preF = new Int32Array(this.maxL + 1); this.preE = new Int32Array(this.maxL + 1);
    this.canE = new Uint8Array(this.maxL); this.mark = new Int32Array(this.maxL + 1);
  }
  dp(l, k) {
    const L = l.length, n = k.length, W1 = L + 1, W2 = L + 2, fw = this.fwd, bw = this.bwd, pF = this.preF, pE = this.preE, C = 1e9;
    pF[0] = 0; pE[0] = 0;
    for (let i = 0; i < L; i++) { pF[i + 1] = pF[i] + (l[i] === F ? 1 : 0); pE[i + 1] = pE[i] + (l[i] === E ? 1 : 0); }
    for (let i = 0; i <= L; i++) fw[i] = pF[i] === 0 ? 1 : 0;
    for (let j = 1; j <= n; j++) {
      const len = k[j - 1], b = j * W1, v0 = (j - 1) * W1;
      fw[b] = 0;
      for (let i = 1; i <= L; i++) {
        let v = l[i - 1] !== F ? fw[b + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && pE[i] - pE[s] === 0) { let a = 0; if (j === 1) a = fw[s]; else if (s >= 1 && l[s - 1] !== F) a = fw[v0 + s - 1]; v += a; if (v > C) v = C; }
        fw[b + i] = v;
      }
    }
    const t = fw[n * W1 + L];
    if (!t) return 0;
    for (let i = 0; i <= L; i++) bw[n * W2 + i] = pF[L] - pF[i] === 0 ? 1 : 0;
    for (let j = n - 1; j >= 0; j--) {
      const len = k[j], b = j * W2, nx = (j + 1) * W2;
      bw[b + L] = 0; bw[b + L + 1] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = l[i] !== F ? bw[b + i + 1] : 0;
        const e = i + len;
        if (e <= L && pE[e] - pE[i] === 0) { let a = 0; if (j === n - 1) a = bw[n * W2 + e]; else if (e < L && l[e] !== F) a = bw[nx + e + 1]; v += a; if (v > C) v = C; }
        bw[b + i] = v;
      }
    }
    return t;
  }
  dd(l, k, o) {
    const L = l.length, n = k.length, W1 = L + 1, W2 = L + 2, fw = this.fwd, bw = this.bwd, cE = this.canE;
    for (let c = 0; c < L; c++) cE[c] = 0;
    for (let c = 0; c < L; c++) { if (l[c] === F) continue; for (let j = 0; j <= n; j++) if (fw[j * W1 + c] > 0 && bw[j * W2 + c + 1] > 0) { cE[c] = 1; break; } }
    const mk = this.mark;
    for (let i = 0; i <= L; i++) mk[i] = 0;
    const pE = this.preE;
    for (let j = 0; j < n; j++) {
      const len = k[j];
      for (let s = 0; s + len <= L; s++) {
        if (pE[s + len] - pE[s] !== 0) continue;
        const e = s + len;
        let lf;
        if (j === 0) lf = fw[s] > 0; else lf = s >= 1 && l[s - 1] !== F && fw[j * W1 + s - 1] > 0;
        if (!lf) continue;
        let rt;
        if (j === n - 1) rt = bw[n * W2 + e] > 0; else rt = e < L && l[e] !== F && bw[(j + 1) * W2 + e + 1] > 0;
        if (!rt) continue;
        mk[s]++; mk[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += mk[c];
      const mF = run > 0, mE = cE[c] === 1;
      if (l[c] === F) { if (!mF) return false; o[c] = F; continue; }
      if (l[c] === E) { if (!mE) return false; o[c] = E; continue; }
      if (!mF && !mE) return false;
      o[c] = mF && mE ? U : mF ? F : E;
    }
    return true;
  }
  prop(g, rD, cD) {
    const W = this.W, H = this.H;
    for (;;) {
      let mv = false;
      for (let y = 0; y < H; y++) {
        if (!rD[y]) continue;
        rD[y] = 0;
        const b = y * W;
        let un = 0;
        for (let x = 0; x < W; x++) { const v = g[b + x]; this.line[x] = v; if (v === U) un++; }
        if (un === 0) { if (!lineOk(this.line.subarray(0, W), this.rows[y])) return 'contra'; continue; }
        if (++this.work > this.limit) return 'over';
        if (this.dp(this.line.subarray(0, W), this.rows[y]) === 0) return 'contra';
        if (!this.dd(this.line.subarray(0, W), this.rows[y], this.out.subarray(0, W))) return 'contra';
        for (let x = 0; x < W; x++) if (this.out[x] !== this.line[x]) { g[b + x] = this.out[x]; cD[x] = 1; mv = true; }
      }
      for (let x = 0; x < W; x++) {
        if (!cD[x]) continue;
        cD[x] = 0;
        let un = 0;
        for (let y = 0; y < H; y++) { const v = g[y * W + x]; this.line[y] = v; if (v === U) un++; }
        if (un === 0) { if (!lineOk(this.line.subarray(0, H), this.cols[x])) return 'contra'; continue; }
        if (++this.work > this.limit) return 'over';
        if (this.dp(this.line.subarray(0, H), this.cols[x]) === 0) return 'contra';
        if (!this.dd(this.line.subarray(0, H), this.cols[x], this.out.subarray(0, H))) return 'contra';
        for (let y = 0; y < H; y++) if (this.out[y] !== this.line[y]) { g[y * W + x] = this.out[y]; rD[y] = 1; mv = true; }
      }
      if (!mv) break;
    }
    for (let i = 0; i < g.length; i++) if (g[i] === U) return 'stuck';
    return this.vfy(g) ? 'solved' : 'contra';
  }
  vfy(g) {
    const W = this.W, H = this.H;
    for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) this.line[x] = g[y * W + x]; if (!lineOk(this.line.subarray(0, W), this.rows[y])) return false; }
    for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) this.line[y] = g[y * W + x]; if (!lineOk(this.line.subarray(0, H), this.cols[x])) return false; }
    return true;
  }
}
const auto = k => {
  const tE = [], tF = [], gp = [];
  const add = () => { tE.push(-1); tF.push(-1); return tE.length - 1; };
  gp.push(add());
  tE[gp[0]] = gp[0];
  for (let j = 0; j < k.length; j++) {
    const len = k[j];
    let pv = gp[j];
    for (let r = 1; r <= len; r++) { const s = add(); tF[pv] = s; pv = s; }
    const g = add();
    tE[g] = g; tE[pv] = g;
    gp.push(g);
  }
  let a2 = -1;
  if (k.length > 0) { a2 = gp[k.length - 1]; for (let r = 0; r < k[k.length - 1]; r++) a2 = tF[a2]; }
  const A = { tE: Int32Array.from(tE), tF: Int32Array.from(tF), ac: gp[k.length], a2, S: tE.length, _s: {} };
  A.st = L => {
    if (A._s[L]) return A._s[L];
    const E2 = A.tE, F2 = A.tF, SS = A.S, f = new Array(L + 1), b = new Array(L + 1);
    let c = new Uint8Array(SS); c[0] = 1; f[0] = c;
    for (let i = 0; i < L; i++) { const n = new Uint8Array(SS); for (let q = 0; q < SS; q++) if (c[q]) { if (E2[q] >= 0) n[E2[q]] = 1; if (F2[q] >= 0) n[F2[q]] = 1; } f[i + 1] = n; c = n; }
    let d = new Uint8Array(SS); d[A.ac] = 1; if (a2 >= 0) d[a2] = 1; b[L] = d;
    for (let i = L - 1; i >= 0; i--) { const n = new Uint8Array(SS); for (let q = 0; q < SS; q++) if ((E2[q] >= 0 && d[E2[q]]) || (F2[q] >= 0 && d[F2[q]])) n[q] = 1; b[i] = n; d = n; }
    const st = new Array(L + 1);
    for (let i = 0; i <= L; i++) { const a = []; for (let q = 0; q < SS; q++) if (f[i][q] && b[i][q]) a.push(q); st[i] = Int32Array.from(a); }
    A._s[L] = st;
    return st;
  };
  return A;
};
const lmsg = (a, pr, out, sc) => {
  const { tE, tF, ac, a2, S } = a, L = pr.length, Fw = sc.f, Bw = sc.b, p1 = sc.p1, p0 = sc.p0;
  for (let i = 0; i < L; i++) {
    const lo = Math.min(CL, Math.max(-CL, pr[i])), e = Math.exp(-Math.abs(lo)), v = lo >= 0 ? 1 / (1 + e) : e / (1 + e);
    p1[i] = Math.min(1 - 1e-12, Math.max(1e-12, v)); p0[i] = 1 - p1[i];
  }
  const st = a.st(L);
  Fw.fill(0); Fw[0] = 1;
  for (let i = 0; i < L; i++) {
    const fb = i * S, nb = (i + 1) * S;
    let s = 0;
    const ss = st[i];
    for (let q = 0; q < ss.length; q++) {
      const qq = ss[q], v = Fw[fb + qq];
      if (!v) continue;
      const se = tE[qq], sf = tF[qq];
      if (se >= 0) Fw[nb + se] += v * p0[i];
      if (sf >= 0) Fw[nb + sf] += v * p1[i];
    }
    const ns = st[i + 1];
    for (let q = 0; q < ns.length; q++) s += Fw[nb + ns[q]];
    if (s <= 0) return false;
    for (let q = 0; q < ns.length; q++) Fw[nb + ns[q]] /= s;
  }
  Bw.fill(0); Bw[L * S + ac] = 1; if (a2 >= 0) Bw[L * S + a2] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const cb = i * S, nb = (i + 1) * S;
    let s = 0;
    const ss = st[i];
    for (let q = 0; q < ss.length; q++) {
      const qq = ss[q];
      let v = 0;
      const se = tE[qq], sf = tF[qq];
      if (se >= 0) v += p0[i] * Bw[nb + se];
      if (sf >= 0) v += p1[i] * Bw[nb + sf];
      Bw[cb + qq] = v; s += v;
    }
    if (s <= 0) return false;
    for (let q = 0; q < ss.length; q++) Bw[cb + ss[q]] /= s;
  }
  for (let i = 0; i < L; i++) {
    const fb = i * S, nb = (i + 1) * S;
    let P1 = 0, P0 = 0;
    const ss = st[i];
    for (let q = 0; q < ss.length; q++) {
      const qq = ss[q], v = Fw[fb + qq];
      if (!v) continue;
      const se = tE[qq], sf = tF[qq];
      if (se >= 0) P0 += v * p0[i] * Bw[nb + se];
      if (sf >= 0) P1 += v * p1[i] * Bw[nb + sf];
    }
    if (P1 <= 0 && P0 <= 0) return false;
    if (P1 <= 0) { out[i] = -CL; continue; }
    if (P0 <= 0) { out[i] = CL; continue; }
    out[i] = Math.min(CL, Math.max(-CL, Math.log(P1 / P0) - pr[i]));
  }
  return true;
};
const solve = p => {
  const { W, H, rows, cols } = p, ex = new X(p);
  const rA = rows.map(auto), cA = cols.map(auto);
  const mS = Math.max(...rA.map(a => a.S), ...cA.map(a => a.S)), mL = Math.max(W, H);
  const sc = { f: new Float64Array((mL + 1) * mS), b: new Float64Array((mL + 1) * mS), p1: new Float64Array(mL), p0: new Float64Array(mL) };
  const pr = new Float64Array(mL), mg = new Float64Array(mL);
  let nodes = 0;
  const bp = (g, rm, cm, sw) => {
    for (let s = 0; s < sw; s++) {
      let md = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) pr[x] = g[y * W + x] !== U ? (g[y * W + x] === F ? CL : -CL) : cm[y * W + x];
        if (!lmsg(rA[y], pr.subarray(0, W), mg, sc)) return false;
        for (let x = 0; x < W; x++) {
          if (g[y * W + x] !== U) continue;
          const nm = rm[y * W + x] + 0.5 * (mg[x] - rm[y * W + x]), d = Math.abs(nm - rm[y * W + x]);
          if (d > md) md = d;
          rm[y * W + x] = nm;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) pr[y] = g[y * W + x] !== U ? (g[y * W + x] === F ? CL : -CL) : rm[y * W + x];
        if (!lmsg(cA[x], pr.subarray(0, H), mg, sc)) return false;
        for (let y = 0; y < H; y++) {
          if (g[y * W + x] !== U) continue;
          const nm = cm[y * W + x] + 0.5 * (mg[y] - cm[y * W + x]), d = Math.abs(nm - cm[y * W + x]);
          if (d > md) md = d;
          cm[y * W + x] = nm;
        }
      }
      if (md < 0.005) break;
    }
    return true;
  };
  const dfs = (g, rm, cm) => {
    if (++nodes > NODES) return null;
    const rD = new Uint8Array(H).fill(1), cD = new Uint8Array(W).fill(1), st = ex.prop(g, rD, cD);
    if (st === 'solved') return g;
    if (st !== 'stuck') return null;
    for (let i = 0; i < g.length; i++) { if (g[i] === F) { rm[i] = CL; cm[i] = CL; } else if (g[i] === E) { rm[i] = -CL; cm[i] = -CL; } }
    if (!bp(g, rm, cm, nodes === 1 ? 40 : 4)) return null;
    let best = -1, bA = -1;
    const bt = [];
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== U) continue;
      const b = rm[i] + cm[i], a = Math.abs(b);
      if (a > bA) { bA = a; best = i; }
      if (a >= 6) bt.push(i);
    }
    if (best < 0) return ex.vfy(g) ? g : null;
    if (bt.length) {
      let gC = g.slice(), rC = rm.slice(), cC = cm.slice(), ok = true, sg = null;
      for (let t = 0; t < 20; t++) {
        const rB = new Uint8Array(H).fill(1), cB = new Uint8Array(W).fill(1), sB = ex.prop(gC, rB, cB);
        if (sB === 'solved') return gC;
        if (sB !== 'stuck') { ok = false; break; }
        for (let i = 0; i < gC.length; i++) { if (gC[i] === F) { rC[i] = CL; cC[i] = CL; } else if (gC[i] === E) { rC[i] = -CL; cC[i] = -CL; } }
        if (!bp(gC, rC, cC, 4)) { ok = false; break; }
        const b2 = [];
        for (let i = 0; i < gC.length; i++) { if (gC[i] !== U) continue; if (Math.abs(rC[i] + cC[i]) >= 6) b2.push(i); }
        if (!b2.length) { sg = gC; break; }
        for (const i of b2) gC[i] = rC[i] + cC[i] > 0 ? F : E;
      }
      if (ok && sg) { const r = dfs(sg, rC, cC); if (r) return r; if (nodes > NODES) return null; }
    }
    const pf = rm[best] + cm[best] > 0 ? F : E;
    for (const v of [pf, pf === F ? E : F]) {
      const g2 = g.slice();
      g2[best] = v;
      const r = dfs(g2, rm.slice(), cm.slice());
      if (r) return r;
      if (nodes > NODES) return null;
    }
    return null;
  };
  const g0 = new Int8Array(W * H), r0 = new Float64Array(W * H), c0 = new Float64Array(W * H);
  const r = dfs(g0, r0, c0);
  if (r) return r;
  const g = new Int8Array(W * H);
  for (let i = 0; i < g.length; i++) g[i] = r0[i] + c0[i] > 0 ? F : E;
  return g;
};
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const g = solve(p);
  const rows = [];
  for (let y = 0; y < p.H; y++) { let s = ''; for (let x = 0; x < p.W; x++) s += g[y * p.W + x] === F ? '#' : '.'; rows.push(s); }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
