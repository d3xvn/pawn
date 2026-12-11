// Pawn forward pass in plain JavaScript (float32), a port of pawn/model.py.
// Runs in any browser: no MLX, no server-side inference.
(function (root) {
  const EPS = 1e-5;

  function parseSafetensors(buf) {
    const dv = new DataView(buf);
    const n = Number(dv.getBigUint64(0, true));
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
    const base = 8 + n, W = {};
    for (const [k, v] of Object.entries(header)) {
      if (k === "__metadata__") continue;
      const [a, b] = v.data_offsets, len = (b - a);
      let out;
      if (v.dtype === "F32") {
        out = new Float32Array(buf.slice(base + a, base + b));
      } else if (v.dtype === "BF16") {
        const src = new Uint16Array(buf.slice(base + a, base + b));
        const u = new Uint32Array(src.length);
        for (let i = 0; i < src.length; i++) u[i] = src[i] << 16;
        out = new Float32Array(u.buffer);
      } else throw new Error("dtype " + v.dtype);
      W[k] = out;
    }
    return W;
  }

  // y[n][o] = x[n][i] W[o][i] + b[o]
  function linear(x, N, I, W, O, b) {
    const y = new Float32Array(N * O);
    for (let n = 0; n < N; n++) {
      const xo = n * I, yo = n * O;
      for (let o = 0; o < O; o++) {
        const wo = o * I;
        let s = b ? b[o] : 0;
        for (let i = 0; i < I; i++) s += x[xo + i] * W[wo + i];
        y[yo + o] = s;
      }
    }
    return y;
  }
  function rmsnorm(x, N, D, w) {
    const y = new Float32Array(N * D);
    for (let n = 0; n < N; n++) {
      let s = 0;
      for (let d = 0; d < D; d++) s += x[n * D + d] ** 2;
      const r = 1 / Math.sqrt(s / D + EPS);
      for (let d = 0; d < D; d++) y[n * D + d] = x[n * D + d] * r * w[d];
    }
    return y;
  }
  function layernorm(x, N, D, w, b) {
    const y = new Float32Array(N * D);
    for (let n = 0; n < N; n++) {
      let m = 0;
      for (let d = 0; d < D; d++) m += x[n * D + d];
      m /= D;
      let v = 0;
      for (let d = 0; d < D; d++) v += (x[n * D + d] - m) ** 2;
      const r = 1 / Math.sqrt(v / D + EPS);
      for (let d = 0; d < D; d++) y[n * D + d] = (x[n * D + d] - m) * r * w[d] + b[d];
    }
    return y;
  }
  function erf(x) {
    // Abramowitz-Stegun 7.1.26 is too coarse; use a high-precision series/continued fraction.
    const s = Math.sign(x), a = Math.abs(x);
    if (a < 2.5) {
      let sum = a, term = a, a2 = a * a;
      for (let n = 1; n < 60; n++) {
        term *= -a2 / n;
        const t = term / (2 * n + 1);
        sum += t;
        if (Math.abs(t) < 1e-12) break;
      }
      return s * sum * 2 / Math.sqrt(Math.PI);
    }
    // erfc continued fraction
    let f = 0;
    for (let n = 60; n >= 1; n--) f = n / 2 / (a + f);
    return s * (1 - Math.exp(-a * a) / Math.sqrt(Math.PI) / (a + f));
  }
  const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));
  const geluArr = (x) => { for (let i = 0; i < x.length; i++) x[i] = gelu(x[i]); return x; };

  function createPawn(buf, cfg) {
    const W = parseSafetensors(buf);
    const D = cfg.dim, H = cfg.heads, HD = D / H, L = cfg.layers;
    const HID = Math.floor(cfg.mlp_mult * D), P = cfg.gab_pool, GH = cfg.gab_hidden, GT = cfg.gab_templates;
    const PD = cfg.policy_dim, VD = cfg.value_dim;
    const scale = 1 / Math.sqrt(HD);

    function block(l, x) {
      const p = (k) => W[`blocks.${l}.${k}`];
      const y = rmsnorm(x, 64, D, p("n1.weight"));
      const qkv = linear(y, 64, D, p("qkv.weight"), 3 * D);
      // GAB
      const z0 = new Float32Array(64 * P), per = D / P;
      for (let t = 0; t < 64; t++) for (let c = 0; c < P; c++) {
        let s = 0;
        for (let j = 0; j < per; j++) s += y[t * D + c * per + j];
        z0[t * P + c] = s / per;
      }
      let z = geluArr(linear(z0, 1, 64 * P, p("gab.compress.weight"), GH, p("gab.compress.bias")));
      z = layernorm(z, 1, GH, p("gab.norm1.weight"), p("gab.norm1.bias"));
      z = geluArr(linear(z, 1, GH, p("gab.mix.weight"), H * GT, p("gab.mix.bias")));
      z = layernorm(z, H, GT, p("gab.norm2.weight"), p("gab.norm2.bias"));
      const bias = linear(z, H, GT, W["templates.weight"], 4096, W["templates.bias"]); // (H, 64*64)
      // attention
      const qn = p("qn.weight"), kn = p("kn.weight");
      const out = new Float32Array(64 * D);
      const q = new Float32Array(64 * HD), k = new Float32Array(64 * HD), v = new Float32Array(64 * HD);
      const row = new Float32Array(64);
      for (let h = 0; h < H; h++) {
        for (let t = 0; t < 64; t++) for (let d = 0; d < HD; d++) {
          q[t * HD + d] = qkv[t * 3 * D + h * HD + d];
          k[t * HD + d] = qkv[t * 3 * D + D + h * HD + d];
          v[t * HD + d] = qkv[t * 3 * D + 2 * D + h * HD + d];
        }
        const qq = rmsnorm(q, 64, HD, qn), kk = rmsnorm(k, 64, HD, kn);
        for (let i = 0; i < 64; i++) {
          let mx = -Infinity;
          for (let j = 0; j < 64; j++) {
            let s = 0;
            for (let d = 0; d < HD; d++) s += qq[i * HD + d] * kk[j * HD + d];
            s = s * scale + bias[h * 4096 + i * 64 + j];
            row[j] = s;
            if (s > mx) mx = s;
          }
          let den = 0;
          for (let j = 0; j < 64; j++) { row[j] = Math.exp(row[j] - mx); den += row[j]; }
          for (let d = 0; d < HD; d++) {
            let s = 0;
            for (let j = 0; j < 64; j++) s += row[j] * v[j * HD + d];
            out[i * D + h * HD + d] = s / den;
          }
        }
      }
      const pr = linear(out, 64, D, p("proj.weight"), D);
      for (let i = 0; i < x.length; i++) x[i] += pr[i];
      const up = linear(rmsnorm(x, 64, D, p("n2.weight")), 64, D, p("up.weight"), 2 * HID);
      const act = new Float32Array(64 * HID);
      for (let t = 0; t < 64; t++) for (let j = 0; j < HID; j++) {
        const g = up[t * 2 * HID + j], u = up[t * 2 * HID + HID + j];
        act[t * HID + j] = (g / (1 + Math.exp(-g))) * u;
      }
      const dn = linear(act, 64, HID, p("down.weight"), D);
      for (let i = 0; i < x.length; i++) x[i] += dn[i];
      return x;
    }

    // pieces: Int array(64), castle, ep -> {policy: Float32Array(4096), value: win prob of side to move}
    function forward(pieces, castle, ep) {
      let x = new Float32Array(64 * D);
      const pe = W["piece.weight"], sq = W["square"], ce = W["castle.weight"], ee = W["ep.weight"];
      for (let t = 0; t < 64; t++) for (let d = 0; d < D; d++)
        x[t * D + d] = pe[pieces[t] * D + d] + sq[t * D + d] + ce[castle * D + d] + ee[ep * D + d];
      for (let l = 0; l < L; l++) x = block(l, x);
      x = rmsnorm(x, 64, D, W["norm.weight"]);
      const pq = linear(x, 64, D, W["pq.weight"], PD, W["pq.bias"]);
      const pk = linear(x, 64, D, W["pk.weight"], PD, W["pk.bias"]);
      const pol = new Float32Array(4096), ps = 1 / Math.sqrt(PD);
      for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++) {
        let s = 0;
        for (let d = 0; d < PD; d++) s += pq[i * PD + d] * pk[j * PD + d];
        pol[i * 64 + j] = s * ps;
      }
      const v1 = geluArr(linear(x, 64, D, W["v1.weight"], VD, W["v1.bias"]));
      const v2 = geluArr(linear(v1, 1, 64 * VD, W["v2.weight"], 64, W["v2.bias"]));
      const v3 = linear(v2, 1, 64, W["v3.weight"], 1, W["v3.bias"])[0];
      return { policy: pol, value: 1 / (1 + Math.exp(-v3)) };
    }

    const OWN = { P: 1, N: 2, B: 3, R: 4, Q: 5, K: 6 };
    function encodeFen(fen) {
      const [placement, stm, castling, epSq] = fen.split(" ");
      const flip = stm === "b", pieces = new Int32Array(64);
      let rank = 7, file = 0;
      for (const ch of placement) {
        if (ch === "/") { rank--; file = 0; }
        else if (/\d/.test(ch)) file += +ch;
        else {
          const white = ch === ch.toUpperCase(), mine = white !== flip;
          let s = rank * 8 + file;
          if (flip) s ^= 56;
          pieces[s] = OWN[ch.toUpperCase()] + (mine ? 0 : 6);
          file++;
        }
      }
      let c = 0;
      if (castling !== "-") {
        const [ok, oq, pk, pq] = flip ? ["k", "q", "K", "Q"] : ["K", "Q", "k", "q"];
        c = (castling.includes(ok) ? 1 : 0) | (castling.includes(oq) ? 2 : 0) |
            (castling.includes(pk) ? 4 : 0) | (castling.includes(pq) ? 8 : 0);
      }
      const e = epSq === "-" ? 0 : epSq.charCodeAt(0) - 96;
      return { pieces, castle: c, ep: e, flip };
    }
    function uciToIdx(uci, flip) {
      let f = (uci.charCodeAt(0) - 97) + 8 * (uci.charCodeAt(1) - 49);
      let t = (uci.charCodeAt(2) - 97) + 8 * (uci.charCodeAt(3) - 49);
      if (flip) { f ^= 56; t ^= 56; }
      return f * 64 + t;
    }
    function evaluate(fen) {
      const e = encodeFen(fen);
      const r = forward(e.pieces, e.castle, e.ep);
      return { ...r, flip: e.flip };
    }
    return { evaluate, uciToIdx, encodeFen };
  }

  root.createPawn = createPawn;
  if (typeof module !== "undefined") module.exports = { createPawn };
})(typeof window !== "undefined" ? window : globalThis);
