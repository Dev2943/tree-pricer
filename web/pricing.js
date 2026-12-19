// Pricing engines, ported one-to-one from the Python modules in this repo:
//   binomial_tree.py      → blackScholes, binomialEuropean
//   american.py           → binomialAmerican
//   longstaff_schwartz.py → longstaffSchwartz
// Every function takes the same inputs as its Python counterpart.

// ── Normal CDF ───────────────────────────────────────────────────────────────
// Hart's double-precision algorithm (as given by G. West, 2005): absolute error
// ~1e-14, so Black-Scholes matches scipy.stats.norm.cdf to many decimals.
export function normCdf(x) {
  const a = Math.abs(x);
  let c;
  if (a > 37) {
    c = 0;
  } else {
    const e = Math.exp(-a * a / 2);
    if (a < 7.07106781186547) {
      let n = 3.52624965998911e-2 * a + 0.700383064443688;
      n = n * a + 6.37396220353165;
      n = n * a + 33.912866078383;
      n = n * a + 112.079291497871;
      n = n * a + 221.213596169931;
      n = n * a + 220.206867912376;
      let d = 8.83883476483184e-2 * a + 1.75566716318264;
      d = d * a + 16.064177579207;
      d = d * a + 86.7807322029461;
      d = d * a + 296.564248779674;
      d = d * a + 637.333633378831;
      d = d * a + 793.826512519948;
      d = d * a + 440.413735824752;
      c = (e * n) / d;
    } else {
      let b = a + 0.65;
      b = a + 4 / b;
      b = a + 3 / b;
      b = a + 2 / b;
      b = a + 1 / b;
      c = e / b / 2.506628274631;
    }
  }
  return x > 0 ? 1 - c : c;
}

// ── Black-Scholes (European) ─────────────────────────────────────────────────
export function blackScholes({ S, K, T, r, sigma }, type) {
  const d1 = (Math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * Math.sqrt(T));
  const d2 = d1 - sigma * Math.sqrt(T);
  return type === 'call'
    ? S * normCdf(d1) - K * Math.exp(-r * T) * normCdf(d2)
    : K * Math.exp(-r * T) * normCdf(-d2) - S * normCdf(-d1);
}

// ── CRR parameters ───────────────────────────────────────────────────────────
export function crr({ T, r, sigma }, n) {
  const dt = T / n;
  const u = Math.exp(sigma * Math.sqrt(dt));
  const d = 1 / u;
  const p = (Math.exp(r * dt) - d) / (u - d);
  return { dt, u, d, p, disc: Math.exp(-r * dt) };
}

export class ArbitrageError extends Error {}

function checkP(p) {
  if (!(p >= 0 && p <= 1)) {
    throw new ArbitrageError(
      `Risk-neutral probability p = ${p.toFixed(4)} is outside [0, 1]. Increase the number of steps or lower the rate.`,
    );
  }
}

const payoffFn = (type, K) => (type === 'call' ? (s) => Math.max(s - K, 0) : (s) => Math.max(K - s, 0));

// ── Binomial tree, European ──────────────────────────────────────────────────
export function binomialEuropean(params, type, n) {
  const { S, K } = params;
  const { u, d, p, disc } = crr(params, n);
  checkP(p);
  const pay = payoffFn(type, K);
  const v = new Float64Array(n + 1);
  for (let j = 0; j <= n; j++) v[j] = pay(S * u ** j * d ** (n - j));
  const q = 1 - p;
  for (let len = n; len > 0; len--) {
    for (let k = 0; k < len; k++) v[k] = disc * (p * v[k + 1] + q * v[k]);
  }
  return v[0];
}

// ── Binomial tree, American (early-exercise check at every node) ─────────────
export function binomialAmerican(params, type, n) {
  const { S, K } = params;
  const { u, d, p, disc } = crr(params, n);
  checkP(p);
  const pay = payoffFn(type, K);
  const v = new Float64Array(n + 1);
  for (let j = 0; j <= n; j++) v[j] = pay(S * u ** j * d ** (n - j));
  const q = 1 - p;
  for (let step = n - 1; step >= 0; step--) {
    for (let i = 0; i <= step; i++) {
      const cont = disc * (p * v[i + 1] + q * v[i]);
      const ex = pay(S * u ** i * d ** (step - i));
      v[i] = cont > ex ? cont : ex;
    }
  }
  return v[0];
}

// ── Seeded RNG (sfc32, splitmix32-seeded) + standard normals (Marsaglia polar) ──────────────────
export function makeRng(seed = 42) {
  // splitmix32 expands the seed into four well-mixed state words
  let z = seed >>> 0;
  const mix = () => {
    z = (z + 0x9e3779b9) | 0;
    let t = z ^ (z >>> 16);
    t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15;
    t = Math.imul(t, 0x735a2d97);
    return (t ^ (t >>> 15)) >>> 0;
  };
  let a = mix(), b = mix(), c = mix(), d = mix();
  const next32 = () => {
    a >>>= 0; b >>>= 0; c >>>= 0; d >>>= 0;
    let t = (a + b) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    d = (d + 1) | 0;
    t = (t + d) | 0;
    c = (c + t) | 0;
    return t >>> 0;
  };
  for (let i = 0; i < 15; i++) next32();
  const uniform = () => (next32() * 2 ** -32 + next32()) * 2 ** -32; // 53-bit-ish in [0, 1)
  let spare = null;
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let x, y, s;
    do { x = 2 * uniform() - 1; y = 2 * uniform() - 1; s = x * x + y * y; } while (s >= 1 || s === 0);
    const m = Math.sqrt(-2 * Math.log(s) / s);
    spare = y * m;
    return x * m;
  };
  return { uniform, normal };
}

// ── Longstaff-Schwartz least-squares Monte Carlo ─────────────────────────────
// Same algorithm as longstaff_schwartz.py: regress discounted future cash flows
// of in-the-money paths on [1, S, S²], exercise where payoff > fitted value.
export function longstaffSchwartz(params, type, { nPaths = 100_000, nSteps = 50, seed = 42, onProgress, withStats = false } = {}) {
  const { S, K, T, r, sigma } = params;
  const dt = T / nSteps;
  const disc = Math.exp(-r * dt);
  const drift = (r - 0.5 * sigma * sigma) * dt;
  const vol = sigma * Math.sqrt(dt);
  const W = nSteps + 1;
  const paths = new Float64Array(nPaths * W);
  const rng = makeRng(seed);
  for (let i = 0; i < nPaths; i++) {
    let logS = 0;
    paths[i * W] = S;
    for (let t = 1; t <= nSteps; t++) {
      logS += drift + vol * rng.normal();
      paths[i * W + t] = S * Math.exp(logS);
    }
  }
  onProgress?.(0.5);

  const pay = payoffFn(type, K);
  const cash = new Float64Array(nPaths);
  const exTime = new Int32Array(nPaths).fill(nSteps);
  for (let i = 0; i < nPaths; i++) cash[i] = pay(paths[i * W + nSteps]);

  const discPow = new Float64Array(nSteps + 1);
  for (let k = 0; k <= nSteps; k++) discPow[k] = disc ** k;

  const itm = new Int32Array(nPaths);
  for (let t = nSteps - 1; t >= 1; t--) {
    // Normal equations for y ≈ b0 + b1·x + b2·x², with x = S/K for conditioning
    let n = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, y0 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < nPaths; i++) {
      const st = paths[i * W + t];
      if (pay(st) > 0) {
        itm[n++] = i;
        const x = st / K, x2 = x * x;
        const y = cash[i] * discPow[exTime[i] - t];
        s1 += x; s2 += x2; s3 += x2 * x; s4 += x2 * x2;
        y0 += y; y1 += y * x; y2 += y * x2;
      }
    }
    if (n === 0) continue;
    const beta = solve3([[n, s1, s2], [s1, s2, s3], [s2, s3, s4]], [y0, y1, y2]);
    if (!beta) continue;
    for (let m = 0; m < n; m++) {
      const i = itm[m];
      const st = paths[i * W + t];
      const x = st / K;
      const contEst = beta[0] + beta[1] * x + beta[2] * x * x;
      const imm = pay(st);
      if (imm > contEst) { cash[i] = imm; exTime[i] = t; }
    }
    if (onProgress && t % 10 === 0) onProgress(0.5 + 0.5 * (1 - t / nSteps));
  }
  let sum = 0, sumSq = 0;
  for (let i = 0; i < nPaths; i++) {
    const v = cash[i] * discPow[exTime[i]];
    sum += v; sumSq += v * v;
  }
  onProgress?.(1);
  const price = sum / nPaths;
  if (!withStats) return price;
  const variance = (sumSq - nPaths * price * price) / (nPaths - 1);
  return { price, stderr: Math.sqrt(Math.max(variance, 0) / nPaths) };
}

// 3×3 linear solve (Gaussian elimination with partial pivoting)
function solve3(A, b) {
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let piv = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    if (Math.abs(M[piv][c]) < 1e-14) return null;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = c + 1; r < 3; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 4; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = M[r][3];
    for (let k = r + 1; k < 3; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}
