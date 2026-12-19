// Runs Longstaff-Schwartz off the main thread so the page stays responsive.
import { longstaffSchwartz } from './pricing.js';

self.onmessage = ({ data }) => {
  const { params, type, nPaths, nSteps, seed } = data;
  try {
    const t0 = performance.now();
    const res = longstaffSchwartz(params, type, {
      nPaths, nSteps, seed, withStats: true,
      onProgress: (p) => self.postMessage({ kind: 'progress', p }),
    });
    self.postMessage({ kind: 'done', ...res, ms: performance.now() - t0 });
  } catch (err) {
    self.postMessage({ kind: 'error', message: String(err.message || err) });
  }
};
