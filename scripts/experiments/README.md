# Numeric experiments

CPU emulations of binary32 arithmetic (`Math.fround` after every operation) used to choose the
float32 techniques of GPU kernels. Run with `node scripts/experiments/<name>.mjs`. Results and the
rules derived from them are in [dev-docs/findings.md](../../dev-docs/findings.md).

- `vecchia-float32.mjs`: Vecchia log-likelihood in float32 against binary64; the GPU repeat is
  `modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/vecchia-float32-gpu-study.spec.ts`.
- `stm08-hawkes-float32.mjs`: space-time Hawkes EM in float32 (log-sum-exp, floor on tiny sums).
