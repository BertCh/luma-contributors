# GPU probes

Probe specs that measure a GPU behaviour or a candidate contributor once. They are stored as
`.spec.ts.txt` so that no test run picks them up; some fail on purpose to show a luma.gl gap.
To run one, copy it to `modules/analysis/test/utils/` without the `.txt` suffix and run it with
`yarn test-headless --allowOnly <path>`, then delete the copy. What each probe established is
recorded in [dev-docs/findings.md](../../dev-docs/findings.md).

| Probe | What it measures |
| --- | --- |
| `fp64-variants-probe.spec.ts.txt` | Published luma.gl 64-bit emulation variants on the test GPU |
| `bind-group-probe.spec.ts.txt` | Bind-group reuse through the public luma.gl API (fails on purpose: LUM-03) |
| `local-frame-route-probe.spec.ts.txt` | Local-frame routing through the public API (fails on purpose: LUM-11) |
| `forest-inference-probe.spec.ts.txt` | Forest inference capacity and throughput |
| `neural-field-fit-probe.spec.ts.txt` | Neural field fitting on whole data |
| `neural-layer-throughput-probe.spec.ts.txt` | Neural layer throughput |
