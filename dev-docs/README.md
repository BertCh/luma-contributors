# Developer documents

Plans, rules and findings for `@luma-contributors/*`. User documentation lives in `docs/`.

| Document | What it is |
| --- | --- |
| [roadmap.md](./roadmap.md) | The one roadmap: open work by domain with IDs, decisions waiting for the maintainer, known limits and a one-line log of finished passes |
| [computational-orchestra.md](./computational-orchestra.md) | Design brief for the `@luma-contributors/acoustics` package and the Computational Orchestra showcase |
| [findings.md](./findings.md) | What reviews and measurements established that is still true, by topic, with the rationale that source comments and specs cite |
| [contributor-contract.md](./contributor-contract.md) | The rules every contributor follows: shape, parallelism, iteration budget, parameters, no-data, output layout, status, limits, WGSL numerics |
| [authoring-walkthrough.md](./authoring-walkthrough.md) | A worked coregionalization contributor: props, validation, kernels, status, CPU twin, exports, catalog, audits, specs, docs and lenses |
| [testing-gates.md](./testing-gates.md) | Numeric comparisons, required devices, pipeline identities, shader memory estimates and structural coverage |
| [script-gates.md](./script-gates.md) | Fresh package artifacts, live typecheck ownership, oracle execution manifests, architecture rules and per-site baseline allowances |
| [regression-loop-inventory.md](./regression-loop-inventory.md) | Reviewed regression loop axes, enforced bounds, execution routes, and the kernel-wrapper checker scope |
| [coverage-matrix.md](./coverage-matrix.md) | Function-by-function coverage and the entry point each symbol lives in |
| [representation-matrix.md](./representation-matrix.md) | Converter routes, physical layouts, coordinate frames, empty-value rules and fidelity |
| [source-map.md](./source-map.md) | Generated: public analysis exports linked to their defining files, specs and API reference sections |
| [release-package.md](./release-package.md) | Alpha installation contract, tested dependency target versus peer range, shipped licences and offline packed-consumer verification |
| [publishing.md](./publishing.md) | Contributing during the alpha freeze and publishing the verified analysis archive |
| [upstream-first-plan.md](./upstream-first-plan.md) | The rules for depending only on published luma.gl and the shared helpers that stand on the published API |
| [upstream-first-recording.md](./upstream-first-recording.md) | How computation records are built from public `GPUCommandGraph` data |
| [upstream-workarounds.md](./upstream-workarounds.md) | Every capability dropped, worked around or regressed by depending on published luma.gl, and the procedure for each `@luma.gl` bump. The website reads its tables |
| [upstream-proposals.md](./upstream-proposals.md) | Feedback and proposed pull requests for luma.gl, with reproductions |
| [upstream-drafts/](./upstream-drafts/README.md) | Draft luma.gl pull requests; specs execute their code |
| [evidence/](./evidence/README.md) | Immutable measurement captures cited by API pages and performance READMEs |

Data that scripts read lives next to them: showcase oracles in
`examples/deck/spatial-analysis-showcase/reference/`, numeric experiments in `scripts/experiments/`, GPU probes
in `scripts/probes/` and luma.gl usage baselines in `scripts/upstream/baselines/`. The dated review
reports that `findings.md` distils are in git history before the commit that removed
`dev-docs/research/`.

## Maintenance rules

- Plans go in `roadmap.md`. A finished item is deleted from it; a finished pass gets one line in its log.
- A review or measurement adds what it establishes to `findings.md`, merged into the existing topic,
  not as a new dated section; open work goes to `roadmap.md`. Long working notes stay out of the tree.
  Delete findings that stop being true.
- A new regression or workaround caused by luma.gl goes in `upstream-workarounds.md` in the same change.
  Keep one table row per capability and keep the status word first in the last cell:
  `website/src/components/meta/pages/upstream-first/generate-data.ts` counts rows by it.
- Something luma.gl should change goes in `upstream-proposals.md` with a reproduction.
- Data a script or spec reads lives next to that consumer, not in `dev-docs/`.
- State what is true now. Dated narration of how a document got there belongs in commit messages.
- Nothing over 1 MB, and no archives or bytecode, in git.
