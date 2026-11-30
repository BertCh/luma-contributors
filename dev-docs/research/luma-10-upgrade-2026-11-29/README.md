# luma.gl 10.0.0 upgrade and upstream adoption (2026-11-29)

luma.gl 10.0.0 was published on 2026-11-29. This folder records the review of what changed since
the previous integration target (`10.0.0-alpha.16`, 305 upstream commits), the upgrade of this
repository to the stable line, and an adoption pass over the workaround register. It was done on
`master` at `36ad152f5` plus the uncommitted work of earlier passes.

Read [the verification section](#what-was-run) before relying on any statement here: it separates
what was executed from what was read.

## What changed in the repository

| Dependency | Before | After |
| --- | --- | --- |
| `@luma.gl/core`, `engine`, `graph`, `shaders` | `10.0.0-alpha.16` (peers `~10.0.0-alpha.16`) | `10.0.0` (peers `~10.0.0`) |
| `@math.gl/core`, `geospatial`, `dggs`, `geometry` | `5.0.0-beta.8` | `5.0.5` |
| `@math.gl/arrow`, `@math.gl/web-mercator`, `@math.gl/polygon` | separate packages | folded into `@math.gl/core/arrow`, `@math.gl/geospatial/web-mercator`, `@math.gl/geometry/polygon` |
| `@loaders.gl/core`, `tables`, `scene` | `5.0.0-beta.8` | `5.0.3` |
| `@deck.gl/*` in `examples/deck/kepler-compute` | `10.0.0-alpha.1` (patched core) | `10.0.0-alpha.3` (patched core) |
| `@deck.gl-community/editable-layers` | `10.0.0-alpha.1` | `10.0.0-alpha.4` |
| `@deck.gl/core` in the explorer and showcase examples | `9.4.0` (patched) | `9.4.0` (patch regenerated) |

Source changes that the new versions force:

- **math.gl 5.0 has no package roots.** `@math.gl/core` exports only `./types`, `./matrix`,
  `./color`, `./utf8`, `./twkb` and `./arrow`. 300 import declarations in 292 files were rewritten
  by [scripts/codemod-mathgl.cjs](./scripts/codemod-mathgl.cjs) from the symbol map in
  [inventory/mathgl-symbol-map.json](./inventory/mathgl-symbol-map.json). `WINDING` constants became
  string values.
- **luma.gl flattened nested subpaths.** `@luma.gl/graph/gpu-project/crs` is now
  `gpu-project-crs`; `experimental/simulation` is `experimental-simulation`;
  `gpu-simple-graph/webgpu` is `gpu-simple-graph-webgpu`. The lenses entry inventory follows.
- **WebGPU feature level `'max'` is now `'core-max'`** (the test-device default moved with it).
- **`GL` is exported from `@luma.gl/core/webgl-constants`**, no longer from `@luma.gl/core/webgl`.
- **`ShaderPass` and `ShaderPassRenderer` are gone.** The kepler example's fog and shadow effects
  run on `EffectRenderer` with one `sample` pass each.
- **The computation record's default dependency revision** is `@luma.gl/graph@10.0.0`.

deck.gl patches:

- `.yarn/patches/@deck.gl-core-npm-10.0.0-alpha.3-fb8a9962d1.patch` carries the hover-leave,
  cursor-state and asynchronous picking hunks of the old alpha.1 patch unchanged. The scene-depth
  hunk was dropped: alpha.3 allocates `depth24plus` on its render buffers on WebGPU and passes
  `depthTexture` to post effects. The fog effect now reads that supplied texture.
- `.yarn/patches/@deck.gl-core-npm-9.4.0-707f3fb147.patch` was regenerated so that the patched
  deck.gl 9.4.0 imports `@math.gl/core/matrix` and `@luma.gl/graph/gpu-simple-graph-webgpu`.
  The root resolution `@deck.gl/core/@math.gl/core` is `5.0.5`.
- [deck-core-patch-proposal](./deck-core-patch-proposal/README.md) is an unapplied proposal for
  gaps that remain in asynchronous picking on alpha.3 (same-ID layer replacement during a read,
  cleanup after a rejected readback). It goes beyond what the alpha.1 patch carried.

## Behaviour changes found in luma.gl 10.0.0

Of the 306 JavaScript files behind the `@luma.gl/graph` entry points this repository imports, 44
changed ([inventory/changed-graph-dist-files.txt](./inventory/changed-graph-dist-files.txt)).
`gpu-raster`, `gpu-data`, `gpu-pointcloud`, `gpu-crossfilter` and `geospatial` are byte-identical
to alpha.16.

- **Grouped sums and means are deterministic and have new limits.** `GPUGroupAggregation` `sum`
  and `mean` reduce graph-owned partial arrays in a fixed order. Without a budget the operation
  throws `sum partials exceed device limits` at the largest sizes this library admits, and above
  16,777,215 groups. Callers pass `maxReductionScratchBytes` bounded by the device limits so that
  luma.gl partitions instead. Node names changed (`-aggregation-sum`, `-aggregation-finalize`).
- **GPU SQL uses math.gl's parser.** Reserved words used as column names must be double-quoted;
  alpha.16 accepted them bare and rejected the quoted form. More plans are admitted (observed
  grouping, `HAVING`, ordering and paging of groups), so a consumer must publish result rows by the
  engine's live row identities.
- **`GPUVectorEvaluator.mapGPUData` keeps the input format after a format-changing transform**
  (regression against alpha.16). A cast from `sint32` to `float32` throws `GPUVector data chunks
  must share the declared format`. Workaround: pass `{format}` to `evaluate()`. Report text is in
  [streams/report-k13.md](./streams/report-k13.md).
- **The `dggs` shader module changed its H3 boundary functions**
  ([inventory/dggs-removed-names.txt](./inventory/dggs-removed-names.txt)). No local kernel calls
  the removed names.
- **deck.gl alpha.1 to alpha.3** changed 98 core source files. The audit in
  [audit/report-6-kepler-deck-alpha3.md](./audit/report-6-kepler-deck-alpha3.md) found 11 silent
  breaks and no type break in the kepler example; ten streams fixed them
  ([streams](./streams)).

## Adoption of published luma.gl features

Each candidate went through an implementer, an independent adversarial reviewer and a fix round.
A delegation was kept only where the reviewer could not produce an input for which a caller's
result changes or a supported size is lost.

| Local code | Published feature | Outcome |
| --- | --- | --- |
| `GPUContributorOperation` and its generic lowering | `GPUCommandOperation` (`@luma.gl/graph/gpu-core`) | **Adopted.** The published class lowers contributor operations; the local lowering is deleted and `GPU_CONTRIBUTOR_OPERATION_LOWERING` remains as an unused compatibility export. |
| Example helpers `rack-pick.ts`, `graph-buffers.ts` | `GPURenderInputs`, `GPUBufferCapture` | **Adopted**, with the original path kept for unaligned or incompatible views. |
| County scene's three filtered count graphs | `{count: column}` aggregate | **Adopted.** |
| kepler streamed weights copy pass | `GPUBufferCapture` | **Adopted.** |
| kepler private bitmap label atlas | `buildBrowserFontAtlas` without `cacheKey` (`@luma.gl/engine/text-fonts`) | **Adopted**; the register row is retired. |
| Grouped-sum callers | `maxReductionScratchBytes` | **Adopted** (see the grouped-sum stream report). |
| Weak-component labelling (`masked-weak-components.ts`) | `addGPUGraphAlgorithmsConnectedComponents` | **Kept local.** Delegation reported zero preflight workload where the local kernel reports one per command, and its scratch allocation collided with a caller-owned resource name in REDCAP. |
| `GPUCellGeometry` boundaries | `GPUDGGSCellBoundary`, `GPUH3CellBoundary`, `GPUA5CellBoundary` | **Kept local.** For H3 cell `0x8ff3ae556185a8e` the published path returns −180° for two vertices where h3-js and the local path return +180°, which makes a nearly 360° edge. Quadbin has no published decoder; S2 depends on `atan2(0, 0)` at a pole. |
| Max-p enclave components | the same weak-component helper | **Kept local.** 192 nodes against 54 for 64 starts, and a 2 GiB mask at the supported size. |
| Stepped capture (`GPUSnapshotTap`) | `GPUBufferCapture` | **Kept local.** The tap reserves frames in an arena at encode time; the published capture writes one fixed output. |
| DBSCAN default centroid sums | grouped sums | **Kept.** The documented order is a stable sort and a fixed tree, built from published sort and segmented-reduction primitives. |
| Louvain dispatch inference | `setGPUComputeDispatchWorkgroups` | **Kept local.** The annotation the nodes carry is internal upstream; only the setter and type are public. |

Not attempted because the audit showed the published contract does not cover the local one:
degree and modularity over caller CSR (sentinel and twice-per-loop cases), shortest paths from
seed views, the EC03 Jacobi-PCG solver (`17 + 34 × iterations` nodes), origin-preserving integer
raster calibration (proposal 16), pre-compile resource planning, the own-property Arrow metadata
lookup (EGR-08 still reproduces on 10.0.0).

The reusable-compilation unification merged upstream on 2026-11-29 (#4099 to #4108: checked output
descriptors, `outputLocations`, `supportsCallerOwnedEncoding`, compile-time lowering checks) is
not in the published 10.0.0 and is not used.

## Review of how luma.gl is used (2026-11-30)

After the upgrade, ten areas were reviewed and then adversarially refuted on one question: is
local code doing what published luma.gl already does? The synthesis is in
[optimal-use-review](./optimal-use-review/README.md). In short: no contributor class is
replaceable by a published class; about 380 to 460 lines can move to published APIs and about
5,200 lines are dead; nine exports that upstream tags `@internal` are imported at about 310
sites; sixteen defects were found in passing.

The findings were then implemented the same day: see
[implementation.md](./optimal-use-review/implementation.md) for what landed, what was skipped and
why, and what is still open.

## What was run

See the dated entry in [the package contract](../../release-package.md) for the checks that were
executed on the final tree, with counts. Everything in the audit reports is source reading unless
a report says otherwise; reviewers ran no suites.

## Contents

| Path | What it is |
| --- | --- |
| [inventory](./inventory) | Export inventories for alpha.16 and 10.0.0 and their diff from `scripts/upstream/*`; symbol maps; the import census |
| [audit](./audit) | Five read-only audits of the workaround register against 10.0.0 and one of the kepler example against deck.gl alpha.3 |
| [streams](./streams) | Final messages of the implementation streams |
| [scripts](./scripts) | The symbol checks, the math.gl codemod, the manifest bump and the trial typecheck configuration generator |
| [deck-core-patch-proposal](./deck-core-patch-proposal) | Unapplied hardening of the deck.gl core picking patch |
| [optimal-use-review](./optimal-use-review/README.md) | Ten reviewed and refuted area reports (2026-11-30) on what can be stripped back to published luma.gl, where published operations are used at more cost than needed, and what belongs upstream |
