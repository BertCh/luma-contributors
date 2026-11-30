Stream k11 is implemented. The scoped typecheck passed, and all 23 Node tests passed. GPU and browser validation is pending.

### Changes

- [scenegraph-resident-layer.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/scenegraph-resident-layer.ts:242) removes the `getShaders()` override that appended duplicate PBR dependencies. Deck alpha.3’s WebGPU wrapper inherits `areaLighting`, `ibl`, and `pbrScene` from luma.gl 10.0.0. WebGL uses that material directly.
- [gpu-trip-marker-layer.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/gpu-layers/layers/gpu-trip-marker-layer.ts:88) removes the same duplicate registration and inherits Deck’s shader selection.
- [globe-basemap-polygon.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/globe-basemap-polygon.node.spec.ts:65) replaces the crash assertion for the original z0 square with area checks. The installed native `1/72` grid completed and preserved total area within floating-point tolerance, with 1,791 zero-area pieces. The `1/128` grid produced 16,384 equal-area cells whose areas sum to exactly 1. The spec also covers both scenegraph sublayers and checks that each PBR dependency appears once for WebGPU PBR, WebGPU flat, and WebGL PBR.

The installed code confirmed the audit’s contracts for scenegraph attributes, animation, picking, depth formats, shadow shader anchors, and globe subdivision. The historical `null.pos` crash remains unverified. Outside the owned files, the comment in [globe-basemap-polygon-layer.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/globe-basemap-polygon-layer.ts:8) still describes the z0 crash in the present tense and should reflect the installed cutter’s behavior.

### Checks run

- `node node_modules/typescript/bin/tsc -p .typecheck/k11/tsconfig.json` passed before and after the edits.
- `yarn vitest run --project node modules/kepler/test/globe-basemap-polygon.node.spec.ts` initially exposed a missing default shader module list in the test fixture. After correcting the fixture, all six new cases detected duplicates before the production edits.
- `yarn vitest run --project node modules/kepler/test/globe-basemap-polygon.node.spec.ts modules/kepler/test/globe-basemap-tiles.node.spec.ts modules/kepler/test/scenegraph-resident-loading.node.spec.ts modules/kepler/test/trip-marker-model.node.spec.ts` passed all 23 tests across four files.

### GPU and browser checks for the lead

- Headless specs `modules/kepler/test/globe-basemap-fill.spec.ts` and `modules/kepler/test/gpu-layers/wgsl-shadow-scenegraph.spec.ts`.
- Example drivers `examples/deck/kepler-compute/scripts/native-scenegraph.mjs`, `examples/deck/kepler-compute/scripts/trip-markers.mjs`, and `examples/deck/kepler-compute/scripts/globe-tiles.mjs`. The globe driver can skip when the live tile server is unreachable.