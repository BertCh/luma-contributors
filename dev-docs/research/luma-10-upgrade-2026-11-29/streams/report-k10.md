Implemented the k10 resolver and source-transform upgrade. The scoped typecheck passed, and all 48 Node tests passed across four specs.

### Changes by file

- [vite.config.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/vite.config.ts) maps the exact legacy `@math.gl/core` import to the public `@math.gl/core/matrix` entry, escapes literal dots in the Jenks and compression aliases, and shares the source transforms between the Vite optimizer and production build.
- Removed `compat/math-core.js`. Its deep-file re-export forwarded the same bindings that the public matrix entry provides.
- [kepler-compute-transform.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/kepler-compute-transform.ts) retains the editable WGSL picking-width correction and reports anchor drift. It also replaces Kepler’s call to the removed `ShaderAssembler.getDefaultShaderAssembler()` method with fragment hook registration through Deck’s public GLSL assembler.
- [kepler-compute-transform.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/kepler-compute-transform.node.spec.ts) checks all alias targets from the example directory, Vite browser ESM resolution in serve and build mode, all six installed rewrite targets, the compression exports, picking-width placement, and raster GLSL assembly.

The audit’s coordinate-system, globe cull, 3D tiles, and filter rewrite anchors all matched the installed ESM sources. Vite selected editable-layers ESM in both modes, and the installed Deck shader confirmed that the first billboard branch is outside the width variable’s scope. The CommonJS bundle also contains the old anchor and remains outside the editable rewrite’s coverage. The luma alias targets, nested Arrow 21.2 browser entry, and both generations of compression exports resolved.

### Checks

Both commands passed on Node 22.23.4.

```sh
node node_modules/typescript/bin/tsc -p .typecheck/k10/tsconfig.json
yarn vitest run --project node modules/kepler/test/kepler-compute-transform.node.spec.ts modules/kepler/test/host-table-bridge.node.spec.ts modules/kepler/test/kepler-globe-label-cull.node.spec.ts modules/kepler/test/tile3d-pass-attachments.node.spec.ts
```

### Lead verification

Workspace bundling and GPU execution remain unverified.

- **Headless specs under `modules/kepler/test/`** — `gpu-layers/gpu-path-joins.spec.ts`, `gpu-layers/gpu-point-label-layer.spec.ts`, `gpu-layers/wgsl-shadow-scenegraph.spec.ts`, `raster-wgsl.spec.ts`, `native-time-histogram.spec.ts`, and `native-numeric-histogram.spec.ts`.
- **Browser drivers under `examples/deck/kepler-compute/scripts/`** — `smoke.mjs`, `select-geometry.mjs`, `globe-label-collision.mjs`, `tile3d-effects.mjs`, `raster-tiles.mjs`, `native-arrow-stream.mjs`, `native-linked-filters.mjs`, `native-numeric-charts.mjs`, and `standalone-html-export.mjs`. Exercise a native dashed editor stroke directly because `tile3d-effects.mjs` skips that interaction.

The [example README](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/README.md:7) still needs the new dependency versions, Deck patch reference, and math.gl Arrow entry. The effects stream owns the separately confirmed mismatch between Kepler’s legacy effect values and Deck alpha.3’s definition-based constructor and nested uniforms.