Fixed a pre-existing double normalization in resident GPU hover highlights. The installed luma.gl 10.0.0 and deck.gl 10.0.0-alpha.3 modules both sent `[255, 128, 0, 128]` to the shader as `[1, 0.5019607843, 0, 0.5019607843]`. The object ID reached its separate uniform as `[255, 128, 0]` in bytes. The alpha.1 wrapper already delegated RGBA normalization to luma.gl.

- [gpu-highlight.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/gpu-layers/layers/gpu-highlight.ts:14) now blends directly from `picking.highlightColor`. The ID comparison still normalizes the byte-encoded object ID.
- [aggregation-hover.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/aggregation-hover.ts:9) already supplies byte RGBA. The probe confirmed `[255, 255, 255, 60]` reaches the shader as `[1, 1, 1, 0.2352941176]`, so this file needed no edit.
- [gpu-highlight.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/gpu-layers/gpu-highlight.node.spec.ts:89) now checks the installed uniform values and executes the shared WGSL on the CPU. A matching ID and both ends of an inclusive feature range produce `[0.841002, 0.481696, 0.119249, 0.626471]` over the test base color. Both blend tests reproduced the bug before the fix.

**Checks**

- `node --input-type=module` with a `ShaderInputs` probe on stdin — confirmed the values above, including Deck’s normalized-highlight input with byte IDs.
- `node node_modules/typescript/bin/tsc -p .typecheck/k9/tsconfig.json` — passed.
- `yarn vitest run --project node modules/kepler/test/gpu-layers/gpu-highlight.node.spec.ts modules/kepler/test/aggregation-scale-lookup.node.spec.ts` — 16 passed.

**GPU and browser follow-up for the lead**

- Under `modules/kepler/test/gpu-layers/`, run `wgsl-shadow-polygon-sides.spec.ts` for the enabled range path, plus `gpu-polygon-extrusion.spec.ts`, `gpu-path-joins.spec.ts`, `gpu-scatterplot-outline.spec.ts`, `gpu-line-gradient.spec.ts`, `gpu-mesh-column-layer.spec.ts`, and `gpu-mesh-icon-layer.spec.ts`.
- Under `examples/deck/kepler-compute/scripts/`, run `tooltip-compare-legend.mjs` for resident hover, `geojson-vertical.mjs` for multipart geometry, `arc-line.mjs` for arcs, lines, and arrowheads, and `aggregation-stats.mjs` for extruded grid and hexagon rendering. Run `h3-precision-highlight.mjs` with an extruded H3 layer loaded.
- GPU pixel confirmation is pending. Check the visible blend on a single picked ID and across all primitives of a multipart feature. No changes outside the owned files are needed for k9.