Implemented the editor picking and gesture fixes for deck.gl 10.0.0-alpha.3. The scoped typecheck passed, and all 42 Node tests passed.

### Changes

| File | Change |
| --- | --- |
| `resident-editor-picking-extension.ts` | Removed duplicate feature-ID transport and highlight blending. Added an attribute-pass depth return that converts WebGPU raster depth to Deck’s unprojection range. The branch runs after native dash and invalid-ID discards. |
| `resident-editor-layer.ts` | Replays gestures through the editable layer’s active manager and recognized selection clicks through Deck’s manager. A target rebind invalidates pending input. Split-view fallback unprojects on the selected Mercator viewport’s elevated camera-target plane. |
| `resident-editor-picking.node.spec.ts` | Checks the assembled shader’s native ID output, single highlight blend, depth, and discard order. Replaced the old missing-ID assertion because alpha.3 now writes the ID itself. |
| `resident-editor-layer.node.spec.ts` and `resident-editor-gestures.node.spec.ts` | Cover manager routing, unowned pan propagation, target rebinding during readback, and elevated projection in the second viewport. |
| `deck-hover-leave.node.spec.ts` | Covers both early no-hit paths and verifies cursor and hover cleanup. The existing `deck-editor-picking-lifecycle.node.spec.ts` also passed. |
| `resident-editor-picking.spec.ts` | Adds a headless WebGPU round-trip test for a stroke’s feature ID and picked altitude. |

Installed alpha.3 source confirmed the native shader behavior, the elevated Mercator projection rule, and all three remaining core picker gaps. Editable-layers alpha.4 confirmed separate manager ownership for a custom target. I found no custom target configured in the example, so browser behavior for that configuration remains unverified. The async multi-pick adapter, native press snapshots, guide filtering, and editable-path width rewrite are still needed.

### Checks

- `node node_modules/typescript/bin/tsc -p .typecheck/k6/tsconfig.json` passed.
- `yarn vitest run --project node modules/kepler/test/resident-editor-picking.node.spec.ts modules/kepler/test/resident-editor-layer.node.spec.ts modules/kepler/test/resident-editor-gestures.node.spec.ts modules/kepler/test/deck-editor-picking-lifecycle.node.spec.ts modules/kepler/test/deck-hover-leave.node.spec.ts` passed all 42 tests. The initial run and a focused rerun with `yarn vitest run --project node modules/kepler/test/resident-editor-picking.node.spec.ts` exposed limitations in the CPU WGSL interpreter. The final run uses equivalent vector math and checks the assembled dash-discard order directly.

### Lead handoff

- Regenerate the Yarn patch using the [exact source and ESM diff](/Users/robertchristie/Documents/GitHub/luma-contributors/.typecheck/k6/core-patch-proposal.diff) and the [failing-then-passing Node test design](/Users/robertchristie/Documents/GitHub/luma-contributors/.typecheck/k6/core-patch-proposal.md). The proposal covers same-ID replacement, previous-hover callbacks, and restoration after rejected readback. It remains unapplied.
- Run `modules/kepler/test/resident-editor-picking.spec.ts` and `modules/kepler/test/gpu-layers/gpu-path-joins.spec.ts` on WebGPU. Run `views-editor-select.mjs`, `views.mjs`, `views-touch.mjs`, and `select-geometry.mjs` from `examples/deck/kepler-compute/scripts/` in the browser. GPU and browser verification remain pending.
- Remove the stale `resident-editor-layer.node.spec.ts` typecheck exclusion from `test/kepler-compute-example-specs.json`. The spec passes the scoped check.