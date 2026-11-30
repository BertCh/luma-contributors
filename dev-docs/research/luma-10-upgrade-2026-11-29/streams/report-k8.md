Fixed both hover regressions in stream k8. The installed deck.gl 10.0.0-alpha.3 picker emits a leave with `picked: false`, `index: -1`, and no viewport. I verified both defects against that path. The audit’s controller finding also held: Deck merges partial props and applies the top-level controller to the first view.

- [flowmap-gpu-layer.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/flowmap-gpu-layer.ts:260) preserves misses and reuses a cached object only for a hit with the same source ID, rendered data, and index. A miss immediately clears the highlight and cache. Pending results cannot restore stale hover state.
- [split-deck-props.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/split-deck-props.ts:57) tracks hover ownership per Deck props object so it survives callback replacement. A viewportless leave goes to the last hovered pane and clears ownership.
- [flowmap-gpu-layer-picking.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/flowmap-gpu-layer-picking.node.spec.ts:69) covers cache matching, miss preservation, immediate cleanup, and pending hover and click results.
- [split-deck-props.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/split-deck-props.node.spec.ts:88) covers secondary-pane leave after callback replacement, ownership reset, and a subsequent primary-pane leave.

**Checks passed**

- `node node_modules/typescript/bin/tsc -p .typecheck/k8/tsconfig.json`
- `yarn vitest run --project node modules/kepler/test/split-deck-props.node.spec.ts modules/kepler/test/flowmap-gpu-layer-picking.node.spec.ts modules/kepler/test/deck-hover-leave.node.spec.ts` — 10 tests across 3 files.

**Lead browser and GPU checks**

From the example directory, run `node scripts/flow-h3-picking.mjs` for endpoint and cluster picking, `node scripts/views.mjs` for Dual and Swipe hover routing, and `node scripts/tooltip-compare-legend.mjs` for a genuine canvas exit. The exact combined case needs a browser check: hover in the secondary pane, move directly outside the canvas, and verify that the secondary hover clears.

There is no dedicated headless spec for these callbacks. The adjacent GPU picking smoke spec is `modules/kepler/test/gpu-layers/gpu-vector-selection.spec.ts`. Browser and GPU verification remains pending. No code changes are needed outside the owned files.