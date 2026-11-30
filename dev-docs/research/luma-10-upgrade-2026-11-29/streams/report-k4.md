Ported the resident heatmap to deck.gl `10.0.0-alpha.3`. The scoped TypeScript check and all 14 Node tests pass. Browser GPU verification remains pending.

### Changes

- `resident-heatmap-layer.ts` now passes Deck’s color normalization flag through the palette cache and retains the 512×512 `rgba16float` target on devices where Deck would prefer `rgba32float`. The flat triangle uses Deck’s draw-time SUM domain calculation. The globe triangle uses the same metres-per-pixel scale, captured while Kepler’s Mercator density viewport is active. Density still submits in `preRender`, after selection and normalized weights are encoded. [Source](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/resident-heatmap-layer.ts)
- `resident-heatmap.node.spec.ts` covers the fixed texture format, palette reuse across equal ramps, changes to the color convention, flat SUM scaling, and globe reframing. The ordering test now enters through Deck’s `renderLayers`. [Spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/resident-heatmap.node.spec.ts)
- `heatmap-binding.node.spec.ts` now models render, filter, and blend support in its device fixture. Its admission and retirement assertions are unchanged. [Spec](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/heatmap-binding.node.spec.ts)

The recursive alpha.1-to-alpha.3 folder diff showed that Deck moved weight preparation to `renderLayers` and the mask effect, added clip and data-filter handling, and moved flat color-domain evaluation to draw time. The resident factory supplies an empty extension list and continues to use its GPU selection vector.

### Override call paths

| Overrides | Alpha.3 caller |
|---|---|
| `initializeState`, `finalizeState` | Deck’s `Layer._initialize` and `Layer._finalize`, respectively. |
| `_setupTextureParams`, `_setupAttributes` | `HeatmapLayer.initializeState`. |
| `_updateAttributes` | `AggregationLayer.updateState` and Deck’s `Layer._update`. |
| `_createWeightsTransform` | `HeatmapLayer._setupResources`, `updateShaders`, and `_updateHeatmapState`. |
| `_updateHeatmapState` | `HeatmapLayer.updateState`, inside Kepler’s density viewport swap in globe mode. |
| `_getChangeFlags`, `_updateColorTexture` | `HeatmapLayer._updateHeatmapState`. |
| `renderLayers` | `CompositeLayer._postUpdate`. |
| `_updateWeightmap` | Deck’s `HeatmapLayer.renderLayers` on flat maps, the resident `_updateHeatmapState` on globes, and Kepler’s globe-to-flat transition. Alpha.3’s mask effect also dispatches to this signature when a mask extension is present. |
| `isLoaded` | Deck’s composite readiness traversal and the example’s layer-readiness reporting. |

### Verification

- `node node_modules/typescript/bin/tsc -p .typecheck/k4/tsconfig.json` passed. The scope included both source files and all five heatmap specs.
- `yarn vitest run --project node modules/kepler/test/resident-heatmap.node.spec.ts modules/kepler/test/resident-heatmap-layers.node.spec.ts modules/kepler/test/heatmap-binding.node.spec.ts modules/kepler/test/heatmap-weight-scales.node.spec.ts` passed all 14 tests across four files.

For the lead, run `yarn test-headless modules/kepler/test/heatmap-binding.spec.ts`. With the Kepler example running, the GPU drivers are `node scripts/heatmap.mjs`, `node scripts/globe.mjs heatmap`, and `node scripts/globe-split-aggregates.mjs heatmap`, from `examples/deck/kepler-compute`.

**Outside K4:** Kepler’s unwrapped, nonresident globe heatmap still reads the removed `state.colorDomain` and bypasses the alpha.3 render path that triggers weight accumulation. That legacy subclass needs its own compatibility update. [Installed Kepler subclass](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@kepler.gl/layers/dist/esm/heatmap-layer/deck-heatmap-layer.js:765)