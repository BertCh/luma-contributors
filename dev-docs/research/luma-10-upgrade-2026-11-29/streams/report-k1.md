Ported Kepler’s distance fog, surface fog, and screen-space shadow fallback to luma.gl 10.0.0 `EffectRenderer`.

- Wrapped each fog shader module in a single `sample` pass, preserving its WGSL, typed uniforms, and depth binding. [effects-wgsl-fog-passes.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/effects-wgsl-fog-passes.ts:151)
- Wrapped the screen-space shadow shader the same way, preserving its ray march and uniforms. [effects-wgsl-shadow-pass.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/effects-wgsl-shadow-pass.ts:124)
- Wired `WgslFogEffect` to pass scene depth and live uniforms to `renderToTexture`. The existing presenter still selects the target and submits in the same frame. Cleanup destroys the renderer and its intermediate resources. [effects-wgsl-effects.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/effects-wgsl-effects.ts:141)
- Updated the fog Node spec to inspect the modules through their definitions. Updated the raster spec’s depth diagnostic to describe Deck’s current behavior. All assertions retain their original conditions. [effects-wgsl-basemap-tile3d.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/effects-wgsl-basemap-tile3d.node.spec.ts:39) · [raster-wgsl.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/raster-wgsl.spec.ts:53)

**Checks**

- `node node_modules/typescript/bin/tsc -p .typecheck/k1/tsconfig.json` passed for the three source files and both Node specs. The pre-change run, captured with `> /private/tmp/luma-k1-tsc-before.log 2>&1`, reported only the three removed API imports.
- `yarn vitest run --project node modules/kepler/test/effects-wgsl-basemap-tile3d.node.spec.ts modules/kepler/test/effects-wgsl-shadow-map.node.spec.ts` passed all 10 tests.

**GPU verification for the lead**

Run `yarn vitest run --project headless modules/kepler/test/raster-wgsl.spec.ts` to verify the distance-fog draw samples Deck’s scene depth. The example’s `tile3d-effects.mjs` smoke test exercises both fog variants, and `effects-shadow-map.mjs` checks that the fallback stands down when a real shadow map draws. GPU execution of the screen-space fallback itself remains unverified.

**Outside K1**

For chained-effect parity, restore scene-only depth allocation in the Deck alpha.3 integration. The installed Deck renderer allocates depth on both swap buffers, but only buffer 0 receives scene depth. A later effect can therefore see a depth attachment on buffer 1 and sample it even though it contains no scene depth. [Deck renderer](/Users/robertchristie/Documents/GitHub/luma-contributors/node_modules/@deck.gl/core/dist/lib/deck-renderer.js:114)