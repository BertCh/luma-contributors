Implemented k7’s WebGPU effect migration. Both audit findings were confirmed against the installed packages. Deck alpha.3 stores `definition` and reads nested render inputs. Kepler still passes a legacy shader module and flat parameters, and reads `.module.propTypes` to initialize defaults and build controls.

- [effects-webgpu-policy.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/effects-webgpu-policy.ts) checks WGSL on shared passes and fragment fallbacks. It maps Kepler’s 15 known image effects to published definitions, forwards live uniform edits, and rejects unsupported legacy shapes with a reason.
- [app-services.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/app-services.ts:195) installs a Deck prototype getter scoped to Kepler’s known legacy image effects and wires the adapter alongside the existing fog and shadow replacements.
- [editor-dash-extension.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/editor-dash-extension.node.spec.ts:34) checks definition-backed WGSL admission and disabled-effect notification deduplication.
- [effects-webgpu-policy.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/effects-webgpu-policy.node.spec.ts) exercises the final filter and the installed Kepler factory, including Hue & Saturation defaults and edits and Triangle Blur’s distinct pass directions.

**Checks**

- `node node_modules/typescript/bin/tsc -p .typecheck/k7/tsconfig.json` exited 2. All diagnostics were TS2686 in imported example TSX files because the root config selects classic JSX.
- `node node_modules/typescript/bin/tsc -p .typecheck/k7/tsconfig.json --jsx react-jsx` passed with the example’s JSX setting.
- `yarn vitest run --project node modules/kepler/test/editor-dash-extension.node.spec.ts modules/kepler/test/effects-webgpu-policy.node.spec.ts modules/kepler/test/effects-wgsl-basemap-tile3d.node.spec.ts modules/kepler/test/effects-wgsl-shadow-map.node.spec.ts` passed all 19 tests.

**GPU and browser handoff**

Run `modules/kepler/test/raster-wgsl.spec.ts` and the five non-Node `wgsl-shadow*.spec.ts` files under `modules/kepler/test/gpu-layers/`. Run `node examples/deck/kepler-compute/scripts/tile3d-effects.mjs` and `node examples/deck/kepler-compute/scripts/effects-shadow-map.mjs` against the running example. Those drivers cover fog and shadow. In the browser, also add Hue & Saturation and verify that a nondefault slider edit changes the rendered image.

Kepler’s stock video-export modal builds a separate Deck effect list that bypasses the map host filter. That path needs the same image-effect adaptation before handing effects to Deck. Its browser behavior remains unverified.