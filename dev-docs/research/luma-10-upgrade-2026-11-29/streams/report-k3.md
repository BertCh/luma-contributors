Both Kepler bitmap label runtimes now build private atlases through `@luma.gl/engine/text-fonts`. The installed 10.0.0 bitmap wrapper uses the same settings resolver, glyph measurement, and Canvas `fillText` path. Omitting `cacheKey` creates a fresh canvas and mapping, so a later runtime cannot extend either in place. Atlas coordinates and dimensions can differ from a warmed shared atlas because each runtime packs its own vocabulary.

- [label-runtime.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/label-runtime.ts:263) uses the uncached builder for resident point labels.
- [label-streamed-runtime.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/examples/deck/kepler-compute/src/label-streamed-runtime.ts:160) uses it for streamed point labels.
- [point-label-runtime.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/point-label-runtime.node.spec.ts:165) mocks the public builder and verifies a single build with no `cacheKey`.
- [label-collision-runtime.node.spec.ts](/Users/robertchristie/Documents/GitHub/luma-contributors/modules/kepler/test/label-collision-runtime.node.spec.ts:24) mocks the same public builder for the collision fixture.

**Verification**

- `yarn vitest run --project node modules/kepler/test/{point-label-runtime,point-label-binding,point-label-streamed-binding,label-collision-runtime,flow-location-labels}.node.spec.ts` passed all 18 tests across five files.
- `node node_modules/typescript/bin/tsc -p .typecheck/k3/tsconfig.json` exited 2 before and after the edits with the same five diagnostics. Two `GPUVector` fixtures lack `name`, one collision fixture omits viewport `width` and `height`, and two `Promise.withResolvers` calls require a newer TypeScript library. Resolving those diagnostics falls outside the atlas edits.

**Lead follow-up**

- Run `modules/kepler/test/gpu-layers/gpu-point-label-layer.spec.ts` in the headless project for native bitmap parity. Run `examples/deck/kepler-compute/scripts/label-streamed.mjs` against the example server for streamed rendering coverage. Browser verification remains pending.
- Mark **Private bitmap font atlas** as **retired** in the register. The row should state that both Kepler bitmap runtimes use the public `buildBrowserFontAtlas` without `cacheKey`, giving each runtime its own canvas and mapping with the same bitmap rasterization and glyph metrics. [Workaround register](/Users/robertchristie/Documents/GitHub/luma-contributors/dev-docs/upstream-workarounds.md:354)