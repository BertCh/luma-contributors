# Deck core picker patch proposal

The diff is relative to the installed, already patched @deck.gl/core 10.0.0-alpha.3. Both files in the diff are inputs for regenerating the Yarn patch. Carry the same changes into any CommonJS, WebGL-only and development bundles that the existing patch supports.

The async ID draw snapshots the effective data reference of each leaf and its composite ancestors. A hit can move to a matched live layer only if the sampled data references and composite chain still match. Both point readbacks and rectangle reads use this check before resolving the feature object. It follows Deck's data identity contract for replacements. In-place edits that retain the same data reference do not have a reliable generation marker here.

Keep the sync and async early no-hit paths, the cursor's `info.picked` check, and the live draw filtering in the existing patch. The async no-hit and ordinary hover paths resolve callback layers through the live instances. The point-depth loop restores every affected live layer in `finally`, including when a later readback rejects.

## Regression tests for the regenerated patch

Use the installed ESM DeckPicker and the draw/readback fixture in `modules/kepler/test/deck-editor-picking-lifecycle.node.spec.ts`. Keep its existing assertions and run the new cases against the current install first.

| Case | Fixture and assertion | Behavior with the current patch |
| --- | --- | --- |
| Same ID, changed data during ID read | Return an encoded row from the first draw. In the read callback, make the drawn stroke's `getCurrentLayer()` return a replacement with the same ID, a new `props.data` array and separate spies. Expect no hit, no feature callback, no second draw and no disabled index on either instance. | The existence guard accepts the successor and then resolves and disables the row on the captured stroke. |
| Same ID, changed data during Z read | Use a float depth framebuffer and `unproject3D: true`. Transfer the stroke to a same-ID layer with new data during the second read. Expect no hit, no sampled depth in `emptyInfo`, and no disabled index. Also repeat with a changed parent data reference and a shared child data reference. | The second existence guard still accepts the old ID and depth. |
| Same ID and unchanged data during ID read | Transfer to a same-ID layer keeping the data array and instrument both instances. Expect the hit, feature callback and temporary exclusion on the replacement only. Confirm a subsequent draw uses the replacement and its exclusions are restored once. | The hit and exclusion use the outdated layer even though redraw and restore find the replacement. |
| Rectangle read across replacement | Run the same changed-data and shared-data cases through `pickObjectsAsync`, using a pick rectangle that supplies one encoded row. Expect an empty result for changed data and a single hit on the replacement for shared data. | Both cases resolve on the outdated layer. |
| Previous-hover callback | Seed `lastPickedInfo` with the old stroke ID/index, use `mode: 'hover'`, and return a miss while replacing the stroke. Expect one `picked: false` result referencing the current layer, current auto-highlight clearing, and no call on the old layer. Pass the result to `Deck._applyHoverCallbacks` as in `deck-hover-leave.node.spec.ts` and assert the current layer receives the leave and the cursor is clear. Repeat with finalization and expect the bookkeeping to clear with no layer callback. Also exercise the async zero-viewport branch with the stale layer list. | The stale list supplies the old layer for the callback, including after finalization. |
| Rejected second depth iteration | First return a hit with requested depth 2 and verify its row is excluded. Replace the stroke with a matched live instance after the next draw, then reject the read with a sentinel error. Expect the same error, one call to restore on the live stroke and none on the old stroke. Have a retry return the same row to show it is pickable again. | An exception bypasses restoration. |

The published alpha.3 color decoder derives the numeric index from encoded bytes. The generation guard is applied before `getPickingInfo`, depth drawing for a hit, and exclusion. Changing the decoder API or tracking mutable in-place data would require changes beyond the two proposed files.
