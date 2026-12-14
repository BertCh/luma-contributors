# Travel time from a selected network node

`NetworkReachability` runs the directed shortest-cost search from one origin.
`ReachabilityMap` draws the nodes with Deck's React scatterplot layer. Click any
node to move the origin. Drag the budget slider to recolor the existing costs
without running another search.

```tsx
import * as React from 'react';
import {Analysis, AnalysisDeckGL} from '@luma-contributors/react/core';
import {NetworkReachability, ReachabilityMap} from '@luma-contributors/react/network';

// Example walking times in minutes. The path via node 1 beats the direct edge to 2.
const network = {
  offsets: new Uint32Array([0, 2, 4, 6, 7]),
  neighbors: new Uint32Array([1, 2, 0, 2, 1, 3, 2]),
  weights: new Float32Array([2, 9, 2, 3, 3, 4, 4])
};
const positions = new Float32Array([
  -87.636, 41.880, -87.634, 41.881, -87.631, 41.882, -87.628, 41.880
]);
const initialViewState = {longitude: -87.632, latitude: 41.881, zoom: 15};

export function WalkingTimes() {
  const [startNode, setStartNode] = React.useState(0);
  const [minutes, setMinutes] = React.useState(5);
  return (
    <Analysis>
      <label>
        Walk up to {minutes} minutes
        <input type="range" min={1} max={12} value={minutes}
          onChange={event => setMinutes(event.currentTarget.valueAsNumber)} />
      </label>
      <NetworkReachability network={network} startNode={startNode}>
        {({result, error}) => (
          <>
            <div style={{height: 400, position: 'relative'}}>
              <AnalysisDeckGL
                initialViewState={initialViewState} controller retainAnalysis={result?.retain}>
                {result && (
                  <ReachabilityMap result={result} positions={positions}
                    maximumCost={minutes} radius={7} onSelect={setStartNode} />
                )}
              </AnalysisDeckGL>
            </div>
            {error && <p role="alert">{error.message}</p>}
          </>
        )}
      </NetworkReachability>
    </Analysis>
  );
}
```

The origin is gold. Teal through dark blue covers zero through the inclusive
budget. Gray includes both over-budget and unreachable nodes. The map draws
points only. Use `await result.readCost(node)` to inspect one node and
distinguish a finite travel time from positive infinity.

## Data and execution

- Use a complete, explicitly sized CSR network with at least one node and
  one edge slot. Supply nondecreasing uint32 offsets beginning at zero.
  Outgoing edges of node `i` occupy slots from `offsets[i]` up to but excluding
  `offsets[i + 1]`. Each slot pairs one uint32 target with one float32
  nonnegative travel cost. List both directions for two-way travel. Supply
  a packed longitude and latitude pair per node, in the same order.
- Keep typed arrays stable and replace changed columns. The session uploads
  host topology once. For existing GPU data, supply packed `Buffer` columns
  with `STORAGE` usage and a `VERTEX` position buffer on the same device as
  Deck. The caller keeps these buffers alive. This also avoids position
  uploads when a layer remounts. Validate the network at its source,
  including any producer capacity or loss flags. The session checks column
  sizes and trusts the CSR contents without scanning or downloading them.
- `useNetworkReachability({network, startNode})` exposes the same pipeline
  state as the render prop. Call `run()` after writing new costs to a
  borrowed GPU weight buffer. A change of origin writes one uint32. The
  compiled `GPUNetworkReachability` graph reuses topology, scratch space and
  results. Every run reads one convergence word. The default round budget
  assumes a grid-like network. For long chains, increase
  `maximumIterations` (1–1024). A search that runs out of rounds rejects
  before returning any truncated costs.
- Use `result.costs` directly as a float32 storage column in other analyses
  on the same device. Pass `result.revision` to downstream consumers so they
  refresh after a search reuses the same buffer, even at the same origin.
  An obsolete `readCost` rejects. Check `result.isCurrent()` before displaying
  the response. `ReachabilityMap` retains storage until Deck retires the
  layer and appends `-analysis-reachability` to its Deck layer ID. When the
  producer can retire before Deck’s native React commit, pass the stable
  `result.retain` to `AnalysisDeckGL` as `retainAnalysis`. Custom renderers can call
  `const release = result.retain()` on
  attachment and `release()` on detachment. This keeps the allocation live
  without preserving previous values.
- Outside React use `await createNetworkReachabilitySession(device, {network})`,
  await each `session.run(startNode)` and call `session.destroy()` in
  `finally`. The same setup and numeric input work with
  `usePipeline(networkReachabilityPipeline, setup, startNode)`.
