var e={slug:`api/gpu-network/status-oracles`,title:`Network status and count checks`,html:`<h1 id="network-status-and-count-checks">Network status and count checks</h1>
<p>Counts and diagnostics have independent expectations in the network regression tests. A routing
reference supplies paths or distances; output capacity, pending work and input validity determine
the accompanying status words. The <code>*-status-oracles</code> specs use small enumerable fixtures and
poison GPU outputs before execution, so an unwritten zero word cannot satisfy a zero expectation.
Headless assertions require execution on a WebGPU device; a CPU result or successful typecheck
does not qualify the GPU implementation.</p>
<table>
<thead>
<tr>
<th>Operation</th>
<th>Fixture and expected diagnostics</th>
</tr>
</thead>
<tbody>
<tr>
<td>Alternative routes</td>
<td>A two-edge chain needs two edge examinations. After one, the second edge remains unexamined and <code>complete=0</code>. Construction reads the expansion getter once and retains that allowance through execution and repeated lowering. Two pending diamond prefixes require frontier capacity two.</td>
</tr>
<tr>
<td>K shortest paths</td>
<td>Three simple paths cost 2, 3 and 4. Round two must retain two spur proposals; candidate capacity one sets <code>candidateOverflow=1</code>. Accepting all three takes three Yen rounds.</td>
</tr>
<tr>
<td>Map matching</td>
<td>Forward fixes on one directed edge need one traversal entry. Reversing them forces a restart, <code>[edge, separator, edge]</code>, requiring three entries. <code>traversedEdges.status.overflow</code> depends on that requirement; final matched-row <code>status.overflow</code> remains zero because each fix has an output slot.</td>
</tr>
<tr>
<td>Matched edge volumes</td>
<td>Lists <code>[0,1,separator,2]</code> and <code>[0,1,2]</code> contain movements <code>0→1</code> twice and <code>1→2</code> once. Counts and incoming/outgoing totals are independent of scoring or routing. Input incompleteness propagates to both volume and transition diagnostics.</td>
</tr>
<tr>
<td>Analytics columns</td>
<td>An edge joining differently labelled nodes must change a label in the first component sweep. That sweep cannot certify unchanged labels. An isolated-node replay is stable.</td>
</tr>
<tr>
<td>Centrality</td>
<td>One local hop on an eight-edge chain leaves the last node unresolved. A zero-weight cycle is a separate reason from exhausting search or dependency rounds. <code>approximation</code> follows the requested sampling mode.</td>
</tr>
<tr>
<td>Cost tables</td>
<td>The directed chain <code>0→1→2</code> has six reachable ordered pairs, including the diagonal. One local hop finds five and leaves <code>(0,2)</code> unresolved. Output truncation and search exhaustion have separate flags.</td>
</tr>
<tr>
<td>Flow</td>
<td>Two parallel unit edges require two augmentations and two decomposed paths. Path capacity one retains one but reports two required paths. This truncation does not invalidate a completed solver. Invalid endpoints and an exhausted solver budget have different diagnostics.</td>
</tr>
<tr>
<td>Point routing</td>
<td>A required turn with edge costs 1 and 2 gives cost 3 and status 0 when complete. An invalid source gives status 1. Budget zero leaves the required turn unexamined and gives status 2, in both reference and scalable modes.</td>
</tr>
<tr>
<td>Network K</td>
<td>Two endpoint events and two directed copies of one road create four snapping candidates. Capacities one and three overflow; four fits. A six-node chain independently forces <code>[converged, limit]=[0,1]</code> at one local-hop round and <code>[1,0]</code> at eight.</td>
</tr>
<tr>
<td>Inhomogeneous network K</td>
<td>A valid length-4 edge and radii <code>[4,3]</code> give full diagnostic words <code>[0,16]</code>: only the second radius has invalid-order bit 16. Repairing to <code>[3,4]</code> clears both words. This fixture exercises the radius bit, not every nonzero diagnostic reason.</td>
</tr>
<tr>
<td>Network noding</td>
<td>An integer crossing needs four pieces/eight vertices. Capacity three retains three/six while requirements stay four/eight and overflow becomes one. One uncertifiable pair forces uncertainty one; replaying the exact crossing clears it.</td>
</tr>
<tr>
<td>Path extraction</td>
<td>Targets 2 and 0 in <code>0→1→2</code> need four node rows and two edge rows. Capacity truncates those counts; a walk bound of one suppresses the long path and raises candidate loss instead.</td>
</tr>
<tr>
<td>Reachability</td>
<td>A three-node zero-weight chain can have an unresolved predecessor. A two-node zero-weight cycle instead has zero unresolved predecessors but pending tie work after one hop: <code>[unresolved,converged,limit]=[0,0,1]</code>; two hops give <code>[0,1,0]</code>.</td>
</tr>
<tr>
<td>Service areas</td>
<td>Zero active rounds reach only the seed of <code>0→1→2</code>, with count one and status <code>[0,1]</code>, even after caller mutation; four one-hop rounds complete. On <code>0→1→2→3</code>, settled unit costs and one label hop give assignments <code>[0,0,NONE,NONE]</code>, parents <code>[NONE,0,NONE,NONE]</code>, count two and status <code>[0,1]</code>. On the zero-weight chain, one tie hop leaves two parents unresolved and status <code>[0,1]</code>; disabling predecessors skips that phase, returns all <code>NONE</code> on CPU and reports <code>[1,0]</code> after cost/label completion. CPU round budgets 268435455 and 268435456 both exhaust the three-node chain with costs <code>[0,1,2]</code>, count three and status <code>[1,0]</code>: only three cost hops are needed.</td>
</tr>
<tr>
<td>Structure</td>
<td>Exact SCC traversal reports <code>[converged=1, iterationCount=1, iterationLimitReached=0]</code>.</td>
</tr>
<tr>
<td>Time routing</td>
<td>For reverse-listed transitions <code>1→2</code>, then <code>0→1</code>, sweep one reaches node 1, sweep two reaches node 2, and sweep three certifies unchanged labels. A one-sweep budget therefore reports an incomplete result.</td>
</tr>
<tr>
<td>Travel-time percentiles</td>
<td>One-edge departure fixtures independently count reachable departures and check both words of every <code>[valid, converged]</code> pair, including <code>[1,0]</code> at zero budget.</td>
</tr>
</tbody>
</table>
<h2 id="traversal-and-continuation-budgets">Traversal and continuation budgets</h2>
<p>See <a href="/luma-contributors/docs/api/gpu-network/concepts#traversal-phases-limits-and-usable-results">traversal phases, limits and usable results</a>.
Alternative routes allows 1–10,000,000 examined CSR slots per query per encoding, including rejected
slots, and 1–65,536 simultaneous pending prefixes. <code>counts[query]</code> bounds its usable
cost/lexicographic-edge-ordered prefix; <code>complete</code> certifies the requested top-k result per query.
K-shortest retains its separate batch interruption status and cost-ordered certified prefix.</p>
<p>Centrality continuation has independent window and total budgets: <code>roundsPerStep</code> is 1–1,023 rounds
per submitted window (default 64), while <code>maximumIterations</code> is 1–4,294,967,294 rounds per phase per
pivot batch across all windows (default vertex count). Search, path counting and dependency phases
retain GPU state across windows. A boundary queue readback advances scheduling; it is not a new
whole-search allowance. <code>reset: false</code> (or 0) adds totals and merges diagnostics; aggregate
<code>iterationLimitReached</code> stays set through later successful batches until <code>reset: true</code> (or 1).
Per-pivot outputs are overwritten by each batch; do not change topology or pivots mid-batch.</p>
<p>The headless correctness fixtures are queued for device execution; this page does not claim a
fresh qualification run. <a href="/luma-contributors/docs/api/gpu-network/network-movement-benchmarks">Hardware measurements</a> record separate
host/device conditions and timings. Benchmarks establish neither correctness nor completion for
another graph, budget or device.</p>
<p>These checks preserve each operation's documented CPU/GPU numerical and scheduling differences.
Unused storage is asserted only where the output contract defines it. Compact counts remain the
authority for which rows a caller may consume.</p>`};export{e as default};