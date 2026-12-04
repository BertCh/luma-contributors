import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,n,t as r}from"./optimization-cost-completeness-CkkoCVDP.js";import{d as i,h as a,n as o,t as s}from"./construction-snapshot-DoJVhTks.js";import{n as c,t as l}from"./network-optimization-bindings-BSRseo5d.js";import{s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as d,r as f,t as p}from"./network-optimization-status-CyhA5_V_.js";import{n as m,t as h}from"./facility-score-reduction-CVLIiT6V.js";import{C as g,O as _,_ as v,j as y,v as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as x}from"./wgsl-common-BKrfDSni.js";import{n as S}from"./define-run-CmSjKmXo.js";import{a as C,c as w,i as T,l as E,n as D,s as O}from"./access-D1nF2LEq.js";import{r as k}from"./display-Bh6QGL9b.js";import{p as A,v as j}from"./roads-B18-dw0U.js";import{Ku as M}from"./entry-preview-BpX85BBF.js";function N(e){let t=o(e,[`id`,`operation`,`facilityCount`,`selectCount`,`costs`,`costsComplete`,`costLimit`,`demand`,`capacities`,`threshold`,`maximumCandidates`,`output`]),n=o(t.output,[`selectedFacilities`,`assignments`,`objective`,`summary`,`status`]),r=n.status;return Object.freeze({...t,output:Object.freeze({...n,...r?{status:s(r,[...new Set([...Object.keys(r),`complete`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`])])}:{}})})}var P=1048576,F=4,I=65536,L=7,R=`
struct ShiftedDemand {
  word: u32,
  low: u32,
  high: u32,
}

fn shiftDemand(bits: u32) -> ShiftedDemand {
  let exponent = bits >> 23u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let word = shift / 32u;
  let offset = shift % 32u;
  let low = significand << offset;
  let high = select(0u, significand >> ((32u - offset) % 32u), offset != 0u);
  return ShiftedDemand(word, low, high);
}

fn exactLoadFits(candidate: u32, facility: u32, capacityBits: u32, demandStart: u32) -> bool {
  var total: array<u32, 9>;
  let capacity = shiftDemand(capacityBits);
  var code = candidate;
  for (var row = 0u; row < DEMAND_COUNT; row++) {
    let assignedFacility = code % FACILITY_COUNT;
    code /= FACILITY_COUNT;
    if (assignedFacility != facility) { continue; }
    let weight = shiftDemand(demand[demandStart + row] & 0x7fffffffu);
    let previousLow = total[weight.word];
    total[weight.word] = previousLow + weight.low;
    var addend = weight.high + u32(total[weight.word] < previousLow);
    for (var nextWord = weight.word + 1u; nextWord < 9u && addend != 0u; nextWord++) {
      let previous = total[nextWord];
      total[nextWord] = previous + addend;
      addend = u32(total[nextWord] < previous);
    }
  }
  for (var remaining = 9u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    let capacityWord = select(0u, capacity.low, word == capacity.word) |
      select(0u, capacity.high, word == capacity.word + 1u);
    if (total[word] != capacityWord) { return total[word] < capacityWord; }
  }
  return true;
}
`,z=class{id;props;candidateCount;estimatedCommandNodeCount;constructor(r){r=N(r),this.id=r.id??`network-facility-optimization`,this.props=r;let{id:i}=this;n(i,r);let a=V({operation:r.operation,facilityCount:r.facilityCount,demandCount:r.demand.length},i);v(i,`facilityCount`,r.facilityCount,a.minimumFacilityCount,16),r.selectCount===void 0?e(i,r.operation===`backup-coverage`,`selectCount may be omitted only for backup-coverage`):v(i,`selectCount`,r.selectCount,r.operation===`p-dispersion`?2:1,r.facilityCount),_(i,`demand rows`,r.demand.length,64),this.candidateCount=a.candidateCount,_(i,`candidate count (facilityCount ** demand rows for capacitated-p-median, else 2 ** facilityCount)`,this.candidateCount,P),v(i,`maximumCandidates`,r.maximumCandidates??this.candidateCount,0,P);let o=Math.min(this.candidateCount,r.maximumCandidates??this.candidateCount),s=Math.max(1,Math.min(o,I)),l=0;for(let e=s;e>1;e=Math.ceil(e/64))l+=2;this.estimatedCommandNodeCount=2+Math.ceil(Math.max(o,1)/s)*(2+l)+Number(Object.values(t(r.output.status)??{}).some(Boolean))+Number(!!r.output.status?.complete),b(i,this.estimatedCommandNodeCount);for(let e of[r.costs,r.demand,r.capacities,r.threshold,r.output.objective])y(e,[`float32`],this.id);for(let e of[r.output.selectedFacilities,r.output.assignments,r.output.summary])e&&y(e,[`uint32`],this.id);e(i,r.costs.length===r.facilityCount*(r.operation===`p-dispersion`?r.facilityCount:r.demand.length),`costs must hold facilityCount times demand rows (facilityCount squared for p-dispersion)`),e(i,r.capacities.length===r.facilityCount,`capacities must hold facilityCount rows`),e(i,r.threshold.length===1,`threshold must hold one row`),e(i,r.output.selectedFacilities.length===r.facilityCount,`output.selectedFacilities must hold facilityCount rows`),e(i,r.output.assignments.length===r.demand.length,`output.assignments must hold one row per demand row`),e(i,r.output.objective.length===1,`output.objective must hold one row`),e(i,r.output.summary.length===F,`output.summary must hold ${F} rows`);let u=[r.output.selectedFacilities,r.output.assignments,r.output.objective,r.output.summary];f(i,[...u,...[r.output.status?.complete].filter(e=>e!==void 0)],t(r.output.status)),c(this.id,B(r.output),[r.costs,r.demand,r.capacities,r.threshold,...[r.costsComplete,r.costLimit].filter(e=>e!==void 0)])}getCommandNodes(e){let{id:n,props:o,candidateCount:s}=this,c=Math.min(s,o.maximumCandidates??s),d=o.operation===`capacitated-p-median`,f=o.operation===`p-dispersion`,_=Math.max(1,Math.min(c,I));g(e.device,n,`candidate scores`,_*16,`reduce maximumCandidates`),g(e.device,n,`facility control state`,28,`request a larger device binding limit`);for(let t of[o.costs,o.demand,o.capacities,o.threshold,...B(o.output)])g(e.device,n,`input/output aligned binding range`,a(t).size,`reduce facilityCount, demand rows or the alignment prefix`);l(e,n,{costs:o.costs.length?o.costs:void 0,demand:o.demand.length?o.demand:void 0,capacities:o.capacities,threshold:o.threshold,selectedFacilities:o.output.selectedFacilities,assignments:o.output.assignments.length?o.output.assignments:void 0,objective:o.output.objective,summary:o.output.summary,...o.output.status,costsComplete:o.costsComplete,costLimit:o.costLimit});let v=i(e,`${n}-${o.operation}-state`,`uint32`,L),y=i(e,`${n}-${o.operation}-scores`,`uint32`,_*4),b=`const FACILITY_COUNT: u32 = ${o.facilityCount}u;
const DEMAND_COUNT: u32 = ${o.demand.length}u;
${x}`,S=o.demand.length?o.demand:i(e,`${n}-empty-demand-input`,`float32`,1),C=o.costs.length?o.costs:S,w=o.output.assignments.length?o.output.assignments:i(e,`${n}-empty-assignments`,`uint32`,1),T=[{name:`costs`,view:C,type:`f32`,access:`read`},{name:`demand`,view:S,type:d?`u32`:`f32`,access:`read`},{name:`capacities`,view:o.capacities,type:d?`u32`:`f32`,access:`read`},{name:`threshold`,view:o.threshold,type:`f32`,access:`read`}],E=[u(e,{id:`${n}-initialize`,operation:`GPUNetworkFacilityOptimization`,variant:`initialize`,invocationCount:1,workgroupSize:2,bindings:[...T,{name:`state`,view:v,type:`u32`,access:`read_write`}],declarations:b,body:`state[stateOffset] = 0u;
  state[stateOffset + 1u] = 0xffffffffu;
  state[stateOffset + 2u] = 0xffffffffu;
  state[stateOffset + 3u] = 0xffffffffu;
  state[stateOffset + 4u] = 0u;
  state[stateOffset + 5u] = 0u;
  state[stateOffset + 6u] = 0u;
  for (var row = 0u; row < DEMAND_COUNT; row++) {
    ${d?`if (demand[demandOffset + row] > 0x7f7fffffu && demand[demandOffset + row] != 0x80000000u) { return; }`:`if (!isFiniteValue(demand[demandOffset + row]) || demand[demandOffset + row] < 0.0) { return; }`}
  }
  ${d?`for (var facility = 0u; facility < FACILITY_COUNT; facility++) { let capacityBits = capacities[capacitiesOffset + facility]; if (capacityBits > 0x7f7fffffu && capacityBits != 0x80000000u) { return; } }`:``}
  ${!d&&!f?`if (!isFiniteValue(threshold[thresholdOffset]) || threshold[thresholdOffset] < 0.0) { return; }`:``}
  for (var entry = 0u; entry < ${o.costs.length}u; entry++) {
    let cost = costs[costsOffset + entry];
    if (cost < 0.0 || (bitcast<u32>(cost) & 0x7fffffffu) > 0x7f800000u) { return; }
  }
  ${f?`for (var first = 0u; first < FACILITY_COUNT; first++) { for (var second = 0u; second < FACILITY_COUNT; second++) { if (costs[costsOffset + first * FACILITY_COUNT + second] != costs[costsOffset + second * FACILITY_COUNT + first]) { return; } } }`:``}
  state[stateOffset + 5u] = 1u;`})];for(let t=0;t<Math.ceil(Math.max(c,1)/_);t++){E.push(u(e,{id:`${n}-score-${t}`,operation:`GPUNetworkFacilityOptimization`,variant:o.operation,invocationCount:_,bindings:[...T,{name:`state`,view:v,type:`u32`,access:`read`},{name:`scores`,view:y,type:`u32`,access:`read_write`}],declarations:d?`${b}\n${R}`:b,body:`let offset = scoresOffset + index * 4u;
  scores[offset] = 0xffffffffu; scores[offset + 1u] = 0xffffffffu;
  scores[offset + 2u] = 0xffffffffu; scores[offset + 3u] = 0u;
  let candidate = state[stateOffset] + index;
  if (candidate >= ${c}u || state[stateOffset + 5u] == 0u) { return; }
  var mask = candidate; var score = 0.0; var feasible = true;
  ${d?`mask = 0u; var code = candidate; var used: array<f32, ${o.facilityCount}>;
  var exactMask = 0u;
  for (var row = 0u; row < DEMAND_COUNT; row++) {
    let facility = code % FACILITY_COUNT; code /= FACILITY_COUNT;
    let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
    let weightBits = demand[demandOffset + row] & 0x7fffffffu;
    if (weightBits == 0u) { continue; }
    mask |= 1u << facility;
    let weight = bitcast<f32>(weightBits);
    // 64 terms of at most 2^121 cannot overflow. Handle larger terms and
    // subnormals directly from their bits, independent of float denormal handling.
    if (weightBits < 0x00800000u || weightBits > 0x7c000000u) {
      exactMask |= 1u << facility;
    } else {
      used[facility] += weight;
    }
    if (!isFiniteValue(cost)) { feasible = false; }
    score += weight * cost;
  }
  if (countOneBits(mask) > ${o.selectCount}u) { feasible = false; }
  if (feasible) {
    for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
      if ((mask & (1u << facility)) == 0u) { continue; }
      let loadBits = bitcast<u32>(used[facility]);
      let capacityBits = capacities[capacitiesOffset + facility] & 0x7fffffffu;
      let distance = max(loadBits, capacityBits) - min(loadBits, capacityBits);
      // Finite normal additions lose at most one ULP each, measured at the final
      // load. With at most 64 additions that gives 64 ULPs of error. Within 129
      // adjacent words the spacing can at most halve, even across a power of two.
      // Outside the resulting ambiguity band the old comparison is already exact.
      if ((exactMask & (1u << facility)) != 0u || distance <= 128u) {
        if (!exactLoadFits(candidate, facility, capacityBits, demandOffset)) { feasible = false; break; }
      } else if (loadBits > capacityBits) { feasible = false; break; }
    }
  }`:`let selectedCount = countOneBits(mask);
  if (selectedCount == 0u${o.selectCount===void 0?``:` || selectedCount != ${o.selectCount}u`}) { return; }
  ${f?`var infinityBits = 0x7f800000u; score = bitcast<f32>(infinityBits);
  for (var first = 0u; first < FACILITY_COUNT; first++) { if ((mask & (1u << first)) == 0u) { continue; }
    for (var second = first + 1u; second < FACILITY_COUNT; second++) { if ((mask & (1u << second)) != 0u) { score = min(score, costs[costsOffset + first * FACILITY_COUNT + second]); } }
  }`:`for (var row = 0u; row < DEMAND_COUNT; row++) {
    var covered = 0u;
    for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
      if ((mask & (1u << facility)) != 0u && costs[costsOffset + row * FACILITY_COUNT + facility] <= threshold[thresholdOffset]) { covered++; }
    }
    if (covered == 0u) { feasible = false; }
    if (covered >= 2u) { score += demand[demandOffset + row]; }
  }`}`}
  ${f?``:`if (!isFiniteValue(score) && feasible) { scores[offset + 3u] = 1u; return; }`}
  if (!feasible) { return; }
  // Signed zero is a numeric tie, including in the maximum-dispersion objective.
  let scoreBits = select(bitcast<u32>(score), 0u, score == 0.0);
  scores[offset] = ${!d&&o.selectCount===void 0?`countOneBits(mask)`:`0u`};
  scores[offset + 1u] = ${d?`scoreBits`:`~scoreBits`};
  scores[offset + 2u] = candidate;`}));let r=m(e,{id:`${n}-${o.operation}-reduce-${t}`,operation:`GPUNetworkFacilityOptimization`,scores:y,candidateCount:_});E.push(...r.nodes,u(e,{id:`${n}-advance-${t}`,operation:`GPUNetworkFacilityOptimization`,variant:`advance`,invocationCount:1,workgroupSize:2,bindings:[{name:`state`,view:v,type:`u32`,access:`read_write`},{name:`winner`,view:r.winner,type:`u32`,access:`read`}],declarations:h,body:`let current = vec4<u32>(state[stateOffset + 1u], state[stateOffset + 2u], state[stateOffset + 3u], state[stateOffset + 4u]);
  let next = vec4<u32>(winner[winnerOffset], winner[winnerOffset + 1u], winner[winnerOffset + 2u], winner[winnerOffset + 3u]);
  let best = mergeFacilityScores(current, next);
  state[stateOffset + 1u] = best.x; state[stateOffset + 2u] = best.y;
  state[stateOffset + 3u] = best.z; state[stateOffset + 4u] = best.w;
  if (state[stateOffset + 5u] != 0u && state[stateOffset] < ${c}u) {
    state[stateOffset + 6u]++;
  }
  state[stateOffset] += ${_}u;`}))}return E.push(u(e,{id:`${n}-publish`,operation:`GPUNetworkFacilityOptimization`,variant:`publish`,invocationCount:1,workgroupSize:2,bindings:[{name:`demand`,view:S,type:`f32`,access:`read`},{name:`state`,view:v,type:`u32`,access:`read`},{name:`selected`,view:o.output.selectedFacilities,type:`u32`,access:`read_write`},{name:`assignments`,view:w,type:`u32`,access:`read_write`},{name:`objective`,view:o.output.objective,type:`f32`,access:`read_write`},{name:`summary`,view:o.output.summary,type:`u32`,access:`read_write`}],declarations:b,body:`for (var word = 0u; word < 4u; word++) { summary[summaryOffset + word] = 0u; }
  var invalidBits = 0x7fc00000u; objective[objectiveOffset] = bitcast<f32>(invalidBits);
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) { selected[selectedOffset + facility] = 0u; }
  for (var row = 0u; row < DEMAND_COUNT; row++) { assignments[assignmentsOffset + row] = 0xffffffffu; }
  if (state[stateOffset + 5u] == 0u || state[stateOffset + 4u] != 0u) { return; }
  let bestCandidate = state[stateOffset + 3u];
  let haveBest = bestCandidate != 0xffffffffu;
  summary[summaryOffset] = 1u; summary[summaryOffset + 1u] = u32(haveBest);
  summary[summaryOffset + 2u] = ${c===s?`1u`:`0u`};
  summary[summaryOffset + 3u] = ${c}u;
  if (!haveBest) { return; }
  var bestMask = bestCandidate;
  ${d?`bestMask = 0u; var code = bestCandidate;
  for (var row = 0u; row < DEMAND_COUNT; row++) {
    let facility = code % FACILITY_COUNT; code /= FACILITY_COUNT;
    if ((bitcast<u32>(demand[demandOffset + row]) & 0x7fffffffu) != 0u) {
      assignments[assignmentsOffset + row] = facility; bestMask |= 1u << facility;
    }
  }
  var bestCount = countOneBits(bestMask);
  for (var facility = 0u; facility < FACILITY_COUNT && bestCount < ${o.selectCount}u; facility++) {
    if ((bestMask & (1u << facility)) == 0u) { bestMask |= 1u << facility; bestCount++; }
  }`:``}
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) { selected[selectedOffset + facility] = (bestMask >> facility) & 1u; }
  objective[objectiveOffset] = bitcast<f32>(${d?``:`~`}state[stateOffset + 2u]);`})),E.push(...p(e,n,`GPUNetworkFacilityOptimization`,o.output.summary,t(o.output.status),{invalidCount:`1u - summary[summaryOffset]`,iterationCount:`state[stateOffset + 6u]`,converged:`summary[summaryOffset] * summary[summaryOffset + 2u]`,iterationLimitReached:`summary[summaryOffset] * (1u - summary[summaryOffset + 2u])`},o.output.status?.iterationCount?[{name:`state`,view:v,type:`u32`,access:`read`}]:[])),E.push(...r(e,n,{costsComplete:o.costsComplete,costLimit:o.costLimit,summary:o.output.summary,complete:o.output.status?.complete,facility:!0,threshold:o.operation===`backup-coverage`?o.threshold:void 0})),E}};function B(e){return[e.selectedFacilities,e.assignments,e.objective,e.summary,...d(e.status)]}function V(t,n){let{operation:r,facilityCount:i,demandCount:a}=t,o=r===`p-dispersion`?2:1;e(n,[`backup-coverage`,`p-dispersion`,`capacitated-p-median`].includes(r),`operation must be backup-coverage, p-dispersion or capacitated-p-median`),v(n,`facilityCount`,i),v(n,`demandCount`,a,0);let s=r===`capacitated-p-median`?i**a:2**i,c=i<o||i>16?`facilityCount`:a>64?`demandCount`:s>1048576?`candidateCount`:void 0;return{candidateCount:s,minimumFacilityCount:o,maximumFacilityCount:16,maximumDemandCount:64,maximumCandidateCount:P,limitingDimension:c,supported:c===void 0}}var H=40,U=8,W=S({parameters:M,caption:`Candidate sites chosen for backup coverage (bright) among the demand locations.`,createInputs:({random:e,world:t})=>{let n=T(e,t,U,H);return n.demandNodes.forEach((t,r)=>{let i=r%U,a=n.network.findNearestNode(n.facilityPositions[i*2]+(e()-.5)*.4,n.facilityPositions[i*2+1]+(e()-.5)*.4);n.demandNodes[r]=a,n.demandPositions[r*2]=n.network.nodes[a*2],n.demandPositions[r*2+1]=n.network.nodes[a*2+1]}),{...n,drag:C(n)}},build(e,t,n){let{network:r}=t,i=E(e,r),a=e.upload(`candidate-nodes`,`uint32`,t.facilityNodes),o=e.upload(`candidates`,`float32x2`,t.facilityPositions),s=D(e,i,t.demandNodes,r.nodeCount,a),c=e.allocate(`threshold`,`float32`,1),l=e.allocate(`coverage`,`uint32`,H),u=e.allocate(`selected`,`uint32`,U),d=e.allocate(`assignments`,`uint32`,H),f=e.allocate(`objective`,`float32`,1),p=e.allocate(`status`,`uint32`,4);return e.graph.add(new z({operation:`backup-coverage`,facilityCount:U,selectCount:Math.round(n.selectCount),costs:s.view,demand:e.upload(`demand`,`float32`,t.population).view,capacities:e.upload(`capacities`,`float32`,new Float32Array(U).fill(1e3)).view,threshold:c.view,output:{selectedFacilities:u.view,assignments:d.view,objective:f.view,summary:p.view}})),{outputs:{...j(e,r),assignments:d,selected:u,matrix:s,selectedIds:k(e,{id:`selected`,flags:u,count:U}),coverage:l,demands:e.upload(`demands`,`float32x2`,t.demandPositions),candidates:o},update:e=>{a.write(t.facilityNodes),o.write(t.facilityPositions),i.costLimit.write(Float32Array.of(4)),c.write(Float32Array.of(e.threshold))}}},rebuildOn:[`selectCount`],interaction:{kind:`drag`,hint:`drag a candidate site`,rest:({inputs:e,toUnit:t})=>t([e.drag.defaultPositions[0],e.drag.defaultPositions[1]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=w(t,t.drag,e.x,e.y),o=i(n.selected),s=i(n.matrix),c=[{shape:`crosshair`,at:[t.network.nodes[a.node*2],t.network.nodes[a.node*2+1]],size:14}],l=0,u=0;if(o&&s){let e=new Uint32Array(H);for(let t=0;t<U;t++)if(o[t]===1){u++;for(let n=0;n<H;n++)s[n*U+t]<=r.threshold&&e[n]++}for(let t=0;t<H;t++)e[t]=Math.min(2,e[t]),e[t]===2&&l++;n.coverage.write(e)}return{rerun:a.changed,glyphs:c,readout:u?`site ${a.facility+1} · threshold ${r.threshold.toFixed(2)} · backup ${Math.round(100*l/H)}%`:`site ${a.facility+1} · no selection covers every demand`}}},draw:({outputs:e,theme:t})=>[A(e),{layer:`dots`,positions:e.demands,values:e.coverage,ramp:`categorical`,categories:[[...t.categories[2],1],[...t.muted,1],[...t.categories[4],1]],radius:8},...O(e.candidates,t,{ids:e.selectedIds,radius:11})]});export{W as default};