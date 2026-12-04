import{o as e,r as t}from"./network-flow-limits-Bpty5j1Q.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,N as o,O as s,_ as c,j as l,v as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d,t as f}from"./network-optimization-bindings-BSRseo5d.js";import{r as p}from"./network-optimization-status-CyhA5_V_.js";import{n as m}from"./optimization-cost-completeness-CkkoCVDP.js";import{r as h}from"./analysis-validation-error-CvcPbFHS.js";import{_ as g,f as _,g as v,o as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as x,t as S}from"./gpu-network-flow-DmPaizLT.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{yd as T}from"./entry-preview-BpX85BBF.js";var E=`
let facility = index;
let solutionStart = siteSolutionsOffset + facility * (DEMAND_COUNT + 1u);
var savings: array<u32, DEMAND_COUNT>;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
  let price = prices[pricesOffset + row];
  savings[row] = 0u;
  if (cost < price && demand[demandOffset + row] != 0u) { savings[row] = price - cost; }
  siteSolutions[solutionStart + 1u + row] = 0u;
}
var remaining = min(capacities[capacitiesOffset + facility], state[stateOffset + TOTAL_DEMAND]);
var penalty = 0u;
for (var rank = 0u; rank < DEMAND_COUNT && remaining != 0u; rank++) {
  var winner = 0u;
  var saving = 0u;
  for (var row = 0u; row < DEMAND_COUNT; row++) {
    if (savings[row] > saving) {
      winner = row;
      saving = savings[row];
    }
  }
  if (saving == 0u) { break; }
  let amount = min(remaining, demand[demandOffset + winner]);
  siteSolutions[solutionStart + 1u + winner] = amount;
  savings[winner] = 0u;
  penalty += amount * saving;
  remaining -= amount;
}
siteSolutions[solutionStart] = penalty;
`;function D(e){return`
let dispatchStart = transportDispatchOffset +
  state[stateOffset + ITERATION_COUNT] * TRANSPORT_DISPATCH_WORDS_PER_ROUND;
// Acceptance runs once for each dual round that ran. Pack and flow need only run if it found no proof.
transportDispatch[dispatchStart + 6u] = 1u;
let totalDemand = state[stateOffset + TOTAL_DEMAND];
var mask = state[stateOffset + CURRENT_MASK];
${e?``:`
mask = 0u;
for (var slot = 0u; slot < SELECT_COUNT; slot++) {
  var winner = MISSING;
  var bestSaving = 0u;
  var bestCapacity = 0u;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    if ((mask & (1u << facility)) != 0u) { continue; }
    let saving = siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u)];
    let capacity = min(totalDemand, capacities[capacitiesOffset + facility]);
    if (winner == MISSING || saving > bestSaving || (saving == bestSaving && capacity > bestCapacity)) {
      winner = facility;
      bestSaving = saving;
      bestCapacity = capacity;
    }
  }
  mask |= 1u << winner;
}`}
state[stateOffset + CURRENT_MASK] = mask;

// Relax sum_j x_ij = d_i with price_i * (d_i - sum_j x_ij).
// Each facility contributes a nonpositive cost, stored as its unsigned saving.
// The original objective is nonnegative, so a negative dual value can safely be clipped to zero.
// Saturating each subtraction avoids summing all facility savings into an overflowing word.
var bound = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  bound += prices[pricesOffset + row] * demand[demandOffset + row];
}
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  if ((mask & (1u << facility)) == 0u) { continue; }
  bound -= min(bound, siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u)]);
}
state[stateOffset + BEST_LOWER_BOUND] = max(state[stateOffset + BEST_LOWER_BOUND], bound);
state[stateOffset + ITERATION_COUNT]++;
if (state[stateOffset + BEST_OBJECTIVE] == state[stateOffset + BEST_LOWER_BOUND]) {
  state[stateOffset + CONVERGED] = 1u;
  return;
}

var deficits: array<i32, DEMAND_COUNT>;
var largestDeficit = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  var relaxedAmount = 0u;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    if ((mask & (1u << facility)) != 0u) {
      relaxedAmount += siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u) + 1u + row];
    }
  }
  let deficit = i32(demand[demandOffset + row]) - i32(relaxedAmount);
  deficits[row] = deficit;
  largestDeficit = max(largestDeficit, u32(abs(deficit)));
}
if (largestDeficit == 0u) {
  // Every demand equality holds. The multiplier term vanishes, so this feasible
  // relaxed allocation has objective equal to the dual bound.
  state[stateOffset + BEST_OBJECTIVE] = bound;
  state[stateOffset + BEST_MASK] = mask;
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    let row = pair / FACILITY_COUNT;
    let facility = pair % FACILITY_COUNT;
    var amount = 0u;
    if ((mask & (1u << facility)) != 0u) {
      amount = siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u) + 1u + row];
    }
    bestAllocation[bestAllocationOffset + pair] = amount;
  }
  state[stateOffset + CONVERGED] = 1u;
  return;
}
transportDispatch[dispatchStart] = TRANSPORT_PACK_DISPATCH_X;
transportDispatch[dispatchStart + 3u] = 1u;
${e?``:`
// Project a diminishing, infinity-norm-normalized subgradient step onto integer prices.
// Rounding affects the next trial price only. The dual value above is exact at that price.
let step = max(1u, state[stateOffset + INITIAL_STEP] / state[stateOffset + ITERATION_COUNT]);
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let deficit = deficits[row];
  if (deficit == 0) { continue; }
  let change = max(1u, u32(abs(deficit)) * step / largestDeficit);
  let price = i32(prices[pricesOffset + row]);
  prices[pricesOffset + row] = u32(clamp(price + select(-i32(change), i32(change), deficit > 0), 0, i32(MAXIMUM_PRICE)));
}`}
`}var O=`
let sink = DEMAND_COUNT + FACILITY_COUNT + 1u;
let totalDemand = state[stateOffset + TOTAL_DEMAND];
let mask = state[stateOffset + CURRENT_MASK];
var fromVertex = 0u;
var toVertex = 0u;
var capacity = 0u;
var cost = 0u;
if (index < DEMAND_COUNT) {
  toVertex = 1u + index;
  capacity = demand[demandOffset + index];
} else if (index < DEMAND_COUNT + PAIR_COUNT) {
  let pair = index - DEMAND_COUNT;
  let row = pair / FACILITY_COUNT;
  let facility = pair % FACILITY_COUNT;
  let pairCost = costs[costsOffset + pair];
  fromVertex = 1u + row;
  toVertex = DEMAND_COUNT + 1u + facility;
  if ((mask & (1u << facility)) != 0u && pairCost != MISSING) {
    cost = pairCost;
    capacity = demand[demandOffset + row];
  }
} else {
  let facility = index - DEMAND_COUNT - PAIR_COUNT;
  fromVertex = DEMAND_COUNT + 1u + facility;
  toVertex = sink;
  if ((mask & (1u << facility)) != 0u) {
    capacity = min(totalDemand, capacities[capacitiesOffset + facility]);
  }
}
edgePairs[edgePairsOffset + 2u * index] = fromVertex;
edgePairs[edgePairsOffset + 2u * index + 1u] = toVertex;
edgeCapacities[edgeCapacitiesOffset + index] = capacity;
edgeCosts[edgeCostsOffset + index] = cost;
if (index == 0u) {
  flowParameters[flowParametersOffset] = 0u;
  flowParameters[flowParametersOffset + 1u] = sink;
  flowParameters[flowParametersOffset + 2u] = totalDemand;
}
`;function ee(e,t,n){let{valid:r,complete:i,unserved:a}=x;return`
if (state[stateOffset + CONVERGED] != 0u) {
  ${n}
  return;
}
if (flowSummary[flowSummaryOffset + ${r}u] == 0u || exactCost[exactCostOffset + 1u] != 0u) {
  state[stateOffset + VALID] = 0u;
  ${n}
  return;
}
let served = flowSummary[flowSummaryOffset + ${a}u] == 0u;
if (served) {
  let objective = exactCost[exactCostOffset];
  if (objective < state[stateOffset + BEST_OBJECTIVE]) {
    state[stateOffset + BEST_OBJECTIVE] = objective;
    state[stateOffset + BEST_MASK] = state[stateOffset + CURRENT_MASK];
    for (var pair = 0u; pair < PAIR_COUNT; pair++) {
      bestAllocation[bestAllocationOffset + pair] = flowAmounts[flowAmountsOffset + DEMAND_COUNT + pair];
    }
  }
}
${e?`
if (flowSummary[flowSummaryOffset + ${i}u] != 0u) {
  // For a fixed set, complete min-cost flow proves the exact optimum or infeasibility.
  if (served) { state[stateOffset + BEST_LOWER_BOUND] = state[stateOffset + BEST_OBJECTIVE]; }
  state[stateOffset + CONVERGED] = 1u;
}
`:`
if (state[stateOffset + BEST_OBJECTIVE] == state[stateOffset + BEST_LOWER_BOUND]) {
  state[stateOffset + CONVERGED] = 1u;
}
`}
${t?n:`if (state[stateOffset + CONVERGED] != 0u) { ${n} }`}
`}var te=`
let valid = state[stateOffset + VALID] != 0u;
let haveAllocation = valid && state[stateOffset + BEST_OBJECTIVE] != MISSING;
if (index < PAIR_COUNT) {
  allocation[allocationOffset + index] = 0u;
  if (haveAllocation) { allocation[allocationOffset + index] = bestAllocation[bestAllocationOffset + index]; }
}
if (index < FACILITY_COUNT) {
  selectedFacilities[selectedFacilitiesOffset + index] = select(0u, (state[stateOffset + BEST_MASK] >> index) & 1u, haveAllocation);
}
if (index == 0u) {
  objective[objectiveOffset] = MISSING;
  lowerBound[lowerBoundOffset] = MISSING;
  optimalityGap[optimalityGapOffset] = MISSING;
  if (valid) { lowerBound[lowerBoundOffset] = state[stateOffset + BEST_LOWER_BOUND]; }
  if (haveAllocation) {
    let bestObjective = state[stateOffset + BEST_OBJECTIVE];
    objective[objectiveOffset] = bestObjective;
    optimalityGap[optimalityGapOffset] = bestObjective - state[stateOffset + BEST_LOWER_BOUND];
  }
}
`,ne=`
let valid = state[stateOffset + VALID] != 0u;
let incomplete = state[stateOffset + INPUT_INCOMPLETE] != 0u;
let proved = valid && state[stateOffset + CONVERGED] != 0u;
complete[completeOffset] = u32(proved);
invalidCount[invalidCountOffset] = u32(!valid && !incomplete);
iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
converged[convergedOffset] = u32(proved);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && !proved);
approximation[approximationOffset] = u32(valid && !proved && state[stateOffset + BEST_OBJECTIVE] != MISSING);
inputIncomplete[inputIncompleteOffset] = u32(incomplete);
`;function re(e){return`
if (state[stateOffset + VALID] == 0u) { return; }
var loads: array<u32, FACILITY_COUNT>;
var mask = 0u;
var objective = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let amount = demand[demandOffset + row];
  if (amount == 0u) { continue; }
  let facility = unsplitAssignments[unsplitAssignmentsOffset + row];
  if (facility >= FACILITY_COUNT) { return; }
  let bit = 1u << facility;
  ${e?`if ((state[stateOffset + CURRENT_MASK] & bit) == 0u) { return; }`:``}
  let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
  if (!acceptsUnsplitDemand(cost, loads[facility], amount, capacities[capacitiesOffset + facility])) { return; }
  loads[facility] += amount;
  mask |= bit;
  objective += amount * cost;
}
if (countOneBits(mask) > SELECT_COUNT) { return; }
state[stateOffset + UNSPLIT_OBJECTIVE] = objective;
state[stateOffset + BEST_OBJECTIVE] = objective;
${e?`mask = state[stateOffset + CURRENT_MASK];`:`
// Opening unused facilities preserves feasibility. Publish exactly SELECT_COUNT flags.
for (var facility = 0u; facility < FACILITY_COUNT && countOneBits(mask) < SELECT_COUNT; facility++) {
  mask |= 1u << facility;
}
`}
state[stateOffset + UNSPLIT_MASK] = mask;
state[stateOffset + BEST_MASK] = mask;
for (var pair = 0u; pair < PAIR_COUNT; pair++) {
  let row = pair / FACILITY_COUNT;
  let facility = pair % FACILITY_COUNT;
  let amount = demand[demandOffset + row];
  bestAllocation[bestAllocationOffset + pair] =
    select(0u, amount, unsplitAssignments[unsplitAssignmentsOffset + row] == facility);
}
`}var ie=`
unsplitObjective[unsplitObjectiveOffset] = MISSING;
unsplitGap[unsplitGapOffset] = MISSING;
let objective = state[stateOffset + UNSPLIT_OBJECTIVE];
if (state[stateOffset + VALID] != 0u && objective != MISSING) {
  unsplitObjective[unsplitObjectiveOffset] = objective;
  unsplitGap[unsplitGapOffset] = objective - state[stateOffset + BEST_LOWER_BOUND];
}
`,k={maximumFacilityCount:16,maximumDemandCount:64,maximumTransportEdgeCount:e,maximumTotalDemand:32767,maximumUnitCost:t,maximumIterations:32,maximumTransportIterations:256},A=4294967295,j=[`VALID`,`INPUT_INCOMPLETE`,`CONVERGED`,`ITERATION_COUNT`,`TOTAL_DEMAND`,`INITIAL_STEP`,`CURRENT_MASK`,`BEST_MASK`,`BEST_LOWER_BOUND`,`BEST_OBJECTIVE`,`UNSPLIT_OBJECTIVE`,`UNSPLIT_MASK`],M=j.length,N=2*k.maximumUnitCost+1,P=8192;function ae(e,t,n){return[...j.map((e,t)=>[e,t]),[`STATE_WORD_COUNT`,M],[`DEMAND_COUNT`,e],[`FACILITY_COUNT`,t],[`SELECT_COUNT`,n],[`PAIR_COUNT`,e*t],[`MAXIMUM_TOTAL_DEMAND`,k.maximumTotalDemand],[`MAXIMUM_UNIT_COST`,k.maximumUnitCost],[`MAXIMUM_PRICE`,N],[`MAXIMUM_STEP`,P],[`MISSING`,A]].map(([e,t])=>`const ${e}: u32 = ${t}u;`).join(`
`)}var F=16384,I=[`SEARCH_OBJECTIVE`,`SEARCH_MASK`,`SEARCH_COMPLETE`,`SEARCH_ITERATION_COUNT`];function L(e){return I.length+e}var R=`
fn acceptsUnsplitDemand(cost: u32, load: u32, amount: u32, capacity: u32) -> bool {
  return cost != MISSING && load + amount <= capacity;
}
`;function oe(e){return[...I.map((e,t)=>[e,t]),[`SEARCH_ASSIGNMENTS`,I.length],[`MAXIMUM_UNSPLIT_ITERATIONS`,e]].map(([e,t])=>`const ${e}: u32 = ${t}u;`).join(`
`)}var se=`
fn nextFacilityMask(mask: u32) -> u32 {
  let lowest = 1u << firstTrailingBit(mask);
  let raised = mask + lowest;
  // The addition carries the lowest run of ones into the next zero bit.
  // Repack the remaining ones into the low bits.
  return raised | (((raised ^ mask) >> 2u) / lowest);
}
`;function ce(e,t){return`
searchResult[searchResultOffset + SEARCH_OBJECTIVE] = MISSING;
searchResult[searchResultOffset + SEARCH_MASK] = 0u;
searchResult[searchResultOffset + SEARCH_COMPLETE] = 0u;
searchResult[searchResultOffset + SEARCH_ITERATION_COUNT] = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + row] = MISSING;
}
if (state[stateOffset + VALID] == 0u) { return; }

var liveRows: array<u32, DEMAND_COUNT>;
var liveCount = 0u;
var bestObjective = state[stateOffset + UNSPLIT_OBJECTIVE];
var bestMask = state[stateOffset + UNSPLIT_MASK];
for (var row = 0u; row < DEMAND_COUNT; row++) {
  if (demand[demandOffset + row] == 0u) { continue; }
  liveRows[liveCount] = row;
  liveCount++;
  ${t?`
  if (bestObjective != MISSING) {
    searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + row] =
      unsplitAssignments[unsplitAssignmentsOffset + row];
  }
  `:``}
}

let lowerBound = state[stateOffset + BEST_LOWER_BOUND];
let preferredMask = ${e?`state[stateOffset + CURRENT_MASK]`:`
  select(state[stateOffset + CURRENT_MASK], state[stateOffset + BEST_MASK],
    state[stateOffset + BEST_OBJECTIVE] != MISSING)`};
var mask = preferredMask;
${e?``:`
var nextMask = (1u << SELECT_COUNT) - 1u;
let maskLimit = 1u << FACILITY_COUNT;
`}
var loads: array<u32, FACILITY_COUNT>;
var remainingFacilities: array<u32, DEMAND_COUNT>;
var pathFacilities: array<u32, DEMAND_COUNT>;
var prefixObjectives: array<u32, DEMAND_COUNT>;
// Loads and prefixObjectives[depth] describe the assigned rows strictly before depth.
var depth = 0u;
remainingFacilities[0] = mask;
prefixObjectives[0] = 0u;
var proved = bestObjective != MISSING && bestObjective == lowerBound;
var iterations = 0u;
while (iterations < MAXIMUM_UNSPLIT_ITERATIONS && !proved) {
  iterations++;
  if (liveCount == 0u) {
    bestObjective = 0u;
    bestMask = mask;
    proved = true;
    break;
  }
  let remaining = remainingFacilities[depth];
  if (remaining == 0u) {
    if (depth != 0u) {
      depth--;
      loads[pathFacilities[depth]] -= demand[demandOffset + liveRows[depth]];
      continue;
    }
    ${e?`
    proved = true;
    break;
    `:`
    if (nextMask == preferredMask) { nextMask = nextFacilityMask(nextMask); }
    if (nextMask >= maskLimit) {
      proved = true;
      break;
    }
    mask = nextMask;
    nextMask = nextFacilityMask(nextMask);
    remainingFacilities[0] = mask;
    continue;
    `}
  }

  let facility = firstTrailingBit(remaining);
  remainingFacilities[depth] = remaining & (remaining - 1u);
  let row = liveRows[depth];
  let amount = demand[demandOffset + row];
  let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
  if (!acceptsUnsplitDemand(cost, loads[facility], amount, capacities[capacitiesOffset + facility])) {
    continue;
  }
  let objective = prefixObjectives[depth] + amount * cost;
  // Every remaining arc cost is nonnegative. Strict improvements preserve the first witness on ties.
  if (objective >= bestObjective) { continue; }
  pathFacilities[depth] = facility;
  if (depth + 1u == liveCount) {
    bestObjective = objective;
    bestMask = mask;
    for (var level = 0u; level < liveCount; level++) {
      searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + liveRows[level]] = pathFacilities[level];
    }
    proved = objective == lowerBound;
    continue;
  }
  loads[facility] += amount;
  depth++;
  remainingFacilities[depth] = mask;
  prefixObjectives[depth] = objective;
}

searchResult[searchResultOffset + SEARCH_OBJECTIVE] = bestObjective;
searchResult[searchResultOffset + SEARCH_MASK] = bestMask;
searchResult[searchResultOffset + SEARCH_COMPLETE] = u32(proved);
searchResult[searchResultOffset + SEARCH_ITERATION_COUNT] = iterations;
`}var le=`
if (index < DEMAND_COUNT) {
  assignments[assignmentsOffset + index] =
    searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + index];
}
if (index < FACILITY_COUNT) {
  selectedFacilities[selectedFacilitiesOffset + index] =
    (searchResult[searchResultOffset + SEARCH_MASK] >> index) & 1u;
}
if (index == 0u) {
  let objective = searchResult[searchResultOffset + SEARCH_OBJECTIVE];
  unsplitObjective[unsplitObjectiveOffset] = objective;
  unsplitGap[unsplitGapOffset] = MISSING;
  if (objective != MISSING) {
    unsplitGap[unsplitGapOffset] = objective - state[stateOffset + BEST_LOWER_BOUND];
  }
}
`,ue=`
let proved = searchResult[searchResultOffset + SEARCH_COMPLETE];
let budgetExit = state[stateOffset + VALID] != 0u && proved == 0u;
complete[completeOffset] = proved;
converged[convergedOffset] = proved;
iterationCount[iterationCountOffset] = searchResult[searchResultOffset + SEARCH_ITERATION_COUNT];
iterationLimitReached[iterationLimitReachedOffset] = u32(budgetExit);
approximation[approximationOffset] =
  u32(budgetExit && searchResult[searchResultOffset + SEARCH_OBJECTIVE] != MISSING);
`,z=`GPUCapacitatedPMedian`,B=2,V=32,de=3,H=9;function U(e,t,n){let r=e*t,i=e+r+t;return{state:M,prices:e,siteSolutions:t*(e+1),bestAllocation:r,dispatch:6,transportDispatch:n*H,edgePairs:2*i,edgeCapacities:i,edgeCosts:i,flowParameters:3,flowAmounts:i,flowCut:e+t+2,flowSummary:Object.keys(x).length,exactCost:2}}function W(e,t,r,i,a,o,s){let{costs:c,demand:l,capacities:u,costsComplete:d,costLimit:f,fixedFacilities:p,output:m}=r,g=u.length,_=c.length,v=!!p||r.selectCount===g,x=ae(l.length,g,r.selectCount),C=n(e,`${t}-state`,`uint32`,s.state),w=n(e,`${t}-prices`,`uint32`,s.prices),T=n(e,`${t}-site-solutions`,`uint32`,s.siteSolutions),k=n(e,`${t}-best-allocation`,`uint32`,s.bestAllocation),A=n(e,`${t}-edge-pairs`,`uint32x2`,s.edgePairs/2),j=n(e,`${t}-edge-capacities`,`uint32`,s.edgeCapacities),M=n(e,`${t}-edge-costs`,`uint32`,s.edgeCosts),N=n(e,`${t}-flow-parameters`,`uint32`,s.flowParameters),P=n(e,`${t}-flow-amounts`,`uint32`,s.flowAmounts),F=n(e,`${t}-flow-cut`,`uint32`,s.flowCut),I=n(e,`${t}-flow-summary`,`uint32`,s.flowSummary),U=n(e,`${t}-flow-exact-cost`,`uint32x2`,s.exactCost/2),W=y(e,{id:`${t}-dispatch`,operation:z,shapes:[[g,V],[1,B]]}),q=[[s.edgeCapacities,V],[1,B],[1,B]],J=y(e,{id:`${t}-transport-dispatch`,operation:z,shapes:Array.from({length:i},()=>q).flat()}),Y=Math.min(Math.ceil(s.edgeCapacities/V),Math.floor(e.device.limits.maxComputeWorkgroupsPerDimension)),X={solver:`reference`,nodeCount:s.flowCut,edges:A,capacities:j,costs:M,parameters:N,maximumAugmentations:a,output:{flow:P,cut:F,summary:I,exactCost:U}},Z={costs:c,demand:l,capacities:u},Q=[b(e,{id:`${t}-initialize`,operation:z,variant:`initialize`,invocationCount:1,workgroupSize:B,bindings:[...G({costs:c,demand:l,...p&&{fixedFacilities:p},...d&&{costsComplete:d},...f&&{costLimit:f}}),...K({state:C,prices:w}),W.binding],declarations:x,body:`
${W.armWGSL}
${W.disarmWGSL}
for (var word = 0u; word < STATE_WORD_COUNT; word++) { state[stateOffset + word] = 0u; }
state[stateOffset + BEST_OBJECTIVE] = MISSING;
state[stateOffset + UNSPLIT_OBJECTIVE] = MISSING;
if (${[d?`costsComplete[costsCompleteOffset] == 0u`:`false`,f?`costLimit[costLimitOffset] != 0x7f800000u`:`false`].join(` || `)}) {
  state[stateOffset + INPUT_INCOMPLETE] = 1u;
  return;
}
${p?`
var fixedMask = 0u;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let flag = fixedFacilities[fixedFacilitiesOffset + facility];
  if (flag > 1u) { return; }
  fixedMask |= flag << facility;
}
if (countOneBits(fixedMask) != SELECT_COUNT) { return; }
`:`
let fixedMask = (1u << FACILITY_COUNT) - 1u;
`}
var totalDemand = 0u;
var maximumCost = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let amount = demand[demandOffset + row];
  if (amount > MAXIMUM_TOTAL_DEMAND - totalDemand) { return; }
  totalDemand += amount;
  var minimumCost = MISSING;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
    if (cost == MISSING) { continue; }
    if (cost > MAXIMUM_UNIT_COST) { return; }
    if ((fixedMask & (1u << facility)) != 0u) { minimumCost = min(minimumCost, cost); }
    maximumCost = max(maximumCost, cost);
  }
  prices[pricesOffset + row] = select(minimumCost, 0u, minimumCost == MISSING || amount == 0u);
}
state[stateOffset + CURRENT_MASK] = fixedMask;
state[stateOffset + TOTAL_DEMAND] = totalDemand;
state[stateOffset + INITIAL_STEP] = min(MAXIMUM_STEP, maximumCost + 1u);
state[stateOffset + VALID] = 1u;
${W.armWGSL}
`}),b(e,{id:`${t}-initialize-transport-dispatch`,operation:z,variant:`initialize-transport-dispatch`,invocationCount:1,workgroupSize:B,bindings:[J.binding],body:`${J.armWGSL}\n${J.disarmWGSL}`})];r.unsplitAssignments&&Q.push(b(e,{id:`${t}-seed-unsplit`,operation:z,variant:`seed-unsplit`,invocationCount:1,workgroupSize:B,declarations:`${x}\n${R}`,bindings:[...G({...Z,unsplitAssignments:r.unsplitAssignments}),...K({state:C,bestAllocation:k})],body:re(v)}));for(let n=0;n<i;n++){let r=n*de,a=new S({...X,id:`${t}-transportation-${n}`}).getCommandNodes(e),[o]=a;h(t,a.length===1&&o?.type===`compute`,`transportation solver must produce one reference compute node`),Q.push(b(e,{id:`${t}-site-relaxation-${n}`,operation:z,variant:`site-relaxation`,invocationCount:g,workgroupSize:V,...W.getGate(0),bindings:[...G({...Z,state:C,prices:w}),...K({siteSolutions:T})],declarations:x,body:E}),b(e,{id:`${t}-dual-round-${n}`,operation:z,variant:v?`fixed-dual-round`:`joint-dual-round`,invocationCount:1,workgroupSize:B,...W.getGate(1),bindings:[...G({demand:l,capacities:u,siteSolutions:T}),...K({state:C,prices:w,bestAllocation:k,transportDispatch:J.view})],declarations:`${x}
const TRANSPORT_DISPATCH_WORDS_PER_ROUND: u32 = ${H}u;
const TRANSPORT_PACK_DISPATCH_X: u32 = ${Y}u;`,body:D(v)}),b(e,{id:`${t}-pack-transport-${n}`,operation:z,variant:`pack-transport`,invocationCount:s.edgeCapacities,workgroupSize:V,...J.getGate(r),bindings:[...G({...Z,state:C}),...K({edgePairs:A,edgeCapacities:j,edgeCosts:M,flowParameters:N})],declarations:x,body:O}),fe(e,o,J.getGate(r+1)),b(e,{id:`${t}-accept-transport-${n}`,operation:z,variant:v?`accept-fixed-transport`:`accept-joint-transport`,invocationCount:1,workgroupSize:B,...J.getGate(r+2),bindings:[...G({flowSummary:I,exactCost:U,flowAmounts:P}),...K({state:C,bestAllocation:k}),W.binding],declarations:x,body:ee(v,n+1===i,W.disarmWGSL)}))}if(Q.push(b(e,{id:`${t}-publish`,operation:z,variant:`publish`,invocationCount:_,workgroupSize:V,declarations:x,bindings:[...G({state:C,bestAllocation:k}),...K({allocation:m.allocation,selectedFacilities:m.selectedFacilities,objective:m.objective,lowerBound:m.lowerBound,optimalityGap:m.optimalityGap})],body:te}),b(e,{id:`${t}-status`,operation:z,variant:`named-status`,invocationCount:1,workgroupSize:B,declarations:x,bindings:[...G({state:C}),...K(m.status)],body:ne})),m.unsplit?.search&&o!==void 0){let{search:i}=m.unsplit,a=n(e,`${t}-unsplit-search-result`,`uint32`,L(l.length)),s=`${x}\n${oe(o)}`;Q.push(b(e,{id:`${t}-unsplit-search`,operation:z,variant:v?`fixed-unsplit-search`:`joint-unsplit-search`,invocationCount:1,workgroupSize:B,declarations:`${s}\n${R}\n${v?``:se}`,bindings:[...G({...Z,state:C,...r.unsplitAssignments&&{unsplitAssignments:r.unsplitAssignments}}),...K({searchResult:a})],body:ce(v,!!r.unsplitAssignments)}),b(e,{id:`${t}-publish-unsplit-search`,operation:z,variant:`publish-unsplit-search`,invocationCount:Math.max(l.length,g),workgroupSize:V,declarations:s,bindings:[...G({state:C,searchResult:a}),...K({assignments:i.assignments,selectedFacilities:i.selectedFacilities,unsplitObjective:m.unsplit.objective,unsplitGap:m.unsplit.optimalityGap})],body:le}),b(e,{id:`${t}-unsplit-search-status`,operation:z,variant:`unsplit-search-status`,invocationCount:1,workgroupSize:B,declarations:s,bindings:[...G({state:C,searchResult:a}),...K(i.status)],body:ue}))}else m.unsplit&&Q.push(b(e,{id:`${t}-unsplit-certificate`,operation:z,variant:`unsplit-certificate`,invocationCount:1,workgroupSize:B,declarations:x,bindings:[...G({state:C}),...K({unsplitObjective:m.unsplit.objective,unsplitGap:m.unsplit.optimalityGap})],body:ie}));return Q}function fe(e,t,n){let r={...t,condition:n.condition,resources:[...t.resources??[],...n.extraResources]},i=_(e,t.id);if(!i)return r;let a={...i,indirect:!0};g(e,a);let o=t.compile;function s(t){let n=o(t);return v(e,a,s),n}return{...r,compile:s}}function G(e){return Object.entries(e).map(([e,t])=>({name:e,view:t,type:`u32`,access:`read`}))}function K(e){return Object.entries(e).map(([e,t])=>({name:e,view:t,type:`u32`,access:`read_write`}))}var q=[`complete`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`inputIncomplete`],J=[`complete`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`],Y=class{id;estimatedCommandNodeCount;props;roundCount;transportIterationLimit;unsplitIterationLimit;constructor(e){let t=r(e,[`id`,`selectCount`,`costs`,`demand`,`capacities`,`fixedFacilities`,`unsplitAssignments`,`unsplitSearch`,`costsComplete`,`costLimit`,`maximumIterations`,`transport`,`output`]),n=t.id??`capacitated-p-median`;this.id=n;let{unsplitSearch:a}=t;h(n,a===void 0||typeof a==`object`&&!!a&&!Array.isArray(a),`unsplitSearch must be an options object with optional maximumIterations`),h(n,!!t.output,`output must supply the result views`);let f=r(t.output,[`selectedFacilities`,`allocation`,`objective`,`lowerBound`,`optimalityGap`,`unsplit`,`status`]);h(n,!!f.status,`output.status must supply all seven scalar views`);let g=f.unsplit&&r(f.unsplit,[`objective`,`optimalityGap`,`search`]),_=g?.search&&r(g.search,[`assignments`,`selectedFacilities`,`status`]);_&&h(n,!!_.status,`output.unsplit.search.status must supply all five scalar views`);let v=Object.freeze({...t,transport:t.transport&&r(t.transport,[`maximumIterations`]),unsplitSearch:a&&r(a,[`maximumIterations`]),output:Object.freeze({...f,status:i(n,f.status,q),unsplit:g&&Object.freeze({...g,search:_&&Object.freeze({..._,status:i(n,_.status,J,`output.unsplit.search.status`)})})})});this.props=v,h(n,!!v.unsplitSearch==!!v.output.unsplit?.search,`unsplitSearch and output.unsplit.search must be supplied together`),h(n,!!(v.unsplitAssignments||v.unsplitSearch)==!!v.output.unsplit,`unsplitAssignments and output.unsplit must be supplied together unless unsplitSearch is enabled`);let y={id:n,contributor:`GPUCapacitatedPMedian`},{inputs:b,outputs:x}=X(v),S={costs:v.costs,demand:v.demand,capacities:v.capacities,...x};for(let[e,t]of Object.entries(S))l(t,[`uint32`],y,e);for(let[e,t]of[[`fixedFacilities`,v.fixedFacilities],[`unsplitAssignments`,v.unsplitAssignments]])t!==void 0&&l(t,[`uint32`],y,e);m(n,v);let C=v.demand.length,w=v.capacities.length,T=k;c(n,`demand rows`,C,1,T.maximumDemandCount),c(n,`capacities rows`,w,1,T.maximumFacilityCount),c(n,`selectCount`,v.selectCount,1,w);let E=C*w;s(n,`demand rows + capacities rows + costs rows (transport edges)`,C+w+E,T.maximumTransportEdgeCount),o(n,`costs`,v.costs,E),v.fixedFacilities&&o(n,`fixedFacilities`,v.fixedFacilities,w),v.unsplitAssignments&&o(n,`unsplitAssignments`,v.unsplitAssignments,C);let D={"output.selectedFacilities":w,"output.allocation":E,"output.unsplit.search.assignments":C,"output.unsplit.search.selectedFacilities":w};for(let[e,t]of Object.entries(x)){let r=D[e]??1;o(n,e,t,r)}p(n,Object.values(x)),d(n,Object.values(x),Object.values(b));let O=v.maximumIterations??12;this.transportIterationLimit=v.transport?.maximumIterations??64,c(n,`maximumIterations`,O,1,T.maximumIterations),c(n,`transport.maximumIterations`,this.transportIterationLimit,0,T.maximumTransportIterations),v.unsplitSearch&&(this.unsplitIterationLimit=v.unsplitSearch.maximumIterations??4096,c(n,`unsplitSearch.maximumIterations`,this.unsplitIterationLimit,0,F)),this.roundCount=v.fixedFacilities||v.selectCount===w?1:O,this.estimatedCommandNodeCount=4+5*this.roundCount+Number(!!v.unsplitAssignments)+(v.unsplitSearch?3:Number(!!v.output.unsplit)),u(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,{inputs:r,outputs:i}=X(n);f(e,t,{...r,...i});let o=U(n.demand.length,n.capacities.length,this.roundCount);for(let[n,r]of Object.entries(o))a(e.device,t,n,r*Uint32Array.BYTES_PER_ELEMENT,`reduce demand or facility rows`);return this.unsplitIterationLimit!==void 0&&a(e.device,t,`unsplit search scratch`,L(n.demand.length)*Uint32Array.BYTES_PER_ELEMENT,`reduce demand rows`),W(e,t,n,this.roundCount,this.transportIterationLimit,this.unsplitIterationLimit,o)}};function X(e){let{output:t}=e,n=t.unsplit?.search;return{inputs:{costs:e.costs,demand:e.demand,capacities:e.capacities,fixedFacilities:e.fixedFacilities,unsplitAssignments:e.unsplitAssignments,costsComplete:e.costsComplete,costLimit:e.costLimit},outputs:{"output.selectedFacilities":t.selectedFacilities,"output.allocation":t.allocation,"output.objective":t.objective,"output.lowerBound":t.lowerBound,"output.optimalityGap":t.optimalityGap,...t.unsplit&&{"output.unsplit.objective":t.unsplit.objective,"output.unsplit.optimalityGap":t.unsplit.optimalityGap},...n&&{"output.unsplit.search.assignments":n.assignments,"output.unsplit.search.selectedFacilities":n.selectedFacilities,"output.unsplit.search.status.complete":n.status.complete,"output.unsplit.search.status.iterationCount":n.status.iterationCount,"output.unsplit.search.status.converged":n.status.converged,"output.unsplit.search.status.iterationLimitReached":n.status.iterationLimitReached,"output.unsplit.search.status.approximation":n.status.approximation},"output.status.complete":t.status.complete,"output.status.invalidCount":t.status.invalidCount,"output.status.iterationCount":t.status.iterationCount,"output.status.converged":t.status.converged,"output.status.iterationLimitReached":t.status.iterationLimitReached,"output.status.approximation":t.status.approximation,"output.status.inputIncomplete":t.status.inputIncomplete}}}var Z=[[.12,.64,.86,1],[.48,.65,.26,1],[.94,.48,.17,1]],Q=2,$=Z.length,pe=C({parameters:T,caption:`Synthetic costs. Thick links carry more demand. The gesture changes the left site capacity.`,createInputs:({world:e})=>({demandPositions:Float32Array.of(e.width*.22,.72,e.width*.78,.72),facilityPositions:Float32Array.of(e.width*.16,.28,e.width*.5,.28,e.width*.84,.28)}),build(e,t,n){let r=t=>e.allocate(t,`uint32`,1).view,i=e.allocate(`capacities`,`uint32`,$),a=e.allocate(`selected`,`uint32`,$),o=e.allocate(`allocation`,`uint32`,Q*$),s=e.allocate(`optimality-gap`,`uint32`,1);return e.graph.add(new Y({selectCount:2,costs:e.upload(`costs`,`uint32`,Uint32Array.of(1,0,3,7,0,1)).view,demand:e.upload(`demand`,`uint32`,Uint32Array.of(3,1)).view,capacities:i.view,fixedFacilities:n.fixedFacilities===1?e.upload(`fixed-facilities`,`uint32`,Uint32Array.of(1,0,1)).view:void 0,output:{selectedFacilities:a.view,allocation:o.view,objective:r(`objective`),lowerBound:r(`lower-bound`),optimalityGap:s.view,status:{complete:r(`complete`),invalidCount:r(`invalid-count`),iterationCount:r(`iteration-count`),converged:r(`converged`),iterationLimitReached:r(`iteration-limit-reached`),approximation:r(`approximation`),inputIncomplete:r(`input-incomplete`)}}})),{outputs:{selected:a,allocation:o,gap:s,demandPositions:e.upload(`demand-positions`,`float32x2`,t.demandPositions),facilityPositions:e.upload(`facility-positions`,`float32x2`,t.facilityPositions)},update:e=>i.write(Uint32Array.of(e.capacities,50,3))}},rebuildOn:[`fixedFacilities`],async afterRun({inputs:e,outputs:t,upload:n}){let[r,i]=await Promise.all([t.allocation.buffer.readAsync(),t.selected.buffer.readAsync()]),a=new Uint32Array(r.buffer,r.byteOffset,Q*$),o=new Uint32Array(i.buffer,i.byteOffset,$);return Z.flatMap((t,r)=>{if(!o[r])return[];let i=e.facilityPositions[r*2],s=e.facilityPositions[r*2+1],c=[];for(let t=0;t<Q;t++){let o=a[t*$+r];o!==0&&c.push({segments:n(`link-${r}-${t}`,`float32x4`,Float32Array.of(e.demandPositions[t*2],e.demandPositions[t*2+1],i,s)),radius:1.5+o*2.5})}return[{color:t,links:c,position:n(`selected-${r}`,`float32x2`,Float32Array.of(i,s))}]})},interaction:w(T,{kind:`reach`,hint:`change left capacity`,x:`capacities`,decorate:(e,t,{inputs:n,outputs:r,peek:i})=>{let a=i(r.gap)?.[0],o=`capacity ${e.capacities} quanta`;return{glyphs:[{shape:`ring`,at:[n.facilityPositions[0],n.facilityPositions[1]],radius:.045+e.capacities*.012}],readout:a===void 0?o:a===4294967295?`${o} · no allocation`:`${o} · gap ${a}`}}}),draw:({outputs:e,extra:t,theme:n})=>[{layer:`dots`,context:!0,positions:e.facilityPositions,radius:10},...(t??[]).flatMap(e=>e.links.map(t=>({layer:`lines`,...t,color:e.color}))),{layer:`dots`,context:!0,positions:e.demandPositions,radius:7,color:[...n.ink,1]},...(t??[]).map(e=>({layer:`dots`,positions:e.position,radius:15,color:e.color}))]});export{pe as default};