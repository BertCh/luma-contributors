import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n}from"./location-allocation-construction-Bs5UuzsN.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{o as i,s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as o}from"./gpu-sort-DJW-ayr2.js";import{t as s}from"./load-balanced-for-each-CnGbwNEl.js";import{t as c}from"./sorted-segment-offsets-CEdZBaHs.js";import{t as l}from"./spatial-output-validation-j0DABPkV.js";import{m as u}from"./wgsl-common-BKrfDSni.js";import{C as d,D as f,O as p,_ as m,f as h,j as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";function y(e){return[{name:`rowOffsets`,view:e.offsets,type:`u32`,access:`read`},{name:`rowFacilities`,view:e.facilities,type:`u32`,access:`read`},{name:`rowCosts`,view:e.costs,type:`f32`,access:`read`}]}function b(e){return[{name:`columnOffsets`,view:e.columnOffsets,type:`u32`,access:`read`},{name:`columnEntries`,view:e.columnEntries,type:`u32`,access:`read`}]}var x=`
fn getSparseRowCost(row: u32, facility: u32) -> f32 {
  var low = rowOffsets[rowOffsetsOffset + row];
  let end = rowOffsets[rowOffsetsOffset + row + 1u];
  var high = end;
  while (low < high) {
    let middle = (low + high) >> 1u;
    if (rowFacilities[rowFacilitiesOffset + middle] < facility) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < end && rowFacilities[rowFacilitiesOffset + low] == facility) {
    return rowCosts[rowCostsOffset + low];
  }
  // A runtime value: a constant-expression bitcast to infinity does not compile.
  return bitcast<f32>(0x7f800000u | (facility & 0u));
}`;function S(e,t){let{sparse:n,status:r}=t,i=n.facilities.length,o=n.offsets.length-1;return[a(e,{id:`${t.id}-validate-offsets`,operation:t.operation,variant:`sparse-validate-offsets`,invocationCount:Math.max(i,o+1),bindings:[{name:`rowOffsets`,view:n.offsets,type:`u32`,access:`read`},{name:`rowCosts`,view:n.costs,type:`f32`,access:`read`},{name:`status`,view:r,type:`atomic<u32>`,access:`read_write`}],declarations:t.declarations,body:`if (index <= DEMAND_COUNT) {
    let offset = rowOffsets[rowOffsetsOffset + index];
    var bad = false;
    if (index == 0u) { bad = bad || offset != 0u; }
    if (index == DEMAND_COUNT) {
      bad = bad || offset != SPARSE_ENTRY_COUNT;
    } else {
      bad = bad || offset > rowOffsets[rowOffsetsOffset + index + 1u];
    }
    if (bad) {
      atomicAdd(&status[statusOffset + 3u], 1u);
    }
  }
  if (index < SPARSE_ENTRY_COUNT && isInvalid(rowCosts[rowCostsOffset + index])) {
    atomicAdd(&status[statusOffset + 3u], 1u);
  }`}),s(e,{id:`${t.id}-validate-rows`,operation:t.operation,variant:`sparse-validate-rows`,offsets:n.offsets,itemCapacity:i,bindings:[{name:`rowFacilities`,view:n.facilities,type:`u32`,access:`read`},{name:`status`,view:r,type:`atomic<u32>`,access:`read_write`}],declarations:`${t.declarations}
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  let facility = rowFacilities[rowFacilitiesOffset + item];
  var bad = facility >= FACILITY_COUNT;
  if (item > loadBalancedOffsets[loadBalancedOffsetsOffset + row] &&
      rowFacilities[rowFacilitiesOffset + item - 1u] >= facility) {
    bad = true;
  }
  if (bad) {
    atomicAdd(&status[statusOffset + 3u], 1u);
  }
}`})]}function C(e,t){let{id:n,sparse:i,facilityCount:l}=t,u=i.facilities.length,d=(t,i)=>r(e,`${n}-transpose-${t}`,`uint32`,i),f=d(`entry-rows`,u),p=d(`entry-ids`,u),m=d(`entry-keys`,u),h=d(`sorted-keys`,u),g=d(`sorted-entry-ids`,u),_=d(`column-offsets`,l+1),v=d(`column-entries`,2*u);return{nodes:[s(e,{id:`${n}-transpose-rows`,operation:t.operation,variant:`sparse-transpose-rows`,offsets:i.offsets,itemCapacity:u,bindings:[{name:`rowFacilities`,view:i.facilities,type:`u32`,access:`read`},{name:`entryRows`,view:f,type:`u32`,access:`read_write`},{name:`entryIds`,view:p,type:`u32`,access:`read_write`},{name:`entryKeys`,view:m,type:`u32`,access:`read_write`}],declarations:`${t.declarations}
fn visitLoadBalancedItem(row: u32, item: u32, lane: u32) {
  entryRows[entryRowsOffset + item] = row;
  entryIds[entryIdsOffset + item] = item;
  // Invalid facilities (reported by validation) get the excluded key, which sorts last.
  entryKeys[entryKeysOffset + item] = min(rowFacilities[rowFacilitiesOffset + item], FACILITY_COUNT);
}`}),...new o({id:`${n}-transpose-sort`,keys:m,values:p,outputKeys:h,outputValues:g,keyBits:Math.max(1,l.toString(2).length)}).getCommandNodes(e),c(e,{id:`${n}-transpose-offsets`,operation:t.operation,variant:`sparse-transpose-offsets`,segmentCount:l,sortedKeys:h,segmentOffsets:_}),a(e,{id:`${n}-transpose-gather`,operation:t.operation,variant:`sparse-transpose-gather`,invocationCount:u,bindings:[{name:`rowCosts`,view:i.costs,type:`f32`,access:`read`},{name:`entryRows`,view:f,type:`u32`,access:`read`},{name:`sortedEntryIds`,view:g,type:`u32`,access:`read`},{name:`columnEntries`,view:v,type:`u32`,access:`read_write`}],body:`let entry = sortedEntryIds[sortedEntryIdsOffset + index];
  columnEntries[columnEntriesOffset + 2u * index] = entryRows[entryRowsOffset + entry];
  columnEntries[columnEntriesOffset + 2u * index + 1u] = bitcast<u32>(rowCosts[rowCostsOffset + entry]);`})],transpose:{columnOffsets:_,columnEntries:v}}}function w(e){let t=[e];for(;t[t.length-1]>256;)t.push(Math.ceil(t[t.length-1]/256));return t}function T(e,t){let n=`GPULocationAllocation`,o=w(t.facilityCount),s=o.map((n,i)=>r(e,`${t.id}-list-prefix-${i}`,`uint32`,n)),c=o.map((n,i)=>r(e,`${t.id}-list-totals-${i}`,`uint32`,Math.ceil(n/256))),l=i(e,{id:`${t.id}-list-dispatch`,operation:n,shapes:o.map(e=>[e,256])}),u=(e,t,n=!1)=>({name:e,view:t,type:`u32`,access:n?`read_write`:`read`}),d=[u(`selected`,t.selected),u(`status`,t.status),u(`swapState`,t.swapState)],f=`swapState[swapStateOffset] == 0u && status[statusOffset + 3u] == 0u`;return r=>{let i=`${t.id}-swap-${r}-list`,p=[a(e,{id:`${i}-dispatch`,operation:n,variant:`swap-list-dispatch`,invocationCount:1,bindings:[u(`swapDispatch`,t.swapDispatch),l.binding],body:`if (swapDispatch[swapDispatchOffset] != 0u) { ${l.armWGSL} }
else { ${l.disarmWGSL} }`})];for(let r=0;r<o.length;r++){let m=o[r];p.push(a(e,{id:`${i}-scan-${r}`,operation:n,variant:`swap-list-scan`,invocationCount:m,workgroupSize:256,guardIndex:!1,...l.getGate(r),bindings:[...r===0?[...d,u(`selectedList`,t.selectedList,!0)]:[u(`input`,c[r-1])],u(`prefix`,s[r],!0),u(`totals`,c[r],!0)],declarations:`var<workgroup> scan: array<u32, 256>;`,body:`var value = 0u;
if (index < ${m}u) {
  ${r===0?`value = select(0u, 1u, ${f} && selected[selectedOffset + index] != 0u);
  if (index < ${t.slots}u) { selectedList[selectedListOffset + index] = 0xffffffffu; }`:`value = input[inputOffset + index];`}
}
scan[localInvocationIndex] = value;
workgroupBarrier();
for (var stride = 1u; stride < 256u; stride <<= 1u) {
  var previous = 0u;
  if (localInvocationIndex >= stride) { previous = scan[localInvocationIndex - stride]; }
  workgroupBarrier();
  scan[localInvocationIndex] += previous;
  workgroupBarrier();
}
if (index < ${m}u) { prefix[prefixOffset + index] = scan[localInvocationIndex]; }
if (localInvocationIndex == 255u && workgroupIndex < ${Math.ceil(m/256)}u) {
  totals[totalsOffset + workgroupIndex] = scan[localInvocationIndex];
}`}))}for(let t=o.length-2;t>=0;t--)p.push(a(e,{id:`${i}-offset-${t}`,operation:n,variant:`swap-list-offset`,invocationCount:o[t],workgroupSize:256,...l.getGate(t),bindings:[u(`prefix`,s[t],!0),u(`parent`,s[t+1])],body:`let blockIndex = index / 256u;
if (blockIndex > 0u) { prefix[prefixOffset + index] += parent[parentOffset + blockIndex - 1u]; }`}));return p.push(a(e,{id:`${i}-scatter`,operation:n,variant:`swap-list-scatter`,invocationCount:t.facilityCount,workgroupSize:256,...l.getGate(0),bindings:[...d,u(`prefix`,s[0]),u(`selectedList`,t.selectedList,!0),u(`slotOfFacility`,t.slotOfFacility,!0)],body:`var slot = 0xffffffffu;
if (${f} && selected[selectedOffset + index] != 0u) {
  let rank = prefix[prefixOffset + index] - 1u;
  if (rank < ${t.slots}u) { slot = rank; selectedList[selectedListOffset + slot] = index; }
}
slotOfFacility[slotOfFacilityOffset + index] = slot;`})),p}}var E=`GPULocationAllocation`,D=256;function O(e,t,n){let{id:o,props:s,demandCount:c}=t,{output:l,facilityCount:u}=s,d=s.sparseCosts,{declarations:f,swapState:p,weightBinding:m,coverageBinding:h,demandWeightExpression:g}=n,_=s.maximumFacilityCount,v=_*u,S=s.operation===`maximum-coverage`,C=[{name:`scoreScale`,view:n.scoreScale,type:`u32`,access:`read`}],w=S?`let costScoreExponent = 0;
  let reachScoreExponent = getAllocationWeightExponent(scoreScale[scoreScaleOffset + 2u]);
  let costScoreLimit = getUnreachableCost();`:`// High bit requests the full input scale when a positive-weight row is unreachable.
  var requiredScale = 0u;
  for (var demand = localInvocationIndex; demand < DEMAND_COUNT; demand += SWAP_WORKGROUP_SIZE) {
    let weight = bitcast<u32>(${g});
    let nearest = demandData[demandDataOffset + demand * 3u];
    if (weight != 0u && weight < 0x7f800000u) {
      var rowScale = 0u;
      if ((nearest & 0x7fffffffu) >= 0x7f800000u) {
        rowScale = 0x80000000u | scoreScale[scoreScaleOffset + 1u];
      } else if ((nearest & 0x7fffffffu) != 0u) {
        // Extra demand-count headroom bounds a whole sparse loss/extra sum of capped costs.
        rowScale = u32(max(0, getAllocationValueExponent(nearest) + getAllocationValueExponent(weight) + ${2*Math.ceil(Math.log2(c))} - 120));
      }
      requiredScale = max(requiredScale, rowScale);
    }
  }
  sharedScale[localInvocationIndex] = requiredScale;
  workgroupBarrier();
  for (var stride = SWAP_WORKGROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
    if (localInvocationIndex < stride) {
      sharedScale[localInvocationIndex] = max(sharedScale[localInvocationIndex], sharedScale[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  let costScoreExponent = i32(sharedScale[0] & 0x7fffffffu);
  let reachScoreExponent = getAllocationWeightExponent(scoreScale[scoreScaleOffset + 2u]);
  var sumObjective = 0.0;
  for (var demand = localInvocationIndex; demand < DEMAND_COUNT; demand += SWAP_WORKGROUP_SIZE) {
    let nearest = bitcast<f32>(demandData[demandDataOffset + demand * 3u]);
    if (isReachable(nearest)) {
      sumObjective += getAllocationScoreCost(nearest, ${g}, costScoreExponent);
    }
  }
  sharedB[localInvocationIndex] = sumObjective;
  workgroupBarrier();
  for (var stride = SWAP_WORKGROUP_SIZE / 2u; stride > 0u; stride >>= 1u) {
    if (localInvocationIndex < stride) { sharedB[localInvocationIndex] += sharedB[localInvocationIndex + stride]; }
    workgroupBarrier();
  }
  let currentObjective = sharedB[0];
  var costScoreLimit = getUnreachableCost();
  if ((sharedScale[0] & 0x80000000u) == 0u) { costScoreLimit = 2.0 * currentObjective; }
  // All lanes must finish reading the objective before the next reduction reuses sharedB.
  workgroupBarrier();`,O=(t,n,i)=>r(e,`${o}-swap-${t}`,n,i),k=O(`demand-data`,`uint32`,c*3),A=O(`selected-list`,`uint32`,_),j=O(`slot-of-facility`,`uint32`,u),M=O(`totals`,`float32`,3*_+5),N=O(`pair-scores`,`float32`,2*v),P=S?`coverageDistance[coverageDistanceOffset]`:`0.0`,F=d?_+1:1,I=i(e,{id:`${o}-swap-dispatch`,operation:E,shapes:[[1],[c],[F*D,D],[u],[D,D]]}),L=T(e,{id:o,facilityCount:u,slots:_,selected:l.selectedFacilities,status:l.status,swapState:p,swapDispatch:I.view,selectedList:A,slotOfFacility:j}),R=I.binding,z=`if (cost < nearestCost) {
      secondCost = nearestCost;
      nearestCost = cost;
      nearestSlot = slot;
    } else if (cost < secondCost) {
      secondCost = cost;
    }
    if (isReachable(cost) && cost <= threshold) {
      coveringCount++;
      coveringSlot = slot;
    }`,B=`for (var slot = 0u; slot < SWAP_SLOTS; slot++) {
    let facility = selectedList[selectedListOffset + slot];
    if (facility == NONE) { break; }
    let cost = ${d?`getSparseRowCost(demand, facility)`:`costs[costsOffset + demand * FACILITY_COUNT + facility]`};
    ${z}
  }`,V=d?`let rowStart = rowOffsets[rowOffsetsOffset + demand];
  let rowEnd = rowOffsets[rowOffsetsOffset + demand + 1u];
  if (rowEnd - rowStart <= SWAP_SLOTS) {
    for (var entry = rowStart; entry < rowEnd; entry++) {
      let slot = slotOfFacility[slotOfFacilityOffset + rowFacilities[rowFacilitiesOffset + entry]];
      if (slot == NONE) { continue; }
      let cost = rowCosts[rowCostsOffset + entry];
      ${z}
    }
  } else {
    ${B}
  }`:B,H=[...d?[...y(d),{name:`slotOfFacility`,view:j,type:`u32`,access:`read`}]:[{name:`costs`,view:s.costs,type:`f32`,access:`read`}],{name:`selectedList`,view:A,type:`u32`,access:`read`},{name:`demandData`,view:k,type:`u32`,access:`read_write`},...h],U=e=>d?`let columnEnd = columnOffsets[columnOffsetsOffset + candidate + 1u];
  for (var entry = columnOffsets[columnOffsetsOffset + candidate]; entry < columnEnd; entry++) {
    let demand = columnEntries[columnEntriesOffset + 2u * entry];
    let c = bitcast<f32>(columnEntries[columnEntriesOffset + 2u * entry + 1u]);
    ${e}
  }`:`for (var demand = 0u; demand < DEMAND_COUNT; demand++) {
    let c = costs[costsOffset + demand * FACILITY_COUNT + candidate];
    ${e}
  }`,W=[...d?b(n.transpose):[{name:`costs`,view:s.costs,type:`f32`,access:`read`}],{name:`slotOfFacility`,view:j,type:`u32`,access:`read`},{name:`demandData`,view:k,type:`u32`,access:`read`},{name:`swapTotals`,view:M,type:`f32`,access:`read`},...d?[]:[{name:`selectedList`,view:A,type:`u32`,access:`read`}],{name:`pairScores`,view:N,type:`f32`,access:`read_write`},...m,...h],G=U(S?`let weight = getAllocationScoreCost(1.0, ${g}, reachScoreExponent);
    if (isReachable(c) && c <= threshold) {
      let count = demandData[demandDataOffset + demand * 3u];
      let sole = demandData[demandDataOffset + demand * 3u + 2u];
      if (count == 0u) {
        gainCover += weight;
      } else if (sole != NONE) {
        pairScores[pairScoresOffset + 2u * (sole * FACILITY_COUNT + candidate)] += weight;
      }
    }`:`let weight = ${g};
    let scoreWeight = getAllocationScoreCost(1.0, weight, reachScoreExponent);
    let nearest = bitcast<f32>(demandData[demandDataOffset + demand * 3u]);
    let second = bitcast<f32>(demandData[demandDataOffset + demand * 3u + 1u]);
    let slot = demandData[demandDataOffset + demand * 3u + 2u];
    if (c < nearest) {
      // gain(i): the candidate beats the nearest selected facility (or reaches an unreached row).
      if (isReachable(nearest)) {
        gainCost += getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit) - getAllocationSwapCost(c, weight, costScoreExponent, costScoreLimit);
      } else {
        gainReach += scoreWeight;
        gainCost -= getAllocationSwapCost(c, weight, costScoreExponent, costScoreLimit);
      }
    }
    if (slot != NONE && c < second) {
      // extra(i, r): the row loses its nearest facility r but the candidate beats the second.
      var extraReach = 0.0;
      var extraCost = 0.0;
      if (isReachable(second)) {
        extraCost = getAllocationSwapCost(second, weight, costScoreExponent, costScoreLimit) - max(getAllocationSwapCost(c, weight, costScoreExponent, costScoreLimit), getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit));
      } else {
        extraReach = scoreWeight;
        // min(nearest, c) - c - nearest = -max(nearest, c), without an overflowing intermediate.
        extraCost = -max(getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit), getAllocationSwapCost(c, weight, costScoreExponent, costScoreLimit));
      }
      let pair = pairScoresOffset + 2u * (slot * FACILITY_COUNT + candidate);
      pairScores[pair] += extraReach;
      pairScores[pair + 1u] += extraCost;
    }`),K=U(S?`let weight = getAllocationScoreCost(1.0, ${g}, reachScoreExponent);
    let count = demandData[demandDataOffset + demand * 3u];
    let sole = demandData[demandDataOffset + demand * 3u + 2u];
    if (count == 0u) {
      if (isReachable(c) && c <= threshold) { gainCover += weight; }
    } else if (sole != NONE && (!isReachable(c) || c > threshold)) {
      // The only covering facility leaves and the candidate does not cover the row.
      pairScores[pairScoresOffset + 2u * (sole * FACILITY_COUNT + candidate)] -= weight;
    }`:`let weight = ${g};
    let scoreWeight = getAllocationScoreCost(1.0, weight, reachScoreExponent);
    let nearest = bitcast<f32>(demandData[demandDataOffset + demand * 3u]);
    let second = bitcast<f32>(demandData[demandDataOffset + demand * 3u + 1u]);
    let slot = demandData[demandDataOffset + demand * 3u + 2u];
    if (c < nearest) {
      if (isReachable(nearest)) {
        gainCost += getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit) - getAllocationSwapCost(c, weight, costScoreExponent, costScoreLimit);
      } else {
        gainReach += scoreWeight;
        gainCost -= getAllocationSwapCost(c, weight, costScoreExponent, costScoreLimit);
      }
    } else if (slot != NONE) {
      // The row loses its nearest facility and falls back to the cheaper of the second and the
      // candidate (c >= nearest here, so the candidate does not beat the nearest).
      let kept = min(second, c);
      if (kept > nearest) {
        let pair = pairScoresOffset + 2u * (slot * FACILITY_COUNT + candidate);
        if (isReachable(kept)) {
          pairScores[pair + 1u] += getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit) - getAllocationSwapCost(kept, weight, costScoreExponent, costScoreLimit);
        } else {
          pairScores[pair] -= scoreWeight;
          pairScores[pair + 1u] += getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit);
        }
      }
    }`),q=d?G:K,J=d?`swapTotals[swapTotalsOffset + 3u * slot]`:`0.0`,Y=d?`swapTotals[swapTotalsOffset + 3u * slot + 2u] < 0.5`:`selectedList[selectedListOffset + slot] == NONE`,X=S?`let improvement = gainCover + ${J} + pairScores[pairScoresOffset + pair];
    if (improvement > SWAP_TOLERANCE * scale) {
      pairScores[pairScoresOffset + pair] = improvement;
      pairScores[pairScoresOffset + pair + 1u] = 0.0;
    } else {
      pairScores[pairScoresOffset + pair] = -1.0;
      pairScores[pairScoresOffset + pair + 1u] = -1.0;
    }`:`let reachGain = gainReach + ${J} + pairScores[pairScoresOffset + pair];
    let improvement = gainCost + ${d?`swapTotals[swapTotalsOffset + 3u * slot + 1u]`:`0.0`} + pairScores[pairScoresOffset + pair + 1u];
    var primary = -1.0;
    var secondary = -1.0;
    if (reachGain > SWAP_TOLERANCE * totalWeight) {
      primary = reachGain;
      secondary = improvement;
    } else if (abs(reachGain) <= SWAP_TOLERANCE * totalWeight && improvement > SWAP_TOLERANCE * scale) {
      primary = 0.0;
      secondary = improvement;
    }
    pairScores[pairScoresOffset + pair] = primary;
    pairScores[pairScoresOffset + pair + 1u] = secondary;`,Z=S?`let weight = getAllocationScoreCost(1.0, ${g}, reachScoreExponent);
    if (removalTarget == SWAP_SLOTS) {
      sumA += weight;
    } else if (demandData[demandDataOffset + demand * 3u + 2u] == removalTarget) {
      sumA -= weight;
    }`:`let weight = ${g};
    let scoreWeight = getAllocationScoreCost(1.0, weight, reachScoreExponent);
    let nearest = bitcast<f32>(demandData[demandDataOffset + demand * 3u]);
    let second = bitcast<f32>(demandData[demandDataOffset + demand * 3u + 1u]);
    if (removalTarget == SWAP_SLOTS) {
      sumA += scoreWeight;
    } else if (demandData[demandDataOffset + demand * 3u + 2u] == removalTarget) {
      // loss(r): the row falls back to its second-nearest facility, or becomes unreachable.
      if (isReachable(second)) {
        sumB += getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit) - getAllocationSwapCost(second, weight, costScoreExponent, costScoreLimit);
      } else {
        sumA -= scoreWeight;
        sumB += getAllocationSwapCost(nearest, weight, costScoreExponent, costScoreLimit);
      }
    }`,Q=[a(e,{id:`${o}-swap-init`,operation:E,variant:`swap-init`,invocationCount:1,bindings:[{name:`swapState`,view:p,type:`u32`,access:`read_write`},R],declarations:f,body:`swapState[swapStateOffset] = 0u;
  swapState[swapStateOffset + 1u] = 0u;
  swapState[swapStateOffset + 2u] = NONE;
  ${I.armWGSL}`})];for(let n=0;n<t.maximumSwapIterations;n++){let t=`${o}-swap-${n}`;Q.push(...L(n),a(e,{id:`${t}-prepare`,operation:E,variant:`${s.operation}-swap-prepare${d?`-sparse`:``}`,invocationCount:c,...I.getGate(1),bindings:H,declarations:d?`${f}\n${x}`:f,body:`let demand = index;
  var nearestCost = getUnreachableCost();
  var secondCost = getUnreachableCost();
  var nearestSlot = NONE;
  var coveringCount = 0u;
  var coveringSlot = NONE;
  let threshold = ${P};
  ${V}
  demandData[demandDataOffset + demand * 3u] = ${S?`coveringCount`:`bitcast<u32>(nearestCost)`};
  demandData[demandDataOffset + demand * 3u + 1u] = ${S?`0u`:`bitcast<u32>(secondCost)`};
  demandData[demandDataOffset + demand * 3u + 2u] = ${S?`select(NONE, coveringSlot, coveringCount == 1u)`:`nearestSlot`};`}),a(e,{id:`${t}-${d?`removal`:`totals`}`,operation:E,variant:`${s.operation}-swap-${d?`removal`:`totals`}`,invocationCount:F*D,workgroupSize:D,guardIndex:!1,...I.getGate(2),bindings:[{name:`demandData`,view:k,type:`u32`,access:`read`},{name:`selectedList`,view:A,type:`u32`,access:`read`},{name:`swapTotals`,view:M,type:`f32`,access:`read_write`},...C,...m],declarations:`${f}
const SWAP_WORKGROUP_SIZE: u32 = ${D}u;
var<workgroup> sharedA: array<f32, ${D}>;
var<workgroup> sharedB: array<f32, ${D}>;
${S?``:`var<workgroup> sharedScale: array<u32, ${D}>;`}`,body:`let removalTarget = ${d?`workgroupIndex`:`SWAP_SLOTS`};
  ${w}
  var sumA = 0.0;
  var sumB = ${S?`0.0`:`select(0.0, currentObjective, removalTarget == SWAP_SLOTS && localInvocationIndex == 0u)`};
  for (var demand = localInvocationIndex; demand < DEMAND_COUNT; demand += SWAP_WORKGROUP_SIZE) {
    ${Z}
  }
  sharedA[localInvocationIndex] = sumA;
  sharedB[localInvocationIndex] = sumB;
  workgroupBarrier();
  for (var stride = SWAP_WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      sharedA[localInvocationIndex] += sharedA[localInvocationIndex + stride];
      sharedB[localInvocationIndex] += sharedB[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    if (removalTarget == SWAP_SLOTS) {
      swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS] = ${S?`sharedA[0]`:`sharedB[0]`};
      swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 1u] = sharedA[0];
      swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 2u] = f32(costScoreExponent);
      swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 3u] = f32(reachScoreExponent);
      swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 4u] = costScoreLimit;
    } else {
      swapTotals[swapTotalsOffset + 3u * removalTarget] = sharedA[0];
      swapTotals[swapTotalsOffset + 3u * removalTarget + 1u] = sharedB[0];
      swapTotals[swapTotalsOffset + 3u * removalTarget + 2u] =
        select(0.0, 1.0, selectedList[selectedListOffset + removalTarget] != NONE);
    }
  }`}),a(e,{id:`${t}-score`,operation:E,variant:`${s.operation}-swap-score${d?`-sparse`:``}`,invocationCount:u,...I.getGate(3),bindings:W,declarations:f,body:`let candidate = index;
  let costScoreExponent = i32(swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 2u]);
  let reachScoreExponent = i32(swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 3u]);
  let costScoreLimit = swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 4u];
  let isCandidate = slotOfFacility[slotOfFacilityOffset + candidate] == NONE;
  let threshold = ${P};
  for (var slot = 0u; slot < SWAP_SLOTS; slot++) {
    let pair = pairScoresOffset + 2u * (slot * FACILITY_COUNT + candidate);
    pairScores[pair] = select(-1.0, 0.0, isCandidate);
    pairScores[pair + 1u] = select(-1.0, 0.0, isCandidate);
  }
  if (!isCandidate) {
    return;
  }
  var gainReach = 0.0;
  var gainCost = 0.0;
  var gainCover = 0.0;
  ${q}
  let scale = swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS];
  let totalWeight = swapTotals[swapTotalsOffset + 3u * SWAP_SLOTS + 1u];
  for (var slot = 0u; slot < SWAP_SLOTS; slot++) {
    let pair = 2u * (slot * FACILITY_COUNT + candidate);
    if (${Y}) {
      pairScores[pairScoresOffset + pair] = -1.0;
      pairScores[pairScoresOffset + pair + 1u] = -1.0;
      continue;
    }
    ${X}
  }`}),a(e,{id:`${t}-choose`,operation:E,variant:`swap-choose`,invocationCount:D,workgroupSize:D,guardIndex:!1,...I.getGate(4),bindings:[{name:`pairScores`,view:N,type:`f32`,access:`read`},{name:`swapState`,view:p,type:`u32`,access:`read_write`}],declarations:`${f}
const PAIR_COUNT: u32 = ${v}u;
const SWAP_WORKGROUP_SIZE: u32 = ${D}u;
var<workgroup> sharedScore: array<f32, ${D}>;
var<workgroup> sharedSecondary: array<f32, ${D}>;
var<workgroup> sharedPair: array<u32, ${D}>;
fn isBetterPair(
  score: f32, secondary: f32, pair: u32, bestScore: f32, bestSecondary: f32, bestPair: u32
) -> bool {
  if (score != bestScore) { return score > bestScore; }
  if (secondary != bestSecondary) { return secondary > bestSecondary; }
  return pair < bestPair;
}`,body:`var bestPair = NONE;
var bestScore = -1.0;
var bestSecondary = -1.0;
if (swapState[swapStateOffset] == 0u) {
  for (var pair = localInvocationIndex; pair < PAIR_COUNT; pair += SWAP_WORKGROUP_SIZE) {
    let score = pairScores[pairScoresOffset + 2u * pair];
    let secondary = pairScores[pairScoresOffset + 2u * pair + 1u];
    if (isBetterPair(score, secondary, pair, bestScore, bestSecondary, bestPair)) {
      bestPair = pair;
      bestScore = score;
      bestSecondary = secondary;
    }
  }
}
sharedScore[localInvocationIndex] = bestScore;
sharedSecondary[localInvocationIndex] = bestSecondary;
sharedPair[localInvocationIndex] = bestPair;
workgroupBarrier();
for (var stride = SWAP_WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
  if (localInvocationIndex < stride &&
      isBetterPair(
        sharedScore[localInvocationIndex + stride],
        sharedSecondary[localInvocationIndex + stride],
        sharedPair[localInvocationIndex + stride],
        sharedScore[localInvocationIndex],
        sharedSecondary[localInvocationIndex],
        sharedPair[localInvocationIndex])) {
    sharedScore[localInvocationIndex] = sharedScore[localInvocationIndex + stride];
    sharedSecondary[localInvocationIndex] = sharedSecondary[localInvocationIndex + stride];
    sharedPair[localInvocationIndex] = sharedPair[localInvocationIndex + stride];
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u) {
  // A qualifying pair has a non-negative primary score; -1 marks "no swap".
  swapState[swapStateOffset + 2u] = select(NONE, sharedPair[0], sharedScore[0] >= 0.0);
}`}),a(e,{id:`${t}-apply`,operation:E,variant:`swap-apply`,invocationCount:1,bindings:[{name:`selected`,view:l.selectedFacilities,type:`u32`,access:`read_write`},{name:`selectedList`,view:A,type:`u32`,access:`read`},{name:`swapState`,view:p,type:`u32`,access:`read_write`},R],declarations:f,body:`if (swapState[swapStateOffset] != 0u) {
  return;
}
let pair = swapState[swapStateOffset + 2u];
if (pair == NONE) {
  swapState[swapStateOffset] = 1u;
  ${I.disarmWGSL}
  return;
}
selected[selectedOffset + selectedList[selectedListOffset + pair / FACILITY_COUNT]] = 0u;
selected[selectedOffset + pair % FACILITY_COUNT] = 1u;
swapState[swapStateOffset + 1u] = swapState[swapStateOffset + 1u] + 1u;`}))}return Q}var k=`GPULocationAllocation`,A=256,j={selectedFacilityCount:0,uncoveredDemandCount:1,complete:2,invalidCount:3,swapIterationCount:4,converged:5,iterationLimitReached:6,length:7},M=1e3,N=64,P=60,F=1e-6;function I(e){return h(e,8)}function L(e){return h(e,4)}function R(e){return h(e,12)}function z(e){return h(e,8)}function B(e){return h(e,8)}function V(e,t){return`${e?`if (index < DEMAND_COUNT && isInvalid(demandWeights[demandWeightsOffset + index])) {
    atomicAdd(&status[statusOffset + 3u], 1u);
  }`:``}
  ${t?`if (index == 0u && isInvalid(coverageDistance[coverageDistanceOffset])) {
    atomicAdd(&status[statusOffset + 3u], 1u);
  }`:``}`}var H=class{id;props;demandCount;maximumSwapIterations;estimatedCommandNodeCount;constructor(t){t=n(t),this.id=t.id??`location-allocation`,this.props=t;let{id:r}=this,{output:i}=t;if(e(r,[`p-median`,`maximum-coverage`,`set-covering`].includes(t.operation),`operation must be p-median, maximum-coverage or set-covering; received ${t.operation}`),e(r,!(t.costs&&t.sparseCosts),`costs and sparseCosts are mutually exclusive`),e(r,!(!t.costs&&!t.sparseCosts),`requires costs or sparseCosts`),m(r,`facilityCount`,t.facilityCount),t.costs)g(t.costs,[`float32`],`${r} costs`),e(r,!(t.costs.length<t.facilityCount||t.costs.length%t.facilityCount!==0),`costs length must be a positive multiple of facilityCount`),this.demandCount=t.costs.length/t.facilityCount;else{let n=t.sparseCosts;g(n.offsets,[`uint32`],`${r} sparseCosts.offsets`),g(n.facilities,[`uint32`],`${r} sparseCosts.facilities`),g(n.costs,[`float32`],`${r} sparseCosts.costs`),e(r,!(n.offsets.length<2),`sparseCosts.offsets must hold demand rows + 1 offsets`),e(r,!(n.facilities.length<1||n.facilities.length!==n.costs.length),`sparseCosts.facilities and costs must be equally long and not empty`),this.demandCount=n.offsets.length-1}m(r,`maximumFacilityCount`,t.maximumFacilityCount,1,t.facilityCount);let a=t.maximumSwapIterations;a!==void 0&&m(r,`maximumSwapIterations`,a,0,M),t.operation===`set-covering`?(e(r,!a,`set-covering has no swap phase; omit maximumSwapIterations`),this.maximumSwapIterations=0):this.maximumSwapIterations=a??100,t.demandWeights&&(g(t.demandWeights,[`float32`],`${r} demandWeights`),e(r,t.demandWeights.length===this.demandCount,`demandWeights length must equal the demand row count`)),t.operation===`p-median`?t.coverageDistance&&g(t.coverageDistance,[`float32`],`${r} coverageDistance`):(e(r,!!t.coverageDistance,`coverageDistance is required for ${t.operation}`),g(t.coverageDistance,[`float32`],`${r} coverageDistance`),e(r,!(t.coverageDistance.length<1),`coverageDistance must hold one value`));for(let[n,i,a]of[[`costsComplete`,t.costsComplete,`uint32`],[`costLimit`,t.costLimit,`float32`]])i&&(g(i,[a],`${r} ${n}`),e(r,i.length===1,`${n} must contain exactly one row`));g(i.selectedFacilities,[`uint32`],`${r} output.selectedFacilities`),g(i.assignments,[`uint32`],`${r} output.assignments`),g(i.status,[`uint32`],`${r} output.status`),g(i.objective,[`float32`],`${r} output.objective`),e(r,!(i.selectedFacilities.length<t.facilityCount),`output.selectedFacilities must hold one flag per facility`),e(r,!(i.assignments.length<this.demandCount),`output.assignments must hold one row per demand`),e(r,!(i.objective.length<1),`output.objective must hold one value`),e(r,!(i.status.length<j.length),`output.status must hold ${j.length} words`),i.assignedCosts&&(g(i.assignedCosts,[`float32`],`${r} output.assignedCosts`),e(r,!(i.assignedCosts.length<this.demandCount),`output.assignedCosts must hold one row per demand`)),l(r,i,[[i.selectedFacilities,i.assignments,i.objective,i.status],{read:[i.selectedFacilities],write:[i.assignments,i.assignedCosts]}]),v(r,[i.selectedFacilities,i.assignments,i.assignedCosts,i.objective,i.status],[...this.getCostViews(),t.demandWeights,t.coverageDistance,t.costsComplete,t.costLimit]);let o=this.maximumSwapIterations>0,s=t.sparseCosts?2+Number(t.demandWeights!==void 0||t.operation!==`p-median`)+3+N:1;this.estimatedCommandNodeCount=2+Number(!!(t.costsComplete||t.costLimit))+Number(!!t.sparseCosts)+1+s+Number(t.operation===`p-median`||o&&t.demandWeights!==void 0)+3*t.maximumFacilityCount+(o?1+(6+2*w(t.facilityCount).length)*this.maximumSwapIterations:0),_(r,this.estimatedCommandNodeCount)}getCostViews(){let{costs:e,sparseCosts:t}=this.props;return e?[e]:[t.offsets,t.facilities,t.costs]}getSwapNodes(e,t){return O(e,this,t)}getSparseSetupNodes(e,t){let{id:n,props:r,demandCount:i}=this,o=r.sparseCosts,{declarations:s,weightBinding:c,coverageBinding:l,needsCoverage:u}=t,d=[...S(e,{id:n,operation:k,sparse:o,declarations:s,status:r.output.status})];(r.demandWeights||u)&&d.push(a(e,{id:`${n}-validate-inputs`,operation:k,variant:`validate-sparse-inputs`,invocationCount:Math.max(i,1),bindings:[...c,...l,{name:`status`,view:r.output.status,type:`atomic<u32>`,access:`read_write`}],declarations:s,body:V(r.demandWeights!==void 0,u)}));let{nodes:f,transpose:p}=C(e,{id:n,operation:k,sparse:o,facilityCount:r.facilityCount,declarations:s});return d.push(...f),{nodes:d,transpose:p}}getCommandNodes(n){let{id:o,props:s,demandCount:c}=this,{output:l,facilityCount:h}=s;if(f(o,n,[...this.getCostViews(),s.demandWeights,s.coverageDistance,s.costsComplete,s.costLimit,l.selectedFacilities,l.assignments,l.assignedCosts,l.objective,l.status]),t(n,o,{...Object.fromEntries(this.getCostViews().map((e,t)=>[`costs[${t}]`,e])),demandWeights:s.demandWeights,...s.operation===`p-median`?{}:{coverageDistance:s.coverageDistance},costsComplete:s.costsComplete,costLimit:s.costLimit,...l}),m(o,`facilityCount`,s.facilityCount,1,I(n.device)),s.costs?p(o,`costs rows`,s.costs.length,L(n.device)):p(o,`sparseCosts entries`,s.sparseCosts.facilities.length,z(n.device)),p(o,`demand rows`,c,R(n.device)),this.maximumSwapIterations>0){let t=B(n.device);e(o,!(s.maximumFacilityCount*s.facilityCount>t),`swap phase needs maximumFacilityCount * facilityCount <= ${t}; reduce them or set maximumSwapIterations: 0`)}for(let[e,t]of[[`demand scratch`,c*(this.maximumSwapIterations>0?12:4)],[`facility scores`,h*8],[`swap totals`,this.maximumSwapIterations>0?(3*s.maximumFacilityCount+5)*4:0],[`swap pair scores`,this.maximumSwapIterations>0?8*s.maximumFacilityCount*h:0],[`sparse transpose entries`,s.sparseCosts?s.sparseCosts.facilities.length*8:0],[`sparse transpose offsets`,s.sparseCosts?(h+1)*4:0],[`swap dispatch`,this.maximumSwapIterations>0?P:0]])d(n.device,o,e,t,`reduce demand or facility counts`);let g=r(n,`${o}-best-costs`,`float32`,c),_=r(n,`${o}-facility-scores`,`float32`,2*h),v=r(n,`${o}-chosen-facility`,`uint32`,3),S=r(n,`${o}-demand-objectives`,`float32`,c),C=r(n,`${o}-uncovered`,`uint32`,c),w=s.operation===`p-median`?0:s.operation===`maximum-coverage`?1:2,T=w!==0,E=this.maximumSwapIterations,D=s.sparseCosts,O=D?y(D):[{name:`costs`,view:s.costs,type:`f32`,access:`read`}],M=`const DEMAND_COUNT: u32 = ${c}u;
const FACILITY_COUNT: u32 = ${h}u;${D?`\nconst SPARSE_ENTRY_COUNT: u32 = ${D.facilities.length}u;`:``}
const MAXIMUM_FACILITIES: u32 = ${s.maximumFacilityCount}u;
const MODE: u32 = ${w}u;
const NONE: u32 = 0xffffffffu;
${u}
fn isInvalid(value: f32) -> bool { return isNanBits(value) || value < 0.0; }
// Non-finite constant-expression bitcasts are invalid WGSL; a function-local var is runtime.
fn getUnreachableCost() -> f32 {
  var bits = 0x7f800000u;
  return bitcast<f32>(bits);
}
// Inspect the representation explicitly: every finite nonnegative cost is reachable.
fn isReachable(cost: f32) -> bool { return (bitcast<u32>(cost) & 0x7fffffffu) < 0x7f800000u; }
// Leave ordinary scores in caller units. At overflow risk, all candidates share the same
// binary exponent, with headroom for the complete demand sum and finite weighted products.
fn getAllocationValueExponent(bits: u32) -> i32 {
  let exponent = i32((bits >> 23u) & 255u);
  if (exponent != 0) { return exponent - 127; }
  return 31 - i32(countLeadingZeros(bits & 0x7fffffu)) - 149;
}
fn getAllocationWeightExponent(weightMaximum: u32) -> i32 {
  return max(0, getAllocationValueExponent(weightMaximum) + ${Math.ceil(Math.log2(c))} - 120);
}
fn getAllocationProductExponent(cost: u32, weight: u32) -> u32 {
  // Exclude zero products; independent maxima can belong to different, noncontributing rows.
  if (cost == 0u || weight == 0u || cost >= 0x7f800000u || weight >= 0x7f800000u) { return 0u; }
  return u32(max(0, getAllocationValueExponent(cost) + getAllocationValueExponent(weight) + ${Math.ceil(Math.log2(c))} - 120));
}
fn getAllocationScoreCost(cost: f32, weight: f32, exponent: i32) -> f32 {
  if (!isReachable(weight)) { return cost * weight; }
  if (exponent == 0) { return cost * weight; }
  if (cost == 0.0 || weight == 0.0) { return 0.0; }
  let costParts = frexp(cost);
  let weightParts = frexp(weight);
  return ldexp(costParts.fract * weightParts.fract, costParts.exp + weightParts.exp - exponent);
}
// A cost above twice the current objective cannot improve a fully reachable solution. Clip
// weighted costs before differencing, so a huge sparse loss and its extra term cannot erase
// the useful gain. Check the exponent before ldexp, avoiding an overflowing intermediate.
fn getAllocationSwapCost(cost: f32, weight: f32, exponent: i32, limit: f32) -> f32 {
  if (!isReachable(limit)) { return getAllocationScoreCost(cost, weight, exponent); }
  if (limit == 0.0 || cost == 0.0 || weight == 0.0) { return 0.0; }
  let costParts = frexp(cost);
  let weightParts = frexp(weight);
  let productExponent = costParts.exp + weightParts.exp - exponent;
  if (productExponent > getAllocationValueExponent(bitcast<u32>(limit)) + 2) { return limit; }
  return min(ldexp(costParts.fract * weightParts.fract, productExponent), limit);
}`,N=`${M}
const MAXIMUM_SWAPS: u32 = ${E}u;
const SWAP_SLOTS: u32 = ${s.maximumFacilityCount}u;
const SWAP_TOLERANCE: f32 = ${F};`,H=E>0?r(n,`${o}-swap-state`,`uint32`,3):void 0,U=s.demandWeights?[{name:`demandWeights`,view:s.demandWeights,type:`f32`,access:`read`}]:[],W=T?[{name:`coverageDistance`,view:s.coverageDistance,type:`f32`,access:`read`}]:[],G=s.demandWeights?`demandWeights[demandWeightsOffset + demand]`:`1.0`,K=T?i(n,{id:`${o}-greedy-dispatch`,operation:k,shapes:[[h],[c]]}):null,q=K?[K.binding]:[],J=D?this.getSparseSetupNodes(n,{declarations:M,weightBinding:U,coverageBinding:W,needsCoverage:T}):void 0,Y=[a(n,{id:`${o}-initialize`,operation:k,variant:`initialize`,invocationCount:Math.max(h,c,j.length),bindings:[{name:`selected`,view:l.selectedFacilities,type:`u32`,access:`read_write`},{name:`assignments`,view:l.assignments,type:`u32`,access:`read_write`},{name:`bestCosts`,view:g,type:`f32`,access:`read_write`},{name:`objective`,view:l.objective,type:`f32`,access:`read_write`},{name:`status`,view:l.status,type:`u32`,access:`read_write`},{name:`chosen`,view:v,type:`u32`,access:`read_write`},...q],declarations:M,body:`if (index < FACILITY_COUNT) {
    selected[selectedOffset + index] = 0u;
  }
  if (index < DEMAND_COUNT) {
    bestCosts[bestCostsOffset + index] = getUnreachableCost();
    assignments[assignmentsOffset + index] = NONE;
  }
  if (index < ${j.length}u) {
    status[statusOffset + index] = select(0u, DEMAND_COUNT, index == 1u);
  }
  if (index == 0u) {
    objective[objectiveOffset] = 0.0;
    // Any value but NONE: the first choose step is not stopped.
    chosen[chosenOffset] = 0u;
    chosen[chosenOffset + 1u] = 0u;
    chosen[chosenOffset + 2u] = ${s.demandWeights?`0u`:`0x3f800000u`};
    ${K?K.armWGSL:``}
  }`}),...J?J.nodes:[a(n,{id:`${o}-validate`,operation:k,variant:`validate`,invocationCount:Math.max(s.costs.length,c,1),bindings:[{name:`costs`,view:s.costs,type:`f32`,access:`read`},...U,...W,{name:`status`,view:l.status,type:`atomic<u32>`,access:`read_write`}],declarations:M,body:`if (index < DEMAND_COUNT * FACILITY_COUNT && isInvalid(costs[costsOffset + index])) {
    atomicAdd(&status[statusOffset + 3u], 1u);
  }
  ${V(s.demandWeights!==void 0,T)}`})]];if(w===0||E>0&&s.demandWeights!==void 0){let e=D?D.costs.length:s.costs.length;Y.push(a(n,{id:`${o}-score-scale`,operation:k,variant:`score-scale`,invocationCount:w===0?Math.max(e,c):c,bindings:[...w===0?D?[{name:`columnEntries`,view:J.transpose.columnEntries,type:`u32`,access:`read`}]:[{name:`costs`,view:s.costs,type:`u32`,access:`read`}]:[],...U,{name:`chosen`,view:v,type:`atomic<u32>`,access:`read_write`}],declarations:M,body:`${w===0?`if (index < ${e}u) {
    let demand = ${D?`columnEntries[columnEntriesOffset + 2u * index]`:`index / FACILITY_COUNT`};
    let bits = ${D?`columnEntries[columnEntriesOffset + 2u * index + 1u]`:`costs[costsOffset + index]`};
    if (demand < DEMAND_COUNT) {
      let weight = bitcast<u32>(${G});
      atomicMax(&chosen[chosenOffset + 1u], getAllocationProductExponent(bits, weight));
    }
  }`:``}
  ${s.demandWeights?`if (index < DEMAND_COUNT) {
    let bits = bitcast<u32>(demandWeights[demandWeightsOffset + index]);
    if (bits < 0x7f800000u) { atomicMax(&chosen[chosenOffset + 2u], bits); }
  }`:``}`}))}for(let e=0;e<s.maximumFacilityCount;e++)Y.push(a(n,{id:`${o}-score-${e}`,operation:k,variant:`${s.operation}-score`,invocationCount:h,...K?K.getGate(0):{},bindings:[...J?b(J.transpose):[{name:`costs`,view:s.costs,type:`f32`,access:`read`}],{name:`selected`,view:l.selectedFacilities,type:`u32`,access:`read`},{name:`bestCosts`,view:g,type:`f32`,access:`read`},{name:`scores`,view:_,type:`f32`,access:`read_write`},{name:`status`,view:l.status,type:`u32`,access:`read`},...w===0?[{name:`chosen`,view:v,type:`u32`,access:`read`}]:[],...U,...W],declarations:M,body:`let facility = index;
  let unavailableScore = select(-1.0, getUnreachableCost(), MODE == 0u);
  if (status[statusOffset + 3u] != 0u || selected[selectedOffset + facility] != 0u) {
    scores[scoresOffset + 2u * facility] = unavailableScore;
    scores[scoresOffset + 2u * facility + 1u] = unavailableScore;
    return;
  }
  let threshold = ${T?`coverageDistance[coverageDistanceOffset]`:`0.0`};
  let costScoreExponent = ${w===0?`i32(chosen[chosenOffset + 1u])`:`0`};
  let reachScoreExponent = ${w===0?`getAllocationWeightExponent(chosen[chosenOffset + 2u])`:`0`};
  // p-median scores are lexicographic: (demand weight left unreachable, weighted cost of the
  // reachable rows). Coverage modes use only the first value: maximum coverage the demand weight
  // newly covered, set covering the number of rows newly covered (a row of weight 0 must still
  // be covered), counted in u32 so the count is exact.
  var score = 0.0;
  var reachableCost = 0.0;
  var newlyCoveredRowCount = 0u;
  ${J?`// Sparse: the facility only changes the rows it lists, so the score is the negated gain
  // (reachable weight won, cost saved), which orders candidates like the dense totals.
  let columnEnd = columnOffsets[columnOffsetsOffset + facility + 1u];
  for (var entry = columnOffsets[columnOffsetsOffset + facility]; entry < columnEnd; entry++) {
    let demand = columnEntries[columnEntriesOffset + 2u * entry];
    let candidate = bitcast<f32>(columnEntries[columnEntriesOffset + 2u * entry + 1u]);
    let current = bestCosts[bestCostsOffset + demand];
    if (MODE == 0u) {
      if (candidate < current) {
        if (isReachable(current)) {
          reachableCost += getAllocationScoreCost(current - candidate, ${G}, costScoreExponent);
        } else {
          score += getAllocationScoreCost(1.0, ${G}, reachScoreExponent);
          reachableCost -= getAllocationScoreCost(candidate, ${G}, costScoreExponent);
        }
      }
    } else if ((!isReachable(current) || current > threshold) && isReachable(candidate) && candidate <= threshold) {
      score += ${G};
      newlyCoveredRowCount += 1u;
    }
  }
  if (MODE == 0u) {
    score = -score;
    reachableCost = -reachableCost;
  }`:`for (var demand = 0u; demand < DEMAND_COUNT; demand++) {
    let current = bestCosts[bestCostsOffset + demand];
    let candidate = costs[costsOffset + demand * FACILITY_COUNT + facility];
    if (MODE == 0u) {
      let next = min(current, candidate);
      if (isReachable(next)) {
        reachableCost += getAllocationScoreCost(next, ${G}, costScoreExponent);
      } else {
        score += getAllocationScoreCost(1.0, ${G}, reachScoreExponent);
      }
    } else if ((!isReachable(current) || current > threshold) && isReachable(candidate) && candidate <= threshold) {
      score += ${G};
      newlyCoveredRowCount += 1u;
    }
  }`}
  if (MODE == 2u) {
    score = f32(newlyCoveredRowCount);
  }
  scores[scoresOffset + 2u * facility] = score;
  scores[scoresOffset + 2u * facility + 1u] = reachableCost;`}),a(n,{id:`${o}-choose-${e}`,operation:k,variant:`${s.operation}-choose`,invocationCount:A,workgroupSize:A,guardIndex:!1,bindings:[{name:`selected`,view:l.selectedFacilities,type:`u32`,access:`read_write`},{name:`scores`,view:_,type:`f32`,access:`read`},{name:`chosen`,view:v,type:`u32`,access:`read_write`},{name:`status`,view:l.status,type:`u32`,access:`read_write`},...q],declarations:`${M}
const CHOOSE_WORKGROUP_SIZE: u32 = ${A}u;
var<workgroup> sharedScore: array<f32, ${A}>;
var<workgroup> sharedSecondary: array<f32, ${A}>;
var<workgroup> sharedFacility: array<u32, ${A}>;
// p-median: lowest (unreachable weight, reachable cost); coverage: highest score.
fn isBetterCandidate(
  score: f32, secondary: f32, facility: u32,
  bestScore: f32, bestSecondary: f32, bestFacility: u32
) -> bool {
  if (MODE == 0u) {
    if (score != bestScore) { return score < bestScore; }
    if (secondary != bestSecondary) { return secondary < bestSecondary; }
    return facility < bestFacility;
  }
  return score > bestScore || (score == bestScore && facility < bestFacility);
}`,body:`var bestFacility = NONE;
  var bestScore = select(-1.0, getUnreachableCost(), MODE == 0u);
  var bestSecondary = select(-1.0, getUnreachableCost(), MODE == 0u);
  let stopped = MODE != 0u && chosen[chosenOffset] == NONE;
  if (status[statusOffset + 3u] == 0u && !stopped) {
    for (var facility = localInvocationIndex; facility < FACILITY_COUNT; facility += CHOOSE_WORKGROUP_SIZE) {
      if (selected[selectedOffset + facility] != 0u) { continue; }
      let score = scores[scoresOffset + 2u * facility];
      let secondary = scores[scoresOffset + 2u * facility + 1u];
      if (isBetterCandidate(score, secondary, facility, bestScore, bestSecondary, bestFacility)) {
        bestFacility = facility;
        bestScore = score;
        bestSecondary = secondary;
      }
    }
  }
  sharedScore[localInvocationIndex] = bestScore;
  sharedSecondary[localInvocationIndex] = bestSecondary;
  sharedFacility[localInvocationIndex] = bestFacility;
  workgroupBarrier();
  for (var stride = CHOOSE_WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride &&
        isBetterCandidate(
          sharedScore[localInvocationIndex + stride],
          sharedSecondary[localInvocationIndex + stride],
          sharedFacility[localInvocationIndex + stride],
          sharedScore[localInvocationIndex],
          sharedSecondary[localInvocationIndex],
          sharedFacility[localInvocationIndex])) {
      sharedScore[localInvocationIndex] = sharedScore[localInvocationIndex + stride];
      sharedSecondary[localInvocationIndex] = sharedSecondary[localInvocationIndex + stride];
      sharedFacility[localInvocationIndex] = sharedFacility[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    bestFacility = sharedFacility[0];
    if (bestFacility != NONE && (MODE == 0u || sharedScore[0] > 0.0)) {
      selected[selectedOffset + bestFacility] = 1u;
      status[statusOffset] += 1u;
    } else {
      bestFacility = NONE;${K?`
      ${K.disarmWGSL}`:``}
    }
    chosen[chosenOffset] = bestFacility;
  }`}),a(n,{id:`${o}-update-${e}`,operation:k,variant:`${s.operation}-update`,invocationCount:c,...K?K.getGate(1):{},bindings:[...O,{name:`bestCosts`,view:g,type:`f32`,access:`read_write`},{name:`chosen`,view:v,type:`u32`,access:`read`}],declarations:D?`${M}\n${x}`:M,body:`let facility = chosen[chosenOffset];
  if (facility != NONE) {
    let candidate = ${D?`getSparseRowCost(index, facility)`:`costs[costsOffset + index * FACILITY_COUNT + facility]`};
    bestCosts[bestCostsOffset + index] = min(bestCosts[bestCostsOffset + index], candidate);
  }`}));E>0&&Y.push(...this.getSwapNodes(n,{declarations:N,swapState:H,scoreScale:v,weightBinding:U,coverageBinding:W,demandWeightExpression:G,transpose:J?.transpose}));let X=l.assignedCosts?`assignedCosts[assignedCostsOffset + demand] = select(bitcast<f32>(0x7f800000u | (demand & 0u)), assignedCost, assigned != NONE);`:``,Z=`let threshold = ${T?`coverageDistance[coverageDistanceOffset]`:`0.0`};
  let isUncovered = assigned == NONE || (MODE != 0u && assignedCost > threshold);
  uncovered[uncoveredOffset + demand] = select(0u, 1u, isUncovered);
  let weight = ${G};
  // p-median sums the reachable rows only; unreachable rows are counted in uncoveredDemandCount.
  demandObjectives[demandObjectivesOffset + demand] = select(
    select(0.0, weight, !isUncovered),
    select(weight * assignedCost, 0.0, isUncovered),
    MODE == 0u
  );`,Q=l.assignedCosts?[{name:`assignedCosts`,view:l.assignedCosts,type:`f32`,access:`read_write`}]:[],$=[{name:`demandObjectives`,view:S,type:`f32`,access:`read_write`},{name:`uncovered`,view:C,type:`u32`,access:`read_write`},...U,...W,...Q];if(D){let e=r(n,`${o}-assigned-cost-scratch`,`float32`,c);Y.push(a(n,{id:`${o}-assign`,operation:k,variant:`${s.operation}-assign-sparse`,invocationCount:c,bindings:[...O,{name:`selected`,view:l.selectedFacilities,type:`u32`,access:`read`},{name:`assignments`,view:l.assignments,type:`u32`,access:`read_write`},{name:`assignedCostScratch`,view:e,type:`f32`,access:`read_write`}],declarations:M,body:`let demand = index;
  var assigned = NONE;
  var assignedCost = getUnreachableCost();
  let rowEnd = min(rowOffsets[rowOffsetsOffset + demand + 1u], SPARSE_ENTRY_COUNT);
  for (var entry = rowOffsets[rowOffsetsOffset + demand]; entry < rowEnd; entry++) {
    let facility = rowFacilities[rowFacilitiesOffset + entry];
    if (facility >= FACILITY_COUNT || selected[selectedOffset + facility] == 0u) { continue; }
    let cost = rowCosts[rowCostsOffset + entry];
    if (isReachable(cost) && (cost < assignedCost || (cost == assignedCost && facility < assigned))) {
      assignedCost = cost;
      assigned = facility;
    }
  }
  assignments[assignmentsOffset + demand] = assigned;
  assignedCostScratch[assignedCostScratchOffset + demand] = assignedCost;`}),a(n,{id:`${o}-objective`,operation:k,variant:`${s.operation}-objective`,invocationCount:c,bindings:[{name:`assignments`,view:l.assignments,type:`u32`,access:`read`},{name:`assignedCostScratch`,view:e,type:`f32`,access:`read`},...$],declarations:M,body:`let demand = index;
  let assigned = assignments[assignmentsOffset + demand];
  let assignedCost = assignedCostScratch[assignedCostScratchOffset + demand];
  ${X}
  ${Z}`}))}else Y.push(a(n,{id:`${o}-assign`,operation:k,variant:`${s.operation}-assign`,invocationCount:c,bindings:[...O,{name:`selected`,view:l.selectedFacilities,type:`u32`,access:`read`},{name:`assignments`,view:l.assignments,type:`u32`,access:`read_write`},...$],declarations:M,body:`let demand = index;
  var assigned = NONE;
  var assignedCost = getUnreachableCost();
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    if (selected[selectedOffset + facility] == 0u) { continue; }
    let cost = costs[costsOffset + demand * FACILITY_COUNT + facility];
    if (isReachable(cost) && (cost < assignedCost || (cost == assignedCost && facility < assigned))) {
      assignedCost = cost;
      assigned = facility;
    }
  }
  assignments[assignmentsOffset + demand] = assigned;
  ${X}
  ${Z}`}));if(Y.push(a(n,{id:`${o}-finalize`,operation:k,variant:`${s.operation}-finalize`,invocationCount:A,workgroupSize:A,guardIndex:!1,bindings:[{name:`demandObjectives`,view:S,type:`f32`,access:`read`},{name:`uncovered`,view:C,type:`u32`,access:`read`},{name:`objective`,view:l.objective,type:`f32`,access:`read_write`},{name:`status`,view:l.status,type:`u32`,access:`read_write`},...E>0?[{name:`swapState`,view:H,type:`u32`,access:`read`}]:[]],declarations:`${N}
const FINALIZE_WORKGROUP_SIZE: u32 = ${A}u;
var<workgroup> sharedObjective: array<f32, ${A}>;
var<workgroup> sharedUncovered: array<u32, ${A}>;`,body:`var uncoveredCount = 0u;
  var objectiveValue = 0.0;
  for (var demand = localInvocationIndex; demand < DEMAND_COUNT; demand += FINALIZE_WORKGROUP_SIZE) {
    uncoveredCount += uncovered[uncoveredOffset + demand];
    objectiveValue += demandObjectives[demandObjectivesOffset + demand];
  }
  sharedObjective[localInvocationIndex] = objectiveValue;
  sharedUncovered[localInvocationIndex] = uncoveredCount;
  workgroupBarrier();
  for (var stride = FINALIZE_WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      sharedObjective[localInvocationIndex] += sharedObjective[localInvocationIndex + stride];
      sharedUncovered[localInvocationIndex] += sharedUncovered[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && status[statusOffset + 3u] == 0u) {
    let selectedCount = status[statusOffset];
    let totalUncovered = sharedUncovered[0];
    objective[objectiveOffset] = select(sharedObjective[0], f32(selectedCount), MODE == 2u);
    status[statusOffset + 1u] = totalUncovered;
    status[statusOffset + 2u] = select(
      0u,
      1u,
      select(selectedCount == MAXIMUM_FACILITIES, totalUncovered == 0u, MODE == 2u)
    );${E>0?`
    status[statusOffset + 4u] = swapState[swapStateOffset + 1u];
    status[statusOffset + 5u] = swapState[swapStateOffset];
    status[statusOffset + 6u] = select(
      0u,
      1u,
      swapState[swapStateOffset] == 0u && swapState[swapStateOffset + 1u] >= MAXIMUM_SWAPS
    );`:``}
  }`})),s.costsComplete||s.costLimit){let e=s.operation!==`p-median`,t=s.costLimit?e?` && coverageDistance[coverageDistanceOffset] <= costLimit[costLimitOffset]`:` && bitcast<u32>(costLimit[costLimitOffset]) == 0x7f800000u`:``;Y.push(a(n,{id:`${o}-costs-complete`,operation:k,variant:`${e?`coverage`:`p-median`}-${s.costLimit?`complete-limit`:`complete`}`,invocationCount:1,bindings:[...s.costsComplete?[{name:`costsComplete`,view:s.costsComplete,type:`u32`,access:`read`}]:[],...s.costLimit?[{name:`costLimit`,view:s.costLimit,type:`f32`,access:`read`}]:[],...s.costLimit&&e?[{name:`coverageDistance`,view:s.coverageDistance,type:`f32`,access:`read`}]:[],{name:`status`,view:l.status,type:`u32`,access:`read_write`}],body:`let isComplete = ${s.costsComplete?`costsComplete[costsCompleteOffset] != 0u`:`true`}${t};
  status[statusOffset + 2u] = select(0u, status[statusOffset + 2u], isComplete);`}))}return Y}};export{w as a,T as i,M as n,x as o,j as r,y as s,H as t};