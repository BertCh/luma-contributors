import{d as e}from"./construction-snapshot-DoJVhTks.js";import{a as t,s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as i}from"./wgsl-common-BKrfDSni.js";var a=`GPURasterZonalStatistics`,o=256,s=4096,c=4194304,l=Math.floor(4294967295/o),u=2*Float32Array.BYTES_PER_ELEMENT,d=`
fn needsWeightPairs(weight: f32, squaredWeight: f32, denominator: f32) -> bool {
  // Switch when subtraction can lose at least eight bits or squaring leaves the normal range.
  return weight > 0.0 && isFiniteValue(weight) &&
    (!isFiniteValue(squaredWeight) || bitcast<u32>(squaredWeight) < 0x00800000u ||
      denominator <= weight * 0.00390625);
}

struct WeightPairs {
  weight: f32,
  denominator: f32,
}

fn mergeWeightPairs(first: WeightPairs, second: WeightPairs, totalWeight: f32) -> WeightPairs {
  // Each partial carries W and 2 * P / totalWeight, where P is its sum of distinct pair products.
  // Merge with the cross term. Divide the larger factor first to preserve tiny weights and
  // avoid ever forming a product of two large weights.
  let largerShare = max(first.weight, second.weight) / totalWeight;
  let cross = (2.0 * largerShare) * min(first.weight, second.weight);
  return WeightPairs(first.weight + second.weight, first.denominator + second.denominator + cross);
}`;function f(e,t,n,r){let i=n?1:Math.max(1,Math.min(Math.ceil(e/s),Math.floor(Math.min(c,r)/(t*u)))),a=i>1?t*i:0;return{blockCount:i,cellsPerBlock:Math.floor(e/i),extraCells:e%i,partialCount:a,partialByteLength:a*u,commandCount:i>1?6:4}}function p(t,s){let{id:c,ordering:l,plan:u,weights:f,weightSum:p,weightSquareSums:h,weightDenominators:g}=s,_=g.length,v=e(t,`${c}-weight-pair-count`,`uint32`,1),y=e(t,`${c}-weight-pair-zones`,`uint32`,_),b=[r(t,{id:`${c}-weight-pair-reset`,operation:a,view:v,type:`u32`,value:`0u`}),n(t,{id:`${c}-weight-denominators`,operation:a,invocationCount:_,bindings:[{name:`weightSums`,view:p,type:`f32`,access:`read`},{name:`weightSquareSums`,view:h,type:`f32`,access:`read`},{name:`valueCounts`,view:s.validCount,type:`u32`,access:`read`},{name:`weightDenominators`,view:g,type:`f32`,access:`read_write`},{name:`flaggedZones`,view:y,type:`u32`,access:`read_write`},{name:`flaggedCount`,view:v,type:`atomic<u32>`,access:`read_write`}],declarations:`${i}${d}`,body:`let weightSum = weightSums[weightSumsOffset + index];
  var denominator = 0.0;
  if (weightSum != 0.0) {
    let squaredWeight = weightSquareSums[weightSquareSumsOffset + index];
    denominator = weightSum - squaredWeight / weightSum;
    if (valueCounts[valueCountsOffset + index] >= 2u && needsWeightPairs(weightSum, squaredWeight, denominator)) {
      let slot = atomicAdd(&flaggedCount[flaggedCountOffset], 1u);
      flaggedZones[flaggedZonesOffset + slot] = index;
    }
  }
  weightDenominators[weightDenominatorsOffset + index] = denominator;`})],x=u.partialCount?e(t,`${c}-weight-pair-partials`,`float32`,u.partialCount*2):void 0,S=x?{name:`blockPairs`,view:x,type:`f32`,access:`read_write`}:{name:`weightDenominators`,view:g,type:`f32`,access:`read_write`};return b.push(...m(t,{id:`${c}-weight-pair-reduce`,flaggedCount:v,flaggedZones:y,weightSum:p,blocksPerZone:u.blockCount,bindings:[{name:`weights`,view:f,type:`f32`,access:`read`},...l?[{name:`sortedRows`,view:l.sortedRows,type:`u32`,access:`read`},{name:`segmentOffsets`,view:l.segmentOffsets,type:`u32`,access:`read`}]:[{name:`zones`,view:s.zones,type:`u32`,access:`read`}],S],accumulate:l?`let begin = segmentOffsets[segmentOffsetsOffset + zone];
    let end = segmentOffsets[segmentOffsetsOffset + zone + 1u];
    for (var row = begin + localInvocationIndex; row < end; row += ${o}u) {
      let cell = sortedRows[sortedRowsOffset + row];
      let cellWeight = weights[weightsOffset + cell];
      if (cellWeight > 0.0) {
        pairs = mergeWeightPairs(pairs, WeightPairs(cellWeight, 0.0), totalWeight);
      }
    }`:`let block = task % ${u.blockCount}u;
    let begin = block * ${u.cellsPerBlock}u + min(block, ${u.extraCells}u);
    let end = begin + ${u.cellsPerBlock}u + u32(block < ${u.extraCells}u);
    for (var cell = begin + localInvocationIndex; cell < end; cell += ${o}u) {
      if (zones[zonesOffset + cell] == zone) {
        let cellWeight = weights[weightsOffset + cell];
        if (cellWeight > 0.0) {
          pairs = mergeWeightPairs(pairs, WeightPairs(cellWeight, 0.0), totalWeight);
        }
      }
    }`,publish:x?`blockPairs[blockPairsOffset + task * 2u] = partialPairs[0].weight;
      blockPairs[blockPairsOffset + task * 2u + 1u] = partialPairs[0].denominator;`:`weightDenominators[weightDenominatorsOffset + zone] = partialPairs[0].denominator;`})),x&&b.push(...m(t,{id:`${c}-weight-pair-merge`,flaggedCount:v,flaggedZones:y,weightSum:p,blocksPerZone:1,bindings:[{name:`blockPairs`,view:x,type:`f32`,access:`read`},{name:`weightDenominators`,view:g,type:`f32`,access:`read_write`}],accumulate:`let begin = task * ${u.blockCount}u;
    let end = begin + ${u.blockCount}u;
    for (var block = begin + localInvocationIndex; block < end; block += ${o}u) {
      let offset = blockPairsOffset + block * 2u;
      pairs = mergeWeightPairs(pairs, WeightPairs(blockPairs[offset], blockPairs[offset + 1u]), totalWeight);
    }`,publish:`weightDenominators[weightDenominatorsOffset + zone] = partialPairs[0].denominator;`})),b}function m(e,r){let{id:s,flaggedCount:c,flaggedZones:u,weightSum:f,blocksPerZone:p}=r,m=Math.min(u.length,Math.floor(l/p)),h=m*p,g=t(e,{id:`${s}-dispatch`,operation:a,count:c,maximumItemCount:m,invocationsPerItem:p*o,workgroupSize:o});return[g.updateNode,n(e,{id:s,operation:a,invocationCount:h*o,workgroupSize:o,guardIndex:!1,condition:g.condition,bindings:[{name:`flaggedCount`,view:c,type:`u32`,access:`read`},{name:`flaggedZones`,view:u,type:`u32`,access:`read`},{name:`weightSums`,view:f,type:`f32`,access:`read`},...r.bindings],declarations:`${i}${d}
var<workgroup> activeTaskCount: u32;
var<workgroup> partialPairs: array<WeightPairs, ${o}>;`,body:`if (workgroupIndex >= ${h}u) { return; }
  if (localInvocationIndex == 0u) {
    activeTaskCount = flaggedCount[flaggedCountOffset] * ${p}u;
  }
  let taskCount = workgroupUniformLoad(&activeTaskCount);
  for (var task = workgroupIndex; task < taskCount; task += ${h}u) {
    let zone = flaggedZones[flaggedZonesOffset + task / ${p}u];
    let totalWeight = weightSums[weightSumsOffset + zone];
    var pairs = WeightPairs(0.0, 0.0);
    ${r.accumulate}
    partialPairs[localInvocationIndex] = pairs;
    workgroupBarrier();
    for (var stride = ${o/2}u; stride > 0u; stride /= 2u) {
      if (localInvocationIndex < stride) {
        partialPairs[localInvocationIndex] = mergeWeightPairs(
          partialPairs[localInvocationIndex], partialPairs[localInvocationIndex + stride], totalWeight);
      }
      workgroupBarrier();
    }
    if (localInvocationIndex == 0u) {
      ${r.publish}
    }
    workgroupBarrier();
    if (taskCount - task <= ${h}u) { break; }
  }`})]}export{p as n,f as r,d as t};