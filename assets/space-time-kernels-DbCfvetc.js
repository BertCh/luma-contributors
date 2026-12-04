import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{o as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as i}from"./permutation-random-DeOcgHca.js";import{t as a}from"./permutation-shuffle-zu7WXW69.js";import{_ as o,j as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as c}from"./construction-snapshot-DoJVhTks.js";var l={observed:0,pairCount:1,timeClosePairs:2,expected:3,permutationMean:4,permutationVariance:5,greaterCount:6,lesserCount:7,pseudoPGreater:8,pseudoPLesser:9,pseudoPTwoSided:10,zScore:11},{observed:u,...d}=l;({...d});function f(e){let{seed:t,permutationCount:n}=e;if(!Number.isSafeInteger(t)||t<0)throw Error(`space-time seed must be a non-negative safe integer`);o(`space-time`,`permutationCount`,n,1,2**31-1);let r=e.timeThreshold??0;if(Number.isNaN(r)||r<0)throw Error(`space-time timeThreshold must be non-negative`);let i=new Uint32Array(4);return i[0]=t%2**32,i[1]=Math.floor(t/2**32),i[2]=n,i[3]=new Uint32Array(new Float32Array([r]).buffer)[0],i}function p(t,n,r,i,a=`pseudoPGreater`){f(n),e(`space-time`,`summaryField`,a,[`pseudoPGreater`,`pseudoPLesser`,`pseudoPTwoSided`]);let o=Math.min(n.permutationCount,r);return{alternative:a===`pseudoPTwoSided`?`two-sided`:a===`pseudoPLesser`?`lesser`:`greater`,pValueConstruction:a===`pseudoPTwoSided`?`doubled-minimum-tail`:`upper-tail-count`,...t===`mantel`?{inferenceCountDefinition:`usable-correlations`}:{},requestedPermutationCount:o,...i===void 0?{...t===`mantel`?{}:{permutationCount:o},stoppingRule:{method:`fixed-count`}}:{stoppingRule:{method:`besag-clifford`,stopAfterExceedances:i}},seed:n.seed,multipleTesting:`none`,testedRowsDefinition:t===`knox`?`all unordered event pairs listed in the spatial pair list, counted once`:`all unordered event pairs listed in the distance band, counted once`}}var m=64,h={cursor:0,exceedances:1,stopIndex:2,shiftDistance:4,shiftTime:5};function g(e){let t=64;for(;Math.ceil(e/t)>256;)t*=2;return t}function _(e,n,r,i){n===void 0?t(e,!i,`output.permutationCount needs stopAfterExceedances`):(o(e,`stopAfterExceedances`,n,1,r),t(e,!!i,`stopAfterExceedances needs output.permutationCount`),s(i,[`uint32`],`${e} output.permutationCount`),t(e,!(i.length<1),`output.permutationCount needs 1 row`))}function v(e,t){let{id:i,operation:a,state:o,statistics:s,parameters:c,common:l}=t,u=t.comparisonStatistics??s,d=g(t.slotCount),f=Math.ceil(t.slotCount/d),p=n(e,{id:`${i}-stop-dispatch`,operation:a,shapes:[[d*t.groupsPerSlot*t.workgroupSize,t.workgroupSize],[d,m]]}),_=e=>({name:`state`,view:o,type:`u32`,access:e}),v=t.statisticType===`u32`?`0u`:`0.0`,y=(e,t)=>{let{condition:n,extraResources:r}=p.getGate(t);return{id:e,condition:{...n,id:`${e}-gate`},extraResources:r}},b=h,x=[r(e,{id:`${i}-stop-reset`,operation:a,variant:`stop-reset`,bindings:[_(`read_write`),p.binding],invocationCount:1,body:`state[stateOffset + ${b.cursor}u] = 0u;
  state[stateOffset + ${b.exceedances}u] = 0u;
  state[stateOffset + ${b.stopIndex}u] = 0u;
  ${p.armWGSL}`})];for(let n=0;n<f;n++)x.push(t.createPartialsNode(y(`${i}-batch-${n}-partials`,0)),t.createReduceNode(y(`${i}-batch-${n}-reduce`,1)),...t.createComparisonNode?[t.createComparisonNode(y(`${i}-batch-${n}-compare`,1))]:[],r(e,{id:`${i}-batch-${n}-scan`,operation:a,variant:`stop-scan`,bindings:[{name:`parameters`,view:c,type:`u32`,access:`read`},{name:`statistics`,view:u,type:t.statisticType,access:`read`},_(`read_write`),p.binding],invocationCount:1,declarations:`${l}
const BATCH_SIZE: u32 = ${d}u;
const STOP_AFTER: u32 = ${t.stopAfterExceedances}u;`,body:`let permutations = readPermutationCount();
  let cursor = state[stateOffset + ${b.cursor}u];
  if (state[stateOffset + ${b.stopIndex}u] != 0u || cursor * BATCH_SIZE > permutations) {
    return;
  }
  let observed = statistics[statisticsOffset];
  var exceedances = state[stateOffset + ${b.exceedances}u];
  var stopIndex = 0u;
  for (var offset = 0u; offset < BATCH_SIZE; offset++) {
    let slot = cursor * BATCH_SIZE + offset;
    if (slot > permutations) {
      break;
    }
    if (slot > 0u && statistics[statisticsOffset + slot] >= observed) {
      exceedances++;
      if (exceedances == STOP_AFTER) {
        stopIndex = slot;
        break;
      }
    }
  }
  state[stateOffset + ${b.exceedances}u] = exceedances;
  state[stateOffset + ${b.stopIndex}u] = stopIndex;
  state[stateOffset + ${b.cursor}u] = cursor + 1u;
  if (stopIndex != 0u || (cursor + 1u) * BATCH_SIZE > permutations) {
    ${p.disarmWGSL}
  }`}));return x.push(r(e,{id:`${i}-stop-finalize`,operation:a,variant:`stop-finalize`,bindings:[{name:`parameters`,view:c,type:`u32`,access:`read`},_(`read`),{name:`statistics`,view:s,type:t.statisticType,access:`read_write`}],invocationCount:s.length,declarations:l,body:`let stopIndex = state[stateOffset + ${b.stopIndex}u];
  let used = select(readPermutationCount(), stopIndex, (stopIndex != 0u));
  if (index > used) {
    statistics[statisticsOffset + index] = ${v};
  }`})),x}function y(e,t){return c(e,`${t}-stop-state`,`uint32`,8)}var b=2**16,x=2**24-1;function S(e){return Math.ceil(e/64)}function C(e,t=256){let n=Math.max(1,Math.min(256,t,e));return[n,Math.ceil(e/n)]}function w(e,t){return r(e,{id:`${t.id}-pair-mask`,operation:t.operation,variant:`pair-mask`,bindings:[{name:`offsets`,view:t.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.neighbors,type:`u32`,access:`read`},{name:`pairMask`,view:t.pairMask,type:`u32`,access:`read_write`}],invocationCount:t.rows,declarations:`const ROWS: u32 = ${t.rows}u;`,body:`let start = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  for (var entry = start; entry < end; entry++) {
    let other = neighbors[neighborsOffset + entry];
    var counted = other < ROWS && other != index;
    if (counted) {
      for (var earlier = start; earlier < entry; earlier++) {
        if (neighbors[neighborsOffset + earlier] == other) {
          counted = false;
          break;
        }
      }
    }
    if (counted && other < index) {
      for (var mirror = offsets[offsetsOffset + other]; mirror < offsets[offsetsOffset + other + 1u]; mirror++) {
        if (neighbors[neighborsOffset + mirror] == index) {
          counted = false;
          break;
        }
      }
    }
    pairMask[pairMaskOffset + entry] = select(0u, 1u, counted);
  }`})}function T(e,t,n,r){return`
${i}
const ROWS: u32 = ${e}u;
const BLOCKS: u32 = ${n}u;
const ROWS_PER_BLOCK: u32 = ${r}u;
const MAXIMUM_PERMUTATIONS: u32 = ${t}u;
fn readSeedKey() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}
fn readPermutationCount() -> u32 {
  return clamp(parameters[parametersOffset + 2u], 1u, MAXIMUM_PERMUTATIONS);
}
fn readTimeThreshold() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 3u]);
}
`}function E(e,t){return`
${a(t)}
const SPACE_TIME_WORKGROUP_SIZE: u32 = 64u;
const GROUPS_PER_SLOT: u32 = ${S(e)}u;
fn getPermutedRow(row: u32, slot: u32) -> u32 {
  if (slot == 0u) {
    return row;
  }
  return getSwapOrNotPermutationIndex(row, ROWS);
}
`}var D=`let workgroup = index / SPACE_TIME_WORKGROUP_SIZE;
  let slot = workgroup / GROUPS_PER_SLOT;
  let block = (workgroup - slot * GROUPS_PER_SLOT) * SPACE_TIME_WORKGROUP_SIZE + localInvocationIndex;
  let permutations = readPermutationCount();
  if (slot > 0u && slot <= permutations) {
    loadSwapOrNotRounds(readSeedKey(), slot, ROWS, localInvocationIndex, SPACE_TIME_WORKGROUP_SIZE);
  }
  workgroupBarrier();
  let runsSlot = slot <= permutations && block < BLOCKS;`,O=`let workgroup = index / SPACE_TIME_WORKGROUP_SIZE;
  let localSlot = workgroup / GROUPS_PER_SLOT;
  let slot = state[stateOffset] * BATCH_SIZE + localSlot;
  let block = (workgroup - localSlot * GROUPS_PER_SLOT) * SPACE_TIME_WORKGROUP_SIZE + localInvocationIndex;
  let permutations = readPermutationCount();
  if (slot > 0u && slot <= permutations) {
    loadSwapOrNotRounds(readSeedKey(), slot, ROWS, localInvocationIndex, SPACE_TIME_WORKGROUP_SIZE);
  }
  workgroupBarrier();
  let runsSlot = slot <= permutations && block < BLOCKS;`;function k(e,t){let n=l,r=t!==void 0,i=t=>e===`u32`?`f32(${t})`:t;return`
  ${r?`let stopIndex = state[stateOffset + ${h.stopIndex}u];
  let permutations = select(readPermutationCount(), stopIndex, (stopIndex != 0u));
  permutationsUsed[permutationsUsedOffset] = permutations;`:`let permutations = readPermutationCount();`}
  let observed = statistics[statisticsOffset];
  ${e===`f32`?`let nullCenter = statistics[statisticsOffset + 1u];`:``}
  var greater = 0u;
  var lesser = 0u;
  var sumDeviation = 0.0;
  for (var slot = 1u; slot <= permutations; slot++) {
    let value = statistics[statisticsOffset + slot];
    if (value >= observed) { greater++; }
    if (value <= observed) { lesser++; }
    sumDeviation += ${e===`u32`?`f32(i32(value) - i32(observed))`:`value - nullCenter`};
  }
  let permutationCount = f32(permutations);
  let meanDeviation = sumDeviation / permutationCount;
  var sumSquares = 0.0;
  for (var slot = 1u; slot <= permutations; slot++) {
    let value = statistics[statisticsOffset + slot];
    let deviation = ${e===`u32`?`f32(i32(value) - i32(observed))`:`value - nullCenter`} - meanDeviation;
    sumSquares += deviation * deviation;
  }
  let variance = select(0.0, sumSquares / (permutationCount - 1.0), permutations > 1u);
  let mean = ${e===`u32`?i(`observed`):`nullCenter`} + meanDeviation;
  let pGreater = ${r?`select(f32(greater + 1u) / (permutationCount + 1.0), min(1.0, ${t}.0 / f32(max(stopIndex, 1u))), (stopIndex != 0u))`:`f32(greater + 1u) / (permutationCount + 1.0)`};
  let pLesser = f32(lesser + 1u) / (permutationCount + 1.0);
  summary[summaryOffset + ${n.observed}u] = ${i(`observed`)};
  summary[summaryOffset + ${n.pairCount}u] = observedPairs;
  summary[summaryOffset + ${n.timeClosePairs}u] = timeClosePairs;
  summary[summaryOffset + ${n.expected}u] = expected;
  summary[summaryOffset + ${n.permutationMean}u] = mean;
  summary[summaryOffset + ${n.permutationVariance}u] = variance;
  summary[summaryOffset + ${n.greaterCount}u] = f32(greater);
  summary[summaryOffset + ${n.lesserCount}u] = f32(lesser);
  summary[summaryOffset + ${n.pseudoPGreater}u] = pGreater;
  summary[summaryOffset + ${n.pseudoPLesser}u] = pLesser;
  summary[summaryOffset + ${n.pseudoPTwoSided}u] = min(1.0, 2.0 * min(pGreater, pLesser));
  let zScore = (${i(`observed`)} - mean) / sqrt(variance);
  summary[summaryOffset + ${n.zScore}u] = select(bitcast<f32>(parameters[parametersOffset + 3u] | 0x7fc00000u), zScore, variance > 0.0);
`}export{p as _,w as a,S as c,h as d,y as f,l as g,_ as h,D as i,E as l,g as m,b as n,C as o,v as p,x as r,T as s,O as t,k as u,f as v};