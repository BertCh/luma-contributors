import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,f as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as o}from"./spatial-context-DmS4L1rK.js";import{C as s,D as c,_ as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as f,t as p}from"./sampling-seed-BxQzSuMW.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./spatial-output-validation-j0DABPkV.js";import{t as g}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as _,t as v}from"./philox-random-CF1QEW4n.js";import{d as y}from"./wgsl-common-BKrfDSni.js";import{n as b}from"./point-process-utils-BGEM_7jZ.js";import{n as x}from"./define-run-CmSjKmXo.js";import{f as S}from"./inputs-whB07slW.js";import{c as C}from"./text-fVlFSh6m.js";import{Bp as w}from"./entry-preview-BpX85BBF.js";import{n as T}from"./gather-45TOX1fq.js";var E=1073741824;function D(t,n,r,i,a=i){e(t,Array.isArray(n),`replacement.oversampleCounts must be an array with one entry per allocation`),e(t,n.length===r.length,`replacement.oversampleCounts must have one entry per allocation`);let o=0,s=0;for(let[e,a]of n.entries()){let{sampleCount:n}=r[e];l(t,`replacement.oversampleCounts[${e}]`,a,0,i-n),o+=a,s+=n+a}return l(t,`replacement.oversampleCounts plus allocations sampleCount`,s,1,Math.min(i,a)),o}var O=4096;function k(e,t){let n=t.sampleCount+t.oversampleCount,r=4,i=1;for(;r<n;)r*=4,i++;let o=t.oversampleCount>0,s=`bitcast<f32>(0x7fc00000u | (index & 0u))`;return a(e,{id:t.id,operation:`GPUSpatialBalancedSample`,variant:`reverse-hierarchical-replacement`,invocationCount:1,bindings:[{name:`poolRows`,view:t.poolRows,type:`u32`,access:`read`},{name:`poolProbabilities`,view:t.poolProbabilities,type:`f32`,access:`read`},{name:`selectedRows`,view:t.selectedRows,type:`u32`,access:`read_write`},{name:`selectedProbabilities`,view:t.selectedProbabilities,type:`f32`,access:`read_write`},{name:`status`,view:t.status,type:`u32`,access:`read_write`},...t.codes?[{name:`codes`,view:t.codes,type:`u32`,access:`read`}]:[],...t.mask?[{name:`mask`,view:t.mask,type:`u32`,access:`read`}]:[],...t.oversampleRows?[{name:`oversampleRows`,view:t.oversampleRows,type:`u32`,access:`read_write`}]:[]],declarations:`
const DRAW_COUNT = ${n}u;
const SAMPLE_COUNT = ${t.sampleCount}u;
const FIRST_POOL = ${t.firstPool}u;
const FIRST_SELECTED = ${t.firstSelected}u;
const FIRST_OVERSAMPLE = ${t.firstOversample}u;
const STATUS_INDEX = ${t.statusIndex}u;
fn poolRow(ordinal: u32) -> u32 {
  return poolRows[poolRowsOffset + FIRST_POOL + ordinal];
}`,body:`for (var slot = 0u; slot < SAMPLE_COUNT; slot++) {
    selectedRows[selectedRowsOffset + FIRST_SELECTED + slot] = 0xffffffffu;
    selectedProbabilities[selectedProbabilitiesOffset + FIRST_SELECTED + slot] =
      ${s};
  }
  if (status[statusOffset + STATUS_INDEX + 1u] != 0u) {
    ${t.oversampleRows?`for (var reserve = 0u; reserve < ${t.oversampleCount}u; reserve++) {
      oversampleRows[oversampleRowsOffset + FIRST_OVERSAMPLE + reserve] = 0xffffffffu;
    }`:``}
    return;
  }

  var hierarchicalStart = 0u;
  ${t.codes?`// Equal-probability circular selection wraps at most once in (code, row) order.
  let firstRow = poolRow(0u);
  let firstCode = codes[codesOffset + firstRow];
  for (var ordinal = 1u; ordinal < DRAW_COUNT; ordinal++) {
    let row = poolRow(ordinal);
    let code = codes[codesOffset + row];
    if (code < firstCode || (code == firstCode && row < firstRow)) {
      hierarchicalStart = ordinal;
      break;
    }
  }`:``}

  ${o?`var visited: array<u32, ${Math.ceil(n/32)}>;
  let rolePhase = u32(poolProbabilities[poolProbabilitiesOffset + ${t.rolePhaseIndex}u]);`:``}
  var orderPosition = 0u;
  ${t.mask?`var respondedBaseCount = 0u;`:``}
  var selectedCount = 0u;
  for (var ordinal = 0u; ordinal < ${o?`${r}u`:`DRAW_COUNT`}; ordinal++) {
    ${o?`// Reverse the base-4 digits by reversing bits and restoring each adjacent pair.
    let reversed = reverseBits(ordinal);
    let reversedPairs = ((reversed & 0xaaaaaaaau) >> 1u) | ((reversed & 0x55555555u) << 1u);
    let hierarchicalRank = ((reversedPairs >> ${32-2*i}u) * DRAW_COUNT) / ${r}u;
    // Unequal subdivisions of the padded rank interval can reach the same site more than once.
    let word = hierarchicalRank >> 5u;
    let bit = 1u << (hierarchicalRank & 31u);
    if ((visited[word] & bit) != 0u) { continue; }
    visited[word] |= bit;
    let poolOrdinal = (hierarchicalStart + hierarchicalRank + rolePhase) % DRAW_COUNT;`:`let poolOrdinal = ordinal;`}
    let row = poolRow(poolOrdinal);
    ${t.oversampleRows?`if (orderPosition >= SAMPLE_COUNT) {
      oversampleRows[oversampleRowsOffset + FIRST_OVERSAMPLE + orderPosition - SAMPLE_COUNT] = row;
    }`:``}
    ${t.mask?`let responds = mask[maskOffset + row] != 0u;
    if (responds && orderPosition < SAMPLE_COUNT) { respondedBaseCount++; }`:``}
    orderPosition++;
    if (selectedCount < SAMPLE_COUNT${t.mask?` && responds`:``}) {
      let destination = FIRST_SELECTED + selectedCount;
      selectedRows[selectedRowsOffset + destination] = row;
      let poolProbability = poolProbabilities[poolProbabilitiesOffset + FIRST_POOL + poolOrdinal];
      selectedProbabilities[selectedProbabilitiesOffset + destination] = ${o?`poolProbability * (f32(SAMPLE_COUNT) / f32(DRAW_COUNT))`:`poolProbability`};
      ${t.poolProbabilityOffset>0?`selectedProbabilities[selectedProbabilitiesOffset + ${t.poolProbabilityOffset}u + destination] = poolProbability;`:``}
      selectedCount++;
    }
  }
  ${t.mask?`if (respondedBaseCount < SAMPLE_COUNT) {
    for (var slot = 0u; slot < selectedCount; slot++) {
      selectedProbabilities[selectedProbabilitiesOffset + FIRST_SELECTED + slot] = ${s};
    }
  }`:``}
  status[statusOffset + STATUS_INDEX] = selectedCount;
  status[statusOffset + STATUS_INDEX + 1u] = select(3u, 0u, selectedCount == SAMPLE_COUNT);`})}var A=4096,j=256,M=16777216,N=256,P=16,F=128,I=[`id`,`spatialContext`,`positions`,`frameIds`,`strata`,`allocations`,`inclusionTickets`,`bounds`,`seed`,`parameters`,`replicate`,`replacement`,`output`],L=class{id;estimatedCommandNodeCount;oversampleCount;props;spatialContext;provenance;constructor(t){let i=r(t,I),a=i.id??`spatial-balanced-sample`,s=i.replacement?r(i.replacement,[`oversampleCounts`,`mask`]):void 0;s&&e(a,Array.isArray(s.oversampleCounts),`replacement.oversampleCounts must be an array with one entry per allocation`);let c=Object.freeze({...i,...s?{replacement:Object.freeze({...s,oversampleCounts:Object.freeze([...s.oversampleCounts])})}:{},allocations:Object.freeze(i.allocations.map(e=>r(e,[`stratumId`,`sampleCount`]))),bounds:Object.freeze([...i.bounds]),output:r(i.output,[`frameIds`,`sourceRows`,`inclusionProbabilities`,`designWeights`,`poolInclusionProbabilities`,`poolDesignWeights`,`oversampleFrameIds`,`status`])});this.id=a,this.props=c,this.spatialContext=o(a,c.spatialContext);let p=c.positions.length;l(a,`positions rows`,p,1,A),l(a,`allocations`,c.allocations.length,1,j);let m=new Set,g=0;for(let t of c.allocations)e(a,Number.isInteger(t.stratumId)&&t.stratumId>=0&&t.stratumId<M&&!m.has(t.stratumId),`allocation stratumId must be a unique integer in [0, 16777215]`),l(a,`allocation sampleCount`,t.sampleCount,1,p),m.add(t.stratumId),g+=t.sampleCount;e(a,g<=p,`allocations must not sample more than rows`);let _=0;if(c.replacement){let{oversampleCounts:e,mask:t}=c.replacement;_=D(a,e,c.allocations,p,O),t&&b(a,`replacement.mask`,t,[`uint32`],p)}this.oversampleCount=_;let y=_>0||c.replacement?.mask!==void 0;this.estimatedCommandNodeCount=3+(c.strata?257:F)+(c.strata||c.inclusionTickets?34:0)+c.allocations.length*(y?2:1)+(c.replacement?.oversampleCounts.filter(e=>e>0).length??0)+ +(_>0)+(c.output.poolInclusionProbabilities||c.output.poolDesignWeights?1:0),u(a,this.estimatedCommandNodeCount),c.strata||e(a,c.allocations.length===1&&c.allocations[0].stratumId===0,`without strata, allocations must be the single stratum 0`),e(a,c.bounds.every(e=>Number.isFinite(Math.fround(e))),`bounds must be finite in float32`),e(a,Math.fround(c.bounds[2])>Math.fround(c.bounds[0])&&Math.fround(c.bounds[3])>Math.fround(c.bounds[1]),`bounds must have a positive extent on both axes`),f(a,c.seed,c.parameters!==void 0),l(a,`replicate`,c.replicate??0,0,4294967295),c.parameters&&b(a,`parameters`,c.parameters,[`uint32`],2),b(a,`positions`,c.positions,[`float32x2`],p),b(a,`frameIds`,c.frameIds,[`uint32`],p),c.strata&&b(a,`strata`,c.strata,[`uint32`],p),c.inclusionTickets&&b(a,`inclusionTickets`,c.inclusionTickets,[`uint32`],p),b(a,`output.frameIds`,c.output.frameIds,[`uint32`],g),c.output.sourceRows&&b(a,`output.sourceRows`,c.output.sourceRows,[`uint32`],g),e(a,c.output.oversampleFrameIds!==void 0==_>0,`output.oversampleFrameIds must be supplied exactly when the total oversample count is positive`),c.output.oversampleFrameIds&&b(a,`output.oversampleFrameIds`,c.output.oversampleFrameIds,[`uint32`],_),b(a,`output.inclusionProbabilities`,c.output.inclusionProbabilities,[`float32`],g);for(let[e,t]of[[`poolInclusionProbabilities`,c.output.poolInclusionProbabilities],[`poolDesignWeights`,c.output.poolDesignWeights]])t&&b(a,`output.${e}`,t,[`float32`],g);b(a,`output.designWeights`,c.output.designWeights,[`float32`],g),b(a,`output.status`,c.output.status,[`uint32`],c.allocations.length*2),d(a,c.output,{positions:c.positions,frameIds:c.frameIds,strata:c.strata,inclusionTickets:c.inclusionTickets,parameters:c.parameters,"replacement.mask":c.replacement?.mask});let x=Object.values(c.output).filter(e=>e!==void 0);h(a,c.output,[[c.output.frameIds,c.output.inclusionProbabilities,c.output.designWeights,c.output.sourceRows],[c.output.poolInclusionProbabilities,c.output.poolDesignWeights]]);for(let[t,r]of x.entries())e(a,!x.slice(0,t).some(e=>n(e,r)),`output views must not overlap`);this.provenance=Object.freeze({generator:`Philox4x32-10`,purpose:v.spatialBalancedSampling.id,seed:c.seed??0,replicate:c.replicate??0,levels:16,design:`hierarchical-circular-systematic`,parameterSource:c.parameters?`resident-view`:`constructor`,effectiveSeedSource:c.parameters?`resident-parameters`:`scalar`})}getReplayParameters(e){return p(this.id,this.props.seed,this.props.replicate,this.props.parameters!==void 0,e)}getCommandNodes(e){let{id:n,props:r}=this,o=r.positions.length,l=!r.strata&&!r.inclusionTickets,u=this.oversampleCount>0||r.replacement?.mask!==void 0,d=!!(r.output.poolInclusionProbabilities||r.output.poolDesignWeights),f=u&&d?r.output.frameIds.length:0,p=r.output.frameIds.length+this.oversampleCount;c(n,e,[r.positions,r.frameIds,r.strata,r.inclusionTickets,r.parameters,r.replacement?.mask,...Object.values(r.output)]),m(e,n,{positions:r.positions,frameIds:r.frameIds,strata:r.strata,inclusionTickets:r.inclusionTickets,parameters:r.parameters,"replacement.mask":r.replacement?.mask,...Object.fromEntries(Object.entries(r.output).map(([e,t])=>[`output.${e}`,t]))});for(let[t,i]of[[`row and selection scratch`,o*4],[`replacement probability scratch`,u?Math.max(r.output.frameIds.length+f,p+r.allocations.length)*4:0],[`sort histogram`,o>N?Math.ceil(o/N)*P*4:0]])s(e.device,n,t,i,`reduce positions rows`);let h=t(e,`${n}-codes`,`uint32`,o),v=l?void 0:t(e,`${n}-ranks`,`uint32`,o),b=t(e,`${n}-selected-rows`,`uint32`,r.output.frameIds.length),x=t(e,`${n}-selected-probabilities`,`float32`,r.output.frameIds.length+f),S=u?t(e,`${n}-pool-rows`,`uint32`,p):b,C=u?t(e,`${n}-pool-probabilities`,`float32`,p+r.allocations.length):x,w=this.oversampleCount>0?t(e,`${n}-oversample-rows`,`uint32`,this.oversampleCount):void 0,T=r.inclusionTickets?[{name:`tickets`,view:r.inclusionTickets,type:`u32`,access:`read`}]:[],D=`fn ticket(row: u32) -> u32 { return ${r.inclusionTickets?`tickets[ticketsOffset + row]`:`1u`}; }`,O=t(e,`${n}-validity`,`uint32`,o),A=r.strata?[{name:`strata`,view:r.strata,type:`u32`,access:`read`}]:[],j=`fn stratum(row: u32) -> u32 { return ${r.strata?`strata[strataOffset + row]`:`0u`}; }`,M=r.parameters?[{name:`parameters`,view:r.parameters,type:`u32`,access:`read`}]:[],F=r.parameters?`parameters[parametersOffset + 1u]`:`${r.replicate??0}u`,I=`${_}
fn random(counter: vec4<u32>) -> u32 { return philox4x32(counter, vec2<u32>(${r.parameters?`parameters[parametersOffset]`:`${r.seed}u`}, ${this.provenance.purpose}u)).x; }`,L=r.bounds.slice(0,2).map(e=>`${Math.fround(e)}f`).join(`, `),R=r.bounds.slice(2).map(e=>`${Math.fround(e)}f`).join(`, `),z=[0,1].map(e=>{let t=Math.max(Math.abs(r.bounds[e]),Math.abs(r.bounds[e+2]));return`${2**-(t>=2**64?Math.min(126,Math.floor(Math.log2(t))):0)}f`}).join(`, `),B=[a(e,{id:`${n}-hierarchy`,operation:`GPUSpatialBalancedSample`,variant:`randomized-quadtree`,invocationCount:o,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},...M,...A,{name:`codes`,view:h,type:`u32`,access:`read_write`},{name:`validity`,view:O,type:`u32`,access:`read_write`}],declarations:`${y}\n${j}\n${I}`,body:`let point = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let minimum = vec2<f32>(${L});
  let maximum = vec2<f32>(${R});
  let valid = isFiniteFloat(point.x) && isFiniteFloat(point.y) && all(point >= minimum) && all(point <= maximum) && (${r.allocations.map(e=>`stratum(index) == ${e.stratumId}u`).join(` || `)});
  validity[validityOffset + index] = select(0u, 1u, valid);
  var code = 0u;
  if (valid) {
    let normalizationScale = vec2<f32>(${z});
    let coordinate = vec2<u32>(clamp((point * normalizationScale - minimum * normalizationScale) / (maximum * normalizationScale - minimum * normalizationScale), vec2<f32>(0.0), vec2<f32>(1.0)) * 65535.0);
    var prefix = 0u;
    for (var level = 0u; level < 16u; level++) {
      let shift = 15u - level;
      let child = ((coordinate.x >> shift) & 1u) | (((coordinate.y >> shift) & 1u) << 1u);
      let rotation = random(vec4<u32>(prefix, (stratum(index) << 4u) | level, ${F}, 0u)) & 3u;
      code = (code << 2u) | ((child + rotation) & 3u);
      prefix = (prefix << 2u) | child;
    }
  }
  codes[codesOffset + index] = code;`})],V=t(e,`${n}-identity-rows`,`uint32`,o);B.push(a(e,{id:`${n}-row-indices`,operation:`GPUSpatialBalancedSample`,variant:`row-indices`,invocationCount:o,bindings:[{name:`rowIndices`,view:V,type:`u32`,access:`read_write`}],body:`rowIndices[rowIndicesOffset + index] = index;`}));let H=g(e,{id:`${n}-order`,operation:`GPUSpatialBalancedSample`,indices:V,indicesAreIdentity:!0,keys:[...r.strata?[{view:r.strata}]:[],{view:h}]});if(B.push(...H.nodes),v){let r=t(e,`${n}-ticket-values`,`uint32`,o),s=t(e,`${n}-segment-flags`,`uint32`,o),c=t(e,`${n}-sorted-ranks`,`uint32`,o);B.push(a(e,{id:`${n}-sorted-tickets`,operation:`GPUSpatialBalancedSample`,variant:`sorted-tickets`,invocationCount:o,bindings:[{name:`sortedIndices`,view:H.sortedIndices,type:`u32`,access:`read`},...A,...T,{name:`sortedTickets`,view:r,type:`u32`,access:`read_write`},{name:`segmentFlags`,view:s,type:`u32`,access:`read_write`}],declarations:`${j}\n${D}`,body:`let row = sortedIndices[sortedIndicesOffset + index];
  sortedTickets[sortedTicketsOffset + index] = ticket(row);
  var flag = 1u;
  if (index > 0u) { flag = select(0u, 1u, stratum(row) != stratum(sortedIndices[sortedIndicesOffset + index - 1u])); }
  segmentFlags[segmentFlagsOffset + index] = flag;`}),...new i({id:`${n}-rank-scan`,input:r,output:c,segmentFlags:s}).getCommandNodes(e),a(e,{id:`${n}-rank`,operation:`GPUSpatialBalancedSample`,variant:`spatial-ranks`,invocationCount:o,bindings:[{name:`sortedIndices`,view:H.sortedIndices,type:`u32`,access:`read`},{name:`sortedRanks`,view:c,type:`u32`,access:`read`},{name:`ranks`,view:v,type:`u32`,access:`read_write`}],body:`ranks[ranksOffset + sortedIndices[sortedIndicesOffset + index]] = sortedRanks[sortedRanksOffset + index];`}))}let U=0,W=0,G=0;for(let[t,i]of r.allocations.entries()){let s=r.replacement?.oversampleCounts[t]??0,c={stratumId:i.stratumId,sampleCount:i.sampleCount+s};B.push(a(e,{id:`${n}-select-${t}`,operation:`GPUSpatialBalancedSample`,variant:`circular-systematic`,invocationCount:1,bindings:[{name:v?`ranks`:`sortedIndices`,view:v??H.sortedIndices,type:`u32`,access:`read`},{name:`validity`,view:O,type:`u32`,access:`read`},...A,...T,...M,{name:`selected`,view:S,type:`u32`,access:`read_write`},{name:`probabilities`,view:C,type:`f32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:`${j}\n${D}\n${I}`,body:`var frameCount = 0u;
  var ticketTotal = 0u;
  var maximumTicket = 0u;
  var valid = true;
  for (var row = 0u; row < ${o}u; row++) {
    valid = valid && validity[validityOffset + row] == 1u;
    if (stratum(row) == ${c.stratumId}u) {
      frameCount++;
      let value = ticket(row);
      valid = valid && value > 0u && value <= 16777216u - min(ticketTotal, 16777216u);
      ticketTotal = min(16777217u, ticketTotal + min(value, 16777217u));
      maximumTicket = max(maximumTicket, value);
    }
  }
  valid = valid && frameCount >= ${c.sampleCount}u;
  ${r.inclusionTickets?`let step = ticketTotal / ${c.sampleCount}u;
  valid = valid && ticketTotal % ${c.sampleCount}u == 0u && maximumTicket <= step && step > 0u;
  let drawLimit = step;`:`let drawLimit = frameCount;`}
  var shift = 0u;
  var found = false;
  if (valid) {
    let threshold = (0u - drawLimit) % drawLimit;
    for (var attempt = 0u; attempt < 128u; attempt++) {
      let draw = random(vec4<u32>(${c.stratumId}u, 0x80000000u | attempt, ${F}, 0u));
      if (draw >= threshold) { shift = draw % drawLimit; found = true; break; }
    }
  }
  for (var sample = 0u; sample < ${c.sampleCount}u; sample++) {
    let slot = ${U}u + sample;
    selected[selectedOffset + slot] = 0xffffffffu;
    probabilities[probabilitiesOffset + slot] = bitcast<f32>(0x7fc00000u | (index & 0u));
    if (!valid || !found) { continue; }
    let targetRank = ${r.inclusionTickets?`shift + sample * step`:`(shift + sample * frameCount / ${c.sampleCount}u) % frameCount`};
    ${l?`selected[selectedOffset + slot] = sortedIndices[sortedIndicesOffset + targetRank];
    probabilities[probabilitiesOffset + slot] = ${c.sampleCount}.0 / f32(frameCount);`:`for (var row = 0u; row < ${o}u; row++) {
      let first = ranks[ranksOffset + row];
      if (stratum(row) == ${c.stratumId}u && first <= targetRank && targetRank < first + ticket(row)) {
        selected[selectedOffset + slot] = row;
        probabilities[probabilitiesOffset + slot] = ${r.inclusionTickets?`f32(ticket(row)) / f32(step)`:`${c.sampleCount}.0 / f32(frameCount)`};
      }
    }`}
  }
  status[statusOffset + ${2*t}u] = select(0u, ${c.sampleCount}u, valid && found);
  status[statusOffset + ${2*t+1}u] = select(1u, select(2u, 0u, found), valid);`})),s>0&&B.push(a(e,{id:`${n}-role-phase-${t}`,operation:`GPUSpatialBalancedSample`,variant:`uniform-pool-role-phase`,invocationCount:1,bindings:[...M,{name:`poolProbabilities`,view:C,type:`f32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:I,body:`if (status[statusOffset + ${2*t+1}u] != 0u) { return; }
  let roleCount = ${c.sampleCount}u;
  let threshold = (0u - roleCount) % roleCount;
  for (var attempt = 0u; attempt < 128u; attempt++) {
    let draw = random(vec4u(${c.stratumId}u, ${E}u | attempt, ${F}, 0u));
    if (draw >= threshold) {
      poolProbabilities[poolProbabilitiesOffset + ${p+t}u] = f32(draw % roleCount);
      return;
    }
  }
  status[statusOffset + ${2*t}u] = 0u;
  status[statusOffset + ${2*t+1}u] = 2u;`})),u&&B.push(k(e,{id:`${n}-replacement-${t}`,firstPool:U,firstSelected:W,firstOversample:G,sampleCount:i.sampleCount,oversampleCount:s,statusIndex:2*t,poolRows:S,poolProbabilities:C,rolePhaseIndex:p+t,poolProbabilityOffset:f,codes:s>0&&!r.inclusionTickets?h:void 0,mask:r.replacement?.mask,selectedRows:b,selectedProbabilities:x,oversampleRows:s>0?w:void 0,status:r.output.status})),U+=c.sampleCount,W+=i.sampleCount,G+=s}w&&r.output.oversampleFrameIds&&B.push(a(e,{id:`${n}-publish-oversample`,operation:`GPUSpatialBalancedSample`,variant:`oversample-frame-ids`,invocationCount:this.oversampleCount,bindings:[{name:`oversampleRows`,view:w,type:`u32`,access:`read`},{name:`frameIds`,view:r.frameIds,type:`u32`,access:`read`},{name:`ids`,view:r.output.oversampleFrameIds,type:`u32`,access:`read_write`}],body:`let row = oversampleRows[oversampleRowsOffset + index];
  var frameId = 0xffffffffu;
  if (row != 0xffffffffu) { frameId = frameIds[frameIdsOffset + row]; }
  ids[idsOffset + index] = frameId;`}));let K=r.output.sourceRows;if(B.push(a(e,{id:`${n}-publish`,operation:`GPUSpatialBalancedSample`,variant:`design-records`,invocationCount:r.output.frameIds.length,bindings:[{name:`selected`,view:b,type:`u32`,access:`read`},{name:`probabilities`,view:x,type:`f32`,access:`read`},{name:`frameIds`,view:r.frameIds,type:`u32`,access:`read`},...K?[{name:`sourceRows`,view:K,type:`u32`,access:`read_write`}]:[],{name:`ids`,view:r.output.frameIds,type:`u32`,access:`read_write`},{name:`inclusion`,view:r.output.inclusionProbabilities,type:`f32`,access:`read_write`},{name:`weights`,view:r.output.designWeights,type:`f32`,access:`read_write`}],body:`let row = selected[selectedOffset + index];${K?`
  sourceRows[sourceRowsOffset + index] = row;`:``}
  let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
  if (row == 0xffffffffu) {
    ids[idsOffset + index] = 0xffffffffu;
    inclusion[inclusionOffset + index] = missing;
    weights[weightsOffset + index] = missing;
    return;
  }
  let probability = probabilities[probabilitiesOffset + index];
  ids[idsOffset + index] = frameIds[frameIdsOffset + row];
  inclusion[inclusionOffset + index] = probability;
  weights[weightsOffset + index] = missing;
  if ((bitcast<u32>(probability) & 0x7f800000u) != 0x7f800000u) {
    weights[weightsOffset + index] = 1.0 / probability;
  }`})),d){let{poolInclusionProbabilities:t,poolDesignWeights:i}=r.output;B.push(a(e,{id:`${n}-publish-pool`,operation:`GPUSpatialBalancedSample`,variant:`selected-pool-quantities`,invocationCount:r.output.frameIds.length,bindings:[{name:`selected`,view:b,type:`u32`,access:`read`},{name:`probabilities`,view:x,type:`f32`,access:`read`},...t?[{name:`poolInclusion`,view:t,type:`f32`,access:`read_write`}]:[],...i?[{name:`poolWeights`,view:i,type:`f32`,access:`read_write`}]:[]],body:`var probability = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${i?`var weight = probability;`:``}
  if (selected[selectedOffset + index] != 0xffffffffu) {
    probability = probabilities[probabilitiesOffset + ${f}u + index];
    ${i?`weight = 1.0 / probability;`:``}
  }
  ${t?`poolInclusion[poolInclusionOffset + index] = probability;`:``}
  ${i?`poolWeights[poolWeightsOffset + index] = weight;`:``}`}))}return B}},R=x({parameters:w,caption:`Selected units (dark or white) are evenly spread inside each stratum; each stratum is sampled at its own rate.`,createInputs:({random:e,world:t})=>{let n=S(e,t,900,0);return{world:t,frame:n,sortedX:Float32Array.from({length:n.count},(e,t)=>n.positions[t*2]).sort(),split:{x:t.width/2}}},build(e,{world:t,frame:n,split:r},i){let a=[i.westCount,i.eastCount],o=a[0]+a[1],s=e.allocate(`strata`,`uint32`,n.count),c=e.upload(`positions`,`float32x2`,n.positions),l=e.allocate(`selected`,`uint32`,o),u=e.allocate(`status`,`uint32`,4);return e.graph.add(new L({positions:c.view,frameIds:e.upload(`frame-ids`,`uint32`,Uint32Array.from({length:n.count},(e,t)=>t)).view,strata:s.view,allocations:[{stratumId:0,sampleCount:a[0]},{stratumId:1,sampleCount:a[1]}],bounds:[0,0,t.width,t.height],seed:i.seed,output:{frameIds:l.view,inclusionProbabilities:e.allocate(`inclusion`,`float32`,o).view,designWeights:e.allocate(`design-weights`,`float32`,o).view,status:u.view}})),{outputs:{status:u,strata:s,positions:c,chosen:T(e,l,c,`chosen`)},update:()=>s.write(Uint32Array.from({length:n.count},(e,t)=>n.positions[t*2]<r.x?0:1))}},async afterRun({outputs:e,inputs:t}){let n=await e.chosen.buffer.readAsync(),r=new Float32Array(n.buffer,n.byteOffset,e.chosen.length*2),i=[0,0];for(let n=0;n<e.chosen.length;n++){let e=r[n*2];Number.isFinite(e)&&i[e<t.split.x?0:1]++}let a=await e.status.buffer.readAsync(),o=new Uint32Array(a.buffer,a.byteOffset,4);return{sampled:i,rejected:[o[1]!==0,o[3]!==0]}},rebuildOn:[`westCount`,`eastCount`,`seed`],interaction:{kind:`place`,hint:`move the stratum split`,rest:[.5,.5],resolve(e,{inputs:t,values:n}){let r=t.sortedX.length,i=t.sortedX[Math.min(r-1,n.westCount)],a=t.sortedX[Math.max(0,r-n.eastCount-1)],o=Math.min(1,Math.max(0,e.x/t.world.width));t.split.x=i+o*Math.max(0,a-i);let s=z(t.frame.positions,t.split.x);return{rerun:!0,glyphs:[{shape:`curtain`,x:t.split.x}],readout:`west ${s} units, ${n.westCount} asked · east ${t.frame.count-s} units, ${n.eastCount} asked · split ${t.split.x.toFixed(2)}`}}},draw:({inputs:e,outputs:t,extra:n,theme:r,values:i,world:a})=>{let o=z(e.frame.positions,e.split.x);return[{layer:`dots`,positions:t.positions,values:t.strata,radius:3.2,alpha:.85},{layer:`dots`,positions:t.chosen,radius:5.5,color:[...r.ink,1]},{layer:`text`,...C({labels:[{text:n.rejected[0]?`west: rejected, ${i.westCount} asked of ${o}`:`west: ${n.sampled[0]} sampled of ${o}`,at:[e.split.x/2,a.height],anchor:`top`,offset:[0,-4],role:`title`,swatch:0},{text:n.rejected[1]?`east: rejected, ${i.eastCount} asked of ${e.frame.count-o}`:`east: ${n.sampled[1]} sampled of ${e.frame.count-o}`,at:[(e.split.x+a.width)/2,a.height],anchor:`top`,offset:[0,-4],role:`title`,swatch:1}]})}]}});function z(e,t){let n=0;for(let r=0;r<e.length/2;r++)e[r*2]<t&&n++;return n}export{R as default};