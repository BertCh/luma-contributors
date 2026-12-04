import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-reduction-3lRYdrui.js";import{t as r}from"./gpu-scan-DYqXBYCv.js";import{t as i}from"./geodesic-wgsl-BfTTZBab.js";import{a,b as o,v as s}from"./spatial-context-DmS4L1rK.js";import{o as c,s as l,u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as d,D as f,_ as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as g}from"./temporal-context-xddVhAJD.js";import{d as _}from"./wgsl-common-BKrfDSni.js";import{t as v}from"./gpu-neighbor-search-CG2NB6EB.js";import{t as y}from"./neighbor-search-derived-parameters-CxSq02_h.js";import{t as b}from"./spatial-output-validation-j0DABPkV.js";import{n as x,t as S}from"./point-process-utils-BGEM_7jZ.js";import{n as C}from"./define-run-CmSjKmXo.js";import{n as w}from"./inputs-whB07slW.js";import{M as T,N as E}from"./pointer-overlay-BrluZLp7.js";import{Or as D}from"./entry-preview-BpX85BBF.js";function O(e,n,r,i){let a=n.positions.length,o=n.output,s=t(e,`${r}-xi-areas`,`uint32`,a*4+6),u=o.clusterIntervals??t(e,`${r}-xi-intervals`,`uint32x2`,a),d=o.clusterSummary??t(e,`${r}-xi-summary`,`uint32`,2),f=c(e,{id:`${r}-xi-dispatch`,operation:`GPUOPTICS`,shapes:[[1]]}),p=[l(e,{id:`${r}-xi-initialize`,operation:`GPUOPTICS`,variant:`xi-initialize`,invocationCount:a,bindings:[{name:`ordering`,view:o.ordering,type:`u32`,access:`read`},{name:`status`,view:i,type:`u32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read_write`},{name:`areas`,view:s,type:`u32`,access:`read_write`},{name:`intervals`,view:u,type:`u32`,access:`read_write`},{name:`summary`,view:d,type:`u32`,access:`read_write`},f.binding],body:`labels[labelsOffset + index] = 0xffffffffu;
  if (index < status[statusOffset]) {
    areas[areasOffset + ${a*3}u + ordering[orderingOffset + index]] = index;
  }
  intervals[intervalsOffset + 2u * index] = 0xffffffffu;
  intervals[intervalsOffset + 2u * index + 1u] = 0xffffffffu;
  if (index == 0u) {
    for (var word = 0u; word < 6u; word++) { areas[areasOffset + ${a*4}u + word] = 0u; }
    areas[areasOffset + ${a*4+4}u] = status[statusOffset];
    summary[summaryOffset] = 0u; summary[summaryOffset + 1u] = 0u;
    ${f.armWGSL}
    if (status[statusOffset + 1u] == 0u || status[statusOffset] == 0u) { ${f.disarmWGSL} }
  }`})];for(let t=0;t<Math.ceil(a/64);t++)p.push(l(e,{id:`${r}-xi-${t}`,operation:`GPUOPTICS`,variant:`xi-extraction`,invocationCount:1,...f.getGate(0),bindings:[{name:`ordering`,view:o.ordering,type:`u32`,access:`read`},{name:`reachability`,view:o.reachability,type:`f32`,access:`read`},{name:`predecessors`,view:o.predecessors,type:`u32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read_write`},{name:`areas`,view:s,type:`u32`,access:`read_write`},{name:`intervals`,view:u,type:`u32`,access:`read_write`},{name:`summary`,view:d,type:`u32`,access:`read_write`}],declarations:`const VISITED_OFFSET = ${a*4+4}u;
const BATCH_START_OFFSET = ${a*4+5}u;
const INVERSE_ORDER_OFFSET = ${a*3}u;
const XI_COMPLEMENT = ${Math.fround(1-(n.xi??.05))}f;
fn reach(rank: u32) -> f32 {
  if (rank >= areas[areasOffset + VISITED_OFFSET]) { return bitcast<f32>(0x7f800000u | (rank & 0u)); }
  return reachability[reachabilityOffset + ordering[orderingOffset + rank]];
}
fn direction(rank: u32) -> vec4<bool> {
  let first = reach(rank); let second = reach(rank + 1u);
  // Both infinities and both zeros have no direction, matching undefined reference ratios.
  if (first == second) { return vec4<bool>(false); }
  return vec4<bool>(first <= XI_COMPLEMENT * second, first * XI_COMPLEMENT >= second, (first < second), (first > second));
}
fn extend(start: u32, downward: bool) -> u32 {
  var end = start; var nonSteep = 0u;
  for (var rank = start; rank < areas[areasOffset + VISITED_OFFSET]; rank++) {
    let flags = direction(rank);
    if (select(flags.x, flags.y, downward)) { nonSteep = 0u; end = rank; }
    else if (!select(flags.w, flags.z, downward)) {
      nonSteep++; if (nonSteep > ${n.minimumSamples}u) { break; }
    } else { break; }
  }
  return end;
}`,body:`let batchStart = areas[areasOffset + BATCH_START_OFFSET];
var areaCount = areas[areasOffset + ${a*4}u];
var next = areas[areasOffset + ${a*4+1}u];
var maximumBetween = bitcast<f32>(areas[areasOffset + ${a*4+2}u]);
var clusterCount = summary[summaryOffset];
var label = areas[areasOffset + ${a*4+3}u];
for (var steep = batchStart; steep < min(batchStart + 64u, areas[areasOffset + VISITED_OFFSET]); steep++) {
  if (steep < next) { continue; }
  let flags = direction(steep);
  if (!flags.x && !flags.y) { continue; }
  for (var rank = next; rank <= steep; rank++) { maximumBetween = max(maximumBetween, reach(rank)); }
  var retained = 0u;
  for (var area = 0u; area < areaCount; area++) {
    let offset = areasOffset + 3u * area;
    let start = areas[offset];
    if (bitcast<u32>(maximumBetween) != 0x7f800000u && maximumBetween <= reach(start) * XI_COMPLEMENT) {
      let destination = areasOffset + 3u * retained;
      areas[destination] = start; areas[destination + 1u] = areas[offset + 1u];
      areas[destination + 2u] = bitcast<u32>(max(bitcast<f32>(areas[offset + 2u]), maximumBetween)); retained++;
    }
  }
  areaCount = retained;
  let end = extend(steep, flags.y); next = end + 1u; maximumBetween = reach(next);
  if (flags.y) {
    let destination = areasOffset + 3u * areaCount;
    areas[destination] = steep; areas[destination + 1u] = end; areas[destination + 2u] = 0u; areaCount++;
    continue;
  }
  // Reverse the matching downward areas so inner intervals precede containing intervals.
  for (var reverse = areaCount; reverse > 0u; reverse--) {
    let offset = areasOffset + 3u * (reverse - 1u);
    var start = areas[offset]; var finish = end;
    let downwardEnd = areas[offset + 1u];
    if (reach(finish + 1u) * XI_COMPLEMENT < bitcast<f32>(areas[offset + 2u])) { continue; }
    let downwardMaximum = reach(start);
    if (downwardMaximum * XI_COMPLEMENT >= reach(finish + 1u)) {
      while (start < downwardEnd && reach(start + 1u) > reach(finish + 1u)) { start++; }
    } else if (reach(finish + 1u) * XI_COMPLEMENT >= downwardMaximum) {
      while (finish > steep && reach(finish - 1u) > downwardMaximum) { finish--; }
    }
    ${n.predecessorCorrection===!1?``:`while (start < finish) {
      if (reach(start) > reach(finish)) { break; }
      let predecessor = predecessors[predecessorsOffset + ordering[orderingOffset + finish]];
      if (predecessor != 0xffffffffu) {
        let predecessorRank = areas[areasOffset + INVERSE_ORDER_OFFSET + predecessor];
        if (start <= predecessorRank && predecessorRank < finish) { break; }
      }
      finish--;
    }
    if (start >= finish) { continue; }`}
    if (finish - start + 1u < ${n.minimumClusterSize??n.minimumSamples}u || start > downwardEnd || finish < steep) { continue; }
    if (clusterCount >= ${a}u) { summary[summaryOffset + 1u] = 1u; continue; }
    intervals[intervalsOffset + 2u * clusterCount] = start;
    intervals[intervalsOffset + 2u * clusterCount + 1u] = finish; clusterCount++;
    var occupied = false;
    for (var rank = start; rank <= finish; rank++) { occupied = occupied || labels[labelsOffset + ordering[orderingOffset + rank]] != 0xffffffffu; }
    if (!occupied) {
      for (var rank = start; rank <= finish; rank++) { labels[labelsOffset + ordering[orderingOffset + rank]] = label; }
      label++;
    }
  }
}
summary[summaryOffset] = clusterCount;
areas[areasOffset + ${a*4}u] = areaCount;
areas[areasOffset + ${a*4+1}u] = next;
areas[areasOffset + ${a*4+2}u] = bitcast<u32>(maximumBetween);
areas[areasOffset + ${a*4+3}u] = label;
areas[areasOffset + BATCH_START_OFFSET] = batchStart + 64u;
`}),l(e,{id:`${r}-xi-gate-${t}`,operation:`GPUOPTICS`,variant:`xi-gate`,invocationCount:1,bindings:[{name:`areas`,view:s,type:`u32`,access:`read`},f.binding],body:`if (areas[areasOffset + ${a*4+1}u] >= areas[areasOffset + ${a*4+4}u] ||
      areas[areasOffset + ${a*4+5}u] >= areas[areasOffset + ${a*4+4}u]) {
    ${f.disarmWGSL}
  }`}));return p.push(l(e,{id:`${r}-xi-finalize`,operation:`GPUOPTICS`,variant:`xi-finalize`,invocationCount:a,bindings:[{name:`labels`,view:o.labels,type:`u32`,access:`read_write`},{name:`summary`,view:d,type:`u32`,access:`read`}],body:`if (summary[summaryOffset + 1u] != 0u) { labels[labelsOffset + index] = 0xffffffffu; }`})),p}function k(e,r,i){let a=`${r.id??`optics`}-parallel`,o=r.positions.length,{output:s}=r,{distanceSource:u,points:d,offsets:f,neighbors:p,overflow:m,processed:h,frontierStatus:g}=i,_=t(e,`${a}-keys`,`uint32`,o),v=t(e,`${a}-ties`,`uint32`,o),y=t(e,`${a}-minimum`,`uint32`,1),b=t(e,`${a}-focus`,`uint32`,1),x=new n({id:`${a}-keys`,input:_,output:y,operation:`min`}).getCommandNodes(e),S=new n({id:`${a}-ties`,input:v,output:b,operation:`min`}).getCommandNodes(e),C=[],w=o;do w=Math.ceil(w/256),C.push(w);while(w>1);C.push(1);let T=[...new Set([1,Math.ceil(o/256),...C])],E=c(e,{id:`${a}-dispatch`,operation:`GPUOPTICS`,shapes:T.map(e=>[e*256,256])}),D=e=>E.getGate(T.indexOf(e)),O=D(Math.ceil(o/256)),k=[l(e,{id:`${a}-initialize`,operation:`GPUOPTICS`,variant:`parallel-initialize`,invocationCount:o,bindings:[{name:`processed`,view:h,type:`u32`,access:`read`},{name:`overflow`,view:m,type:`u32`,access:`read`},{name:`keys`,view:_,type:`u32`,access:`read_write`},{name:`status`,view:g,type:`u32`,access:`read_write`},E.binding],body:`keys[keysOffset + index] = select(0x7f800000u, 0xffffffffu, processed[processedOffset + index] != 0u);
  if (index == 0u) {
    status[statusOffset + 1u] = u32(status[statusOffset + 2u] == ${o}u && overflow[overflowOffset] == 0u);
    ${E.armWGSL}
    if (overflow[overflowOffset] != 0u || status[statusOffset + 1u] != 0u) { ${E.disarmWGSL} }
  }`})],A=l(e,{id:`${a}-mark-ties`,operation:`GPUOPTICS`,variant:`parallel-ties`,invocationCount:o,workgroupSize:256,...O,bindings:[{name:`keys`,view:_,type:`u32`,access:`read`},{name:`minimum`,view:y,type:`u32`,access:`read`},{name:`ties`,view:v,type:`u32`,access:`read_write`}],body:`let key = keys[keysOffset + index];
  ties[tiesOffset + index] = select(0xffffffffu, index, key != 0xffffffffu && key == minimum[minimumOffset]);`}),j=l(e,{id:`${a}-commit`,operation:`GPUOPTICS`,variant:`parallel-commit`,invocationCount:1,bindings:[{name:`focus`,view:b,type:`u32`,access:`read`},{name:`keys`,view:_,type:`u32`,access:`read_write`},{name:`processed`,view:h,type:`u32`,access:`read_write`},{name:`ordering`,view:s.ordering,type:`u32`,access:`read_write`},{name:`status`,view:g,type:`u32`,access:`read_write`},E.binding],body:`if (dispatch[dispatchOffset] == 0u) { return; }
  let row = focus[focusOffset];
  if (row == 0xffffffffu) { ${E.disarmWGSL} return; }
  let visited = status[statusOffset];
  ordering[orderingOffset + visited] = row;
  keys[keysOffset + row] = 0xffffffffu;
  processed[processedOffset + row] = 1u;
  status[statusOffset] = visited + 1u;
  if (visited + 1u + status[statusOffset + 2u] == ${o}u) {
    status[statusOffset + 1u] = 1u;
    ${E.disarmWGSL}
  }`}),M=l(e,{id:`${a}-relax`,operation:`GPUOPTICS`,variant:`parallel-relax`,invocationCount:o,workgroupSize:256,...O,bindings:[{name:`points`,view:d,type:`f32`,access:`read`},{name:`offsets`,view:f,type:`u32`,access:`read`},{name:`neighbors`,view:p,type:`u32`,access:`read`},{name:`focus`,view:b,type:`u32`,access:`read`},{name:`keys`,view:_,type:`u32`,access:`read_write`},{name:`processed`,view:h,type:`u32`,access:`read`},{name:`reachability`,view:s.reachability,type:`f32`,access:`read_write`},{name:`predecessors`,view:s.predecessors,type:`u32`,access:`read_write`}],declarations:`${u}
fn point(row: u32) -> vec2<f32> {
  return vec2<f32>(points[pointsOffset + 4u * row], points[pointsOffset + 4u * row + 1u]);
}`,body:`let selected = focus[focusOffset];
  let begin = offsets[offsetsOffset + selected];
  let end = offsets[offsetsOffset + selected + 1u];
  if (index >= end - begin) { return; }
  let row = neighbors[neighborsOffset + begin + index];
  if (processed[processedOffset + row] != 0u) { return; }
  let coreDistance = points[pointsOffset + 4u * selected + 3u];
  if (bitcast<u32>(coreDistance) == 0x7f800000u) { return; }
  ${r.times?`if (abs(points[pointsOffset + 4u * selected + 2u] - points[pointsOffset + 4u * row + 2u]) > ${Math.fround(r.maximumTimeDistance)}f) { return; }`:``}
  let pairDistance = getPointDistance(point(selected), point(row));
  if (pairDistance > ${Math.fround(r.maximumDistance)}f) { return; }
  let candidate = max(coreDistance, pairDistance);
  if (candidate < reachability[reachabilityOffset + row]) {
    reachability[reachabilityOffset + row] = candidate;
    predecessors[predecessorsOffset + row] = selected;
    keys[keysOffset + row] = bitcast<u32>(candidate);
  }`}),N=(e,t,n)=>{if(e.type!==`compute`)throw Error(`${a} GPUReduction nodes must be compute nodes`);let r=D(C[t]);return{...e,id:`${e.id}-${n}`,condition:r.condition,resources:[...e.resources??[],...r.extraResources]}};for(let e=0;e<(r.maximumIterations??o);e++)k.push(...x.map((t,n)=>N(t,n,e)),{...A,id:`${A.id}-${e}`},...S.map((t,n)=>N(t,n,e)),{...j,id:`${j.id}-${e}`},{...M,id:`${M.id}-${e}`});return k}var A=8,j=34028234663852886e22;function M(e,n,r,i,a,o,s,u){let{id:d,props:f,neighborCapacity:p}=n,{positions:m,output:h,times:g}=f,b=m.length,x=n.spatialContext.coordinateSpace===`longitude-latitude`,S=y(e,{id:`${d}-reach-neighbors-setup`,operation:`GPUOPTICS`,positions:r.positions,radius:Math.min(j,r.radius*1.0001),geographic:x,times:g,timeRadius:f.maximumTimeDistance===void 0?void 0:Math.min(j,f.maximumTimeDistance*1.0001)}),C=t(e,`${d}-reach-neighbor-offsets`,`uint32`,b+1),w=t(e,`${d}-reach-neighbor-ids`,`uint32`,p),T=t(e,`${d}-frontier-points`,`float32`,b*4),E=t(e,`${d}-frontier-scratch`,`uint32`,b*2+4),D=f.orderingMethod===`parallel`?void 0:c(e,{id:`${d}-frontier-dispatch`,operation:`GPUOPTICS`,shapes:[[256,256]]}),O=`${_}
${i}
const ROWS = ${b}u;
const MAXIMUM_DISTANCE = ${Math.fround(f.maximumDistance)}f;
const ROW_STATES = ${b}u;
const SEED_COUNT = ${b*2}u;
const CURSOR = ${b*2+1}u;
const VISITED = ${b*2+2}u;
const OVERFLOW = ${b*2+3}u;
// A row state is UNVISITED, VISITED, or the row's slot in the seed list.
const UNVISITED = 0xffffffffu;
const VISITED_ROW = 0xfffffffeu;
fn point(row: u32) -> vec2<f32> {
  return vec2<f32>(points[pointsOffset + 4u * row], points[pointsOffset + 4u * row + 1u]);
}
${g?`const MAXIMUM_TIME_DISTANCE = ${Math.fround(f.maximumTimeDistance)}f;
fn isRelated(first: u32, second: u32) -> bool {
  return abs(points[pointsOffset + 4u * first + 2u] - points[pointsOffset + 4u * second + 2u]) <= MAXIMUM_TIME_DISTANCE;
}`:``}`,M=[...S.nodes,...new v({id:`${d}-reach-neighbors`,mode:`radius`,spatialContext:n.spatialContext,positions:r.positions,times:g,temporalContext:n.temporalContext,timeBucketCount:g?A:void 0,parameters:S.parameters,gridSize:S.gridSize,output:{offsets:C,neighbors:w,weights:t(e,`${d}-reach-neighbor-weights`,`float32`,p),status:{overflow:s}}}).getCommandNodes(e),l(e,{id:`${d}-frontier-prepare`,operation:`GPUOPTICS`,variant:`grid-frontier-prepare`,invocationCount:b,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},...a,{name:`core`,view:h.coreDistances,type:`f32`,access:`read`},{name:`processed`,view:o,type:`u32`,access:`read`},{name:`overflow`,view:s,type:`u32`,access:`read`},{name:`points`,view:T,type:`f32`,access:`read_write`},{name:`scratch`,view:E,type:`u32`,access:`read_write`},...D?[D.binding]:[]],body:`points[pointsOffset + 4u * index] = positions[positionsOffset + 2u * index];
  points[pointsOffset + 4u * index + 1u] = positions[positionsOffset + 2u * index + 1u];
  points[pointsOffset + 4u * index + 2u] = ${g?`times[timesOffset + index]`:`0.0`};
  points[pointsOffset + 4u * index + 3u] = core[coreOffset + index];
  // Invalid rows were marked processed by the initialize pass.
  scratch[scratchOffset + ${b}u + index] = select(0xffffffffu, 0xfffffffeu, processed[processedOffset + index] != 0u);
  if (index == 0u) {
    scratch[scratchOffset + ${b*2}u] = 0u;
    scratch[scratchOffset + ${b*2+1}u] = 0u;
    scratch[scratchOffset + ${b*2+2}u] = 0u;
    scratch[scratchOffset + ${b*2+3}u] = overflow[overflowOffset];
    ${D?`${D.armWGSL}\n    if (overflow[overflowOffset] != 0u) { ${D.disarmWGSL} }`:``}
  }`})];if(f.orderingMethod===`parallel`)return M.push(...k(e,f,{distanceSource:i,points:T,offsets:C,neighbors:w,overflow:s,processed:o,frontierStatus:u})),M;let N=f.frontierBatchSize??256,P=f.maximumIterations??b,F=[{name:`points`,view:T,type:`f32`,access:`read`},{name:`offsets`,view:C,type:`u32`,access:`read`},{name:`neighbors`,view:w,type:`u32`,access:`read`},{name:`ordering`,view:h.ordering,type:`u32`,access:`read_write`},{name:`reachability`,view:h.reachability,type:`f32`,access:`read_write`},{name:`predecessors`,view:h.predecessors,type:`u32`,access:`read_write`},{name:`scratch`,view:E,type:`u32`,access:`read_write`}];for(let t=0;t<Math.ceil(P/N);t++)M.push(l(e,{id:`${d}-frontier-${t}`,operation:`GPUOPTICS`,variant:`grid-frontier-batch`,invocationCount:256,workgroupSize:256,guardIndex:!1,...D.getGate(0),bindings:F,declarations:`${O}
var<workgroup> candidateRows: array<u32, 256>;
var<workgroup> candidateDistances: array<f32, 256>;
var<workgroup> visited: u32;
var<workgroup> seedCount: u32;
var<workgroup> cursor: u32;
var<workgroup> focusRow: u32;
var<workgroup> appendCount: atomic<u32>;
var<workgroup> overflowed: u32;`,body:`let infinity = bitcast<f32>(0x7f800000u | (index & 0u));
  if (index == 0u) {
    overflowed = scratch[scratchOffset + OVERFLOW];
    visited = scratch[scratchOffset + VISITED];
    seedCount = scratch[scratchOffset + SEED_COUNT];
    cursor = scratch[scratchOffset + CURSOR];
    atomicStore(&appendCount, 0u);
  }
  // A truncated candidate list would drop relaxations: leave the ordering incomplete.
  if (workgroupUniformLoad(&overflowed) != 0u) { return; }
  for (var iteration = 0u; iteration < ${Math.min(N,P-t*N)}u; iteration++) {
    let count = workgroupUniformLoad(&seedCount);
    if (count > 0u) {
      var selected = 0xffffffffu; var best = infinity;
      for (var slot = index; slot < count; slot += 256u) {
        let row = scratch[scratchOffset + slot];
        let candidate = reachability[reachabilityOffset + row];
        if (candidate < best || (candidate == best && row < selected)) { selected = row; best = candidate; }
      }
      candidateRows[index] = selected; candidateDistances[index] = best;
      workgroupBarrier();
      for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (index < stride) {
          let otherDistance = candidateDistances[index + stride]; let otherRow = candidateRows[index + stride];
          if (otherDistance < candidateDistances[index] || (otherDistance == candidateDistances[index] && otherRow < candidateRows[index])) {
            candidateDistances[index] = otherDistance; candidateRows[index] = otherRow;
          }
        }
        workgroupBarrier();
      }
      if (index == 0u) { focusRow = candidateRows[0]; }
    } else {
      // Every unvisited row has infinite reachability: the next root is the lowest unvisited row.
      if (index == 0u) { focusRow = 0xffffffffu; }
      loop {
        let base = workgroupUniformLoad(&cursor);
        if (base >= ROWS) { break; }
        let row = base + index;
        candidateRows[index] = select(0xffffffffu, row, row < ROWS && scratch[scratchOffset + ROW_STATES + min(row, ROWS - 1u)] == UNVISITED);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride /= 2u) {
          if (index < stride) { candidateRows[index] = min(candidateRows[index], candidateRows[index + stride]); }
          workgroupBarrier();
        }
        if (index == 0u) {
          if (candidateRows[0] == 0xffffffffu) { cursor = base + 256u; } else { cursor = candidateRows[0]; focusRow = candidateRows[0]; }
        }
        if (workgroupUniformLoad(&focusRow) != 0xffffffffu) { break; }
      }
    }
    let focus = workgroupUniformLoad(&focusRow);
    if (focus == 0xffffffffu) { break; }
    if (index == 0u) {
      ordering[orderingOffset + visited] = focus; visited++;
      let slot = scratch[scratchOffset + ROW_STATES + focus];
      if (slot != UNVISITED) {
        // The focus is a seed: move the last seed into its slot.
        let last = scratch[scratchOffset + seedCount - 1u];
        scratch[scratchOffset + slot] = last; scratch[scratchOffset + ROW_STATES + last] = slot;
        seedCount--;
      }
      scratch[scratchOffset + ROW_STATES + focus] = VISITED_ROW;
    }
    storageBarrier(); workgroupBarrier();
    let coreDistance = points[pointsOffset + 4u * focus + 3u];
    let seedBase = workgroupUniformLoad(&seedCount);
    if (isFiniteFloat(coreDistance)) {
      let end = offsets[offsetsOffset + focus + 1u];
      for (var slot = offsets[offsetsOffset + focus] + index; slot < end; slot += 256u) {
        let row = neighbors[neighborsOffset + slot];
        let state = scratch[scratchOffset + ROW_STATES + row];
        if (state == VISITED_ROW) { continue; }
        ${g?`if (!isRelated(focus, row)) { continue; }
        `:``}let pairDistance = getPointDistance(point(focus), point(row));
        if (pairDistance > MAXIMUM_DISTANCE) { continue; }
        let candidate = max(coreDistance, pairDistance);
        if (candidate < reachability[reachabilityOffset + row]) {
          reachability[reachabilityOffset + row] = candidate; predecessors[predecessorsOffset + row] = focus;
          if (state == UNVISITED) {
            let seedSlot = seedBase + atomicAdd(&appendCount, 1u);
            scratch[scratchOffset + seedSlot] = row; scratch[scratchOffset + ROW_STATES + row] = seedSlot;
          }
        }
      }
    }
    storageBarrier(); workgroupBarrier();
    if (index == 0u) { seedCount += atomicExchange(&appendCount, 0u); }
    workgroupBarrier();
  }
  if (index == 0u) {
    scratch[scratchOffset + SEED_COUNT] = seedCount;
    scratch[scratchOffset + CURSOR] = cursor;
    scratch[scratchOffset + VISITED] = visited;
  }`}),l(e,{id:`${d}-frontier-gate-${t}`,operation:`GPUOPTICS`,variant:`grid-frontier-gate`,invocationCount:1,bindings:[{name:`scratch`,view:E,type:`u32`,access:`read`},{name:`status`,view:u,type:`u32`,access:`read`},D.binding],body:`if (scratch[scratchOffset + ${b*2}u] == 0u &&
      (scratch[scratchOffset + ${b*2+1}u] >= ${b}u ||
       scratch[scratchOffset + ${b*2+2}u] + status[statusOffset + 2u] == ${b}u)) {
    ${D.disarmWGSL}
  }`}));return M.push(l(e,{id:`${d}-frontier-status`,operation:`GPUOPTICS`,variant:`grid-frontier-status`,invocationCount:1,bindings:[{name:`scratch`,view:E,type:`u32`,access:`read`},{name:`status`,view:u,type:`u32`,access:`read_write`}],body:`let visited = scratch[scratchOffset + ${b*2+2}u];
  status[statusOffset] = visited;
  status[statusOffset + 1u] = select(0u, 1u, visited + status[statusOffset + 2u] == ${b}u);`})),M}function N(e,t,n,r,i){x(e,t,n,[r],i)}var P=8,F=`fn getPointDistance(first: vec2<f32>, second: vec2<f32>) -> f32 {
  let delta = first - second;
  let magnitude = max(abs(delta.x), abs(delta.y));
  if (magnitude == 0.0 || (bitcast<u32>(magnitude) & 0x7fffffffu) >= 0x7f800000u) { return magnitude; }
  let exponent = i32(max((bitcast<u32>(magnitude) >> 23u) & 255u, 1u)) - 127;
  let normalized = vec2<f32>(ldexp(delta.x, -exponent), ldexp(delta.y, -exponent));
  return ldexp(length(normalized), exponent);
}`,I=4096,L=2**20,R=65536,z=9*R+2*Math.ceil(R/64)+256,B=256,V=5;function H(e){let t=e,n=0;do t=Math.ceil(t/B),n++;while(t>1);return 2*n+V}var U=256,W=256,G=2**31-1,K=63,q=2**K,J=[`iterationCount`,`converged`,`iterationLimitReached`,`reason`,`invalidCount`];function Y(e){let{ports:t,...n}=e;return[...Object.values(n),...Object.values(t?.status??{})].filter(e=>e!==void 0)}var X=class{id;props;spatialContext;temporalContext;neighborIndex;neighborCapacity;estimatedCommandNodeCount;constructor(t){this.props=t,this.id=t.id??`optics`,this.spatialContext=o(this.id,t.spatialContext,{...a,measure:`distance`});let n=t.positions;N(this.id,`positions`,t.positions,`float32x2`,n?.length??0);let r=t.positions.length;t.times?(e(this.id,t.temporalContext!==void 0,`times need a temporalContext`),this.temporalContext=g(this.id,t.temporalContext,{encodings:[`float32-relative`]}),N(this.id,`times`,t.times,`float32`,r),S(t.maximumTimeDistance??NaN,this.id,`maximumTimeDistance`)):e(this.id,t.temporalContext===void 0&&t.maximumTimeDistance===void 0,`temporalContext and maximumTimeDistance need times`);let i=t.neighborIndex??`auto`;e(this.id,[`auto`,`brute-force`,`grid`].includes(i),`neighborIndex must be 'auto', 'brute-force' or 'grid'`),this.neighborIndex=i===`grid`||i===`auto`&&r>4096?`grid`:`brute-force`,p(this.id,`positions rows`,r,1,this.neighborIndex===`grid`?L:I),e(this.id,[`sequential`,`parallel`].includes(t.orderingMethod??`sequential`),`orderingMethod must be 'sequential' or 'parallel'`),e(this.id,t.orderingMethod!==`parallel`||this.neighborIndex===`grid`,`orderingMethod 'parallel' needs neighborIndex 'grid'`),this.neighborCapacity=this.neighborIndex===`grid`?t.neighborCapacity??Math.max(1,r*Math.min(r-1,64)):0,this.neighborIndex===`grid`?p(this.id,`neighborCapacity`,this.neighborCapacity,1,G):e(this.id,t.neighborCapacity===void 0&&t.output.ports?.status.candidateOverflow===void 0,`neighborCapacity and output.ports.status.candidateOverflow need neighborIndex 'grid'`),p(this.id,`minimumSamples`,t.minimumSamples,1,U);let s=t.maximumIterations??r;p(this.id,`maximumIterations`,s,1,r),S(t.maximumDistance,this.id,`maximumDistance`),e(this.id,t.extractionMethod===void 0||[`dbscan`,`xi`].includes(t.extractionMethod),`extractionMethod must be 'dbscan' or 'xi'`),(t.extractionMethod??`dbscan`)===`dbscan`&&(S(t.extractionDistance??NaN,this.id,`extractionDistance`),e(this.id,t.extractionDistance<=t.maximumDistance,`extractionDistance must be at most maximumDistance`));let c=t.xi??.05;e(this.id,Number.isFinite(c)&&c>0&&c<1,`xi must be in (0, 1)`);let l=t.minimumClusterSize??t.minimumSamples;t.extractionMethod===`xi`&&(p(this.id,`xi positions rows`,r,1,R),p(this.id,`minimumClusterSize`,l,2,r));let u=t.frontierBatchSize??256;p(this.id,`frontierBatchSize`,u,1,W),this.estimatedCommandNodeCount=(t.orderingMethod===`parallel`?H(r)*s:Math.ceil(s/u)*(this.neighborIndex===`grid`?2:1))+(t.extractionMethod===`xi`?2*Math.ceil(r/64):0)+256,m(this.id,this.estimatedCommandNodeCount,t.orderingMethod===`parallel`?z:void 0),(t.output.clusterIntervals||t.output.clusterSummary)&&e(this.id,t.extractionMethod===`xi`,`clusterIntervals and clusterSummary need extractionMethod 'xi'`),t.output.clusterIntervals&&N(this.id,`output.clusterIntervals`,t.output.clusterIntervals,`uint32x2`,r),t.output.clusterSummary&&N(this.id,`output.clusterSummary`,t.output.clusterSummary,`uint32`,2);for(let e of[`ordering`,`predecessors`,`labels`])N(this.id,`output.${e}`,t.output[e],`uint32`,r);for(let e of[`coreDistances`,`reachability`])N(this.id,`output.${e}`,t.output[e],`float32`,r);let d=t.output.ports?.status,f=Object.entries(d??{});for(let[e,t]of f)t&&N(this.id,`output.ports.status.${e}`,t,`uint32`,1);d&&b(this.id,Object.fromEntries(f.map(([e,t])=>[`output.ports.status.${e}`,t])),[{read:d.reason||d.iterationLimitReached?[d.candidateOverflow]:[],write:J.map(e=>d[e])}]),h(this.id,Y(t.output),[t.positions,t.times].filter(Boolean))}getCommandNodes(e){let{id:a,props:o}=this,{positions:c,output:p,minimumSamples:m}=o,h=c.length,{times:g}=o;f(a,e,[c,g,...Y(p)]);for(let[t,n]of[[`row scratch`,h*4],[`neighbor offsets`,(h+1)*4],[`frontier points`,this.neighborIndex===`grid`?h*16:0],[`frontier scratch`,this.neighborIndex===`grid`?(h*2+4)*4:0],[`xi areas`,o.extractionMethod===`xi`?h*16+24:0],[`core neighbor scratch`,h*Math.max(0,m-1)*4],[`neighborCapacity`,this.neighborCapacity*4]])d(e.device,a,t,n,`lower the row count or capacity`);let b=g?[{name:`times`,view:g,type:`f32`,access:`read`}]:[],x=t(e,`${a}-processed`,`uint32`,h),S=this.neighborIndex===`grid`?p.ports?.status.candidateOverflow??t(e,`${a}-reach-neighbor-overflow`,`uint32`,1):void 0,C=t(e,`${a}-invalid-rows`,`uint32`,h),w=t(e,`${a}-frontier-state`,`uint32`,3),T=this.spatialContext.coordinateSpace===`longitude-latitude`,E=T?`${i}
fn getPointDistance(first: vec2<f32>, second: vec2<f32>) -> f32 { return geodesicHaversineDistance(first, second, ${u(s(this.spatialContext))}); }`:F,D=`${_}
${E}
const ROWS = ${h}u;
const MAXIMUM_DISTANCE = ${Math.fround(o.maximumDistance)}f;
fn point(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}
fn validPoint(row: u32) -> bool {
  let value = point(row);
  return isFiniteFloat(value.x) && isFiniteFloat(value.y)${T?` && abs(value.x) <= 180.0 && abs(value.y) <= 90.0`:``}${g?` && isFiniteFloat(times[timesOffset + row])`:``};
}
${g?`const MAXIMUM_TIME_DISTANCE = ${Math.fround(o.maximumTimeDistance)}f;
fn isRelated(first: u32, second: u32) -> bool {
  return abs(times[timesOffset + first] - times[timesOffset + second]) <= MAXIMUM_TIME_DISTANCE;
}`:``}`,k=m-1,A=!T&&(k>0||this.neighborIndex===`grid`)&&o.maximumDistance>q?K-Math.ceil(Math.log2(o.maximumDistance)):0,j=o.maximumDistance*2**A,N=A===0?c:t(e,`${a}-search-positions`,`float32x2`,h),I=[];A!==0&&I.push(l(e,{id:`${a}-normalize-search-positions`,operation:`GPUOPTICS`,invocationCount:h,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},{name:`normalized`,view:N,type:`f32`,access:`read_write`}],body:`normalized[normalizedOffset + 2u * index] = ldexp(positions[positionsOffset + 2u * index], ${A});
  normalized[normalizedOffset + 2u * index + 1u] = ldexp(positions[positionsOffset + 2u * index + 1u], ${A});`}));let L,R;if(k>0){let n=y(e,{id:`${a}-core-neighbors-setup`,operation:`GPUOPTICS`,positions:N,radius:j,geographic:T,times:g,timeRadius:o.maximumTimeDistance}),r=h*k;L=t(e,`${a}-core-neighbor-offsets`,`uint32`,h+1),R=t(e,`${a}-core-neighbor-distances`,`float32`,r),I.push(...n.nodes,...new v({id:`${a}-core-neighbors`,mode:`knn`,neighborCount:k,spatialContext:this.spatialContext,positions:N,times:g,temporalContext:this.temporalContext,timeBucketCount:g?P:void 0,parameters:n.parameters,gridSize:n.gridSize,output:{offsets:L,neighbors:t(e,`${a}-core-neighbor-ids`,`uint32`,r),weights:t(e,`${a}-core-neighbor-weights`,`float32`,r),distances:R,status:{overflow:t(e,`${a}-core-neighbor-overflow`,`uint32`,1)}}}).getCommandNodes(e))}let z=[...I,l(e,{id:`${a}-core`,operation:`GPUOPTICS`,variant:`core`,invocationCount:h,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},...b,...L&&R?[{name:`neighborOffsets`,view:L,type:`u32`,access:`read`},{name:`neighborDistances`,view:R,type:`f32`,access:`read`}]:[],{name:`core`,view:p.coreDistances,type:`f32`,access:`read_write`}],declarations:D,body:`var coreDistance = bitcast<f32>(0x7f800000u | (index & 0u));
  if (validPoint(index)) {
    ${L?`let begin = neighborOffsets[neighborOffsetsOffset + index];
    let end = neighborOffsets[neighborOffsetsOffset + index + 1u];
    if (end - begin + 1u >= ${m}u) {
      coreDistance = 0.0;
      for (var slot = begin; slot < end; slot++) {
        coreDistance = max(coreDistance, neighborDistances[neighborDistancesOffset + slot]);
      }${A?`\n      coreDistance = ldexp(coreDistance, ${-A});`:``}
    }`:`coreDistance = 0.0;`}
  }
  core[coreOffset + index] = coreDistance;`}),l(e,{id:`${a}-initialize`,operation:`GPUOPTICS`,variant:`frontier-initialize`,invocationCount:h,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},...b,{name:`ordering`,view:p.ordering,type:`u32`,access:`read_write`},{name:`reachability`,view:p.reachability,type:`f32`,access:`read_write`},{name:`predecessors`,view:p.predecessors,type:`u32`,access:`read_write`},{name:`processed`,view:x,type:`u32`,access:`read_write`},{name:`invalidRows`,view:C,type:`u32`,access:`read_write`},{name:`labels`,view:p.labels,type:`u32`,access:`read_write`}],declarations:D,body:`let infinity = bitcast<f32>(0x7f800000u | (index & 0u));
  let invalid = u32(!validPoint(index));
  invalidRows[invalidRowsOffset + index] = invalid;
  processed[processedOffset + index] = invalid;
  ordering[orderingOffset + index] = 0xffffffffu;
  predecessors[predecessorsOffset + index] = 0xffffffffu;
  reachability[reachabilityOffset + index] = infinity;
  labels[labelsOffset + index] = 0xffffffffu;`}),l(e,{id:`${a}-initialize-status`,operation:`GPUOPTICS`,variant:`frontier-initialize-status`,invocationCount:1,bindings:[{name:`status`,view:w,type:`u32`,access:`read_write`}],body:`status[statusOffset] = 0u;
  status[statusOffset + 1u] = 0u;`}),...new n({id:`${a}-invalid-count`,input:C,output:e.createDataView(w.buffer,{format:`uint32`,byteOffset:w.byteOffset+2*Uint32Array.BYTES_PER_ELEMENT,length:1}),operation:`sum`}).getCommandNodes(e)];this.neighborIndex===`grid`&&z.push(...M(e,this,{positions:N,radius:j},E,b,x,S,w));for(let t=0;this.neighborIndex===`brute-force`&&t<Math.ceil((o.maximumIterations??h)/(o.frontierBatchSize??256));t++)z.push(l(e,{id:`${a}-frontier-${t}`,operation:`GPUOPTICS`,variant:`frontier-batch`,invocationCount:256,workgroupSize:256,guardIndex:!1,bindings:[{name:`positions`,view:c,type:`f32`,access:`read`},...b,{name:`core`,view:p.coreDistances,type:`f32`,access:`read`},{name:`ordering`,view:p.ordering,type:`u32`,access:`read_write`},{name:`reachability`,view:p.reachability,type:`f32`,access:`read_write`},{name:`predecessors`,view:p.predecessors,type:`u32`,access:`read_write`},{name:`processed`,view:x,type:`u32`,access:`read_write`},{name:`status`,view:w,type:`u32`,access:`read_write`}],declarations:`${D}
var<workgroup> candidateRows: array<u32, 256>;
var<workgroup> candidateDistances: array<f32, 256>;
var<workgroup> visited: u32;`,body:`let infinity = bitcast<f32>(0x7f800000u | (index & 0u));
  if (index == 0u) { visited = status[statusOffset]; }
  workgroupBarrier();
  for (var iteration = 0u; iteration < ${Math.min(o.frontierBatchSize??256,(o.maximumIterations??h)-t*(o.frontierBatchSize??256))}u; iteration++) {
    var selected = 0xffffffffu; var best = infinity;
    for (var row = index; row < ROWS; row += 256u) {
      let candidate = reachability[reachabilityOffset + row];
      if (processed[processedOffset + row] == 0u && (candidate < best || (candidate == best && row < selected))) {
        selected = row; best = candidate;
      }
    }
    candidateRows[index] = selected; candidateDistances[index] = best;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
      if (index < stride) {
        let otherDistance = candidateDistances[index + stride]; let otherRow = candidateRows[index + stride];
        if (otherDistance < candidateDistances[index] || (otherDistance == candidateDistances[index] && otherRow < candidateRows[index])) {
          candidateDistances[index] = otherDistance; candidateRows[index] = otherRow;
        }
      }
      workgroupBarrier();
    }
    let focus = workgroupUniformLoad(&candidateRows[0]);
    if (focus == 0xffffffffu) { break; }
    if (index == 0u) { ordering[orderingOffset + visited] = focus; visited++; processed[processedOffset + focus] = 1u; }
    storageBarrier(); workgroupBarrier();
    let coreDistance = core[coreOffset + focus];
    if (isFiniteFloat(coreDistance)) {
      for (var row = index; row < ROWS; row += 256u) {
        if (processed[processedOffset + row] != 0u) { continue; }
        ${g?`if (!isRelated(focus, row)) { continue; }
        `:``}let pairDistance = getPointDistance(point(focus), point(row));
        if (pairDistance > MAXIMUM_DISTANCE) { continue; }
        let candidate = max(coreDistance, pairDistance);
        if (candidate < reachability[reachabilityOffset + row]) {
          reachability[reachabilityOffset + row] = candidate; predecessors[predecessorsOffset + row] = focus;
        }
      }
    }
    storageBarrier(); workgroupBarrier();
  }
  if (index == 0u) {
    status[statusOffset] = visited;
    status[statusOffset + 1u] = select(0u, 1u, visited + status[statusOffset + 2u] == ROWS);
  }`}));let B=J.filter(e=>p.ports?.status[e]),V=B.some(e=>e===`reason`||e===`iterationLimitReached`);if(B.length){let t={iterationCount:`status[statusOffset]`,converged:`status[statusOffset + 1u]`,invalidCount:`status[statusOffset + 2u]`,reason:`select(select(2u, 0u, status[statusOffset + 1u] != 0u), 1u, ${S?`overflow[overflowOffset] != 0u`:`false`})`,iterationLimitReached:`u32(status[statusOffset + 1u] == 0u && status[statusOffset] == ${o.maximumIterations??h}u${S?` && overflow[overflowOffset] == 0u`:``})`};z.push(l(e,{id:`${a}-iteration-status`,operation:`GPUOPTICS`,variant:`iteration-status`,invocationCount:1,bindings:[{name:`status`,view:w,type:`u32`,access:`read`},...S&&V?[{name:`overflow`,view:S,type:`u32`,access:`read`}]:[],...B.map(e=>({name:e,view:p.ports.status[e],type:`u32`,access:`read_write`}))],body:B.map(e=>`${e}[${e}Offset] = ${t[e]};`).join(`
`)}))}if(o.extractionMethod===`xi`)return z.push(...O(e,o,a,w)),z;let H=t(e,`${a}-cluster-starts`,`uint32`,h),U=t(e,`${a}-cluster-counts`,`uint32`,h);return z.push(l(e,{id:`${a}-cluster-starts`,operation:`GPUOPTICS`,variant:`dbscan-cluster-starts`,invocationCount:h,bindings:[{name:`core`,view:p.coreDistances,type:`f32`,access:`read`},{name:`ordering`,view:p.ordering,type:`u32`,access:`read`},{name:`reachability`,view:p.reachability,type:`f32`,access:`read`},{name:`status`,view:w,type:`u32`,access:`read`},{name:`starts`,view:H,type:`u32`,access:`read_write`}],body:`var startsCluster = false;
  if (status[statusOffset + 1u] != 0u && index < status[statusOffset]) {
    let row = ordering[orderingOffset + index];
    startsCluster = reachability[reachabilityOffset + row] > ${Math.fround(o.extractionDistance)}f && core[coreOffset + row] <= ${Math.fround(o.extractionDistance)}f;
  }
  starts[startsOffset + index] = u32(startsCluster);`}),...new r({id:`${a}-cluster-scan`,input:H,output:U,mode:`inclusive`}).getCommandNodes(e),l(e,{id:`${a}-extract`,operation:`GPUOPTICS`,variant:`dbscan-extraction`,invocationCount:h,bindings:[{name:`starts`,view:H,type:`u32`,access:`read`},{name:`counts`,view:U,type:`u32`,access:`read`},{name:`ordering`,view:p.ordering,type:`u32`,access:`read`},{name:`reachability`,view:p.reachability,type:`f32`,access:`read`},{name:`status`,view:w,type:`u32`,access:`read`},{name:`labels`,view:p.labels,type:`u32`,access:`read_write`}],body:`if (status[statusOffset + 1u] == 0u || index >= status[statusOffset]) { return; }
  let row = ordering[orderingOffset + index];
  if (starts[startsOffset + index] != 0u || reachability[reachabilityOffset + row] <= ${Math.fround(o.extractionDistance)}f) {
    labels[labelsOffset + row] = counts[countsOffset + index] - 1u;
  }`})),z}},Z=500,Q=.3,$=[.04,.04,.96,.26],ee=40,te=.22,ne=C({parameters:D,caption:`OPTICS reachability plot and the clusters extracted with the xi method.`,createInputs:({random:e,world:t})=>{let n=w(e,{width:t.width,height:t.height-Q},Z,4,.12);for(let e=0;e<Z;e++)n.positions[e*2+1]+=Q;return{...n,index:E(n.positions),focus:{row:-1},lit:{key:``,labels:null}}},build(e,t,n){let r=e.allocate(`ordering`,`uint32`,t.count),i=e.allocate(`core-distances`,`float32`,t.count),a=e.allocate(`reachability`,`float32`,t.count),o=e.allocate(`predecessors`,`uint32`,t.count),s=e.allocate(`labels`,`uint32`,t.count);return e.graph.add(new X({positions:e.upload(`positions`,`float32x2`,t.positions).view,minimumSamples:n.minimumSamples,maximumDistance:n.maximumDistance,extractionMethod:`xi`,xi:n.xi,output:{ordering:r.view,coreDistances:i.view,reachability:a.view,predecessors:o.view,labels:s.view}})),{outputs:{labels:s,ordering:r,reachability:a,predecessors:o,plot:e.allocate(`plot`,`float32`,Z),memberDots:e.allocate(`member-dots`,`float32x2`,Z),clusterPlot:e.allocate(`cluster-plot`,`float32`,Z),positions:e.upload(`points`,`float32x2`,t.positions)}}},interaction:{kind:`probe`,hint:`hover a point`,rest:[.6,.4],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=a(n.ordering),s=a(n.reachability),c=a(n.predecessors),l=a(n.labels),u=T(t.index,e.x,e.y,t.focus.row);if(l){let n=te;for(let r=0;r<Z;r++){if(l[r]===4294967295)continue;let i=t.index.distanceTo(r,e.x,e.y);i<n&&(n=i,u=r)}}if(t.focus.row=u,!o||!s||!c||!l)return{};let d=new Float32Array(Z),f=new Uint32Array(Z);for(let e=0;e<Z;e++){let t=o[e];f[t]=e;let n=s[t];d[e]=Number.isFinite(n)?Math.min(n,r.maximumDistance):r.maximumDistance}n.plot.write(d);let p=$[1]*i.height,m=[{shape:`line`,from:[$[0]*i.width,p],to:[$[2]*i.width,p]}],h=u<0||l[u]===4294967295?-1:l[u],g=`${h}`;if(t.lit.key!==g||t.lit.labels!==l){t.lit={key:g,labels:l};let e=new Float32Array(Z*2).fill(-10),r=new Float32Array(Z);for(let n=0;n<Z;n++)h<0||l[n]!==h||(e.set([t.positions[n*2],t.positions[n*2+1]],n*2),r[f[n]]=d[f[n]]);n.memberDots.write(e),n.clusterPlot.write(r)}if(u<0)return{glyphs:m};let _=f[u],v=($[0]+(_+.5)/Z*($[2]-$[0]))*i.width;m.push({shape:`line`,from:[v,p],to:[v,$[3]*i.height]});let y=[t.positions[u*2],t.positions[u*2+1]],b=u;for(let e=0;e<ee;e++){let e=c[b];if(e===4294967295||e>=Z)break;y.push(t.positions[e*2],t.positions[e*2+1]),b=e}y.length>2&&m.push({shape:`polyline`,points:y}),m.push({shape:`crosshair`,at:[y[0],y[1]],size:12});let x=s[u],S=l[u];return{glyphs:m,readout:`order ${_} · reachability ${Number.isFinite(x)?x.toFixed(3):`none`} · ${S===4294967295?`no cluster`:`cluster ${S}`}`}}},draw:({outputs:e,values:t,theme:n})=>[{layer:`dots`,context:!0,positions:e.positions,radius:2},{layer:`dots`,positions:e.memberDots,radius:10,color:[...n.ink,.9]},{layer:`dots`,positions:e.positions,values:e.labels,radius:4.5},{layer:`chart`,kind:`bars`,values:e.plot,range:[0,t.maximumDistance],rectangle:$,color:[...n.categories[0],.85]},{layer:`chart`,kind:`bars`,values:e.clusterPlot,range:[0,t.maximumDistance],rectangle:$,color:[...n.ink,.95]}]});export{ne as default};