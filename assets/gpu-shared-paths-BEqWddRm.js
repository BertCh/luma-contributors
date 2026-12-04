import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,r as n}from"./line-feature-provenance-KIOyDmdZ.js";import{t as r}from"./capacity-prefix-nodes-B2s0hLJZ.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as s}from"./scan-total-B7xJNn_n.js";import{t as c}from"./gpu-scan-DYqXBYCv.js";import{s as l,t as ee}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as te,r as ne,t as re}from"./list-ranking-DN2Ze7TC.js";import{D as ie,O as ae,_ as u,f as d,j as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as oe}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as se}from"./segment-pair-nodes-D3tYf2Xw.js";import{b as m}from"./spatial-context-DmS4L1rK.js";var h=`GPUSharedPaths`,g=12,_=5;function ce(e){return d(e,48)}function v(e,n,r){let i=a(e,[`id`,`spatialContext`,`left`,`right`,`intersectionCapacity`,`output`,`spatialSort`,`leafCapacity`]);return Object.freeze({...i,left:t(n,i.left),right:t(n,i.right),output:Object.freeze({runs:a(i.output.runs,[`leftSourceIds`,`rightSourceIds`,`leftPartRows`,`rightPartRows`,`forward`,`offsets`,`positions`]),status:a(i.output.status,[`count`,`vertexCount`,`requiredVertexCount`,`overflow`,`requiredCount`,`uncertainCount`,`candidateOverflow`])})})}var y=class{id;props;spatialContext;leftVertexCount;runCapacity;vertexCapacity;constructor(t){this.id=t.id??`shared-paths`,this.spatialContext=m(this.id,t.spatialContext);let n=v(t,this.id,this.spatialContext);this.props=n,e(this.id,n.leafCapacity===void 0||n.leafCapacity>=n.right.positions.length||!!(n.output.status.candidateOverflow||n.output.status.overflow),`leafCapacity ${String(n.leafCapacity)} below the right segment slot count ${n.right.positions.length} requires output.status.candidateOverflow or output.status.overflow`);let{id:r}=this,{runs:i,status:a}=n.output,{left:s,right:c}=n;o(r,{"output.runs.leftSourceIds":i.leftSourceIds,"output.runs.rightSourceIds":i.rightSourceIds,"output.runs.leftPartRows":i.leftPartRows,"output.runs.rightPartRows":i.rightPartRows,"output.runs.forward":i.forward,"output.runs.offsets":i.offsets,"output.runs.positions":i.positions,...Object.fromEntries(Object.entries(a).map(([e,t])=>[`output.status.${e}`,t]))},{separateDispatches:!0}),o(r,{"output.runs.leftSourceIds":i.leftSourceIds,"output.runs.rightSourceIds":i.rightSourceIds,"output.runs.forward":i.forward,"output.runs.offsets":i.offsets});for(let[e,t,n,l]of[[`left`,s,i.leftSourceIds,i.leftPartRows],[`right`,c,i.rightSourceIds,i.rightPartRows]]){if(!t.featureOffsets&&!t.sourceIds&&!l)continue;let i={[`output.runs.${e}SourceIds`]:n,[`output.runs.${e}PartRows`]:l};o(r,i),p(r,i,{"output.status.count":a.count})}o(r,{"output.status.count":a.count,"output.status.vertexCount":a.vertexCount,"output.status.requiredCount":a.requiredCount,"output.status.requiredVertexCount":a.requiredVertexCount,"output.status.overflow":a.overflow,"output.status.candidateOverflow":a.candidateOverflow}),p(r,[i.leftSourceIds,i.rightSourceIds,i.leftPartRows,i.rightPartRows,i.forward,i.offsets,i.positions,...Object.values(a)],[s.positions,s.lineOffsets,s.featureOffsets,s.sourceIds,c.positions,c.lineOffsets,c.featureOffsets,c.sourceIds]);for(let[e,t]of[[`left`,n.left],[`right`,n.right]]){if(t.kind!==`lines`)throw Error(`${r} ${e} must be linestring geometry`);if(f(t.positions,[`float32x2`],`${r} ${e}.positions`),f(t.lineOffsets,[`uint32`],`${r} ${e}.lineOffsets`),t.lineOffsets.length<2)throw Error(`${r} ${e}.lineOffsets requires at least one line and a terminal entry`);if(t.positions.length<1)throw Error(`${r} ${e}.positions must hold at least one vertex`)}u(r,`intersectionCapacity`,n.intersectionCapacity),this.leftVertexCount=n.left.positions.length;for(let[e,t]of[[`output.runs.leftSourceIds`,i.leftSourceIds],[`output.runs.rightSourceIds`,i.rightSourceIds],[`output.runs.forward`,i.forward],[`output.runs.offsets`,i.offsets]])f(t,[`uint32`],`${r} ${e}`);f(i.positions,[`float32x2`],`${r} output.runs.positions`),this.runCapacity=i.leftSourceIds.length;for(let[e,t]of[[`leftPartRows`,i.leftPartRows],[`rightPartRows`,i.rightPartRows]])if(t&&(f(t,[`uint32`],`${r} output.runs.${e}`),t.length!==this.runCapacity))throw Error(`${r} output.runs.${e} length must equal run capacity`);if(this.vertexCapacity=i.positions.length,this.runCapacity<1||i.rightSourceIds.length!==this.runCapacity||i.forward.length!==this.runCapacity)throw Error(`${r} output.runs ids need equal nonzero length`);if(i.offsets.length!==this.runCapacity+1)throw Error(`${r} output.runs.offsets needs capacity + 1 rows`);if(this.vertexCapacity<1)throw Error(`${r} output.runs.positions must be non-empty`);for(let[e,t]of[[`count`,a.count],[`vertexCount`,a.vertexCount],[`overflow`,a.overflow],[`requiredCount`,a.requiredCount],[`requiredVertexCount`,a.requiredVertexCount],[`uncertainCount`,a.uncertainCount],[`candidateOverflow`,a.candidateOverflow]])if(t&&(f(t,[`uint32`],`${r} output.status.${e}`),t.length<1))throw Error(`${r} output.status.${e} needs one row`)}getCommandNodes(e){let{id:t,props:a,runCapacity:o,vertexCapacity:d}=this,{left:f,right:p}=a,{runs:m,status:v}=a.output;ie(t,e,[f.positions,f.lineOffsets,f.featureOffsets,f.sourceIds,p.positions,p.lineOffsets,p.featureOffsets,p.sourceIds,m.leftPartRows,m.rightPartRows,m.leftSourceIds,m.rightSourceIds,m.forward,m.offsets,m.positions,v.count,v.vertexCount,v.overflow,v.requiredCount,v.requiredVertexCount,v.uncertainCount,v.candidateOverflow]);for(let[n,r]of[[`left`,a.left],[`right`,a.right]])ae(t,`${n}.positions rows`,r.positions.length,oe(e.device));u(t,`intersectionCapacity`,a.intersectionCapacity,1,ce(e.device));let y=[],b=a.intersectionCapacity,x=(n,r,a)=>i(e,`${t}-${n}`,r,a),S=x(`pair-left`,`uint32`,b),C=x(`pair-right`,`uint32`,b),w=x(`pair-count`,`uint32`,1),T=x(`pair-overflow`,`uint32`,1),E=x(`uncertain-count`,`uint32`,1),D=x(`kinds`,`uint32`,b),O=x(`points`,`float32x2`,b),k=x(`end-points`,`float32x2`,b),A=x(`left-rings`,`uint32`,b),j=x(`right-rings`,`uint32`,b);y.push(...se(e,{id:`${t}-intersection`,left:f,right:p,spatialSort:a.spatialSort,leafCapacity:a.leafCapacity,output:{pairs:{leftRows:S,rightRows:C,status:{count:w,overflow:T}},status:{uncertainCount:E},kinds:D,points:O,endPoints:k,leftRings:A,rightRings:j}}));let M=e=>`
fn ${e}Vertex(vertex: u32) -> vec2f {
  return vec2f(${e}Positions[${e}PositionsOffset + vertex * 2u], ${e}Positions[${e}PositionsOffset + vertex * 2u + 1u]);
}`,le=`
// Coordinate of p along direction d on the dominant axis; ascending along d.
fn keyOf(p: vec2f, d: vec2f) -> f32 {
  if (abs(d.x) >= abs(d.y)) { return p.x * select(-1.0, 1.0, d.x > 0.0); }
  return p.y * select(-1.0, 1.0, d.y > 0.0);
}
// Component of d on the dominant axis of reference.
fn axisComponent(d: vec2f, reference: vec2f) -> f32 {
  if (abs(reference.x) >= abs(reference.y)) { return d.x; }
  return d.y;
}`,N=x(`span-table`,`uint32`,b*g);y.push(l(e,{id:`${t}-directions`,operation:h,variant:`directions`,bindings:[{name:`leftPositions`,view:f.positions,type:`f32`,access:`read`},{name:`rightPositions`,view:p.positions,type:`f32`,access:`read`},{name:`pairLeft`,view:S,type:`u32`,access:`read`},{name:`pairRight`,view:C,type:`u32`,access:`read`},{name:`pairCount`,view:w,type:`u32`,access:`read`},{name:`kinds`,view:D,type:`u32`,access:`read`},{name:`spanTable`,view:N,type:`u32`,access:`read_write`}],invocationCount:b,declarations:`${M(`left`)}${M(`right`)}${le}`,body:`let row = spanTableOffset + index * ${g}u;
  var flags = 0u;
  if (index < pairCount[pairCountOffset] && kinds[kindsOffset + index] == 4u) {
    let leftSegment = pairLeft[pairLeftOffset + index];
    let rightSegment = pairRight[pairRightOffset + index];
    let leftDirection = leftVertex(leftSegment + 1u) - leftVertex(leftSegment);
    let rightDirection = rightVertex(rightSegment + 1u) - rightVertex(rightSegment);
    flags = 1u;
    if ((axisComponent(rightDirection, leftDirection) > 0.0) == (axisComponent(leftDirection, leftDirection) > 0.0)) { flags = flags | 2u; }
    spanTable[row + 9u] = leftSegment;
  }
  spanTable[row] = flags;
  spanTable[row + 1u] = 0xffffffffu;
  spanTable[row + 2u] = 0u;`}),l(e,{id:`${t}-spans`,operation:h,variant:`spans`,bindings:[{name:`leftPositions`,view:f.positions,type:`f32`,access:`read`},{name:`pairLeft`,view:S,type:`u32`,access:`read`},{name:`points`,view:O,type:`f32`,access:`read`},{name:`endPoints`,view:k,type:`f32`,access:`read`},{name:`leftRings`,view:A,type:`u32`,access:`read`},{name:`rightRings`,view:j,type:`u32`,access:`read`},{name:`spanTable`,view:N,type:`u32`,access:`read_write`}],invocationCount:b,declarations:`${M(`left`)}${le}`,body:`let row = spanTableOffset + index * ${g}u;
  if ((spanTable[row] & 1u) == 0u) { return; }
  let segment = pairLeft[pairLeftOffset + index];
  let direction = leftVertex(segment + 1u) - leftVertex(segment);
  var first = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  var second = vec2f(endPoints[endPointsOffset + index * 2u], endPoints[endPointsOffset + index * 2u + 1u]);
  if (keyOf(second, direction) < keyOf(first, direction)) {
    let swap = first;
    first = second;
    second = swap;
  }
  spanTable[row + 3u] = bitcast<u32>(first.x);
  spanTable[row + 4u] = bitcast<u32>(first.y);
  spanTable[row + 5u] = bitcast<u32>(second.x);
  spanTable[row + 6u] = bitcast<u32>(second.y);
  spanTable[row + 7u] = leftRings[leftRingsOffset + index];
  spanTable[row + 8u] = rightRings[rightRingsOffset + index];`}));let ue=`
const PAIR_CAPACITY: u32 = ${b}u;
const SPAN_NONE: u32 = 0xffffffffu;
fn spanWord(span: u32, word: u32) -> u32 { return spanTable[spanTableOffset + span * ${g}u + word]; }
fn isSpan(span: u32) -> bool { return span < PAIR_CAPACITY && (spanWord(span, 0u) & 1u) != 0u; }
fn spanSegment(span: u32) -> u32 { return spanWord(span, 9u); }
// Whether span second starts where span first ends, on the same line pair and direction.
fn follows(first: u32, second: u32) -> bool {
  return isSpan(first) && isSpan(second) && first != second &&
    spanWord(first, 7u) == spanWord(second, 7u) && spanWord(first, 8u) == spanWord(second, 8u) &&
    (spanWord(first, 0u) & 2u) == (spanWord(second, 0u) & 2u) &&
    spanWord(first, 5u) == spanWord(second, 3u) && spanWord(first, 6u) == spanWord(second, 4u);
}`;y.push(l(e,{id:`${t}-links`,operation:h,variant:`links`,bindings:[{name:`pairLeft`,view:S,type:`u32`,access:`read`},{name:`pairCount`,view:w,type:`u32`,access:`read`},{name:`spanTable`,view:N,type:`u32`,access:`read_write`}],invocationCount:b,declarations:`${ue}
// In-kernel lower bound on data-dependent keys; GPUGallopingSearch is a batch node and would
// add a pass and a buffer.
fn lowerBound(value: u32) -> u32 {
  var low = 0u;
  var high = pairCount[pairCountOffset];
  while (low < high) {
    let middle = (low + high) / 2u;
    if (pairLeft[pairLeftOffset + middle] < value) { low = middle + 1u; } else { high = middle; }
  }
  return low;
}`,body:`if (!isSpan(index)) { return; }
  let segment = spanSegment(index);
  var first = 0u;
  if (segment > 0u) { first = lowerBound(segment - 1u); }
  let last = lowerBound(segment + 2u);
  var hasPrevious = 0u;
  var next = SPAN_NONE;
  for (var other = first; other < last; other++) {
    if (follows(other, index) && spanSegment(other) <= segment) { hasPrevious = 1u; }
    if (next == SPAN_NONE && follows(index, other) && spanSegment(other) >= segment) { next = other; }
  }
  spanTable[spanTableOffset + index * ${g}u + 1u] = next;
  spanTable[spanTableOffset + index * ${g}u + 2u] = hasPrevious;`}));let P=x(`run-flags`,`uint32`,b),F=x(`run-ranks`,`uint32`,b),I=x(`vertex-counts`,`uint32`,b),L=x(`vertex-starts`,`uint32`,b),R=x(`vertex-total`,`uint32`,1),z=`${ue}
fn startsRun(span: u32) -> bool { return isSpan(span) && spanWord(span, 2u) == 0u; }
// Whether the end of span is a vertex of the run: not when the chain goes on in the same segment.
fn emitsEnd(span: u32) -> bool {
  let next = spanWord(span, 1u);
  return next == SPAN_NONE || spanSegment(next) != spanSegment(span);
}`,B=e=>[x(`${e}-a`,`uint32`,b),x(`${e}-b`,`uint32`,b)],V=B(`size-pointer`),H=B(`size-total`),U=B(`emit-pointer`),W=ne(b),G=re(e,{id:`${t}-size-round`,operation:h,variant:`size-round`,length:b,rounds:W,pointers:V,values:[{name:`total`,views:H,rule:`add`}]}),de=H[G.finalIndex],fe=re(e,{id:`${t}-emit-round`,operation:h,variant:`emit-round`,length:b,rounds:W,pointers:U,values:[]}),K=U[fe.finalIndex];y.push(l(e,{id:`${t}-size-init`,operation:h,variant:`size-init`,bindings:[{name:`spanTable`,view:N,type:`u32`,access:`read`},{name:`sizePointer`,view:V[0],type:`u32`,access:`read_write`},{name:`sizeTotal`,view:H[0],type:`u32`,access:`read_write`},{name:`emitPointer`,view:U[0],type:`u32`,access:`read_write`}],invocationCount:b,declarations:z,body:`let valid = isSpan(index);
  sizePointer[sizePointerOffset + index] = select(SPAN_NONE, spanWord(index, 1u), valid);
  sizeTotal[sizeTotalOffset + index] = select(0u, select(0u, 1u, emitsEnd(index)), valid);
  emitPointer[emitPointerOffset + index] = select(SPAN_NONE, select(spanWord(index, 1u), index, emitsEnd(index)), valid);`}),...G.nodes,...fe.nodes,l(e,{id:`${t}-run-sizes`,operation:h,variant:`run-sizes`,bindings:[{name:`spanTable`,view:N,type:`u32`,access:`read`},{name:`sizeTotal`,view:de,type:`u32`,access:`read`},{name:`runFlags`,view:P,type:`u32`,access:`read_write`},{name:`vertexCounts`,view:I,type:`u32`,access:`read_write`}],invocationCount:b,declarations:z,body:`let starts = startsRun(index);
  runFlags[runFlagsOffset + index] = select(0u, 1u, starts);
  // The start point plus one vertex per emitting span of the chain.
  vertexCounts[vertexCountsOffset + index] = select(0u, 1u + sizeTotal[sizeTotalOffset + index], starts);`}),...new c({id:`${t}-run-scan`,input:P,output:F,mode:`exclusive`}).getCommandNodes(e),...new c({id:`${t}-vertex-scan`,input:I,output:L,mode:`exclusive`}).getCommandNodes(e),...s(e,{id:`${t}-vertex`,operation:h,counts:I,offsets:L,rowCount:b,total:R}));let q=x(`run-table`,`uint32`,b*_),pe=r(e,{id:`${t}-capacity-prefix`,operation:h,length:Math.min(o,b),bindings:[{name:`runFlags`,view:P,type:`u32`,access:`read`},{name:`runRanks`,view:F,type:`u32`,access:`read`},{name:`vertexTotal`,view:R,type:`u32`,access:`read`},{name:`runTable`,view:q,type:`u32`,access:`read`}],body:`let total=runRanks[runRanksOffset+${b-1}u]+runFlags[runFlagsOffset+${b-1}u];
if(index>=total) {return;}
var end=vertexTotal[vertexTotalOffset];
if(index+1u<total) {end=runTable[runTableOffset+(index+1u)*${_}u];}
if(end>${d}u) {return;}
if(index+1u<min(total,${o}u)) {
 var nextEnd=vertexTotal[vertexTotalOffset];
 if(index+2u<total) {nextEnd=runTable[runTableOffset+(index+2u)*${_}u];}
 if(nextEnd<=${d}u) {return;}
}`}),J=x(`state`,`uint32`,8);y.push(l(e,{id:`${t}-run-table`,operation:h,variant:`run-table`,bindings:[{name:`spanTable`,view:N,type:`u32`,access:`read`},{name:`runFlags`,view:P,type:`u32`,access:`read`},{name:`runRanks`,view:F,type:`u32`,access:`read`},{name:`vertexStarts`,view:L,type:`u32`,access:`read`},{name:`runTable`,view:q,type:`u32`,access:`read_write`}],invocationCount:b,body:`if (runFlags[runFlagsOffset + index] == 0u) { return; }
  let row = runTableOffset + runRanks[runRanksOffset + index] * ${_}u;
  let source = spanTableOffset + index * ${g}u;
  runTable[row] = vertexStarts[vertexStartsOffset + index];
  runTable[row + 1u] = spanTable[source + 7u];
  runTable[row + 2u] = spanTable[source + 8u];
  runTable[row + 3u] = (spanTable[source] >> 1u) & 1u;
  runTable[row + 4u] = index;`}),...pe.nodes,l(e,{id:`${t}-finalize`,operation:h,variant:`finalize`,bindings:[{name:`fitting`,view:pe.count,type:`u32`,access:`read`},{name:`runFlags`,view:P,type:`u32`,access:`read`},{name:`runRanks`,view:F,type:`u32`,access:`read`},{name:`vertexTotal`,view:R,type:`u32`,access:`read`},{name:`runTable`,view:q,type:`u32`,access:`read`},{name:`pairOverflow`,view:T,type:`u32`,access:`read`},{name:`state`,view:J,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const LAST: u32 = ${b-1}u;
const RUN_CAPACITY: u32 = ${o}u;
const VERTEX_CAPACITY: u32 = ${d}u;`,body:`let totalRuns = runRanks[runRanksOffset + LAST] + runFlags[runFlagsOffset + LAST];
  let totalVertices = vertexTotal[vertexTotalOffset];
  let low = fitting[fittingOffset];
  var written = totalVertices;
  if (low < totalRuns) { written = runTable[runTableOffset + low * ${_}u]; }
  state[stateOffset] = low;
  state[stateOffset + 1u] = written;
  state[stateOffset + 2u] = totalRuns;
  state[stateOffset + 3u] = totalVertices;
  state[stateOffset + 4u] = select(0u, 1u, low < totalRuns || totalVertices > VERTEX_CAPACITY || pairOverflow[pairOverflowOffset] != 0u);
  state[stateOffset + 5u] = select(0u, 1u, pairOverflow[pairOverflowOffset] != 0u);`}),l(e,{id:`${t}-write-runs`,operation:h,variant:`write-runs`,bindings:[{name:`state`,view:J,type:`u32`,access:`read`},{name:`runTable`,view:q,type:`u32`,access:`read`},{name:`leftSourceIds`,view:m.leftSourceIds,type:`u32`,access:`read_write`},{name:`rightSourceIds`,view:m.rightSourceIds,type:`u32`,access:`read_write`},{name:`forward`,view:m.forward,type:`u32`,access:`read_write`},{name:`offsets`,view:m.offsets,type:`u32`,access:`read_write`}],invocationCount:o+1,declarations:`const RUN_CAPACITY: u32 = ${o}u;`,body:`if (index < state[stateOffset]) {
    let row = runTableOffset + index * ${_}u;
    leftSourceIds[leftSourceIdsOffset + index] = runTable[row + 1u];
    rightSourceIds[rightSourceIdsOffset + index] = runTable[row + 2u];
    forward[forwardOffset + index] = runTable[row + 3u];
    offsets[offsetsOffset + index] = runTable[row];
  } else {
    if (index < RUN_CAPACITY) {
      leftSourceIds[leftSourceIdsOffset + index] = 0xffffffffu;
      rightSourceIds[rightSourceIdsOffset + index] = 0xffffffffu;
      forward[forwardOffset + index] = 0u;
    }
    offsets[offsetsOffset + index] = state[stateOffset + 1u];
  }`}));let Y=x(`row-heads`,`uint32`,d),X=x(`row-steps`,`uint32`,d),Z=x(`row-nodes`,`uint32`,d),Q=x(`round-distance`,`uint32`,1);y.push(l(e,{id:`${t}-row-heads`,operation:h,variant:`row-heads`,bindings:[{name:`state`,view:J,type:`u32`,access:`read`},{name:`runTable`,view:q,type:`u32`,access:`read`},{name:`vertexTotal`,view:R,type:`u32`,access:`read`},{name:`emitFinal`,view:K,type:`u32`,access:`read`},{name:`rowHeads`,view:Y,type:`u32`,access:`read_write`},{name:`rowSteps`,view:X,type:`u32`,access:`read_write`},{name:`rowNodes`,view:Z,type:`u32`,access:`read_write`}],invocationCount:d,declarations:`const SPAN_NONE: u32 = 0xffffffffu;`,body:`var head = SPAN_NONE;
  var step = 0u;
  let totalRuns = state[stateOffset];
  if (index < vertexTotal[vertexTotalOffset] && totalRuns > 0u) {
    // Last run whose first vertex row is at most index.
    var low = 0u;
    var high = totalRuns;
    while (high - low > 1u) {
      let middle = (low + high) / 2u;
      if (runTable[runTableOffset + middle * ${_}u] <= index) { low = middle; } else { high = middle; }
    }
    head = runTable[runTableOffset + low * ${_}u + 4u];
    step = index - runTable[runTableOffset + low * ${_}u];
  }
  rowHeads[rowHeadsOffset + index] = head;
  rowSteps[rowStepsOffset + index] = step;
  rowNodes[rowNodesOffset + index] = select(SPAN_NONE, emitFinal[emitFinalOffset + head], head != SPAN_NONE && step == 1u);`}),l(e,{id:`${t}-emit-successor`,operation:h,variant:`emit-successor`,bindings:[{name:`spanTable`,view:N,type:`u32`,access:`read`},{name:`emitFinal`,view:K,type:`u32`,access:`read`},{name:`successor`,view:V[0],type:`u32`,access:`read_write`}],invocationCount:b,declarations:z,body:`let next = spanWord(index, 1u);
  var result = SPAN_NONE;
  if (isSpan(index) && next != SPAN_NONE) { result = emitFinal[emitFinalOffset + next]; }
  successor[successorOffset + index] = result;`}),ee(e,{id:`${t}-round-distance`,operation:h,view:Q,type:`u32`,value:`1u`}));for(let n=0;n<W;n++)y.push(l(e,{id:`${t}-row-round-${n}`,operation:h,variant:`row-round`,bindings:[{name:`sizeTotal`,view:de,type:`u32`,access:`read`},{name:`rowHeads`,view:Y,type:`u32`,access:`read`},{name:`rowSteps`,view:X,type:`u32`,access:`read`},{name:`roundDistance`,view:Q,type:`u32`,access:`read`},{name:`successor`,view:V[n%2],type:`u32`,access:`read`},{name:`rowNodes`,view:Z,type:`u32`,access:`read_write`}],invocationCount:d,declarations:`const SPAN_NONE: u32 = 0xffffffffu;`,body:`let head = rowHeads[rowHeadsOffset + index];
  if (head == SPAN_NONE) { return; }
  let step = rowSteps[rowStepsOffset + index];
  let distance = roundDistance[roundDistanceOffset];
  // Row u = step - 1 of a chain with sizeTotal rows is filled in the round where distance <= u < 2 * distance.
  if (step <= distance || step - 1u >= 2u * distance || step > sizeTotal[sizeTotalOffset + head]) { return; }
  rowNodes[rowNodesOffset + index] = successor[successorOffset + rowNodes[rowNodesOffset + index - distance]];`}),l(e,{id:`${t}-row-distance-${n}`,operation:h,variant:`row-distance`,bindings:[{name:`roundDistance`,view:Q,type:`u32`,access:`read_write`}],invocationCount:1,body:`roundDistance[roundDistanceOffset] = roundDistance[roundDistanceOffset] * 2u;`}),te(e,{id:`${t}-row-pointer`,operation:h,variant:`row-pointer`,length:b,pointers:V,values:[]},n));y.push(l(e,{id:`${t}-write-vertices`,operation:h,variant:`write-vertices`,bindings:[{name:`state`,view:J,type:`u32`,access:`read`},{name:`spanTable`,view:N,type:`u32`,access:`read`},{name:`runRanks`,view:F,type:`u32`,access:`read`},{name:`rowHeads`,view:Y,type:`u32`,access:`read`},{name:`rowSteps`,view:X,type:`u32`,access:`read`},{name:`rowNodes`,view:Z,type:`u32`,access:`read`},{name:`outPositions`,view:m.positions,type:`f32`,access:`read_write`}],invocationCount:d,declarations:z,body:`let head = rowHeads[rowHeadsOffset + index];
  if (head == SPAN_NONE || runRanks[runRanksOffset + head] >= state[stateOffset]) { return; }
  let step = rowSteps[rowStepsOffset + index];
  // Row 0 is the start of the head span; later rows are the ends of the emitting spans in order.
  let span = select(rowNodes[rowNodesOffset + index], head, step == 0u);
  let word = select(5u, 3u, step == 0u);
  outPositions[outPositionsOffset + index * 2u] = bitcast<f32>(spanWord(span, word));
  outPositions[outPositionsOffset + index * 2u + 1u] = bitcast<f32>(spanWord(span, word + 1u));`}));let $=[{name:`state`,view:J,type:`u32`,access:`read`}];v.overflow&&$.push({name:`uncertainCount`,view:E,type:`u32`,access:`read`});let me=[[`count`,v.count,0],[`vertexCount`,v.vertexCount,1],[`requiredCount`,v.requiredCount,2],[`requiredVertexCount`,v.requiredVertexCount,3],[`overflow`,v.overflow,4],[`candidateOverflow`,v.candidateOverflow,5]];for(let[e,t]of me)t&&$.push({name:e,view:t,type:`u32`,access:`read_write`});y.push(l(e,{id:`${t}-scalars`,operation:h,variant:`scalars`,bindings:$,invocationCount:1,body:me.filter(([,e])=>e).map(([e,,t])=>e===`overflow`?`overflow[overflowOffset] = select(0u, 1u, state[stateOffset + ${t}u] != 0u || uncertainCount[uncertainCountOffset] != 0u);`:`${e}[${e}Offset] = state[stateOffset + ${t}u];`).join(`
  `)})),v.uncertainCount&&y.push(l(e,{id:`${t}-uncertainty`,operation:h,variant:`uncertainty`,bindings:[{name:`uncertainCount`,view:E,type:`u32`,access:`read`},{name:`output`,view:v.uncertainCount,type:`u32`,access:`read_write`}],invocationCount:1,body:`output[outputOffset] = uncertainCount[uncertainCountOffset];`}));for(let[r,i,a,s]of[[`left`,f,m.leftSourceIds,m.leftPartRows],[`right`,p,m.rightSourceIds,m.rightPartRows]])(i.featureOffsets||i.sourceIds||s)&&y.push(l(e,{id:`${t}-${r}-feature-provenance`,operation:h,invocationCount:o,bindings:[{name:`count`,view:v.count,type:`u32`,access:`read`},{name:`identities`,view:a,type:`u32`,access:`read_write`},...s?[{name:`partRows`,view:s,type:`u32`,access:`read_write`}]:[],...i.featureOffsets?[{name:`features`,view:i.featureOffsets,type:`u32`,access:`read`}]:[],...i.sourceIds?[{name:`callerIds`,view:i.sourceIds,type:`u32`,access:`read`}]:[]],declarations:n(i),body:`if(index>=count[countOffset]){${s?`partRows[partRowsOffset+index]=0xffffffffu;`:``}return;}
let part=identities[identitiesOffset+index];${s?`partRows[partRowsOffset+index]=part;`:``}
let feature=lineFeature(part);
identities[identitiesOffset+index]=${i.sourceIds?`callerIds[callerIdsOffset+feature]`:`feature`};`}));return y}};export{y as t};