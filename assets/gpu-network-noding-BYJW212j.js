import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{o as t,s as n}from"./network-view-utils-Byx8CXxa.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{t as s}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{s as c,t as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as u}from"./sorted-segment-offsets-CEdZBaHs.js";import{_ as d,j as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as p,t as m}from"./gpu-line-split-C52eXeSM.js";import{n as h}from"./gpu-line-noding-BA7YuJBt.js";import{b as g,s as _}from"./spatial-context-DmS4L1rK.js";import{t as v}from"./network-workgroup-counters-BG1Cyc9s.js";import{p as y}from"./wgsl-common-BKrfDSni.js";import{i as b}from"./line-feature-provenance-KIOyDmdZ.js";var x=Object.freeze({..._,measure:`distance`}),S=`GPUNetworkNoding`;function C(e){return Math.floor(p(e)/4)}var w=`${y}
fn getOrderedKey(value: f32) -> u32 {
  let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn getOrderedValue(key: u32) -> f32 {
  return bitcast<f32>(select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u));
}`,T=class{id;props;lineSplit;splitCandidateOverflow;nodeCapacity;edgeCapacity;spatialContext;get outputTopology(){return this.props.output}constructor(t){let r=E(t);this.id=r.id??`network-noding`,this.props=r;let{id:a}=this;e(a,r.output.pieces.geometry.sourceIds===void 0,`output.pieces.geometry.sourceIds is input identity metadata, not a written piece output; use output.pieces.sourceFeatureIds for caller identities and sourcePartRows for input line rows`);let o=[`complete`,`unresolvedCount`,`approximation`,`converged`,`invalidCount`,`iterationCount`,`iterationLimitReached`,`requiredRingCount`,`ringCount`,`uncertainCount`].find(e=>r.output.pieces.status[e]!==void 0);e(a,o===void 0,`output.pieces.status.${o} has no line-split output semantics; use output.status.uncertainCount for uncertified pairs or output.pieces.status.overflow for incomplete geometry`),this.spatialContext=g(a,r.spatialContext,x);let s=r.output;n(this.id,s,[{outputs:{edges:s.edges},inputs:{count:s.pieces.status.count,offsets:s.pieces.geometry.lineOffsets,positions:s.pieces.geometry.positions}},{outputs:{neighbors:s.topology.neighbors,weights:s.topology.weights,edgeIds:s.topology.edgeIds},inputs:{edges:s.edges}},{outputs:{count:s.nodes.status.count,requiredCount:s.nodes.status.requiredCount,overflow:s.status?.overflow},inputs:{splitOverflow:s.pieces.status.overflow,splitCandidateOverflow:s.pieces.status.candidateOverflow}}]);let{nodes:c,edges:l,topology:u,pieces:p}=r.output;if(e(a,r.leafCapacity===void 0||r.leafCapacity>=r.lines.positions.length||!!(p.status.candidateOverflow||r.output.status?.overflow),`leafCapacity ${r.leafCapacity} below lines.positions.length ${r.lines.positions.length} requires output.pieces.status.candidateOverflow or output.status.overflow to expose candidate loss`),d(a,`intersectionCapacity`,r.intersectionCapacity),f(r.tolerance,[`float32`],`${a} tolerance`),r.tolerance.length<1)throw Error(`${a} tolerance must contain one float32 row`);f(c.positions,[`float32x2`],`${a} output.nodes.positions`);for(let[e,t]of[[`output.nodes.status.count`,c.status.count],[`output.nodes.status.requiredCount`,c.status.requiredCount],[`output.status.overflow`,r.output.status?.overflow],[`output.status.uncertainCount`,r.output.status?.uncertainCount]])if(t&&(f(t,[`uint32`],`${a} ${e}`),t.length<1))throw Error(`${a} ${e} must contain one uint32 row`);if(this.nodeCapacity=c.positions.length,e(a,p.sourceFeatureRows!==void 0,`output.pieces.sourceFeatureRows is required`),this.edgeCapacity=p.sourceFeatureRows.length,this.nodeCapacity<1)throw Error(`${a} output.nodes.positions must be non-empty`);if(this.edgeCapacity<1)throw Error(`${a} output.pieces.sourceFeatureRows must be non-empty`);if(u.offsets.length!==this.nodeCapacity+1)throw Error(`${a} output.topology.offsets length must be output.nodes.positions.length + 1`);f(u.offsets,[`uint32`],`${a} output.topology.offsets`),f(u.neighbors,[`uint32`],`${a} output.topology.neighbors`),f(u.weights,[`float32`],`${a} output.topology.weights`);for(let[e,t]of[[`topology.neighbors`,u.neighbors],[`topology.weights`,u.weights],[`topology.edgeIds`,u.edgeIds]])if(t&&t.length!==this.edgeCapacity*2)throw Error(`${a} output.${e} length must be twice the edge capacity`);f(l.fromNodes,[`uint32`],`${a} output.edges.fromNodes`),f(l.toNodes,[`uint32`],`${a} output.edges.toNodes`),f(l.lengths,[`float32`],`${a} output.edges.lengths`);for(let[e,t]of[[`output.edges.fromNodes`,l.fromNodes],[`output.edges.toNodes`,l.toNodes],[`output.edges.lengths`,l.lengths]])if(t.length!==this.edgeCapacity)throw Error(`${a} ${e} length must equal output.pieces.sourceFeatureRows.length`);this.splitCandidateOverflow=p.status.candidateOverflow??(r.output.status?.overflow?i(p.status.count.buffer.graph,`${a}-split-candidate-overflow`,`uint32`,1):void 0),this.lineSplit=new m({id:`${a}-split`,lines:r.lines,intersectionCapacity:r.intersectionCapacity,spatialSort:r.spatialSort,leafCapacity:r.leafCapacity,output:{pieces:{...p,status:{...p.status,candidateOverflow:this.splitCandidateOverflow}},status:r.output.status?.uncertainCount?{uncertainCount:r.output.status.uncertainCount}:void 0}})}getCommandNodes(e){let{id:n,props:r,nodeCapacity:a,edgeCapacity:f}=this,{tolerance:p,output:m}=r,{pieces:g,nodes:_,edges:y,topology:b}=m;d(n,`intersectionCapacity`,r.intersectionCapacity,1,C(e.device)),h(n,e.device,r.lines.positions.length,Math.max(r.lines.lineOffsets.length-1,0),r.intersectionCapacity),t(n,e,[r.lines.positions,r.lines.lineOffsets,g.geometry.positions,g.geometry.lineOffsets,g.sourceFeatureIds,g.sourcePartRows,g.sourceFeatureRows,g.status.count,g.status.requiredCount,g.status.overflow,this.splitCandidateOverflow,g.status.vertexCount,g.status.requiredVertexCount,g.vertexSourceEdges,m.status?.uncertainCount,p,_.positions,_.status.count,_.status.requiredCount,y.fromNodes,y.toNodes,y.lengths,b.offsets,b.neighbors,b.weights,b.edgeIds,r.output.status?.overflow]),t(n,e,[],{endpointPoints:f*2*8,nodeScratch:a*4,csrCounts:(a+1)*4});let x=[],T=f*2,E=(t,r,a)=>i(e,`${n}-${t}`,r,a),D=g.status.overflow;x.push(...this.lineSplit.getCommandNodes(e));let O=E(`keys-x`,`uint32`,T),k=E(`keys-y`,`uint32`,T),A=E(`endpoint-points`,`float32x2`,T),j=E(`endpoint-indices`,`uint32`,T),M=E(`snap-origin`,`uint32`,2),N=E(`snap-overflow`,`uint32`,1),P=v({counters:[{target:`snapOrigin`,word:0,operation:`min`},{target:`snapOrigin`,word:1,operation:`min`}],rowCount:`ENDPOINT_COUNT`,rowSource:`let edge = index / 2u;
  endpointIndices[endpointIndicesOffset + index] = index;
  var point = vec2f(0.0);
  if (edge < pieceCount[pieceCountOffset]) {
    var vertex = pieceOffsets[pieceOffsetsOffset + edge];
    if ((index & 1u) == 1u) { vertex = pieceOffsets[pieceOffsetsOffset + edge + 1u] - 1u; }
    point = vec2f(piecePositions[piecePositionsOffset + vertex * 2u], piecePositions[piecePositionsOffset + vertex * 2u + 1u]);
    if (isFiniteValue(point.x) && isFiniteValue(point.y)) {
      minCounter(0u, getOrderedKey(point.x));
      minCounter(1u, getOrderedKey(point.y));
    }
  }
  endpointPoints[endpointPointsOffset + index * 2u] = point.x;
  endpointPoints[endpointPointsOffset + index * 2u + 1u] = point.y;`});x.push(l(e,{id:`${n}-clear-snap-origin`,operation:S,view:M,type:`u32`,value:`0xffffffffu`}),l(e,{id:`${n}-clear-snap-overflow`,operation:S,view:N,type:`u32`,value:`0u`}),c(e,{id:`${n}-endpoints`,operation:S,variant:`endpoints`,bindings:[{name:`pieceCount`,view:g.status.count,type:`u32`,access:`read`},{name:`pieceOffsets`,view:g.geometry.lineOffsets,type:`u32`,access:`read`},{name:`piecePositions`,view:g.geometry.positions,type:`f32`,access:`read`},{name:`endpointPoints`,view:A,type:`f32`,access:`read_write`},{name:`endpointIndices`,view:j,type:`u32`,access:`read_write`},{name:`snapOrigin`,view:M,type:`atomic<u32>`,access:`read_write`}],invocationCount:T,workgroupSize:256,guardIndex:!1,declarations:`${w}
const ENDPOINT_COUNT: u32 = ${T}u;
${P.declarations}`,body:P.body}),c(e,{id:`${n}-endpoint-keys`,operation:S,variant:`endpoint-keys`,bindings:[{name:`pieceCount`,view:g.status.count,type:`u32`,access:`read`},{name:`endpointPoints`,view:A,type:`f32`,access:`read`},{name:`tolerance`,view:p,type:`f32`,access:`read`},{name:`snapOrigin`,view:M,type:`u32`,access:`read`},{name:`snapOverflow`,view:N,type:`atomic<u32>`,access:`read_write`},{name:`keysX`,view:O,type:`u32`,access:`read_write`},{name:`keysY`,view:k,type:`u32`,access:`read_write`}],invocationCount:T,declarations:`${w}
// Integer tolerance cell of value counted from origin, or the bit pattern for tolerance 0
// (only bit-identical end points merge). Sets isOverflow past 2^24 cells, where the f32 quotient
// no longer resolves unit cells.
fn snapKey(value: f32, origin: f32, size: f32, isOverflow: ptr<function, bool>) -> u32 {
  if (!isFiniteValue(value)) {
    return 0xfffffffeu;
  }
  if (size > 0.0) {
    let cell = floor(max(value - origin, 0.0) / size);
    if (!(cell < 16777216.0)) {
      *isOverflow = true;
      return 16777215u;
    }
    return u32(cell);
  }
  return min(bitcast<u32>(select(value, 0.0, value == 0.0)), 0xfffffffeu);
}`,body:`var keyX = 0xffffffffu;
  var keyY = 0xffffffffu;
  if (index / 2u < pieceCount[pieceCountOffset]) {
    let point = vec2f(endpointPoints[endpointPointsOffset + index * 2u], endpointPoints[endpointPointsOffset + index * 2u + 1u]);
    let origin = vec2f(
      getOrderedValue(snapOrigin[snapOriginOffset]),
      getOrderedValue(snapOrigin[snapOriginOffset + 1u])
    );
    let size = tolerance[toleranceOffset];
    var isOverflow = false;
    keyX = snapKey(point.x, origin.x, size, &isOverflow);
    keyY = snapKey(point.y, origin.y, size, &isOverflow);
    if (isOverflow) {
      atomicStore(&snapOverflow[snapOverflowOffset], 1u);
    }
  }
  keysX[keysXOffset + index] = keyX;
  keysY[keysYOffset + index] = keyY;`}));let F=s(e,{id:`${n}-sort`,operation:S,indices:j,indicesAreIdentity:!0,keys:[{view:O},{view:k}]});x.push(...F.nodes);let I=F.sortedIndices,L=E(`head-flags`,`uint32`,T),R=E(`head-ranks`,`uint32`,T),z=E(`endpoint-nodes`,`uint32`,T);x.push(c(e,{id:`${n}-head-flags`,operation:S,variant:`head-flags`,bindings:[{name:`order`,view:I,type:`u32`,access:`read`},{name:`keysX`,view:O,type:`u32`,access:`read`},{name:`keysY`,view:k,type:`u32`,access:`read`},{name:`headFlags`,view:L,type:`u32`,access:`read_write`}],invocationCount:T,body:`let current = order[orderOffset + index];
  var flag = select(0u, 1u, keysX[keysXOffset + current] != 0xffffffffu);
  if (flag == 1u && index > 0u) {
    let previous = order[orderOffset + index - 1u];
    if (keysX[keysXOffset + previous] == keysX[keysXOffset + current] &&
        keysY[keysYOffset + previous] == keysY[keysYOffset + current]) { flag = 0u; }
  }
  headFlags[headFlagsOffset + index] = flag;`}),...new o({id:`${n}-head-scan`,input:L,output:R,mode:`exclusive`}).getCommandNodes(e),c(e,{id:`${n}-assign-nodes`,operation:S,variant:`assign-nodes`,bindings:[{name:`order`,view:I,type:`u32`,access:`read`},{name:`keysX`,view:O,type:`u32`,access:`read`},{name:`headFlags`,view:L,type:`u32`,access:`read`},{name:`headRanks`,view:R,type:`u32`,access:`read`},{name:`endpointPoints`,view:A,type:`f32`,access:`read`},{name:`endpointNodes`,view:z,type:`u32`,access:`read_write`},{name:`nodePositions`,view:_.positions,type:`f32`,access:`read_write`}],invocationCount:T,declarations:`const NODE_CAPACITY: u32 = ${a}u;`,body:`let endpoint = order[orderOffset + index];
  if (keysX[keysXOffset + endpoint] == 0xffffffffu) {
    endpointNodes[endpointNodesOffset + endpoint] = 0xffffffffu;
    return;
  }
  let group = headRanks[headRanksOffset + index] + headFlags[headFlagsOffset + index] - 1u;
  endpointNodes[endpointNodesOffset + endpoint] = group;
  if (headFlags[headFlagsOffset + index] == 1u && group < NODE_CAPACITY) {
    nodePositions[nodePositionsOffset + group * 2u] = endpointPoints[endpointPointsOffset + endpoint * 2u];
    nodePositions[nodePositionsOffset + group * 2u + 1u] = endpointPoints[endpointPointsOffset + endpoint * 2u + 1u];
  }`})),x.push(c(e,{id:`${n}-edges`,operation:S,variant:`edges`,bindings:[{name:`pieceCount`,view:g.status.count,type:`u32`,access:`read`},{name:`pieceOffsets`,view:g.geometry.lineOffsets,type:`u32`,access:`read`},{name:`piecePositions`,view:g.geometry.positions,type:`f32`,access:`read`},{name:`endpointNodes`,view:z,type:`u32`,access:`read`},{name:`fromNodes`,view:y.fromNodes,type:`u32`,access:`read_write`},{name:`toNodes`,view:y.toNodes,type:`u32`,access:`read_write`},{name:`lengths`,view:y.lengths,type:`f32`,access:`read_write`}],invocationCount:f,body:`var length = 0.0;
  var fromNode = 0xffffffffu;
  var toNode = 0xffffffffu;
  if (index < pieceCount[pieceCountOffset]) {
    fromNode = endpointNodes[endpointNodesOffset + index * 2u];
    toNode = endpointNodes[endpointNodesOffset + index * 2u + 1u];
    let first = pieceOffsets[pieceOffsetsOffset + index];
    let last = pieceOffsets[pieceOffsetsOffset + index + 1u];
    for (var vertex = first + 1u; vertex < last; vertex++) {
      let a = vec2f(piecePositions[piecePositionsOffset + (vertex - 1u) * 2u], piecePositions[piecePositionsOffset + (vertex - 1u) * 2u + 1u]);
      let b = vec2f(piecePositions[piecePositionsOffset + vertex * 2u], piecePositions[piecePositionsOffset + vertex * 2u + 1u]);
      length = length + distance(a, b);
    }
  }
  fromNodes[fromNodesOffset + index] = fromNode;
  toNodes[toNodesOffset + index] = toNode;
  lengths[lengthsOffset + index] = length;`}));let B=E(`csr-flags`,`uint32`,T),V=E(`csr-positions`,`uint32`,T),H=E(`sorted-starts`,`uint32`,T),U=E(`sorted-entries`,`uint32`,T);x.push(c(e,{id:`${n}-csr-flags`,operation:S,variant:`csr-flags`,bindings:[{name:`order`,view:I,type:`u32`,access:`read`},{name:`fromNodes`,view:y.fromNodes,type:`u32`,access:`read`},{name:`toNodes`,view:y.toNodes,type:`u32`,access:`read`},{name:`csrFlags`,view:B,type:`u32`,access:`read_write`}],invocationCount:T,declarations:`const NODE_CAPACITY: u32 = ${a}u;`,body:`let endpoint = order[orderOffset + index];
  let edge = endpoint / 2u;
  let fromNode = fromNodes[fromNodesOffset + edge];
  let toNode = toNodes[toNodesOffset + edge];
  let isValid = fromNode < NODE_CAPACITY && toNode < NODE_CAPACITY &&
    !(fromNode == toNode && (endpoint & 1u) == 1u);
  csrFlags[csrFlagsOffset + index] = select(0u, 1u, isValid);`}),...new o({id:`${n}-csr-scan`,input:B,output:V,mode:`exclusive`}).getCommandNodes(e),c(e,{id:`${n}-csr-compact`,operation:S,variant:`csr-compact`,bindings:[{name:`order`,view:I,type:`u32`,access:`read`},{name:`fromNodes`,view:y.fromNodes,type:`u32`,access:`read`},{name:`toNodes`,view:y.toNodes,type:`u32`,access:`read`},{name:`csrFlags`,view:B,type:`u32`,access:`read`},{name:`csrPositions`,view:V,type:`u32`,access:`read`},{name:`sortedStarts`,view:H,type:`u32`,access:`read_write`},{name:`sortedEntries`,view:U,type:`u32`,access:`read_write`}],invocationCount:T,declarations:`const NODE_CAPACITY: u32 = ${a}u;
const LAST: u32 = ${T-1}u;`,body:`let total = csrPositions[csrPositionsOffset + LAST] + csrFlags[csrFlagsOffset + LAST];
  if (csrFlags[csrFlagsOffset + index] != 0u) {
    let endpoint = order[orderOffset + index];
    let edge = endpoint / 2u;
    let position = csrPositions[csrPositionsOffset + index];
    sortedStarts[sortedStartsOffset + position] =
      select(fromNodes[fromNodesOffset + edge], toNodes[toNodesOffset + edge], (endpoint & 1u) == 1u);
    sortedEntries[sortedEntriesOffset + position] = endpoint;
  }
  if (index >= total) {
    sortedStarts[sortedStartsOffset + index] = NODE_CAPACITY;
    sortedEntries[sortedEntriesOffset + index] = 0xffffffffu;
  }`}),u(e,{id:`${n}-csr-offsets`,operation:S,variant:`csr-offsets`,segmentCount:a,sortedKeys:H,segmentOffsets:b.offsets}));let W=[{name:`sortedStarts`,view:H,type:`u32`,access:`read`},{name:`sortedEntries`,view:U,type:`u32`,access:`read`},{name:`fromNodes`,view:y.fromNodes,type:`u32`,access:`read`},{name:`toNodes`,view:y.toNodes,type:`u32`,access:`read`},{name:`lengths`,view:y.lengths,type:`f32`,access:`read`},{name:`neighbors`,view:b.neighbors,type:`u32`,access:`read_write`},{name:`weights`,view:b.weights,type:`f32`,access:`read_write`}];b.edgeIds&&W.push({name:`edgeIds`,view:b.edgeIds,type:`u32`,access:`read_write`}),x.push(c(e,{id:`${n}-csr-entries`,operation:S,variant:`csr-entries`,bindings:W,invocationCount:T,declarations:`const NODE_CAPACITY: u32 = ${a}u;`,body:`var neighbor = 0xffffffffu;
  var weight = bitcast<f32>(0x7fc00000u | (index & 0u));
  var edgeId = 0xffffffffu;
  if (sortedStarts[sortedStartsOffset + index] < NODE_CAPACITY) {
    let entry = sortedEntries[sortedEntriesOffset + index];
    let edge = entry / 2u;
    neighbor = select(toNodes[toNodesOffset + edge], fromNodes[fromNodesOffset + edge], (entry & 1u) == 1u);
    weight = lengths[lengthsOffset + edge];
    edgeId = edge;
  }
  neighbors[neighborsOffset + index] = neighbor;
  weights[weightsOffset + index] = weight;
  ${b.edgeIds?`edgeIds[edgeIdsOffset + index] = edgeId;`:``}`}));let G=[{name:`headFlags`,view:L,type:`u32`,access:`read`},{name:`headRanks`,view:R,type:`u32`,access:`read`},{name:`splitOverflow`,view:D,type:`u32`,access:`read`},{name:`snapOverflow`,view:N,type:`u32`,access:`read`},{name:`nodeCount`,view:_.status.count,type:`u32`,access:`read_write`}];return _.status.requiredCount&&G.push({name:`requiredCount`,view:_.status.requiredCount,type:`u32`,access:`read_write`}),r.output.status?.overflow&&(G.push({name:`splitCandidateOverflow`,view:this.splitCandidateOverflow,type:`u32`,access:`read`}),G.push({name:`overflow`,view:r.output.status.overflow,type:`u32`,access:`read_write`})),x.push(c(e,{id:`${n}-scalars`,operation:S,variant:`scalars`,bindings:G,invocationCount:1,declarations:`const NODE_CAPACITY: u32 = ${a}u;
const LAST: u32 = ${T-1}u;`,body:`let total = headRanks[headRanksOffset + LAST] + headFlags[headFlagsOffset + LAST];
  nodeCount[nodeCountOffset] = min(total, NODE_CAPACITY);
  ${_.status.requiredCount?`requiredCount[requiredCountOffset] = total;`:``}
  ${r.output.status?.overflow?`overflow[overflowOffset] = select(0u, 1u, total > NODE_CAPACITY || splitOverflow[splitOverflowOffset] != 0u || splitCandidateOverflow[splitCandidateOverflowOffset] != 0u || snapOverflow[snapOverflowOffset] != 0u);`:``}`})),x}};function E(e){let t=a(e,[`id`,`spatialContext`,`lines`,`intersectionCapacity`,`tolerance`,`spatialSort`,`leafCapacity`,`output`]),n=a(t.output,[`pieces`,`nodes`,`edges`,`topology`,`status`]),i=a(n.pieces,[`geometry`,`sourceFeatureIds`,`sourcePartRows`,`sourceFeatureRows`,`vertexSourceEdges`,`status`]),o=a(n.nodes,[`positions`,`status`]);return Object.freeze({...t,spatialContext:t.spatialContext&&r(t.spatialContext),lines:b(t.id??`network-noding`,t.lines),output:Object.freeze({...n,pieces:Object.freeze({...i,geometry:a(i.geometry,[`kind`,`positions`,`lineOffsets`,`featureOffsets`,`sourceIds`]),status:a(i.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`vertexCount`,`requiredVertexCount`,`complete`,`unresolvedCount`,`approximation`,`converged`,`invalidCount`,`iterationCount`,`iterationLimitReached`,`requiredRingCount`,`ringCount`,`uncertainCount`])}),nodes:Object.freeze({...o,status:a(o.status,[`count`,`requiredCount`])}),edges:a(n.edges,[`fromNodes`,`toNodes`,`lengths`]),topology:a(n.topology,[`offsets`,`neighbors`,`weights`,`edgeIds`]),status:n.status&&a(n.status,[`uncertainCount`,`overflow`])})})}export{T as t};