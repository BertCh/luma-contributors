import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,r as n}from"./fixed-point-accumulator-UHrsJ1AF.js";import{a as r,t as i}from"./wgsl-common-BKrfDSni.js";import{r as a,s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as c,f as l,h as u,n as d}from"./construction-snapshot-DoJVhTks.js";import{t as ee}from"./gpu-scan-DYqXBYCv.js";import{t as te}from"./gpu-uint32-gather-BYA6opaB.js";import{i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as p}from"./sorted-segment-sums-CXGMYNg_.js";import{t as ne}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{A as m,C as h,D as g,F as _,O as v,_ as y,f as b,j as x,w as S,y as C}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as w,t as T}from"./network-topology-D81-sX4w.js";import{t as E}from"./network-workgroup-counters-BG1Cyc9s.js";function D(e){let t=BigInt(0x3782dac000000000),a=e?`const SATURATION_LOW: u32 = ${t&4294967295n}u;
const SATURATION_HIGH: u32 = ${t>>32n}u;
fn quantize(value: f32, unitExponent: i32) -> vec2<u32> {
  let wide = quantizeFixedPoint(abs(value), unitExponent);
  var magnitude = wide.xy;
  let isInfinite = (bitcast<u32>(value) & 0x7fffffffu) == 0x7f800000u;
  if (isInfinite || wide.z != 0u || wide.y > SATURATION_HIGH ||
      (wide.y == SATURATION_HIGH && wide.x > SATURATION_LOW)) {
    magnitude = vec2<u32>(SATURATION_LOW, SATURATION_HIGH);
  }
  if (value < 0.0) {
    let low = ~magnitude.x + 1u;
    magnitude = vec2<u32>(low, ~magnitude.y + select(0u, 1u, low == 0u));
  }
  return magnitude;
}`:`fn quantize(value: f32, unitExponent: i32) -> vec2<u32> {
  return quantizeFixedPoint(value, unitExponent).xy;
}`;return`${n}
fn getSumUnitExponent(maximumExponentBits: u32, headroomBits: u32) -> i32 {
  return getFixedPointUnitExponent(maximumExponentBits, headroomBits) + 32;
}
${a}
fn dequantize(low: u32, high: u32, unitExponent: i32) -> f32 {
  let signWord = select(0u, 0xffffffffu, (high & 0x80000000u) != 0u);
  return getFixedPointFloat(vec3<u32>(low, high, signWord), unitExponent);
}
${r}${i}`}function O(e,t,n){return`{
    let addendOld = atomicAdd(&${e}[${t}], ${n}.x);
    let addendCarry = select(0u, 1u, addendOld + ${n}.x < addendOld);
    atomicAdd(&${e}[${t} + 1u], ${n}.y + addendCarry);
  }`}function re(e,t){let{id:n,output:r,groupCapacity:i,groupAccumulatorStride:s,summaryLength:c,groupAcc:l,intraAcc:u,stats:d,segmentTotal:ee,overflowFlag:te,usesDataUnit:f,needsWeightScale:p,positionUnitExponent:ne,valueUnitExponent:m,weightUnitExponent:h}=t,g=[],_=`GPUNetworkCoarsening`,v=[{name:`groupCounts`,view:r.groupNodeCount,type:`u32`,access:`read`},{name:`groupAcc`,view:l,type:`u32`,access:`read`}],y=[];if(r.groupCentroid&&(v.push({name:`centroidOut`,view:r.groupCentroid,type:`f32`,access:`read_write`}),y.push(`let positionUnitExponent = ${ne};
  centroidOut[centroidOutOffset + 2u * index] = select(0.0, dequantize(groupAcc[groupAccOffset + base], groupAcc[groupAccOffset + base + 1u], positionUnitExponent) / f32(count), count > 0u);
  centroidOut[centroidOutOffset + 2u * index + 1u] = select(0.0, dequantize(groupAcc[groupAccOffset + base + 2u], groupAcc[groupAccOffset + base + 3u], positionUnitExponent) / f32(count), count > 0u);`)),r.groupBounds&&(v.push({name:`boundsOut`,view:r.groupBounds,type:`f32`,access:`read_write`}),y.push(`boundsOut[boundsOutOffset + 4u * index] = select(0.0, decodeOrderedKey(groupAcc[groupAccOffset + base + 6u]), count > 0u);
  boundsOut[boundsOutOffset + 4u * index + 1u] = select(0.0, decodeOrderedKey(groupAcc[groupAccOffset + base + 7u]), count > 0u);
  boundsOut[boundsOutOffset + 4u * index + 2u] = select(0.0, decodeOrderedKey(groupAcc[groupAccOffset + base + 8u]), count > 0u);
  boundsOut[boundsOutOffset + 4u * index + 3u] = select(0.0, decodeOrderedKey(groupAcc[groupAccOffset + base + 9u]), count > 0u);`)),r.groupValueSum&&(v.push({name:`valueOut`,view:r.groupValueSum,type:`f32`,access:`read_write`}),y.push(`valueOut[valueOutOffset + index] = dequantize(groupAcc[groupAccOffset + base + 4u], groupAcc[groupAccOffset + base + 5u], ${m});`)),f&&(r.groupCentroid||r.groupValueSum)&&v.push({name:`stats`,view:d,type:`u32`,access:`read`}),u){let t=[{name:`intraAcc`,view:u,type:`u32`,access:`read`}],a=[];r.groupIntraEdgeCount&&(t.push({name:`intraCountOut`,view:r.groupIntraEdgeCount,type:`u32`,access:`read_write`}),a.push(`intraCountOut[intraCountOutOffset + index] = intraAcc[intraAccOffset + 3u * index];`)),r.groupIntraWeight&&(t.push({name:`intraWeightOut`,view:r.groupIntraWeight,type:`f32`,access:`read_write`}),p&&t.push({name:`stats`,view:d,type:`u32`,access:`read`}),a.push(`intraWeightOut[intraWeightOutOffset + index] = dequantize(intraAcc[intraAccOffset + 3u * index + 1u], intraAcc[intraAccOffset + 3u * index + 2u], ${h});`)),g.push(o(e,{id:`${n}-intra-groups`,operation:_,variant:`intra-groups`,bindings:t,invocationCount:i,declarations:D(!f),body:a.join(`
  `)}))}return y.length>0&&g.push(o(e,{id:`${n}-groups`,operation:_,variant:`groups`,bindings:v,invocationCount:i,declarations:D(!f),body:`let base = index * ${s}u;
  let count = groupCounts[groupCountsOffset + index];
  ${y.join(`
  `)}`})),g.push(a(e,{id:`${n}-publish`,operation:_,requiredCount:ee,output:r.edges,candidateOverflowSources:r.edges.status.candidateOverflow?[te]:[]})),r.summary&&g.push(o(e,{id:`${n}-summary`,operation:_,variant:`summary`,bindings:[{name:`stats`,view:d,type:`u32`,access:`read`},{name:`summary`,view:r.summary,type:`u32`,access:`read_write`}],invocationCount:c,body:`summary[summaryOffset + index] = stats[statsOffset + index];`})),g}function ie(e){let t=d(e,[`id`,`topology`,`directed`,`nodeMask`,`edgeMask`,`labels`,`labelsComplete`,`nodeValues`,`groupCapacity`,`fixedPointScale`,`output`]),n=d(t.output,[`groupNodeCount`,`groupIntraEdgeCount`,`groupIntraWeight`,`groupCentroid`,`groupBounds`,`groupValueSum`,`edges`,`edgeTargetGroups`,`edgeCounts`,`edgeWeights`,`summary`,`labelsComplete`]),r=d(n.edges,[`ids`,`status`]);return Object.freeze({...t,topology:d(t.topology,[`offsets`,`neighbors`,`weights`,`nodePositions`]),output:Object.freeze({...n,edges:Object.freeze({...r,status:d(r.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`])})})})}var k=429496729;function ae(e){return Math.min(P,b(e,8),Math.floor(e.limits.maxBufferSize/8))}var A={liveNodeCount:0,overflowedNodeCount:1,countedEdgeCount:2,droppedEdgeCount:3,intraEdgeCount:4,interEdgeCount:5,groupCount:6,superedgeCount:7},j=4294967295,M=4294967294,N=4294967295,P=2147483647,F=`GPUNetworkCoarsening`,I=10,L=16,R=A,z={positions:8,values:9,weights:10},oe=11,se=127,B=class{id;props;nodeCount;groupCapacity;edgeCapacity;partitionProvenance;constructor(t){let n=ie(t);this.partitionProvenance=Object.freeze({labelsComplete:n.output.labelsComplete??n.labelsComplete}),this.id=n.id??`network-coarsening`,this.props=n;let{id:r}=this,{output:i}=n,a=w(r,n.topology);x(n.labels,[`uint32`],`${r} labels`);for(let[e,t]of[[`labelsComplete`,n.labelsComplete],[`output.labelsComplete`,i.labelsComplete]])t&&(x(t,[`uint32`],`${r} ${e}`),y(r,`${e}.length`,t.length,1,1));y(r,`topology.neighbors.length`,a.edgeCount,0,j),this.nodeCount=a.nodeCount;let{nodeCount:o}=this;if(y(r,`topology node count`,o,1,M),a.edgeCount<1)throw Error(`${r} topology.neighbors must contain at least one slot`);this.groupCapacity=n.groupCapacity;let s=this.groupCapacity;y(r,`groupCapacity`,s,1,k),n.fixedPointScale!==void 0&&m(r,`fixedPointScale`,n.fixedPointScale,1,2**24);let c=[[`nodeMask`,n.nodeMask,o,[`uint32`]],[`labels`,n.labels,o,[`uint32`]],[`nodeValues`,n.nodeValues,o,[`float32`]],[`edgeMask`,n.edgeMask,n.topology.neighbors.length,[`uint32`]],[`output.groupNodeCount`,i.groupNodeCount,s,[`uint32`]],[`output.groupIntraEdgeCount`,i.groupIntraEdgeCount,s,[`uint32`]],[`output.groupIntraWeight`,i.groupIntraWeight,s,[`float32`]],[`output.groupCentroid`,i.groupCentroid,s,[`float32x2`]],[`output.groupBounds`,i.groupBounds,s,[`float32x4`]],[`output.groupValueSum`,i.groupValueSum,s,[`float32`]]];for(let[e,t,n,i]of c)if(t&&(x(t,i,`${r} ${e}`),t.length!==n))throw Error(`${r} ${e} must contain exactly ${n} rows`);if((i.groupCentroid||i.groupBounds)&&!n.topology.nodePositions)throw Error(`${r} output.groupCentroid and output.groupBounds require topology.nodePositions`);if(i.groupValueSum&&!n.nodeValues)throw Error(`${r} output.groupValueSum requires nodeValues`);if(C(r,i.edges),this.edgeCapacity=i.edges.ids.length,this.edgeCapacity<1)throw Error(`${r} output.edges.ids must contain at least one row`);y(r,`output.edges.ids rows`,this.edgeCapacity,1,N);for(let[e,t,n]of[[`output.edgeTargetGroups`,i.edgeTargetGroups,[`uint32`]],[`output.edgeCounts`,i.edgeCounts,[`uint32`]],[`output.edgeWeights`,i.edgeWeights,[`float32`]]])if(t&&(x(t,n,`${r} ${e}`),t.length!==this.edgeCapacity))throw Error(`${r} ${e} must match output.edges.ids length`);if(n.output.summary&&(x(n.output.summary,[`uint32`],`${r} output.summary`),n.output.summary.length!==8))throw Error(`${r} output.summary must contain exactly 8 rows`);S(r,this.getOutputs(),this.getInputs());let u=this.getOutputs().filter(e=>!!e);for(let[t,n]of u.entries())for(let i of u.slice(t+1))e(r,n.buffer===i.buffer||!n.buffer.defaultBuffer||!i.buffer.defaultBuffer||_(n.buffer.defaultBuffer)!==_(i.buffer.defaultBuffer),`outputs sharing physical storage must use one graph buffer handle`),e(r,!l(n,i),`output writable byte ranges must not overlap`);let d=[[i.edges.ids,i.edgeTargetGroups,i.edgeCounts],[i.groupNodeCount,i.groupCentroid,i.groupBounds,i.groupValueSum],[i.groupIntraEdgeCount,i.groupIntraWeight],[i.edges.status.count,i.edges.status.overflow,i.edges.status.requiredCount,i.edges.status.candidateOverflow]];for(let e of d)f(r,Object.fromEntries(e.map((e,t)=>[`output[${t}]`,e])),{strictAlignedBindings:!0})}getInputs(){let{props:e}=this;return[...T(e.topology),e.nodeMask,e.edgeMask,e.labels,e.labelsComplete,e.nodeValues]}getOutputs(){let{output:e}=this.props;return[e.groupNodeCount,e.groupIntraEdgeCount,e.groupIntraWeight,e.groupCentroid,e.groupBounds,e.groupValueSum,e.edges.ids,e.edges.status.count,e.edges.status.overflow,e.edges.status.candidateOverflow,e.edges.status.requiredCount,e.edgeTargetGroups,e.edgeCounts,e.edgeWeights,e.summary,e.labelsComplete]}getCommandNodes(e){let{id:r,props:i,nodeCount:a,groupCapacity:l,edgeCapacity:d}=this;g(r,e,[...this.getInputs(),...this.getOutputs()]),i.output.edgeWeights&&v(r,`output.edges.ids rows with output.edgeWeights`,d,ae(e.device));let f=i.topology.neighbors.length;for(let t of[...this.getInputs(),...this.getOutputs()])t&&(v(r,`packed view buffer byteLength`,t.buffer.byteLength,e.device.limits.maxBufferSize),h(e.device,r,`packed view`,u(t).size,`reduce the packed view length`));for(let[t,n]of[[`row scratch`,Math.max(a,f,1)*4],[`group accumulator`,l*I*4],[`intra accumulator`,i.output.groupIntraEdgeCount||i.output.groupIntraWeight?l*3*4:0],[`edge weight accumulator`,i.output.edgeWeights?d*8:0],[`statistics`,44]])v(r,`${t} byteLength`,n,e.device.limits.maxBufferSize),h(e.device,r,t,n,`reduce groupCapacity, topology size or output capacity`);let m=!!i.directed,_=i.fixedPointScale===void 0,y=_?0:-Math.log2(i.fixedPointScale),b=_&&!!i.topology.weights,x=(e,n,r)=>_?`getSumUnitExponent(${e===void 0?`${se}u`:r===`atomic`?`atomicLoad(&stats[statsOffset + ${e}u])`:`stats[statsOffset + ${e}u]`}, ${t(n)}u)`:`${y}`,S=e=>x(i.topology.weights?z.weights:void 0,i.topology.neighbors.length,e),C=l,w=!!i.topology.nodePositions,T=!!i.nodeValues,ie=!!(i.output.groupIntraEdgeCount||i.output.groupIntraWeight),k=!!i.output.groupIntraWeight,A=[],j=(t,n)=>c(e,`${r}-${t}`,`uint32`,n),M=j(`effective-labels`,a),N=j(`group-acc`,l*I),P=ie?j(`intra-acc`,l*3):void 0,B=j(`stats`,oe),V=j(`sort-keys`,f),ce=j(`sort-indices`,f),H=j(`target-keys`,f),U=j(`segment-flags`,f),W=j(`segment-scan`,f),le=j(`segment-total`,1),ue=j(`overflow-flag`,1),G=i.output.edgeWeights?j(`segment-weight-acc`,d*2):void 0,K=(t,n,i=`u32`,a=`0u`)=>{n&&A.push(s(e,{id:`${r}-${t}`,operation:F,view:n,type:i,value:a}))};if(K(`zero-stats`,B),K(`zero-group-counts`,i.output.groupNodeCount),K(`zero-intra`,P),K(`zero-edge-ids`,i.output.edges.ids),K(`zero-edge-targets`,i.output.edgeTargetGroups),K(`zero-edge-counts`,i.output.edgeCounts),K(`zero-edge-weight-acc`,G),K(`clear-sort-keys`,V,`u32`,`${C}u`),K(`clear-target-keys`,H,`u32`,`${C}u`),A.push(o(e,{id:`${r}-init-groups`,operation:F,variant:`init-groups`,bindings:[{name:`groupAcc`,view:N,type:`u32`,access:`read_write`}],invocationCount:l,body:`let base = index * ${I}u;
  for (var word = 0u; word < 6u; word++) {
    groupAcc[groupAccOffset + base + word] = 0u;
  }
  groupAcc[groupAccOffset + base + 6u] = 0xffffffffu;
  groupAcc[groupAccOffset + base + 7u] = 0xffffffffu;
  groupAcc[groupAccOffset + base + 8u] = 0u;
  groupAcc[groupAccOffset + base + 9u] = 0u;`})),_&&(w||T)){let t=[{name:`labels`,view:i.labels,type:`u32`,access:`read`}];i.nodeMask&&t.push({name:`vertexMask`,view:i.nodeMask,type:`u32`,access:`read`}),i.topology.nodePositions&&t.push({name:`positions`,view:i.topology.nodePositions,type:`f32`,access:`read`}),i.nodeValues&&t.push({name:`values`,view:i.nodeValues,type:`f32`,access:`read`}),t.push({name:`stats`,view:B,type:`atomic<u32>`,access:`read_write`});let s=E({counters:[{target:`stats`,word:z.positions,operation:`max`},{target:`stats`,word:z.values,operation:`max`}],rowCount:`NODE_COUNT`,rowSource:`${i.nodeMask?`if (vertexMask[vertexMaskOffset + index] == 0u) { return; }`:``}
  if (labels[labelsOffset + index] >= GROUP_CAPACITY) {
    return;
  }
  ${w?`maxCounter(0u, max(
    getFixedPointExponentBits(positions[positionsOffset + 2u * index]),
    getFixedPointExponentBits(positions[positionsOffset + 2u * index + 1u])));`:``}
  ${T?`maxCounter(1u, getFixedPointExponentBits(values[valuesOffset + index]));`:``}`});A.push(o(e,{id:`${r}-node-sum-scale`,operation:F,variant:`node-sum-scale`,bindings:t,invocationCount:a,workgroupSize:256,guardIndex:!1,declarations:`const NODE_COUNT: u32 = ${a}u;
const GROUP_CAPACITY: u32 = ${l}u;
${n}
${s.declarations}`,body:s.body}))}let q=[{name:`labels`,view:i.labels,type:`u32`,access:`read`}];i.nodeMask&&q.push({name:`vertexMask`,view:i.nodeMask,type:`u32`,access:`read`}),i.topology.nodePositions&&q.push({name:`positions`,view:i.topology.nodePositions,type:`f32`,access:`read`}),i.nodeValues&&q.push({name:`values`,view:i.nodeValues,type:`f32`,access:`read`}),q.push({name:`effectiveLabels`,view:M,type:`u32`,access:`read_write`},{name:`groupCounts`,view:i.output.groupNodeCount,type:`atomic<u32>`,access:`read_write`},{name:`groupAcc`,view:N,type:`atomic<u32>`,access:`read_write`},{name:`stats`,view:B,type:`atomic<u32>`,access:`read_write`});let de=E({counters:[{target:`stats`,word:R.liveNodeCount},{target:`stats`,word:R.overflowedNodeCount},{target:`stats`,word:R.groupCount}],rowCount:`NODE_COUNT`,rowSource:`${i.nodeMask?`if (vertexMask[vertexMaskOffset + index] == 0u) {`:`if (false) {`}
    effectiveLabels[effectiveLabelsOffset + index] = DEAD;
    return;
  }
  addCounter(0u, 1u);
  let label = labels[labelsOffset + index];
  if (label >= GROUP_CAPACITY) {
    effectiveLabels[effectiveLabelsOffset + index] = OVERFLOWED;
    addCounter(1u, 1u);
    return;
  }
  effectiveLabels[effectiveLabelsOffset + index] = label;
  let previous = atomicAdd(&groupCounts[groupCountsOffset + label], 1u);
  if (previous == 0u) {
    addCounter(2u, 1u);
  }
  let base = label * ${I}u;
  ${w?`let position = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let positionUnitExponent = ${x(z.positions,a,`atomic`)};
  let quantizedX = quantize(position.x, positionUnitExponent);
  let quantizedY = quantize(position.y, positionUnitExponent);
  ${O(`groupAcc`,`groupAccOffset + base`,`quantizedX`)}
  ${O(`groupAcc`,`groupAccOffset + base + 2u`,`quantizedY`)}
  atomicMin(&groupAcc[groupAccOffset + base + 6u], getOrderedKey(position.x));
  atomicMin(&groupAcc[groupAccOffset + base + 7u], getOrderedKey(position.y));
  atomicMax(&groupAcc[groupAccOffset + base + 8u], getOrderedKey(position.x));
  atomicMax(&groupAcc[groupAccOffset + base + 9u], getOrderedKey(position.y));`:``}
  ${T?`let quantizedValue = quantize(values[valuesOffset + index], ${x(z.values,a,`atomic`)});
  ${O(`groupAcc`,`groupAccOffset + base + 4u`,`quantizedValue`)}`:``}`});A.push(o(e,{id:`${r}-vertices`,operation:F,variant:`vertices`,bindings:q,invocationCount:a,workgroupSize:256,guardIndex:!1,declarations:`const NODE_COUNT: u32 = ${a}u;
const GROUP_CAPACITY: u32 = ${l}u;
const DEAD: u32 = 0xffffffffu;
const OVERFLOWED: u32 = 0xfffffffeu;
${D(!_)}
${de.declarations}`,body:de.body}));let fe=k||!!i.output.edgeWeights;if(b&&fe&&i.topology.weights){let t=[{name:`offsets`,view:i.topology.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:i.topology.neighbors,type:`u32`,access:`read`},{name:`effectiveLabels`,view:M,type:`u32`,access:`read`},{name:`weights`,view:i.topology.weights,type:`f32`,access:`read`}];i.edgeMask&&t.push({name:`edgeMask`,view:i.edgeMask,type:`u32`,access:`read`}),t.push({name:`stats`,view:B,type:`atomic<u32>`,access:`read_write`});let s=E({counters:[{target:`stats`,word:z.weights,operation:`max`}],rowCount:`NODE_COUNT`,rowSource:`let sourceLabel = effectiveLabels[effectiveLabelsOffset + index];
  if (sourceLabel >= GROUP_CAPACITY) {
    return;
  }
  let rowEnd = min(offsets[offsetsOffset + index + 1u], SLOT_COUNT);
  let rowBegin = min(offsets[offsetsOffset + index], rowEnd);
  var exponentBits = 0u;
  for (var slot = rowBegin; slot < rowEnd; slot++) {
    let targetVertex = neighbors[neighborsOffset + slot];
    if (targetVertex >= NODE_COUNT) {
      continue;
    }
    var live = effectiveLabels[effectiveLabelsOffset + targetVertex] < GROUP_CAPACITY;
    ${i.edgeMask?`if (live) { live = edgeMask[edgeMaskOffset + slot] != 0u; }`:``}
    ${m?``:`live = live && index <= targetVertex;`}
    if (live) {
      exponentBits = max(exponentBits, getFixedPointExponentBits(weights[weightsOffset + slot]));
    }
  }
  maxCounter(0u, exponentBits);`});A.push(o(e,{id:`${r}-weight-sum-scale`,operation:F,variant:`weight-sum-scale`,bindings:t,invocationCount:a,workgroupSize:256,guardIndex:!1,declarations:`const NODE_COUNT: u32 = ${a}u;
const SLOT_COUNT: u32 = ${f}u;
const GROUP_CAPACITY: u32 = ${l}u;
${n}
${s.declarations}`,body:s.body}))}let J=i.topology.neighbors;i.edgeMask&&(J=j(`classified-neighbors`,f),A.push(o(e,{id:`${r}-mask-neighbors`,operation:F,invocationCount:f,bindings:[{name:`neighbors`,view:i.topology.neighbors,type:`u32`,access:`read`},{name:`edgeMask`,view:i.edgeMask,type:`u32`,access:`read`},{name:`classifiedNeighbors`,view:J,type:`u32`,access:`read_write`}],body:`classifiedNeighbors[classifiedNeighborsOffset + index] = select(0xffffffffu, neighbors[neighborsOffset + index], edgeMask[edgeMaskOffset + index] != 0u);`})));let Y=[{name:`offsets`,view:i.topology.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:J,type:`u32`,access:`read`},{name:`effectiveLabels`,view:M,type:`u32`,access:`read`}];i.topology.weights&&k&&Y.push({name:`weights`,view:i.topology.weights,type:`f32`,access:`read`}),Y.push({name:`sortKeys`,view:V,type:`u32`,access:`read_write`}),Y.push({name:`targetKeys`,view:H,type:`u32`,access:`read_write`}),P&&Y.push({name:`intraAcc`,view:P,type:`atomic<u32>`,access:`read_write`}),Y.push({name:`stats`,view:B,type:`atomic<u32>`,access:`read_write`});let X=E({counters:[{target:`stats`,word:R.countedEdgeCount},{target:`stats`,word:R.droppedEdgeCount},{target:`stats`,word:R.intraEdgeCount},{target:`stats`,word:R.interEdgeCount}],rowCount:`NODE_COUNT`,rowSource:`let sourceLabel = effectiveLabels[effectiveLabelsOffset + index];
  let rowEnd = min(offsets[offsetsOffset + index + 1u], SLOT_COUNT);
  let rowBegin = min(offsets[offsetsOffset + index], rowEnd);
  var counted = 0u;
  var dropped = 0u;
  var intra = 0u;
  var inter = 0u;
  var intraWeightLow = 0u;
  var intraWeightHigh = 0u;
  ${k?`let weightUnitExponent = ${S(`atomic`)};`:``}
  for (var slot = rowBegin; slot < rowEnd; slot++) {
    var key = SENTINEL_KEY;
    var destinationKey = SENTINEL_KEY;
    let targetVertex = neighbors[neighborsOffset + slot];
    if (sourceLabel != DEAD && targetVertex < NODE_COUNT) {
      let targetLabel = effectiveLabels[effectiveLabelsOffset + targetVertex];
      var live = targetLabel != DEAD;
      ${m?``:`live = live && index <= targetVertex;`}
      if (live) {
        counted++;
        if (sourceLabel == OVERFLOWED || targetLabel == OVERFLOWED) {
          dropped++;
        } else if (sourceLabel == targetLabel) {
          intra++;
          ${k?`let quantizedWeight = quantize(${i.topology.weights?`weights[weightsOffset + slot]`:`1.0`}, weightUnitExponent);
          let previousLow = intraWeightLow;
          intraWeightLow += quantizedWeight.x;
          intraWeightHigh += quantizedWeight.y + select(0u, 1u, intraWeightLow < previousLow);`:``}
        } else {
          inter++;
          key = ${m?`sourceLabel`:`min(sourceLabel, targetLabel)`};
          destinationKey = ${m?`targetLabel`:`max(sourceLabel, targetLabel)`};
        }
      }
    }
    sortKeys[sortKeysOffset + slot] = key;
    targetKeys[targetKeysOffset + slot] = destinationKey;
  }
  ${P?`// Every intra-group slot of a row lands in the row's own group, so the row folds its intra
  // count and 64-bit fixed-point weight locally and issues one atomic set instead of one per slot
  // (integer addition is associative, so the sums are unchanged).
  if (intra > 0u) {
    let intraBase = sourceLabel * 3u;
    atomicAdd(&intraAcc[intraAccOffset + intraBase], intra);
    ${k?`let rowIntraWeight = vec2<u32>(intraWeightLow, intraWeightHigh);
    ${O(`intraAcc`,`intraAccOffset + intraBase + 1u`,`rowIntraWeight`)}`:``}
  }`:``}
  addCounter(0u, counted);
  addCounter(1u, dropped);
  addCounter(2u, intra);
  addCounter(3u, inter);`});A.push(o(e,{id:`${r}-slots`,operation:F,variant:`slots`,bindings:Y,invocationCount:a,workgroupSize:256,guardIndex:!1,declarations:`const NODE_COUNT: u32 = ${a}u;
const SLOT_COUNT: u32 = ${f}u;
const GROUP_CAPACITY: u32 = ${l}u;
const SENTINEL_KEY: u32 = ${C}u;
const DEAD: u32 = 0xffffffffu;
const OVERFLOWED: u32 = 0xfffffffeu;
${D(!_)}
${X.declarations}`,body:X.body})),A.push(o(e,{id:`${r}-iota`,operation:F,variant:`iota`,bindings:[{name:`sortIndices`,view:ce,type:`u32`,access:`read_write`}],invocationCount:f,body:`sortIndices[sortIndicesOffset + index] = index;`}));let Z=ne(e,{id:`${r}-sort`,operation:F,indices:ce,indicesAreIdentity:!0,packKeys:!1,keys:[{view:V,keyBits:p(l)},{view:H,keyBits:p(l)}]});A.push(...Z.nodes);let Q=Z.sortedPrimaryKeys,pe=Z.sortedIndices,$=j(`sorted-targets`,f);A.push(...new te({id:`${r}-target-gather`,source:H,indices:pe,output:$}).getCommandNodes(e)),A.push(o(e,{id:`${r}-flags`,operation:F,variant:`flags`,bindings:[{name:`sortedKeys`,view:Q,type:`u32`,access:`read`},{name:`sortedTargets`,view:$,type:`u32`,access:`read`},{name:`flags`,view:U,type:`u32`,access:`read_write`}],invocationCount:f,declarations:`const SENTINEL_KEY: u32 = ${C}u;`,body:`let key = sortedKeys[sortedKeysOffset + index];
  var isStart = key != SENTINEL_KEY;
  if (isStart && index > 0u) {
    isStart = sortedKeys[sortedKeysOffset + index - 1u] != key || sortedTargets[sortedTargetsOffset + index - 1u] != sortedTargets[sortedTargetsOffset + index];
  }
  flags[flagsOffset + index] = select(0u, 1u, isStart);`})),A.push(...new ee({id:`${r}-segment-scan`,input:U,output:W,mode:`exclusive`}).getCommandNodes(e)),A.push(o(e,{id:`${r}-segment-total`,operation:F,variant:`segment-total`,bindings:[{name:`segmentScan`,view:W,type:`u32`,access:`read`},{name:`flags`,view:U,type:`u32`,access:`read`},{name:`stats`,view:B,type:`u32`,access:`read_write`},{name:`totalOut`,view:le,type:`u32`,access:`read_write`},{name:`overflowOut`,view:ue,type:`u32`,access:`read_write`}],invocationCount:1,body:`let total = segmentScan[segmentScanOffset + ${f-1}u] + flags[flagsOffset + ${f-1}u];
  totalOut[totalOutOffset] = total;
  stats[statsOffset + ${R.superedgeCount}u] = total;
  let labelOverflow = stats[statsOffset + ${R.overflowedNodeCount}u] > 0u ||
    stats[statsOffset + ${R.droppedEdgeCount}u] > 0u;
  overflowOut[overflowOutOffset] = select(0u, 1u, labelOverflow);`}));let me=[{name:`sortedKeys`,view:Q,type:`u32`,access:`read`},{name:`sortedTargets`,view:$,type:`u32`,access:`read`},{name:`segmentScan`,view:W,type:`u32`,access:`read`},{name:`edgeIds`,view:i.output.edges.ids,type:`u32`,access:`read_write`},{name:`edgeTargets`,view:i.output.edgeTargetGroups,type:`u32`,access:`read_write`},{name:`edgeCounts`,view:i.output.edgeCounts,type:`atomic<u32>`,access:`read_write`}],he=(e,t,n,r)=>`let first = index * ${L}u;
  let last = first + min(${L}u, SLOT_COUNT - first);
  var runSegment = 0xffffffffu;
  var runCount = 0u;
  ${e}
  for (var position = first; position < last; position++) {
    let key = sortedKeys[sortedKeysOffset + position];
    if (key == SENTINEL_KEY) {
      break;
    }
    var isStart = true;
    if (position > 0u) {
      isStart = sortedKeys[sortedKeysOffset + position - 1u] != key || sortedTargets[sortedTargetsOffset + position - 1u] != sortedTargets[sortedTargetsOffset + position];
    }
    let segment = segmentScan[segmentScanOffset + position] + select(0u, 1u, isStart) - 1u;
    if (segment != runSegment) {
      if (runCount > 0u) {
        ${n}
      }
      runSegment = segment;
      runCount = 0u;
      ${t}
    }
    if (segment >= EDGE_CAPACITY) {
      continue;
    }
    runCount++;
    ${r}
  }
  if (runCount > 0u) {
    ${n}
  }`,ge=`const SENTINEL_KEY: u32 = ${C}u;
const GROUP_CAPACITY: u32 = ${l}u;
const EDGE_CAPACITY: u32 = ${d}u;
const SLOT_COUNT: u32 = ${f}u;`;if(A.push(o(e,{id:`${r}-segments`,operation:F,variant:`segments`,bindings:me,invocationCount:Math.ceil(f/L),declarations:ge,body:he(``,``,`atomicAdd(&edgeCounts[edgeCountsOffset + runSegment], runCount);`,`if (isStart) {
      edgeIds[edgeIdsOffset + segment] = key;
      edgeTargets[edgeTargetsOffset + segment] = sortedTargets[sortedTargetsOffset + position];
    }`)})),G&&i.output.edgeWeights){let t=[{name:`sortedKeys`,view:Q,type:`u32`,access:`read`},{name:`sortedTargets`,view:$,type:`u32`,access:`read`},{name:`segmentScan`,view:W,type:`u32`,access:`read`},{name:`segmentWeightAcc`,view:G,type:`atomic<u32>`,access:`read_write`}];i.topology.weights&&t.push({name:`sortedIndices`,view:pe,type:`u32`,access:`read`},{name:`weights`,view:i.topology.weights,type:`f32`,access:`read`});let n=b?[{name:`stats`,view:B,type:`u32`,access:`read`}]:[];A.push(o(e,{id:`${r}-segment-weights`,operation:F,variant:`segment-weights`,bindings:[...t,...n],invocationCount:Math.ceil(f/L),declarations:`${ge}
${D(!_)}`,body:`let weightUnitExponent = ${S(`plain`)};
  ${he(`var runWeightLow = 0u;
  var runWeightHigh = 0u;`,`runWeightLow = 0u;
      runWeightHigh = 0u;`,`let runWeight = vec2<u32>(runWeightLow, runWeightHigh);
        ${O(`segmentWeightAcc`,`segmentWeightAccOffset + 2u * runSegment`,`runWeight`)}`,`let quantizedWeight = quantize(${i.topology.weights?`weights[weightsOffset + sortedIndices[sortedIndicesOffset + position]]`:`1.0`}, weightUnitExponent);
    let previousLow = runWeightLow;
    runWeightLow += quantizedWeight.x;
    runWeightHigh += quantizedWeight.y + select(0u, 1u, runWeightLow < previousLow);`)}`}),o(e,{id:`${r}-edge-weights`,operation:F,variant:`edge-weights`,bindings:[{name:`segmentWeightAcc`,view:G,type:`u32`,access:`read`},{name:`edgeWeights`,view:i.output.edgeWeights,type:`f32`,access:`read_write`},...n],invocationCount:d,declarations:D(!_),body:`edgeWeights[edgeWeightsOffset + index] = dequantize(
    segmentWeightAcc[segmentWeightAccOffset + 2u * index],
    segmentWeightAcc[segmentWeightAccOffset + 2u * index + 1u],
    ${S(`plain`)});`}))}return A.push(...re(e,{id:r,output:i.output,groupCapacity:l,groupAccumulatorStride:I,summaryLength:8,groupAcc:N,intraAcc:P,stats:B,segmentTotal:le,overflowFlag:ue,usesDataUnit:_,needsWeightScale:b,positionUnitExponent:x(z.positions,a,`plain`),valueUnitExponent:x(z.values,a,`plain`),weightUnitExponent:S(`plain`)})),i.output.labelsComplete&&A.push(o(e,{id:`${r}-partition-provenance`,operation:F,variant:`partition-provenance`,bindings:[...i.labelsComplete?[{name:`completeIn`,view:i.labelsComplete,type:`u32`,access:`read`}]:[],{name:`completeOut`,view:i.output.labelsComplete,type:`u32`,access:`read_write`}],invocationCount:1,body:`completeOut[completeOutOffset] = ${i.labelsComplete?`select(0u, 1u, completeIn[completeInOffset] != 0u)`:`1u`};`})),A}};export{B as t};