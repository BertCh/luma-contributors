import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-weights-count-BVvMxTeV.js";import{t as n}from"./spatial-statistics-bindings-Du05cp3H.js";import{o as r,r as i}from"./weights-construction-snapshot-BSTQgOz3.js";import{i as a}from"./scan-total-B7xJNn_n.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-scan-DYqXBYCv.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as l}from"./sorted-segment-sums-CXGMYNg_.js";import{D as u,O as d,_ as f,j as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as g,n as _,r as v,t as y}from"./key-pair-grouping-DcTZfS57.js";import{a as b,i as x,l as S,n as C,t as w,u as T}from"./spatial-weights-PUAK1p6Y.js";import{d as E}from"./wgsl-common-BKrfDSni.js";import{r as D}from"./coverage-topology-kernels-Dd8KQUpp.js";var O=`GPUContiguityWeights`,k=`${y}u`,A=2**24,j=4,M=4,N=2,P=4,F=class{id;props;outputWeights;constructor(t){T(t.id??`contiguity-weights`,t.output.status),t=i(t);let n=t.id??`contiguity-weights`;if(this.id=n,this.props=t,t.criterion!==`queen`&&t.criterion!==`rook`)throw Error(`${n} criterion must be 'queen' or 'rook'`);let{polygons:a}=t;p(a.positions,[`float32x2`],`${n} polygons.positions`),f(n,`polygons.positions length`,a.positions.length,1,2**31-1);for(let e of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])p(a[e],[`uint32`],`${n} polygons.${e}`),f(n,`polygons.${e} length`,a[e].length,2);if(t.snapTolerance!==void 0&&(!Number.isFinite(t.snapTolerance)||t.snapTolerance<0))throw Error(`${n} snapTolerance must be finite and >= 0`);t.snapTolerance!==void 0&&(h(n,`snapTolerance (float32 representability)`,Math.fround(t.snapTolerance),0),e(n,t.snapTolerance===0||Math.fround(t.snapTolerance)>0,`snapTolerance must be zero or a positive finite float32 value`)),t.coordinateExtent!==void 0&&(h(n,`coordinateExtent`,t.coordinateExtent,0),t.snapTolerance&&d(n,`coordinateExtent / snapTolerance`,t.coordinateExtent/t.snapTolerance,A)),e(n,t.output.distances===void 0,`output.distances is unsupported for topology-only contiguity; omit it and attach a separately measured distance view to the returned weights`);let s=S(n,t.output,void 0,!0);if(s!==a.featureOffsets.length-1)throw Error(`${n} output rows must equal the feature count`);t.pairCapacity!==void 0&&f(n,`pairCapacity`,t.pairCapacity),this.outputWeights=w(t.output,{information:{rowCount:s,transform:`binary`,symmetric:!0,hasSelfWeights:!1,provenance:{source:O,criterion:t.criterion}},status:t.output.status}),m(n,[...b(t.output),...x(t.output,!0)],[a.positions,a.ringOffsets,a.polygonOffsets,a.featureOffsets]),this.outputWeights={...this.outputWeights,status:{...t.output.status,candidateOverflow:t.output.status.candidateOverflow??o(t.output.offsets.buffer.graph,`${n}-${t.output.offsets.buffer.id}-${t.output.offsets.byteOffset}-candidate-overflow`,`uint32`,1)}},this.outputWeights=r(this.outputWeights)}getFeatureCount(){return this.props.polygons.featureOffsets.length-1}getPairCapacity(){return this.props.pairCapacity??Math.min(4294967295,Math.max(1,this.props.output.neighbors.length*4))}getCapacityPlan(e={}){let{props:t}=this,n=t.output.neighbors.length,r=C({rowCount:this.getFeatureCount(),capacity:n,requiredCount:e.candidateOverflow?e.requiredCount===void 0?{kind:`unknown`}:{kind:`lower-bound`,value:e.requiredCount}:e.requiredCount,distances:!!t.output.distances}),i=this.getPairCapacity(),a=t.pairCapacity===void 0?r.capacity*4:i,o=e.candidateOverflow?Math.max(a,i*2):a,s=Math.min(4294967295,o),c=t.polygons.positions.length,l=I(c,t.criterion),u=L(s);return{slots:r,pairs:{capacity:s,estimatedRequiredCount:o,limited:s<o,estimatedOutputBytes:0,estimatedPeakTransientBytes:u*Uint32Array.BYTES_PER_ELEMENT},estimatedWorkItems:c+s+this.getFeatureCount()+1,estimatedOutputBytes:r.estimatedOutputBytes,estimatedPeakTransientBytes:(l+u)*Uint32Array.BYTES_PER_ELEMENT}}getCommandNodes(e){return[...this.getWeightsCommandNodes(e),...t(e,this.id,this.props.output)]}getWeightsCommandNodes(e){n(e,this.id,this.props,{"vertex scratch":this.props.polygons.positions.length*4,"pair scratch":this.getPairCapacity()*4});let{id:t,props:r}=this,{output:i}=r,{ringOffsets:d,polygonOffsets:f,featureOffsets:p}=r.polygons,m=r.polygons.positions,{overflow:h,requiredCount:v}=i.status,y=this.outputWeights.status?.candidateOverflow;u(t,e,[m,d,f,p,...b(i),...x(i,!0)]);let S=m.length,C=this.getFeatureCount(),w=f.length-1,T=d.length-1,A=i.neighbors.length,j=this.getPairCapacity(),M=r.snapTolerance??0,N=o(e,`${t}-vertex-high`,`uint32`,S),P=o(e,`${t}-vertex-low`,`uint32`,S),F=o(e,`${t}-vertex-feature`,`uint32`,S),I=o(e,`${t}-vertex-next`,`uint32`,S),L=[c(e,{id:`${t}-vertex-topology`,operation:O,variant:`vertex-topology`,bindings:[{name:`positions`,view:m,type:`f32`,access:`read`},{name:`ringOffsets`,view:d,type:`u32`,access:`read`},{name:`polygonOffsets`,view:f,type:`u32`,access:`read`},{name:`featureOffsets`,view:p,type:`u32`,access:`read`},{name:`vertexHigh`,view:N,type:`u32`,access:`read_write`},{name:`vertexLow`,view:P,type:`u32`,access:`read_write`},{name:`vertexPolygon`,view:F,type:`u32`,access:`read_write`},{name:`vertexNext`,view:I,type:`u32`,access:`read_write`}],invocationCount:S,declarations:`const RING_COUNT: u32 = ${T}u;
const POLYGON_COUNT: u32 = ${w}u;
const FEATURE_COUNT: u32 = ${C}u;

${E}
// The snap key shared with the coverage operators: getSnapOrigin() (the first ring-owned vertex,
// 0 when it is not finite) and quantise(value, origin). Keys are formed from the offset to
// the origin, so they depend on the extent of the data and not on its distance from the
// coordinate origin (an absolute key x / tolerance passes 2^31 for coordinates in the millions
// with a millimetre tolerance), and from 2^23 steps the integer quotient is used as it is,
// because adding 0.5 there rounds an odd step to the next even one.
${D(M,T)}`,body:`var ring = 0u;
  var high = RING_COUNT;
  while (ring + 1u < high) {
    let middle = (ring + high) / 2u;
    if (ringOffsets[ringOffsetsOffset + middle] <= index) {
      ring = middle;
    } else {
      high = middle;
    }
  }
  var polygon = 0u;
  high = POLYGON_COUNT;
  while (polygon + 1u < high) {
    let middle = (polygon + high) / 2u;
    if (polygonOffsets[polygonOffsetsOffset + middle] <= ring) {
      polygon = middle;
    } else {
      high = middle;
    }
  }
  var feature = 0u;
  high = FEATURE_COUNT;
  while (feature + 1u < high) {
    let middle = (feature + high) / 2u;
    if (featureOffsets[featureOffsetsOffset + middle] <= polygon) {
      feature = middle;
    } else {
      high = middle;
    }
  }
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let ringBegin = ringOffsets[ringOffsetsOffset + ring];
  let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
  let valid = index >= ringBegin && index < ringEnd &&
    ring >= polygonOffsets[polygonOffsetsOffset] && ring < polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT] &&
    ring < polygonOffsets[polygonOffsetsOffset + polygon + 1u] &&
    polygon >= featureOffsets[featureOffsetsOffset] && polygon < featureOffsets[featureOffsetsOffset + FEATURE_COUNT] &&
    polygon < featureOffsets[featureOffsetsOffset + feature + 1u] &&
    isFiniteFloat(x) && isFiniteFloat(y);
  let origin = getSnapOrigin();
  vertexHigh[vertexHighOffset + index] = select(${k}, quantise(x, origin.x), valid);
  vertexLow[vertexLowOffset + index] = select(${k}, quantise(y, origin.y), valid);
  vertexPolygon[vertexPolygonOffset + index] = select(${k}, feature, valid);
  vertexNext[vertexNextOffset + index] = select(index + 1u, ringBegin, index + 1u == ringEnd);`})],R=g(e,`${t}-vertex`,O,S,N,P),z=_(e,`${t}-vertex`,O,S,N,P,R.sortedItems);L.push(...R.nodes,...z.nodes);let B=F,V=R.sortedItems,H=z;if(r.criterion===`rook`){let n=o(e,`${t}-point-ids`,`uint32`,S),r=o(e,`${t}-edge-high`,`uint32`,S),i=o(e,`${t}-edge-low`,`uint32`,S);B=o(e,`${t}-edge-polygon`,`uint32`,S),L.push(c(e,{id:`${t}-point-ids`,operation:O,variant:`point-ids`,bindings:[{name:`sortedItems`,view:R.sortedItems,type:`u32`,access:`read`},{name:`groupIndex`,view:z.groupIndex,type:`u32`,access:`read`},{name:`vertexPolygon`,view:F,type:`u32`,access:`read`},{name:`pointIds`,view:n,type:`u32`,access:`read_write`}],invocationCount:S,body:`let vertex = sortedItems[sortedItemsOffset + index];
  pointIds[pointIdsOffset + vertex] = select(${k},
    groupIndex[groupIndexOffset + index] - 1u, vertexPolygon[vertexPolygonOffset + vertex] != ${k});`}),c(e,{id:`${t}-edge-keys`,operation:O,variant:`edge-keys`,bindings:[{name:`vertexPolygon`,view:F,type:`u32`,access:`read`},{name:`vertexNext`,view:I,type:`u32`,access:`read`},{name:`pointIds`,view:n,type:`u32`,access:`read`},{name:`edgeHigh`,view:r,type:`u32`,access:`read_write`},{name:`edgeLow`,view:i,type:`u32`,access:`read_write`},{name:`edgePolygon`,view:B,type:`u32`,access:`read_write`}],invocationCount:S,body:`let first = pointIds[pointIdsOffset + index];
  let second = pointIds[pointIdsOffset + vertexNext[vertexNextOffset + index]];
  let valid = first != ${k} && second != ${k} && first != second;
  edgeHigh[edgeHighOffset + index] = select(${k}, min(first, second), valid);
  edgeLow[edgeLowOffset + index] = select(${k}, max(first, second), valid);
  edgePolygon[edgePolygonOffset + index] = select(${k}, vertexPolygon[vertexPolygonOffset + index], valid);`}));let a=g(e,`${t}-edge`,O,S,r,i,{high:l(S),low:l(S)});H=_(e,`${t}-edge`,O,S,r,i,a.sortedItems),V=a.sortedItems,L.push(...a.nodes,...H.nodes)}let U=o(e,`${t}-pair-counts`,`uint32`,S),W=o(e,`${t}-pair-starts`,`uint32`,S),G=o(e,`${t}-pair-total`,`uint32`,1),K=o(e,`${t}-pair-high`,`uint32`,j),q=o(e,`${t}-pair-low`,`uint32`,j),J=[{name:`sortedItems`,view:V,type:`u32`,access:`read`},{name:`itemPolygon`,view:B,type:`u32`,access:`read`},{name:`groupIndex`,view:H.groupIndex,type:`u32`,access:`read`},{name:`groupStarts`,view:H.groupStarts,type:`u32`,access:`read`}],Y=e=>`let item = sortedItems[sortedItemsOffset + index];
  let polygon = itemPolygon[itemPolygonOffset + item];
  if (polygon != ${k}) {
    let groupId = groupIndex[groupIndexOffset + index] - 1u;
    let begin = groupStarts[groupStartsOffset + groupId];
    let end = groupStarts[groupStartsOffset + groupId + 1u];
    var firstPolygonOccurrence = index == begin;
    if (!firstPolygonOccurrence) {
      let previousItem = sortedItems[sortedItemsOffset + index - 1u];
      firstPolygonOccurrence = itemPolygon[itemPolygonOffset + previousItem] != polygon;
    }
    if (firstPolygonOccurrence) {
      var previousOtherPolygon = ${k};
      for (var other = begin; other < end; other++) {
        let otherPolygon = itemPolygon[itemPolygonOffset + sortedItems[sortedItemsOffset + other]];
        let firstOtherPolygonOccurrence = otherPolygon != previousOtherPolygon;
        previousOtherPolygon = otherPolygon;
        if (firstOtherPolygonOccurrence && otherPolygon != ${k} && otherPolygon != polygon) {
          ${e}
        }
      }
    }
  }`;L.push(c(e,{id:`${t}-pair-counts`,operation:O,variant:`pair-counts`,bindings:[...J,{name:`pairCounts`,view:U,type:`u32`,access:`read_write`}],invocationCount:S,body:`var count = 0u;
  ${Y(`count++;`)}
  pairCounts[pairCountsOffset + index] = count;`}),...new s({id:`${t}-pair-scan`,input:U,output:W,mode:`exclusive`}).getCommandNodes(e),...a(e,{id:`${t}-pair`,operation:O,counts:U,offsets:W,rowCount:S,total:G}),c(e,{id:`${t}-pair-fill`,operation:O,variant:`pair-fill`,bindings:[{name:`pairHigh`,view:K,type:`u32`,access:`read_write`},{name:`pairLow`,view:q,type:`u32`,access:`read_write`}],invocationCount:j,body:`pairHigh[pairHighOffset + index] = ${k};
  pairLow[pairLowOffset + index] = ${k};`}),c(e,{id:`${t}-pair-emit`,operation:O,variant:`pair-emit`,bindings:[...J,{name:`pairStarts`,view:W,type:`u32`,access:`read`},{name:`pairHigh`,view:K,type:`u32`,access:`read_write`},{name:`pairLow`,view:q,type:`u32`,access:`read_write`}],invocationCount:S,declarations:`const PAIR_CAPACITY: u32 = ${j}u;`,body:`var next = pairStarts[pairStartsOffset + index];
  ${Y(`if (next < PAIR_CAPACITY) {
          pairHigh[pairHighOffset + next] = polygon;
          pairLow[pairLowOffset + next] = otherPolygon;
        }
        next++;`)}`}));let X=g(e,`${t}-pair`,O,j,K,q,{high:l(C),low:l(C)}),Z=o(e,`${t}-unique`,`uint32`,j),Q=o(e,`${t}-unique-rank`,`uint32`,j);return L.push(...X.nodes,c(e,{id:`${t}-unique-flags`,operation:O,variant:`unique-flags`,bindings:[{name:`sortedPairs`,view:X.sortedItems,type:`u32`,access:`read`},{name:`pairHigh`,view:K,type:`u32`,access:`read`},{name:`pairLow`,view:q,type:`u32`,access:`read`},{name:`isUnique`,view:Z,type:`u32`,access:`read_write`}],invocationCount:j,body:`let item = sortedPairs[sortedPairsOffset + index];
  let high = pairHigh[pairHighOffset + item];
  let low = pairLow[pairLowOffset + item];
  var first = high != ${k};
  if (first && index > 0u) {
    let previous = sortedPairs[sortedPairsOffset + index - 1u];
    first = high != pairHigh[pairHighOffset + previous] || low != pairLow[pairLowOffset + previous];
  }
  isUnique[isUniqueOffset + index] = select(0u, 1u, first);`}),...new s({id:`${t}-unique-scan`,input:Z,output:Q,mode:`exclusive`}).getCommandNodes(e),c(e,{id:`${t}-offsets`,operation:O,variant:`offsets`,bindings:[{name:`sortedPairs`,view:X.sortedItems,type:`u32`,access:`read`},{name:`pairHigh`,view:K,type:`u32`,access:`read`},{name:`isUnique`,view:Z,type:`u32`,access:`read`},{name:`uniqueRank`,view:Q,type:`u32`,access:`read`},{name:`offsets`,view:i.offsets,type:`u32`,access:`read_write`}],invocationCount:C+1,declarations:`const CAPACITY: u32 = ${A}u;
const PAIR_CAPACITY: u32 = ${j}u;`,body:`var low = 0u;
  var high = PAIR_CAPACITY;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (pairHigh[pairHighOffset + sortedPairs[sortedPairsOffset + middle]] < index) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  var start = 0u;
  if (low < PAIR_CAPACITY) {
    start = uniqueRank[uniqueRankOffset + low];
  } else {
    start = uniqueRank[uniqueRankOffset + PAIR_CAPACITY - 1u] + isUnique[isUniqueOffset + PAIR_CAPACITY - 1u];
  }
  offsets[offsetsOffset + index] = min(start, CAPACITY);`}),c(e,{id:`${t}-totals`,operation:O,variant:`totals`,bindings:[{name:`isUnique`,view:Z,type:`u32`,access:`read`},{name:`uniqueRank`,view:Q,type:`u32`,access:`read`},{name:`scanTotal`,view:G,type:`u32`,access:`read`},{name:`overflow`,view:h,type:`u32`,access:`read_write`},...v?[{name:`requiredCount`,view:v,type:`u32`,access:`read_write`}]:[],...y?[{name:`candidateOverflow`,view:y,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:`const CAPACITY: u32 = ${A}u;
const PAIR_CAPACITY: u32 = ${j}u;
const VERTEX_COUNT: u32 = ${S}u;`,body:`let total = uniqueRank[uniqueRankOffset + PAIR_CAPACITY - 1u] + isUnique[isUniqueOffset + PAIR_CAPACITY - 1u];
  let pairTotal = scanTotal[scanTotalOffset];
  overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);
  ${v?`requiredCount[requiredCountOffset] = total;`:``}
  ${y?`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, pairTotal > PAIR_CAPACITY);`:``}`}),c(e,{id:`${t}-emit`,operation:O,variant:`emit`,bindings:[{name:`sortedPairs`,view:X.sortedItems,type:`u32`,access:`read`},{name:`pairLow`,view:q,type:`u32`,access:`read`},{name:`isUnique`,view:Z,type:`u32`,access:`read`},{name:`uniqueRank`,view:Q,type:`u32`,access:`read`},{name:`neighbors`,view:i.neighbors,type:`u32`,access:`read_write`},{name:`weights`,view:i.weights,type:`f32`,access:`read_write`}],invocationCount:j,declarations:`const CAPACITY: u32 = ${A}u;`,body:`let rank = uniqueRank[uniqueRankOffset + index];
  if (isUnique[isUniqueOffset + index] != 0u && rank < CAPACITY) {
    neighbors[neighborsOffset + rank] = pairLow[pairLowOffset + sortedPairs[sortedPairsOffset + index]];
    weights[weightsOffset + rank] = 1.0;
  }`})),L}};function I(e,t){let n=6*e+v(e),r=t===`rook`?M*e+n:0;return j*e+n+r+N*e}function L(e){return(P+6)*e+1}export{F as t};