import{c as e,n as t,v as n}from"./construction-snapshot-DoJVhTks.js";import{d as r,j as i,w as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{m as o,p as s}from"./wgsl-common-BKrfDSni.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as l}from"./segment-bvh-DZr3zTR3.js";import{a as u,i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as f}from"./segment-storage-validation--BHhSzUa.js";import{b as p,s as m}from"./spatial-context-DmS4L1rK.js";import{N as h,d as g,j as _,s as v}from"./pointer-overlay-BrluZLp7.js";import{n as y}from"./define-run-CmSjKmXo.js";import{s as b,t as x,v as S}from"./polygon-set-DMrGwuDH.js";import{a as C}from"./pointer-support-0C5G28pV.js";import{s as w,u as T}from"./shape-segments-C12eHnty.js";import{Ed as E}from"./entry-preview-BpX85BBF.js";var D=Object.freeze({...m,measure:`distance`}),O=64,k=`GPUVertexSnap`,A=`
${s}
// Compare (magnitude band, squared distance) lexicographically. Bands are split at
// Euclidean lengths 2^-63 and 2^63. Test the squared length, since both components
// can contribute at a boundary. Power-of-two scaling keeps extreme squares in range.
fn squaredDistance(delta: vec2f) -> vec2f {
  if (!isFiniteValue(delta.x) || !isFiniteValue(delta.y)) {
    return vec2f(3.0, 0.0);
  }
  let largest = max(abs(delta.x), abs(delta.y));
  if (largest < ${2**-63}) {
    let scaled = delta * ${2**96};
    let square = dot(scaled, scaled);
    if (square < ${(2**66).toExponential()}) {
      return vec2f(0.0, square);
    }
  }
  if (largest >= ${(2**62).toExponential()}) {
    let scaled = delta * ${2**-96};
    let square = dot(scaled, scaled);
    if (square >= ${2**-66}) {
      return vec2f(2.0, square);
    }
  }
  return vec2f(1.0, dot(delta, delta));
}

fn distanceLess(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}
`,j=4294967295;function M(e,t=new Float32Array(4)){if(t.length<4)throw Error(`Vertex snap target must hold 4 elements`);let{tolerance:n}=e;if(!Number.isFinite(n)||n<0)throw Error(`Vertex snap tolerance must be a non-negative finite number`);let r=Math.fround(n);if(!Number.isFinite(r))throw Error(`Vertex snap tolerance must be finite in float32`);return t.set([r,0,0,0]),t}var N=class{id;props;spatialContext;constructor(r){let o=t(r,[`id`,`spatialContext`,`positions`,`referencePositions`,`featureOffsets`,`referenceOffsets`,`parameters`,`output`]),s=Object.freeze({...o,...o.spatialContext?{spatialContext:e(o.spatialContext)}:{},output:t(o.output,[`positions`,`referenceRows`])});this.id=s.id??`vertex-snap`,this.spatialContext=p(this.id,s.spatialContext,D),this.props=s;let{id:c}=this;if(i(s.positions,[`float32x2`],`${c} positions`),i(s.referencePositions,[`float32x2`],`${c} referencePositions`),s.positions.length<1)throw Error(`${c} needs at least one position`);if(!!s.featureOffsets!=!!s.referenceOffsets)throw Error(`${c} featureOffsets and referenceOffsets must be given together`);if(s.featureOffsets&&s.referenceOffsets){if(n(s.featureOffsets,`${c} featureOffsets`),n(s.referenceOffsets,`${c} referenceOffsets`),s.featureOffsets.length<2)throw Error(`${c} featureOffsets must contain at least two rows`);if(s.referenceOffsets.length!==s.featureOffsets.length)throw Error(`${c} referenceOffsets must have as many rows as featureOffsets`)}if(i(s.parameters,[`float32`],`${c} parameters`),s.parameters.length<4)throw Error(`${c} parameters must hold 4 float32 values`);if(i(s.output.positions,[`float32x2`],`${c} output.positions`),s.output.positions.length!==s.positions.length)throw Error(`${c} output.positions must hold ${s.positions.length} rows`);if(s.output.referenceRows){if(n(s.output.referenceRows,`${c} output.referenceRows`),s.output.referenceRows.length!==s.positions.length)throw Error(`${c} output.referenceRows must hold ${s.positions.length} rows`);d(c,{"output.positions":s.output.positions,"output.referenceRows":s.output.referenceRows},{strictAlignedBindings:!0})}a(c,[s.output.positions,s.output.referenceRows],[s.positions,s.referencePositions,s.featureOffsets,s.referenceOffsets,s.parameters])}getCommandNodes(e){let{props:t,id:n}=this;u(e,n,Object.fromEntries([t.positions,t.referencePositions,t.featureOffsets,t.referenceOffsets,t.parameters,t.output.positions,t.output.referenceRows].map((e,t)=>[String(t),e])));let i=!!(t.featureOffsets&&t.referenceOffsets);!i&&t.referencePositions.length>O&&f(e,n,t.referencePositions.length);let a=0,s=[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`referencePositions`,view:t.referencePositions,type:`f32`,access:`read`}];t.featureOffsets&&t.referenceOffsets&&s.push({name:`featureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`},{name:`referenceOffsets`,view:t.referenceOffsets,type:`u32`,access:`read`}),s.push({name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`outputPositions`,view:t.output.positions,type:`f32`,access:`read_write`}),t.output.referenceRows&&s.push({name:`outputReferenceRows`,view:t.output.referenceRows,type:`u32`,access:`read_write`});let d=!i&&t.referencePositions.length>O,p=[];if(d){let i=l(e,{id:n,operation:k,minima:t.referencePositions,maxima:t.referencePositions,leafCapacity:r(t.referencePositions.length),spatialSort:!0});p.push(...i.nodes),s.push({name:`nodeMinima`,view:i.bvh.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:i.bvh.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:i.bvh.leafIds,type:`u32`,access:`read`}),a=i.bvh.internalNodeCount}return p.push(c(e,{id:`${n}-snap`,operation:k,variant:i?`pairwise`:d?`global-bvh`:`global`,bindings:s,invocationCount:t.positions.length,declarations:`
const FEATURE_COUNT: u32 = ${t.featureOffsets?t.featureOffsets.length-1:0}u;
const REFERENCE_COUNT: u32 = ${t.referencePositions.length}u;
const NO_REFERENCE: u32 = 0xffffffffu;
${o}
${A}
${d?`const INTERNAL_NODE_COUNT: u32 = ${a}u;
fn boxDistanceSquared(node: u32, point: vec2f) -> vec2f {
  let component = node * 2u;
  let minimum = vec2f(nodeMinima[nodeMinimaOffset + component], nodeMinima[nodeMinimaOffset + component + 1u]);
  let maximum = vec2f(nodeMaxima[nodeMaximaOffset + component], nodeMaxima[nodeMaximaOffset + component + 1u]);
  let gap = max(max(minimum - point, point - maximum), vec2f(0.0));
  return squaredDistance(gap);
}`:``}
${i?`
// Upper-bound binary search: the feature owning a position row, or FEATURE_COUNT when none.
fn findFeature(row: u32) -> u32 {
  var low = 0u;
  var high = FEATURE_COUNT + 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (featureOffsets[featureOffsetsOffset + middle] <= row) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low == 0u || low > FEATURE_COUNT) {
    return FEATURE_COUNT;
  }
  return low - 1u;
}`:``}`,body:`let tolerance = max(parameters[parametersOffset], 0.0);
  let toleranceSquared = squaredDistance(vec2f(tolerance, 0.0));
  let vertex = vec2<f32>(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  var referenceStart = 0u;
  var referenceEnd = REFERENCE_COUNT;
  ${i?`let feature = findFeature(index);
  if (feature == FEATURE_COUNT) {
    referenceEnd = 0u;
  } else {
    referenceStart = referenceOffsets[referenceOffsetsOffset + feature];
    referenceEnd = min(referenceOffsets[referenceOffsetsOffset + feature + 1u], REFERENCE_COUNT);
  }`:``}
  var bestRow = NO_REFERENCE;
  var bestDistance = toleranceSquared;
  ${d?`// Branch and bound over the reference BVH. A box distance never exceeds the squared distance of
  // any vertex inside it, so pruning on '>' keeps equal-distance rows and the lowest row wins ties.
  if (!isNanBits(vertex.x) && !isNanBits(vertex.y)) {
    var stack: array<u32, 64>;
    var stackLower: array<vec2f, 64>;
    var depth = 1u;
    stack[0] = 0u;
    stackLower[0] = boxDistanceSquared(0u, vertex);
    loop {
      if (depth == 0u) { break; }
      depth = depth - 1u;
      if (distanceLess(bestDistance, stackLower[depth])) { continue; }
      let node = stack[depth];
      if (node < INTERNAL_NODE_COUNT) {
        let first = node * 2u + 1u;
        let second = first + 1u;
        let firstLower = boxDistanceSquared(first, vertex);
        let secondLower = boxDistanceSquared(second, vertex);
        // Push the farther child first so the nearer one is popped next.
        if (!distanceLess(secondLower, firstLower)) {
          if (!distanceLess(bestDistance, secondLower)) { stack[depth] = second; stackLower[depth] = secondLower; depth = depth + 1u; }
          if (!distanceLess(bestDistance, firstLower)) { stack[depth] = first; stackLower[depth] = firstLower; depth = depth + 1u; }
        } else {
          if (!distanceLess(bestDistance, firstLower)) { stack[depth] = first; stackLower[depth] = firstLower; depth = depth + 1u; }
          if (!distanceLess(bestDistance, secondLower)) { stack[depth] = second; stackLower[depth] = secondLower; depth = depth + 1u; }
        }
        continue;
      }
      let row = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
      if (row >= REFERENCE_COUNT) { continue; }
      let reference = vec2<f32>(referencePositions[referencePositionsOffset + 2u * row], referencePositions[referencePositionsOffset + 2u * row + 1u]);
      let distanceSquared = squaredDistance(reference - vertex);
      if (distanceLess(distanceSquared, bestDistance) ||
          (all(distanceSquared == bestDistance) && bestRow != NO_REFERENCE && row < bestRow)) {
        bestDistance = distanceSquared;
        bestRow = row;
      }
    }
  }`:`for (var row = referenceStart; row < referenceEnd; row++) {
    let reference = vec2<f32>(referencePositions[referencePositionsOffset + 2u * row], referencePositions[referencePositionsOffset + 2u * row + 1u]);
    let distanceSquared = squaredDistance(reference - vertex);
    // Strictly closer than the tolerance and strictly better than the best so far: ties keep the lowest row.
    if (distanceLess(distanceSquared, bestDistance)) {
      bestDistance = distanceSquared;
      bestRow = row;
    }
  }`}
  var snapped = vertex;
  if (bestRow != NO_REFERENCE) {
    snapped = vec2<f32>(referencePositions[referencePositionsOffset + 2u * bestRow], referencePositions[referencePositionsOffset + 2u * bestRow + 1u]);
  }
  outputPositions[outputPositionsOffset + 2u * index] = snapped.x;
  outputPositions[outputPositionsOffset + 2u * index + 1u] = snapped.y;
  ${t.output.referenceRows?`outputReferenceRows[outputReferenceRowsOffset + index] = bestRow;`:``}`})),p}},P=v(E,`tolerance`),F=.4,I=y({parameters:E,caption:`Noisy vertices pulled onto the reference vertices within the tolerance.`,createInputs:({seed:e,world:t})=>{let n=b(_(e),t,{rows:2,columns:4}),r=h(n.positions);return{seed:e,set:n,index:r,restPoint:C((e,t)=>r.distanceTo(r.nearest(e,t),e,t),P.default/F,t)}},build(e,t){let n=S(e,t.set),r=t.set.positions.length/2,i=e.allocate(`noisy`,`float32x2`,r),a=e.allocate(`parameters`,`float32`,4),o=e.allocate(`snapped`,`float32x2`,r),s=e.allocate(`reference-rows`,`uint32`,r);e.graph.add(new N({positions:i.view,referencePositions:n.positions.view,parameters:a.view,output:{positions:o.view,referenceRows:s.view}}));let c=e.allocate(`did-snap`,`uint32`,r);return w(e,{id:`snap-flags`,invocationCount:r,bindings:[{name:`rows`,buffer:s,access:`read`},{name:`flags`,buffer:c,access:`read_write`}],body:`flags[flagsOffset + index] = select(1u, 0u, rows[rowsOffset + index] == ${j}u);`}),{outputs:{...n,noisy:i,snapped:o,didSnap:c,links:T(e,`snap-links`,i,o)},update:e=>{i.write(x(t.set.positions,_(t.seed+1),e.noise*.07)),a.write(M({tolerance:e.tolerance}))}}},interaction:{kind:`reach`,hint:`stretch the snap radius`,rest:({inputs:e,toUnit:t})=>t(e.restPoint),resolve(e,{inputs:t,outputs:n,peek:r}){let i=t.index.nearest(e.x,e.y),a=[t.set.positions[i*2],t.set.positions[i*2+1]],o=g(P,t.index.distanceTo(i,e.x,e.y)*F),s=r(n.didSnap),c=0;if(s)for(let e of s)c+=e;return{values:{tolerance:o},glyphs:[{shape:`ring`,at:a,radius:o},{shape:`line`,from:a,to:[e.x,e.y],dashed:!0},{shape:`dot`,at:a}],readout:`tolerance ${o.toFixed(3)} · ${s?Math.round(100*c/s.length):`...`}% snapped`}}},draw:({outputs:e,theme:t})=>[{layer:`segments`,context:!0,nodes:e.noisy,edges:e.edges},{layer:`lines`,segments:e.links,radius:1,alpha:.5},{layer:`segments`,nodes:e.snapped,edges:e.edges,values:e.didSnap,radius:1.8},{layer:`dots`,positions:e.positions,radius:2.6,color:[...t.ink,1]}]});export{I as default};