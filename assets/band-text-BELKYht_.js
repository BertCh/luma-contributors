import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t,t as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-raster-buffer-to-texture-C6NRWGHC.js";import{_ as a,i as o,j as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as d}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as f,t as p}from"./network-topology-D81-sX4w.js";import{o as m,s as h}from"./network-view-utils-Byx8CXxa.js";var g=2**-149,_=(2-2**-23)*2**127,v=class{id;props;nodeCount;resolution;weightScale;constructor(t){this.id=t.id??`adjacency-matrix`,this.props=t,h(this.id,t.output,[...y(t)<=t.topology.offsets.buffer.graph.device.limits.maxStorageBuffersPerShaderStage?[{outputs:{counts:t.output.counts,weightSums:t.output.weightSums}}]:[],{outputs:{maximumCount:t.output.maximumCount,maximumWeightSum:t.output.maximumWeightSum},inputs:{counts:t.output.maximumCount?t.output.counts:void 0,weightSums:t.output.maximumWeightSum?t.output.weightSums:void 0}}]);let{id:n}=this;if(this.nodeCount=f(n,t.topology).nodeCount,this.resolution=t.resolution,a(n,`resolution`,t.resolution,1,4096),this.nodeCount*t.resolution>4294967295)throw Error(`${n} node count times resolution must be below 2^32`);if(this.weightScale=t.weightScale??1024,!Number.isFinite(this.weightScale)||this.weightScale<=0)throw Error(`${n} weightScale must be positive and finite`);l(n,`weightScale`,this.weightScale,g,_);for(let[e,r,i]of[[`nodeMask`,t.nodeMask,this.nodeCount],[`order`,t.order,this.nodeCount],[`edgeMask`,t.edgeMask,t.topology.neighbors.length]])if(r&&(s(r,[`uint32`],`${n} ${e}`),r.length!==i))throw Error(`${n} ${e} must contain ${i} rows`);if(t.parameters&&(s(t.parameters,[`uint32`],`${n} parameters`),t.parameters.length<4))throw Error(`${n} parameters must contain at least four uint32 rows`);let{output:r}=t;e(n,r.textureStatistic===void 0||r.textureStatistic===`count`||r.textureStatistic===`weightSum`,`output.textureStatistic must be 'count' or 'weightSum'; received ${r.textureStatistic}`);let i=t.resolution*t.resolution;for(let[e,t,a]of[[`counts`,r.counts,i],[`weightSums`,r.weightSums,i],[`maximumCount`,r.maximumCount,1],[`maximumWeightSum`,r.maximumWeightSum,1]])if(t&&(s(t,[`uint32`],`${n} output.${e}`),e===`maximumCount`||e===`maximumWeightSum`?t.length<1:t.length!==a))throw Error(`${n} output.${e} must contain ${a===1?`at least one row`:`exactly ${a} rows`}`);if((r.weightSums||r.maximumWeightSum||r.textureStatistic===`weightSum`)&&!t.topology.weights)throw Error(`${n} weight outputs require weights`);if(r.texture&&(r.texture.format!==`r32float`||r.texture.width!==t.resolution||r.texture.height!==t.resolution))throw Error(`${n} output.texture must be r32float with resolution x resolution extent`);c(n,[r.counts,r.weightSums,r.maximumCount,r.maximumWeightSum],[...p(t.topology),t.nodeMask,t.edgeMask,t.order,t.parameters])}getCommandNodes(e){let{id:a,props:s,nodeCount:c,resolution:l}=this,{output:d}=s,{offsets:f,neighbors:h,weights:g}=s.topology;if(m(a,e,[...p(s.topology),s.nodeMask,s.edgeMask,s.order,s.parameters,d.counts,d.weightSums,d.maximumCount,d.maximumWeightSum]),d.texture&&d.texture.texture.graph!==e)throw Error(`${a} views must belong to the target graph`);m(a,e,[],{textureConversion:d.texture?l*l*4:0,weightedBins:b(s)&&!d.weightSums?l*l*4:0});let _=d.weightSums??(b(s)?r(e,`${a}-weight-sums-scratch`,`uint32`,l*l):void 0),v=`GPUAdjacencyMatrix`,x=!s.directed&&!!s.mirrorSlots,S=[],C=(t,r,i)=>{r&&S.push(n(e,{id:`${a}-${t}`,operation:v,view:r,type:`u32`,value:`0u`,componentCount:i}))};C(`zero-counts`,d.counts),C(`zero-weight-sums`,_),C(`zero-max-count`,d.maximumCount,1),C(`zero-max-weight-sum`,d.maximumWeightSum,1);let w=s.parameters?[{name:`windowWords`,view:s.parameters,type:`u32`,access:`read`}]:[],T=s.parameters?`let rowStart = windowWords[windowWordsOffset];
  let rowEnd = windowWords[windowWordsOffset + 1u];
  let colStart = windowWords[windowWordsOffset + 2u];
  let colEnd = windowWords[windowWordsOffset + 3u];`:`let rowStart = 0u;
  let rowEnd = NODE_COUNT;
  let colStart = 0u;
  let colEnd = NODE_COUNT;`,E=(n,r)=>{let i=[{name:`offsets`,view:f,type:`u32`,access:`read`},{name:`neighbors`,view:h,type:`u32`,access:`read`},...w];s.order&&i.push({name:`order`,view:s.order,type:`u32`,access:`read`}),s.nodeMask&&i.push({name:`vertexMask`,view:s.nodeMask,type:`u32`,access:`read`}),s.edgeMask&&i.push({name:`edgeMask`,view:s.edgeMask,type:`u32`,access:`read`}),r.some(e=>e.kind===`weight`)&&i.push({name:`weights`,view:g,type:`f32`,access:`read`});for(let{kind:e,view:t}of r)i.push({name:`${e}Cells`,view:t,type:`atomic<u32>`,access:`read_write`});let o=e=>e===`count`?`1u`:`fixedWeight(weights[weightsOffset + slot])`;S.push(t(e,{id:`${a}-${n}`,operation:v,variant:n,bindings:i,invocationCount:c,declarations:`const NODE_COUNT: u32 = ${c}u;
const RESOLUTION: u32 = ${l}u;
const WEIGHT_SCALE: f32 = ${Math.fround(this.weightScale).toExponential(9)}f;
// Rounds the float32 product half up. The product feeds only floor() and comparisons, so no
// compiler can fuse it into an addition, and above 2^23 (where every float32 is an integer and
// adding 0.5 would round to the even neighbour) the product is returned as it is.
fn fixedWeight(weight: f32) -> u32 {
  let scaled = weight * WEIGHT_SCALE;
  if (!(scaled > 0.0)) {
    return 0u;
  }
  if (scaled >= 4294967040.0) {
    return 0xffffffffu;
  }
  let whole = floor(scaled);
  let roundsUp = whole < 8388608.0 && scaled >= whole + 0.5;
  return u32(whole) + select(0u, 1u, roundsUp);
}
fn getBin(position: u32, start: u32, end: u32) -> u32 {
  return (position - start) * RESOLUTION / (end - start);
}`,body:`${T}
  if (${s.nodeMask?`vertexMask[vertexMaskOffset + index] == 0u`:`false`}) {
    return;
  }
  let source = ${s.order?`order[orderOffset + index]`:`index`};
  // A row contributes only from its own row position, or, when mirrored, from its column
  // position too. Skipping every other row keeps a zoomed window O(window rows), not O(slots).
  if (!((source >= rowStart && source < rowEnd)${x?` || (source >= colStart && source < colEnd)`:``})) {
    return;
  }
  let rowBegin = offsets[offsetsOffset + index];
  let rowEnd2 = offsets[offsetsOffset + index + 1u];
  for (var slot = rowBegin; slot < rowEnd2; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= NODE_COUNT) {
      continue;
    }
    ${s.nodeMask?`if (vertexMask[vertexMaskOffset + neighbor] == 0u) { continue; }`:``}
    ${s.edgeMask?`if (edgeMask[edgeMaskOffset + slot] == 0u) { continue; }`:``}
    let targetPosition = ${s.order?`order[orderOffset + neighbor]`:`neighbor`};
    if (source >= rowStart && source < rowEnd && targetPosition >= colStart && targetPosition < colEnd) {
      let cell = getBin(source, rowStart, rowEnd) * RESOLUTION + getBin(targetPosition, colStart, colEnd);
      ${(e=>r.map(({kind:t})=>`atomicAdd(&${t}Cells[${t}CellsOffset + ${e}], ${o(t)});`).join(`
      `))(`cell`)}
    }
    ${x?`if (targetPosition != source && targetPosition >= rowStart && targetPosition < rowEnd && source >= colStart && source < colEnd) {
      let mirrorCell = getBin(targetPosition, rowStart, rowEnd) * RESOLUTION + getBin(source, colStart, colEnd);
      ${(e=>r.map(({kind:t})=>`atomicAdd(&${t}Cells[${t}CellsOffset + ${e}], ${o(t)});`).join(`
      `))(`mirrorCell`)}
    }`:``}
  }`}))},D=[{kind:`count`,view:d.counts}];_&&D.push({kind:`weight`,view:_});let O=y(s);if(D.length===1||O<=e.device.limits.maxStorageBuffersPerShaderStage?E(D.length===1?`bin-counts`:`bin`,D):(E(`bin-counts`,[D[0]]),E(`bin-weights`,[D[1]])),d.maximumCount||d.maximumWeightSum){let n=[],r=``,i=``,o=``,s=``;d.maximumCount&&(n.push({name:`counts`,view:d.counts,type:`u32`,access:`read`},{name:`maximumCountOut`,view:d.maximumCount,type:`atomic<u32>`,access:`read_write`}),s+=`var<workgroup> sharedCounts: array<u32, 256>;
`,r+=`sharedCounts[localInvocationIndex] = select(0u, counts[countsOffset + index], inRange);
  `,i+=`sharedCounts[localInvocationIndex] = max(sharedCounts[localInvocationIndex], sharedCounts[localInvocationIndex + stride]);
      `,o+=`atomicMax(&maximumCountOut[maximumCountOutOffset], sharedCounts[0]);
    `),d.maximumWeightSum&&(n.push({name:`sums`,view:_,type:`u32`,access:`read`},{name:`maxSumOut`,view:d.maximumWeightSum,type:`atomic<u32>`,access:`read_write`}),s+=`var<workgroup> sharedSums: array<u32, 256>;
`,r+=`sharedSums[localInvocationIndex] = select(0u, sums[sumsOffset + index], inRange);
  `,i+=`sharedSums[localInvocationIndex] = max(sharedSums[localInvocationIndex], sharedSums[localInvocationIndex + stride]);
      `,o+=`atomicMax(&maxSumOut[maxSumOutOffset], sharedSums[0]);
    `),S.push(t(e,{id:`${a}-maxima`,operation:v,variant:`maxima`,bindings:n,invocationCount:l*l,guardIndex:!1,declarations:s,body:`let inRange = index < INVOCATION_COUNT;
  ${r}workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      ${i}}
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    ${o}}`}))}if(d.texture){let n=d.textureStatistic===`weightSum`?_:d.counts,s=r(e,`${a}-texture-values`,`float32`,l*l),c=d.textureStatistic===`weightSum`?Math.fround(this.weightScale):1;S.push(t(e,{id:`${a}-texture-values`,operation:v,variant:`texture-values`,bindings:[{name:`source`,view:n,type:`u32`,access:`read`},{name:`valuesOut`,view:s,type:`f32`,access:`read_write`}],invocationCount:l*l,declarations:u,body:`valuesOut[valuesOutOffset + index] = getScaledQuotient(f32(source[sourceOffset + index]), ${c.toExponential(9)}f, 1.0, 0);`}));let f=d.texture;S.push(...o(e,()=>new i({id:`${a}-texture`,input:{id:`${a}-texture-band`,format:`float32`,storage:{kind:`buffer`,values:s}},output:f}).addToGraph(e)))}return S}};function y(e){return 3+Number(!!e.parameters)+Number(!!e.order)+Number(!!e.nodeMask)+Number(!!e.edgeMask)+2*Number(b(e))}function b(e){return!!(e.output.weightSums||e.output.maximumWeightSum||e.output.texture&&e.output.textureStatistic===`weightSum`)}var x=class{id;props;constructor(e){if(this.id=e.id??`adjacency-matrix-order`,this.props=e,s(e.groups,[`uint32`],`${this.id} groups`),s(e.output.order,[`uint32`],`${this.id} output.order`),e.groups.length<1)throw Error(`${this.id} groups must contain at least one row`);for(let[t,n]of[[`output.order`,e.output.order],[`tieKeys`,e.tieKeys]])if(n&&(s(n,[`uint32`],`${this.id} ${t}`),n.length!==e.groups.length))throw Error(`${this.id} ${t} must contain one row per node`);c(this.id,[e.output.order],[e.groups,e.tieKeys])}getCommandNodes(e){let{id:n,props:i}=this;m(n,e,[i.groups,i.tieKeys,i.output.order]);let a=i.groups.length;m(n,e,[],{sortRows:a*4});let o=`GPUAdjacencyMatrixOrder`,s=t=>r(e,`${n}-${t}`,`uint32`,a),c=[],l=s(`identity`);c.push(t(e,{id:`${n}-identity`,operation:o,variant:`identity`,bindings:[{name:`identityOut`,view:l,type:`u32`,access:`read_write`}],invocationCount:a,body:`identityOut[identityOutOffset + index] = index;`}));let u=d(e,{id:`${n}-sort`,operation:o,indices:l,indicesAreIdentity:!0,keys:[{view:i.groups},...i.tieKeys?[{view:i.tieKeys}]:[]]});c.push(...u.nodes);let f=u.sortedIndices;return c.push(t(e,{id:`${n}-scatter`,operation:o,variant:`scatter`,bindings:[{name:`vertices`,view:f,type:`u32`,access:`read`},{name:`orderOut`,view:i.output.order,type:`u32`,access:`read_write`}],invocationCount:a,body:`orderOut[orderOutOffset + vertices[verticesOffset + index]] = index;`})),c}};function S(e,t,n){let r=Array(n).fill(0);for(let t of e.groups)r[t]++;let i=[],a=[],o=0;return r.forEach((r,s)=>{let c=o/e.nodeCount*t.width,l=(o+r)/e.nodeCount*t.width,u=t.height*(1-o/e.nodeCount),d=t.height*(1-(o+r)/e.nodeCount),f=[[c,u],[l,u],[l,d],[c,d],[c,u]];for(let e=0;e<4;e++)a.push({from:f[e],to:f[e+1],tone:`ink`,width:1.2,opacity:.6,dash:5});i.push({text:s===0?`band 1 (north)`:s===n-1?`band ${s+1} (south)`:`band ${s+1}`,at:[c,u],anchor:`top-left`,offset:[4,-3],role:`label`,group:`bands`}),o+=r}),i.push({text:`tract links, either direction (1 in 6 cross-band kept)`,at:[0,1],space:`canvas`,anchor:`bottom-left`,offset:[4,4],role:`tick`,priority:3}),{labels:i,rules:a}}function C(){return{labels:[{text:`tract links, either direction (1 in 6 cross-band kept)`,at:[0,1],space:`canvas`,anchor:`bottom-left`,offset:[4,4],role:`tick`,priority:3}]}}export{v as i,C as n,x as r,S as t};