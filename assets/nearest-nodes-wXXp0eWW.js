import{t as e}from"./storage-backed-top-k-hHxZD2FB.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-sort-DJW-ayr2.js";import{u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as a}from"./spatial-join-binding-preflight-8KO5o4BF.js";import{C as o,u as s,v as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,i as u,n as d,o as f,r as p,s as m}from"./nearest-wgsl-Dd67ywLE.js";import{a as h,t as g}from"./spatial-join-geometry-C5G58gRF.js";import{i as _,l as v,m as y,n as b,r as x,t as S,v as C,x as w}from"./spatial-join-passes-vQPcJvPO.js";var T=5,E=1,D=4096,O=8,k=1024;function A(e,t,n,r,i,a,o=!1){let s=Math.max(3+t*2,n?t*T:0),c=a??Math.max(1,Math.floor((i/4-3)/s));return D+(o?k:0)+O*(Math.ceil(e/c)+r)}function j(e){if(h(e))return e.featureOffsets.length-1;switch(e.kind){case`points`:return e.positions.length;case`segments`:return e.starts.length;case`lines`:return e.lineOffsets.length-1;case`polygons`:return e.featureOffsets.length-1}}function M(e){switch(e.kind){case`points`:return[e.positions,...h(e)?[e.featureOffsets]:[]];case`segments`:return[e.starts,e.ends];case`lines`:return[e.positions,e.lineOffsets,...h(e)?[e.featureOffsets]:[]];case`polygons`:return[e.positions,e.featureOffsets,e.polygonOffsets,e.ringOffsets]}}function ee(e){return e.kind===`segments`?e.starts.length*2:e.positions.length}function N(e,t,n){let r=(t,n,r)=>({name:`${e}${t}`,view:n,type:r,access:`read`});switch(t.kind){case`points`:return[r(`Positions`,t.positions,`f32`),...h(t)?[r(`FeatureOffsets`,t.featureOffsets,`u32`)]:[]];case`segments`:return[r(`Starts`,t.starts,`f32`),r(`Ends`,t.ends,`f32`)];case`lines`:return[r(`Positions`,t.positions,`f32`),r(`LineOffsets`,t.lineOffsets,`u32`),...h(t)?[r(`FeatureOffsets`,t.featureOffsets,`u32`)]:[]];case`polygons`:return[r(`Positions`,t.positions,`f32`),r(`FeatureRings`,n,`u32`),r(`RingOffsets`,t.ringOffsets,`u32`)]}}function P(t,n,r,i,a){return e(t,{id:n,operation:r,variant:`polygon-rings`,bindings:[{name:`featureOffsets`,view:i.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:i.polygonOffsets,type:`u32`,access:`read`},{name:`featureRings`,view:a,type:`u32`,access:`read_write`}],invocationCount:a.length,declarations:`const POLYGON_COUNT: u32 = ${i.polygonOffsets.length-1}u;
const RING_COUNT: u32 = ${i.ringOffsets.length-1}u;`,body:`let polygonStart = featureOffsets[featureOffsetsOffset + index];
  let polygonEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  var ringStart = 0u;
  var ringEnd = 0u;
  if (polygonStart <= polygonEnd && polygonEnd <= POLYGON_COUNT) {
    let first = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let last = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    if (first <= last && last <= RING_COUNT) { ringStart = first; ringEnd = last; }
  }
  featureRings[featureRingsOffset + index * 2u] = ringStart;
  featureRings[featureRingsOffset + index * 2u + 1u] = ringEnd;`})}function F(e,t,n,r,i,a,o){return r.kind===`lines`||h(r)?g(e,t,{operation:n,featureCount:i,geometry:r,minima:a,maxima:o}):_(e,{id:t,operation:n,featureCount:i,source:r,minima:a,maxima:o})}function te(e,n){let{id:r,operation:i,features:a,featureCount:o,prepared:s}=n;if(s){if(!s.isDeclaredIn(e))throw Error(`${r} prepared handle must be added to the graph before the join`);let{storage:t}=s;return{bvh:{nodeMinima:t.nodeMinima,nodeMaxima:t.nodeMaxima,leafIds:t.leafIds,overflow:t.overflow,internalNodeCount:s.leafCapacity-1,nodeCount:2*s.leafCapacity-1,levelCount:Math.log2(s.leafCapacity)+1},nodes:[]}}let c=t(e,`${r}-feature-minima`,`float32x2`,o),l=t(e,`${r}-feature-maxima`,`float32x2`,o),u=[];o>0&&u.push(F(e,`${r}-bounds`,i,a,o,c,l));let d=C(e,r,i,c,l,n.leafCapacity,n.spatialSort,void 0,n.spatialSortCurve);return u.push(...d.nodes),{bvh:d.bvh,nodes:u}}function ne(e,t){let{id:n,capacity:r,queryCount:l,featureCount:u}=t;a(n,[t.writeFeatureRows?void 0:t.featureIds],[t.neighborIds,t.neighborRows,t.neighborCounts,t.neighborDistances,t.overflow]);let d=3+2*r,f=!!(t.neighborFootPoints||t.neighborQueryPoints||t.neighborSegmentIndices),p=Math.floor(e.device.limits.maxStorageBufferBindingSize/4),m=Math.max(d,f?r*T:0),g=t.scratchChunkQueryCount;if(g!==void 0&&(!Number.isSafeInteger(g)||g<E))throw Error(`${n} scratchChunkQueryCount must be an integer at least MINIMUM_SCRATCH_QUERY_COUNT (1)`);let _=Math.floor((p-3)/m),v=Math.min(Math.max(l,1),g??_,_),y=l>v;if(v<1)throw Error(`${n} needs more scratch per query than one binding holds; reduce neighborCount`);let b=v*d,x=b+1;o(e.device,n,`topk`,(v*d+3)*4,`reduce the query count or neighborCount`);let S=[...t.queries.kind===`points`?s(t.queries.points):M(t.queries.geometry),...M(t.features),t.featureIds,t.maxDistance,t.queryIds,t.onAttribute?.left,t.onAttribute?.right,t.neighborIds,t.neighborRows,t.neighborCounts,t.neighborDistances,t.neighborFootPoints,t.neighborQueryPoints,t.neighborSegmentIndices,t.overflow,...t.prepared?Object.values(t.prepared.storage):[]];i(e,n,Object.fromEntries(S.filter(e=>!!(e&&typeof e==`object`&&`rowByteLength`in e)).map((e,t)=>[`nearest view ${t}`,e])));let C=2*t.leafCapacity-1,w=!!(t.exclusive||t.onAttribute);for(let[i,a]of[[`nodeData`,C*5+2*l+(w?2*u:0)],[`BVH node bounds and children`,C*2],[`feature bounds and sorting scratch`,u*2],[`query sorting scratch and bounds`,t.querySort?l*2:0],[`extras`,f?v*r*T:0],[`feature rings`,t.features.kind===`polygons`?u*2:0],[`query rings`,t.queries.kind===`geometry`&&t.queries.geometry.kind===`polygons`?l*2:0],[`query metadata`,t.querySort&&l>=2&&t.queries.kind===`geometry`&&t.queries.geometry.kind===`polygons`?l*2+t.queries.geometry.ringOffsets.length:t.querySort&&l>=2&&t.queries.kind===`geometry`&&t.queries.geometry.kind===`lines`&&h(t.queries.geometry)?t.queries.geometry.featureOffsets.length+t.queries.geometry.lineOffsets.length:0]])o(e.device,n,i,a*4,i===`query metadata`?`reduce query topology rows or disable querySort`:`reduce feature count, query count or neighborCapacity`);return c(n,A(l,r,f,t.queries.kind===`points`?s(t.queries.points).length:1,e.device.limits.maxStorageBufferBindingSize,t.scratchChunkQueryCount,t.querySort)),{stride:d,needsFootPass:f,scratchQueryCount:v,isChunked:y,cursorWord:b,dispatchWord:x}}function re(r,i,a,o,s,c){let l=o.filter(e=>e.length>0).length>1,u=t(r,`${i}-query-order-keys`,`uint32`,s),d=t(r,`${i}-query-order-rows`,`uint32`,s),f=l?t(r,`${i}-query-order-chunks`,`uint32`,s):void 0,p=t(r,`${i}-query-order-sorted-keys`,`uint32`,s),m=t(r,`${i}-query-order-sorted-rows`,`uint32`,s),h=f&&{groupKeys:t(r,`${i}-query-order-group-keys`,`uint32`,s),outputKeys:t(r,`${i}-query-order-output-keys`,`uint32`,s),order:t(r,`${i}-query-order`,`uint32`,s)},g=[],_=0,v=0;for(let[t,n]of o.entries())n.length&&(v=t,g.push(e(r,{id:`${i}-query-keys-${t}`,operation:a,variant:`query-keys-hilbert`,firstRow:_,batchIndex:t,invocationCount:n.length,bindings:[{name:`points`,view:n,type:`f32`,access:`read`},{name:`nodeMinima`,view:c.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:c.nodeMaxima,type:`f32`,access:`read`},{name:`keys`,view:u,type:`u32`,access:`read_write`},{name:`rows`,view:d,type:`u32`,access:`read_write`},...f?[{name:`chunkIds`,view:f,type:`u32`,access:`read_write`}]:[]],declarations:`${x}${b}${S}`,body:`let row = batchFirstRow + index;
  rows[rowsOffset + row] = row;
  ${f?`chunkIds[chunkIdsOffset + row] = batchIndex;`:``}
  let point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  var key = 0xffffffffu;
  if (isFiniteValue(point.x) && isFiniteValue(point.y)) {
    let column = quantizeAxis(point.x, nodeMinima[nodeMinimaOffset], nodeMaxima[nodeMaximaOffset]);
    let rasterRow = quantizeAxis(point.y, nodeMinima[nodeMinimaOffset + 1u], nodeMaxima[nodeMaximaOffset + 1u]);
    key = getHilbertIndex(column, rasterRow);
  }
  keys[keysOffset + row] = key;`}))),_+=n.length;if(g.push(...new n({id:`${i}-query-hilbert-sort`,keys:u,values:d,outputKeys:p,outputValues:m,algorithm:`radix`}).getCommandNodes(r)),!f||!h)return{nodes:g,order:m};let{groupKeys:y,outputKeys:C,order:T}=h;return g.push(e(r,{id:`${i}-query-chunk-keys`,operation:a,variant:`query-chunk-keys`,invocationCount:s,bindings:[{name:`sortedRows`,view:m,type:`u32`,access:`read`},{name:`chunkIds`,view:f,type:`u32`,access:`read`},{name:`groupKeys`,view:y,type:`u32`,access:`read_write`}],body:`groupKeys[groupKeysOffset + index] = chunkIds[chunkIdsOffset + sortedRows[sortedRowsOffset + index]];`})),g.push(...new n({id:`${i}-query-chunk-sort`,keys:y,keyBits:w(v),values:m,outputKeys:C,outputValues:T,algorithm:`radix`}).getCommandNodes(r)),{nodes:g,order:T}}function I(n,i){i.prepared&&(i={...i,features:{...i.prepared.getGeometry(n),sourceIds:i.features.sourceIds}});let{id:a,operation:c,features:g,featureCount:_,queryCount:b,neighborCount:x,capacity:S,sphereRadius:C}=i,{stride:w,needsFootPass:E,scratchQueryCount:D,isChunked:O,cursorWord:k,dispatchWord:A}=ne(n,i),j=i.querySort&&b>1,M=C!==void 0,I=M?r(Math.fround(C)):``,L=[],{bvh:R,nodes:ie}=te(n,{id:a,operation:c,features:g,featureCount:_,leafCapacity:i.leafCapacity,spatialSort:i.spatialSort,spatialSortCurve:i.spatialSortCurve,prepared:i.prepared});L.push(...ie);let z=!!(i.exclusive||i.onAttribute),B=R.nodeCount*5,V=B+2*b,H=t(n,`${a}-node-data`,`uint32`,V+(z?2*_:0));if(L.push(e(n,{id:`${a}-node-data`,operation:c,variant:`node-data`,bindings:[{name:`nodeMinima`,view:R.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:R.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:R.leafIds,type:`u32`,access:`read`},{name:`nodeData`,view:H,type:`u32`,access:`read_write`}],invocationCount:R.nodeCount,declarations:`const INTERNAL_NODE_COUNT: u32 = ${R.internalNodeCount}u;
const NO_FEATURE: u32 = 0xffffffffu;`,body:`let base = nodeDataOffset + index * 5u;
  nodeData[base] = bitcast<u32>(nodeMinima[nodeMinimaOffset + index * 2u]);
  nodeData[base + 1u] = bitcast<u32>(nodeMinima[nodeMinimaOffset + index * 2u + 1u]);
  nodeData[base + 2u] = bitcast<u32>(nodeMaxima[nodeMaximaOffset + index * 2u]);
  nodeData[base + 3u] = bitcast<u32>(nodeMaxima[nodeMaximaOffset + index * 2u + 1u]);
  nodeData[base + 4u] = select(NO_FEATURE, leafIds[leafIdsOffset + index - INTERNAL_NODE_COUNT], index >= INTERNAL_NODE_COUNT);`})),z){let t=[{name:`nodeData`,view:H,type:`u32`,access:`read_write`}],r=[[`queryIds`,i.exclusive?i.queryIds:void 0],[`featureIds`,i.exclusive?i.featureIds:void 0],[`queryKeys`,i.onAttribute?.left],[`featureKeys`,i.onAttribute?.right]];for(let[e,n]of r)n&&t.push({name:e,view:n,type:`u32`,access:`read`});let o=(e,t)=>r.find(([t,n])=>t===e&&n)?`${e}[${e}Offset + index]`:t;L.push(e(n,{id:`${a}-filter`,operation:c,variant:`filter`,bindings:t,invocationCount:Math.max(b,_,1),declarations:`const QUERY_COUNT: u32 = ${b}u;
const FEATURE_COUNT: u32 = ${_}u;`,body:`if (index < QUERY_COUNT) {
    let base = nodeDataOffset + ${B}u + index * 2u;
    nodeData[base] = ${o(`queryIds`,`index`)};
    nodeData[base + 1u] = ${o(`queryKeys`,`0u`)};
  }
  if (index < FEATURE_COUNT) {
    let base = nodeDataOffset + ${V}u + index * 2u;
    nodeData[base] = ${o(`featureIds`,`index`)};
    nodeData[base + 1u] = ${o(`featureKeys`,`0u`)};
  }`}))}let U;g.kind===`polygons`&&i.prepared?U=i.prepared.storage.featureRings:g.kind===`polygons`&&(U=t(n,`${a}-feature-rings`,`uint32x2`,_),_>0&&L.push(P(n,`${a}-feature-rings`,c,g,U)));let W=i.queries.kind===`geometry`?i.queries.geometry:void 0,G;W?.kind===`polygons`&&(G=t(n,`${a}-query-rings`,`uint32x2`,b),b>0&&L.push(P(n,`${a}-query-rings`,c,W,G)));let K=t(n,`${a}-topk`,`uint32`,D*w+3),q=[{name:`topk`,view:K,type:`u32`,access:`read_write`},{name:`overflow`,view:i.overflow,type:`u32`,access:`read_write`},{name:`bvhOverflow`,view:R.overflow,type:`u32`,access:`read`}];i.maxDistance&&q.push({name:`maxDistance`,view:i.maxDistance,type:`f32`,access:`read`});let J=`// A NaN, negative or infinite maxDistance sets a reserved finite rank that matches nothing.
    ${i.maxDistance?`let limit = maxDistance[maxDistanceOffset];
    var bound = NEAREST_INVALID_DISTANCE;
    if (limit >= 0.0 && limit <= FLOAT32_MAXIMUM) { bound = ${M?`// Canonicalize negative zero before storing the central-angle rank.
    abs(limit / SPHERE_RADIUS)`:`abs(limit)`}; }`:`let bound = NEAREST_NO_DISTANCE;`}
    topk[header] = 0u;
    topk[header + 1u] = 0u;
    topk[header + 2u] = bitcast<u32>(bound);`,Y=`${p}
const FLOAT32_MAXIMUM: f32 = 3.402823466e+38;
const STRIDE: u32 = ${w}u;${M?`\nconst SPHERE_RADIUS: f32 = ${I};`:``}`;O?L.push(e(n,{id:`${a}-clear-overflow`,operation:c,variant:`clear-overflow`,bindings:q.filter(e=>e.name.endsWith(`verflow`)),invocationCount:1,body:`overflow[overflowOffset] = bvhOverflow[bvhOverflowOffset];`})):L.push(e(n,{id:`${a}-clear`,operation:c,variant:M?`clear-great-circle`:`clear`,bindings:q,invocationCount:Math.max(b,1),declarations:`${Y}
const QUERY_COUNT: u32 = ${b}u;`,body:`if (index == 0u) { overflow[overflowOffset] = bvhOverflow[bvhOverflowOffset]; }
  if (index < QUERY_COUNT) {
    let header = topkOffset + index * STRIDE;
    ${J}
  }`}));let X=[];if(i.queries.kind===`points`){let e=s(i.queries.points),t=j&&e.some(e=>e.length>1)?re(n,a,c,e,b,R):void 0;t&&L.push(...t.nodes);let r=0;for(let[o,s]of e.entries()){if(s.length>0){let e={kind:`points`,positions:s},c=t?n.createDataView(t.order.buffer,{format:`uint32`,byteOffset:r*4,length:s.length}):void 0;X.push({chunkId:v(a,i.queries.points,o),side:{prefix:`q`,kind:`points`,vertexCount:s.length},bindings:N(`q`,e,void 0),count:s.length,firstRow:r,kind:`points`,order:c})}r+=s.length}}else if(b>0){let r=i.queries.geometry,s={prefix:`q`,kind:r.kind,vertexCount:ee(r),partCount:h(r)?r.kind===`points`?r.positions.length:r.lineOffsets.length-1:void 0},l=N(`q`,r,G),u;if(j){if(r.kind===`polygons`){let i=b*2;o(n.device,a,`query metadata`,(i+r.ringOffsets.length)*4,`reduce the polygon query count or disable querySort`);let u=t(n,`${a}-query-metadata`,`uint32`,i+r.ringOffsets.length);L.push(e(n,{id:`${a}-query-metadata`,operation:c,variant:`query-metadata`,bindings:[{name:`featureRings`,view:G,type:`u32`,access:`read`},{name:`ringOffsets`,view:r.ringOffsets,type:`u32`,access:`read`},{name:`metadata`,view:u,type:`u32`,access:`read_write`}],invocationCount:u.length,body:`if (index < ${i}u) {
    metadata[metadataOffset + index] = featureRings[featureRingsOffset + index];
  } else {
    metadata[metadataOffset + index] = ringOffsets[ringOffsetsOffset + index - ${i}u];
  }`})),s.packedRingOffsetsBase=i,l=[{name:`qPositions`,view:r.positions,type:`f32`,access:`read`},{name:`qFeatureRings`,view:u,type:`u32`,access:`read`}]}else if(r.kind===`lines`&&h(r)){let i=r.featureOffsets.length;o(n.device,a,`multipart query metadata`,(i+r.lineOffsets.length)*4,`reduce query parts or disable querySort`);let u=t(n,`${a}-query-metadata`,`uint32`,i+r.lineOffsets.length);L.push(e(n,{id:`${a}-query-metadata`,operation:c,variant:`multipart-query-metadata`,bindings:[{name:`featureOffsets`,view:r.featureOffsets,type:`u32`,access:`read`},{name:`lineOffsets`,view:r.lineOffsets,type:`u32`,access:`read`},{name:`metadata`,view:u,type:`u32`,access:`read_write`}],invocationCount:u.length,body:`if (index < ${i}u) { metadata[metadataOffset + index] = featureOffsets[featureOffsetsOffset + index]; }
  else { metadata[metadataOffset + index] = lineOffsets[lineOffsetsOffset + index - ${i}u]; }`})),s.packedRingOffsetsBase=i,l=[{name:`qPositions`,view:r.positions,type:`f32`,access:`read`},{name:`qFeatureOffsets`,view:u,type:`u32`,access:`read`}]}let i=t(n,`${a}-query-minima`,`float32x2`,b),d=t(n,`${a}-query-maxima`,`float32x2`,b),f=t(n,`${a}-query-centers`,`float32x2`,b);L.push(F(n,`${a}-query-bounds`,c,r,b,i,d),e(n,{id:`${a}-query-centers`,operation:c,variant:`query-centers`,bindings:[{name:`minima`,view:i,type:`f32`,access:`read`},{name:`maxima`,view:d,type:`f32`,access:`read`},{name:`centers`,view:f,type:`u32`,access:`read_write`}],invocationCount:b,body:`let minimum = vec2f(minima[minimaOffset + index * 2u], minima[minimaOffset + index * 2u + 1u]);
  let maximum = vec2f(maxima[maximaOffset + index * 2u], maxima[maximaOffset + index * 2u + 1u]);
  // Halve before adding to avoid overflow for large finite bounds. Empty bounds sort last.
  let center = minimum * 0.5 + maximum * 0.5;
  let valid = all(minimum <= maximum);
  centers[centersOffset + index * 2u] = select(0x7fc00000u, bitcast<u32>(center.x), valid);
  centers[centersOffset + index * 2u + 1u] = select(0x7fc00000u, bitcast<u32>(center.y), valid);`}));let p=y(n,{id:`${a}-order`,operation:c,points:f,bvh:R});L.push(...p.nodes),u=p.order}X.push({chunkId:a,side:s,bindings:l,count:b,firstRow:0,kind:r.kind,order:u})}let Z={prefix:`r`,kind:g.kind,vertexCount:ee(g),partCount:h(g)?g.kind===`points`?g.positions.length:g.lineOffsets.length-1:void 0},ae=N(`r`,g,U),oe={name:`nodeData`,view:H,type:`u32`,access:`read`},Q=e=>({name:`topk`,view:K,type:`u32`,access:e}),se=R.levelCount+2;E&&o(n.device,a,`extras`,D*S*T*4,`reduce the query count or neighborCount, or omit the neighbor foot-point outputs`);let $=E?t(n,`${a}-extras`,`uint32`,D*S*T):void 0,ce=(t,r,a,o)=>{let s=a?o:void 0,l=a&&j,u=s?[{name:`queryOrder`,view:s,type:`u32`,access:`read`}]:[],d=[Q(`read`),{name:`neighborIds`,view:i.neighborIds,type:`u32`,access:`read_write`},{name:`neighborCounts`,view:i.neighborCounts,type:`u32`,access:`read_write`},{name:`overflow`,view:i.overflow,type:`atomic<u32>`,access:`read_write`}];i.neighborRows&&d.push({name:`neighborRows`,view:i.neighborRows,type:`u32`,access:`read_write`}),i.featureIds&&!i.writeFeatureRows&&d.push({name:`featureIds`,view:i.featureIds,type:`u32`,access:`read`}),i.neighborDistances&&d.push({name:`neighborDistances`,view:i.neighborDistances,type:`f32`,access:`read_write`});let f=a?`let query = index / CAPACITY;
  let slot = index % CAPACITY;
  let position = topk[topkOffset + CURSOR_WORD] + query;
  if (position >= CHUNK_QUERY_COUNT) { return; }
  let localQuery = ${s?`queryOrder[queryOrderOffset + position] - CHUNK_FIRST_ROW`:`position`};
  let row = CHUNK_FIRST_ROW + localQuery;
  let outputIndex = row * CAPACITY + slot;`:`let query = index / CAPACITY;
  let slot = index % CAPACITY;
  let row = query;
  let outputIndex = index;`;if(L.push(e(n,{id:`${t}-columns`,operation:c,variant:`${M?`columns-great-circle`:`columns`}${l?`-ordered`:``}`,bindings:[...d,...u],invocationCount:r*S,declarations:`${p}
const CAPACITY: u32 = ${S}u;
const STRIDE: u32 = ${w}u;
const NO_FEATURE: u32 = 0xffffffffu;${M?`\nconst SPHERE_RADIUS: f32 = ${I};`:``}${a?`\nconst CURSOR_WORD: u32 = ${k}u;
`:``}`,body:`let CHUNK_FIRST_ROW = topk[topkOffset + ${A}u];
  let CHUNK_QUERY_COUNT = topk[topkOffset + ${A+1}u];
  ${f}
  let header = topkOffset + query * STRIDE;
  let count = topk[header];
  if (slot == 0u) {
    neighborCounts[neighborCountsOffset + row] = count;
    if (topk[header + 1u] != 0u) { atomicOr(&overflow[overflowOffset], 1u); }
  }
  var featureRow = NO_FEATURE;
  var featureId = NO_FEATURE;
  var distance = -1.0;
  if (slot < count) {
    featureRow = topk[header + 3u + slot * 2u];
    featureId = featureRow;
    ${i.featureIds&&!i.writeFeatureRows?`featureId = featureIds[featureIdsOffset + featureId];`:``}
    distance = ${M?`bitcast<f32>(topk[header + 4u + slot * 2u]) * SPHERE_RADIUS`:`decodeNearestDistance(bitcast<f32>(topk[header + 4u + slot * 2u]))`};
  }
  neighborIds[neighborIdsOffset + outputIndex] = featureId;
  ${i.neighborRows?`neighborRows[neighborRowsOffset + outputIndex] = featureRow;`:``}
  ${i.neighborDistances?`neighborDistances[neighborDistancesOffset + outputIndex] = distance;`:``}`})),$){let o=[Q(`read`),{name:`extras`,view:$,type:`u32`,access:`read`}];i.neighborFootPoints&&o.push({name:`footPoints`,view:i.neighborFootPoints,type:`u32`,access:`read_write`}),i.neighborQueryPoints&&o.push({name:`queryPoints`,view:i.neighborQueryPoints,type:`u32`,access:`read_write`}),i.neighborSegmentIndices&&o.push({name:`segmentIndices`,view:i.neighborSegmentIndices,type:`u32`,access:`read_write`}),L.push(e(n,{id:`${t}-foot-columns`,operation:c,variant:l?`foot-columns-ordered`:`foot-columns`,bindings:[...o,...u],invocationCount:r*S,declarations:`const CAPACITY: u32 = ${S}u;
const STRIDE: u32 = ${w}u;
const NO_SEGMENT: u32 = 0xffffffffu;${a?`\nconst CURSOR_WORD: u32 = ${k}u;
`:``}`,body:`let CHUNK_FIRST_ROW = topk[topkOffset + ${A}u];
  let CHUNK_QUERY_COUNT = topk[topkOffset + ${A+1}u];
  ${f}
  let valid = slot < topk[topkOffset + query * STRIDE];
  let source = extrasOffset + index * ${T}u;
  ${i.neighborFootPoints?`// Unused slots hold a quiet NaN so a missing neighbor is never mistaken for the origin.
  footPoints[footPointsOffset + outputIndex * 2u] = select(0x7fc00000u, extras[source], valid);
  footPoints[footPointsOffset + outputIndex * 2u + 1u] = select(0x7fc00000u, extras[source + 1u], valid);`:``}
  ${i.neighborQueryPoints?`queryPoints[queryPointsOffset + outputIndex * 2u] = select(0x7fc00000u, extras[source + 3u], valid);
  queryPoints[queryPointsOffset + outputIndex * 2u + 1u] = select(0x7fc00000u, extras[source + 4u], valid);`:``}
  ${i.neighborSegmentIndices?`segmentIndices[segmentIndicesOffset + outputIndex] = select(NO_SEGMENT, extras[source + 2u], valid);`:``}`}))}},le=(t,r,a,o)=>{let s=t.order?[{name:`queryOrder`,view:t.order,type:`u32`,access:`read`}]:[],p=m({ties:i.ties,neighborCount:x,capacity:S,featureCount:_,internalNodeCount:R.internalNodeCount,stackSize:se,dispatchWord:A,scratchChunk:o?{cursorWord:k}:void 0,queryOrder:!!t.order,queryKind:t.kind,greatCircle:M,filter:z?{exclusive:!!i.exclusive,onAttribute:!!i.onAttribute,queryBase:B,featureBase:V}:void 0}),h=`${M?u:d}${f(t.side)}${f(Z)}${l(t.side,Z,M)}`;L.push(e(n,{id:`${r}-traverse`,operation:c,variant:`traverse-${t.kind}-${g.kind}${M?`-great-circle`:``}${j?`-ordered`:``}`,bindings:[...t.bindings,oe,...ae,Q(`read_write`),...s],invocationCount:a,declarations:`${h}${p.declarations}`,body:p.body})),$&&L.push(e(n,{id:`${r}-foot-points`,operation:c,variant:`foot-${t.kind}-${g.kind}${M?`-great-circle`:``}${o&&j?`-ordered`:``}`,bindings:[...t.bindings,...ae,Q(`read`),{name:`extras`,view:$,type:`u32`,access:`read_write`},...o?s:[]],invocationCount:a,declarations:`${h}
const CAPACITY: u32 = ${S}u;
const STRIDE: u32 = ${w}u;${o?`\nconst CURSOR_WORD: u32 = ${k}u;
`:``}`,body:`let CHUNK_FIRST_ROW = topk[topkOffset + ${A}u];
  let CHUNK_QUERY_COUNT = topk[topkOffset + ${A+1}u];
  ${o?`let position = topk[topkOffset + CURSOR_WORD] + index;
  if (position >= CHUNK_QUERY_COUNT) { return; }
  let localQuery = ${t.order?`queryOrder[queryOrderOffset + position] - CHUNK_FIRST_ROW`:`position`};
  let row = index;`:`if (index >= CHUNK_QUERY_COUNT) { return; }
  let localQuery = index;
  let row = CHUNK_FIRST_ROW + localQuery;`}
  let header = topkOffset + row * STRIDE;
  let count = topk[header];
  for (var slot = 0u; slot < count; slot++) {
    let result = pairResult(localQuery, topk[header + 3u + slot * 2u]);
    let output = extrasOffset + (row * CAPACITY + slot) * ${T}u;
    extras[output] = bitcast<u32>(result.foot.x);
    extras[output + 1u] = bitcast<u32>(result.foot.y);
    extras[output + 2u] = result.segment;
    extras[output + 3u] = bitcast<u32>(result.queryFoot.x);
    extras[output + 4u] = bitcast<u32>(result.queryFoot.y);
  }`}))};L.push(e(n,{id:`${a}-initialize-dispatch`,operation:c,variant:`initialize-dispatch`,bindings:[Q(`read_write`)],invocationCount:1,body:`topk[topkOffset + ${A}u] = 0u;
  topk[topkOffset + ${A+1}u] = 0u;`}));let ue=t=>{let r=i.queries.kind===`points`?t.bindings[0].view:i.queries.geometry.kind===`lines`?i.queries.geometry.lineOffsets:i.queries.geometry.featureOffsets,a=i.queries.kind===`points`?2:1,o=i.queries.kind===`points`?0:1;L.push(e(n,{id:`${t.chunkId}-dispatch`,operation:c,variant:`dispatch-parameters`,bindings:[Q(`read_write`),{name:`queryShape`,view:r,type:`u32`,access:`read`}],invocationCount:1,body:`topk[topkOffset + ${A}u] += topk[topkOffset + ${A+1}u];
  topk[topkOffset + ${A+1}u] = (arrayLength(&queryShape) - queryShapeOffset) / ${a}u - ${o}u;`}))};if(!O){for(let e of X)ue(e),le(e,e.chunkId,e.count);return b>0&&ce(a,b),{nodes:L,bvh:R}}for(let t of X){ue(t);let r=Math.ceil(t.count/D),i={firstRow:t.firstRow,queryCount:t.count};L.push(e(n,{id:`${t.chunkId}-reset-cursor`,operation:c,variant:`reset-cursor`,bindings:[Q(`read_write`)],invocationCount:1,declarations:`const CURSOR_WORD: u32 = ${k}u;`,body:`topk[topkOffset + CURSOR_WORD] = 0u;`}));for(let a=0;a<r;a++){let o=Math.min(D,t.count-a*D),s=`${t.chunkId}-scratch-${a}`;L.push(e(n,{id:`${s}-clear`,operation:c,variant:M?`clear-chunk-great-circle`:`clear-chunk`,bindings:q.filter(e=>e.name===`topk`||e.name===`maxDistance`),invocationCount:o,declarations:`${Y}
const CURSOR_WORD: u32 = ${k}u;
`,body:`let CHUNK_QUERY_COUNT = topk[topkOffset + ${A+1}u];
  if (topk[topkOffset + CURSOR_WORD] + index < CHUNK_QUERY_COUNT) {
    let header = topkOffset + index * STRIDE;
    ${J}
  }`})),le(t,s,o,i),ce(s,o,i,t.order),a<r-1&&L.push(e(n,{id:`${s}-advance-cursor`,operation:c,variant:`advance-cursor`,bindings:[Q(`read_write`)],invocationCount:1,declarations:`const CURSOR_WORD: u32 = ${k}u;
const SCRATCH_QUERY_COUNT: u32 = ${D}u;`,body:`topk[topkOffset + CURSOR_WORD] = topk[topkOffset + CURSOR_WORD] + SCRATCH_QUERY_COUNT;`}))}}return{nodes:L,bvh:R}}export{I as a,M as i,A as n,ne as o,j as r,te as t};