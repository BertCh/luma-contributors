import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,O as r,_ as i,d as a,j as o,s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as l}from"./neighbor-search-limits-BPUDTbOE.js";import{a as u,c as d,d as f,i as p,l as m,n as h,o as g,r as ee,s as _,t as v,u as y}from"./neighbor-search-kernels-iCBiohWU.js";import{a as b,o as x}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as S}from"./spatial-statistics-writable-dispatches-sx6Zbbgy.js";import{l as C,t as w}from"./spatial-weights-PUAK1p6Y.js";import{b as T,h as te}from"./spatial-context-DmS4L1rK.js";import{n as E}from"./temporal-context-xddVhAJD.js";import{r as ne}from"./scan-total-B7xJNn_n.js";import{d as D,h as re}from"./construction-snapshot-DoJVhTks.js";import{t as ie}from"./gpu-scan-DYqXBYCv.js";import{t as O}from"./common-BvC4CAOY.js";import{s as k,u as ae}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as oe}from"./nearest-nodes-wXXp0eWW.js";import{n as se,t as ce}from"./point-neighbor-grid-index-VRPoS6gn.js";import{n as le}from"./gpu-spatial-weights-transform-BYNJZ3hr.js";var A=`modules/analysis/src/gpu-spatial-analysis/neighbor-search/gpu-neighbor-search.ts`,j={package:`@luma-contributors/analysis/gpu-spatial-analysis`,exportName:`GPUNeighborSearch`},M=`Grid and BVH preserve exact neighbor selection; capacity truncation may retain different neighbors in the cut row.`,N=Object.freeze([{name:`auto-grid`,kind:`auto-crossover`,quantity:`searchStructure`,unit:`elements`,conditionExpression:`searchStructure omitted or auto => grid; explicit bvh => bvh`,appliesWhen:`all shapes; bvh requires planar coordinates and no times`,scope:`domain`,alternative:`explicit planar bvh without times`,accuracyImplications:M,planner:j,source:A},{name:`gridSize cells`,kind:`allocation`,quantity:`gridSize[0] * gridSize[1] * timeBucketCount`,unit:`bytes`,byteExpression:`(gridSize[0] * gridSize[1] * timeBucketCount + 1) * 4 <= maxStorageBufferBindingSize`,appliesWhen:`all routes, including explicit bvh (preserves existing grid admission)`,scope:`binding`,alternative:`reduce gridSize or timeBucketCount`,accuracyImplications:M,planner:j,source:A},{name:`k-nearest lists`,kind:`allocation`,quantity:`queryRowCount * neighborCount`,unit:`bytes`,byteExpression:`queryRowCount * neighborCount * 4 <= maxStorageBufferBindingSize`,appliesWhen:`mode knn; one binding each for IDs and distances`,scope:`binding`,alternative:`lower neighborCount or split query rows`,accuracyImplications:`Lowering neighborCount changes the requested neighborhood; splitting queries preserves it.`,planner:j,source:A},{name:`knn`,kind:`hard-limit`,quantity:`neighborCount`,unit:`rows`,maximum:256,appliesWhen:`mode knn; required, ignored in radius mode`,scope:`output`,alternative:`radius`,accuracyImplications:`Radius selects by distance rather than a fixed neighbor count.`,planner:j,source:A},{name:`time buckets`,kind:`hard-limit`,quantity:`timeBucketCount`,unit:`elements`,maximum:l,appliesWhen:`times supplied; defaults to 1`,scope:`domain`,alternative:`reduce timeBucketCount`,accuracyImplications:`Temporal bucket sizing changes traversal, not the selected time window.`,planner:j,source:A},{name:`grid records`,kind:`allocation`,quantity:`target and separately indexed query records`,unit:`bytes`,byteExpression:`max(targetRowCount, separateQueryIndex ? queryRowCount : 0) * (hasTimes ? 4 : 3) * 4 <= min(maxBufferSize,maxStorageBufferBindingSize)`,appliesWhen:`selected grid route; separate query index for a cross join or query mask`,scope:`binding`,alternative:`split query rows; split target domains only when the neighborhood permits it`,accuracyImplications:M,planner:j,source:A},{name:`bvh records`,kind:`allocation`,quantity:`power-of-two padded BVH nodes`,unit:`bytes`,byteExpression:`(2 * max(2, nextPowerOfTwo(targetRowCount)) - 1) * 5 * 4 <= min(maxBufferSize,maxStorageBufferBindingSize)`,appliesWhen:`selected bvh route; node bounds/children and sorted feature records also checked by the planner`,scope:`binding`,alternative:`grid`,accuracyImplications:M,planner:j,source:A}]);function P(t,n=`auto`,r=`planar`,i=!1){return e(t,[`auto`,`grid`,`bvh`].includes(n),`searchStructure must be auto, grid or bvh; received ${String(n)}`),e(t,r===`planar`||r===`longitude-latitude`,`coordinateSpace received ${r}; expected planar or longitude-latitude`),e(t,n!==`bvh`||r===`planar`,`searchStructure 'bvh' supports planar positions only; received ${r}; use grid`),e(t,n!==`bvh`||!i,`times need searchStructure 'grid' or 'auto'; received ${n}`),n===`bvh`?`bvh`:`grid`}function ue(t,n){let r=`GPUNeighborSearch.getExecutionPlan`;e(r,t.mode===`knn`||t.mode===`radius`,`mode received ${String(t.mode)}; expected knn or radius`);let o=P(r,t.searchStructure,t.coordinateSpace,t.hasTimes);i(r,`targetRowCount`,t.targetRowCount,1,2**31-1);let s=t.queryRowCount??t.targetRowCount;i(r,`queryRowCount`,s,1,2**31-1);for(let e of[0,1])i(r,`gridSize[${e}]`,t.gridSize[e],1,2**53-1);let c=t.hasTimes?t.timeBucketCount??1:1;e(r,!!t.hasTimes||t.timeBucketCount===void 0,`timeBucketCount received ${String(t.timeBucketCount)}; timeBucketCount needs times`),i(r,`timeBucketCount`,c,1,l);let u=t.mode===`knn`?t.neighborCount??NaN:1;t.mode===`knn`&&i(r,`neighborCount`,u,1,256);let d=Math.min(n.maxStorageBufferBindingSize,n.maxBufferSize),f=t.gridSize[0]*t.gridSize[1]*c,p=t.mode===`knn`?s*u:0,m=c>1?3:2,h=t.hasTimes?4:3,g=t.hasQueryPositions??s!==t.targetRowCount;e(r,g||s===t.targetRowCount,`queryRowCount must equal targetRowCount without query positions; received ${s} and ${t.targetRowCount}`);let ee=!g&&!t.hasQueryMask,_=o===`bvh`?Math.max(2,a(t.targetRowCount)):0,v=o===`bvh`?2*_-1:0,y=[{name:`gridPositions`,byteLength:t.targetRowCount*m*4},{name:`query counts and starts (each)`,byteLength:s*4},...o===`grid`?[{name:`sortedTargets`,byteLength:t.targetRowCount*h*4},...ee?[]:[{name:`sortedQueries`,byteLength:s*h*4},{name:`queryGridPositions`,byteLength:s*m*4}]]:[{name:`BVH nodeData`,byteLength:v*5*4},{name:`BVH minima, maxima and children (each)`,byteLength:v*8},{name:`BVH leafIds`,byteLength:_*4},{name:`BVH feature and sorted bounds (each)`,byteLength:t.targetRowCount*8}],...t.includeInvalidCount?[{name:`invalid flags and starts (each)`,byteLength:(t.targetRowCount+(g?s:0))*4}]:[],...t.distanceCapacity===void 0?[]:[{name:`distance scratch`,byteLength:t.distanceCapacity*4}]],b=[{...N[1],maximum:d,received:(f+1)*4,satisfied:(f+1)*4<=d},...t.mode===`knn`?[{...N[2],maximum:d,received:p*4,satisfied:p*4<=d}]:[],...y.map(({name:e,byteLength:t})=>({name:e,kind:`allocation`,quantity:e,unit:`bytes`,appliesWhen:`selected ${o} route`,scope:`binding`,accuracyImplications:M,planner:j,source:A,maximum:d,received:t,satisfied:Number.isSafeInteger(t)&&t>=0&&t<=d,byteExpression:`${e} <= min(maxStorageBufferBindingSize,maxBufferSize)`}))];return{route:o,feasible:b.every(e=>e.satisfied),constraints:b,accuracyImplications:[M],gridCellCount:f,gridDimension:m,recordWords:h,nearestListLength:p,bvhLeafCapacity:_,bvhNodeCount:v,bindingRequirements:y}}function F(e,t,n){let r=t.invocationCount,i=O(r,1,n??r);if(i>=r)return[k(e,t)];let a=[];for(let n=0;n<r;n+=i)a.push(k(e,{...t,id:`${t.id}-tile-${n}`,invocationCount:Math.min(i,r-n),constants:{...t.constants,TILE_ROW_BASE:n},declarations:`override TILE_ROW_BASE: u32;\n${t.declarations??``}`,body:`{ let index = index + TILE_ROW_BASE;\n${t.body}\n}`}));return a}var I=`GPUNeighborSearch`;function de(i,a){let{id:o,props:c}=i,{positions:l,queryPositions:b,parameters:x,gridSize:S,output:C,mode:w}=c;n(o,a,[l,b,c.mask,c.queryMask,x,c.times,c.queryTimes,C.offsets,C.neighbors,C.weights,C.distances,C.status.overflow,C.status.candidateOverflow,C.status.requiredCount,C.status.invalidCount,C.neighborCounts]);let{times:T}=c,E=T?c.timeBucketCount??1:1,O=T?{bucketCount:E}:void 0,A=E>1,j=ue({mode:w,searchStructure:i.searchStructure,coordinateSpace:i.spatialContext.coordinateSpace,hasTimes:!!T,targetRowCount:l.length,queryRowCount:i.getQueryRows(),hasQueryPositions:!!b,hasQueryMask:!!c.queryMask,includeInvalidCount:!!C.status.invalidCount,distanceCapacity:C.distances?void 0:C.neighbors.length,gridSize:S,timeBucketCount:T?E:void 0,neighborCount:c.neighborCount},a.device.limits);for(let t of j.constraints)e(o,t.satisfied,`${t.name} needs ${t.received} bytes, above the device limit of ${t.maximum}; reduce rows, grid size or neighborCount, or use smaller independent queries`);let M=j.gridCellCount;r(o,`gridSize cells`,M,s(a.device));let N=l.length,P=i.getQueryRows(),de=C.neighbors.length;C.status.candidateOverflow&&t(a.device,o,`output.status.candidateOverflow`,re(C.status.candidateOverflow).size,`use a smaller packed status view`);let L=c.neighborCount??1;w===`knn`&&t(a.device,o,`k-nearest lists`,j.nearestListLength*4,`lower neighborCount or the query row count`);let{spatialContext:fe}=i,R=fe.coordinateSpace===`longitude-latitude`,pe=te(fe),z=`${y(w,S,pe,O)}
${ce}
${O?`fn getGridUnitTime(lattice: Lattice, time: f32) -> f32 {
  // The grid drops a coordinate above 1, and float32 rounding can put the latest time there.
  return min(1.0, (time - lattice.minimumTime) / (lattice.timeBucketWidth * f32(TIME_BUCKETS)));
}`:``}`,me=R?_:f,B=!!b,he=b?[{name:`queryPositions`,view:b,type:`f32`,access:`read`}]:[],V=j.recordWords,ge=c.queryTimes??T,H=e=>{let t=e===`times`?T:ge;return t?[{name:e,view:t,type:`f32`,access:`read`}]:[]},U=(e,t)=>`${e}[${e}Offset + ${t}]`,_e=B?`queryTimes`:`times`,ve=H(_e),ye=B?`isCrossJoinQueryInBounds`:`isPointInBounds`,be=B?`isCrossJoinQueryValid`:`isPointValid`,xe=e=>B?`isCrossJoinQueryTimeInBounds(${U(_e,e)})`:`isTimeInBounds(lattice, ${U(_e,e)})`,Se=e=>T?` && ${xe(e)}`:``,W=B?`queryPositions`:`positions`,G=e=>`let x = ${W}[${W}Offset + ${e} * 2u];
  let y = ${W}[${W}Offset + ${e} * 2u + 1u];`,K=B?`true`:`neighbor != queryIndex`,q=c.queryMask??(B?void 0:c.mask),J=!B&&!c.queryMask,Y=j.route===`bvh`,X=!Y,Ce=e=>X?e:1,we=j.gridDimension,Te=A?`float32x3`:`float32x2`,Ee=D(a,`${o}-grid-positions`,Te,N),De=A?[S[0],S[1],E]:[S[0],S[1]],Oe=X?se(a,{id:o,positions:Ee,gridSize:De,rowCount:N}):void 0,ke=Oe?.cellOffsets??D(a,`${o}-cell-offsets`,`uint32`,1),Ae=Oe?.sortedRows??D(a,`${o}-sorted-rows`,`uint32`,1),je=Oe?.gridCount??D(a,`${o}-grid-count`,`uint32`,1),Me=D(a,`${o}-sorted-targets`,`uint32`,Ce(N*V)),Z=C.neighborCounts??D(a,`${o}-counts`,`uint32`,P),Ne=D(a,`${o}-starts`,`uint32`,P),Pe=C.distances??D(a,`${o}-distances`,`float32`,de),Fe=Ae,Ie=J?Me:D(a,`${o}-sorted-queries`,`uint32`,Ce(P*V)),Le=je,Q=[...C.status.candidateOverflow?[k(a,{id:`${o}-candidate-status`,operation:I,invocationCount:1,bindings:[{name:`candidateOverflow`,view:C.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`candidateOverflow[candidateOverflowOffset] = 0u;`})]:[],k(a,{id:`${o}-grid-positions`,operation:I,variant:`grid-positions`,bindings:[{name:`positions`,view:l,type:`f32`,access:`read`},{name:`parameters`,view:x,type:`f32`,access:`read`},...c.mask?[{name:`mask`,view:c.mask,type:`u32`,access:`read`}]:[],...H(`times`),{name:`gridPositions`,view:Ee,type:`f32`,access:`read_write`}],invocationCount:N,declarations:z,body:`let lattice = readLattice();
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let included = ${c.mask?`mask[maskOffset + index] != 0u`:`true`} && isPointValid(lattice, x, y)${T?` && isTimeInBounds(lattice, ${U(`times`,`index`)})`:``};
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${X?`let unit = getGridUnitPosition(lattice, x, y);`:`let unit = vec2f(x, y);`}
  gridPositions[gridPositionsOffset + index * ${we}u] = select(invalid, unit.x, included);
  gridPositions[gridPositionsOffset + index * ${we}u + 1u] = select(invalid, unit.y, included);${A?`
  gridPositions[gridPositionsOffset + index * 3u + 2u] = select(invalid, getGridUnitTime(lattice, ${U(`times`,`index`)}), included);`:``}`}),...Oe?.nodes??[],k(a,{id:`${o}-query-valid`,operation:I,variant:`query-valid`,bindings:[...B?he:[{name:`positions`,view:l,type:`f32`,access:`read`}],{name:`parameters`,view:x,type:`f32`,access:`read`},...q?[{name:`queryMask`,view:q,type:`u32`,access:`read`}]:[],...ve,{name:`counts`,view:Z,type:`u32`,access:`read_write`}],invocationCount:P,declarations:z,body:`let lattice = readLattice();
  ${G(`index`)}
  let included = ${q?`queryMask[queryMaskOffset + index] != 0u`:`true`};
  counts[countsOffset + index] = select(0u, 1u, included && ${be}(lattice, x, y)${Se(`index`)});`})];if(X&&!J){let e=D(a,`${o}-query-grid-positions`,Te,P),t=se(a,{id:`${o}-query`,positions:e,gridSize:De,rowCount:P});Q.push(k(a,{id:`${o}-query-grid-positions`,operation:I,variant:`query-grid-positions`,bindings:[...B?he:[{name:`positions`,view:l,type:`f32`,access:`read`}],{name:`parameters`,view:x,type:`f32`,access:`read`},...q?[{name:`queryMask`,view:q,type:`u32`,access:`read`}]:[],...ve,{name:`queryGridPositions`,view:e,type:`f32`,access:`read_write`}],invocationCount:P,declarations:z,body:`let lattice = readLattice();
  ${G(`index`)}
  let included = ${q?`queryMask[queryMaskOffset + index] != 0u`:`true`} && ${be}(lattice, x, y)${Se(`index`)};
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  // Only the cell order of the queries is used, so a query outside the lattice sorts with the
  // nearest edge cell; the grid index would otherwise skip it.
  let unit = clamp(getGridUnitPosition(lattice, x, y), vec2f(0.0), vec2f(1.0));
  queryGridPositions[queryGridPositionsOffset + index * ${we}u] = select(invalid, unit.x, included);
  queryGridPositions[queryGridPositionsOffset + index * ${we}u + 1u] = select(invalid, unit.y, included);${A?`
  queryGridPositions[queryGridPositionsOffset + index * 3u + 2u] = select(invalid, max(0.0, getGridUnitTime(lattice, ${U(_e,`index`)})), included);`:``}`}),...t.nodes),Fe=t.sortedRows,Le=t.gridCount}let $=J?`sortedTargets`:`sortedQueries`,Re=J?`gridCount`:`queryCount`,ze=[{name:`sortedTargets`,view:Me,type:`u32`,access:`read`},...J?[]:[{name:`sortedQueries`,view:Ie,type:`u32`,access:`read`}],{name:`parameters`,view:x,type:`f32`,access:`read`},{name:`cellOffsets`,view:ke,type:`u32`,access:`read`},{name:Re,view:Le,type:`u32`,access:`read`}],Be=`if (index >= ${Re}[${Re}Offset]) {
    return;
  }
  let queryIndex = ${$}[${$}Offset + index * TARGET_WORDS + 2u];
  let x = bitcast<f32>(${$}[${$}Offset + index * TARGET_WORDS]);
  let y = bitcast<f32>(${$}[${$}Offset + index * TARGET_WORDS + 1u]);${T?`
  let queryTime = bitcast<f32>(${$}[${$}Offset + index * TARGET_WORDS + 3u]);`:``}`;X&&Q.push(k(a,{id:`${o}-sorted-targets`,operation:I,variant:`sorted-targets`,bindings:[{name:`positions`,view:l,type:`f32`,access:`read`},...H(`times`),{name:`sortedRows`,view:Ae,type:`u32`,access:`read`},{name:`gridCount`,view:je,type:`u32`,access:`read`},{name:`sortedTargets`,view:Me,type:`u32`,access:`read_write`}],invocationCount:N,body:`if (index >= gridCount[gridCountOffset]) {
    return;
  }
  let row = sortedRows[sortedRowsOffset + index];
  sortedTargets[sortedTargetsOffset + index * ${V}u] = bitcast<u32>(positions[positionsOffset + row * 2u]);
  sortedTargets[sortedTargetsOffset + index * ${V}u + 1u] = bitcast<u32>(positions[positionsOffset + row * 2u + 1u]);
  sortedTargets[sortedTargetsOffset + index * ${V}u + 2u] = row;${T?`
  sortedTargets[sortedTargetsOffset + index * ${V}u + 3u] = bitcast<u32>(${U(`times`,`row`)});`:``}`})),X&&!J&&Q.push(k(a,{id:`${o}-sorted-queries`,operation:I,variant:`sorted-queries`,bindings:[{name:`queryPositions`,view:b??l,type:`f32`,access:`read`},...H(`queryTimes`),{name:`queryOrder`,view:Fe,type:`u32`,access:`read`},{name:`queryCount`,view:Le,type:`u32`,access:`read`},{name:`sortedQueries`,view:Ie,type:`u32`,access:`read_write`}],invocationCount:P,body:`if (index >= queryCount[queryCountOffset]) {
    return;
  }
  let row = queryOrder[queryOrderOffset + index];
  sortedQueries[sortedQueriesOffset + index * ${V}u] = bitcast<u32>(queryPositions[queryPositionsOffset + row * 2u]);
  sortedQueries[sortedQueriesOffset + index * ${V}u + 1u] = bitcast<u32>(queryPositions[queryPositionsOffset + row * 2u + 1u]);
  sortedQueries[sortedQueriesOffset + index * ${V}u + 2u] = row;${T?`
  sortedQueries[sortedQueriesOffset + index * ${V}u + 3u] = bitcast<u32>(${U(`queryTimes`,`row`)});`:``}`}));let Ve,He=``;if(Y){let{bvh:e,nodes:t}=oe(a,{id:`${o}-bvh`,operation:I,features:{kind:`points`,positions:Ee},featureCount:N,leafCapacity:j.bvhLeafCapacity,spatialSort:!0});Q.push(...t),Ve=D(a,`${o}-bvh-node-data`,`uint32`,j.bvhNodeCount*5),He=ee({targetRows:N,internalNodeCount:e.internalNodeCount,levelCount:e.levelCount}),Q.push(k(a,{id:`${o}-bvh-node-data`,operation:I,variant:`bvh-node-data`,bindings:[{name:`nodeMinima`,view:e.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:e.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:e.leafIds,type:`u32`,access:`read`},{name:`nodeData`,view:Ve,type:`u32`,access:`read_write`}],invocationCount:e.nodeCount,declarations:`const INTERNAL_NODE_COUNT: u32 = ${e.internalNodeCount}u;
const NO_ROW: u32 = 0xffffffffu;`,body:`let base = nodeDataOffset + index * 5u;
  nodeData[base] = bitcast<u32>(nodeMinima[nodeMinimaOffset + index * 2u]);
  nodeData[base + 1u] = bitcast<u32>(nodeMinima[nodeMinimaOffset + index * 2u + 1u]);
  nodeData[base + 2u] = bitcast<u32>(nodeMaxima[nodeMaximaOffset + index * 2u]);
  nodeData[base + 3u] = bitcast<u32>(nodeMaxima[nodeMaximaOffset + index * 2u + 1u]);
  nodeData[base + 4u] = select(NO_ROW, leafIds[leafIdsOffset + index - INTERNAL_NODE_COUNT], index >= INTERNAL_NODE_COUNT);`}))}let Ue=Ve?[{name:`nodeData`,view:Ve,type:`u32`,access:`read`},{name:W,view:b??l,type:`f32`,access:`read`},{name:`parameters`,view:x,type:`f32`,access:`read`}]:[],We=u(B),Ge,Ke;if(w===`knn`){Ge=D(a,`${o}-knn-ids`,`uint32`,j.nearestListLength),Ke=D(a,`${o}-knn-distances`,`float32`,j.nearestListLength);let e=`// Re-sort the selected neighbors by ID (insertion sort over at most K entries).
  for (var slot = 1u; slot < found; slot++) {
    let neighborId = bestIds[slot];
    let distanceSquared = bestDistances[slot];
    var destination = slot;
    while (destination > 0u && bestIds[destination - 1u] > neighborId) {
      bestIds[destination] = bestIds[destination - 1u];
      bestDistances[destination] = bestDistances[destination - 1u];
      destination--;
    }
    bestIds[destination] = neighborId;
    bestDistances[destination] = distanceSquared;
  }
  for (var slot = 0u; slot < found; slot++) {
    knnIds[knnIdsOffset + queryIndex * K + slot] = bestIds[slot];
    knnDistances[knnDistancesOffset + queryIndex * K + slot] = ${R?`bestDistances[slot]`:`sqrt(bestDistances[slot])`};
  }
  counts[countsOffset + queryIndex] = found;`,t=[{name:`counts`,view:Z,type:`u32`,access:`read_write`},{name:`knnIds`,view:Ge,type:`u32`,access:`read_write`},{name:`knnDistances`,view:Ke,type:`f32`,access:`read_write`}];X&&Q.push(...F(a,{id:`${o}-knn`,operation:I,variant:`knn`,bindings:[...ze,...t],invocationCount:P,declarations:`${z}
${d(L)}`,body:`${Be}
  var found = 0u;
  var bestDistances: array<f32, ${L}>;
  var bestIds: array<u32, ${L}>;
  if (counts[countsOffset + queryIndex] != 0u) {
    let lattice = readLattice();
    ${R?g(K,O):m(K,O)}
  }
  ${e}`},c.rowTileSize)),Y&&Q.push(...F(a,{id:`${o}-bvh-knn`,operation:I,variant:`bvh-knn`,bindings:[...Ue,...t],invocationCount:P,declarations:`${z}
${d(L)}
${He}`,body:`${We}
  var found = 0u;
  var bestDistances: array<f32, ${L}>;
  var bestIds: array<u32, ${L}>;
  if (counts[countsOffset + queryIndex] != 0u) {
    let lattice = readLattice();
    ${G(`queryIndex`)}
    ${h(K)}
  }
  ${e}`},c.rowTileSize))}else X&&Q.push(...F(a,{id:`${o}-count`,operation:I,variant:`radius-count`,bindings:[...ze,{name:`counts`,view:Z,type:`u32`,access:`read_write`}],invocationCount:P,declarations:z,body:`${Be}
  var count = 0u;
  if (counts[countsOffset + queryIndex] != 0u) {
    let lattice = readLattice();
    ${me(`if (${K}) {
          count++;
        }`,O)}
  }
  counts[countsOffset + queryIndex] = count;`},c.rowTileSize)),Y&&Q.push(...F(a,{id:`${o}-bvh-count`,operation:I,variant:`bvh-radius-count`,bindings:[...Ue,{name:`counts`,view:Z,type:`u32`,access:`read_write`}],invocationCount:P,declarations:`${z}
${He}`,body:`${We}
  var count = 0u;
  if (counts[countsOffset + queryIndex] != 0u) {
    let lattice = readLattice();
    ${G(`queryIndex`)}
    ${p(`if (${K}) {
        count++;
      }`)}
  }
  counts[countsOffset + queryIndex] = count;`},c.rowTileSize));let qe=D(a,`${o}-scan-total`,`uint32`,1);if(Q.push(...ne(a,{id:`${o}-scan`,operation:I,counts:Z,offsets:Ne,rowCount:P,total:qe}),k(a,{id:`${o}-offsets`,operation:I,variant:`offsets`,bindings:[{name:`scanTotal`,view:qe,type:`u32`,access:`read`},{name:`starts`,view:Ne,type:`u32`,access:`read`},{name:`offsets`,view:C.offsets,type:`u32`,access:`read_write`},{name:`overflow`,view:C.status.overflow,type:`u32`,access:`read_write`},...C.status.requiredCount?[{name:`totalNeighbors`,view:C.status.requiredCount,type:`u32`,access:`read_write`}]:[]],invocationCount:P+1,declarations:`const QUERY_ROWS: u32 = ${P}u;
const CAPACITY: u32 = ${de}u;`,body:`if (index < QUERY_ROWS) {
    offsets[offsetsOffset + index] = min(starts[startsOffset + index], CAPACITY);
  } else {
    let total = scanTotal[scanTotalOffset];
    offsets[offsetsOffset + QUERY_ROWS] = min(total, CAPACITY);
    overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);
    ${C.status.requiredCount?`totalNeighbors[totalNeighborsOffset] = total;`:``}
  }`})),Ge&&Ke)Q.push(...F(a,{id:`${o}-emit`,operation:I,variant:`knn-emit`,bindings:[{name:`knnIds`,view:Ge,type:`u32`,access:`read`},{name:`knnDistances`,view:Ke,type:`f32`,access:`read`},{name:`offsets`,view:C.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:C.neighbors,type:`u32`,access:`read_write`},{name:`distances`,view:Pe,type:`f32`,access:`read_write`}],invocationCount:P,declarations:`const K: u32 = ${L}u;`,body:`let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  for (var slot = begin; slot < end; slot++) {
    let source = index * K + slot - begin;
    neighbors[neighborsOffset + slot] = knnIds[knnIdsOffset + source];
    distances[distancesOffset + slot] = knnDistances[knnDistancesOffset + source];
  }`},c.rowTileSize));else{let e=[{name:`offsets`,view:C.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:C.neighbors,type:`u32`,access:`read_write`},{name:`distances`,view:Pe,type:`f32`,access:`read_write`}];Y&&Q.push(...F(a,{id:`${o}-bvh-emit`,operation:I,variant:`bvh-radius-emit`,bindings:[...Ue,...e],invocationCount:P,declarations:`${z}
${He}`,body:`${We}
  let begin = offsets[offsetsOffset + queryIndex];
  let end = offsets[offsetsOffset + queryIndex + 1u];
  if (end > begin) {
    let lattice = readLattice();
    ${G(`queryIndex`)}
    var next = begin;
    ${p(`if (${K} && next < end) {
        neighbors[neighborsOffset + next] = neighbor;
        distances[distancesOffset + next] = sqrt(distanceSquared);
        next++;
      }`)}
  }`},c.rowTileSize)),X&&Q.push(...F(a,{id:`${o}-emit`,operation:I,variant:`radius-emit`,bindings:[...ze,...e],invocationCount:P,declarations:z,body:`${Be}
  let begin = offsets[offsetsOffset + queryIndex];
  let end = offsets[offsetsOffset + queryIndex + 1u];
  if (end > begin) {
    let lattice = readLattice();
    var next = begin;
    ${me(`if (${K} && next < end) {
          neighbors[neighborsOffset + next] = neighbor;
          distances[distancesOffset + next] = ${R?`distance`:`sqrt(distanceSquared)`};
          next++;
        }`,O)}
  }`},c.rowTileSize)),Q.push(...F(a,{id:`${o}-sort-rows`,operation:I,variant:`radius-sort-rows`,bindings:[{name:`offsets`,view:C.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:C.neighbors,type:`u32`,access:`read_write`},{name:`distances`,view:Pe,type:`f32`,access:`read_write`}],invocationCount:P,body:`let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  for (var slot = begin + 1u; slot < end; slot++) {
    let neighborId = neighbors[neighborsOffset + slot];
    let distance = distances[distancesOffset + slot];
    var destination = slot;
    while (destination > begin && neighbors[neighborsOffset + destination - 1u] > neighborId) {
      neighbors[neighborsOffset + destination] = neighbors[neighborsOffset + destination - 1u];
      distances[distancesOffset + destination] = distances[distancesOffset + destination - 1u];
      destination--;
    }
    neighbors[neighborsOffset + destination] = neighborId;
    distances[distancesOffset + destination] = distance;
  }`},c.rowTileSize))}if(C.status.invalidCount){let e=N+(B?P:0),t=D(a,`${o}-invalid-flags`,`uint32`,e),n=D(a,`${o}-invalid-starts`,`uint32`,e),r=(e,t)=>`let x = ${e}[${e}Offset + ${t} * 2u];
    let y = ${e}[${e}Offset + ${t} * 2u + 1u];`;Q.push(k(a,{id:`${o}-invalid-flags`,operation:I,variant:`invalid-flags`,bindings:[{name:`positions`,view:l,type:`f32`,access:`read`},...he,{name:`parameters`,view:x,type:`f32`,access:`read`},...H(`times`),...B?H(`queryTimes`):[],...c.mask?[{name:`mask`,view:c.mask,type:`u32`,access:`read`}]:[],...B&&c.queryMask?[{name:`queryMask`,view:c.queryMask,type:`u32`,access:`read`}]:[],{name:`invalidFlags`,view:t,type:`u32`,access:`read_write`}],invocationCount:e,declarations:`${z}
const TARGET_ROWS: u32 = ${N}u;`,body:`let lattice = readLattice();
  var included = true;
  var inside = false;
  if (index < TARGET_ROWS) {
    ${r(`positions`,`index`)}
    included = ${c.mask?`mask[maskOffset + index] != 0u`:`true`};
    inside = isPointInBounds(lattice, x, y)${T?` && isTimeInBounds(lattice, ${U(`times`,`index`)})`:``};
  } else {
    ${B?`let queryRow = index - TARGET_ROWS;
    ${r(`queryPositions`,`queryRow`)}
    included = ${B&&c.queryMask?`queryMask[queryMaskOffset + queryRow] != 0u`:`true`};
    inside = ${ye}(lattice, x, y)${T?` && ${xe(`queryRow`)}`:``};`:``}
  }
  invalidFlags[invalidFlagsOffset + index] = select(0u, 1u, included && !inside);`}),...new ie({id:`${o}-invalid-scan`,input:t,output:n,mode:`exclusive`}).getCommandNodes(a),k(a,{id:`${o}-invalid-count`,operation:I,variant:`invalid-count`,bindings:[{name:`invalidFlags`,view:t,type:`u32`,access:`read`},{name:`invalidStarts`,view:n,type:`u32`,access:`read`},{name:`invalidCount`,view:C.status.invalidCount,type:`u32`,access:`read_write`}],invocationCount:1,body:`invalidCount[invalidCountOffset] =
    invalidStarts[invalidStartsOffset + ${e-1}u] + invalidFlags[invalidFlagsOffset + ${e-1}u];`}))}let Je=w===`radius`?`let bandwidth = readParameter(4u);`:`var bandwidth = 0.0;
  for (var slot = begin; slot < end; slot++) {
    bandwidth = max(bandwidth, distances[distancesOffset + slot]);
  }
  bandwidth = bandwidth * ${ae(le)};`;return Q.push(k(a,{id:`${o}-weights`,operation:I,variant:`weights`,bindings:[{name:`parameters`,view:x,type:`f32`,access:`read`},{name:`offsets`,view:C.offsets,type:`u32`,access:`read`},{name:`distances`,view:Pe,type:`f32`,access:`read`},{name:`weights`,view:C.weights,type:`f32`,access:`read_write`}],invocationCount:P,declarations:`${z}
${v}`,body:`let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  ${Je}
  var sum = 0.0;
  for (var slot = begin; slot < end; slot++) {
    let weight = getNeighborWeight(distances[distancesOffset + slot], bandwidth);
    weights[weightsOffset + slot] = weight;
    sum += weight;
  }
  if (${c.rowStandardize===void 0?`readParameter(9u) != 0.0`:String(c.rowStandardize)} && sum > 0.0 && isFiniteFloat(sum)) {
    for (var slot = begin; slot < end; slot++) {
      weights[weightsOffset + slot] = weights[weightsOffset + slot] / sum;
    }
  }`})),Q}var L=`GPUNeighborSearch`,fe=Object.freeze({coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`]),metricsByCoordinateSpace:Object.freeze({planar:Object.freeze([`none`,`native`]),"longitude-latitude":Object.freeze([`great-circle`])}),measure:`distance`}),R=Object.freeze({encodings:Object.freeze([`float32-relative`])}),pe=[`offsets`,`neighbors`,`weights`,`distances`,`status`,`neighborCounts`,`information`,`spatialContext`],z=[`overflow`,`candidateOverflow`,`requiredCount`,`invalidCount`,`count`,`uncertainCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`,`unresolvedCount`],me=class{static limits=N;static getExecutionPlan=ue;id;props;spatialContext;outputWeights;searchStructure;temporalContext;constructor(t){let n=b(t,[`id`,`mode`,`searchStructure`,`spatialContext`,`temporalContext`,`positions`,`queryPositions`,`mask`,`queryMask`,`times`,`queryTimes`,`gridSize`,`neighborCount`,`parameters`,`rowTileSize`,`timeBucketCount`,`rowStandardize`,`weightTransform`,`output`]),r=n.id??`neighbor-search`,a=b(n.output,pe),s=n.temporalContext?b(n.temporalContext,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`]):void 0,u=s?.axis?b(s.axis,[`kind`,`step`]):void 0,d=Object.freeze({...n,output:Object.freeze({...a,status:b(a.status,z)}),...n.gridSize?{gridSize:Object.freeze([...n.gridSize])}:{},...s&&u?{temporalContext:Object.freeze({...s,axis:Object.freeze({...u,...`step`in u&&u.step&&typeof u.step==`object`?{step:b(u.step,[`calendarUnit`,`interval`])}:{}})})}:{},...n.spatialContext?{spatialContext:x({spatialContext:n.spatialContext}).spatialContext}:{}});if(this.id=r,this.props=d,this.spatialContext=T(r,d.spatialContext,fe),d.mode!==`knn`&&d.mode!==`radius`)throw Error(`${r} mode must be 'knn' or 'radius'`);let f=d.searchStructure??`auto`;P(r,f,this.spatialContext.coordinateSpace,!!d.times),this.searchStructure=this.spatialContext.coordinateSpace===`longitude-latitude`?`grid`:f,o(d.positions,[`float32x2`],`${r} positions`);let p=d.positions.length;i(r,`positions length`,p,1,2**31-1),d.queryPositions&&(o(d.queryPositions,[`float32x2`],`${r} queryPositions`),i(r,`queryPositions length`,d.queryPositions.length,1,2**31-1));let m=this.getQueryRows();d.times?(e(r,d.temporalContext!==void 0,`times need a temporalContext`),this.temporalContext=E(r,d.temporalContext,R),e(r,this.searchStructure!==`bvh`,`times need searchStructure 'grid' or 'auto'`),o(d.times,[`float32`],`${r} times`),e(r,d.times.length===p,`times length must equal positions length`),d.queryPositions?(e(r,d.queryTimes!==void 0,`queryTimes are required with times in a cross join`),o(d.queryTimes,[`float32`],`${r} queryTimes`),e(r,d.queryTimes.length===m,`queryTimes length must equal queryPositions length`)):e(r,d.queryTimes===void 0,`queryTimes need queryPositions`),i(r,`timeBucketCount`,d.timeBucketCount??1,1,l)):e(r,d.temporalContext===void 0&&d.queryTimes===void 0&&d.timeBucketCount===void 0,`temporalContext, queryTimes and timeBucketCount need times`),o(d.parameters,[`float32`],`${r} parameters`);let h=d.times?15:12;if(d.parameters.length<h)throw Error(`${r} parameters must hold ${h} float32 values`);let[g,ee]=d.gridSize;if(i(r,`gridSize columns`,g,1,2**53-1),i(r,`gridSize rows`,ee,1,2**53-1),d.mode===`knn`&&i(r,`neighborCount`,d.neighborCount??NaN,1,256),d.mask&&(o(d.mask,[`uint32`],`${r} mask`),d.mask.length!==p))throw Error(`${r} mask length must equal positions length`);if(d.queryMask&&(o(d.queryMask,[`uint32`],`${r} queryMask`),d.queryMask.length!==m))throw Error(`${r} queryMask length must equal the query row count`);let{output:_}=d;for(let t of[`count`,`uncertainCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`,`unresolvedCount`])e(r,_.status[t]===void 0,`output.status.${t} is unsupported by exact, non-iterative neighbor search; use output.offsets[queryRows] for the written count and status.requiredCount, overflow, candidateOverflow or invalidCount for diagnostics`);let v=C(r,_);if(S(r,{offsets:_.offsets,neighbors:_.neighbors,weights:_.weights,distances:_.distances,overflow:_.status.overflow,candidateOverflow:_.status.candidateOverflow,requiredCount:_.status.requiredCount,invalidCount:_.status.invalidCount,neighborCounts:_.neighborCounts},[]),v!==m)throw Error(`${r} output.offsets length must equal the query row count + 1`);let{requiredCount:y,invalidCount:te}=_.status;for(let[e,t]of[[`output.status.overflow`,_.status.overflow],[`output.status.candidateOverflow`,_.status.candidateOverflow],[`output.status.requiredCount`,y],[`output.status.invalidCount`,te]])if(t&&(o(t,[`uint32`],`${r} ${e}`),t.length<1))throw Error(`${r} ${e} must hold one uint32`);if(_.neighborCounts&&(o(_.neighborCounts,[`uint32`],`${r} output.neighborCounts`),_.neighborCounts.length!==m))throw Error(`${r} output.neighborCounts length must equal the query row count`);if(d.weightTransform!==void 0&&![`binary`,`raw`,`kernel`,`row`].includes(d.weightTransform))throw Error(`${r} weightTransform must be 'binary', 'raw', 'kernel' or 'row'`);if(d.rowStandardize!==void 0&&d.weightTransform!==void 0&&d.rowStandardize!==(d.weightTransform===`row`))throw Error(`${r} rowStandardize ${d.rowStandardize} conflicts with weightTransform '${d.weightTransform}'`);let ne=d.rowStandardize?`row`:d.weightTransform??`unknown`,D=this.spatialContext.coordinateSpace===`planar`&&d.mode===`radius`&&!d.queryPositions&&!d.queryMask;this.outputWeights=w(_,{spatialContext:this.spatialContext,information:{rowCount:m,transform:ne,symmetric:D&&ne!==`unknown`&&ne!==`row`?!0:`unknown`,hasSelfWeights:!1,provenance:{source:L,criterion:d.mode===`knn`?`knn`:`distance-band`,neighborCount:d.mode===`knn`?d.neighborCount:void 0}}}),c(r,[te,_.offsets,_.neighbors,_.weights,_.distances,_.status.overflow,_.status.candidateOverflow,y,_.neighborCounts],[d.positions,d.queryPositions,d.mask,d.queryMask,d.parameters,d.times,d.queryTimes])}getQueryRows(){return(this.props.queryPositions??this.props.positions).length}getCommandNodes(e){return de(this,e)}};export{ue as i,fe as n,F as r,me as t};