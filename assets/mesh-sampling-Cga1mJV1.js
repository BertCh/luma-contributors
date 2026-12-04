import{b as e,s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{C as r,D as i,N as a,_ as o,j as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as u}from"./dist-DkmyNt-b.js";import{b as d}from"./spatial-context-DmS4L1rK.js";import{t as f}from"./validate-writable-import-handles-G4nkyxoD.js";import{n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./gpu-indexed-mesh-DbjwLq6N.js";import{t as v}from"./indexed-mesh-cartesian-frame-CqFbQEpn.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{t as b}from"./gpu-uint64-scan--vn3YvRq.js";import{t as x}from"./counter-random-stream-kernels-8i3rYjhA.js";import{t as S}from"./binary-search-wgsl-KqEjkes6.js";import{n as C,t as w}from"./exact-orientation-wgsl-Dp1z44NC.js";import{r as T}from"./wgsl-common-BKrfDSni.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{Pf as O}from"./entry-preview-BpX85BBF.js";var k=`mesh-sampling`,A=`GPUMeshSampling`,j=4294967294,M=2**23,N=2**60,P=2**30;function F(e,t=0,n=0){return o(k,`seed`,e,0,4294967295),o(k,`scenario`,t,0,4294967295),o(k,`sampleIdOffset`,n,0,j),new Uint32Array([e,t,n])}var I=`
fn loadMeshPositionBits(vertexRow: u32) -> vec3<u32> {
  let word = meshPositionsOffset + 3u * vertexRow;
  return vec3<u32>(meshPositions[word], meshPositions[word + 1u], meshPositions[word + 2u]);
}

fn loadMeshPosition(vertexRow: u32) -> vec3<f32> {
  return bitcast<vec3<f32>>(loadMeshPositionBits(vertexRow));
}

fn loadTriangleVertexRows(triangleRow: u32) -> vec3<u32> {
  let word = meshTrianglesOffset + 3u * triangleRow;
  return vec3<u32>(meshTriangles[word], meshTriangles[word + 1u], meshTriangles[word + 2u]);
}`,L=`
${C}
${w}
${T}
${I}
override MAXIMUM_COORDINATE: f32;

fn isUsableMeshPosition(bits: vec3<u32>) -> bool {
  return all((bits & vec3<u32>(0x7fffffffu)) <= vec3<u32>(bitcast<u32>(MAXIMUM_COORDINATE)));
}

fn hasSubnormalCoordinate(bits: vec3<u32>) -> bool {
  let magnitude = bits & vec3<u32>(0x7fffffffu);
  return (magnitude.x != 0u && magnitude.x < 0x00800000u) ||
    (magnitude.y != 0u && magnitude.y < 0x00800000u) ||
    (magnitude.z != 0u && magnitude.z < 0x00800000u);
}

fn getProjectedDeterminant(first: vec2<f32>, second: vec2<f32>, third: vec2<f32>) -> f32 {
  if ((second.x == first.x || third.y == first.y) &&
      (second.y == first.y || third.x == first.x)) { return 0.0; }
  let firstEdge = second - first;
  let secondEdge = third - first;
  let left = firstEdge.x * secondEdge.y;
  let right = firstEdge.y * secondEdge.x;
  let determinant = left - right;
  // Leave headroom above the shared orientation filter's rounding bound and any flushed products.
  let errorBound = max(1.0e-6 * (abs(left) + abs(right)), 0x1p-124f);
  if (abs(determinant) > errorBound) { return determinant; }
  return orientExactDeterminant(first, second, third);
}

fn getDoubledTriangleArea(first: vec3<f32>, second: vec3<f32>, third: vec3<f32>) -> f32 {
  let normal = vec3<f32>(
    getProjectedDeterminant(first.yz, second.yz, third.yz),
    getProjectedDeterminant(first.zx, second.zx, third.zx),
    getProjectedDeterminant(first.xy, second.xy, third.xy));
  if (!(isFiniteBits(normal.x) && isFiniteBits(normal.y) && isFiniteBits(normal.z))) {
    return getNaN();
  }
  let magnitude = abs(normal);
  let largest = max(magnitude.x, max(magnitude.y, magnitude.z));
  if (largest == 0.0) { return 0.0; }
  return largest * length(normal / largest);
}`,R=`
${x}
${I}

fn interpolateMeshPosition(
  first: vec3<f32>, second: vec3<f32>, third: vec3<f32>, weights: vec3<f32>
) -> vec3<f32> {
  return first + weights.y * (second - first) + weights.z * (third - first);
}
${S(`cumulativeAreas`,`u64`)}

// Multiply total by a uint32 uniform and shift right by 32. A maximum random word still
// yields a threshold below total. The key and total are (high, low) word pairs in the shader.
fn getAreaThreshold(total: vec2<u32>, randomWord: u32) -> vec2<u32> {
  let lowerProduct = philoxMulHiLo(total.y, randomWord);
  let upperProduct = philoxMulHiLo(total.x, randomWord);
  let lowerWord = lowerProduct.x + upperProduct.y;
  return vec2<u32>(upperProduct.x + select(0u, 1u, lowerWord < lowerProduct.x), lowerWord);
}

fn getBarycentricWeights(firstWord: u32, secondWord: u32) -> vec3<f32> {
  let unit = 16777216u;
  var first = firstWord >> 8u;
  var second = secondWord >> 8u;
  // Fold the upper half of the unit square through (1/2, 1/2). The integer test and
  // remainder keep all weights nonnegative even immediately next to the diagonal.
  if (first + second > unit) {
    first = unit - first;
    second = unit - second;
  }
  return vec3<f32>(vec3<u32>(unit - first - second, first, second)) * (1.0 / 16777216.0);
}`,z=`
const LIVE_TRIANGLES: u32 = 0u;
const LIVE_VERTICES: u32 = 1u;
const MESH_INCOMPLETE: u32 = 2u;
const SEED: u32 = 3u;
const SCENARIO: u32 = 4u;
const SAMPLE_ID_BASE: u32 = 5u;
const RANGE_INVALID: u32 = 6u;
`;function B(n,r){let{id:i,mesh:a,sampleCount:o,output:s}=r,c=A,l=a.triangles.length,u=s.ids.length,d=(t,r,a)=>e(n,`${i}-internal-${t}`,r,a),f=d(`mesh-state`,`uint32`,7),p=V(n,r,f),m={name:`meshState`,view:f,type:`u32`,access:`read`},h=[{name:`meshPositions`,view:a.positions,type:`u32`,access:`read`},{name:`meshTriangles`,view:a.triangles,type:`u32`,access:`read`}],g,_;if(l>0&&a.positions.length>0){let e=d(`triangle-areas`,`float32`,l),r=d(`invalid-triangles`,`uint32`,l),a=d(`unresolved-triangles`,`uint32`,l),o=d(`maximum-area`,`float32`,1);_=d(`face-diagnostics`,`uint32`,2);let s=n.createDataView(_.buffer,{format:`uint32`,length:1}),u=n.createDataView(_.buffer,{format:`uint32`,length:1,byteOffset:4}),f=d(`area-low`,`uint32`,l),v=d(`area-high`,`uint32`,l),x=d(`prefix-low`,`uint32`,l),S=d(`prefix-high`,`uint32`,l);g=d(`cumulative-areas`,`uint32`,2*l),p.push(t(n,{id:`${i}-measure-triangles`,operation:c,variant:`measure-triangles`,bindings:[...h,m,{name:`triangleAreas`,view:e,type:`f32`,access:`read_write`},{name:`invalidTriangles`,view:r,type:`u32`,access:`read_write`},{name:`unresolvedTriangles`,view:a,type:`u32`,access:`read_write`}],invocationCount:l,declarations:z+L,constants:{MAXIMUM_COORDINATE:N},body:`var area = 0.0;
  var invalid = 0u;
  var unresolved = 0u;
  if (index < meshState[meshStateOffset + LIVE_TRIANGLES]) {
    let vertexRows = loadTriangleVertexRows(index);
    invalid = 1u;
    if (all(vertexRows < vec3<u32>(meshState[meshStateOffset + LIVE_VERTICES]))) {
      let first = loadMeshPositionBits(vertexRows.x);
      let second = loadMeshPositionBits(vertexRows.y);
      let third = loadMeshPositionBits(vertexRows.z);
      if (isUsableMeshPosition(first) && isUsableMeshPosition(second) && isUsableMeshPosition(third)) {
        invalid = 0u;
        unresolved = 1u;
        if (!(hasSubnormalCoordinate(first) || hasSubnormalCoordinate(second) || hasSubnormalCoordinate(third))) {
          let measured = getDoubledTriangleArea(bitcast<vec3<f32>>(first), bitcast<vec3<f32>>(second), bitcast<vec3<f32>>(third));
          if (isFiniteBits(measured)) {
            area = measured;
            unresolved = 0u;
          }
        }
      }
    }
  }
  triangleAreas[triangleAreasOffset + index] = area;
  invalidTriangles[invalidTrianglesOffset + index] = invalid;
  unresolvedTriangles[unresolvedTrianglesOffset + index] = unresolved;`}),...new y({id:`${i}-internal-maximum-area-reduction`,input:e,output:o,operation:`max`}).getCommandNodes(n),...new y({id:`${i}-internal-invalid-count-reduction`,input:r,output:s,operation:`sum`}).getCommandNodes(n),...new y({id:`${i}-internal-unresolved-count-reduction`,input:a,output:u,operation:`sum`}).getCommandNodes(n),t(n,{id:`${i}-quantize-areas`,operation:c,variant:`quantize-areas`,bindings:[{name:`triangleAreas`,view:e,type:`f32`,access:`read`},{name:`maximumArea`,view:o,type:`f32`,access:`read`},{name:`areaLow`,view:f,type:`u32`,access:`read_write`},{name:`areaHigh`,view:v,type:`u32`,access:`read_write`}],invocationCount:l,declarations:`override AREA_WEIGHT_SCALE: f32;`,constants:{AREA_WEIGHT_SCALE:P},body:`let largest = maximumArea[maximumAreaOffset];
  var weight = 0u;
  if (largest > 0.0) {
    let normalized = clamp(triangleAreas[triangleAreasOffset + index] / largest, 0.0, 1.0);
    weight = u32(round(normalized * AREA_WEIGHT_SCALE));
  }
  areaLow[areaLowOffset + index] = weight;
  areaHigh[areaHighOffset + index] = 0u;`}),...new b({id:`${i}-internal-area-scan`,inputLow:f,inputHigh:v,outputLow:x,outputHigh:S}).getCommandNodes(n),t(n,{id:`${i}-pack-cdf`,operation:c,variant:`pack-cdf`,bindings:[{name:`prefixLow`,view:x,type:`u32`,access:`read`},{name:`prefixHigh`,view:S,type:`u32`,access:`read`},{name:`cumulativeAreas`,view:g,type:`u32`,access:`read_write`}],invocationCount:l,body:`let word = cumulativeAreasOffset + 2u * index;
  cumulativeAreas[word] = prefixLow[prefixLowOffset + index];
  cumulativeAreas[word + 1u] = prefixHigh[prefixHighOffset + index];`}))}let v=g?[{name:`cumulativeAreas`,view:g,type:`u32`,access:`read`}]:[],x={...g?{TRIANGLE_CAPACITY:l}:{},SAMPLE_COUNT:o,OUTPUT_CAPACITY:u},S=`
${z}
override SAMPLE_COUNT: u32;
override OUTPUT_CAPACITY: u32;
${g?`
override TRIANGLE_CAPACITY: u32;
fn getMeshAreaTotal() -> vec2<u32> {
  let word = cumulativeAreasOffset + 2u * (TRIANGLE_CAPACITY - 1u);
  return vec2<u32>(cumulativeAreas[word + 1u], cumulativeAreas[word]);
}`:`fn getMeshAreaTotal() -> vec2<u32> { return vec2<u32>(0u); }`}
fn getRequiredSampleCount() -> u32 {
  let rangeValid = meshState[meshStateOffset + RANGE_INVALID] == 0u;
  return select(0u, SAMPLE_COUNT, rangeValid && any(getMeshAreaTotal() != vec2<u32>(0u)));
}`,{status:C}=s,w=u>0;if(p.push(t(n,{id:`${i}-publish-counts`,operation:c,variant:`publish-counts`,bindings:[...v,m,{name:`outputCount`,view:C.count,type:`u32`,access:`read_write`},{name:`requiredCount`,view:C.requiredCount,type:`u32`,access:`read_write`},{name:`overflow`,view:C.overflow,type:`u32`,access:`read_write`},...w?[{name:`sampleIds`,view:s.ids,type:`u32`,access:`read_write`},{name:`validity`,view:s.validity,type:`u32`,access:`read_write`}]:[]],invocationCount:Math.max(1,u),declarations:S,constants:x,body:`let required = getRequiredSampleCount();
  let count = min(required, OUTPUT_CAPACITY);
  if (index == 0u) {
    outputCount[outputCountOffset] = count;
    requiredCount[requiredCountOffset] = required;
    overflow[overflowOffset] = select(0u, 1u, required > count);
  }
  ${w?`let valid = index < count;
  var sampleId = 0xffffffffu;
  if (valid) { sampleId = meshState[meshStateOffset + SAMPLE_ID_BASE] + index; }
  sampleIds[sampleIdsOffset + index] = sampleId;
  validity[validityOffset + index] = select(0u, 1u, valid);`:``}`}),t(n,{id:`${i}-publish-status`,operation:c,variant:`publish-status`,bindings:[...v,m,..._?[{name:`faceDiagnostics`,view:_,type:`u32`,access:`read`}]:[],{name:`invalidCount`,view:C.invalidCount,type:`u32`,access:`read_write`},{name:`unresolvedCount`,view:C.unresolvedCount,type:`u32`,access:`read_write`},{name:`inputIncomplete`,view:C.inputIncomplete,type:`u32`,access:`read_write`},{name:`complete`,view:C.complete,type:`u32`,access:`read_write`},{name:`approximation`,view:C.approximation,type:`u32`,access:`read_write`}],invocationCount:1,declarations:S,constants:x,body:`let required = getRequiredSampleCount();
  let missingInput = meshState[meshStateOffset + MESH_INCOMPLETE] | meshState[meshStateOffset + RANGE_INVALID];
  let rejected = ${_?`faceDiagnostics[faceDiagnosticsOffset]`:`meshState[meshStateOffset + LIVE_TRIANGLES]`};
  let unresolved = ${_?`faceDiagnostics[faceDiagnosticsOffset + 1u]`:`0u`};
  inputIncomplete[inputIncompleteOffset] = missingInput;
  invalidCount[invalidCountOffset] = rejected;
  unresolvedCount[unresolvedCountOffset] = unresolved;
  complete[completeOffset] = select(0u, 1u, missingInput == 0u && rejected == 0u && unresolved == 0u && required <= OUTPUT_CAPACITY);
  approximation[approximationOffset] = select(0u, 1u, min(required, OUTPUT_CAPACITY) > 0u);`})),w){let e=g!==void 0&&o>0;p.push(t(n,{id:i,operation:c,variant:e?`sample-surface`:`clear-samples`,bindings:[...e?[...h,...v,m]:[],{name:`samplePositions`,view:s.positions,type:`f32`,access:`read_write`},{name:`sourceTriangleRows`,view:s.sourceTriangleRows,type:`u32`,access:`read_write`},{name:`barycentricCoordinates`,view:s.barycentricCoordinates,type:`f32`,access:`read_write`}],invocationCount:u,declarations:T+(e?S+R:``),constants:e?x:{},body:`var weights = vec3<f32>(getNaN());
  var position = vec3<f32>(getNaN());
  var triangleRow = 0xffffffffu;
  ${e?`if (index < min(getRequiredSampleCount(), OUTPUT_CAPACITY)) {
    let sampleId = meshState[meshStateOffset + SAMPLE_ID_BASE] + index;
    let seed = meshState[meshStateOffset + SEED];
    let scenario = meshState[meshStateOffset + SCENARIO];
    let words = counterRandomWords(CounterRandomKey(seed, scenario, sampleId, 0u, 0u));
    let areaThreshold = getAreaThreshold(getMeshAreaTotal(), words.x);
    triangleRow = upperBoundCumulativeAreas(0u, TRIANGLE_CAPACITY, areaThreshold);
    let vertexRows = loadTriangleVertexRows(triangleRow);
    weights = getBarycentricWeights(words.y, words.z);
    position = interpolateMeshPosition(
      loadMeshPosition(vertexRows.x), loadMeshPosition(vertexRows.y), loadMeshPosition(vertexRows.z), weights);
  }`:``}
  let positionWord = samplePositionsOffset + 3u * index;
  samplePositions[positionWord] = position.x;
  samplePositions[positionWord + 1u] = position.y;
  samplePositions[positionWord + 2u] = position.z;
  sourceTriangleRows[sourceTriangleRowsOffset + index] = triangleRow;
  let barycentricWord = barycentricCoordinatesOffset + 3u * index;
  barycentricCoordinates[barycentricWord] = weights.x;
  barycentricCoordinates[barycentricWord + 1u] = weights.y;
  barycentricCoordinates[barycentricWord + 2u] = weights.z;`}))}return p}function V(e,{id:n,mesh:r,parameters:i,sampleCount:a},o){let s=A,{count:c,requiredCount:l,vertexCount:u,requiredVertexCount:d,overflow:f,complete:p,iterationLimitReached:m}=r.status,h=[t(e,{id:`${n}-read-mesh-status`,operation:s,variant:`read-mesh-status`,bindings:[{name:`triangleCount`,view:c,type:`u32`,access:`read`},{name:`requiredTriangleCount`,view:l,type:`u32`,access:`read`},{name:`vertexCount`,view:u,type:`u32`,access:`read`},{name:`requiredVertexCount`,view:d,type:`u32`,access:`read`},{name:`meshOverflow`,view:f,type:`u32`,access:`read`},{name:`meshComplete`,view:p,type:`u32`,access:`read`},{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`meshState`,view:o,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${z}
override TRIANGLE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
override MAXIMUM_SAMPLE_ID_BASE: u32;`,constants:{TRIANGLE_CAPACITY:r.triangles.length,VERTEX_CAPACITY:r.positions.length,MAXIMUM_SAMPLE_ID_BASE:j-Math.max(0,a-1)},body:`let rawTriangles = triangleCount[triangleCountOffset];
  let rawVertices = vertexCount[vertexCountOffset];
  let liveTriangles = min(rawTriangles, TRIANGLE_CAPACITY);
  let liveVertices = min(rawVertices, VERTEX_CAPACITY);
  let incomplete = meshComplete[meshCompleteOffset] != 1u || meshOverflow[meshOverflowOffset] != 0u ||
    rawTriangles != liveTriangles || rawVertices != liveVertices ||
    requiredTriangleCount[requiredTriangleCountOffset] != liveTriangles ||
    requiredVertexCount[requiredVertexCountOffset] != liveVertices ||
    (liveTriangles > 0u && liveVertices == 0u);
  let sampleIdBase = parameters[parametersOffset + 2u];
  meshState[meshStateOffset + LIVE_TRIANGLES] = liveTriangles;
  meshState[meshStateOffset + LIVE_VERTICES] = liveVertices;
  meshState[meshStateOffset + MESH_INCOMPLETE] = select(0u, 1u, incomplete);
  meshState[meshStateOffset + SEED] = parameters[parametersOffset];
  meshState[meshStateOffset + SCENARIO] = parameters[parametersOffset + 1u];
  meshState[meshStateOffset + SAMPLE_ID_BASE] = sampleIdBase;
  meshState[meshStateOffset + RANGE_INVALID] = select(0u, 1u, sampleIdBase > MAXIMUM_SAMPLE_ID_BASE);`})];return m&&h.push(t(e,{id:`${n}-read-smoothing-status`,operation:s,variant:`read-smoothing-status`,bindings:[{name:`iterationLimitReached`,view:m,type:`u32`,access:`read`},{name:`meshState`,view:o,type:`u32`,access:`read_write`}],invocationCount:1,declarations:z,body:`if (iterationLimitReached[iterationLimitReachedOffset] != 0u) {
    meshState[meshStateOffset + MESH_INCOMPLETE] = 1u;
  }`})),h}var H=[`count`,`requiredCount`,`overflow`,`complete`,`inputIncomplete`,`invalidCount`,`approximation`,`unresolvedCount`],U=class{id;frame;estimatedCommandNodeCount;mesh;parameters;sampleCount;output;constructor(e){let t=p(e,[`id`,`mesh`,`parameters`,`sampleCount`,`output`]),r=t.id??`mesh-sampling`,i={id:r,contributor:A},h=new _(r,t.mesh),y=d(`${r} mesh.frame.spatialContext`,h.frame.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});v(r,h.frame,y),o(r,`mesh.triangles.length`,h.triangles.length,0,M),o(r,`mesh.positions.length`,h.positions.length,0,M);let{parameters:b,sampleCount:x}=t;o(r,`sampleCount`,x,0,M),s(b,[`uint32`],i,`parameters`),a(r,`parameters`,b,3),n(r,t.output!=null&&typeof t.output==`object`,`output must provide caller-owned packed sample views and status`);let S=p(t.output,[`ids`,`positions`,`sourceTriangleRows`,`barycentricCoordinates`,`validity`,`status`]),C=S.status;n(r,typeof C==`object`&&!!C,`output.status must provide the named one-row uint32 views`);let w=m(i,C,H),T=Object.freeze({...S,status:w});s(T.ids,[`uint32`],i,`output.ids`);let E=T.ids.length;o(r,`output.ids.length`,E,0,M);for(let[e,t]of[[`positions`,`float32x3`],[`sourceTriangleRows`,`uint32`],[`barycentricCoordinates`,`float32x3`],[`validity`,`uint32`]])s(T[e],[t],i,`output.${e}`),a(r,`output.${e}`,T[e],E);for(let e of H)s(w[e],[`uint32`],i,`output.status.${e}`),a(r,`output.status.${e}`,w[e],1);this.id=r,this.frame=h.frame,this.mesh=h,this.parameters=b,this.sampleCount=x,this.output=T;let{inputs:D,counts:O,diagnostics:k,geometry:j}=this.getViews(),N={...O,...k,...j};l(r,N,{...D,"mesh.positions":h.positions.length>0?h.positions:void 0,"mesh.triangles":h.triangles.length>0?h.triangles:void 0,"mesh.normals":h.normals,"mesh.vertexSourceRows":h.vertexSourceRows,"mesh.triangleSourceRows":h.triangleSourceRows,"mesh.status.iterationCount":h.status.iterationCount,"mesh.status.converged":h.status.converged}),g(r,N,{separateDispatches:!0});for(let e of[O,k,j])g(r,e,{strictAlignedBindings:!0});f(r,N,D);for(let[e,t]of Object.entries({...D,...N}))t&&t.length>0&&n(r,(t.buffer.usage&u.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`);this.estimatedCommandNodeCount=8+(h.triangles.length>0&&h.positions.length>0?28:0),c(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,mesh:n,parameters:a,sampleCount:o,output:s}=this,{inputs:c,counts:l,diagnostics:u,geometry:d}=this.getViews(),f={...c,...l,...u,...d};return i(t,e,Object.values(f)),h(e,t,f),r(e.device,t,`mesh area CDF scratch`,Math.max(28,n.positions.length>0?n.triangles.length*8:0),`reduce the triangle capacity`),B(e,{id:t,mesh:n,parameters:a,sampleCount:o,output:s})}getViews(){let{mesh:e,output:t,parameters:n}=this,r=e.positions.length>0&&e.triangles.length>0,i=t.ids.length>0,a=e.status,o=t.status;return{inputs:{"mesh.positions":r?e.positions:void 0,"mesh.triangles":r?e.triangles:void 0,"mesh.status.count":a.count,"mesh.status.requiredCount":a.requiredCount,"mesh.status.vertexCount":a.vertexCount,"mesh.status.requiredVertexCount":a.requiredVertexCount,"mesh.status.overflow":a.overflow,"mesh.status.complete":a.complete,"mesh.status.iterationLimitReached":a.iterationLimitReached,parameters:n},counts:{"output.ids":i?t.ids:void 0,"output.validity":i?t.validity:void 0,"output.status.count":o.count,"output.status.requiredCount":o.requiredCount,"output.status.overflow":o.overflow},diagnostics:{"output.status.complete":o.complete,"output.status.inputIncomplete":o.inputIncomplete,"output.status.invalidCount":o.invalidCount,"output.status.approximation":o.approximation,"output.status.unresolvedCount":o.unresolvedCount},geometry:{"output.positions":i?t.positions:void 0,"output.sourceTriangleRows":i?t.sourceTriangleRows:void 0,"output.barycentricCoordinates":i?t.barycentricCoordinates:void 0}}}},W=Float32Array.of(0,0,0,2,0,0,0,1,0,3,0,0,3,0,4,3,2,0,500,500,500),G=Uint32Array.of(0,0,0,0,1,2,0,2,2,3,4,5,4,4,3,0,4,5,0,1,6),K=6,q=5,J=.65,Y=.22,X=E({parameters:O,caption:`Synthetic triangles with a 1:4 surface-area ratio. Color shows the source face.`,createInputs:({world:e})=>({worldWidth:e.width}),rebuildOn:[`sampleCount`],build(e,{worldWidth:n},{sampleCount:r}){let i=e.upload(`mesh-positions`,`float32x3`,W),a=e.upload(`mesh-triangles`,`uint32x3`,G),o=(t,n)=>e.upload(`mesh-${t}`,`uint32`,Uint32Array.of(n)).view,s=t=>e.allocate(`sample-${t}`,`uint32`,1).view,c=e.allocate(`sample-parameters`,`uint32`,3),l=e.allocate(`sample-positions`,`float32x3`,r),u=e.allocate(`sample-triangle-rows`,`uint32`,r),d=e.allocate(`sample-validity`,`uint32`,r);e.graph.add(new U({mesh:{frame:{id:`mesh-sampling-preview`,axes:[`x`,`y`,`z`],units:[`meters`,`meters`,`meters`]},positions:i.view,triangles:a.view,status:{count:o(`count`,q),requiredCount:o(`required-count`,q),vertexCount:o(`vertex-count`,K),requiredVertexCount:o(`required-vertex-count`,K),overflow:o(`overflow`,0),complete:o(`complete`,1)}},parameters:c.view,sampleCount:r,output:{ids:e.allocate(`sample-ids`,`uint32`,r).view,positions:l.view,sourceTriangleRows:u.view,barycentricCoordinates:e.allocate(`sample-barycentrics`,`float32x3`,r).view,validity:d.view,status:{count:s(`count`),requiredCount:s(`required-count`),overflow:s(`overflow`),complete:s(`complete`),inputIncomplete:s(`input-incomplete`),invalidCount:s(`invalid-count`),approximation:s(`approximation`),unresolvedCount:s(`unresolved-count`)}}}));let f=.8*n/5.6,p=.1*n,m=.32,h=.23,g=new Float32Array(12);for(let e=0;e<K;e++){let[t,n,r]=W.subarray(3*e,3*e+3);g[2*e]=p+f*(t+J*r),g[2*e+1]=h+m*(n+Y*r)}let _=e.upload(`outline-positions`,`float32x2`,g),v=e.upload(`outline-triangles`,`uint32x3`,Uint32Array.of(0,1,2,3,4,5)),y=e.allocate(`sample-projection`,`float32x2`,r);return e.graph.add({getCommandNodes:e=>[t(e,{id:`mesh-sampling-display`,operation:`MeshSamplingPreview`,invocationCount:r,bindings:[{name:`sampledPositions`,view:l.view,type:`f32`,access:`read`},{name:`sampleValidity`,view:d.view,type:`u32`,access:`read`},{name:`projected`,view:y.view,type:`f32`,access:`read_write`}],body:`
  var worldPosition = vec2f(-1.0);
  if (sampleValidity[sampleValidityOffset + index] != 0u) {
    let sourceIndex = sampledPositionsOffset + 3u * index;
    let east = sampledPositions[sourceIndex];
    let north = sampledPositions[sourceIndex + 1u];
    let elevation = sampledPositions[sourceIndex + 2u];
    worldPosition = vec2f(
      f32(${p}) + f32(${f}) * (east + ${J} * elevation),
      ${h} + ${m} * (north + ${Y} * elevation)
    );
  }
  let targetIndex = projectedOffset + 2u * index;
  projected[targetIndex] = worldPosition.x;
  projected[targetIndex + 1u] = worldPosition.y;`})]}),{outputs:{outlinePositions:_,outlineTriangles:v,projected:y,sourceTriangleRows:u},update:({seed:e,sampleIdOffset:t})=>c.write(F(e,0,t))}},interaction:D(O,{kind:`pad`,hint:`resample the mesh`,x:`seed`,y:`sampleIdOffset`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`triangles`,context:!0,positions:e.outlinePositions,triangles:e.outlineTriangles,count:e.outlineTriangles.length,alpha:.65},{layer:`dots`,positions:e.projected,values:e.sourceTriangleRows,ramp:`categorical`,range:[0,7],radius:2.4,alpha:.8}]});export{X as default};