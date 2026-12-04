import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,n,r}from"./interpolation-view-validation-C5WhSIZb.js";import{n as i,t as a}from"./interpolation-neighborhood-loss-C4tVwHjt.js";import{C as o,N as s,O as c,_ as l,g as u,j as d,k as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{d as _}from"./construction-snapshot-DoJVhTks.js";import{b as v,s as y}from"./spatial-context-DmS4L1rK.js";import{s as b,u as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./scaled-quotient-wgsl-UDyhQag6.js";import{n as T}from"./gpu-prediction-utils-C-tbUrS-.js";import{a as E,i as D,r as O}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as k,r as A,t as j}from"./graph-chunk-groups-Dy8Uitqd.js";import{n as M}from"./equilibrated-solve-wgsl-BSumuJHj.js";import{a as N,i as P,n as F,r as I,t as L}from"./interpolation-sample-index-DcTGK2Bb.js";import{c as R,l as z,u as B}from"./neighbor-search-kernels-iCBiohWU.js";var V=3402823e32,H=2**32,U=1024,W=2**62,G=2**-62,K=2**64,q=4,J=Object.freeze({...y,measure:`distance`}),Y=5,X=32,Z=class{id;spatialContext;props;neighborCount;degree;kernel;sampleIndex;estimatedCommandNodeCount;chunkPlan;neighborhoodLossViews;constructor(a){this.props=a=g(a,[`degree`,`epsilon`,`id`,`kernel`,`neighborCount`,`neighborhoodCapacity`,`neighborhoodOffsets`,`neighborhoods`,`neighborhoodWeights`,`neighborhoodStatus`,`output`,`parameters`,`positions`,`queries`,`sampleIndex`,`sampleSmoothing`,`searchRadius`,`smoothing`,`spatialContext`,`values`],[`values`,`status`]),this.id=a.id??`local-rbf`,r({id:this.id,contributor:`GPULocalRBF`},a,{positions:{required:!0,viewType:`data`,formats:[`float32x2`]},values:{required:!0,viewType:`data`,formats:[`float32`]},queries:{required:!0,viewType:`either`,formats:[`float32x2`]},neighborhoods:{required:!1,viewType:`data`,formats:[`uint32`]},neighborhoodOffsets:{required:!1,viewType:`data`,formats:[`uint32`]},parameters:{required:!1,viewType:`data`,formats:[`float32`]},sampleSmoothing:{required:!1,viewType:`data`,formats:[`float32`]},"output.values":{required:!0,viewType:`either`,formats:[`float32x4`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]}}),a.parameters!==void 0&&(s(this.id,`parameters`,a.parameters,3),e(this.id,a.epsilon===void 0&&a.smoothing===void 0&&a.searchRadius===void 0,`parameters must be supplied without scalar epsilon, smoothing or searchRadius`),m(this.id,a.output,{parameters:a.parameters})),this.spatialContext=v(this.id,a.spatialContext,J),this.kernel=a.kernel??`thin-plate-spline`,this.degree=a.degree??(this.kernel===`quintic`?2:[`thin-plate-spline`,`cubic`].includes(this.kernel)?1:this.kernel===`linear`||this.kernel===`multiquadric`?0:-1),this.neighborCount=a.neighborCount??16,l(this.id,`neighborCount`,this.neighborCount,1,32),f(this.id,`epsilon`,a.epsilon??1),h(this.id,`smoothing`,a.smoothing??0,0),a.searchRadius!==void 0&&a.searchRadius!==1/0&&f(this.id,`searchRadius`,a.searchRadius),a.neighborhoods&&!a.neighborhoodOffsets&&l(this.id,`neighborhoodCapacity`,a.neighborhoodCapacity??this.neighborCount),e(this.id,!(![-1,0,1,2].includes(this.degree)||![`thin-plate-spline`,`cubic`,`gaussian`,`linear`,`quintic`,`multiquadric`,`inverse-multiquadric`,`inverse-quadratic`].includes(this.kernel)||[`thin-plate-spline`,`cubic`].includes(this.kernel)&&this.degree<1||[`linear`,`multiquadric`].includes(this.kernel)&&this.degree<0||this.kernel===`quintic`&&this.degree<2||!Number.isFinite(a.epsilon??1)||!((a.epsilon??1)>0)||!Number.isFinite(a.smoothing??0)||!((a.smoothing??0)>=0)||!(a.searchRadius===void 0||a.searchRadius>0)),`kernel and degree must form a supported pair (degree -1..2; thin-plate-spline/cubic >= 1, linear/multiquadric >= 0, quintic = 2); epsilon must be finite and positive, smoothing finite and nonnegative, searchRadius positive when supplied`),e(this.id,!(a.positions.length!==a.values.length||a.sampleSmoothing&&a.sampleSmoothing.length!==a.positions.length||a.neighborhoodOffsets&&(!a.neighborhoods||a.neighborhoodOffsets.length!==a.queries.length+1)||a.neighborhoods&&!a.neighborhoodOffsets&&(!Number.isSafeInteger(a.neighborhoodCapacity??this.neighborCount)||(a.neighborhoodCapacity??this.neighborCount)<1||a.neighborhoods.length!==a.queries.length*(a.neighborhoodCapacity??this.neighborCount))||a.output.values.length<a.queries.length||a.output.status.length<a.queries.length),`values and sampleSmoothing must match positions.length; neighborhoodOffsets requires neighborhoods and queries.length + 1 rows; fixed neighborhoods must contain queries.length * neighborhoodCapacity entries; output.values/status must cover queries.length`);let o=i(this.id,a);this.neighborhoodLossViews=o;let _=[...o,a.positions,a.values,a.queries,a.neighborhoods,a.neighborhoodOffsets,a.sampleSmoothing];if(u(a.queries)||u(a.output.values)||u(a.output.status)){this.chunkPlan=O(this.id,{queries:a.queries,results:a.output.values,statuses:a.output.status});for(let e of this.chunkPlan.chunks)d(e.views.queries,[`float32x2`],`${this.id} queries`),d(e.views.results,[`float32x4`],`${this.id} output.values`),d(e.views.statuses,[`uint32`],`${this.id} output.status`)}else t(this.id,_.filter(e=>e!==void 0),[a.output.values,a.output.status]);D(this.id,a.output),n(this.id,Object.values(a.output),_);let y=a.sampleIndex??`auto`;e(this.id,[`auto`,`brute-force`,`grid`].includes(y),`sampleIndex must be 'auto', 'brute-force' or 'grid'`),e(this.id,!(a.neighborhoods&&y===`grid`),`sampleIndex 'grid' needs neighborhoods to be omitted`);let b=a.positions.length*a.queries.length;this.sampleIndex=a.neighborhoods?`supplied`:b>0&&(y===`grid`||y===`auto`&&a.positions.length>4096)?`grid`:`brute-force`,this.sampleIndex!==`supplied`&&c(this.id,this.sampleIndex===`grid`?`sampleIndex grid fallback work (samples times queries)`:`sampleIndex brute-force work (samples times queries)`,b,H);let x=(this.chunkPlan?.chunks.map(e=>e.length)??[a.queries.length]).reduce((e,t)=>e+Math.ceil(t/U),0),S=this.chunkPlan?.nonemptyChunkCount??1;this.estimatedCommandNodeCount=this.sampleIndex===`grid`?L+x*2+S*o.length:S*(1+o.length),p(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,chunkPlan:r,neighborhoodLossViews:i}=this;if(E(e,t,{positions:n.positions,values:n.values,parameters:n.parameters,queries:n.queries,results:n.output.values,statuses:n.output.status,neighborhoods:n.neighborhoods,neighborhoodOffsets:n.neighborhoodOffsets,sampleSmoothing:n.sampleSmoothing,...Object.fromEntries(i.map((e,t)=>[`neighborhoodLoss${t}`,e]))}),this.sampleIndex===`grid`)return this.getIndexedCommandNodes(e,i);if(!r){let r=n,o=this.getKernelProps(r);return c(t,`storage bindings`,o.bindings.length,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),[b(e,o),...a(e,t,i,r.output,n.queries.length)]}k(e,t,Y+Number(!!n.neighborhoods)+Number(!!n.neighborhoodOffsets)+Number(!!n.sampleSmoothing)+Number(!!n.parameters),X);let o=r.chunks.filter(e=>e.length>0).map(i=>{let a=this.getKernelProps({...n,queries:i.views.queries,output:{values:i.views.results,status:i.views.statuses}},`queryIndex`,`getChunkParameter(36u)`);return j(e,{...a,id:`${t}-chunk-${i.chunkIndex}`,pipelineId:`${t}-chunk`,rowBase:i.rowBase,totalLength:r.totalLength,parameterValues:n.neighborhoodOffsets?[n.neighborhoods.length]:void 0,body:`let queryIndex = getChunkParameter(0u) + index;\n${a.body}`})});for(let n of r.chunks)n.length>0&&o.push(...a(e,`${t}-chunk-${n.chunkIndex}`,i,{values:n.views.results,status:n.views.statuses},n.length));return o}getIndexedCommandNodes(e,t){let{id:n,props:r,neighborCount:i,chunkPlan:s}=this,c=`GPULocalRBF`,l=r.positions.length,u=i+Math.max(i,8),d=r,f=s?s.chunks.map(e=>({rowCount:e.length,id:`${n}-chunk-${e.chunkIndex}`,queries:e.views.queries,output:{values:e.views.results,status:e.views.statuses}})):[{rowCount:d.queries.length,id:n,queries:d.queries,output:d.output}],p=Math.min(U,Math.max(...f.map(e=>e.rowCount))),m=Math.ceil(Math.sqrt(l/2));k(e,n,6+Number(!!r.sampleSmoothing)+Number(!!r.parameters),X);for(let[t,r]of Object.entries({gridPositions:l*8,sortedTargets:l*12,cellOffsets:(m*m+1)*4,candidateRows:p*u*4,gridParameters:48}))o(e.device,n,t,r,`reduce the sample count`);let h=_(e,`${n}-index-rows`,`uint32`,p*u),g=this.getSampleBindings(),v=N(e,{id:`${n}-index`,operation:c,positions:r.positions,sampleBindings:g,sampleDeclarations:this.getSampleFilterWGSL()}),y=B(`knn`,v.gridSize),b=[...v.nodes];for(let r of f){for(let t=0;t<r.rowCount;t+=p){let i=Math.min(p,r.rowCount-t),a=`${r.id}-tile-${t}`,o=A(e,r.queries,t,i),s={values:A(e,r.output.values,t,i),status:A(e,r.output.status,t,i)};b.push(j(e,{id:`${a}-candidates`,pipelineId:`${n}-index-candidates`,operation:c,variant:`sample-index-candidates`,invocationCount:i,workgroupSize:X,bindings:[{name:`queries`,view:o,type:`f32`,access:`read`},{name:`parameters`,view:v.parameters,type:`f32`,access:`read`},{name:`cellOffsets`,view:v.cellOffsets,type:`u32`,access:`read`},{name:`sortedTargets`,view:v.sortedTargets,type:`u32`,access:`read`},{name:`candidates`,view:h,type:`u32`,access:`read_write`}],declarations:`${T({queries:2})}\n${y}\n${S}\n${F}\n${I}\n${R(u)}`,body:`for (var slot = 0u; slot < K; slot++) { candidates[candidatesOffset + index * K + slot] = 0xffffffffu; }
let query = read_queries(index);
let x = query.x;
let y = query.y;
if (!isFiniteValue(x) || !isFiniteValue(y)) { return; }
let lattice = readKrigingGridLattice();
let maximumMagnitude = max(max(abs(x), abs(y)),
  max(max(abs(lattice.minimumX), abs(lattice.maximumX)),
    max(abs(lattice.minimumY), abs(lattice.maximumY))));
if (!lattice.valid || !(lattice.cellWidth > 0.0) || !(lattice.cellHeight > 0.0) ||
    maximumMagnitude > ${x(W)}) {
  candidates[candidatesOffset + index * K] = GRID_RESCAN;
  return;
}
if (cellOffsets[cellOffsetsOffset + CELL_COUNT] == 0u) { return; }
var found = 0u;
var bestDistances: array<f32, ${u}>;
var bestIds: array<u32, ${u}>;
${z(`true`)}
for (var slot = 0u; slot < found; slot++) { candidates[candidatesOffset + index * K + slot] = bestIds[slot]; }`}));let l=this.getKernelProps({...d,queries:o,output:s,neighborhoods:h,neighborhoodCapacity:u});b.push(j(e,{...l,id:a,pipelineId:n}))}r.rowCount>0&&b.push(...a(e,r.id,t,r.output,r.rowCount))}return b}getSampleBindings(){let{props:e}=this;return[{name:`values`,view:e.values,type:`f32`,access:`read`},...e.sampleSmoothing?[{name:`sampleSmoothing`,view:e.sampleSmoothing,type:`f32`,access:`read`}]:[]]}getSampleFilterWGSL(){return`fn isUsableSample(sampleRow: u32) -> bool {
  let position = read_positions(sampleRow);
  ${this.props.sampleSmoothing?`let diagonal = sampleSmoothing[sampleSmoothingOffset + sampleRow]; if (!isFiniteValue(diagonal) || diagonal < 0.0) { return false; }`:``}
  return isFiniteValue(values[valuesOffset + sampleRow]) && isFiniteValue(position.x) && isFiniteValue(position.y);
}`}getKernelProps(e,t=`index`,n=`${e.neighborhoods?.length??0}u`){let{id:r,neighborCount:i,degree:a,kernel:o}=this,s=this.sampleIndex===`grid`,c=o===`inverse-multiquadric`,l=c?`  if (!isFiniteValue(separation) || separation >= ${x(K)}) {
    radialSeparationOutOfRange = true;
    return 0.0;
  }
`:``,u=c?`if (radialSeparationOutOfRange) {
  statuses[statusesOffset + index] = ${q}u;
  return;
}
`:``,d=e.parameters?`radialEpsilon`:x(e.epsilon??1),f=e.sampleSmoothing?`sampleSmoothing[sampleSmoothingOffset + neighbors[row]]`:e.parameters?`diagonalSmoothing`:x(e.smoothing??0),p=e.parameters?`querySearchRadius`:x(Number.isFinite(e.searchRadius)?e.searchRadius:V),m=e.parameters?`// Read binary32 words as integers so validation also sees signed zeros and subnormals.
let epsilonBits = parameters[parametersOffset];
let smoothingBits = parameters[parametersOffset + 1u];
let radiusBits = parameters[parametersOffset + 2u];
let positiveInfinityBits = 0x7f800000u;
if (epsilonBits == 0u || epsilonBits >= positiveInfinityBits ||
    (smoothingBits >= positiveInfinityBits && smoothingBits != 0x80000000u) ||
    radiusBits == 0u || radiusBits >= positiveInfinityBits) { return; }
radialEpsilon = bitcast<f32>(epsilonBits);
let diagonalSmoothing = bitcast<f32>(smoothingBits);
let querySearchRadius = bitcast<f32>(radiusBits);
`:``,h=e.neighborhoodCapacity??i,g=`
  if (sampleRow >= ${e.positions.length}u || !isUsableSample(sampleRow)) { continue; }
  let separation = distance(read_positions(sampleRow), query);
  ${s?`if (!isFiniteValue(separation)) { farthestCandidate = 3.4028234663852886e38; candidateDistanceUncertain = true; } else { farthestCandidate = max(farthestCandidate, separation); }`:``}
  if (!(separation <= ${p})) { continue; }
  var insertion = retained;
  for (var neighbor = 0u; neighbor < retained; neighbor++) { if (separation < distances[neighbor] || (separation == distances[neighbor] && sampleRow < neighbors[neighbor])) { insertion = neighbor; break; } }
  if (insertion >= ${i}u) { continue; }
  var shift = min(retained, ${i-1}u);
  loop { if (shift <= insertion) { break; } neighbors[shift] = neighbors[shift - 1u]; distances[shift] = distances[shift - 1u]; shift--; }
  neighbors[insertion] = sampleRow; distances[insertion] = separation; retained = min(retained + 1u, ${i}u);`,_=a<0?0:a===0?1:a===1?3:6,v=o===`thin-plate-spline`?`select(0.0, separation * separation * log(max(separation, 1e-30)), separation > 0.0)`:o===`cubic`?`separation * separation * separation`:o===`gaussian`?`exp(-separation * separation)`:o===`quintic`?`-pow(separation, 5.0)`:o===`multiquadric`?`-sqrt(1.0 + separation * separation)`:o===`inverse-multiquadric`?`inverseSqrt(1.0 + separation * separation)`:o===`inverse-quadratic`?`1.0 / (1.0 + separation * separation)`:`-separation`,y=o===`thin-plate-spline`?2:o===`cubic`?3:o===`quintic`?5:+(o===`linear`);return{id:r,operation:`GPULocalRBF`,variant:`${o}-${a}`,invocationCount:e.queries.length,workgroupSize:32,bindings:[{name:`positions`,view:e.positions,type:`f32`,access:`read`},...this.getSampleBindings(),{name:`queries`,view:e.queries,type:`f32`,access:`read`},{name:`results`,view:e.output.values,type:`f32`,access:`read_write`},{name:`statuses`,view:e.output.status,type:`u32`,access:`read_write`},...e.neighborhoodOffsets?[{name:`neighborhoodOffsets`,view:e.neighborhoodOffsets,type:`u32`,access:`read`}]:[],...e.neighborhoods?[{name:`neighborhoods`,view:e.neighborhoods,type:`u32`,access:`read`}]:[],...e.parameters?[{name:`parameters`,view:e.parameters,type:`u32`,access:`read`}]:[]],declarations:`${T({positions:2,queries:2},[`results`])}\n${C}\n${S}\n${w}\n${M(i+_)}
${this.getSampleFilterWGSL()}
${s?I:``}
var<private> radialScale: f32 = 1.0;
${e.parameters?`var<private> radialEpsilon: f32;
`:``}${c?`var<private> radialSeparationOutOfRange: bool = false;
`:``}fn radial(first: vec2<f32>, second: vec2<f32>) -> f32 {
  let separation = distance(first, second) * ${d} * radialScale;
${l}  return ${v};
}
fn scaleSmoothing(smoothing: f32, coordinateScale: f32) -> f32 {
  // Repeated divisions can reassociate into smoothing * pow(1 / scale, degree) on Metal.
  // Keep the power in integer exponents and a bounded [1/32, 1] mantissa instead.
  ${y>0?`let divisor = frexp(coordinateScale);
  return getScaledQuotient(smoothing, pow(divisor.fract, ${y}.0), 1.0, -${y} * divisor.exp);`:`return smoothing;`}
}
fn polynomial(position: vec2<f32>, column: u32) -> f32 {
  switch column { case 0u: { return 1.0; } case 1u: { return position.x; } case 2u: { return position.y; } case 3u: { return position.x * position.x; } case 4u: { return position.x * position.y; } default: { return position.y * position.y; } }
}`,body:`
write_results(index, vec4<f32>(getNaN(), 0.0, 0.0, 0.0));
statuses[statusesOffset + index] = 1u;
${m}let query = read_queries(index);
if (!isFiniteValue(query.x) || !isFiniteValue(query.y)) { return; }
var neighbors: array<u32, ${i}>;
var distances: array<f32, ${i}>;
var retained = 0u;
${e.neighborhoodOffsets?`let candidateBegin = neighborhoodOffsets[neighborhoodOffsetsOffset + ${t}]; let candidateEnd = neighborhoodOffsets[neighborhoodOffsetsOffset + ${t} + 1u]; if (candidateBegin > candidateEnd || candidateEnd > ${n}) { return; }`:``}
${s?`var listed = 0u;
var farthestCandidate = -1.0;
var candidateDistanceUncertain = false;
let candidateBase = neighborhoodsOffset + index * ${h}u;
let uncertified = neighborhoods[candidateBase] == GRID_RESCAN;
if (!uncertified) {
  for (var candidate = 0u; candidate < ${h}u; candidate++) {
    let sampleRow = neighborhoods[candidateBase + candidate];
    if (sampleRow < ${e.positions.length}u) { listed++; }
    ${g}
  }
}
let boundary = select(${p}, distances[${i-1}u], retained == ${i}u);
// Squared-distance ranking may split ties in distance(); certify a gap before trusting truncation.
let requiredGap = max(${x(G)}, boundary * ${x(1+P)});
if (uncertified || (listed == ${h}u && (candidateDistanceUncertain || !(farthestCandidate > requiredGap)))) {
  retained = 0u;
  for (var sampleRow = 0u; sampleRow < ${e.positions.length}u; sampleRow++) {
    ${g}
  }
}`:`for (var candidate = ${e.neighborhoodOffsets?`candidateBegin`:`0u`}; candidate < ${e.neighborhoodOffsets?`candidateEnd`:e.neighborhoods?`${h}u`:`${e.positions.length}u`}; candidate++) {
  let sampleRow = ${e.neighborhoods?`neighborhoods[neighborhoodsOffset + ${e.neighborhoodOffsets?``:`${t} * ${h}u + `}candidate]`:`candidate`};
  ${g}
}`}
if (retained == 0u || retained < ${_}u) { return; }
let coordinateScale = max(distances[retained - 1u], 1e-20);
${y>0?`radialScale = 1.0 / coordinateScale;`:``}
for (var row = 0u; row < retained; row++) {
  let position = read_positions(neighbors[row]);
  for (var column = 0u; column < retained; column++) { matrix[row * SYSTEM_CAPACITY + column] = radial(position, read_positions(neighbors[column])); }
  matrix[row * SYSTEM_CAPACITY + row] += scaleSmoothing(${f}, coordinateScale);
  right[row] = values[valuesOffset + neighbors[row]];
  for (var column = 0u; column < ${_}u; column++) {
    let value = polynomial((position - query) / coordinateScale, column);
    matrix[row * SYSTEM_CAPACITY + retained + column] = value;
    matrix[(retained + column) * SYSTEM_CAPACITY + row] = value;
  }
}
for (var row = 0u; row < ${_}u; row++) {
  right[retained + row] = 0.0;
  for (var column = 0u; column < ${_}u; column++) { matrix[(retained + row) * SYSTEM_CAPACITY + retained + column] = 0.0; }
}
statuses[statusesOffset + index] = 2u;
${u}if (!solveSystem(retained + ${_}u)) { results[resultsOffset + index * 4u + 1u] = pivotRatio; return; }
var prediction = ${_?`solution[retained]`:`0.0`};
for (var row = 0u; row < retained; row++) { prediction += solution[row] * radial(query, read_positions(neighbors[row])); }
${u}if (!isFiniteValue(prediction)) { return; }
write_results(index, vec4<f32>(prediction, pivotRatio, f32(retained), 0.0));
statuses[statusesOffset + index] = 0u;`}}};export{Z as t};