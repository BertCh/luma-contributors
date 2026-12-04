import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-pcg-DqXP2T_P.js";import{t as n}from"./gpu-reduction-3lRYdrui.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{b as o,s}from"./spatial-context-DmS4L1rK.js";import{C as c,N as l,O as u,P as d,_ as f,v as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,i as g,s as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as v}from"./gpu-prediction-utils-C-tbUrS-.js";import{p as y,r as b}from"./wgsl-common-BKrfDSni.js";import{s as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as C,r as w}from"./interpolation-view-validation-C5WhSIZb.js";import{t as T}from"./interpolation-construction-snapshot-DqTGU9hp.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{_m as O}from"./entry-preview-BpX85BBF.js";import{t as k}from"./grid-B-XGTu83.js";var A=2**-126;function j(e={},t=`global-rbf`){let n=e.epsilon??1,r=e.smoothing??0;return m(t,`epsilon`,n,A),m(t,`smoothing`,r,0),new Float32Array([n,r])}var M=`
fn validRBFParameters() -> bool {
  let epsilon = parameters[parametersOffset];
  let smoothing = parameters[parametersOffset + 1u];
  return isFiniteValue(epsilon) && epsilon >= ${S(A)} &&
    isFiniteValue(smoothing) && smoothing >= ${S(0)};
}`;function N(e){return`
fn evaluateRadial(first: vec2f, second: vec2f) -> f32 {
  let epsilon = parameters[parametersOffset];
  let difference = first - second;
  // A native difference can overflow even when its epsilon-scaled value is representable.
  let scaled = select(first * epsilon - second * epsilon, difference * epsilon,
    vec2<bool>(isFiniteValue(difference.x), isFiniteValue(difference.y)));
  if (!isFiniteValue(scaled.x) || !isFiniteValue(scaled.y)) { return 0.0; }
  let span = max(abs(scaled.x), abs(scaled.y));
  ${e===`gaussian`?`if (span >= 16.0) { return 0.0; }
  return exp(-dot(scaled, scaled));`:`if (span <= 1.0) {
    return ${e===`inverse-multiquadric`?`inverseSqrt(1.0 + dot(scaled, scaled))`:`1.0 / (1.0 + dot(scaled, scaled))`};
  }
  let inverseSpan = 1.0 / span;
  let normalized = scaled / span;
  let denominator = inverseSpan * inverseSpan + dot(normalized, normalized);
  return ${e===`inverse-multiquadric`?`inverseSpan * inverseSqrt(denominator)`:`(inverseSpan * inverseSpan) / denominator`};`}
}`}var P=1024,F=32,I=Math.floor(4294967295/F),L=256,R=64,z=[`code`,`complete`,`converged`,`iterationLimitReached`],B=j(),V=class{id;props;spatialContext;estimatedCommandNodeCount;maximumIterations;kernel;toleranceSquared;constructor(t){let n=T(t,[`id`,`spatialContext`,`positions`,`values`,`mask`,`queries`,`kernel`,`parameters`,`maximumIterations`,`toleranceSquared`,`output`],[`values`,`validity`,`status`]);this.id=n.id??`global-rbf`,e(this.id,!!n.output?.status&&typeof n.output.status==`object`,`output.status must supply scalar solver views`);let r=a(this.id,n.output.status,z);this.props=t=Object.freeze({...n,output:Object.freeze({...n.output,status:r})}),w({id:this.id,contributor:`GPUGlobalRBF`},t,{positions:{required:!0,viewType:`data`,formats:[`float32x2`]},values:{required:!0,viewType:`data`,formats:[`float32`]},mask:{required:!1,viewType:`data`,formats:[`uint32`]},queries:{required:!0,viewType:`data`,formats:[`float32x2`]},parameters:{required:!1,viewType:`data`,formats:[`float32`]},"output.values":{required:!0,viewType:`data`,formats:[`float32`]},"output.validity":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status.code":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status.complete":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status.converged":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status.iterationLimitReached":{required:!0,viewType:`data`,formats:[`uint32`]}}),this.spatialContext=o(this.id,t.spatialContext,{...s,measure:`distance`}),this.kernel=t.kernel??`gaussian`,e(this.id,[`gaussian`,`inverse-multiquadric`,`inverse-quadratic`].includes(this.kernel),`kernel must be gaussian, inverse-multiquadric or inverse-quadratic`),this.maximumIterations=t.maximumIterations??64,f(this.id,`maximumIterations`,this.maximumIterations,1,128);let c=t.toleranceSquared??1e-12;m(this.id,`toleranceSquared`,c,0),this.toleranceSquared=Math.fround(c),f(this.id,`positions.length`,t.positions.length,1,P),u(this.id,`queries.length`,t.queries.length,I),l(this.id,`values`,t.values,t.positions.length),t.mask&&l(this.id,`mask`,t.mask,t.positions.length);let h=i(t.output,[`values`,`validity`]);for(let[n,r]of Object.entries(h))e(this.id,r.length>=t.queries.length,`output.${n} must cover queries.length (${t.queries.length})`);for(let e of z)l(this.id,`output.status.${e}`,r[e],1);t.parameters&&l(this.id,`parameters`,t.parameters,2);let _={...h,...r};g(this.id,_),C(this.id,Object.values(_),[t.positions,t.values,t.mask,t.queries,t.parameters]),t.queries.length>0&&d(this.id,{"output.values":h.values,"output.validity":h.validity},{"output.status.code":r.code}),this.estimatedCommandNodeCount=L+R*this.maximumIterations,p(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:i,props:a}=this,{positions:o,queries:s,values:l,mask:d,output:f}=a,p=`GPUGlobalRBF`,m=this.kernel!==`gaussian`,g=o.length,C=g*g,w=S(this.toleranceSquared);h(e,i,{positions:o,queries:s,values:l,mask:d,parameters:a.parameters,prediction:f.values,validity:f.validity,...f.status}),u(i,`storage bindings`,8,e.device.limits.maxStorageBuffersPerShaderStage),c(e.device,i,`CSR values and column indices (each)`,C*4,`reduce positions.length`);let{nodes:T,parameters:E}=_(e,`${i}-parameters`,a.parameters??B),D=r(e,`${i}-offsets`,`uint32`,g+1),O=r(e,`${i}-columns`,`uint32`,C),k=r(e,`${i}-matrix`,`float32`,C),A=r(e,`${i}-usable`,`uint32`,g),j=r(e,`${i}-usable-count`,`uint32`,1),P=r(e,`${i}-right-hand-side`,`float32`,g),I=r(e,`${i}-solution`,`float32`,g),L=v({positions:2}),R=N(this.kernel);T.push(x(e,{id:`${i}-prepare-rows`,operation:p,variant:`prepare-rows`,invocationCount:g+1,bindings:[{name:`positions`,view:o,type:`f32`,access:`read`},{name:`values`,view:l,type:`f32`,access:`read`},...d?[{name:`mask`,view:d,type:`u32`,access:`read`}]:[],{name:`parameters`,view:E,type:`f32`,access:`read`},{name:`offsets`,view:D,type:`u32`,access:`read_write`},{name:`usable`,view:A,type:`u32`,access:`read_write`},{name:`right`,view:P,type:`f32`,access:`read_write`},{name:`coefficients`,view:I,type:`f32`,access:`read_write`}],declarations:`${L}\n${y}\n${M}`,body:`offsets[offsetsOffset + index] = index * ${g}u;
if (index == ${g}u) { return; }
let point = read_positions(index);
let observation = values[valuesOffset + index];
let keep = isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(observation)${d?` && mask[maskOffset + index] != 0u`:``};
usable[usableOffset + index] = select(0u, 1u, keep);
right[rightOffset + index] = select(0.0, observation, keep && validRBFParameters());
coefficients[coefficientsOffset + index] = 0.0;`})),T.push(x(e,{id:`${i}-assemble`,operation:p,variant:this.kernel,invocationCount:C,bindings:[{name:`positions`,view:o,type:`f32`,access:`read`},{name:`usable`,view:A,type:`u32`,access:`read`},{name:`parameters`,view:E,type:`f32`,access:`read`},{name:`columns`,view:O,type:`u32`,access:`read_write`},{name:`matrix`,view:k,type:`f32`,access:`read_write`}],declarations:`${L}\n${y}\n${M}\n${R}`,body:`let row = index / ${g}u;
let column = index % ${g}u;
columns[columnsOffset + index] = column;
var entry = select(0.0, 1.0, row == column);
if (validRBFParameters() && usable[usableOffset + row] != 0u && usable[usableOffset + column] != 0u) {
  if (row == column) { entry = 1.0 + parameters[parametersOffset + 1u]; }
  else { entry = evaluateRadial(read_positions(min(row, column)), read_positions(max(row, column))); }
}
matrix[matrixOffset + index] = entry;`})),T.push(...new n({id:`${i}-usable-count`,input:A,operation:`sum`,output:j}).getCommandNodes(e));let z=new t({id:`${i}-pcg`,rowOffsets:D,columnIndices:O,values:k,rhs:P,solution:I,columns:g,iterations:this.maximumIterations,toleranceSquared:this.toleranceSquared,spmvStatistics:{maxNonZerosPerRow:g}});T.push(...z.getCommandNodes(e));let{residualSquared:V,breakdown:H}=z.getResult(),U=r(e,`${i}-solver-diagnostics`,`uint32`,2);return T.push(x(e,{id:`${i}-stage-solver-diagnostics`,operation:p,variant:`stage-solver-diagnostics`,invocationCount:1,bindings:[{name:`residualSquared`,view:V.view,type:`f32`,access:`read`},{name:`breakdown`,view:H.view,type:`u32`,access:`read`},{name:`solverDiagnostics`,view:U,type:`u32`,access:`read_write`}],body:`solverDiagnostics[solverDiagnosticsOffset] = bitcast<u32>(residualSquared[residualSquaredOffset]);
solverDiagnostics[solverDiagnosticsOffset + 1u] = breakdown[breakdownOffset];`})),T.push(x(e,{id:`${i}-status`,operation:p,variant:`solver-status`,invocationCount:1,bindings:[{name:`parameters`,view:E,type:`f32`,access:`read`},{name:`usableCount`,view:j,type:`u32`,access:`read`},{name:`solverDiagnostics`,view:U,type:`u32`,access:`read`},{name:`code`,view:f.status.code,type:`u32`,access:`read_write`},{name:`complete`,view:f.status.complete,type:`u32`,access:`read_write`},{name:`converged`,view:f.status.converged,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:f.status.iterationLimitReached,type:`u32`,access:`read_write`}],declarations:`${y}\n${M}`,body:`let recursiveResidualSquared = bitcast<f32>(solverDiagnostics[solverDiagnosticsOffset]);
let solverBreakdown = solverDiagnostics[solverDiagnosticsOffset + 1u];
var resultCode = 0u;
if (!validRBFParameters()) { resultCode = 2u; }
else if (usableCount[usableCountOffset] == 0u) { resultCode = 1u; }
else if (solverBreakdown != 0u || !isFiniteValue(recursiveResidualSquared) || recursiveResidualSquared < 0.0) { resultCode = 3u; }
let metTolerance = resultCode == 0u && recursiveResidualSquared <= ${w};
code[codeOffset] = resultCode;
complete[completeOffset] = select(0u, 1u, metTolerance);
converged[convergedOffset] = select(0u, 1u, metTolerance);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, resultCode == 0u && !metTolerance);`})),s.length>0&&T.push(x(e,{id:`${i}-predict`,operation:p,variant:this.kernel,invocationCount:s.length*F,workgroupSize:F,guardIndex:!1,bindings:[{name:`positions`,view:o,type:`f32`,access:`read`},{name:`queries`,view:s,type:`f32`,access:`read`},{name:`parameters`,view:E,type:`f32`,access:`read`},{name:`usable`,view:A,type:`u32`,access:`read`},{name:`coefficients`,view:I,type:`f32`,access:`read`},{name:`code`,view:f.status.code,type:`u32`,access:`read`},{name:`predictions`,view:f.values,type:`f32`,access:`read_write`},{name:`validity`,view:f.validity,type:`u32`,access:`read_write`}],declarations:`${v({positions:2,queries:2})}\n${b}\n${y}\n${R}
var<workgroup> partialPrediction: array<f32, ${F}>;
${m?`var<workgroup> partialRangeFailure: array<u32, ${F}>;`:``}`,body:`if (workgroupIndex >= INVOCATION_COUNT / ${F}u) { return; }
let row = workgroupIndex;
let lane = localInvocationIndex;
let query = read_queries(row);
let validQuery = isFiniteValue(query.x) && isFiniteValue(query.y) && code[codeOffset] == 0u;
var prediction = 0.0;
${m?`var rangeFailure = 0u;`:``}
if (validQuery) {
  for (var sourceRow = lane; sourceRow < ${g}u; sourceRow += ${F}u) {
    if (usable[usableOffset + sourceRow] != 0u) {
      let basis = evaluateRadial(query, read_positions(sourceRow));
      ${m?`if (basis == 0.0) { rangeFailure = 1u; break; }`:``}
      prediction += coefficients[coefficientsOffset + sourceRow] * basis;
    }
  }
}
partialPrediction[lane] = prediction;
${m?`partialRangeFailure[lane] = rangeFailure;`:``}
workgroupBarrier();
for (var stride = ${F/2}u; stride > 0u; stride /= 2u) {
  if (lane < stride) {
    partialPrediction[lane] += partialPrediction[lane + stride];
    ${m?`partialRangeFailure[lane] |= partialRangeFailure[lane + stride];`:``}
  }
  workgroupBarrier();
}
if (lane == 0u) {
  let usablePrediction = validQuery && isFiniteValue(partialPrediction[0])${m?` && partialRangeFailure[0] == 0u`:``};
  predictions[predictionsOffset + row] = select(getNaN(), partialPrediction[0], usablePrediction);
  validity[validityOffset + row] = select(0u, 1u, usablePrediction);
}`})),T}},H=E({parameters:O,caption:`One Gaussian fit across six synthetic observations. The ring radius is 1/epsilon.`,createInputs({world:e}){return{grid:k(e,36),positions:Float32Array.of(.22*e.width,.58,.72*e.width,.58,.4*e.width,.76,.4*e.width,.28,.76*e.width,.24,.84*e.width,.78),observations:Float32Array.of(2,-1,-.75,1.1,.85,-1.4)}},build(e,{grid:t,positions:n,observations:r}){let i=e.upload(`samples`,`float32x2`,n),a=e.upload(`sample-values`,`float32`,r),o=t.columns*t.rows,s=e.allocate(`prediction`,`float32`,o),c=e.allocate(`parameters`,`float32`,2);return e.graph.add(new V({positions:i.view,values:a.view,queries:e.upload(`queries`,`float32x2`,t.centers).view,parameters:c.view,output:{values:s.view,validity:e.allocate(`validity`,`uint32`,o).view,status:{code:e.allocate(`code`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view}}})),{outputs:{prediction:s,samples:i,sampleValues:a},update:({epsilon:e,smoothing:t})=>c.write(j({epsilon:e,smoothing:t}))}},interaction:D(O,{kind:`pad`,hint:`shape the fit`,x:`epsilon`,y:`smoothing`,decorate:({epsilon:e},t)=>({glyphs:[{shape:`ring`,at:[t.x,t.y],radius:1/e,dashed:!0},{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.prediction,columns:e.grid.columns,rows:e.grid.rows,range:[-2,2],ramp:`diverging`,smoothing:!0},{layer:`dots`,context:!0,positions:t.samples,values:t.sampleValues,radius:5,range:[-2,2],ramp:`diverging`}]});export{H as default};