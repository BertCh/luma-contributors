import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{m as n,o as r,s as i,u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{a as l,i as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as d,D as f,N as p,O as m,_ as h,j as g,v as _,w as v,x as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as b,c as x,i as S,n as C,o as ee,r as w,s as T,t as E}from"./poisson-glm-wgsl-BATiawpo.js";import{n as D}from"./dense-solve-wgsl-TACaV1qx.js";import{p as O,r as k}from"./wgsl-common-BKrfDSni.js";import{n as A}from"./define-run-CmSjKmXo.js";import{M as te,N as ne,R as re,z as j}from"./pointer-overlay-BrluZLp7.js";import{n as M,o as N}from"./text-fVlFSh6m.js";import{Bm as P}from"./entry-preview-BpX85BBF.js";var F=[`poisson`,`negative-binomial`],I=`spatial-interaction-glm`,L=1e-8,R=1e6,z=1e-7,B=.001,V=1024;function H(t,{tolerance:n=1e-5,dispersion:r=0}={}){e(I,`family`,t,F),y(I,`tolerance`,n,Math.fround(z),Math.fround(B));let i=t===`negative-binomial`;return y(I,`dispersion`,r,i?Math.fround(L):0,i?R:0),new Float32Array([n,r])}function ie(e){return e+e*(e+1)/2+1}function ae(e){let t=2*e,n=t+4;return{directionStart:e,validity:t,iterationCount:t+1,converged:t+2,validCount:t+3,invalidCount:n,length:n+1}}function oe(e){let t=e.covariateCount+1,n=ae(t),r=ie(t)-1,i=e.family===`negative-binomial`,o=`
const COVARIATE_COUNT: u32 = ${e.covariateCount}u;
const COEFFICIENT_COUNT: u32 = ${t}u;
const ROW_STATISTIC_COUNT: u32 = 4u;
const COEFFICIENTS_START: u32 = 0u;
const DIRECTION_START: u32 = ${n.directionStart}u;
const FIT_VALIDITY: u32 = ${n.validity}u;
const ITERATION_COUNT: u32 = ${n.iterationCount}u;
const CONVERGED: u32 = ${n.converged}u;
const VALID_COUNT: u32 = ${n.validCount}u;
const INVALID_COUNT: u32 = ${n.invalidCount}u;
// The equilibrated Schur pivot must be at least 1e-6 of its original diagonal.
const MINIMUM_PIVOT_RATIO: f32 = 1e-6;
// Keep exp(logMean) normal, and the largest exposure sum finite at the supported pair cap.
const MAXIMUM_ABSOLUTE_LOG_MEAN: f32 = ${a(60)};
const MAXIMUM_ABSOLUTE_COVARIATE: f32 = ${a(V)};
const MAXIMUM_FLOW: f32 = 16777216.0;
${O}
${k}
`,s=`
fn getPairState(row: u32) -> u32 {
  return ${e.pairState?`pairStates[pairStatesOffset + row]`:`1u`};
}
`,c=C(`covariates[covariatesOffset + row * COVARIATE_COUNT + column - 1u]`)+b(e.offset?`offsets[offsetsOffset + row]`:`0.0`),l=S(`fitState`),u=`
${E}
fn getInitialContribution(row: u32, field: u32) -> f32 {
  let rowState = getPairState(row);
  if (rowState == 2u) { return 0.0; }
  let flow = flows[flowsOffset + row];
  if (rowState == 0u) {
    return select(0.0, 1.0, field == 3u && (!isFiniteValue(flow) || flow != 0.0));
  }
  let logOffset = getLogOffset(row);
  var valid = rowState == 1u && isFiniteValue(flow) && flow >= 0.0 &&
    flow <= MAXIMUM_FLOW && floor(flow) == flow &&
    isFiniteValue(logOffset) && abs(logOffset) <= MAXIMUM_ABSOLUTE_LOG_MEAN;
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    let value = getDesignValue(row, column);
    valid = valid && isFiniteValue(value) && abs(value) <= MAXIMUM_ABSOLUTE_COVARIATE;
  }
  if (!valid) { return select(0.0, 1.0, field == 3u); }
  return getPoissonInitialTerm(field, flow, logOffset);
}
`,d=a(Math.fround(z)),f=a(B),p=a(Math.fround(L)),m=a(R);return{shape:o,pairState:s,design:c,linearPredictor:l,initialContribution:u,offsetExtentContribution:`
fn getOffsetExtentContribution(row: u32, field: u32) -> f32 {
  if (getPairState(row) != 1u) { return -MAXIMUM_ABSOLUTE_LOG_MEAN; }
  let logOffset = getLogOffset(row);
  if (!isFiniteValue(logOffset) || abs(logOffset) > MAXIMUM_ABSOLUTE_LOG_MEAN) {
    return -MAXIMUM_ABSOLUTE_LOG_MEAN;
  }
  return select(-logOffset, logOffset, field == 1u);
}
`,initialize:`
  let tolerance = parameters[parametersOffset];
  let dispersion = parameters[parametersOffset + 1u];
  let flowSum = totals[totalsOffset];
  let exposureSum = totals[totalsOffset + 1u];
  let validCount = totals[totalsOffset + 2u];
  let invalidCount = totals[totalsOffset + 3u];
  let valid = invalidCount == 0.0 && validCount >= f32(COEFFICIENT_COUNT) &&
    flowSum > 0.0 && isFiniteValue(flowSum) && exposureSum > 0.0 &&
    isFiniteValue(exposureSum) && isFiniteValue(tolerance) &&
    tolerance >= ${d} && tolerance <= ${f} &&
    ${i?`isFiniteValue(dispersion) && dispersion >= ${p} && dispersion <= ${m}`:`dispersion == 0.0`};
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    fitState[fitStateOffset + COEFFICIENTS_START + column] = 0.0;
    fitState[fitStateOffset + DIRECTION_START + column] = 0.0;
  }
  if (valid) {
    var intercept = log(flowSum) - log(exposureSum);
    ${e.offset?`
    let minimumOffset = -offsetExtrema[offsetExtremaOffset];
    let maximumOffset = offsetExtrema[offsetExtremaOffset + 1u];
    intercept = clamp(
      intercept,
      -MAXIMUM_ABSOLUTE_LOG_MEAN - minimumOffset,
      MAXIMUM_ABSOLUTE_LOG_MEAN - maximumOffset);
    // Zero is feasible even if rounding the limiting intercept put a trial just outside.
    if (intercept + minimumOffset < -MAXIMUM_ABSOLUTE_LOG_MEAN ||
        intercept + maximumOffset > MAXIMUM_ABSOLUTE_LOG_MEAN) { intercept = 0.0; }
    `:``}
    fitState[fitStateOffset + COEFFICIENTS_START] = intercept;
  }
  fitState[fitStateOffset + FIT_VALIDITY] = select(0.0, 1.0, valid);
  fitState[fitStateOffset + ITERATION_COUNT] = 0.0;
  fitState[fitStateOffset + CONVERGED] = 0.0;
  fitState[fitStateOffset + VALID_COUNT] = validCount;
  fitState[fitStateOffset + INVALID_COUNT] = invalidCount;
`,mapRows:`
  let start = rowStatisticsOffset + index * ROW_STATISTIC_COUNT;
  rowStatistics[start] = 0.0;
  rowStatistics[start + 1u] = 0.0;
  rowStatistics[start + 2u] = 0.0;
  rowStatistics[start + 3u] = 0.0;
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0 || getPairState(index) != 1u) { return; }
  let logMean = getLogOffset(index) + getLinearCombination(index, COEFFICIENTS_START);
  if (!isFiniteValue(logMean) || abs(logMean) > MAXIMUM_ABSOLUTE_LOG_MEAN) {
    rowStatistics[start + 3u] = 1.0;
    return;
  }
  let mean = exp(logMean);
  let flow = flows[flowsOffset + index];
  ${i?`
  let dispersion = parameters[parametersOffset + 1u];
  let denominator = 1.0 + dispersion * mean;
  rowStatistics[start] = (flow - mean) / denominator;
  rowStatistics[start + 1u] = mean / denominator;
  rowStatistics[start + 2u] = (1.0 + dispersion * flow) / denominator;`:`
  rowStatistics[start] = flow - mean;
  rowStatistics[start + 1u] = mean;
  rowStatistics[start + 2u] = 1.0;`}
`,informationContribution:`
${w(!0)}
fn getInformationContribution(row: u32, field: u32) -> f32 {
  let start = rowStatisticsOffset + row * ROW_STATISTIC_COUNT;
  if (field == ${r}u) {
    return rowStatistics[start + 3u];
  }
  // Excluded rows may carry nonfinite covariates, so avoid even a zero-weight product.
  let weight = rowStatistics[start + 1u];
  if (weight <= 0.0) { return 0.0; }
  return getPoissonInformationTerm(row, field, rowStatistics[start], weight);
}
`,stepContribution:`
fn getStepContribution(row: u32, field: u32) -> f32 {
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0) { return 0.0; }
  let start = rowStatisticsOffset + row * ROW_STATISTIC_COUNT;
  if (rowStatistics[start + 1u] <= 0.0) { return 0.0; }
  let curvatureRatio = rowStatistics[start + 2u];
  if (field == 1u) { return select(0.0, curvatureRatio, isFiniteValue(curvatureRatio)); }
  let change = getLinearCombination(row, DIRECTION_START);
  let finiteChange = isFiniteValue(change);
  if (field == 2u) { return select(1.0, 0.0, finiteChange && isFiniteValue(curvatureRatio)); }
  if (!finiteChange) { return 0.0; }
  return abs(change);
}
`,factorInformation:`
${D(t)}
fn loadInformation() -> array<f32, ${t**2}> {
  var matrix: array<f32, ${t**2}>;
  var field = COEFFICIENT_COUNT;
  for (var row = 0u; row < COEFFICIENT_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      matrix[row * COEFFICIENT_COUNT + column] = totals[totalsOffset + field];
      field = field + 1u;
    }
  }
  return matrix;
}
fn hasInvalidLogMean() -> bool {
  return totals[totalsOffset + ${r}u] != 0.0;
}
`,solve:`
  fitState[fitStateOffset + ITERATION_COUNT] += 1.0;
  if (hasInvalidLogMean()) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
    return;
  }
  var matrix = loadInformation();
  var factorization = factorDenseCholesky_${t}(&matrix, COEFFICIENT_COUNT, true, MINIMUM_PIVOT_RATIO);
  if (factorization.status != 0u) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
    return;
  }
  var direction: array<f32, ${t}>;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    direction[column] = totals[totalsOffset + column];
    if (!isFiniteValue(direction[column])) {
      fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
      return;
    }
  }
  if (!solveDenseCholesky_${t}(&matrix, &factorization, &direction)) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
    return;
  }
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    fitState[fitStateOffset + DIRECTION_START + column] = direction[column];
  }
`,advance:`
  let logMeanChange = totals[totalsOffset];
  let curvatureRatio = totals[totalsOffset + 1u];
  if (totals[totalsOffset + 2u] != 0.0) {
    fitState[fitStateOffset + FIT_VALIDITY] = 0.0;
  }
  if (fitState[fitStateOffset + FIT_VALIDITY] != 0.0) {
    if (logMeanChange <= parameters[parametersOffset]) {
      fitState[fitStateOffset + CONVERGED] = 1.0;
    } else {
      let step = min(1.0 / max(1.0, curvatureRatio), 0.5 / max(0.5, logMeanChange));
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let value = fitState[fitStateOffset + COEFFICIENTS_START + column] +
          step * fitState[fitStateOffset + DIRECTION_START + column];
        if (!isFiniteValue(value)) { fitState[fitStateOffset + FIT_VALIDITY] = 0.0; }
        fitState[fitStateOffset + COEFFICIENTS_START + column] = value;
      }
    }
  }
`,finalize:`
  var valid = fitState[fitStateOffset + FIT_VALIDITY] != 0.0 && !hasInvalidLogMean();
  let converged = fitState[fitStateOffset + CONVERGED] != 0.0;
  var uncertainty: array<f32, ${t}>;
  if (valid) {
    var matrix = loadInformation();
    var factorization = factorDenseCholesky_${t}(&matrix, COEFFICIENT_COUNT, true, MINIMUM_PIVOT_RATIO);
    valid = factorization.status == 0u;
    if (valid && converged) {
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let variance = getDenseCholeskyInverseDiagonal_${t}(&matrix, &factorization, column);
        valid = valid && isFiniteValue(variance) && variance > 0.0;
        uncertainty[column] = sqrt(variance);
      }
    }
  }
  fitState[fitStateOffset + FIT_VALIDITY] = select(0.0, 1.0, valid);
  fitState[fitStateOffset + CONVERGED] = select(0.0, 1.0, valid && converged);
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    coefficients[coefficientsOffset + column] = select(
      getNaN(), fitState[fitStateOffset + COEFFICIENTS_START + column], valid);
    standardErrors[standardErrorsOffset + column] = select(
      getNaN(), uncertainty[column], valid && converged);
  }
`,predict:`
  var prediction = getNaN();
  let rowState = getPairState(index);
  if (rowState == 0u && flows[flowsOffset + index] == 0.0) {
    prediction = 0.0;
  } else if (rowState == 1u && fitState[fitStateOffset + FIT_VALIDITY] != 0.0) {
    prediction = exp(getLogOffset(index) + getLinearCombination(index, COEFFICIENTS_START));
  }
  predictions[predictionsOffset + index] = prediction;
`,publishStatus:`
  let valid = fitState[fitStateOffset + FIT_VALIDITY] != 0.0;
  let converged = fitState[fitStateOffset + CONVERGED] != 0.0;
  validity[validityOffset] = select(0u, 1u, valid);
  validCount[validCountOffset] = u32(fitState[fitStateOffset + VALID_COUNT]);
  invalidCount[invalidCountOffset] = u32(fitState[fitStateOffset + INVALID_COUNT]);
  iterationCount[iterationCountOffset] = u32(fitState[fitStateOffset + ITERATION_COUNT]);
  convergedFlag[convergedFlagOffset] = select(0u, 1u, valid && converged);
  iterationLimitReached[iterationLimitReachedOffset] = select(
    0u, 1u, valid && !converged);
`}}var U=`GPUSpatialInteractionGLM`,W=32,se=7;function ce(e){return T(e)}function G(e,t,s){let{output:c,maximumIterations:l=64}=s,u=s.flows.length,f=s.covariateCount+1,p=ie(f),h=ce(u),g=ae(f).length,_=u*4,v=s.offset?2:0,y=e=>h.map(t=>ee(t,e)),b=2+h.length,S=[[u,W],[1,W],...y(p),...y(3)];for(let[n,r]of[[`row statistics`,_],[`information partials`,h[0]*p],[`initialization partials`,h[0]*4],[`offset extrema partials`,h[0]*v],[`step partials`,h[0]*3],[`fit state`,g],[`dispatch gate`,3*(2+2*h.length)]])d(e.device,t,n,r*4,`Reduce flows.length or covariateCount`),m(t,`${n} bytes`,r*4,e.device.limits.maxBufferSize);m(t,`storage bindings per shader stage`,se,e.device.limits.maxStorageBuffersPerShaderStage),m(t,`reduction workgroup storage bytes`,1024,e.device.limits.maxComputeWorkgroupStorageSize);for(let[r,i]of[...S,...y(4),...v?y(v):[]])n(e,{id:t,operation:t,invocationCount:r,workgroupSize:i,bindings:[]});let C=(n,r)=>o(e,`${t}-${n}`,`float32`,r),w=(e,t)=>h.map((n,r)=>C(`${e}-${r}`,n*t)),T=C(`fit-state`,g),E=C(`row-statistics`,_),D=w(`initial-partials`,4),O=s.offset?w(`offset-partials`,v):void 0,k=w(`information-partials`,p),A=w(`step-partials`,3),te=D[D.length-1],ne=k[k.length-1],re=A[A.length-1],j=r(e,{id:`${t}-dispatch`,operation:U,shapes:S}),M=K(`fitState`,T,`read`),N=K(`fitState`,T,`read_write`),P=K(`rowStatistics`,E,`read`),F=K(`parameters`,s.parameters,`read`),I=K(`flows`,s.flows,`read`),L=s.pairState?[K(`pairStates`,s.pairState,`read`)]:[],R=K(`covariates`,s.covariates,`read`),z=s.offset?[R,K(`offsets`,s.offset,`read`)]:[R],B=oe(s),V=[],H=(n,r,a,o,s=1,c)=>{V.push(i(e,{id:`${t}-${n}`,operation:U,bindings:r,declarations:B.shape+a,body:o,invocationCount:s,workgroupSize:W,...c===void 0?{}:j.getGate(c)}))},G=(n,r,i,a,o,s,c,l,d=`0.0`)=>{V.push(...x(e,{id:`${t}-${n}`,operation:U,rowCount:u,fieldCount:r,partials:i,leafBindings:a,leafDeclarations:o,leafExpression:`${s}(row, field)`,reduction:c,neutralValue:d,...l===void 0?{}:{gate:{dispatch:j,firstSlot:l}}}))};G(`initial-reduce`,4,D,[I,...L,...z],B.shape+B.pairState+B.design+B.initialContribution,`getInitialContribution`,`sum`),O&&G(`offset-extrema`,v,O,[...L,...z],B.shape+B.pairState+B.design+B.offsetExtentContribution,`getOffsetExtentContribution`,`max`,void 0,a(-60)),H(`initialize`,[K(`totals`,te,`read`),F,N,j.binding,...O?[K(`offsetExtrema`,O[O.length-1],`read`)]:[]],``,`${B.initialize}
  if (valid) { ${j.armWGSL} } else { ${j.disarmWGSL} }`);let q=(e,t)=>{H(`${e}-rows`,[I,...L,...z,M,K(`rowStatistics`,E,`read_write`),...s.family===`negative-binomial`?[F]:[]],B.pairState+B.design+B.linearPredictor,B.mapRows,u,t?0:void 0),G(`${e}-information`,p,k,[P,...z],B.shape+B.design+B.informationContribution,`getInformationContribution`,`sum`,t?2:void 0)};for(let e=0;e<l;e++){let t=`iteration-${e}`;q(t,!0),H(`${t}-solve`,[N,K(`totals`,ne,`read`)],B.factorInformation,B.solve,1,1),G(`${t}-step`,3,A,[M,P,...z],B.shape+B.design+B.linearPredictor+B.stepContribution,`getStepContribution`,`max`,b),H(`${t}-advance`,[N,F,K(`totals`,re,`read`),j.binding],``,`
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0 ||
      fitState[fitStateOffset + CONVERGED] != 0.0) { ${j.disarmWGSL} return; }
  ${B.advance}
  if (fitState[fitStateOffset + FIT_VALIDITY] == 0.0 ||
      fitState[fitStateOffset + CONVERGED] != 0.0) { ${j.disarmWGSL} }`)}return q(`final`,!1),H(`finalize`,[N,K(`totals`,ne,`read`),K(`coefficients`,c.coefficients,`read_write`),K(`standardErrors`,c.coefficientStandardErrors,`read_write`)],B.factorInformation,B.finalize),H(`predict`,[I,...L,...z,M,K(`predictions`,c.predictions,`read_write`)],B.pairState+B.design+B.linearPredictor,B.predict,u),H(`status`,[M,K(`validity`,c.validity,`read_write`),K(`validCount`,c.status.validCount,`read_write`),K(`invalidCount`,c.status.invalidCount,`read_write`),K(`iterationCount`,c.status.iterationCount,`read_write`),K(`convergedFlag`,c.status.converged,`read_write`),K(`iterationLimitReached`,c.status.iterationLimitReached,`read_write`)],``,B.publishStatus),V}function K(e,t,n){return{name:e,view:t,access:n,type:t.format===`float32`?`f32`:`u32`}}var q=2**20,le=[`validCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`],ue=class{id;props;estimatedCommandNodeCount;constructor(n){let r=s(n,[`id`,`family`,`flows`,`covariateCount`,`covariates`,`offset`,`pairState`,`parameters`,`maximumIterations`,`output`]);this.id=r.id??`spatial-interaction-glm`;let{id:i}=this,a={id:i,contributor:`GPUSpatialInteractionGLM`};t(i,r.output!=null,`output must supply all result views`);let o=s(r.output,[`predictions`,`coefficients`,`coefficientStandardErrors`,`validity`,`status`]);t(i,o.status!=null,`output.status must supply all status scalars`);let l=c(i,o.status,le);this.props=Object.freeze({...r,output:Object.freeze({...o,status:l})});let{covariateCount:d,maximumIterations:f=64,family:m=`poisson`}=this.props;e(i,`family`,m,F),h(i,`covariateCount`,d,1,8),h(i,`maximumIterations`,f,0,128);let y=de(this.props),b=fe(this.props.output);for(let[e,n]of Object.entries(y))(e!==`offset`&&e!==`pairState`||n!==void 0)&&(t(i,n!=null,`${e} must be one packed view`),g(n,e===`pairState`?[`uint32`]:[`float32`],a,e));for(let[e,t]of Object.entries(b)){let n=e===`output.validity`||e.startsWith(`output.status.`);g(t,n?[`uint32`]:[`float32`],a,e),n&&p(i,e,t,1)}let x=this.props.flows.length;h(i,`flows.length`,x,1,q),p(i,`covariates`,this.props.covariates,x*d),p(i,`parameters`,this.props.parameters,2),this.props.offset!==void 0&&p(i,`offset`,this.props.offset,x),this.props.pairState!==void 0&&p(i,`pairState`,this.props.pairState,x);for(let[e,n,r]of[[`output.predictions`,o.predictions,x],[`output.coefficients`,o.coefficients,d+1],[`output.coefficientStandardErrors`,o.coefficientStandardErrors,d+1]])t(i,n.length>=r,`${e} must have at least ${r} rows`);v(i,b,y),u(i,b,{separateDispatches:!0}),u(i,pe(o),{strictAlignedBindings:!0}),u(i,me(o),{strictAlignedBindings:!0});let S=ce(x).length,C=this.props.offset?3*S:2*S;this.estimatedCommandNodeCount=5+C+f*(3+2*S),_(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let t={...de(this.props),...fe(this.props.output)};return f(this.id,e,Object.values(t)),l(e,this.id,t),G(e,this.id,this.props)}};function de(e){let{flows:t,covariates:n,offset:r,pairState:i,parameters:a}=e;return{flows:t,covariates:n,offset:r,pairState:i,parameters:a}}function fe(e){return{"output.predictions":e.predictions,...pe(e),...me(e)}}function pe(e){return{"output.coefficients":e.coefficients,"output.coefficientStandardErrors":e.coefficientStandardErrors}}function me(e){return{"output.validity":e.validity,"output.status.validCount":e.status.validCount,"output.status.invalidCount":e.status.invalidCount,"output.status.iterationCount":e.status.iterationCount,"output.status.converged":e.status.converged,"output.status.iterationLimitReached":e.status.iterationLimitReached}}var J=[.13,.31,.96,.83],Y=[0,24],X=[`0, 0`,`1, 0`,`0, 1`,`1, 1`],Z=X.length,he=2,ge=[4,1,2,19],Q=4,_e=1,ve=2,$=Z*Q;function ye(e){return J[1]+(J[3]-J[1])*e/Y[1]}var be=A({parameters:P,caption:`Synthetic trip counts for four pairs of binary covariates. Drag a muted observation bar to update the blue fitted means. Negative binomial dispersion is fixed at 0.5.`,createInputs({world:e}){let t=X.map((t,n)=>j(J,e,(n*Q+_e+.5)/$));return{flows:Float32Array.from(ge),covariates:Float32Array.of(0,0,1,0,0,1,1,1),centers:t,index:ne(t.flatMap(e=>[e,0])),selected:0}},build(e,t,n){let r=n.family===0?`poisson`:`negative-binomial`,a=e.allocate(`observed-flows`,`float32`,Z),o=e.allocate(`fitted-flows`,`float32`,Z),s=e.upload(`covariates`,`float32`,t.covariates);e.graph.add(new ue({family:r,flows:a.view,covariateCount:he,covariates:s.view,parameters:e.upload(`parameters`,`float32`,H(r,{dispersion:r===`poisson`?0:.5})).view,maximumIterations:n.maximumIterations,output:{predictions:o.view,coefficients:e.allocate(`coefficients`,`float32`,3).view,coefficientStandardErrors:e.allocate(`standard-errors`,`float32`,3).view,validity:e.allocate(`validity`,`uint32`,1).view,status:{validCount:e.allocate(`valid-count`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view}}}));let c=e.allocate(`observed-bars`,`float32`,$),l=e.allocate(`fitted-bars`,`float32`,$),u=new Float32Array($);return e.graph.add({getCommandNodes:e=>[i(e,{id:`display-fitted-flows`,operation:`SpatialInteractionGLMDisplay`,invocationCount:Z,bindings:[{name:`predictions`,view:o.view,type:`f32`,access:`read`},{name:`fittedBars`,view:l.view,type:`f32`,access:`read_write`}],body:`
let slot = index * ${Q}u + ${ve}u;
fittedBars[fittedBarsOffset + slot] = predictions[predictionsOffset + index];`})]}),{outputs:{predictions:o,observedBars:c,fittedBars:l},update(){for(let e=0;e<Z;e++)u[e*Q+_e]=t.flows[e];a.write(t.flows),c.write(u)}}},rebuildOn:[`family`,`maximumIterations`],interaction:{kind:`drag`,hint:`adjust observed trips`,rest:({inputs:e,world:t})=>[e.centers[0]/t.width,1-ye(ge[0])],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=te(t.index,e.x,0,t.selected),{v:o}=re(J,r,e.x,e.y),s=Math.round(o*Y[1]),c=a!==t.selected||s!==t.flows[a];c&&(t.flows[t.selected]=ge[t.selected],t.flows[a]=s,t.selected=a);let l=i(n.predictions)?.[a];return{rerun:c,glyphs:[{shape:`dot`,at:[t.centers[a],ye(s)*r.height]}],readout:!c&&l!==void 0&&Number.isFinite(l)?`Observed ${s} · fit ${l.toFixed(1)}`:`Observed ${s} trips`}}},draw:({outputs:e,theme:t,world:n})=>{let{grid:r,...i}=M({rectangle:N(n,J),x:{categories:X,title:`Covariate pair`},y:{range:Y,ticks:[0,8,16,24],title:`Trips`}});return[{layer:`text`,context:!0,...r},{layer:`chart`,kind:`bars`,context:!0,values:e.observedBars,range:Y,rectangle:J,color:[...t.muted,.75]},{layer:`chart`,kind:`bars`,values:e.fittedBars,range:Y,rectangle:J,color:[...t.categories[0],1]},{layer:`text`,...i}]}});export{be as default};