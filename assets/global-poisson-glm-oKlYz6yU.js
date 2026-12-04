import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u,r as d}from"./construction-snapshot-DoJVhTks.js";import{a as f,i as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as m,c as h,i as g,n as _,o as v,r as y,s as b,t as x}from"./poisson-glm-wgsl-BATiawpo.js";import{b as ee,d as S,m as te,o as ne,s as re,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as w}from"./dense-solve-wgsl-TACaV1qx.js";import{p as T,r as E}from"./wgsl-common-BKrfDSni.js";import{n as D}from"./define-run-CmSjKmXo.js";import{M as O,N as k,R as A,z as j}from"./pointer-overlay-BrluZLp7.js";import{n as M,o as N}from"./text-fVlFSh6m.js";import{ra as P}from"./entry-preview-BpX85BBF.js";var ie=`global-poisson-glm`,ae=`GPUGlobalPoissonGLM`,F=2**20,I=2**24,L=1024,R=1e-6,z=2**-126,B=1e-7,V=.001,H={OK:0,NO_USABLE_ROWS:1,ZERO_RESPONSE:2,RANK_DEFICIENT:3,NUMERICAL_FAILURE:4,INVALID_PARAMETERS:5,COEFFICIENT_PRECISION_LOSS:6,INFORMATION_UNDERFLOW:7};function U(e=1e-5){return l(ie,`tolerance`,e,Math.fround(B),Math.fround(V)),Float32Array.of(e)}function W(e,{predictorCount:t,maximumIterations:n=64},r,i){a(e,`predictorCount`,t,0,i?8:64),a(e,`maximumIterations`,n,0,i?128:4294967295),a(e,`response.length`,r,1,i?F:Math.floor(4294967295/Math.max(1,t)))}function oe(e){return 1+e+e*(e+1)/2}function se(e){let t=e.predictorCount+1,n=C(Math.fround(B)),r=C(Math.fround(V)),i=`
const COEFFICIENT_COUNT = ${t}u;
const ROW_WORDS = 3u;
const ROW_ELIGIBILITY = 0u;
const ROW_MEAN = 1u;
const ROW_RESIDUAL = 2u;

const CODE = 0u;
const VALID_COUNT = 1u;
const INVALID_COUNT = 2u;
const ITERATION_COUNT = 3u;
const CONVERGED = 4u;
const COEFFICIENT_START = 5u;
const DIRECTION_START = COEFFICIENT_START + COEFFICIENT_COUNT;

const OK = ${H.OK}.0;
const NO_USABLE_ROWS = ${H.NO_USABLE_ROWS}.0;
const ZERO_RESPONSE = ${H.ZERO_RESPONSE}.0;
const RANK_DEFICIENT = ${H.RANK_DEFICIENT}.0;
const NUMERICAL_FAILURE = ${H.NUMERICAL_FAILURE}.0;
const INVALID_PARAMETERS = ${H.INVALID_PARAMETERS}.0;
const INFORMATION_UNDERFLOW = ${H.INFORMATION_UNDERFLOW}.0;

const EXCLUDED_ROW = 0.0;
const USABLE_ROW = 1.0;
const INVALID_ROW = 2.0;
const MAXIMUM_LOG_MEAN = ${C(60)};
`,a=_(e.predictors?`predictors[predictorsOffset + row * ${e.predictorCount}u + column - 1u]`:void 0),o=m(e.offset?`logOffsets[logOffsetsOffset + row]`:`0.0`),s=g(`state`),c=`
  let rowBase = rowsOffset + index * ROW_WORDS;
  ${e.mask?`if (rowMask[rowMaskOffset + index] == 0u) {
    rows[rowBase + ROW_ELIGIBILITY] = EXCLUDED_ROW;
    return;
  }`:``}
  let observed = response[responseOffset + index];
  let offsetValue = getLogOffset(index);
  var valid = isFiniteValue(observed) && observed >= 0.0 &&
    observed <= ${C(I)} &&
    floor(observed) == observed && isFiniteValue(offsetValue) &&
    abs(offsetValue) <= ${C(20)};
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    let value = getDesignValue(index, column);
    valid = valid && isFiniteValue(value) &&
      abs(value) <= ${C(L)};
  }
  rows[rowBase + ROW_ELIGIBILITY] = select(INVALID_ROW, USABLE_ROW, valid);
`,l=`
${x}
fn getInitialContribution(row: u32, field: u32) -> f32 {
  let eligibility = rows[rowsOffset + row * ROW_WORDS + ROW_ELIGIBILITY];
  if (field == 3u) { return select(0.0, 1.0, eligibility == INVALID_ROW); }
  if (eligibility != USABLE_ROW) { return 0.0; }
  if (field >= 4u) {
    let predictorBits = bitcast<u32>(getDesignValue(row, field - 3u));
    return select(0.0, 1.0, (predictorBits & 0x7fffffffu) != 0u);
  }
  return getPoissonInitialTerm(field, response[responseOffset + row], getLogOffset(row));
}
`,u=`
  let tolerance = parameters[parametersOffset];
  let responseSum = initialTotals[initialTotalsOffset];
  let exposureSum = initialTotals[initialTotalsOffset + 1u];
  let validCount = initialTotals[initialTotalsOffset + 2u];
  var statusCode = OK;
  var intercept = 0.0;
  if (!isFiniteValue(tolerance) || tolerance < ${n} || tolerance > ${r}) {
    statusCode = INVALID_PARAMETERS;
  } else if (validCount == 0.0) {
    statusCode = NO_USABLE_ROWS;
  } else if (validCount < f32(COEFFICIENT_COUNT)) {
    statusCode = RANK_DEFICIENT;
  } else if (responseSum == 0.0) {
    statusCode = ZERO_RESPONSE;
  } else {
    intercept = log(responseSum) - log(exposureSum);
  }
  state[stateOffset + CODE] = statusCode;
  state[stateOffset + VALID_COUNT] = validCount;
  state[stateOffset + INVALID_COUNT] = initialTotals[initialTotalsOffset + 3u];
  state[stateOffset + ITERATION_COUNT] = 0.0;
  state[stateOffset + CONVERGED] = 0.0;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    state[stateOffset + COEFFICIENT_START + column] = select(0.0, intercept, column == 0u);
    state[stateOffset + DIRECTION_START + column] = 0.0;
  }
`,d=`
${y(!1)}
fn getInformationContribution(row: u32, field: u32) -> f32 {
  if (state[stateOffset + CODE] != OK) { return 0.0; }
  let rowBase = rowsOffset + row * ROW_WORDS;
  if (rows[rowBase + ROW_ELIGIBILITY] != USABLE_ROW) { return 0.0; }
  let mean = rows[rowBase + ROW_MEAN];
  if (field == 0u) { return select(0.0, 1.0, mean < 0.0); }
  if (mean < 0.0) { return 0.0; }
  return getPoissonInformationTerm(row, field - 1u, rows[rowBase + ROW_RESIDUAL], mean);
}
`,f=`
  if (state[stateOffset + CODE] != OK) { return; }
  if (totals[totalsOffset] != 0.0) {
    state[stateOffset + CODE] = NUMERICAL_FAILURE;
    return;
  }
  var matrix: array<f32, ${t**2}>;
  for (var row = 0u; row < COEFFICIENT_COUNT; row++) {
    let triangleStart = row * (row + 1u) / 2u;
    for (var column = 0u; column <= row; column++) {
      matrix[row * COEFFICIENT_COUNT + column] =
        totals[totalsOffset + 1u + COEFFICIENT_COUNT + triangleStart + column];
    }
    // A nonzero design column with a zero or subnormal weighted sum of squares has
    // lost binary32 range before factorization. A truly zero column stays a rank failure.
    if (row > 0u &&
        matrix[row * COEFFICIENT_COUNT + row] <
          ${C(z)} &&
        initialTotals[initialTotalsOffset + 3u + row] > 0.0) {
      state[stateOffset + CODE] = INFORMATION_UNDERFLOW;
      return;
    }
  }
  var factorization = factorDenseCholesky_${t}(
    &matrix, COEFFICIENT_COUNT, true, ${C(R)}
  );
  if (factorization.status != 0u) {
    state[stateOffset + CODE] = select(RANK_DEFICIENT, NUMERICAL_FAILURE, factorization.status == 1u);
    return;
  }
`;return{shape:i,design:a,logOffset:o,linearCombination:s,classify:c,initialContribution:l,initialize:u,mapRows:`
  let rowBase = rowsOffset + index * ROW_WORDS;
  if (state[stateOffset + CODE] != OK || rows[rowBase + ROW_ELIGIBILITY] != USABLE_ROW) { return; }
  let linear = getLinearCombination(index, COEFFICIENT_START) + getLogOffset(index);
  if (!isFiniteValue(linear) || abs(linear) > MAXIMUM_LOG_MEAN) {
    rows[rowBase + ROW_MEAN] = -1.0;
    rows[rowBase + ROW_RESIDUAL] = 0.0;
    return;
  }
  let mean = exp(linear);
  rows[rowBase + ROW_MEAN] = mean;
  rows[rowBase + ROW_RESIDUAL] = response[responseOffset + index] - mean;
`,informationContribution:d,factor:f,solve:`
${f}
  var direction: array<f32, ${t}>;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    direction[column] = totals[totalsOffset + 1u + column];
  }
  if (!solveDenseCholesky_${t}(&matrix, &factorization, &direction)) {
    state[stateOffset + CODE] = NUMERICAL_FAILURE;
    return;
  }
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    state[stateOffset + DIRECTION_START + column] = direction[column];
  }
`,stepContribution:`
fn getStepContribution(row: u32, field: u32) -> f32 {
  if (state[stateOffset + CODE] != OK ||
      rows[rowsOffset + row * ROW_WORDS + ROW_ELIGIBILITY] != USABLE_ROW) { return 0.0; }
  let change = getLinearCombination(row, DIRECTION_START);
  let finite = isFiniteValue(change);
  if (field == 1u) { return select(1.0, 0.0, finite); }
  if (!finite) { return 0.0; }
  return abs(change);
}
`,advance:`
  let maximumChange = totals[totalsOffset];
  if (totals[totalsOffset + 1u] != 0.0) {
    state[stateOffset + CODE] = NUMERICAL_FAILURE;
  } else {
    let step = 1.0 / max(1.0, maximumChange);
    var finite = true;
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      let updated = state[stateOffset + COEFFICIENT_START + column] +
        step * state[stateOffset + DIRECTION_START + column];
      state[stateOffset + COEFFICIENT_START + column] = updated;
      finite = finite && isFiniteValue(updated);
    }
    if (finite) {
      state[stateOffset + ITERATION_COUNT] += 1.0;
      state[stateOffset + CONVERGED] = select(0.0, 1.0, maximumChange <= parameters[parametersOffset]);
    } else {
      state[stateOffset + CODE] = NUMERICAL_FAILURE;
    }
  }
`,publishCoefficients:`
  coefficients[coefficientsOffset + index] = select(
    getNaN(), state[stateOffset + COEFFICIENT_START + index], state[stateOffset + CODE] == OK
  );
`,publishMeans:`
  let rowBase = rowsOffset + index * ROW_WORDS;
  var mean = getNaN();
  if (state[stateOffset + CODE] == OK && rows[rowBase + ROW_ELIGIBILITY] == USABLE_ROW) {
    mean = rows[rowBase + ROW_MEAN];
  }
  fittedMeans[fittedMeansOffset + index] = mean;
`,publishStatus:`
  let statusCode = state[stateOffset + CODE];
  let usable = statusCode == OK;
  let didConverge = usable && state[stateOffset + CONVERGED] == 1.0;
  validity[validityOffset] = u32(usable);
  validCount[validCountOffset] = u32(state[stateOffset + VALID_COUNT]);
  invalidCount[invalidCountOffset] = u32(state[stateOffset + INVALID_COUNT]);
  iterationCount[iterationCountOffset] = u32(state[stateOffset + ITERATION_COUNT]);
  converged[convergedOffset] = u32(didConverge);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !didConverge);
  code[codeOffset] = u32(statusCode);
`,finite:T,nan:E,cholesky:T+w(t)}}var G=32,ce=8;function K(e,n,r){let{output:a,maximumIterations:o=64}=r,s=r.response.length,c=r.predictorCount+1,l=b(s),u=4+r.predictorCount,d=oe(c),f=e=>l.map(t=>v(t,e)),p=f(d),m=f(2),g=[[s,G],[1,G],...p,...m],_=5+2*c,y=s*3;for(let[r,a]of[[`row statistics`,y],[`initial partials`,l[0]*u],[`information partials`,l[0]*d],[`step partials`,l[0]*2],[`fit state`,_],[`dispatch gate`,3*g.length]]){let o=a*4;t(e.device,n,r,o,`Reduce response.length or predictorCount`),i(n,`${r} bytes`,o,e.device.limits.maxBufferSize)}i(n,`storage bindings per shader stage`,ce,e.device.limits.maxStorageBuffersPerShaderStage),i(n,`reduction workgroup storage bytes`,1024,e.device.limits.maxComputeWorkgroupStorageSize);for(let[t,r]of[...g,...f(u)])te(e,{id:n,operation:n,invocationCount:t,workgroupSize:r,bindings:[]});let x=ae,C=(t,r)=>ee(e,`${n}-internal-${t}`,`float32`,r),w=C(`fit-state`,_),T=C(`row-statistics`,y),E=ne(e,{id:`${n}-internal-dispatch`,operation:n,shapes:g}),D=S(`state`,w),O=S(`state`,w,`read_write`),k=S(`rows`,T),A=S(`rows`,T,`read_write`),j=S(`response`,r.response),M=S(`parameters`,r.parameters),N=r.predictors?[S(`predictors`,r.predictors)]:[],P=r.offset?[S(`logOffsets`,r.offset)]:[],ie=r.mask?[S(`rowMask`,r.mask)]:[],F=se(r),I=(e,t)=>l.map((n,r)=>C(`${e}-${r}`,n*t)),L=I(`initial-partials`,u),R=I(`information-partials`,d),z=I(`step-partials`,2),B=S(`initialTotals`,L[l.length-1]),V=S(`totals`,R[l.length-1]),H=S(`totals`,z[l.length-1]),U=[],W=(t,r,i,a,o=1,s)=>{U.push(re(e,{id:`${n}-${t}`,operation:x,bindings:r,declarations:F.shape+i,body:a,invocationCount:o,workgroupSize:G,...s===void 0?{}:E.getGate(s)}))},K=(t,r,i,a,o,c,l,u)=>{U.push(...h(e,{id:`${n}-${t}`,operation:x,rowCount:s,fieldCount:r,partials:i,leafBindings:a,leafDeclarations:F.shape+o,leafExpression:c,reduction:l,neutralValue:`0.0`,...u===void 0?{}:{gate:{dispatch:E,firstSlot:u}}}))};W(`classify`,[j,...N,...P,...ie,A],F.finite+F.design+F.logOffset,F.classify,s),K(`initial`,u,L,[k,j,...P,...N],F.design+F.logOffset+F.initialContribution,`getInitialContribution(row, field)`,`sum`),W(`initialize`,[B,M,O,E.binding],F.finite,`
  ${F.initialize}
  if (statusCode == OK) { ${E.armWGSL} } else { ${E.disarmWGSL} }
`);let q=(e,t)=>{W(`${e}-rows`,[D,A,j,...N,...P],F.finite+F.design+F.logOffset+F.linearCombination,F.mapRows,s,t?0:void 0),K(`${e}-information`,d,R,[D,k,...N],F.design+F.informationContribution,`getInformationContribution(row, field)`,`sum`,t?2:void 0)};for(let e=0;e<o;e++){let t=`iteration-${e}`;q(t,!0),W(`${t}-solve`,[O,V,B],F.cholesky,F.solve,1,1),K(`${t}-step`,2,z,[D,k,...N],F.finite+F.design+F.linearCombination+F.stepContribution,`getStepContribution(row, field)`,`max`,2+l.length),W(`${t}-advance`,[O,H,M,E.binding],F.finite,`
  if (dispatch[dispatchOffset] == 0u) { return; }
  if (state[stateOffset + CODE] == OK) { ${F.advance} }
  if (state[stateOffset + CODE] != OK || state[stateOffset + CONVERGED] == 1.0) {
    ${E.disarmWGSL}
  }
`)}return q(`final`,!1),W(`check-final-rank`,[O,V,B],F.cholesky,F.factor),W(`publish-coefficients`,[D,S(`coefficients`,a.coefficients,`read_write`)],F.nan,F.publishCoefficients,c),W(`publish-means`,[D,k,S(`fittedMeans`,a.fittedMeans,`read_write`)],F.nan,F.publishMeans,s),W(`publish-status`,[D,S(`validity`,a.validity,`read_write`),S(`validCount`,a.status.validCount,`read_write`),S(`invalidCount`,a.status.invalidCount,`read_write`),S(`iterationCount`,a.status.iterationCount,`read_write`),S(`converged`,a.status.converged,`read_write`),S(`iterationLimitReached`,a.status.iterationLimitReached,`read_write`),S(`code`,a.status.code,`read_write`)],``,F.publishStatus),U}var q=[`validCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`code`],le=class{id;props;estimatedCommandNodeCount;constructor(t){let n=u(t,[`id`,`response`,`predictorCount`,`predictors`,`offset`,`mask`,`parameters`,`maximumIterations`,`output`]),i=n.id??`global-poisson-glm`;this.id=i;let a={id:i,contributor:ae};e(i,n.output!=null,`output must supply all result views`);let l=u(n.output,[`fittedMeans`,`coefficients`,`validity`,`status`]);e(i,l.status!=null,`output.status must supply all status scalars`);let f=d(i,l.status,q);this.props=Object.freeze({...n,output:Object.freeze({...l,status:f})});let m=ue(this.props),h=fe(this.props.output);o(n.response,[`float32`],a,`response`);let g=n.response.length,{predictorCount:_,maximumIterations:v=64}=n;W(i,n,g,!0),e(i,_===0==(n.predictors===void 0),`predictors must be supplied exactly when predictorCount is positive`);for(let[e,t]of Object.entries(m)){if(e===`response`||t===void 0&&(e===`predictors`||e===`offset`||e===`mask`))continue;o(t,e===`mask`?[`uint32`]:[`float32`],a,e);let n=e===`predictors`?g*_:e===`parameters`?1:g;r(i,e,t,n)}for(let[t,n]of Object.entries(h)){let s=t===`output.validity`||t.startsWith(`output.status.`);if(o(n,s?[`uint32`]:[`float32`],a,t),s)r(i,t,n,1);else{let r=t===`output.coefficients`?_+1:g;e(i,n.length>=r,`${t} must have at least ${r} rows`)}}c(i,h,m),p(i,h,{separateDispatches:!0}),p(i,de(this.props.output),{strictAlignedBindings:!0});let y=b(g).length;this.estimatedCommandNodeCount=7+2*y+v*(3+2*y),s(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let t={...ue(this.props),...fe(this.props.output)};return n(this.id,e,Object.values(t)),f(e,this.id,t),K(e,this.id,this.props)}};function ue({response:e,predictors:t,offset:n,mask:r,parameters:i}){return{response:e,predictors:t,offset:n,mask:r,parameters:i}}function de({validity:e,status:t}){return{"output.validity":e,"output.status.validCount":t.validCount,"output.status.invalidCount":t.invalidCount,"output.status.iterationCount":t.iterationCount,"output.status.converged":t.converged,"output.status.iterationLimitReached":t.iterationLimitReached,"output.status.code":t.code}}function fe(e){return{"output.fittedMeans":e.fittedMeans,"output.coefficients":e.coefficients,...de(e)}}var J=[0,8,7,5,2,4,3,9,10],Y=[1,3,2,1,1,5,2,4,1],pe=[0,0,0,0,1,0,1,0,0,1,0,1,1,1,1,1,1,1],me=8,X=J.length,Z=1,he=1,Q=[.13,.26,.96,.86],$=[0,16];function ge(e){let t=(e-he)/5;return Q[1]+t*(Q[3]-Q[1])}var _e=D({parameters:P,caption:`Bars show observed counts and dots show fitted counts from the GPU. Move across rows and up or down to change one exposure. The last row is masked.`,createInputs({world:e}){let t=J.map((t,n)=>j(Q,e,(n+.5)/X));return{centers:t,index:k(t.slice(0,me).flatMap(e=>[e,0])),logExposures:Float32Array.from(Y,e=>Math.log(e)),selectedRow:Z,exposure:Y[Z]}},build(e,t,n){let{predictorCount:r,maximumIterations:i}=n,a=e.upload(`response`,`float32`,Float32Array.from(J)),o=e.upload(`log-exposure`,`float32`,t.logExposures),s=e.allocate(`fitted-means`,`float32`,X),c=e.upload(`row-indices`,`float32`,Float32Array.from(J,(e,t)=>t+.5)),l=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new le({response:a.view,predictorCount:r,predictors:r?e.upload(`predictors`,`float32`,Float32Array.from(pe.filter((e,t)=>t%2<r))).view:void 0,offset:o.view,mask:e.upload(`mask`,`uint32`,Uint32Array.from(J,(e,t)=>Number(t<me))).view,parameters:e.upload(`parameters`,`float32`,U()).view,maximumIterations:i,output:{coefficients:e.allocate(`coefficients`,`float32`,r+1).view,fittedMeans:s.view,validity:l(`validity`),status:{validCount:l(`valid-count`),invalidCount:l(`invalid-count`),iterationCount:l(`iteration-count`),converged:l(`converged`),iterationLimitReached:l(`iteration-limit-reached`),code:l(`code`)}}})),{outputs:{response:a,fittedMeans:s,rowIndices:c},update:()=>o.write(t.logExposures)}},rebuildOn:[`predictorCount`,`maximumIterations`],interaction:{kind:`drag`,hint:`adjust row exposure`,rest:({inputs:e,world:t,toUnit:n})=>n([e.centers[Z],ge(Y[Z])*t.height]),resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=O(t.index,e.x,0,t.selectedRow),{v:o}=A(Q,r,e.x,e.y),s=he+Math.round(o*5*4)/4,c=a!==t.selectedRow||s!==t.exposure;c&&(t.logExposures[t.selectedRow]=Math.log(Y[t.selectedRow]),t.logExposures[a]=Math.log(s),t.selectedRow=a,t.exposure=s);let l=i(n.fittedMeans)?.[a];return{rerun:c,glyphs:[{shape:`ring`,at:[t.centers[a],ge(s)*r.height],radius:.017}],readout:!c&&l!==void 0&&Number.isFinite(l)?`Exposure ${s} · fit ${l.toFixed(1)}`:`Exposure ${s}`}}},draw:({outputs:e,theme:t,world:n})=>{let{grid:r,...i}=M({rectangle:N(n,Q),x:{categories:J.map((e,t)=>String(t+1)),title:`Observation`},y:{range:$,ticks:[0,4,8,12,16],title:`Count`}});return[{layer:`text`,context:!0,...r},{layer:`chart`,kind:`bars`,context:!0,values:e.response,rectangle:Q,range:$,color:[...t.muted,.7]},{layer:`chart`,kind:`scatter`,values:e.fittedMeans,xValues:e.rowIndices,xRange:[0,X],rectangle:Q,range:$,radius:10,color:[...t.categories[0],1]},{layer:`text`,...i}]}});export{_e as default};