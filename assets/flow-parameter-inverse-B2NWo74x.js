import{a as e,d as t,f as n,h as r,i,l as a,o,p as s,r as c,t as l,u}from"./field-sampling-wgsl-CAZlgj1C.js";import{b as d}from"./spatial-context-DmS4L1rK.js";import{r as f}from"./analysis-validation-error-CvcPbFHS.js";import{d as p,n as m,r as h}from"./construction-snapshot-DoJVhTks.js";import{C as g,N as _,O as v,_ as y,j as b,v as x,w as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as C,i as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as T,r as ee}from"./sorted-segment-sums-CXGMYNg_.js";import{r as E}from"./wgsl-common-BKrfDSni.js";import{c as D,d as O,o as k,s as A,t as te,u as j}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as M}from"./define-run-CmSjKmXo.js";import{a as N}from"./pointer-overlay-BrluZLp7.js";import{rn as P}from"./entry-preview-BpX85BBF.js";var F=`
const TRIAL_PARAMETER: u32 = 0u;
const ACCEPTED_PARAMETER: u32 = 1u;
const ACCEPTED_LOSS: u32 = 2u;
const ACCEPTED_GRADIENT: u32 = 3u;
const ACCEPTED_SENSITIVITY: u32 = 4u;
const ITERATION_COUNT: u32 = 5u;
const FIT_VALIDITY: u32 = 6u;
const CONVERGED: u32 = 7u;
const INVALID_COUNT: u32 = 8u;
const STEP_SCALE: u32 = 9u;
const LAST_TRIAL_ACCEPTED: u32 = 10u;
const DESCENT_AVAILABLE: u32 = 11u;
`,I=`
const SQUARED_ERROR_SEGMENT: u32 = 0u;
const ERROR_CHANGE_SEGMENT: u32 = 1u;
const LOWER_GRADIENT_SEGMENT: u32 = 2u;
const UPPER_GRADIENT_SEGMENT: u32 = 3u;
const LOWER_SENSITIVITY_SEGMENT: u32 = 4u;
const UPPER_SENSITIVITY_SEGMENT: u32 = 5u;
const LOWER_COUNT_SEGMENT: u32 = 6u;
const UPPER_COUNT_SEGMENT: u32 = 7u;
const VALID_COUNT_SEGMENT: u32 = 8u;
const INVALID_COUNT_SEGMENT: u32 = 9u;
`,L=`
const INITIAL_PARAMETER: u32 = 4u;
const MINIMUM_PARAMETER: u32 = 5u;
const MAXIMUM_PARAMETER: u32 = 6u;
const LOSS_TOLERANCE: u32 = 7u;
const MINIMUM_SENSITIVITY: u32 = 8u;
`,ne=`
fn areFitParametersValid() -> bool {
  let initial = parameters[parametersOffset + INITIAL_PARAMETER];
  let lower = parameters[parametersOffset + MINIMUM_PARAMETER];
  let upper = parameters[parametersOffset + MAXIMUM_PARAMETER];
  let tolerance = parameters[parametersOffset + LOSS_TOLERANCE];
  let sensitivityFloor = parameters[parametersOffset + MINIMUM_SENSITIVITY];
  return isValidFieldExtent(getFieldExtent()) &&
    isFiniteValue(initial) && isFiniteValue(lower) && isFiniteValue(upper) &&
    lower >= -${j(u)} &&
    upper <= ${j(u)} &&
    lower < upper && initial >= lower && initial <= upper &&
    isFiniteValue(tolerance) && tolerance >= 0.0 &&
    tolerance <= ${j(a)} &&
    isFiniteValue(sensitivityFloor) &&
    sensitivityFloor >= ${j(n)} &&
    sensitivityFloor <= ${j(t)};
}
`,R=`
fn isUsablePair(value: vec2f) -> bool {
  return isFinitePair(value) && all(abs(value) <= vec2f(${j(a)}));
}
`,re=`
fn getLagDerivative(local: vec2f, cellSize: vec2f, direction: vec2f, side: f32) -> vec2f {
  // The side determines which patch the lag change enters. The chain rule below
  // still uses the derivative with respect to increasing lag on BOTH sides.
  let indexDirection = side * sign(direction) * sign(cellSize);
  if ((local.x == 0.0 && indexDirection.x < 0.0) || (local.y == 0.0 && indexDirection.y < 0.0)) {
    return vec2f(getNaN());
  }
  let footprint = getFieldFootprint(local - vec2f(0.5), indexDirection);
  if (!footprint.validity) {
    return vec2f(getNaN());
  }
  var derivative = vec2f(0.0);
  if (footprint.interpolates.x && direction.x != 0.0) {
    derivative = getPositionDerivativeX(footprint, cellSize.x) * direction.x;
  }
  if (footprint.interpolates.y && direction.y != 0.0) {
    derivative += getPositionDerivativeY(footprint, cellSize.y) * direction.y;
  }
  return derivative;
}
`,ie=`
  let positionWord = positionsOffset + 2u * index;
  let directionWord = directionsOffset + 2u * index;
  let direction = vec2f(directions[directionWord], directions[directionWord + 1u]);
  let basePosition = vec2f(positions[positionWord], positions[positionWord + 1u]);
  let predictionWord = predictionsOffset + 6u * index;
  let acceptedWord = acceptedVelocitiesOffset + 2u * index;
  if (state[stateOffset + LAST_TRIAL_ACCEPTED] != 0.0) {
    // The preceding trial still occupies this row. Preserve it before overwriting
    // the trial scratch. Rejected trials leave the accepted velocity untouched.
    acceptedVelocities[acceptedWord] = predictions[predictionWord];
    acceptedVelocities[acceptedWord + 1u] = predictions[predictionWord + 1u];
  }
  var predicted = vec2f(getNaN());
  var lowerDerivative = vec2f(getNaN());
  var upperDerivative = vec2f(getNaN());
  if (isFinitePair(basePosition) && isUsablePair(direction)) {
    let parameter = state[stateOffset + TRIAL_PARAMETER];
    let position = basePosition + parameter * direction;
    if (isFinitePair(position)) {
      let extent = getFieldExtent();
      let forward = sampleField(position, extent);
      if (forward.z != 0.0 && isUsablePair(forward.xy)) {
        let local = (position - extent.xy) / extent.zw;
        let centre = local - vec2f(0.5);
        if (getFieldFootprint(centre, vec2f(0.0)).validity) {
          predicted = forward.xy;
          if (parameter > parameters[parametersOffset + MINIMUM_PARAMETER]) {
            lowerDerivative = getLagDerivative(local, extent.zw, direction, -1.0);
          }
          if (parameter < parameters[parametersOffset + MAXIMUM_PARAMETER]) {
            upperDerivative = getLagDerivative(local, extent.zw, direction, 1.0);
          }
        }
      }
    }
  }
  predictions[predictionWord] = predicted.x;
  predictions[predictionWord + 1u] = predicted.y;
  predictions[predictionWord + 2u] = lowerDerivative.x;
  predictions[predictionWord + 3u] = lowerDerivative.y;
  predictions[predictionWord + 4u] = upperDerivative.x;
  predictions[predictionWord + 5u] = upperDerivative.y;
`,ae=`
fn sameFloatWord(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}

fn isSupportedError(predicted: vec2f, observed: vec2f, error: vec2f) -> bool {
  let magnitude = max(abs(error.x), abs(error.y));
  return magnitude >= ${j(s)} ||
    (sameFloatWord(predicted.x, observed.x) && sameFloatWord(predicted.y, observed.y));
}
`;function z(e,t){return`
  let predictionWord = predictionsOffset + 6u * index;
  let observedWord = observedVelocitiesOffset + 2u * index;
  var squaredError = 0.0;
  var errorChange = 0.0;
  var lowerGradient = 0.0;
  var upperGradient = 0.0;
  var lowerSensitivity = 0.0;
  var upperSensitivity = 0.0;
  var lowerCount = 0.0;
  var upperCount = 0.0;
  var valid = 0.0;
  var invalid = 0.0;
  if (${t?`mask[maskOffset + index] != 0u`:`true`}) {
    let predicted = vec2f(predictions[predictionWord], predictions[predictionWord + 1u]);
    let observed = vec2f(observedVelocities[observedWord], observedVelocities[observedWord + 1u]);
    let error = predicted - observed;
    if (isUsablePair(predicted) && isUsablePair(observed) && isSupportedError(predicted, observed, error)) {
      squaredError = dot(error, error);
      if (state[stateOffset + ITERATION_COUNT] != 0.0) {
        let acceptedWord = acceptedVelocitiesOffset + 2u * index;
        let accepted = vec2f(acceptedVelocities[acceptedWord], acceptedVelocities[acceptedWord + 1u]);
        let acceptedError = accepted - observed;
        // Componentwise change of squared residuals. An unchanged component
        // contributes exactly zero even when it dominates both total losses.
        errorChange = dot(predicted - accepted, error + acceptedError);
      }
      let lowerDerivative = vec2f(predictions[predictionWord + 2u], predictions[predictionWord + 3u]);
      if (isUsablePair(lowerDerivative)) {
        lowerGradient = dot(error, lowerDerivative);
        lowerSensitivity = dot(lowerDerivative, lowerDerivative);
        lowerCount = 1.0;
      }
      let upperDerivative = vec2f(predictions[predictionWord + 4u], predictions[predictionWord + 5u]);
      if (isUsablePair(upperDerivative)) {
        upperGradient = dot(error, upperDerivative);
        upperSensitivity = dot(upperDerivative, upperDerivative);
        upperCount = 1.0;
      }
      valid = 1.0;
    } else {
      invalid = 1.0;
    }
  }
  let firstWord = contributionsOffset + index;
  contributions[firstWord + SQUARED_ERROR_SEGMENT * ${e}u] = squaredError;
  contributions[firstWord + ERROR_CHANGE_SEGMENT * ${e}u] = errorChange;
  contributions[firstWord + LOWER_GRADIENT_SEGMENT * ${e}u] = lowerGradient;
  contributions[firstWord + UPPER_GRADIENT_SEGMENT * ${e}u] = upperGradient;
  contributions[firstWord + LOWER_SENSITIVITY_SEGMENT * ${e}u] = lowerSensitivity;
  contributions[firstWord + UPPER_SENSITIVITY_SEGMENT * ${e}u] = upperSensitivity;
  contributions[firstWord + LOWER_COUNT_SEGMENT * ${e}u] = lowerCount;
  contributions[firstWord + UPPER_COUNT_SEGMENT * ${e}u] = upperCount;
  contributions[firstWord + VALID_COUNT_SEGMENT * ${e}u] = valid;
  contributions[firstWord + INVALID_COUNT_SEGMENT * ${e}u] = invalid;
`}function oe(e,t,n){return`
  let iteration = u32(state[stateOffset + ITERATION_COUNT]);
  let invalidCount = sums[sumsOffset + INVALID_COUNT_SEGMENT];
  let validCount = sums[sumsOffset + VALID_COUNT_SEGMENT];
  if (iteration == 0u) {
    state[stateOffset + INVALID_COUNT] = invalidCount;
    if (invalidCount != 0.0 || validCount == 0.0) { return; }
    state[stateOffset + FIT_VALIDITY] = 1.0;
  }
  let lower = parameters[parametersOffset + MINIMUM_PARAMETER];
  let upper = parameters[parametersOffset + MAXIMUM_PARAMETER];
  let accepted = iteration == 0u || (invalidCount == 0.0 && sums[sumsOffset + ERROR_CHANGE_SEGMENT] < 0.0);
  state[stateOffset + LAST_TRIAL_ACCEPTED] = select(0.0, 1.0, accepted);
  if (accepted) {
    let trialParameter = state[stateOffset + TRIAL_PARAMETER];
    let trialLoss = 0.5 * sums[sumsOffset + SQUARED_ERROR_SEGMENT] / validCount;
    let lowerAvailable = trialParameter > lower && sums[sumsOffset + LOWER_COUNT_SEGMENT] == validCount;
    let upperAvailable = trialParameter < upper && sums[sumsOffset + UPPER_COUNT_SEGMENT] == validCount;
    let lowerGradient = sums[sumsOffset + LOWER_GRADIENT_SEGMENT] / validCount;
    let upperGradient = sums[sumsOffset + UPPER_GRADIENT_SEGMENT] / validCount;
    let lowerSensitivity = sums[sumsOffset + LOWER_SENSITIVITY_SEGMENT] / validCount;
    let upperSensitivity = sums[sumsOffset + UPPER_SENSITIVITY_SEGMENT] / validCount;
    let sensitivityFloor = parameters[parametersOffset + MINIMUM_SENSITIVITY];
    let lowerDescent = lowerAvailable && lowerSensitivity >= sensitivityFloor && lowerGradient > 0.0;
    let upperDescent = upperAvailable && upperSensitivity >= sensitivityFloor && upperGradient < 0.0;
    // Prefer the steeper usable descent. With no ranked descent, report the most
    // sensitive available side. Never infer stationarity from an unavailable side.
    let useLower = lowerAvailable && (
      (lowerDescent && (!upperDescent || lowerGradient > -upperGradient)) ||
      (!lowerDescent && !upperDescent && (!upperAvailable || lowerSensitivity > upperSensitivity))
    );
    let chosenGradient = select(select(0.0, upperGradient, upperAvailable), lowerGradient, useLower);
    let chosenSensitivity = select(select(0.0, upperSensitivity, upperAvailable), lowerSensitivity, useLower);
    let stationary = (trialParameter == lower || (lowerAvailable && lowerGradient <= 0.0)) &&
      (trialParameter == upper || (upperAvailable && upperGradient >= 0.0));
    let converged = sqrt(2.0 * trialLoss) <= parameters[parametersOffset + LOSS_TOLERANCE] ||
      (chosenSensitivity >= sensitivityFloor && stationary);

    state[stateOffset + ACCEPTED_PARAMETER] = trialParameter;
    state[stateOffset + ACCEPTED_LOSS] = trialLoss;
    state[stateOffset + ACCEPTED_GRADIENT] = chosenGradient;
    state[stateOffset + ACCEPTED_SENSITIVITY] = chosenSensitivity;
    state[stateOffset + CONVERGED] = select(0.0, 1.0, converged);
    state[stateOffset + DESCENT_AVAILABLE] = select(0.0, 1.0, lowerDescent || upperDescent);
    state[stateOffset + STEP_SCALE] = 1.0;
  } else {
    state[stateOffset + STEP_SCALE] *= 0.5;
  }

  lossHistory[lossHistoryOffset + iteration] = state[stateOffset + ACCEPTED_LOSS];
  if (state[stateOffset + CONVERGED] != 0.0 || iteration >= ${e}u ||
      state[stateOffset + DESCENT_AVAILABLE] == 0.0) { return; }

  let gradient = state[stateOffset + ACCEPTED_GRADIENT];
  let sensitivity = state[stateOffset + ACCEPTED_SENSITIVITY];
  let parameter = state[stateOffset + ACCEPTED_PARAMETER];

  // Bound the correction before dividing, including for very small nonzero sensitivity.
  var projected = parameter;
  if (gradient >= sensitivity * (parameter - lower)) {
    projected = lower;
  } else if (gradient <= sensitivity * (parameter - upper)) {
    projected = upper;
  } else {
    projected = clamp(parameter - gradient / sensitivity, lower, upper);
  }
  let stepScale = state[stateOffset + STEP_SCALE];
  var nextParameter = projected;
  if (stepScale != 1.0) {
    nextParameter = clamp(parameter + stepScale * (projected - parameter), lower, upper);
  }
  state[stateOffset + TRIAL_PARAMETER] = nextParameter;
  let nextIteration = iteration + 1u;
  state[stateOffset + ITERATION_COUNT] = f32(nextIteration);
  let nextWord = nextDispatchOffset + (nextIteration / 2u) * ${t}u;
  ${n}
`}var B=`GPUFlowParameterInverse`,V=B,H=3,U={rows:0,reduction:1,control:2};function W(e,t){let{id:n,maximumIterations:r,props:a}=t,{positions:o,directions:s,observedVelocities:u,mask:d,fieldValidity:f,velocities:m,parameters:h,output:_}=a,y=o.length,b=[[y,D(y)],ee(10),[1,D(1)]],x=b.map(([e,t])=>Math.ceil(e/t)),S=b.length*H,C=Math.floor(r/2)+1,{device:w}=e;for(let[e,t]of[[`prediction scratch`,6*y],[`accepted velocity scratch`,2*y],[`contribution scratch`,10*y],[`trial dispatch gate`,C*S],[`reduction offsets`,11],[`reduction sums`,10],[`fit state`,12]]){let r=t*Float32Array.BYTES_PER_ELEMENT;g(w,n,e,r,`reduce positions.length or maximumIterations`),v(n,`${e} byteLength`,r,w.limits.maxBufferSize)}let j=Math.max(...b.map(([,e])=>e));v(n,`workgroup size X`,j,w.limits.maxComputeWorkgroupSizeX),v(n,`workgroup invocations`,j,w.limits.maxComputeInvocationsPerWorkgroup),v(n,`reduction workgroup storage bytes`,256*Float32Array.BYTES_PER_ELEMENT,w.limits.maxComputeWorkgroupStorageSize),v(n,`indirect workgroups per dimension`,Math.max(...x),w.limits.maxComputeWorkgroupsPerDimension),v(n,`storage bindings per kernel`,f?8:7,w.limits.maxStorageBuffersPerShaderStage);let M=p(e,`${n}-state`,`float32`,12),N=p(e,`${n}-predictions`,`float32`,6*y),P=p(e,`${n}-accepted-velocities`,`float32x2`,y),B=p(e,`${n}-contributions`,`float32`,10*y),W=p(e,`${n}-segment-offsets`,`uint32`,11),G=p(e,`${n}-sums`,`float32`,10),K=Array.from({length:C},()=>b).flat(),q=[k(e,{id:`${n}-even-dispatch`,operation:V,shapes:K}),k(e,{id:`${n}-odd-dispatch`,operation:V,shapes:K})],J=x.map((e,t)=>{let n=H*t;return`nextDispatch[nextWord + ${n}u] = ${e}u;
  nextDispatch[nextWord + ${n+1}u] = 1u;
  nextDispatch[nextWord + ${n+2}u] = 1u;`}).join(`
  `),Y=O(`parameters`,h),X=[...q.map((t,r)=>te(e,{id:`${n}-reset-gate-${r}`,operation:V,view:t.view,type:`u32`,value:`0u`})),A(e,{id:`${n}-reset-history`,operation:V,invocationCount:r+1,bindings:[O(`lossHistory`,_.lossHistory,`read_write`)],declarations:E,body:`lossHistory[lossHistoryOffset + index] = getNaN();`}),A(e,{id:`${n}-initialize-offsets`,operation:V,invocationCount:11,bindings:[O(`segmentOffsets`,W,`read_write`)],body:`segmentOffsets[segmentOffsetsOffset + index] = index * ${y}u;`}),A(e,{id:`${n}-initialize-state`,operation:V,invocationCount:1,bindings:[Y,O(`state`,M,`read_write`),O(`nextDispatch`,q[0].view,`read_write`)],declarations:l+F+L+ne,body:`
  ${Array.from({length:12},(e,t)=>`state[stateOffset + ${t}u] = 0.0;`).join(`
  `)}
  if (areFitParametersValid()) {
    state[stateOffset + TRIAL_PARAMETER] = parameters[parametersOffset + INITIAL_PARAMETER];
    let nextWord = nextDispatchOffset;
    ${J}
  }`})],Z=i(a.fieldWidth,a.fieldHeight,!!f)+R+F+L+re,Q=c+R+F+I+ae,$=oe(r,S,J),se=z(y,!!d);for(let t=0;t<=r;t++){let r=`${n}-iteration-${t}`,i=t%2,a=q[i],c=q[1-i],l=Math.floor(t/2)*b.length,p=a.getGate(l+U.rows);X.push(A(e,{id:`${r}-predict`,operation:V,invocationCount:y,...p,bindings:[O(`positions`,o),O(`directions`,s),O(`velocities`,m),...f?[O(`fieldValidity`,f)]:[],Y,O(`state`,M),O(`predictions`,N,`read_write`),O(`acceptedVelocities`,P,`read_write`)],declarations:Z,body:ie}),A(e,{id:`${r}-contribute`,operation:V,invocationCount:y,...p,bindings:[O(`predictions`,N),O(`observedVelocities`,u),...d?[O(`mask`,d)]:[],O(`acceptedVelocities`,P),O(`state`,M),O(`contributions`,B,`read_write`)],declarations:Q,body:se}),T(e,{id:`${r}-sum`,operation:V,segmentCount:10,input:B,segmentOffsets:W,output:G,...a.getGate(l+U.reduction)}),A(e,{id:`${r}-accept-and-arm`,operation:V,invocationCount:1,...a.getGate(l+U.control),bindings:[Y,O(`sums`,G),O(`state`,M,`read_write`),O(`lossHistory`,_.lossHistory,`read_write`),O(`nextDispatch`,c.view,`read_write`)],declarations:F+L+I,body:$}))}return X.push(A(e,{id:`${n}-publish-fit`,operation:V,invocationCount:1,bindings:[O(`state`,M),O(`fittedParameter`,_.fittedParameter,`read_write`),O(`gradient`,_.gradient,`read_write`),O(`residual`,_.residual,`read_write`),O(`sensitivity`,_.sensitivity,`read_write`),O(`validity`,_.validity,`read_write`)],declarations:F+E,body:`
  let valid = state[stateOffset + FIT_VALIDITY] != 0.0;
  fittedParameter[fittedParameterOffset] = select(getNaN(), state[stateOffset + ACCEPTED_PARAMETER], valid);
  gradient[gradientOffset] = select(getNaN(), state[stateOffset + ACCEPTED_GRADIENT], valid);
  residual[residualOffset] = select(getNaN(), sqrt(2.0 * state[stateOffset + ACCEPTED_LOSS]), valid);
  sensitivity[sensitivityOffset] = select(getNaN(), state[stateOffset + ACCEPTED_SENSITIVITY], valid);
  validity[validityOffset] = u32(state[stateOffset + FIT_VALIDITY]);`}),A(e,{id:`${n}-publish-status`,operation:V,invocationCount:1,bindings:[Y,O(`state`,M),O(`iterationCount`,_.status.iterationCount,`read_write`),O(`converged`,_.status.converged,`read_write`),O(`iterationLimitReached`,_.status.iterationLimitReached,`read_write`),O(`invalidCount`,_.status.invalidCount,`read_write`),O(`unresolvedCount`,_.status.unresolvedCount,`read_write`)],declarations:F+L,body:`
  let iterations = u32(state[stateOffset + ITERATION_COUNT]);
  let fitConverged = u32(state[stateOffset + CONVERGED]);
  let valid = state[stateOffset + FIT_VALIDITY] != 0.0;
  let observable = valid &&
    state[stateOffset + ACCEPTED_SENSITIVITY] >= parameters[parametersOffset + MINIMUM_SENSITIVITY];
  iterationCount[iterationCountOffset] = iterations;
  converged[convergedOffset] = fitConverged;
  iterationLimitReached[iterationLimitReachedOffset] =
    select(0u, 1u, valid && fitConverged == 0u && iterations == ${r}u);
  invalidCount[invalidCountOffset] = u32(state[stateOffset + INVALID_COUNT]);
  unresolvedCount[unresolvedCountOffset] = select(1u, 0u, observable);`})),X}var G=16384,K=128,q=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`unresolvedCount`];function J(e){return{"output.fittedParameter":e.fittedParameter,"output.gradient":e.gradient,"output.residual":e.residual,"output.sensitivity":e.sensitivity,"output.lossHistory":e.lossHistory,"output.validity":e.validity,...Object.fromEntries(q.map(t=>[`output.status.${t}`,e.status[t]]))}}var Y=class{id;props;maximumIterations;estimatedCommandNodeCount;constructor(t){let n=m(t,[`id`,`velocities`,`fieldValidity`,`fieldWidth`,`fieldHeight`,`positions`,`directions`,`observedVelocities`,`mask`,`spatialContext`,`parameters`,`maximumIterations`,`output`]),r=n.id??`flow-parameter-inverse`,i={id:r,contributor:B},a=n.maximumIterations??32;y(r,`maximumIterations`,a,0,K),o(r,n,G,9);let s=d(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});f(r,n.output!==null&&typeof n.output==`object`&&!Array.isArray(n.output),`output must be a map of caller-owned graph views`);let c=m(n.output,[`fittedParameter`,`gradient`,`residual`,`sensitivity`,`lossHistory`,`validity`,`status`]);f(r,c.status!==null&&typeof c.status==`object`&&!Array.isArray(c.status),`output.status must be a map of named scalar views`);let l=h(r,c.status,q),u=Object.freeze({...c,status:l}),{positions:p,directions:g,observedVelocities:v,mask:C}=n;for(let[e,t]of Object.entries({directions:g,observedVelocities:v}))b(t,[`float32x2`],i,e),_(r,e,t,p.length);C!==void 0&&(b(C,[`uint32`],i,`mask`),_(r,`mask`,C,p.length));for(let e of[`fittedParameter`,`gradient`,`residual`,`sensitivity`,`lossHistory`]){let t=`output.${e}`;b(u[e],[`float32`],i,t),_(r,t,u[e],e===`lossHistory`?a+1:1)}b(u.validity,[`uint32`],i,`output.validity`),_(r,`output.validity`,u.validity,1);for(let e of q){let t=`output.status.${e}`;b(l[e],[`uint32`],i,t),_(r,t,l[e],1)}let T=J(u);w(r,T,{strictAlignedBindings:!0}),S(r,T,{...e(n),directions:g,observedVelocities:v,mask:C}),this.id=r,this.props=Object.freeze({...n,spatialContext:s,output:u}),this.maximumIterations=a,this.estimatedCommandNodeCount=5+4*(a+1)+2,x(r,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:r}=this;return C(t,n,{...e(r),directions:r.directions,observedVelocities:r.observedVelocities,mask:r.mask,...J(r.output)}),W(t,this)}},X=4,Z={origin:[0,0],cellSize:[1,1]},Q=[.1,.7,.9,.9],$=M({parameters:P,caption:`Fitted lag against the synthetic target (0.5), with loss by trial below.`,createInputs:()=>({velocities:Float32Array.of(0,0,0,0,0,0,1,0),positions:Float32Array.of(.5,.5),directions:Float32Array.of(1,1),observations:Float32Array.of(.25,0)}),build(e,t){let n=e.allocate(`parameters`,`float32`,9),i=e.allocate(`fitted-parameter`,`float32`,1),a=e.allocate(`residual`,`float32`,1),o=e.allocate(`loss-history`,`float32`,5),s=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new Y({fieldWidth:2,fieldHeight:2,velocities:e.upload(`velocities`,`float32x2`,t.velocities).view,positions:e.upload(`positions`,`float32x2`,t.positions).view,directions:e.upload(`directions`,`float32x2`,t.directions).view,observedVelocities:e.upload(`observed`,`float32x2`,t.observations).view,maximumIterations:X,parameters:n.view,output:{fittedParameter:i.view,residual:a.view,lossHistory:o.view,gradient:e.allocate(`gradient`,`float32`,1).view,sensitivity:e.allocate(`sensitivity`,`float32`,1).view,validity:s(`validity`),status:{iterationCount:s(`iteration-count`),converged:s(`converged`),iterationLimitReached:s(`iteration-limit-reached`),invalidCount:s(`invalid-count`),unresolvedCount:s(`unresolved-count`)}}})),{outputs:{fittedParameter:i,residual:a,lossHistory:o,target:e.upload(`target`,`float32`,Float32Array.of(.5))},update:e=>n.write(r({fieldPlacement:Z,minimumParameter:0,initialParameter:e.initialParameter,maximumParameter:e.maximumParameter}))}},interaction:N(P,{kind:`pad`,hint:`set lag bounds`,x:`initialParameter`,y:`maximumParameter`,decorate:(e,t,{outputs:n,world:r,peek:i})=>{let a=(.1+.8*e.initialParameter)*r.width,o=(.1+.8*e.maximumParameter)*r.width,s=i(n.fittedParameter)?.[0],c=i(n.residual)?.[0];return{glyphs:[{shape:`line`,from:[.1*r.width,.8],to:[o,.8],dashed:!0},{shape:`line`,from:[a,.75],to:[a,.85]},{shape:`line`,from:[o,.75],to:[o,.85]}],readout:s!==void 0&&c!==void 0?`lag ${s.toFixed(3)} · RMSE ${c.toFixed(3)}`:`start ${e.initialParameter} · max ${e.maximumParameter}`}}}),draw:({outputs:e,theme:t})=>[{layer:`chart`,kind:`scatter`,context:!0,xValues:e.target,values:e.target,xRange:[0,1],range:[0,1],rectangle:Q,radius:10},{layer:`chart`,kind:`scatter`,xValues:e.fittedParameter,values:e.target,xRange:[0,1],range:[0,1],rectangle:Q,radius:5,color:[...t.categories[0],1]},{layer:`chart`,kind:`bars`,values:e.lossHistory,range:[0,.032],rectangle:[.1,.2,.9,.62],color:[...t.categories[0],1]}]});export{$ as default};