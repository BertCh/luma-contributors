import{C as e,N as t,O as n,_ as r,j as i,v as a,w as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{b as l}from"./spatial-context-DmS4L1rK.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as h,t as g}from"./gpu-adam-step-DXERoAHf.js";import{i as _,n as v,r as y,t as b}from"./sorted-segment-sums-CXGMYNg_.js";import{p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{c as C,d as w,s as T,u as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{rt as D}from"./dist-DkmyNt-b.js";import{n as O}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{n as k}from"./define-run-CmSjKmXo.js";import{wd as A}from"./entry-preview-BpX85BBF.js";var j=`accessibility-inverse`,M=16384,N=999999995904,P=Math.fround(1e-12),F={temperature:0,distanceSmoothing:1,learningRate:2,lossTolerance:3};function I(e={}){let t=new Float32Array(4),n={temperature:1,distanceSmoothing:.001,learningRate:.05,lossTolerance:.001};for(let[r,i]of Object.entries(F)){let a=r,o=e[a]??n[a];s(j,r,o,a===`lossTolerance`?0:P,N),t[i]=o}return t}var L=`GPUAccessibilityInverse`,R={observations:0,sum:1,gradient:2,control:3},z=3;function ee(e,t,n,r){let i=[Math.ceil(e/C(e)),y(t)[0]/256,Math.ceil(n/C(n)),1];return{groupCounts:i,roundWordCount:i.length*z,evenRoundCount:Math.ceil((r+2)/2),oddRoundCount:Math.floor((r+2)/2)}}function te(t,r,i,a,o,s){let{device:c}=t;for(let[t,l]of[[`observation and facility contribution scratch`,s*o],[`iteration gate`,i.evenRoundCount*i.roundWordCount],[`prediction Jacobian scratch`,a*o],[`prediction Gram matrix scratch`,a**2],[`reduction segment offsets`,s+1]]){let i=l*Uint32Array.BYTES_PER_ELEMENT;e(c,r,t,i,`reduce positions.length, initialFacilities.length or maximumIterations`),n(r,`${t} byteLength`,i,c.limits.maxBufferSize)}n(r,`storage bindings per kernel`,8,c.limits.maxStorageBuffersPerShaderStage),n(r,`reduction workgroup size X`,256,c.limits.maxComputeWorkgroupSizeX),n(r,`reduction workgroup invocations`,256,c.limits.maxComputeInvocationsPerWorkgroup),n(r,`reduction workgroup storage bytes`,256*Float32Array.BYTES_PER_ELEMENT,c.limits.maxComputeWorkgroupStorageSize),n(r,`indirect workgroups per dimension`,Math.max(...i.groupCounts),c.limits.maxComputeWorkgroupsPerDimension),n(r,`diagnostic workgroups per dimension`,a**2,c.limits.maxComputeWorkgroupsPerDimension)}function ne(e,t,{groupCounts:n,roundWordCount:r,evenRoundCount:i,oddRoundCount:a}){let o=u(e,`${t}-even-dispatch`,`uint32`,i*r,D.STORAGE|D.INDIRECT),s=u(e,`${t}-odd-dispatch`,`uint32`,a*r,D.STORAGE|D.INDIRECT),c=`
const DISPATCH_WORD_COUNT: u32 = ${z}u;
const ROUND_WORD_COUNT: u32 = ${r}u;
const GROUP_COUNTS = array<u32, ${n.length}>(${n.map(e=>`${e}u`).join(`, `)});
`,l=T(e,{id:`${t}-initialize-dispatch`,operation:L,invocationCount:i*n.length,bindings:[w(`evenDispatch`,o,`read_write`),w(`oddDispatch`,s,`read_write`)],declarations:c,body:`let word = index * DISPATCH_WORD_COUNT;
  var groups = 0u;
  if (index < ${n.length}u) { groups = GROUP_COUNTS[index]; }
  evenDispatch[evenDispatchOffset + word] = groups;
  evenDispatch[evenDispatchOffset + word + 1u] = 1u;
  evenDispatch[evenDispatchOffset + word + 2u] = 1u;
  if (index < ${a*n.length}u) {
    oddDispatch[oddDispatchOffset + word] = 0u;
    oddDispatch[oddDispatchOffset + word + 1u] = 1u;
    oddDispatch[oddDispatchOffset + word + 2u] = 1u;
  }`});function d(e){return e%2==0?o:s}function f(e,n){let i=d(e);return{condition:{id:`${t}-dispatch-${e}-${n}`,source:`gpu`,mode:`indirect`,buffer:i.buffer,byteOffset:(Math.floor(e/2)*r+n*z)*Uint32Array.BYTES_PER_ELEMENT},extraResources:[{buffer:i,usage:`indirect`}]}}return{initialize:l,getGate:f,getNextBinding:e=>w(`nextDispatch`,d(e+1),`read_write`),armSuccessorWGSL:n.map((e,t)=>`nextDispatch[nextDispatchOffset + nextRoundWord + ${t*z}u] = ${e}u;`).join(`
    `),roundWordCount:r}}function re(e,t,n){return e.map((e,r)=>{c(e.id,e.type===`compute`,`Adam dispatch must be a compute node`);let i=r===0?R.control:R.gradient,{condition:a,extraResources:o}=t.getGate(n+1,i);return{...e,condition:a,resources:[...(e.resources??[]).filter(e=>e.usage!==`indirect`),...o]}})}var B=`
const PARAMETERS_VALID: u32 = 0u;
const VALIDITY: u32 = 1u;
const CONVERGED: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
`;function ie(e){return`
const COORDINATE_COUNT: u32 = ${e}u;
const LOSS_SEGMENT: u32 = COORDINATE_COUNT;
const VALID_COUNT_SEGMENT: u32 = LOSS_SEGMENT + 1u;
const INVALID_COUNT_SEGMENT: u32 = LOSS_SEGMENT + 2u;
const FAILURE_SEGMENT: u32 = LOSS_SEGMENT + 3u;
const NONZERO_RESIDUAL_SEGMENT: u32 = LOSS_SEGMENT + 4u;
const CONTRIBUTION_SEGMENT_COUNT: u32 = COORDINATE_COUNT + 5u;
`}var V=`
const TEMPERATURE: u32 = ${F.temperature}u;
const DISTANCE_SMOOTHING: u32 = ${F.distanceSmoothing}u;
const LEARNING_RATE: u32 = ${F.learningRate}u;
const LOSS_TOLERANCE: u32 = ${F.lossTolerance}u;
`,H=`
${x}
const MAXIMUM_MAGNITUDE: f32 = ${E(N)};
const MINIMUM_POSITIVE: f32 = ${E(P)};

fn isAccessibilityValueInRange(value: f32, minimum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= MAXIMUM_MAGNITUDE;
}

fn isAccessibilityPositionInRange(position: vec2f) -> bool {
  return isAccessibilityValueInRange(position.x, -MAXIMUM_MAGNITUDE)
    && isAccessibilityValueInRange(position.y, -MAXIMUM_MAGNITUDE);
}
`,U=`
const OBSERVATION_MASKED: u32 = 0u;
const OBSERVATION_USABLE: u32 = 1u;
const OBSERVATION_INVALID: u32 = 2u;
`;function W(e){return`
  ${e?`if (mask[maskOffset + index] == 0u) {
    observationKinds[observationKindsOffset + index] = OBSERVATION_MASKED;
    return;
  }`:``}
  let row = positionsOffset + 2u * index;
  let position = vec2f(positions[row], positions[row + 1u]);
  let observed = observations[observationsOffset + index];
  if (!isAccessibilityPositionInRange(position) || !isAccessibilityValueInRange(observed, 0.0)) {
    observationKinds[observationKindsOffset + index] = OBSERVATION_INVALID;
    return;
  }
  observationKinds[observationKindsOffset + index] = OBSERVATION_USABLE;
  for (var coordinate = 0u; coordinate < COORDINATE_COUNT; coordinate++) {
    let localCoordinate = initialFacilities[initialFacilitiesOffset + coordinate] - position[coordinate % 2u];
    localPositions[localPositionsOffset + index * COORDINATE_COUNT + coordinate] = localCoordinate;
  }
`}function ae(e){return`
const FACILITY_COUNT: u32 = ${e}u;
${H}
${V}
${U}

struct AccessibilityEvaluation {
  valid: bool,
  residual: f32,
  derivatives: array<vec2f, FACILITY_COUNT>,
}

// Rationalize norm - observed. Factoring the largest component against the observed
// distance avoids rounding the small squared components away before subtracting.
fn getDistanceResidual(displacement: vec2f, smoothing: f32, distanceValue: f32, observed: f32) -> f32 {
  let largestAxis = max(abs(displacement.x), abs(displacement.y));
  let smallerAxis = min(abs(displacement.x), abs(displacement.y));
  let primary = max(largestAxis, smoothing);
  let secondary = min(largestAxis, smoothing);
  if (secondary == 0.0 && smallerAxis == 0.0) { return primary - observed; }
  if (primary == observed) {
    return (secondary * secondary + smallerAxis * smallerAxis) / (distanceValue + observed);
  }
  let squaredDifference = ((primary - observed) * (primary + observed) +
    secondary * secondary) + smallerAxis * smallerAxis;
  return squaredDifference / (distanceValue + observed);
}

// exp(-gap) - 1 loses the leading term for small gaps. Retain it with the fourth-order series.
fn getWeightDelta(gap: f32, weight: f32) -> f32 {
  if (gap > 0.01) { return weight - 1.0; }
  return -gap * (1.0 - gap * (0.5 - gap * (1.0 / 6.0 - gap * 0.0416666667)));
}

fn getLogMeanWeight(weightSum: f32, weightDeltaSum: f32) -> f32 {
  let meanDelta = weightDeltaSum / f32(FACILITY_COUNT);
  if (meanDelta < -0.01) { return log(weightSum / f32(FACILITY_COUNT)); }
  return meanDelta * (1.0 - meanDelta * (0.5 - meanDelta * (1.0 / 3.0 - meanDelta * 0.25)));
}

fn evaluateAccessibilityObservation(observation: u32) -> AccessibilityEvaluation {
  var evaluation: AccessibilityEvaluation;
  let observed = observations[observationsOffset + observation];
  let smoothing = parameters[parametersOffset + DISTANCE_SMOOTHING];
  let temperature = parameters[parametersOffset + TEMPERATURE];
  var distances: array<f32, FACILITY_COUNT>;
  var displacements: array<vec2f, FACILITY_COUNT>;
  var minimumDistance = 3.402823466e+38;
  var minimumResidual = 3.402823466e+38;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let coordinate = 2u * facility;
    let initial = initialFacilitiesOffset + coordinate;
    let origin = vec2f(initialFacilities[initial], initialFacilities[initial + 1u]);
    let offset = weightsOffset + coordinate;
    let facilityOffset = vec2f(weights[offset], weights[offset + 1u]);
    if (!isAccessibilityPositionInRange(origin) || !isAccessibilityPositionInRange(origin + facilityOffset)) {
      return evaluation;
    }
    // The projected-coordinate subtraction was stored in a separate pass. The compiler cannot
    // reassociate it with the Adam offset and round away a small update in world coordinates.
    let localWord = localPositionsOffset + observation * COORDINATE_COUNT + coordinate;
    let displacement = vec2f(localPositions[localWord], localPositions[localWord + 1u]) + facilityOffset;
    displacements[facility] = displacement;
    let distanceValue = sqrt(dot(displacement, displacement) + smoothing * smoothing);
    distances[facility] = distanceValue;
    if (distanceValue <= minimumDistance) {
      let residual = getDistanceResidual(displacement, smoothing, distanceValue, observed);
      minimumResidual = select(min(minimumResidual, residual), residual, distanceValue < minimumDistance);
      minimumDistance = distanceValue;
    }
  }

  var exponentialWeights: array<f32, FACILITY_COUNT>;
  var weightSum = 0.0;
  var weightDeltaSum = 0.0;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let scaledGap = (distances[facility] - minimumDistance) / temperature;
    let weight = exp(-scaledGap);
    exponentialWeights[facility] = weight;
    weightSum += weight;
    weightDeltaSum += getWeightDelta(scaledGap, weight);
  }
  evaluation.residual = minimumResidual - temperature * getLogMeanWeight(weightSum, weightDeltaSum);
  evaluation.valid = isFiniteValue(evaluation.residual);
  // Differentiate the prediction here. Only the loss gradient multiplies by the residual.
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let probability = exponentialWeights[facility] / weightSum;
    evaluation.derivatives[facility] = probability * (displacements[facility] / distances[facility]);
  }
  return evaluation;
}
`}var oe=`
fn storeContribution(segment: u32, observation: u32, value: f32) {
  contributions[contributionsOffset + segment * INVOCATION_COUNT + observation] = value;
}

fn clearObservation(observation: u32, invalidCount: f32, failure: f32) {
  for (var segment = 0u; segment < CONTRIBUTION_SEGMENT_COUNT; segment++) {
    storeContribution(segment, observation, 0.0);
  }
  storeContribution(INVALID_COUNT_SEGMENT, observation, invalidCount);
  storeContribution(FAILURE_SEGMENT, observation, failure);
}
`,se=`
  let kind = observationKinds[observationKindsOffset + index];
  if (kind != OBSERVATION_USABLE || state[stateOffset + PARAMETERS_VALID] == 0u) {
    clearObservation(index, select(0.0, 1.0, kind == OBSERVATION_INVALID), 0.0);
    return;
  }
  var evaluation = evaluateAccessibilityObservation(index);
  if (!evaluation.valid) {
    clearObservation(index, 0.0, 1.0);
    return;
  }
  let residual = evaluation.residual;
  storeContribution(LOSS_SEGMENT, index, 0.5 * residual * residual);
  storeContribution(VALID_COUNT_SEGMENT, index, 1.0);
  storeContribution(INVALID_COUNT_SEGMENT, index, 0.0);
  storeContribution(FAILURE_SEGMENT, index, 0.0);
  let residualBits = bitcast<u32>(residual) & 0x7fffffffu;
  storeContribution(NONZERO_RESIDUAL_SEGMENT, index, select(0.0, 1.0, residualBits != 0u));
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let contribution = residual * evaluation.derivatives[facility];
    storeContribution(2u * facility, index, contribution.x);
    storeContribution(2u * facility + 1u, index, contribution.y);
  }
`;function ce(e,t,n,r,i,a,o,s){let c=r**2,l=u(e,`${t}-jacobian`,`float32`,r*n),d=u(e,`${t}-gram`,`float32`,c),f=`const COORDINATE_COUNT: u32 = ${r}u;`;return[T(e,{id:`${t}-prediction-jacobian`,operation:L,invocationCount:n,bindings:[...i,w(`jacobian`,l,`read_write`)],declarations:a,body:`var evaluation: AccessibilityEvaluation;
  if (state[stateOffset + VALIDITY] != 0u &&
      observationKinds[observationKindsOffset + index] == OBSERVATION_USABLE) {
    evaluation = evaluateAccessibilityObservation(index);
  }
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let derivative = evaluation.derivatives[facility];
    let column = 2u * facility;
    jacobian[jacobianOffset + column * INVOCATION_COUNT + index] = derivative.x;
    jacobian[jacobianOffset + (column + 1u) * INVOCATION_COUNT + index] = derivative.y;
  }`}),T(e,{id:`${t}-prediction-gram`,operation:L,invocationCount:c*256,workgroupSize:256,guardIndex:!1,bindings:[w(`jacobian`,l),w(`gram`,d,`read_write`)],declarations:`${f}
const OBSERVATION_COUNT: u32 = ${n}u;
${b}`,body:`let matrixRow = workgroupIndex / COORDINATE_COUNT;
  let matrixColumn = workgroupIndex % COORDINATE_COUNT;
  // Each lower-triangle entry is a workgroup. The exit is uniform across every barrier.
  if (matrixRow >= COORDINATE_COUNT || matrixColumn > matrixRow) { return; }
  let rowBegin = jacobianOffset + matrixRow * OBSERVATION_COUNT;
  let columnBegin = jacobianOffset + matrixColumn * OBSERVATION_COUNT;
  var partialSum = 0.0;
  for (var observation = localInvocationIndex; observation < OBSERVATION_COUNT; observation += 256u) {
    partialSum += jacobian[rowBegin + observation] * jacobian[columnBegin + observation];
  }
  ${_()}
  if (localInvocationIndex == 0u) { gram[gramOffset + workgroupIndex] = partialSums[0]; }`}),T(e,{id:`${t}-publish-identifiability`,operation:L,invocationCount:1,bindings:[w(`state`,o),w(`gram`,d),w(`invalidCountOut`,s.invalidCount,`read_write`),w(`unresolvedCountOut`,s.unresolvedCount,`read_write`),w(`approximationOut`,s.approximation,`read_write`)],declarations:B+f+x+O(r,!1),body:`let valid = state[stateOffset + VALIDITY] != 0u;
  invalidCountOut[invalidCountOutOffset] = state[stateOffset + INVALID_COUNT];
  approximationOut[approximationOutOffset] = u32(valid);
  unresolvedCountOut[unresolvedCountOutOffset] = 0u;
  if (!valid) { return; }
  var matrix: array<f32, ${c}>;
  for (var row = 0u; row < COORDINATE_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      let entry = row * COORDINATE_COUNT + column;
      matrix[entry] = gram[gramOffset + entry];
    }
  }
  var spectrum = getSymmetricEigen_${r}(&matrix, COORDINATE_COUNT, 24u, 1e-6);
  var rank = 0u;
  if (spectrum.status == 0u) {
    let threshold = 1e-5 * max(0.0, spectrum.values[COORDINATE_COUNT - 1u]);
    for (var coordinate = 0u; coordinate < COORDINATE_COUNT; coordinate++) {
      rank += u32(spectrum.values[coordinate] > threshold);
    }
  }
  unresolvedCountOut[unresolvedCountOutOffset] = COORDINATE_COUNT - rank;`})]}var le=h();function G(e,t){let{id:n,maximumIterations:r,props:i}=t,{positions:a,observedAccessibility:o,mask:s,initialFacilities:c,parameters:l,output:d}=i,f=a.length,p=c.length,m=2*p,h=m+5,_=ee(f,h,m,r);te(e,n,_,m,f,h);let y=u(e,`${n}-contributions`,`float32`,h*f),b=u(e,`${n}-segment-offsets`,`uint32`,h+1),C=u(e,`${n}-sums`,`float32`,h),D=u(e,`${n}-state`,`uint32`,4),O=u(e,`${n}-weights`,`float32`,m),k=u(e,`${n}-gradients`,`float32`,m),A=u(e,`${n}-loss`,`float32`,1),j=u(e,`${n}-first-moment`,`float32`,m),M=u(e,`${n}-second-moment`,`float32`,m),N=u(e,`${n}-local-positions`,`float32`,m*f),P=u(e,`${n}-observation-kinds`,`uint32`,f),F=u(e,`${n}-adam-parameters`,`float32`,6),I={iterationCount:u(e,`${n}-adam-iterations`,`uint32`,1),converged:u(e,`${n}-adam-converged`,`uint32`,1),iterationLimitReached:u(e,`${n}-adam-limited`,`uint32`,1),invalidCount:u(e,`${n}-adam-invalid`,`uint32`,1)},z=ne(e,n,_),G=w(`parameters`,l),K=w(`observations`,o),q=w(`initialFacilities`,c),J=ie(m),Y=J+B+ae(p),X=[K,q,G,w(`observationKinds`,P),w(`localPositions`,N),w(`weights`,O),w(`state`,D)],Z=[z.initialize,T(e,{id:`${n}-initialize-state`,operation:L,invocationCount:1,bindings:[G,w(`state`,D,`read_write`),w(`adamParameters`,F,`read_write`),w(`adamIterations`,I.iterationCount,`read_write`),w(`adamConverged`,I.converged,`read_write`),w(`adamLimited`,I.iterationLimitReached,`read_write`),w(`adamInvalid`,I.invalidCount,`read_write`)],declarations:B+H+V,body:`let rate = parameters[parametersOffset + LEARNING_RATE];
  let parametersValid =
    isAccessibilityValueInRange(parameters[parametersOffset + TEMPERATURE], MINIMUM_POSITIVE)
    && isAccessibilityValueInRange(parameters[parametersOffset + DISTANCE_SMOOTHING], MINIMUM_POSITIVE)
    && isAccessibilityValueInRange(rate, MINIMUM_POSITIVE)
    && isAccessibilityValueInRange(parameters[parametersOffset + LOSS_TOLERANCE], 0.0);
  state[stateOffset + PARAMETERS_VALID] = u32(parametersValid);
  state[stateOffset + VALIDITY] = 0u;
  state[stateOffset + CONVERGED] = 0u;
  state[stateOffset + INVALID_COUNT] = 0u;
  adamIterations[adamIterationsOffset] = 0u;
  adamConverged[adamConvergedOffset] = 0u;
  adamLimited[adamLimitedOffset] = 0u;
  adamInvalid[adamInvalidOffset] = 0u;
  adamParameters[adamParametersOffset] = rate;
  ${Array.from(le.subarray(1),(e,t)=>`adamParameters[adamParametersOffset + ${t+1}u] = ${E(e)};`).join(`
  `)}`}),T(e,{id:`${n}-initialize-observations`,operation:L,invocationCount:f,bindings:[w(`positions`,a),K,q,...s?[w(`mask`,s)]:[],w(`observationKinds`,P,`read_write`),w(`localPositions`,N,`read_write`)],declarations:J+U+H,body:W(s!==void 0)}),T(e,{id:`${n}-initialize-model`,operation:L,invocationCount:m,bindings:[w(`weights`,O,`read_write`),w(`firstMoment`,j,`read_write`),w(`secondMoment`,M,`read_write`)],body:`weights[weightsOffset + index] = 0.0;
  firstMoment[firstMomentOffset + index] = 0.0;
  secondMoment[secondMomentOffset + index] = 0.0;`}),T(e,{id:`${n}-initialize-history`,operation:L,invocationCount:r+1,bindings:[w(`lossHistory`,d.lossHistory,`read_write`)],declarations:S,body:`lossHistory[lossHistoryOffset + index] = getNaN();`}),T(e,{id:`${n}-initialize-segments`,operation:L,invocationCount:h+1,bindings:[w(`segmentOffsets`,b,`read_write`)],body:`segmentOffsets[segmentOffsetsOffset + index] = index * ${f}u;`})];for(let t=0;t<=r;t++){let i=`${n}-iteration-${t}`;if(Z.push(T(e,{id:`${i}-observations`,operation:L,invocationCount:f,...z.getGate(t,R.observations),bindings:[...X,w(`contributions`,y,`read_write`)],declarations:Y+oe,body:se}),v(e,{id:`${i}-sum`,operation:L,segmentCount:h,input:y,segmentOffsets:b,output:C,...z.getGate(t,R.sum)}),T(e,{id:`${i}-gradient`,operation:L,invocationCount:m,...z.getGate(t,R.gradient),bindings:[w(`sums`,C),w(`gradients`,k,`read_write`)],declarations:J,body:`let validCount = sums[sumsOffset + VALID_COUNT_SEGMENT];
  gradients[gradientsOffset + index] = sums[sumsOffset + index] / max(validCount, 1.0);`}),T(e,{id:`${i}-evaluate-stop`,operation:L,invocationCount:1,...z.getGate(t,R.control),bindings:[w(`sums`,C),G,w(`state`,D,`read_write`),w(`loss`,A,`read_write`),w(`lossHistory`,d.lossHistory,`read_write`),w(`adamIterations`,I.iterationCount),z.getNextBinding(t)],declarations:J+B+V+x,body:`let validCount = sums[sumsOffset + VALID_COUNT_SEGMENT];
  let currentLoss = sums[sumsOffset + LOSS_SEGMENT] / max(validCount, 1.0);
  // Some GPUs flush subnormal squared loss to zero. Refuse the fit if any row has a
  // nonzero residual and mean loss is below the normal float32 range.
  let belowNormal = sums[sumsOffset + NONZERO_RESIDUAL_SEGMENT] > 0.0 && currentLoss < 0x1p-126;
  let valid = state[stateOffset + PARAMETERS_VALID] != 0u && validCount > 0.0
    && sums[sumsOffset + FAILURE_SEGMENT] == 0.0 && isFiniteValue(currentLoss) && !belowNormal;
  state[stateOffset + VALIDITY] = u32(valid);
  state[stateOffset + INVALID_COUNT] = u32(sums[sumsOffset + INVALID_COUNT_SEGMENT]);
  state[stateOffset + CONVERGED] = 0u;
  if (!valid) { return; }
  let iterationCount = adamIterations[adamIterationsOffset];
  loss[lossOffset] = currentLoss;
  lossHistory[lossHistoryOffset + iterationCount] = currentLoss;
  let convergedNow = sqrt(2.0 * currentLoss) <= parameters[parametersOffset + LOSS_TOLERANCE];
  state[stateOffset + CONVERGED] = u32(convergedNow);
  if (!convergedNow && iterationCount < ${r}u) {
    let nextRoundWord = ((iterationCount + 1u) / 2u) * ${z.roundWordCount}u;
    ${z.armSuccessorWGSL}
  }`})),t<r){let n=new g({id:`${i}-adam`,gradients:k,loss:A,parameters:F,maximumIterations:r,output:{weights:O,firstMoment:j,secondMoment:M,lossHistory:d.lossHistory,status:I}}).getCommandNodes(e);Z.push(...re(n,z,t))}}return Z.push(T(e,{id:`${n}-publish-facilities`,operation:L,invocationCount:m,bindings:[w(`state`,D),q,w(`weights`,O),w(`gradients`,k),w(`facilitiesOut`,d.facilities,`read_write`),w(`gradientsOut`,d.gradients,`read_write`)],declarations:B+S,body:`if (state[stateOffset + VALIDITY] == 0u) {
    facilitiesOut[facilitiesOutOffset + index] = getNaN();
    gradientsOut[gradientsOutOffset + index] = getNaN();
    return;
  }
  facilitiesOut[facilitiesOutOffset + index] = initialFacilities[initialFacilitiesOffset + index] + weights[weightsOffset + index];
  gradientsOut[gradientsOutOffset + index] = gradients[gradientsOffset + index];`}),T(e,{id:`${n}-publish-result`,operation:L,invocationCount:1,bindings:[w(`state`,D),w(`loss`,A),w(`adamIterations`,I.iterationCount),w(`residualOut`,d.residual,`read_write`),w(`validityOut`,d.validity,`read_write`),w(`iterationCountOut`,d.status.iterationCount,`read_write`),w(`convergedOut`,d.status.converged,`read_write`),w(`limitedOut`,d.status.iterationLimitReached,`read_write`)],declarations:B+S,body:`let valid = state[stateOffset + VALIDITY] != 0u;
  let convergedNow = valid && state[stateOffset + CONVERGED] != 0u;
  let iterationCount = adamIterations[adamIterationsOffset];
  var residual = getNaN();
  if (valid) { residual = sqrt(2.0 * loss[lossOffset]); }
  residualOut[residualOutOffset] = residual;
  validityOut[validityOutOffset] = u32(valid);
  iterationCountOut[iterationCountOutOffset] = iterationCount;
  convergedOut[convergedOutOffset] = u32(convergedNow);
  limitedOut[limitedOutOffset] = u32(valid && !convergedNow && iterationCount == ${r}u);`}),...ce(e,n,f,m,X,Y,D,d.status)),Z}var K=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`unresolvedCount`,`approximation`];function q(e){return{"output.facilities":e.facilities,"output.gradients":e.gradients,"output.residual":e.residual,"output.lossHistory":e.lossHistory,"output.validity":e.validity,...Object.fromEntries(K.map(t=>[`output.status.${t}`,e.status[t]]))}}var J=class{id;props;spatialContext;maximumIterations;estimatedCommandNodeCount;constructor(e){let n=d(e,[`id`,`positions`,`observedAccessibility`,`mask`,`initialFacilities`,`spatialContext`,`parameters`,`maximumIterations`,`output`]),s=n.id??`accessibility-inverse`,c={id:s,contributor:`GPUAccessibilityInverse`},u=d(n.output,[`facilities`,`gradients`,`residual`,`lossHistory`,`validity`,`status`]),p=f(s,u.status,K),h=l(s,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),g=Object.freeze({...n,spatialContext:h,output:Object.freeze({...u,status:p})});this.id=s,this.props=g,this.spatialContext=h,this.maximumIterations=g.maximumIterations??128,r(s,`maximumIterations`,this.maximumIterations,0,512);let{positions:_,observedAccessibility:v,mask:y,initialFacilities:b,parameters:x}=g;for(let[e,t]of Object.entries({positions:_,initialFacilities:b,"output.facilities":u.facilities,"output.gradients":u.gradients}))i(t,[`float32x2`],c,e);for(let[e,t]of Object.entries({observedAccessibility:v,parameters:x,"output.residual":u.residual,"output.lossHistory":u.lossHistory}))i(t,[`float32`],c,e);r(s,`positions.length`,_.length,1,M),r(s,`initialFacilities.length`,b.length,1,16),y!==void 0&&(i(y,[`uint32`],c,`mask`),t(s,`mask`,y,_.length)),t(s,`observedAccessibility`,v,_.length),t(s,`parameters`,x,4),t(s,`output.facilities`,u.facilities,b.length),t(s,`output.gradients`,u.gradients,b.length),t(s,`output.residual`,u.residual,1),t(s,`output.lossHistory`,u.lossHistory,this.maximumIterations+1),i(u.validity,[`uint32`],c,`output.validity`),t(s,`output.validity`,u.validity,1);for(let e of K){let n=`output.status.${e}`;i(p[e],[`uint32`],c,n),t(s,n,p[e],1)}let S=q(g.output);m(s,S),o(s,S,{positions:_,observedAccessibility:v,mask:y,initialFacilities:b,parameters:x}),this.estimatedCommandNodeCount=6+4*(this.maximumIterations+1)+2*this.maximumIterations+5,a(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{positions:t,observedAccessibility:n,mask:r,initialFacilities:i,parameters:a,output:o}=this.props;return p(e,this.id,{positions:t,observedAccessibility:n,mask:r,initialFacilities:i,parameters:a,...q(o)}),G(e,this)}},Y=32,X=2,Z=.015,Q=.06,$=[.39,.43],ue=k({parameters:A,caption:`Synthetic distances, starting sites, fitted sites and GPU loss by Adam update.`,createInputs({world:e}){let t=new Float32Array(624),n=new Float32Array(312),r=Float32Array.of($[0]*e.width,1-$[1],.62*e.width,.83);for(let r=0;r<13;r++)for(let i=0;i<24;i++){let a=r*24+i,o=Math.fround((i+.5)/24*e.width),s=Math.fround(.43+.5*(r+.5)/13);t.set([o,s],2*a);let c=Math.hypot(o-.25*e.width,s-.73,Z),l=Math.hypot(o-.76*e.width,s-.64,Z);n[a]=Math.min(c,l)-Q*Math.log1p(Math.expm1(-Math.abs(c-l)/Q)/2)}return{positions:t,observations:n,initialFacilities:r}},build(e,t){let n=e.upload(`positions`,`float32x2`,t.positions),r=e.upload(`observed-accessibility`,`float32`,t.observations),i=e.upload(`initial-facilities`,`float32x2`,t.initialFacilities),a=e.allocate(`parameters`,`float32`,4),o=e.allocate(`facilities`,`float32x2`,X),s=e.allocate(`residual`,`float32`,1),c=e.allocate(`loss-history`,`float32`,33),l=e.allocate(`iteration-count`,`uint32`,1);return e.graph.add(new J({positions:n.view,observedAccessibility:r.view,initialFacilities:i.view,parameters:a.view,maximumIterations:Y,output:{facilities:o.view,gradients:e.allocate(`gradients`,`float32x2`,X).view,residual:s.view,lossHistory:c.view,validity:e.allocate(`validity`,`uint32`,1).view,status:{iterationCount:l.view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{positions:n,observed:r,initial:i,facilities:o,residual:s,lossHistory:c,iterationCount:l},update(e){i.write(t.initialFacilities),a.write(I({temperature:e.temperature,distanceSmoothing:Z,learningRate:e.learningRate,lossTolerance:0}))}}},interaction:{kind:`drag`,hint:`move a starting site`,rest:$,resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=Math.fround(r.width*Math.max(.04,Math.min(.96,e.unitX))),o=Math.fround(Math.max(.43,Math.min(.93,e.y))),s=a!==t.initialFacilities[0]||o!==t.initialFacilities[1];s&&t.initialFacilities.set([a,o]);let c=i(n.residual)?.[0],l=i(n.iterationCount)?.[0];return{rerun:s,glyphs:[{shape:`ring`,at:[a,o],radius:.027}],readout:Number.isFinite(c)?`RMSE ${c?.toFixed(3)} · ${l??`…`} updates`:`Drag to refit from a new start`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.positions,values:e.observed,range:[0,.55],radius:5,sizeByValue:!0},{layer:`dots`,context:!0,positions:e.initial,radius:7,color:[...t.ink,.65]},{layer:`dots`,positions:e.facilities,radius:14,color:[...t.categories[0],1]},{layer:`chart`,kind:`line`,values:e.lossHistory,rectangle:[.08,.18,.92,.38],color:[...t.categories[0],1],radius:5}]});export{ue as default};