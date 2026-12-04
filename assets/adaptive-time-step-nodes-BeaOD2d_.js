import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-reduction-3lRYdrui.js";import{C as r,O as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as a}from"./wgsl-common-BKrfDSni.js";import{d as o,o as s,s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as l,n as ee,t as u}from"./adaptive-time-step-parameters-CWovqwqB.js";var d=`
const ACCEPTED_COUNT: u32 = 0u;
const REJECTED_COUNT: u32 = 1u;
const RETRY_COUNT: u32 = 2u;
const RETRY_LIMIT_REACHED: u32 = 3u;
const VALIDITY: u32 = 4u;
const TIME_STEP: u32 = 5u;
const CFL_CAP: u32 = 6u;
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
const MINIMUM_NORMAL: f32 = bitcast<f32>(MINIMUM_NORMAL_BITS);
const CELL_WORKGROUP_X: u32 = 0u;
const DISPATCH_WORD_COUNT: u32 = 3u;
const UNUSABLE_COURANT_CODE: u32 = 0xffffffffu;
const NONFINITE_TRIAL_CODE: u32 = 0xfffffffeu;
`,f=`
  let initialBits = initialValues[initialValuesOffset + index];
  values[valuesOffset + index] = initialBits;
  codes[codesOffset + index] = select(1u, 0u, isFiniteValue(bitcast<f32>(initialBits)));`,p=`
${a}
${d}
const RATE_PARAMETER: u32 = ${l.cellCrossingRate}u;
const MAXIMUM_TIME_STEP_PARAMETER: u32 = ${l.maximumTimeStep}u;
const COURANT_PARAMETER: u32 = ${l.courantFactor}u;
const TOLERANCE_PARAMETER: u32 = ${l.errorTolerance}u;

fn magnitudeBits(value: f32) -> u32 {
  return bitcast<u32>(value) & 0x7fffffffu;
}
`;function m(e,t){return`
  if (index < MAXIMUM_STEPS) {
    acceptedTimeSteps[acceptedTimeStepsOffset + index] = 0.0;
  }
  if (index < MAXIMUM_ITERATIONS) {
    let dispatchWord = index * DISPATCH_WORD_COUNT;
    decisionDispatch[decisionDispatchOffset + dispatchWord] = 0u;
    decisionDispatch[decisionDispatchOffset + dispatchWord + 1u] = 1u;
    decisionDispatch[decisionDispatchOffset + dispatchWord + 2u] = 1u;
    rollbackDispatch[rollbackDispatchOffset + dispatchWord] = 0u;
    rollbackDispatch[rollbackDispatchOffset + dispatchWord + 1u] = 1u;
    rollbackDispatch[rollbackDispatchOffset + dispatchWord + 2u] = 1u;
  }
  if (index != 0u) { return; }
  approximation[approximationOffset] = 1u;

  let rate = settings[settingsOffset + RATE_PARAMETER];
  let maximumTimeStep = settings[settingsOffset + MAXIMUM_TIME_STEP_PARAMETER];
  let courantFactor = settings[settingsOffset + COURANT_PARAMETER];
  let tolerance = settings[settingsOffset + TOLERANCE_PARAMETER];
  let rateMagnitude = magnitudeBits(rate);
  let toleranceBits = bitcast<u32>(tolerance);
  let invalidControls = !isFiniteValue(rate) ||
    (rateMagnitude != 0u && rateMagnitude < MINIMUM_NORMAL_BITS) ||
    !isFiniteValue(maximumTimeStep) || maximumTimeStep < MINIMUM_NORMAL ||
    !isFiniteValue(courantFactor) || courantFactor < MINIMUM_NORMAL || courantFactor > 1.0 ||
    !isFiniteValue(tolerance) || (toleranceBits > 0x80000000u);

  var usable = maximumCode[maximumCodeOffset] == 0u && !invalidControls;
  var duration = 0.0;
  if (usable) {
    let speed = abs(rate);
    duration = maximumTimeStep;
    if (speed > 1.0) {
      duration = min(maximumTimeStep, courantFactor / speed);
    } else if (speed * maximumTimeStep > courantFactor) {
      // Here the product cannot overflow, and the quotient is below maximumTimeStep.
      duration = courantFactor / speed;
    }
    usable = duration >= MINIMUM_NORMAL;
  }
  control[controlOffset + ACCEPTED_COUNT] = 0u;
  control[controlOffset + REJECTED_COUNT] = 0u;
  control[controlOffset + RETRY_COUNT] = 0u;
  control[controlOffset + RETRY_LIMIT_REACHED] = 0u;
  control[controlOffset + VALIDITY] = u32(usable);
  control[controlOffset + TIME_STEP] = bitcast<u32>(duration);
  control[controlOffset + CFL_CAP] = bitcast<u32>(duration);

  // Initialize Y and Z even for inactive records. Disarming only changes their X words.
  ${e}
  if (!usable || MAXIMUM_ITERATIONS == 0u) { ${t} }`}var h=`
  snapshot[snapshotOffset + index] = values[valuesOffset + index];`,g=`
  values[valuesOffset + index] = snapshot[snapshotOffset + index];`,_=`
${p}
override ATTEMPT_INDEX: u32;

fn getUpwindIndex(cell: u32, forward: bool) -> u32 {
  if (forward) {
    // The added cell count avoids underflow at the periodic seam.
    return (cell + INVOCATION_COUNT - 1u) % INVOCATION_COUNT;
  }
  return (cell + 1u) % INVOCATION_COUNT;
}

fn advect(center: f32, upwind: f32, fraction: f32) -> f32 {
  // Convex weighting avoids subtracting two large values of opposite sign.
  return (1.0 - fraction) * center + fraction * upwind;
}

fn getScaledDifference(first: f32, second: f32, weight: f32) -> f32 {
  if ((first < 0.0) != (second < 0.0)) {
    // Scaling first prevents an overflow when subtracting opposite-sign field extremes.
    return weight * first - weight * second;
  }
  return weight * (first - second);
}
`,v=`
  if (index == 0u) {
    decisionDispatch[decisionDispatchOffset + ATTEMPT_INDEX * DISPATCH_WORD_COUNT] = 1u;
  }
  let rate = settings[settingsOffset + RATE_PARAMETER];
  let duration = bitcast<f32>(control[controlOffset + TIME_STEP]);
  let courantFactor = settings[settingsOffset + COURANT_PARAMETER];
  let fraction = min(courantFactor, abs(rate) * duration);
  let halfFraction = 0.5 * fraction;
  if (magnitudeBits(rate) != 0u && magnitudeBits(halfFraction) < MINIMUM_NORMAL_BITS) {
    // An underflowed coefficient can erase transport that is representable in the field units.
    codes[codesOffset + index] = UNUSABLE_COURANT_CODE;
    return;
  }
  let centerBits = snapshot[snapshotOffset + index];
  let center = bitcast<f32>(centerBits);
  let upwindIndex = getUpwindIndex(index, rate >= 0.0);
  let upwind = bitcast<f32>(snapshot[snapshotOffset + upwindIndex]);
  let secondUpwindIndex = getUpwindIndex(upwindIndex, rate >= 0.0);
  let secondUpwind = bitcast<f32>(snapshot[snapshotOffset + secondUpwindIndex]);
  if (halfFraction == 0.0 || (center == upwind && center == secondUpwind)) {
    values[valuesOffset + index] = centerBits;
    codes[codesOffset + index] = 0u;
    return;
  }

  // Algebraically U(h)^2 - U(2h) is h^2 times the second upwind difference.
  // Use the snapshot differences before rounding the candidate field.
  let firstDifference = getScaledDifference(center, upwind, halfFraction);
  let secondDifference = getScaledDifference(upwind, secondUpwind, halfFraction);
  let errorValue = abs(getScaledDifference(firstDifference, secondDifference, halfFraction));
  let firstHalf = advect(center, upwind, halfFraction);
  let upwindHalf = advect(upwind, secondUpwind, halfFraction);
  let fineValue = advect(firstHalf, upwindHalf, halfFraction);
  let usable = isFiniteValue(fineValue) && isFiniteValue(errorValue);
  // Unsigned ordering matches finite nonnegative float32 ordering. The sentinel always rejects.
  codes[codesOffset + index] = select(NONFINITE_TRIAL_CODE, magnitudeBits(errorValue), usable);
  values[valuesOffset + index] = bitcast<u32>(fineValue);`;function y(e){return`
  let duration = bitcast<f32>(control[controlOffset + TIME_STEP]);
  let acceptedCount = control[controlOffset + ACCEPTED_COUNT];
  let toleranceCode = magnitudeBits(settings[settingsOffset + TOLERANCE_PARAMETER]);
  let trialCode = maximumCode[maximumCodeOffset];
  if (trialCode <= toleranceCode) {
    acceptedTimeSteps[acceptedTimeStepsOffset + acceptedCount] = duration;
    control[controlOffset + ACCEPTED_COUNT] = acceptedCount + 1u;
    control[controlOffset + RETRY_COUNT] = 0u;
    let cap = bitcast<f32>(control[controlOffset + CFL_CAP]);
    var nextDuration = cap;
    if (duration < 0.5 * cap) { nextDuration = 2.0 * duration; }
    control[controlOffset + TIME_STEP] = bitcast<u32>(nextDuration);
    if (acceptedCount + 1u == MAXIMUM_STEPS) { ${e} }
    return;
  }

  let rejectedCount = control[controlOffset + REJECTED_COUNT] + 1u;
  control[controlOffset + REJECTED_COUNT] = rejectedCount;
  // Only the current slot is armed, even when this rejection disarms all future trials.
  let rollbackWord = rollbackDispatchOffset + ATTEMPT_INDEX * DISPATCH_WORD_COUNT;
  let cellWord = dispatchOffset + CELL_WORKGROUP_X;
  rollbackDispatch[rollbackWord] = dispatch[cellWord];
  rollbackDispatch[rollbackWord + 1u] = dispatch[cellWord + 1u];
  rollbackDispatch[rollbackWord + 2u] = dispatch[cellWord + 2u];
  let retryCount = control[controlOffset + RETRY_COUNT];
  if (trialCode == UNUSABLE_COURANT_CODE) {
    control[controlOffset + VALIDITY] = 0u;
    ${e}
  } else if (retryCount == MAXIMUM_RETRIES) {
    control[controlOffset + RETRY_LIMIT_REACHED] = 1u;
    ${e}
  } else if (acceptedCount + rejectedCount == MAXIMUM_ITERATIONS) {
    ${e}
  } else {
    let nextDuration = 0.5 * duration;
    if (nextDuration < MINIMUM_NORMAL) {
      control[controlOffset + VALIDITY] = 0u;
      ${e}
    } else {
      control[controlOffset + RETRY_COUNT] = retryCount + 1u;
      control[controlOffset + TIME_STEP] = bitcast<u32>(nextDuration);
    }
  }`}var b=`
  let accepted = control[controlOffset + ACCEPTED_COUNT];
  let rejected = control[controlOffset + REJECTED_COUNT];
  let attempted = accepted + rejected;
  let usable = control[controlOffset + VALIDITY];
  let retriesExhausted = control[controlOffset + RETRY_LIMIT_REACHED];
  let finished = usable != 0u && accepted == MAXIMUM_STEPS;
  stepCount[stepCountOffset] = accepted;
  rejectionCount[rejectionCountOffset] = rejected;
  iterationCount[iterationCountOffset] = attempted;
  converged[convergedOffset] = u32(finished);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!finished && attempted == MAXIMUM_ITERATIONS);
  retryLimitReached[retryLimitReachedOffset] = retriesExhausted;
  validity[validityOffset] = usable;`,x=256,S=1,C=2;function w(e){let t=[];do t.push([e,x]),e=Math.ceil(e/x);while(e>1);return t.push([1]),t}function T(l,w,T,E){let{initialValues:D,parameters:O,output:k,maximumSteps:A,maximumIterations:j,maximumRetries:M}=T,{status:N}=k,P=D.length,F=Math.max(1,j),I=Math.max(P,7,3*(S+E.length),3*F)*Uint32Array.BYTES_PER_ELEMENT,{device:L}=l;r(L,w,`timestep scratch`,I,`reduce initialValues.length or maximumIterations`),i(w,`timestep scratch byteLength`,I,L.limits.maxBufferSize,`maxBufferSize`),e(w,x<=L.limits.maxComputeWorkgroupSizeX&&x<=L.limits.maxComputeInvocationsPerWorkgroup,`device workgroup limits must support ${x} invocations for GPUReduction`);let R=3*x*Uint32Array.BYTES_PER_ELEMENT;e(w,R<=L.limits.maxComputeWorkgroupStorageSize,`device maxComputeWorkgroupStorageSize must be at least ${R} bytes for GPUReduction`),e(w,L.limits.maxStorageBuffersPerShaderStage>=8,`device maxStorageBuffersPerShaderStage must be at least 8 for initialization and output.status`);let z=u,B=s(l,{id:`${w}-dispatch`,operation:z,shapes:[[P],...E]}),V=B.getGate(0),H=s(l,{id:`${w}-decision-dispatch`,operation:z,shapes:Array.from({length:F},()=>[1,C])}),U=s(l,{id:`${w}-rollback-dispatch`,operation:z,shapes:Array.from({length:F},()=>[P])}),W=t(l,`${w}-control`,`uint32`,7),G=t(l,`${w}-codes`,`uint32`,P),K=t(l,`${w}-maximum-code`,`uint32`,1),q=[],J=o,Y=J(`decisionDispatch`,H.view,`read_write`),X=J(`rollbackDispatch`,U.view,`read_write`),Z={name:`values`,view:k.values,type:`u32`},Q=(e,t)=>{q.push(c(l,{id:`${w}-${e}`,operation:z,...t}))},$=e=>new n({id:`${w}-${e}`,input:G,output:K,operation:`max`}).getCommandNodes(l);if(Q(`initialize-field`,{invocationCount:P,bindings:[{name:`initialValues`,view:D,type:`u32`,access:`read`},{...Z,access:`read_write`},J(`codes`,G,`read_write`)],declarations:a,body:f}),q.push(...$(`validate-field`)),Q(`initialize-control`,{invocationCount:Math.max(A,j),bindings:[J(`settings`,O),J(`maximumCode`,K),J(`control`,W,`read_write`),J(`acceptedTimeSteps`,k.acceptedTimeSteps,`read_write`),J(`approximation`,N.approximation,`read_write`),B.binding,Y,X],declarations:`${p}
override MAXIMUM_STEPS: u32;
override MAXIMUM_ITERATIONS: u32;`,constants:{MAXIMUM_STEPS:A,MAXIMUM_ITERATIONS:j},body:m(B.armWGSL,B.disarmWGSL)}),j>0){let n=t(l,`${w}-snapshot`,`uint32`,P);for(let t=0;t<j;t++){let r=`attempt-${t}`;Q(`${r}-snapshot`,{invocationCount:P,bindings:[{...Z,access:`read`},J(`snapshot`,n,`read_write`)],body:h,...V}),Q(`${r}-trial`,{invocationCount:P,bindings:[J(`settings`,O),J(`control`,W),J(`snapshot`,n),{...Z,access:`read_write`},J(`codes`,G,`read_write`),Y],declarations:_,constants:{ATTEMPT_INDEX:t},body:v,...V});let i=$(`${r}-maximum-error`);e(w,i.length===E.length,`GPUReduction must match the documented 256-row hierarchy and finalizer`);for(let[t,n]of i.entries()){e(w,n.type===`compute`,`GPUReduction must declare compute nodes`);let r=B.getGate(S+t);q.push({...n,condition:r.condition,resources:[...n.resources??[],...r.extraResources]})}Q(`${r}-decide`,{invocationCount:1,workgroupSize:C,bindings:[J(`settings`,O),J(`maximumCode`,K),J(`control`,W,`read_write`),J(`acceptedTimeSteps`,k.acceptedTimeSteps,`read_write`),B.binding,X],declarations:`${p}
override ATTEMPT_INDEX: u32;
override MAXIMUM_STEPS: u32;
override MAXIMUM_ITERATIONS: u32;
override MAXIMUM_RETRIES: u32;`,constants:{ATTEMPT_INDEX:t,MAXIMUM_STEPS:A,MAXIMUM_ITERATIONS:j,MAXIMUM_RETRIES:M},body:y(B.disarmWGSL),...H.getGate(t)}),Q(`${r}-rollback`,{invocationCount:P,bindings:[J(`snapshot`,n),{...Z,access:`read_write`}],body:g,...U.getGate(t)})}}return Q(`publish-status`,{invocationCount:1,bindings:[J(`control`,W),...ee.filter(e=>e!==`approximation`).map(e=>J(e,N[e],`read_write`))],declarations:`${d}
override MAXIMUM_STEPS: u32;
override MAXIMUM_ITERATIONS: u32;`,constants:{MAXIMUM_STEPS:A,MAXIMUM_ITERATIONS:j},body:b}),q}export{w as n,T as t};