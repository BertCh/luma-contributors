import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{g as t,n}from"./construction-snapshot-DoJVhTks.js";import{b as r}from"./spatial-context-DmS4L1rK.js";import{C as i,D as a,I as o,N as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as m}from"./compensated-sum-wgsl-BN0GHFR_.js";import{n as h,t as g}from"./dense-solve-wgsl-TACaV1qx.js";import{p as _,r as v}from"./wgsl-common-BKrfDSni.js";import{n as y}from"./define-run-CmSjKmXo.js";import{a as b}from"./pointer-overlay-BrluZLp7.js";import{ti as x}from"./entry-preview-BpX85BBF.js";var S=`pose-least-squares`,C=4096,w=1e-5,T=2**120,E=1e6,D=1e-6,O=2**-126,k=Object.freeze({VALID:1,ACCEPTED_STEP:2,RANK_DEFICIENT:4,DAMPING_LIMIT_REACHED:8,INVALID_INPUT:16,NUMERICAL_FAILURE:32,TRIAL_INVALID:64,STATIONARY:128});function A(e,t){c(e,`batchCount`,t.batchCount,1,C),c(e,`observationCount`,t.observationCount,1,64)}function j(t={}){let{huberScale:n=0,minimumDepth:r=1e-6,minimumDamping:i=0,maximumDamping:a=1e3}=t,o=S;return f(o,`huberScale`,n,0),e(o,Math.fround(n)===0||Math.fround(n)>=O,`huberScale must encode zero or a positive normal float32 value`),f(o,`minimumDepth`,r,O),f(o,`minimumDamping`,i,0,E),f(o,`maximumDamping`,a,0,E),e(o,Math.fround(i)<=Math.fround(a),`minimumDamping must be at most maximumDamping in float32`),Float32Array.of(n,r,i,a)}var M=`
${_}
${g}
${h(6)}

fn addPoseResidual(
  gram: ptr<function, array<f32, 36>>,
  right: ptr<function, array<f32, 6>>,
  jacobian: array<f32, 6>,
  residual: f32,
  rootWeight: f32
) {
  var weighted: array<f32, 6>;
  for (var component = 0u; component < 6u; component++) {
    weighted[component] = rootWeight * jacobian[component];
  }
  let weightedResidual = rootWeight * residual;
  // Registration convention: form the lower triangle, with the negative objective gradient
  // on the right. The Jacobian differentiates prediction; residual is prediction - observation.
  for (var row = 0u; row < 6u; row++) {
    (*right)[row] -= weighted[row] * weightedResidual;
    for (var column = 0u; column <= row; column++) {
      (*gram)[row * 6u + column] += weighted[row] * weighted[column];
    }
  }
}

fn solvePoseNormalEquations(
  gram: ptr<function, array<f32, 36>>,
  right: ptr<function, array<f32, 6>>,
  dampingValue: f32
) -> u32 {
  var factor = *gram;
  var rank = factorDenseCholesky_6(&factor, 6u, true, ${w});
  if (rank.status != DENSE_SOLVE_OK) { return rank.status; }
  // Damping must follow the undamped rank check. Reuse its factor for a Gauss–Newton step.
  if (dampingValue > 0.0) {
    factor = *gram;
    for (var row = 0u; row < 6u; row++) {
      factor[row * 7u] *= 1.0 + dampingValue;
    }
    rank = factorDenseCholesky_6(&factor, 6u, true, 0.0);
    if (rank.status != DENSE_SOLVE_OK) { return DENSE_SOLVE_NONFINITE; }
  }
  if (!solveDenseCholesky_6(&factor, &rank, right)) { return DENSE_SOLVE_NONFINITE; }
  return DENSE_SOLVE_OK;
}
`,N=`
override OBSERVATION_COUNT: u32;
const MAXIMUM_OBSERVATION_LOSS: f32 = ${T};
${v}
${M}
${m}

fn loadCameraPosition(row: u32) -> vec3f {
  let first = cameraPositionsOffset + row * 3u;
  return vec3f(cameraPositions[first], cameraPositions[first + 1u], cameraPositions[first + 2u]);
}

fn loadObservation(row: u32) -> vec2f {
  let first = observationsOffset + row * 2u;
  return vec2f(observations[first], observations[first + 1u]);
}

fn finitePosition(position: vec3f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}

fn getResidualRadius(residual: vec2f) -> f32 {
  if (!isFiniteValue(residual.x) || !isFiniteValue(residual.y)) { return getNaN(); }
  let scale = max(abs(residual.x), abs(residual.y));
  // Keep the divisor within WGSL's specified float32 division range. Subnormal radii
  // always give zero float32 loss, and axial residuals need no square root.
  if (scale > 0x1p126) { return getNaN(); }
  if (scale < 0x1p-126 || residual.x == 0.0 || residual.y == 0.0) { return scale; }
  return scale * length(residual / scale);
}

fn getPoseLoss(radius: f32, huberScale: f32) -> f32 {
  var first = 0.5 * radius;
  var second = radius;
  if (huberScale > 0.0 && radius > huberScale) {
    first = huberScale;
    second = radius - 0.5 * huberScale;
  }
  // Guard the multiplication itself. The factor of two leaves room for division rounding;
  // the product check sets the published limit. At most 64 admitted terms of 2^120 fit
  // in a finite float32 total, also leaving headroom for the rounding corrections.
  if (first > 1.0 && second > MAXIMUM_OBSERVATION_LOSS / (0.5 * first)) { return getNaN(); }
  let loss = first * second;
  if (loss > MAXIMUM_OBSERVATION_LOSS) { return getNaN(); }
  return loss;
}

// Returns the trial objective and the sum of trial-minus-current loss changes.
fn getTrialObjectives(
  firstObservation: u32,
  angular: vec3f,
  translation: vec3f,
  minimumDepth: f32,
  huberScale: f32,
  currentLosses: ptr<function, array<f32, 64>>
) -> vec2f {
  // Local left retraction: Exp(angular) * position + translation.
  let angularScale = max(max(abs(angular.x), abs(angular.y)), abs(angular.z));
  var axis = vec3f(0.0);
  var sine = 0.0;
  var versine = 0.0;
  if (angularScale > 0.0) {
    let scaled = angular / angularScale;
    let scaledLength = length(scaled);
    let angle = angularScale * scaledLength;
    if (!isFiniteValue(angle)) { return vec2f(getNaN()); }
    axis = scaled / scaledLength;
    sine = sin(angle);
    let halfSine = sin(0.5 * angle);
    versine = 2.0 * halfSine * halfSine;
  }
  var objective = vec2f(0.0);
  var lossChange = vec2f(0.0);
  for (var slot = 0u; slot < OBSERVATION_COUNT; slot++) {
    let row = firstObservation + slot;
    if (mask[maskOffset + row] == 0u) { continue; }
    let position = loadCameraPosition(row);
    let crossPosition = cross(axis, position);
    let moved = position + sine * crossPosition + versine * cross(axis, crossPosition) + translation;
    if (!finitePosition(moved) || !(moved.z > minimumDepth)) { return vec2f(getNaN()); }
    let radius = getResidualRadius(moved.xy / moved.z - loadObservation(row));
    if (!isFiniteValue(radius)) { return vec2f(getNaN()); }
    let loss = getPoseLoss(radius, huberScale);
    if (!isFiniteValue(loss)) { return vec2f(getNaN()); }
    let previousLoss = (*currentLosses)[slot];
    let difference = loss - previousLoss;
    addCompensated(&objective, loss);
    addCompensated(&lossChange, difference);
    addCompensated(&lossChange, getAdditionRoundingError(loss, -previousLoss, difference));
  }
  return vec2f(getCompensated(objective), getCompensated(lossChange));
}
`,P=`
let firstStep = stepOffset + index * 6u;
let firstDiagnostic = diagnosticsOffset + index * 4u;
let flagIndex = flagsOffset + index;
let firstObservation = index * OBSERVATION_COUNT;
for (var component = 0u; component < 6u; component++) { step[firstStep + component] = 0.0; }
for (var component = 0u; component < 4u; component++) {
  diagnostics[firstDiagnostic + component] = getNaN();
}
flags[flagIndex] = ${k.INVALID_INPUT}u;

// Read raw words so even devices that flush subnormal floats can reject a subnormal scale.
let huberBits = parameters[parametersOffset];
let huberMagnitude = huberBits & 0x7fffffffu;
if (huberMagnitude != 0u && (huberBits < 0x00800000u || huberBits >= 0x7f800000u)) {
  return;
}
let huberScale = bitcast<f32>(huberBits);
let minimumDepth = bitcast<f32>(parameters[parametersOffset + 1u]);
let minimumDamping = bitcast<f32>(parameters[parametersOffset + 2u]);
let maximumDamping = bitcast<f32>(parameters[parametersOffset + 3u]);
let inputDamping = damping[dampingOffset + index];
if (
  !isFiniteValue(minimumDepth) || !(minimumDepth >= ${O}) ||
  !isFiniteValue(minimumDamping) || !(minimumDamping >= 0.0) ||
  !isFiniteValue(maximumDamping) || !(maximumDamping >= minimumDamping) ||
  !(maximumDamping <= ${E}.0) ||
  !isFiniteValue(inputDamping) || !(inputDamping >= 0.0)
) { return; }
let dampingValue = clamp(inputDamping, minimumDamping, maximumDamping);
diagnostics[firstDiagnostic + 3u] = dampingValue;

var gram: array<f32, 36>;
var right: array<f32, 6>;
var currentLosses: array<f32, 64>;
var objectiveSum = vec2f(0.0);
var observationCount = 0u;
for (var slot = 0u; slot < OBSERVATION_COUNT; slot++) {
  let row = firstObservation + slot;
  if (mask[maskOffset + row] == 0u) { continue; }
  let position = loadCameraPosition(row);
  let observation = loadObservation(row);
  if (!finitePosition(position) || !(position.z > minimumDepth) ||
    !isFiniteValue(observation.x) || !isFiniteValue(observation.y)) { return; }

  let normalized = position.xy / position.z;
  let residual = normalized - observation;
  let radius = getResidualRadius(residual);
  if (!isFiniteValue(radius)) {
    flags[flagIndex] = ${k.NUMERICAL_FAILURE}u;
    return;
  }
  let loss = getPoseLoss(radius, huberScale);
  if (!isFiniteValue(loss)) {
    flags[flagIndex] = ${k.NUMERICAL_FAILURE}u;
    return;
  }
  currentLosses[slot] = loss;
  addCompensated(&objectiveSum, loss);
  var rootWeight = 1.0;
  if (huberScale > 0.0 && radius > huberScale) {
    // Square-root the ratio without first underflowing a small positive weight to zero.
    rootWeight = sqrt(huberScale) / sqrt(radius);
  }
  let inverseDepth = 1.0 / position.z;
  let first = normalized.x;
  let second = normalized.y;
  let mixed = first * second;
  // d projection / d(angular, translation). At zero, d position = angular x position + translation.
  addPoseResidual(&gram, &right, array<f32, 6>(
    -mixed, 1.0 + first * first, -second, inverseDepth, 0.0, -first * inverseDepth
  ), residual.x, rootWeight);
  addPoseResidual(&gram, &right, array<f32, 6>(
    -1.0 - second * second, mixed, first, 0.0, inverseDepth, -second * inverseDepth
  ), residual.y, rootWeight);
  observationCount++;
}
let objective = getCompensated(objectiveSum);
diagnostics[firstDiagnostic] = objective;
diagnostics[firstDiagnostic + 2u] = objective;
if (observationCount < 3u) {
  flags[flagIndex] = ${k.RANK_DEFICIENT}u;
  return;
}
var stationary = true;
for (var component = 0u; component < 6u; component++) {
  if (!isFiniteValue(right[component])) {
    flags[flagIndex] = ${k.NUMERICAL_FAILURE}u;
    return;
  }
  stationary = stationary && right[component] == 0.0;
}
let solveStatus = solvePoseNormalEquations(&gram, &right, dampingValue);
if (solveStatus != DENSE_SOLVE_OK) {
  flags[flagIndex] = select(
    ${k.RANK_DEFICIENT}u, ${k.NUMERICAL_FAILURE}u,
    solveStatus == DENSE_SOLVE_NONFINITE
  );
  return;
}
flags[flagIndex] = ${k.VALID}u;
if (stationary) {
  flags[flagIndex] |= ${k.STATIONARY}u;
  return;
}

let trial = getTrialObjectives(
  firstObservation, vec3f(right[0], right[1], right[2]), vec3f(right[3], right[4], right[5]),
  minimumDepth, huberScale, &currentLosses
);
if (isFiniteValue(trial.x)) {
  diagnostics[firstDiagnostic + 1u] = trial.x;
  if (trial.y < 0.0) {
    for (var component = 0u; component < 6u; component++) {
      step[firstStep + component] = right[component];
    }
    diagnostics[firstDiagnostic + 2u] = trial.x;
    diagnostics[firstDiagnostic + 3u] = max(minimumDamping, 0.5 * dampingValue);
    flags[flagIndex] |= ${k.ACCEPTED_STEP}u;
    return;
  }
} else {
  flags[flagIndex] |= ${k.TRIAL_INVALID}u;
}
let increasedDamping = select(4.0 * dampingValue, ${D}, dampingValue == 0.0);
let nextDamping = min(maximumDamping, increasedDamping);
diagnostics[firstDiagnostic + 3u] = nextDamping;
if (nextDamping == maximumDamping) {
  flags[flagIndex] |= ${k.DAMPING_LIMIT_REACHED}u;
}
`,F=class{id;estimatedCommandNodeCount=1;props;constructor(t){let i=n(t,[`id`,`spatialContext`,`batchCount`,`observationCount`,`cameraPositions`,`observations`,`mask`,`damping`,`parameters`,`output`]),a=i.id??`pose-least-squares`,c=r(a,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`});A(a,i),e(a,i.output!=null&&typeof i.output==`object`,`output must supply step, diagnostics and flags views`);let f=n(i.output,[`step`,`diagnostics`,`flags`]),p=i.batchCount*i.observationCount;for(let[e,t,n,r]of[[`cameraPositions`,i.cameraPositions,`float32x3`,p],[`observations`,i.observations,`float32x2`,p],[`mask`,i.mask,`uint32`,p],[`damping`,i.damping,`float32`,i.batchCount],[`parameters`,i.parameters,`float32`,4],[`output.step`,f.step,`float32`,i.batchCount*6],[`output.diagnostics`,f.diagnostics,`float32x4`,i.batchCount],[`output.flags`,f.flags,`uint32`,i.batchCount]])l(t,[n],{id:a,contributor:`GPUPoseLeastSquares`},e),s(a,e,t,r);let m=Object.values(f);e(a,new Set(m.map(o)).size===m.length,`output.step, output.diagnostics and output.flags must use distinct buffers`),d(a,{"output.step":f.step,"output.diagnostics":f.diagnostics,"output.flags":f.flags},{cameraPositions:i.cameraPositions,observations:i.observations,mask:i.mask,damping:i.damping,parameters:i.parameters}),u(a,this.estimatedCommandNodeCount),this.id=a,this.props=Object.freeze({...i,spatialContext:c,output:Object.freeze(f)})}getCommandNodes(e){let{props:n,id:r}=this,o=[{name:`cameraPositions`,view:n.cameraPositions,type:`f32`,access:`read`},{name:`observations`,view:n.observations,type:`f32`,access:`read`},{name:`mask`,view:n.mask,type:`u32`,access:`read`},{name:`damping`,view:n.damping,type:`f32`,access:`read`},{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`step`,view:n.output.step,type:`f32`,access:`read_write`},{name:`diagnostics`,view:n.output.diagnostics,type:`f32`,access:`read_write`},{name:`flags`,view:n.output.flags,type:`u32`,access:`read_write`}];a(r,e,o.map(e=>e.view));for(let{name:n,view:a}of o){let o=t(a)*Uint32Array.BYTES_PER_ELEMENT;i(e.device,r,n,o+a.length*a.rowByteLength,`reduce batchCount or observationCount, or use a device with a larger binding limit`)}return[p(e,{id:`${r}-step`,operation:`GPUPoseLeastSquares`,bindings:o,invocationCount:n.batchCount,constants:{OBSERVATION_COUNT:n.observationCount},declarations:N,body:P})]}},I=8,L=6;function R(e,t){let n=t[0],r=t[1],i=t[2],a=Math.hypot(n,r,i),o=a===0?1:Math.sin(a)/a,s=a===0?1:Math.sin(a/2)/(a/2),c=s*s/2,l=new Float32Array(16);for(let a=0;a<I;a++){let s=e[3*a],u=e[3*a+1],d=e[3*a+2],f=r*d-i*u,p=i*s-n*d,m=n*u-r*s,h=s+o*f+c*(r*m-i*p)+t[3],g=u+o*p+c*(i*f-n*m)+t[4],_=d+o*m+c*(n*p-r*f)+t[5];l[2*a]=h/_,l[2*a+1]=g/_}return l}function z(e,t){let n=.9*Math.min(1,t);return e.map((e,r)=>r%2==0?t/2+e*n:.53-e*n)}function B(e,t){let n=new Float32Array(32);for(let r=0;r<I;r++)n.set(e.subarray(2*r,2*r+2),4*r),n.set(t.subarray(2*r,2*r+2),4*r+2);return n}var V=y({parameters:x,caption:`One pose update fits eight synthetic image observations, including one outlier.`,createInputs({world:e}){let t=Float32Array.of(-1,-.5,2,.5,-1,2.25,1,.5,2.75,-.75,1,3,-.5,-.5,4,.75,-.25,4.5,.25,1,3.5,-1,.25,4.25),n=R(t,[.03,-.025,.04,.12,-.08,.16]);return n[0]+=.24,n[1]-=.17,{cameraPositions:t,observations:n,initialPoints:z(R(t,new Float32Array(L)),e.width),observedPoints:z(n,e.width),width:e.width}},build(e,t){let n=e.upload(`camera-positions`,`float32x3`,t.cameraPositions),r=e.upload(`observations`,`float32x2`,t.observations),i=e.upload(`mask`,`uint32`,new Uint32Array(I).fill(1)),a=e.allocate(`damping`,`float32`,1),o=e.allocate(`parameters`,`float32`,4),s=e.allocate(`step`,`float32`,L),c=e.allocate(`diagnostics`,`float32x4`,1),l=e.allocate(`flags`,`uint32`,1);return e.graph.add(new F({batchCount:1,observationCount:I,cameraPositions:n.view,observations:r.view,mask:i.view,damping:a.view,parameters:o.view,output:{step:s.view,diagnostics:c.view,flags:l.view}})),{outputs:{step:s,initialPoints:e.upload(`initial-points`,`float32x2`,t.initialPoints),observedPoints:e.upload(`observed-points`,`float32x2`,t.observedPoints),initialResiduals:e.upload(`initial-residuals`,`float32x4`,B(t.initialPoints,t.observedPoints))},update(e){a.write(Float32Array.of(e.damping)),o.write(j({huberScale:e.huberScale}))}}},async afterRun({inputs:e,outputs:t,upload:n,read:r}){let i=await r(t.step),a=new Float32Array(i.buffer,i.byteOffset,L),o=z(R(e.cameraPositions,a),e.width);return{retainedPoints:n(`retained-points`,`float32x2`,o),retainedResiduals:n(`retained-residuals`,`float32x4`,B(o,e.observedPoints))}},interaction:b(x,{kind:`pad`,hint:`tune pose update`,x:`damping`,y:`huberScale`,decorate:({damping:e,huberScale:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Damping ${e.toFixed(3)} · Huber ${t.toFixed(2)}`})}),draw:({outputs:e,extra:t})=>[{layer:`lines`,segments:e.initialResiduals,context:!0,alpha:.45},{layer:`dots`,positions:e.initialPoints,context:!0,radius:3,color:[.52,.58,.66,1]},{layer:`lines`,segments:t.retainedResiduals,color:[.18,.62,.81,.75]},{layer:`dots`,positions:t.retainedPoints,radius:3,color:[.18,.62,.81,1]},{layer:`dots`,positions:e.observedPoints,context:!0,radius:2,color:[.83,.54,.14,1]}]});export{V as default};