import{d as e,s as t,t as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as r,r as i}from"./analysis-validation-error-CvcPbFHS.js";import{C as a,D as o,N as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as p}from"./dist-DkmyNt-b.js";import{t as m}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as h,n as g,r as _}from"./construction-snapshot-DoJVhTks.js";import{a as v,i as y}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as b}from"./rounded-difference-wgsl-DgXXQtNj.js";import{p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{n as C}from"./uint64-wgsl-j3I60ZlC.js";import{n as w}from"./define-run-CmSjKmXo.js";import{M as T,N as E,V as D}from"./pointer-overlay-BrluZLp7.js";import{tu as O}from"./entry-preview-BpX85BBF.js";var k=`ensemble-kalman-filter`,A=1048576,j=1e-6,M=[`approximation`,`complete`,`converged`,`invalidCount`,`iterationCount`,`iterationLimitReached`,`unresolvedCount`];function N(e={}){let{inflation:t=1,localizationRadius:n=0}=e;return f(k,`inflation`,t,1),f(k,`localizationRadius`,n,0),Float32Array.of(t,n)}function P(e,t,n){return`
const ENSEMBLE_MEMBER_COUNT: u32 = ${e}u;
const GRID_CELL_COUNT: u32 = ${t}u;
const OBSERVATION_COUNT: u32 = ${n}u;
const PROJECTED_STRIDE: u32 = ENSEMBLE_MEMBER_COUNT + 1u;
const WEIGHT_COUNT: u32 = ENSEMBLE_MEMBER_COUNT * ENSEMBLE_MEMBER_COUNT;
const WEIGHTS_UNUSABLE: f32 = 0.0;
const WEIGHTS_USABLE: f32 = 1.0;
const WEIGHTS_NO_OBSERVATIONS: f32 = 2.0;

const INVALID_COUNT: u32 = 0u;
const UNRESOLVED_COUNT: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const ITERATION_LIMIT_REACHED: u32 = 3u;
const ROUNDING_BARRIER_ZERO: u32 = 4u;

${x}
${S}
`}function F(e,t){return`
struct EnsembleBackground {
  anchor: f32,
  displacement: f32,
  anomalies: array<f32, ${e}>,
  usable: bool,
}

fn hasEnsembleParameters() -> bool {
  let inflation = parameters[parametersOffset];
  ${t?`
  let localizationRadius = parameters[parametersOffset + 1u];
  if (!isFiniteValue(localizationRadius) || localizationRadius < 0.0) { return false; }`:``}
  return isFiniteValue(inflation) && inflation >= 1.0;
}

fn loadEnsembleBackground(cell: u32) -> EnsembleBackground {
  var ensemble: EnsembleBackground;
  let first = backgroundOffset + cell * ENSEMBLE_MEMBER_COUNT;
  let anchor = background[first];
  if (!isFiniteValue(anchor)) { return ensemble; }
  var displacement = 0.0;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    let memberValue = background[first + member];
    if (!isFiniteValue(memberValue)) { return ensemble; }
    let difference = memberValue - anchor;
    if (!isFiniteValue(difference)) { return ensemble; }
    ensemble.anomalies[member] = difference;
    displacement += difference / f32(ENSEMBLE_MEMBER_COUNT);
  }
  if (!isFiniteValue(displacement)) { return ensemble; }
  ensemble.anchor = anchor;
  ensemble.displacement = displacement;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    ensemble.anomalies[member] -= displacement;
    if (!isFiniteValue(ensemble.anomalies[member])) { return ensemble; }
  }
  ensemble.usable = true;
  return ensemble;
}
`}function I(e,t){return`
let projectedFirst = projectionOffset + index * PROJECTED_STRIDE;
let innovationIndex = projectedFirst + ENSEMBLE_MEMBER_COUNT;
projection[innovationIndex] = getNaN();
if (!hasEnsembleParameters()) { return; }
${e?`if (observationMask[observationMaskOffset + index] == 0u) { return; }`:``}
let cell = observationCells[observationCellsOffset + index];
let observed = observationValues[observationValuesOffset + 2u * index];
let variance = observationValues[observationValuesOffset + 2u * index + 1u];
if (cell >= GRID_CELL_COUNT || !isFiniteValue(observed) ||
    !isFiniteValue(variance) || !(variance > 0.0)) {
  atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
  return;
}
let ensemble = loadEnsembleBackground(cell);
let deviation = sqrt(variance);
// Fast math can reassociate plain subtractions and round anchor + displacement first.
// The diagnostics reset supplies a runtime zero that no analysis shader changes.
let runtimeZero = atomicLoad(&diagnostics[diagnosticsOffset + ROUNDING_BARRIER_ZERO]);
let relativeObservation = getRoundedDifference(observed, ensemble.anchor, runtimeZero);
let innovation = (relativeObservation - ensemble.displacement) / deviation;
let scale = sqrt(parameters[parametersOffset]) / sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u)) / deviation;
if (!ensemble.usable || !isFiniteValue(innovation) || !isFiniteValue(scale)) {
  atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
  return;
}
for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
  let coefficient = ensemble.anomalies[member] * scale;
  ${t?`
  let perturbation = perturbations[perturbationsOffset + index * ENSEMBLE_MEMBER_COUNT + member];
  let usablePerturbation = isFiniteValue(perturbation) && isFiniteValue(innovation + perturbation);`:`
  let usablePerturbation = true;`}
  if (!usablePerturbation || !isFiniteValue(coefficient)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT], 1u);
    return;
  }
  projection[projectedFirst + member] = coefficient;
}
projection[innovationIndex] = innovation;
`}function L(e){return`
fn invalidateEnsembleCell(cell: u32) {
  let first = analysisValuesOffset + cell * ENSEMBLE_MEMBER_COUNT;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    analysisValues[first + member] = getNaN();
  }
  validity[validityOffset + cell] = 0u;
  atomicAdd(&diagnostics[diagnosticsOffset + UNRESOLVED_COUNT], 1u);
}

fn publishEnsembleCell(cell: u32, values: ptr<function, array<f32, ${e}>>) {
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    if (!isFiniteValue((*values)[member])) {
      invalidateEnsembleCell(cell);
      return;
    }
  }
  let first = analysisValuesOffset + cell * ENSEMBLE_MEMBER_COUNT;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    analysisValues[first + member] = (*values)[member];
  }
  validity[validityOffset + cell] = 1u;
}

fn publishInflatedBackground(cell: u32) {
  let inflation = parameters[parametersOffset];
  let first = backgroundOffset + cell * ENSEMBLE_MEMBER_COUNT;
  var estimate: array<f32, ${e}>;
  if (inflation == 1.0) {
    // Identity updates require only finite members, even if centering would overflow.
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      estimate[member] = background[first + member];
    }
    publishEnsembleCell(cell, &estimate);
    return;
  }
  let ensemble = loadEnsembleBackground(cell);
  if (!ensemble.usable) {
    invalidateEnsembleCell(cell);
    return;
  }
  let inflationRoot = sqrt(inflation);
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    estimate[member] = ensemble.anchor +
      (ensemble.displacement + inflationRoot * ensemble.anomalies[member]);
  }
  publishEnsembleCell(cell, &estimate);
}
`}var R=`
if (!hasEnsembleParameters()) {
  invalidateEnsembleCell(index);
  return;
}
publishInflatedBackground(index);
`,z=`
let invalidRows = atomicLoad(&diagnostics[diagnosticsOffset + INVALID_COUNT]);
let unresolvedCells = atomicLoad(&diagnostics[diagnosticsOffset + UNRESOLVED_COUNT]);
let sweepCount = atomicLoad(&diagnostics[diagnosticsOffset + ITERATION_COUNT]);
let limited = atomicLoad(&diagnostics[diagnosticsOffset + ITERATION_LIMIT_REACHED]);
let solved = unresolvedCells == 0u && limited == 0u;
approximation[approximationOffset] = limited;
complete[completeOffset] = select(0u, 1u, solved && invalidRows == 0u);
converged[convergedOffset] = select(0u, 1u, solved);
invalidCount[invalidCountOffset] = invalidRows;
iterationCount[iterationCountOffset] = sweepCount;
iterationLimitReached[iterationLimitReachedOffset] = limited;
unresolvedCount[unresolvedCountOffset] = unresolvedCells;
`;function B(e,t){return{declarations:`
${C}
const GRID_WIDTH: u32 = ${e}u;
const MAXIMUM_ITERATIONS: u32 = ${t}u;
const EIGEN_TOLERANCE: f32 = ${j};
const LOCAL_WORKSPACE_STRIDE: u32 = WEIGHT_COUNT + OBSERVATION_COUNT * PROJECTED_STRIDE;
override FIRST_CELL: u32;

fn getRadiusSquaredFloor(radius: f32) -> vec2u {
  if (radius < 1.0) { return vec2u(0u); }
  // All offsets are smaller than 2^20, so a radius of 2^21 covers the whole grid.
  if (radius >= 2097152.0) { return vec2u(0xffffffffu); }
  let bits = bitcast<u32>(radius);
  let significand = 0x800000u | (bits & 0x7fffffu);
  let biasedExponent = (bits >> 23u) & 0xffu;
  // radius = significand * 2^(biasedExponent - 150). The distance squared is integral,
  // so comparison with the floor of the exact squared float32 radius is inclusive.
  return shiftRightUint64(multiplyUint32Wide(significand, significand), 2u * (150u - biasedExponent));
}

fn isObservationInRange(cell: u32, observationCell: u32, radiusSquared: vec2u) -> bool {
  let horizontal = u32(abs(i32(cell % GRID_WIDTH) - i32(observationCell % GRID_WIDTH)));
  let vertical = u32(abs(i32(cell / GRID_WIDTH) - i32(observationCell / GRID_WIDTH)));
  let squaredDistance = addUint64(
    multiplyUint32Wide(horizontal, horizontal), multiplyUint32Wide(vertical, vertical)
  );
  return isLessOrEqualUint64(squaredDistance, radiusSquared);
}

fn gatherLocalObservations(cell: u32, first: u32) -> u32 {
  let radiusSquared = getRadiusSquaredFloor(parameters[parametersOffset + 1u]);
  var selectedCount = 0u;
  for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
    let projected = projectionOffset + observation * PROJECTED_STRIDE;
    let innovation = projection[projected + ENSEMBLE_MEMBER_COUNT];
    if (!isFiniteValue(innovation)) { continue; }
    let observationCell = observationCells[observationCellsOffset + observation];
    if (!isObservationInRange(cell, observationCell, radiusSquared)) { continue; }
    let destination = first + selectedCount * PROJECTED_STRIDE;
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      workspace[destination + member] = projection[projected + member];
    }
    workspace[destination + ENSEMBLE_MEMBER_COUNT] = innovation;
    selectedCount++;
  }
  return selectedCount;
}

struct LocalRotation {
  cosine: f32,
  sine: f32,
  resolved: bool,
  usable: bool,
}

fn getLocalRotation(first: u32, rowCount: u32, lower: u32, upper: u32) -> LocalRotation {
  var scale = vec2f(1.0);
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * PROJECTED_STRIDE;
    let pair = vec2f(workspace[entry + lower], workspace[entry + upper]);
    if (!isFiniteValue(pair.x) || !isFiniteValue(pair.y)) {
      return LocalRotation(1.0, 0.0, false, false);
    }
    scale = max(scale, abs(pair));
  }
  var squareSum = vec2f(0.0);
  var crossSum = 0.0;
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * PROJECTED_STRIDE;
    let pair = vec2f(workspace[entry + lower], workspace[entry + upper]) / scale;
    squareSum += pair * pair;
    crossSum += pair.x * pair.y;
  }
  let prior = vec2f(1.0) / scale;
  let norm = sqrt(squareSum + prior * prior);
  // Bound each off-diagonal entry relative to both precision diagonals. A large,
  // independent mode cannot mask coupling among the small modes of the inverse/root.
  if (abs(crossSum) <= (EIGEN_TOLERANCE * norm.x) * norm.y) {
    return LocalRotation(1.0, 0.0, true, true);
  }
  let ratios = scale / max(scale.x, scale.y);
  let difference = squareSum.y * ratios.y * ratios.y - squareSum.x * ratios.x * ratios.x;
  let twiceCoupling = 2.0 * crossSum * ratios.x * ratios.y;
  let angleScale = max(abs(difference), abs(twiceCoupling));
  if (!(angleScale > 0.0) || twiceCoupling == 0.0) {
    return LocalRotation(1.0, 0.0, false, true);
  }
  let gap = difference / angleScale;
  let coupling = twiceCoupling / angleScale;
  let direction = select(-1.0, 1.0, difference >= 0.0);
  let tangent = direction * coupling / (abs(gap) + length(vec2f(gap, coupling)));
  let cosine = inverseSqrt(1.0 + tangent * tangent);
  return LocalRotation(cosine, cosine * tangent, false, true);
}

fn rotateLocalColumns(
  first: u32, rowCount: u32, stride: u32, lower: u32, upper: u32, rotation: LocalRotation
) {
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * stride;
    let left = workspace[entry + lower];
    let right = workspace[entry + upper];
    workspace[entry + lower] = rotation.cosine * left - rotation.sine * right;
    workspace[entry + upper] = rotation.sine * left + rotation.cosine * right;
  }
}

fn diagonalizeLocalEnsemble(vectors: u32, observations: u32, rowCount: u32) -> bool {
  for (var row = 0u; row < ENSEMBLE_MEMBER_COUNT; row++) {
    for (var column = 0u; column < ENSEMBLE_MEMBER_COUNT; column++) {
      workspace[vectors + row * ENSEMBLE_MEMBER_COUNT + column] = select(0.0, 1.0, row == column);
    }
  }
  for (var sweep = 0u; sweep <= MAXIMUM_ITERATIONS; sweep++) {
    var resolved = true;
    for (var lower = 0u; lower + 1u < ENSEMBLE_MEMBER_COUNT; lower++) {
      for (var upper = lower + 1u; upper < ENSEMBLE_MEMBER_COUNT; upper++) {
        let rotation = getLocalRotation(observations, rowCount, lower, upper);
        if (!rotation.usable) { return false; }
        if (rotation.resolved) { continue; }
        resolved = false;
        if (sweep < MAXIMUM_ITERATIONS && rotation.sine != 0.0) {
          rotateLocalColumns(observations, rowCount, PROJECTED_STRIDE, lower, upper, rotation);
          rotateLocalColumns(vectors, ENSEMBLE_MEMBER_COUNT, ENSEMBLE_MEMBER_COUNT, lower, upper, rotation);
        }
      }
    }
    // A certification pass performs no rotations, so earlier pairs cannot go stale.
    if (resolved) { return true; }
    if (sweep == MAXIMUM_ITERATIONS) {
      atomicStore(&diagnostics[diagnosticsOffset + ITERATION_LIMIT_REACHED], 1u);
      return true;
    }
    atomicMax(&diagnostics[diagnosticsOffset + ITERATION_COUNT], sweep + 1u);
  }
  return false;
}

struct LocalModeWeights {
  inverseRoot: f32,
  innovationWeight: f32,
}

fn getLocalModeWeights(first: u32, rowCount: u32, mode: u32) -> LocalModeWeights {
  var scale = 1.0;
  for (var row = 0u; row < rowCount; row++) {
    scale = max(scale, abs(workspace[first + row * PROJECTED_STRIDE + mode]));
  }
  var squareSum = 0.0;
  var innovation = 0.0;
  for (var row = 0u; row < rowCount; row++) {
    let entry = first + row * PROJECTED_STRIDE;
    let component = workspace[entry + mode] / scale;
    squareSum += component * component;
    innovation += component * workspace[entry + ENSEMBLE_MEMBER_COUNT];
  }
  let prior = 1.0 / scale;
  let scaledNorm = sqrt(squareSum + prior * prior);
  return LocalModeWeights(prior / scaledNorm, innovation / scaledNorm);
}

fn publishLocalTransform(cell: u32, vectors: u32, observations: u32, rowCount: u32) {
  let ensemble = loadEnsembleBackground(cell);
  if (!ensemble.usable || !diagonalizeLocalEnsemble(vectors, observations, rowCount)) {
    invalidateEnsembleCell(cell);
    return;
  }
  let inflationRoot = sqrt(parameters[parametersOffset]);
  var estimate: array<f32, ENSEMBLE_MEMBER_COUNT>;
  var meanCorrection = 0.0;
  for (var mode = 0u; mode < ENSEMBLE_MEMBER_COUNT; mode++) {
    let weightsForMode = getLocalModeWeights(observations, rowCount, mode);
    var stateProjection = 0.0;
    for (var component = 0u; component < ENSEMBLE_MEMBER_COUNT; component++) {
      let vectorComponent = workspace[vectors + component * ENSEMBLE_MEMBER_COUNT + mode];
      stateProjection += ensemble.anomalies[component] * vectorComponent;
    }
    let spread = (inflationRoot * weightsForMode.inverseRoot) * stateProjection;
    meanCorrection += spread * weightsForMode.innovationWeight;
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      estimate[member] += spread * workspace[vectors + member * ENSEMBLE_MEMBER_COUNT + mode];
    }
  }
  var spreadMean = 0.0;
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    spreadMean += estimate[member] / f32(ENSEMBLE_MEMBER_COUNT);
  }
  let meanDisplacement = ensemble.displacement + meanCorrection / sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u));
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    estimate[member] = ensemble.anchor + (meanDisplacement + (estimate[member] - spreadMean));
  }
  publishEnsembleCell(cell, &estimate);
}
`,body:`
let cell = FIRST_CELL + index;
if (!hasEnsembleParameters()) {
  invalidateEnsembleCell(cell);
  return;
}
let vectors = workspaceOffset + index * LOCAL_WORKSPACE_STRIDE;
let observations = vectors + WEIGHT_COUNT;
let rowCount = gatherLocalObservations(cell, observations);
if (rowCount == 0u) {
  publishInflatedBackground(cell);
  return;
}
publishLocalTransform(cell, vectors, observations, rowCount);
`}}function V(e){return{declarations:`
fn solveStochasticEnsembleWeights() {
  weights[weightsOffset + WEIGHT_COUNT] = WEIGHTS_UNUSABLE;
  let triangleFirst = workspaceOffset;
  let rightHandSideFirst = workspaceOffset + WEIGHT_COUNT;
  let ensembleNormalizer = sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u));
  for (var row = 0u; row < ENSEMBLE_MEMBER_COUNT; row++) {
    for (var column = 0u; column < ENSEMBLE_MEMBER_COUNT; column++) {
      let entry = row * ENSEMBLE_MEMBER_COUNT + column;
      workspace[triangleFirst + entry] = select(0.0, 1.0, row == column);
      workspace[rightHandSideFirst + entry] = select(0.0, ensembleNormalizer, row == column);
    }
  }
  var hasObservation = false;
  for (var observation = 0u; observation < OBSERVATION_COUNT; observation++) {
    let projectedFirst = projectionOffset + observation * PROJECTED_STRIDE;
    let innovation = projection[projectedFirst + ENSEMBLE_MEMBER_COUNT];
    if (!isFiniteValue(innovation)) { continue; }
    hasObservation = true;
    var observationRow: array<f32, ${e}>;
    var observedRightHandSide: array<f32, ${e}>;
    for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
      observationRow[member] = projection[projectedFirst + member];
      observedRightHandSide[member] =
        innovation + perturbations[perturbationsOffset + observation * ENSEMBLE_MEMBER_COUNT + member];
    }
    for (var pivot = 0u; pivot < ENSEMBLE_MEMBER_COUNT; pivot++) {
      let pivotOffset = pivot * ENSEMBLE_MEMBER_COUNT;
      let bottom = observationRow[pivot];
      if (bottom == 0.0) { continue; }
      let top = workspace[triangleFirst + pivotOffset + pivot];
      let scale = max(abs(top), abs(bottom));
      let scaledTop = top / scale;
      let scaledBottom = bottom / scale;
      let scaledLength = length(vec2f(scaledTop, scaledBottom));
      let diagonal = scale * scaledLength;
      if (!isFiniteValue(diagonal) || !(diagonal > 0.0)) { return; }
      let cosine = scaledTop / scaledLength;
      let sine = scaledBottom / scaledLength;
      workspace[triangleFirst + pivotOffset + pivot] = diagonal;
      for (var column = pivot + 1u; column < ENSEMBLE_MEMBER_COUNT; column++) {
        let entry = triangleFirst + pivotOffset + column;
        let upperValue = workspace[entry];
        let lowerValue = observationRow[column];
        workspace[entry] = cosine * upperValue + sine * lowerValue;
        observationRow[column] = cosine * lowerValue - sine * upperValue;
      }
      for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
        let entry = rightHandSideFirst + pivotOffset + member;
        let upperValue = workspace[entry];
        let lowerValue = observedRightHandSide[member];
        workspace[entry] = cosine * upperValue + sine * lowerValue;
        observedRightHandSide[member] = cosine * lowerValue - sine * upperValue;
      }
    }
  }
  if (!hasObservation) {
    weights[weightsOffset + WEIGHT_COUNT] = WEIGHTS_NO_OBSERVATIONS;
    return;
  }
  for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
    let firstWeight = weightsOffset + member * ENSEMBLE_MEMBER_COUNT;
    // Back substitution reads only coefficients already written on this submission.
    for (var remaining = ENSEMBLE_MEMBER_COUNT; remaining > 0u; remaining--) {
      let row = remaining - 1u;
      let first = row * ENSEMBLE_MEMBER_COUNT;
      var coefficient = workspace[rightHandSideFirst + first + member];
      for (var column = row + 1u; column < ENSEMBLE_MEMBER_COUNT; column++) {
        coefficient -= workspace[triangleFirst + first + column] * weights[firstWeight + column];
      }
      coefficient /= workspace[triangleFirst + first + row];
      if (!isFiniteValue(coefficient)) { return; }
      weights[firstWeight + row] = coefficient;
    }
  }
  weights[weightsOffset + WEIGHT_COUNT] = WEIGHTS_USABLE;
}
`,body:`solveStochasticEnsembleWeights();`}}var H=`
if (!hasEnsembleParameters() || weights[weightsOffset + WEIGHT_COUNT] == WEIGHTS_UNUSABLE) {
  invalidateEnsembleCell(index);
  return;
}
if (weights[weightsOffset + WEIGHT_COUNT] == WEIGHTS_NO_OBSERVATIONS) {
  publishInflatedBackground(index);
  return;
}
let ensemble = loadEnsembleBackground(index);
if (!ensemble.usable) {
  invalidateEnsembleCell(index);
  return;
}
let stateScale = sqrt(parameters[parametersOffset]) / sqrt(f32(ENSEMBLE_MEMBER_COUNT - 1u));
var estimate: array<f32, ENSEMBLE_MEMBER_COUNT>;
for (var member = 0u; member < ENSEMBLE_MEMBER_COUNT; member++) {
  var centered = 0.0;
  for (var component = 0u; component < ENSEMBLE_MEMBER_COUNT; component++) {
    centered += ensemble.anomalies[component] *
      weights[weightsOffset + member * ENSEMBLE_MEMBER_COUNT + component];
  }
  estimate[member] = ensemble.anchor + (ensemble.displacement + stateScale * centered);
}
publishEnsembleCell(index, &estimate);
`,U=2;function W(r,i){let{props:o,id:s,cellCount:c,maximumIterations:l}=i,{memberCount:u,observations:d,output:f,perturbations:p}=o,m=d.cellRows.length,g=o.method===`letkf`,_=m*(u+1),v=u**2,y=v+1,x=g?Math.min(c,256)*(v+_):2*v,S=`GPUEnsembleKalmanFilter`,C=(e,t)=>a(r.device,s,e,t*Float32Array.BYTES_PER_ELEMENT,`reduce memberCount or observations.cellRows.length`);C(`diagnostic state`,5),m>0&&(C(`observation projection`,_),C(`ensemble solve workspace`,x),g||C(`ensemble weights`,y));let w=(e,n)=>t(r,{id:`${s}-${e}`,operation:S,variant:e,...n}),T=h(r,`${s}-diagnostics`,`uint32`,5),E=e(`diagnostics`,T,`atomic`),D=e(`background`,o.background),O=e(`parameters`,o.parameters),k=P(u,c,m),A=k+F(u,g),j=[D,O,e(`analysisValues`,f.values,`read_write`),e(`validity`,f.validity,`read_write`),E],N=A+L(u),W=[n(r,{id:`${s}-reset`,operation:S,view:T,type:`u32`,value:`0u`})];if(m===0)W.push(w(`inflate-background`,{bindings:j,invocationCount:c,declarations:N,body:R}));else{let t=h(r,`${s}-projection`,`float32`,_),n=e(`observationCells`,d.cellRows),i=e(`projection`,t),a=g?[]:[e(`perturbations`,p)],f=h(r,`${s}-workspace`,`float32`,x),v=e(`workspace`,f,`read_write`);if(W.push(w(`project-observations`,{bindings:[D,O,n,e(`observationValues`,d.values),...d.mask?[e(`observationMask`,d.mask)]:[],...a,e(`projection`,t,`read_write`),E],invocationCount:m,declarations:A+b,body:I(!!d.mask,!g)})),g){let e=B(o.width,l),t=[...j,n,i,v];for(let n=0;n<c;n+=256)W.push(w(`local-transform-${n}`,{bindings:t,invocationCount:Math.min(256,c-n),workgroupSize:U,declarations:N+e.declarations,constants:{FIRST_CELL:n},body:e.body}))}else{let t=h(r,`${s}-weights`,`float32`,y),n=V(u);W.push(w(`stochastic-weights`,{bindings:[i,...a,e(`weights`,t,`read_write`),v],invocationCount:1,workgroupSize:U,declarations:k+n.declarations,body:n.body})),W.push(w(`apply-stochastic-weights`,{bindings:[...j,e(`weights`,t)],invocationCount:c,declarations:N,body:H}))}}return W.push(w(`publish-status`,{bindings:[E,...M.map(t=>e(t,f.status[t],`read_write`))],invocationCount:1,declarations:k,body:z})),W}var G=class{id;props;cellCount;maximumIterations;estimatedCommandNodeCount;inputViews;outputViews;constructor(e){let t=g(e,[`id`,`method`,`width`,`height`,`memberCount`,`maximumIterations`,`background`,`observations`,`perturbations`,`parameters`,`output`]),n=t.id??`ensemble-kalman-filter`,a={id:n,contributor:`GPUEnsembleKalmanFilter`};r(a,`method`,t.method,[`stochastic`,`letkf`]),c(a,`width`,t.width,1,A),c(a,`height`,t.height,1,A);let o=t.width*t.height;c(a,`width * height`,o,1,A),c(a,`memberCount`,t.memberCount,2,64);let f=t.method===`letkf`;i(a,f||t.maximumIterations===void 0,`maximumIterations must be omitted for the stochastic method`);let h=f?t.maximumIterations??16:0;c(a,`maximumIterations`,h,0,32),i(a,f?t.perturbations===void 0:t.perturbations!=null,`perturbations must be supplied for stochastic and omitted for letkf`),i(a,!!t.observations,`observations must provide cellRows and values`),i(a,!!t.output,`output must provide values, validity and status`);let v=g(t.observations,[`cellRows`,`values`,`mask`]),b=g(t.output,[`values`,`validity`,`status`]);i(a,b.status!==null&&typeof b.status==`object`,`output.status must provide the named uint32 status views`);let x=_(a,b.status,M),S=o*t.memberCount;l(t.background,[`float32`],a,`background`),s(a,`background`,t.background,S),l(v.cellRows,[`uint32`],a,`observations.cellRows`);let C=v.cellRows.length;if(c(a,`observations.cellRows.length`,C,0,128),l(v.values,[`float32x2`],a,`observations.values`),s(a,`observations.values`,v.values,C),v.mask!==void 0&&(l(v.mask,[`uint32`],a,`observations.mask`),s(a,`observations.mask`,v.mask,C)),!f){let e=t.perturbations;l(e,[`float32`],a,`perturbations`),s(a,`perturbations`,e,C*t.memberCount)}l(t.parameters,[`float32`],a,`parameters`),s(a,`parameters`,t.parameters,2),l(b.values,[`float32`],a,`output.values`),i(a,b.values.length>=S,`output.values must have at least ${S} rows`),l(b.validity,[`uint32`],a,`output.validity`),i(a,b.validity.length>=o,`output.validity must have at least ${o} rows`);let w={"output.values":b.values,"output.validity":b.validity};for(let e of M){let t=`output.status.${e}`;l(x[e],[`uint32`],a,t),s(a,t,x[e],1),w[t]=x[e]}let T={background:t.background,"observations.cellRows":v.cellRows,"observations.values":v.values,"observations.mask":v.mask,perturbations:t.perturbations,parameters:t.parameters};y(n,w,{strictAlignedBindings:!0}),d(n,w,T),m(n,w,T);for(let[e,t]of Object.entries({...T,...w}))t?.length&&i(a,(t.buffer.usage&p.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`);this.estimatedCommandNodeCount=C===0?3:f?3+Math.ceil(o/256):5,u(n,this.estimatedCommandNodeCount),this.id=n,this.props=Object.freeze({...t,observations:v,output:Object.freeze({...b,status:x})}),this.cellCount=o,this.maximumIterations=h,this.inputViews=Object.freeze(T),this.outputViews=Object.freeze(w)}getCommandNodes(e){let t={...this.inputViews,...this.outputViews};o(this.id,e,Object.values(t));let n=Object.fromEntries(Object.entries(t).filter(([,e])=>e?.length));return v(e,this.id,n),W(e,this)}},K=24,q=16,J=384,Y=4,X=2.4,Z={columns:K,rows:q},Q=w({parameters:O,caption:`LETKF mean change from three point measurements on a synthetic forecast.`,createInputs({world:e}){let t=[0,0,e.width,e.height],n=new Float32Array(J*Y),r=new Float32Array(J),i=new Float32Array(J*2);for(let e=0;e<J;e++){let a=e%K,o=Math.floor(e/K);i.set(D(K,q,t,a,o),e*2);let s=Math.cos((a-6)/11),c=Math.sin((o+a)/11),l=.45*Math.sin(a/4)*Math.cos(o/5);r[e]=l,n.set([l-s,l+s,l-c,l+c],e*Y)}return{background:n,forecastMean:r,centers:i,cellIndex:E(i),cellRows:Uint32Array.of(155,100,282),measurements:Float32Array.of(X,.65,-2.2,.8,-1.7,1.1)}},build(e,n){let r=e.upload(`background`,`float32`,n.background),i=e.upload(`forecast-mean`,`float32`,n.forecastMean),a=e.upload(`observation-cells`,`uint32`,n.cellRows),o=e.upload(`measurements`,`float32x2`,n.measurements),s=e.allocate(`parameters`,`float32`,2),c=e.allocate(`analysis`,`float32`,J*Y),l=e.allocate(`validity`,`uint32`,J),u=e.allocate(`mean-change`,`float32`,J),d=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new G({method:`letkf`,width:K,height:q,memberCount:Y,background:r.view,observations:{cellRows:a.view,values:o.view},parameters:s.view,output:{values:c.view,validity:l.view,status:{approximation:d(`approximation`),complete:d(`complete`),converged:d(`converged`),invalidCount:d(`invalid-count`),iterationCount:d(`iteration-count`),iterationLimitReached:d(`iteration-limit-reached`),unresolvedCount:d(`unresolved-count`)}}})),e.graph.add({getCommandNodes:e=>[t(e,{id:`ensemble-mean-change`,operation:`EnsembleKalmanFilterDisplay`,invocationCount:J,bindings:[{name:`analysis`,view:c.view,type:`f32`,access:`read`},{name:`forecast`,view:i.view,type:`f32`,access:`read`},{name:`change`,view:u.view,type:`f32`,access:`read_write`}],body:`
var total = 0.0;
for (var member = 0u; member < ${Y}u; member += 1u) {
  total += analysis[analysisOffset + index * ${Y}u + member];
}
change[changeOffset + index] = total / ${Y}.0 - forecast[forecastOffset + index];
`})]}),{outputs:{forecastMean:i,meanChange:u},update:({inflation:e,localizationRadius:t})=>{s.write(N({inflation:e,localizationRadius:t})),a.write(n.cellRows)}}},interaction:{kind:`place`,hint:`move the sensor`,rest:[11.5/K,6.5/q],resolve(e,{inputs:t}){let n=t.cellRows[0],r=T(t.cellIndex,e.x,e.y,n);return t.cellRows[0]=r,{rerun:r!==n,glyphs:Array.from(t.cellRows,(e,n)=>({shape:n===0?`crosshair`:`dot`,at:[t.centers[e*2],t.centers[e*2+1]]})),readout:`Sensor +${X} at ${r%K}, ${Math.floor(r/K)}`}}},draw:({outputs:e})=>[{layer:`raster`,...Z,values:e.forecastMean,context:!0,range:[-.5,.5]},{layer:`raster`,...Z,values:e.meanChange,ramp:`diverging`,range:[-1.4,1.4],alpha:.88}]});export{Q as default};