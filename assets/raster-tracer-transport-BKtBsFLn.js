import{f as e}from"./raster-grid-004g_EJ0.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{C as n,D as r,M as i,N as a,O as o,_ as s,j as c,v as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{E as f,a as p,b as m,m as h,y as g}from"./terrain-surface-runoff-kernels-CVdSe6r8.js";import{rt as _}from"./dist-DkmyNt-b.js";import{d as v,n as y}from"./construction-snapshot-DoJVhTks.js";import{a as b,i as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as S}from"./raster-grid-metadata-DO6MhI3g.js";import{n as C}from"./terrain-surface-runoff-nodes-DpsZtAYJ.js";import{t as w}from"./gpu-reduction-3lRYdrui.js";import{d as T,o as E,s as D,u as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{h as k,p as A,r as j}from"./wgsl-common-BKrfDSni.js";import{r as M}from"./raster-diffusion-arithmetic-wgsl-CJO_dE3x.js";import{t as N}from"./raster-band-CkYV6eRc.js";import{t as P}from"./gpu-raster-grid-Czdi1kaA.js";import{n as F}from"./define-run-CmSjKmXo.js";import{a as I}from"./pointer-overlay-BrluZLp7.js";import{Ht as L}from"./entry-preview-BpX85BBF.js";var R=`GPURasterTracerTransport`,z=2**22,B=.98,V=34028234663852886e22,ee=2**-126,H={timeStep:4,diffusivity:5,decayRate:6,settlingVelocity:7,dryDepth:8,maximumConcentration:9,boundTolerance:10,inflowConcentration:11};function te(e,n,r){t(e,n!=null&&Array.isArray(n.affine),`grid must supply raster metadata with a six-element affine`);let i=f(e,n,r);return o(e,`grid cell count`,i,z),i}function ne(t,n,r=`uniform`){let i=R;te(i,n,r);let{timeStep:a=1,diffusivity:o=0,decayRate:s=0,settlingVelocity:c=0,dryDepth:l=1e-5,maximumConcentration:u=V,boundTolerance:f=1e-5,inflowConcentration:p}=t,m=new Float32Array(12);e(m,n,{cellSizeIndex:0,northEdgeIndex:2}),d(i,`timeStep`,a,ee);for(let[e,t]of Object.entries({diffusivity:o,decayRate:s,settlingVelocity:c,dryDepth:l,maximumConcentration:u,boundTolerance:f,inflowConcentration:p}))t!==void 0&&d(i,e,t,0);return m.set([a,o,s,c,l,u,f,p??-1],H.timeStep),m}var U=[`initialMass`,`totalMass`,`inflow`,`outflow`,`reactionLoss`,`residual`],W=`
${A}
${j}
const UNLIMITED_DURATION: f32 = ${O(V)};
const MINIMUM_DURATION: f32 = ${O(ee)};

fn isNonnegative(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0;
}
`,G=`
fn getCellInfo(cell: u32) -> vec4f {
  let base = cellsOffset + 4u * cell;
  // Depth (-1 for a wall), ground area, original mass per area, invalid-input flag.
  return vec4f(cells[base], cells[base + 1u], cells[base + 2u], cells[base + 3u]);
}

fn getInitialDepth(cell: u32) -> f32 {
  if (cell == NO_CELL) { return -1.0; }
  return cells[cellsOffset + 4u * cell];
}
`,K=`
const DURATION: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const LIMIT_REACHED: u32 = 2u;
const SIMULATED_TIME: u32 = 3u;
const VALID_PLAN: u32 = 4u;
`;function re(e){let t=e.noDataValue,n=t===void 0||Number.isNaN(t)?``:` || rawDepth == ${O(t)}`;return`
  let rawDepth = depthValues[depthValuesOffset + index];
  let missing = ${e.validity?`depthValidity[depthValidityOffset + index] == 0u || `:``}isNanValue(rawDepth)${n};
  var depth = -1.0;
  var invalidDepth = false;
  if (!missing) {
    let calibrated = rawDepth * ${O(e.scale??1)} +
      ${O(e.offset??0)};
    invalidDepth = !isFiniteValue(rawDepth) || !isNonnegative(calibrated);
    if (!invalidDepth) { depth = calibrated; }
  }
  let area = getCellArea(index);
  let validArea = isFiniteValue(area) && area > 0.0;
  let rawMass = initialMass[initialMassOffset + index];
  let finiteMass = isFiniteValue(rawMass);
  let mass = select(0.0, rawMass, finiteMass);
  let cellAddress = cellsOffset + 4u * index;
  cells[cellAddress] = depth;
  cells[cellAddress + 1u] = select(0.0, area, validArea);
  cells[cellAddress + 2u] = mass;
  cells[cellAddress + 3u] = select(0.0, 1.0, invalidDepth || !validArea || !finiteMass);
  let stateAddress = stateOffset + 7u * index;
  state[stateAddress] = mass;
  state[stateAddress + 1u] = 0.0;
  state[stateAddress + 2u] = depth;
  state[stateAddress + 3u] = 0.0;
  state[stateAddress + 4u] = 0.0;
  state[stateAddress + 5u] = 0.0;
  state[stateAddress + 6u] = 0.0;
`}var ie=k;function ae(e,t){return`
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const CELL_COUNT: u32 = ${e*t}u;
const COLUMN_FACE_COUNT: u32 = ${(e+1)*t}u;
const NO_CELL: u32 = 0xffffffffu;

fn getCellFaces(cell: u32) -> vec4u {
  let row = cell / WIDTH;
  let column = cell % WIDTH;
  let columnFaceStart = row * (WIDTH + 1u);
  return vec4u(
    columnFaceStart + column,
    columnFaceStart + (column + 1u) % WIDTH,
    COLUMN_FACE_COUNT + row * WIDTH + column,
    COLUMN_FACE_COUNT + (row + 1u) % HEIGHT * WIDTH + column
  );
}

fn getFaceCells(face: u32) -> vec2u {
  if (face < COLUMN_FACE_COUNT) {
    let column = face % (WIDTH + 1u);
    let rowStart = face / (WIDTH + 1u) * WIDTH;
    return vec2u(rowStart + (column + WIDTH - 1u) % WIDTH, rowStart + column);
  }
  let rowFace = face - COLUMN_FACE_COUNT;
  let row = rowFace / WIDTH;
  let column = rowFace % WIDTH;
  return vec2u((row + HEIGHT - 1u) % HEIGHT * WIDTH + column, row * WIDTH + column);
}

fn isDuplicateSeamFace(face: u32) -> bool {
  if (face < COLUMN_FACE_COUNT) { return face % (WIDTH + 1u) == WIDTH; }
  return (face - COLUMN_FACE_COUNT) / WIDTH == HEIGHT;
}
`}function oe(e,t,n){return`
  let address = faceInfoOffset + 2u * index;
  faceInfo[address] = 0.0;
  faceInfo[address + 1u] = 0.0;
  ${n?`if (isDuplicateSeamFace(index)) { return; }`:``}
  let neighbors = getFaceCells(index);
  let atBoundary = ${n?`false`:`any(neighbors == vec2u(NO_CELL))`};
  ${e||n?``:`if (atBoundary) { return; }`}
  let first = getInitialDepth(neighbors.x);
  let second = getInitialDepth(neighbors.y);
  if ((neighbors.x != NO_CELL && first < 0.0) ||
      (neighbors.y != NO_CELL && second < 0.0)) { return; }

  var discharge = 0.0;
  if (index < COLUMN_FACE_COUNT) {
    discharge = dischargeX[dischargeXOffset + index];
  } else {
    discharge = dischargeY[dischargeYOffset + index - COLUMN_FACE_COUNT];
  }
  if (!isFiniteValue(discharge)) {
    faceInfo[address] = getNaN();
    return;
  }
  ${t?`faceInfo[address] = discharge;`:`
  let dryDepth = settings[settingsOffset + ${H.dryDepth}u];
  let donor = select(neighbors.y, neighbors.x, discharge > 0.0);
  if (donor == NO_CELL || getInitialDepth(donor) > dryDepth) { faceInfo[address] = discharge; }`}

  let diffusivity = settings[settingsOffset + ${H.diffusivity}u];
  if (!atBoundary && diffusivity > 0.0 ${t?``:`&& first > dryDepth && second > dryDepth`}) {
    // Keep the geometric coefficient separate from water depth, which can change at each stage.
    let geometry = getFaceGeometry(index, neighbors);
    let conductance = getTracerScaledRatio(diffusivity, geometry.x, geometry.y);
    faceInfo[address + 1u] = select(getNaN(), conductance, isNonnegative(conductance));
  }
`}var q=`
fn getFaceInfo(face: u32) -> vec2f {
  let address = faceInfoOffset + 2u * face;
  // Signed volumetric discharge (m³/s) and the geometric diffusion coefficient (m²/s).
  return vec2f(faceInfo[address], faceInfo[address + 1u]);
}
`,J=M+`
fn normalizeTracerParts(fraction: f32, exponent: i32) -> DiffusionFloatParts {
  let parts = splitDiffusionFloat(fraction);
  return DiffusionFloatParts(parts.fraction, parts.exponent + exponent);
}

fn getTracerRatioParts(first: f32, second: f32, divisor: f32) -> DiffusionFloatParts {
  let firstParts = splitDiffusionFloat(first);
  let secondParts = splitDiffusionFloat(second);
  let divisorParts = splitDiffusionFloat(divisor);
  return normalizeTracerParts(
    (firstParts.fraction * secondParts.fraction) / divisorParts.fraction,
    firstParts.exponent + secondParts.exponent - divisorParts.exponent);
}

fn packTracerParts(parts: DiffusionFloatParts) -> f32 {
  let change = scaleDiffusionFloat(parts.fraction, parts.exponent);
  return select(getNaN(), change.value, change.valid != 0u);
}

fn getTracerScaledRatio(first: f32, second: f32, divisor: f32) -> f32 {
  return packTracerParts(getTracerRatioParts(first, second, divisor));
}

fn getTracerPartsAtExponent(parts: DiffusionFloatParts, exponent: i32) -> f32 {
  return scaleDiffusionFloat(parts.fraction, parts.exponent - exponent).value;
}

fn addTracerRates(first: DiffusionFloatParts, second: DiffusionFloatParts) -> DiffusionFloatParts {
  if (first.fraction == 0.0) { return second; }
  if (second.fraction == 0.0) { return first; }
  let exponent = max(first.exponent, second.exponent);
  return normalizeTracerParts(
    getTracerPartsAtExponent(first, exponent) + getTracerPartsAtExponent(second, exponent),
    exponent);
}

fn getTracerStableDuration(area: f32, rate: DiffusionFloatParts) -> f32 {
  let areaParts = splitDiffusionFloat(area);
  let duration = scaleDiffusionFloat(
    (${B} * areaParts.fraction) / rate.fraction,
    areaParts.exponent - rate.exponent);
  return select(UNLIMITED_DURATION, duration.value, duration.valid != 0u);
}
`,se=`
fn getWaterDischarges(faces: vec4u) -> vec4f {
  return vec4f(getFaceInfo(faces.x).x, getFaceInfo(faces.y).x,
    getFaceInfo(faces.z).x, getFaceInfo(faces.w).x);
}

fn getNetWaterDischarge(discharges: vec4f) -> f32 {
  return (discharges.x - discharges.y) + (discharges.z - discharges.w);
}
`;function ce(e,t){return`
  let cell = getCellInfo(index);
  terms[termsOffset + index] = 0.0;
  if (cell.w != 0.0) { return; }
  let faces = getCellFaces(index);
  let discharges = getWaterDischarges(faces);
  let conductances = vec4f(getFaceInfo(faces.x).y, getFaceInfo(faces.y).y,
    getFaceInfo(faces.z).y, getFaceInfo(faces.w).y);
  if (!isFiniteValue(discharges.x) || !isFiniteValue(discharges.y) ||
      !isFiniteValue(discharges.z) || !isFiniteValue(discharges.w) ||
      !isFiniteValue(conductances.x) || !isFiniteValue(conductances.y) ||
      !isFiniteValue(conductances.z) || !isFiniteValue(conductances.w)) { return; }
  let dryDepth = settings[settingsOffset + ${H.dryDepth}u];
  var stableDuration = UNLIMITED_DURATION;
  var minimumDepth = cell.x;
  var maximumDepth = cell.x;
  ${t?`
  if (cell.x >= 0.0) {
    let requested = settings[settingsOffset + ${H.timeStep}u];
    if (!isNonnegative(requested)) { return; }
    let depthChange = getTracerScaledRatio(requested, getNetWaterDischarge(discharges), cell.y);
    let endDepth = cell.x + depthChange;
    let depthRoundoff = 9.5367431640625e-7 * max(cell.x, abs(depthChange));
    if (!isFiniteValue(endDepth) || endDepth < -depthRoundoff) { return; }
    maximumDepth = max(cell.x, endDepth);
    minimumDepth = max(min(cell.x, endDepth), max(dryDepth, MINIMUM_DURATION));
  }`:``}
  if (maximumDepth > dryDepth) {
    let outward = max(discharges * vec4f(-1.0, 1.0, -1.0, 1.0), vec4f(0.0));
    ${t?`
    // min(h_first,h_second)/h_cell is at most one at every eligible stage.
    let diffusionDepths = vec4f(minimumDepth);`:`
    let neighbors = vec4f(
      getInitialDepth(getFaceCells(faces.x).x), getInitialDepth(getFaceCells(faces.y).y),
      getInitialDepth(getFaceCells(faces.z).x), getInitialDepth(getFaceCells(faces.w).y));
    let diffusionDepths = max(vec4f(0.0), min(vec4f(minimumDepth), neighbors));`}
    // Divide out donor depth before calculating the duration. Keep exponents through the
    // sum so shallow layers and tiny or large discharges do not distort the Courant limit.
    var lossRate = DiffusionFloatParts(0.0, 0);
    for (var face = 0u; face < 4u; face += 1u) {
      // A minmod-reconstructed outgoing concentration is at most 1.5 times its donor average.
      let advection = getTracerRatioParts(outward[face], ${e?`1.5`:`1.0`}, minimumDepth);
      let diffusion = getTracerRatioParts(conductances[face], diffusionDepths[face], minimumDepth);
      lossRate = addTracerRates(addTracerRates(lossRate, advection), diffusion);
    }
    if (lossRate.fraction > 0.0) {
      stableDuration = getTracerStableDuration(cell.y, lossRate);
    }
  }
  terms[termsOffset + index] = stableDuration;
`}function le(e,t){return`
  control[controlOffset + DURATION] = 0.0;
  control[controlOffset + ITERATION_COUNT] = 0.0;
  control[controlOffset + LIMIT_REACHED] = 0.0;
  control[controlOffset + SIMULATED_TIME] = 0.0;
  control[controlOffset + VALID_PLAN] = 0.0;
  let requested = settings[settingsOffset + ${H.timeStep}u];
  let inflow = settings[settingsOffset + ${H.inflowConcentration}u];
  let stableDuration = minimumDuration[minimumDurationOffset];
  let validGeometry = settings[settingsOffset] > 0.0 && settings[settingsOffset + 1u] > 0.0 &&
    isFiniteValue(settings[settingsOffset]) && isFiniteValue(settings[settingsOffset + 1u]) &&
    isFiniteValue(settings[settingsOffset + 2u]) && isFiniteValue(settings[settingsOffset + 3u])
    ${t?`&& abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0`:``};
  if (!validGeometry || !isFiniteValue(requested) || requested < MINIMUM_DURATION ||
      !isNonnegative(settings[settingsOffset + ${H.diffusivity}u]) ||
      !isNonnegative(settings[settingsOffset + ${H.decayRate}u]) ||
      !isNonnegative(settings[settingsOffset + ${H.settlingVelocity}u]) ||
      !isNonnegative(settings[settingsOffset + ${H.dryDepth}u]) ||
      !isNonnegative(settings[settingsOffset + ${H.maximumConcentration}u]) ||
      !isNonnegative(settings[settingsOffset + ${H.boundTolerance}u]) ||
      !(inflow == -1.0 || isNonnegative(inflow)) ||
      stableDuration < MINIMUM_DURATION) { return; }

  // Compare against the duration covered by the budget without forming a potentially overflowing
  // Courant number or multiplying a large stable duration by the budget.
  let limited = ${e===0?`true`:`requested / ${e}.0 > stableDuration`};
  var iterations = ${e}.0;
  var duration = stableDuration;
  if (!limited) {
    iterations = min(${e}.0, max(1.0, ceil(requested / stableDuration)));
    duration = requested / iterations;
  }
  if (duration < MINIMUM_DURATION) { return; }
  control[controlOffset + DURATION] = duration;
  control[controlOffset + ITERATION_COUNT] = iterations;
  control[controlOffset + LIMIT_REACHED] = select(0.0, 1.0, limited);
  var elapsed = requested;
  if (limited) { elapsed = iterations * duration; }
  control[controlOffset + SIMULATED_TIME] = elapsed;
  control[controlOffset + VALID_PLAN] = 1.0;
`}var ue=`
struct TracerState {
  mass: vec2f,
  depth: vec2f,
  ledger: vec3f
}
`;function Y(e,t=`getState`){return`
fn ${t}(cell: u32) -> TracerState {
  let address = ${e}Offset + 7u * cell;
  // Mass and depth retain low words. Ledger lanes are gross inflow, outflow and reaction loss.
  return TracerState(vec2f(${e}[address], ${e}[address + 1u]),
    vec2f(${e}[address + 2u], ${e}[address + 3u]),
    vec3f(${e}[address + 4u], ${e}[address + 5u], ${e}[address + 6u]));
}
`}function de(e){return`
fn setState(cell: u32, value: TracerState) {
  let address = ${e}Offset + 7u * cell;
  ${e}[address] = value.mass.x;
  ${e}[address + 1u] = value.mass.y;
  ${e}[address + 2u] = value.depth.x;
  ${e}[address + 3u] = value.depth.y;
  ${e}[address + 4u] = value.ledger.x;
  ${e}[address + 5u] = value.ledger.y;
  ${e}[address + 6u] = value.ledger.z;
}
`}var fe=`
struct TracerSum { high: DiffusionFloatParts, low: DiffusionFloatParts }

fn getTracerPartsSum(first: DiffusionFloatParts, second: DiffusionFloatParts) -> TracerSum {
  let zero = DiffusionFloatParts(0.0, 0);
  if (first.fraction == 0.0) { return TracerSum(second, zero); }
  if (second.fraction == 0.0) { return TracerSum(first, zero); }
  // When the smaller term is entirely below the high word's precision, retain it in its
  // own scale. Otherwise both aligned fractions and their sum are near one.
  if (first.exponent - second.exponent > 26) { return TracerSum(first, second); }
  if (second.exponent - first.exponent > 26) { return TracerSum(second, first); }
  let exponent = max(first.exponent, second.exponent);
  let firstFraction = getTracerPartsAtExponent(first, exponent);
  let secondFraction = getTracerPartsAtExponent(second, exponent);
  let sum = firstFraction + secondFraction;
  let error = getAdditionRoundingError(firstFraction, secondFraction, sum);
  return TracerSum(normalizeTracerParts(sum, exponent), normalizeTracerParts(error, exponent));
}

fn accumulateTracerParts(total: TracerSum, change: DiffusionFloatParts) -> TracerSum {
  let next = getTracerPartsSum(total.high, change);
  let correction = getTracerPartsSum(total.low, next.low).high;
  return getTracerPartsSum(next.high, correction);
}

fn getTracerTransfer(
  duration: f32, carrier: f32, tracerDepth: f32, concentration: f32
) -> DiffusionFloatParts {
  // Advective transfer uses tracerDepth = 1. Diffusive transfer uses the shallower wet depth.
  let timeParts = splitDiffusionFloat(duration);
  let carrierParts = splitDiffusionFloat(carrier);
  let depthParts = splitDiffusionFloat(tracerDepth);
  let concentrationParts = splitDiffusionFloat(concentration);
  return normalizeTracerParts(
    timeParts.fraction * carrierParts.fraction * depthParts.fraction * concentrationParts.fraction,
    timeParts.exponent + carrierParts.exponent + depthParts.exponent + concentrationParts.exponent);
}

fn getTracerAreaChange(transfer: DiffusionFloatParts, area: DiffusionFloatParts) -> DiffusionFloatParts {
  return normalizeTracerParts(transfer.fraction / area.fraction, transfer.exponent - area.exponent);
}

fn getTracerDepth(cell: u32) -> f32 {
  if (cell == NO_CELL) { return -1.0; }
  let depth = getState(cell).depth;
  return depth.x + depth.y;
}
`,pe=`
// Beyond this exponent even maximum float32 mass rounds below half a minimum subnormal.
const REACTION_EXTINCTION_EXPONENT: f32 = 194.0;

fn attenuateTracerWord(value: f32, exponent: f32) -> f32 {
  if (value == 0.0 || exponent >= REACTION_EXTINCTION_EXPONENT) { return 0.0; }
  // Keep the exponential mantissa near one and apply its binary scale to the mass itself.
  let amount = splitDiffusionFloat(value);
  let power = floor(exponent * 1.4426950408889634);
  let remainder = (exponent - power * 0.693145751953125) - power * 0.000001428606765330187;
  return scaleDiffusionFloat(amount.fraction * exp(-remainder), amount.exponent - i32(power)).value;
}

fn reactTracer(current: TracerState, info: vec4f, duration: f32) -> TracerState {
  if (info.x < 0.0 || !isFiniteValue(current.mass.x) || !isFiniteValue(current.mass.y)) {
    return current;
  }
  let depth = current.depth.x + current.depth.y;
  let velocity = settings[settingsOffset + ${H.settlingVelocity}u];
  var exponent = settings[settingsOffset + ${H.decayRate}u] * duration;
  if (velocity > 0.0 && depth > settings[settingsOffset + ${H.dryDepth}u]) {
    let settling = getTracerScaledRatio(duration, velocity, depth);
    // With finite positive operands an overflowing rate extinguishes any float32 mass.
    exponent += select(REACTION_EXTINCTION_EXPONENT, settling, isFiniteValue(settling));
  }
  if (exponent <= 0.0) { return current; }
  var updated = current;
  if (exponent <= 0.01) {
    // Evaluate 1-exp(-x) as a small-argument series so sub-ulp losses reach the low word.
    let loss = exponent * (1.0 - exponent * (0.5 - exponent * (0.1666666667 - exponent / 24.0)));
    updated.mass = addRunoffChange(current.mass, -(current.mass.x + current.mass.y) * loss);
  } else {
    updated.mass = addRunoffChange(vec2f(attenuateTracerWord(current.mass.x, exponent), 0.0),
      attenuateTracerWord(current.mass.y, exponent));
  }
  let loss = (current.mass.x - updated.mass.x) + (current.mass.y - updated.mass.y);
  updated.ledger.z += loss * info.y;
  return updated;
}
`;function me(e,t,n){let r=e?`
fn getReconstructedConcentration(face: u32, donor: u32, positive: bool) -> f32 {
  let center = getFluxConcentration(donor);
  let donorFaces = getCellFaces(donor);
  let horizontal = face < COLUMN_FACE_COUNT;
  let before = getFaceCells(select(donorFaces.z, donorFaces.x, horizontal)).x;
  let after = getFaceCells(select(donorFaces.w, donorFaces.y, horizontal)).y;
  let dryDepth = settings[settingsOffset + ${H.dryDepth}u];
  if (getTracerDepth(before) <= dryDepth || getTracerDepth(after) <= dryDepth) { return center; }
  let backward = center - getFluxConcentration(before);
  let forward = getFluxConcentration(after) - center;
  var slope = 0.0;
  // Test the signs without multiplying two slopes, which can overflow or underflow.
  if ((backward > 0.0 && forward > 0.0) || (backward < 0.0 && forward < 0.0)) {
    slope = select(-1.0, 1.0, backward > 0.0) * min(abs(backward), abs(forward));
  }
  let maximum = settings[settingsOffset + ${H.maximumConcentration}u];
  return clamp(center + select(-0.5, 0.5, positive) * slope, 0.0, maximum);
}
`:``,i=t?`
  if (donor == NO_CELL) {
    let inflow = settings[settingsOffset + ${H.inflowConcentration}u];
    let interior = select(neighbors.x, neighbors.y, positive);
    if (inflow < 0.0) { return getFluxConcentration(interior); }
    return min(inflow, settings[settingsOffset + ${H.maximumConcentration}u]);
  }
`:``;return`
fn getFluxConcentration(cell: u32) -> f32 {
  if (cell == NO_CELL) { return 0.0; }
  let stateValue = getState(cell);
  let depth = stateValue.depth.x + stateValue.depth.y;
  if (depth <= settings[settingsOffset + ${H.dryDepth}u]) { return 0.0; }
  return clamp((stateValue.mass.x + stateValue.mass.y) / depth, 0.0,
    settings[settingsOffset + ${H.maximumConcentration}u]);
}
${r}
fn getAdvectedConcentration(face: u32, neighbors: vec2u, positive: bool) -> f32 {
  let donor = select(neighbors.y, neighbors.x, positive);
  ${i}
  return ${e?`getReconstructedConcentration(face, donor, positive)`:`getFluxConcentration(donor)`};
}

fn getFaceTransfer(face: u32, duration: f32) -> DiffusionFloatParts {
  let carrier = getFaceInfo(face);
  let neighbors = getFaceCells(face);
  var transfer = DiffusionFloatParts(0.0, 0);
  if (carrier.x != 0.0) {
    transfer = getTracerTransfer(duration, carrier.x, 1.0,
      getAdvectedConcentration(face, neighbors, carrier.x > 0.0));
  }
  if (carrier.y != 0.0) {
    let depth = min(getTracerDepth(neighbors.x), getTracerDepth(neighbors.y));
    if (depth > settings[settingsOffset + ${H.dryDepth}u]) {
      let diffusion = getTracerTransfer(duration, carrier.y, depth,
        getFluxConcentration(neighbors.x) - getFluxConcentration(neighbors.y));
      transfer = getTracerPartsSum(transfer, diffusion).high;
    }
  }
  return transfer;
}

fn advanceTracer(cell: u32) -> TracerState {
  var current = getState(cell);
  let info = getCellInfo(cell);
  if (info.x < 0.0 || !isFiniteValue(current.mass.x) || !isFiniteValue(current.mass.y)) {
    return current;
  }
  let duration = control[controlOffset + DURATION];
  let faces = getCellFaces(cell);
  let west = getFaceTransfer(faces.x, duration);
  let east = getFaceTransfer(faces.y, duration);
  let north = getFaceTransfer(faces.z, duration);
  let south = getFaceTransfer(faces.w, duration);
  ${t?`
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  let boundary = vec4<bool>(column == 0u, column + 1u == WIDTH, row == 0u, row + 1u == HEIGHT);
  let outward = select(vec4f(0.0), vec4f(
    -packTracerParts(west), packTracerParts(east),
    -packTracerParts(north), packTracerParts(south)), boundary);
  let incoming = dot(max(-outward, vec4f(0.0)), vec4f(1.0));
  let outgoing = dot(max(outward, vec4f(0.0)), vec4f(1.0));
  `:`let incoming = 0.0; let outgoing = 0.0;`}
  // Keep the face transfers scaled through area division and cancellation. Form the net
  // change before applying it to storage so a balanced inflow cannot overflow a large cell.
  let area = splitDiffusionFloat(info.y);
  let westChange = getTracerAreaChange(west, area);
  let eastChange = getTracerAreaChange(DiffusionFloatParts(-east.fraction, east.exponent), area);
  let northChange = getTracerAreaChange(north, area);
  let southChange = getTracerAreaChange(DiffusionFloatParts(-south.fraction, south.exponent), area);
  var net = accumulateTracerParts(
    getTracerPartsSum(westChange, eastChange), northChange);
  net = accumulateTracerParts(net, southChange);
  let stored = TracerSum(splitDiffusionFloat(current.mass.x), splitDiffusionFloat(current.mass.y));
  let updated = accumulateTracerParts(accumulateTracerParts(stored, net.high), net.low);
  current.mass = vec2f(packTracerParts(updated.high), packTracerParts(updated.low));
  current.ledger += vec3f(incoming, outgoing, 0.0);
  ${n?`
  let waterDischarges = getWaterDischarges(faces);
  current.depth = addRunoffFaceChanges(current.depth, vec4f(
    getTracerScaledRatio(duration, waterDischarges.x, info.y),
    getTracerScaledRatio(duration, -waterDischarges.y, info.y),
    getTracerScaledRatio(duration, waterDischarges.z, info.y),
    getTracerScaledRatio(duration, -waterDischarges.w, info.y)));`:``}
  return current;
}
`}function he(e,t,n,r){let i=!r||e,a=W+J+p+G+K+ue+Y(r?`trial`:`state`)+de(r?`state`:`trial`)+(i?q+(n?se+h:``)+fe+me(e,t,n):``)+(r?pe:``)+(r&&e?Y(`state`,`getOriginalState`):``),o=`
  let duration = control[controlOffset + DURATION];
  setState(index, reactTracer(transported, getCellInfo(index), duration));`;return{declarations:a,body:r?e?`
  let original = getOriginalState(index);
  let advanced = advanceTracer(index);
  var transported = original;
  // Advance the high and low words together without losing small conservative changes.
  transported.mass = addRunoffChange(addRunoffChange(original.mass,
    0.5 * (advanced.mass.x - original.mass.x)), 0.5 * (advanced.mass.y - original.mass.y));
  ${n?`
  transported.depth = addRunoffChange(addRunoffChange(original.depth,
    0.5 * (advanced.depth.x - original.depth.x)), 0.5 * (advanced.depth.y - original.depth.y));`:``}
  transported.ledger = 0.5 * original.ledger + 0.5 * advanced.ledger;
  ${o}`:`
  let transported = getState(index);
  ${o}`:`setState(index, advanceTracer(index));`}}var ge=W+G+K+ue+Y(`state`),_e=`
  let cell = getCellInfo(index);
  let transported = getState(index);
  let depth = transported.depth.x + transported.depth.y;
  let wet = depth > settings[settingsOffset + ${H.dryDepth}u];
  let validPlan = control[controlOffset + VALID_PLAN] != 0.0;
  let mass = transported.mass.x + transported.mass.y;
  var concentration = getNaN();
  var usableConcentration = false;
  if (validPlan && wet && isFiniteValue(mass)) {
    concentration = mass / depth;
    usableConcentration = isFiniteValue(concentration);
  }
  outputMass[outputMassOffset + index] = mass;
  outputConcentration[outputConcentrationOffset + index] = select(getNaN(), concentration, usableConcentration);
  outputValidity[outputValidityOffset + index] = select(0u, 1u, usableConcentration);

  var boundViolation = false;
  if (usableConcentration) {
    let tolerance = settings[settingsOffset + ${H.boundTolerance}u];
    let maximum = settings[settingsOffset + ${H.maximumConcentration}u];
    boundViolation = concentration < -tolerance || concentration - maximum > tolerance;
  }

  let initialMass = cell.z * cell.y;
  let totalMass = mass * cell.y;
  let reactionLoss = transported.ledger.z;
  // Use the published per-area mass, subtracting before forming the integrated difference.
  let storageChange = (mass - cell.z) * cell.y;
  let residual = (storageChange + reactionLoss) + (transported.ledger.y - transported.ledger.x);
  let valid = isFiniteValue(initialMass) && isFiniteValue(totalMass) && isFiniteValue(transported.ledger.x) &&
    isFiniteValue(transported.ledger.y) && isFiniteValue(reactionLoss) && isFiniteValue(residual) &&
    isFiniteValue(depth) && (!wet || usableConcentration);
  let metricAddress = metricsOffset + index;
  metrics[metricAddress] = initialMass;
  metrics[metricAddress + CELL_COUNT] = totalMass;
  metrics[metricAddress + 2u * CELL_COUNT] = transported.ledger.x;
  metrics[metricAddress + 3u * CELL_COUNT] = transported.ledger.y;
  metrics[metricAddress + 4u * CELL_COUNT] = reactionLoss;
  metrics[metricAddress + 5u * CELL_COUNT] = residual;
  metrics[metricAddress + 6u * CELL_COUNT] = select(0.0, 1.0, boundViolation);
  metrics[metricAddress + 7u * CELL_COUNT] = select(1.0, 0.0, valid);
`,X=Float32Array.BYTES_PER_ELEMENT;function ve(e,r,i,a){let{device:o}=e;for(let[e,t]of[[`cell geometry and initial masses`,4*i],[`face discharges and conductances`,2*a],[`tracer state`,7*i],[`mass ledger`,8*i]])n(o,r,e,X*t,`reduce grid dimensions`),s(r,`${e} byteLength`,X*t,0,o.limits.maxBufferSize);t(r,o.limits.maxComputeWorkgroupSizeX>=256&&o.limits.maxComputeInvocationsPerWorkgroup>=256,`grid reductions require at least 256 invocations per compute workgroup in x`),t(r,o.limits.maxStorageBuffersPerShaderStage>=8,`output.status publication requires at least eight storage bindings per compute stage`)}function ye(e,t,n){let{depth:r,grid:i,output:a,maximumIterations:o}=n,{width:s,height:c}=i,{status:l}=a,u=s*c,d=(s+1)*c+s*(c+1);ve(e,t,u,d);let f=[],p=(n,r)=>v(e,`${t}-${n}`,`float32`,r),h=(n,r)=>{f.push(D(e,{id:`${t}-${n}`,operation:R,...r}))},_=T,y=(e,t)=>T(e,t,`read_write`),b=(n,r,i,a)=>{let o=new w({id:`${t}-${n}`,input:r,output:i,operation:a});f.push(...o.getCommandNodes(e))},x=(t,n,r)=>e.createDataView(t.buffer,{format:`float32`,byteOffset:t.byteOffset+X*n*r,length:r}),S=p(`cells`,4*u),C=p(`face-info`,2*d),O=p(`state`,7*u),k=p(`control`,5),A=p(`stable-durations`,u),j=p(`minimum-duration`,1),M=n.boundary===`open`,N=n.boundary===`periodic`,P=n.scheme===`muscl`,F=n.carrier===`continuity`,I=N?ae(s,c):m(s,c),L=I+g(n.cellSizeMode??`uniform`),z=_(`settings`,n.parameters);if(h(`initialize`,{invocationCount:u,bindings:[z,_(`depthValues`,r.storage.values),...r.validity?[_(`depthValidity`,r.validity)]:[],_(`initialMass`,n.mass),y(`cells`,S),y(`state`,O)],declarations:W+ie+L,body:re(r)}),h(`prepare-faces`,{invocationCount:d,bindings:[z,_(`cells`,S),_(`dischargeX`,n.faceDischargeX),_(`dischargeY`,n.faceDischargeY),y(`faceInfo`,C)],declarations:W+J+L+G,body:oe(M,F,N)}),h(`measure-safe-duration`,{invocationCount:u,bindings:[z,_(`cells`,S),_(`faceInfo`,C),y(`terms`,A)],declarations:W+J+I+G+q+se,body:ce(P,F)}),b(`reduce-safe-duration`,A,j,`min`),h(`plan-substeps`,{invocationCount:1,bindings:[z,_(`minimumDuration`,j),y(`control`,k)],declarations:W+K,body:le(o,n.cellSizeMode===`geographic`)}),o>0){let n=p(`trial`,7*u),r=E(e,{id:`${t}-dispatch-template`,operation:R,shapes:[[u]]}),i=E(e,{id:`${t}-dispatch`,operation:R,shapes:Array.from({length:o},()=>[u])});h(`dispatch-template`,{invocationCount:1,bindings:[r.binding],body:r.armWGSL}),h(`gate-substeps`,{invocationCount:o,bindings:[_(`control`,k),_(`dispatchTemplate`,r.view),i.binding],declarations:K,body:`
  let address = dispatchOffset + 3u * index;
  let armed = index < u32(control[controlOffset + ITERATION_COUNT]);
  dispatch[address] = select(0u, dispatchTemplate[dispatchTemplateOffset], armed);
  dispatch[address + 1u] = dispatchTemplate[dispatchTemplateOffset + 1u];
  dispatch[address + 2u] = dispatchTemplate[dispatchTemplateOffset + 2u];`});let a=[z,_(`cells`,S),_(`control`,k)],s=_(`faceInfo`,C),c=he(P,M,F,!1),l=he(P,M,F,!0);for(let e=0;e<o;e++){let t=i.getGate(e);h(`predict-${e}`,{invocationCount:u,bindings:[...a,s,_(`state`,O),y(`trial`,n)],declarations:I+c.declarations,body:c.body,...t}),h(`commit-${e}`,{invocationCount:u,bindings:[...a,...P?[s]:[],_(`trial`,n),y(`state`,O)],declarations:I+l.declarations,body:l.body,...t})}}let B=p(`metrics`,8*u),V=p(`summary`,8);h(`publish-cells`,{invocationCount:u,bindings:[z,_(`cells`,S),_(`control`,k),_(`state`,O),y(`outputMass`,a.mass),y(`outputConcentration`,a.concentration),y(`outputValidity`,a.validity),y(`metrics`,B)],declarations:I+ge,body:_e});for(let[e,t]of[...U,`bound-violations`,`invalid-metrics`].entries())b(`reduce-${t}`,x(B,e,u),x(V,e,1),t===`invalid-metrics`?`max`:`sum`);return h(`publish-ledger`,{invocationCount:1,bindings:[_(`summary`,V),...U.map(e=>y(e,l.massBalance[e])),y(`boundViolationCount`,l.boundViolationCount)],body:`
  ${U.map((e,t)=>`${e}[${e}Offset] = summary[summaryOffset + ${t}u];`).join(`
  `)}
  boundViolationCount[boundViolationCountOffset] = u32(summary[summaryOffset + 6u]);`}),h(`publish-status`,{invocationCount:1,bindings:[_(`control`,k),_(`summary`,V),y(`validity`,l.validity),y(`complete`,l.complete),y(`approximation`,l.approximation),y(`iterationCount`,l.iterationCount),y(`converged`,l.converged),y(`iterationLimitReached`,l.iterationLimitReached)],declarations:K+W,body:`
  let numericallyUsable = control[controlOffset + VALID_PLAN] != 0.0 &&
    summary[summaryOffset + 7u] == 0.0 &&
    ${U.map((e,t)=>`isFiniteValue(summary[summaryOffset + ${t}u])`).join(` && `)};
  let limited = control[controlOffset + LIMIT_REACHED] != 0.0;
  let finished = numericallyUsable && !limited;
  validity[validityOffset] = select(0u, 1u, numericallyUsable);
  complete[completeOffset] = select(0u, 1u, finished && summary[summaryOffset + 6u] == 0.0);
  approximation[approximationOffset] = 1u;
  iterationCount[iterationCountOffset] = u32(control[controlOffset + ITERATION_COUNT]);
  converged[convergedOffset] = select(0u, 1u, finished);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, limited);`}),h(`publish-time`,{invocationCount:1,bindings:[_(`control`,k),y(`simulatedTime`,l.simulatedTime)],declarations:K,body:`simulatedTime[simulatedTimeOffset] = control[controlOffset + SIMULATED_TIME];`}),f}var be=[`complete`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`,`validity`],xe=[...be,`boundViolationCount`],Se=[...xe,`simulatedTime`,`massBalance`],Ce=class{id;estimatedCommandNodeCount;props;bindingViews;constructor(e){let n=y(e,[`id`,`grid`,`cellSizeMode`,`depth`,`mass`,`faceDischargeX`,`faceDischargeY`,`parameters`,`boundary`,`scheme`,`carrier`,`maximumIterations`,`output`]),r=n.id??`GPURasterTracerTransport`,o=n.cellSizeMode??`uniform`,f=n.boundary??`closed`,p=n.scheme??`upwind`,m=n.carrier??`fixed-depth`;t(r,n.grid!=null,`grid must supply raster metadata`);let h=y(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);t(r,Array.isArray(h.affine),`grid.affine must contain six finite values`);let g=S(h),v=te(r,g,o);s(r,`maximumIterations`,n.maximumIterations,0,256),t(r,f===`closed`||f===`open`||f===`periodic`,`boundary must be closed, open or periodic`),t(r,f!==`periodic`||o===`uniform`,`cellSizeMode must be uniform for a periodic boundary`),t(r,p===`upwind`||p===`muscl`,`scheme must be upwind or muscl`),t(r,m===`fixed-depth`||m===`continuity`,`carrier must be fixed-depth or continuity`),t(r,n.depth!=null,`depth must supply a raster band`);let b=y(n.depth,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);t(r,typeof b.id==`string`&&b.id.length>0,`depth.id must be a nonempty band identifier`);let w=b.storage&&y(b.storage,[`kind`,`values`]);t(r,b.format===`float32`&&w?.kind===`buffer`,`depth must use a float32 buffer raster band`);let T={...b,storage:w};for(let e of[`scale`,`offset`,`noDataValue`]){let t=T[e];t!==void 0&&!(e===`noDataValue`&&Number.isNaN(t))&&d(r,`depth.${e}`,t)}t(r,n.output!=null,`output must supply mass, concentration, validity and status`);let E=y(n.output,[`mass`,`concentration`,`validity`,`status`]);t(r,E.status!=null&&typeof E.status==`object`,`output.status must supply transport status views`),i(r,E.status,Se,e=>`output.status.${String(e)} must be a supported status field`);let D=y(E.status,Se);t(r,D.massBalance!=null&&typeof D.massBalance==`object`,`output.status.massBalance must supply the tracer mass ledger views`),i(r,D.massBalance,U,e=>`output.status.massBalance.${String(e)} must be a supported mass-balance field`);let O={...D,massBalance:y(D.massBalance,U)},k={...E,status:O},A={"depth.storage.values":T.storage.values,"depth.validity":T.validity,mass:n.mass,faceDischargeX:n.faceDischargeX,faceDischargeY:n.faceDischargeY,parameters:n.parameters},j={},M;for(let[e,i,o,s]of[[`depth.storage.values`,T.storage.values,`float32`,v],...T.validity===void 0?[]:[[`depth.validity`,T.validity,`uint32`,v]],[`mass`,n.mass,`float32`,v],[`faceDischargeX`,n.faceDischargeX,`float32`,(g.width+1)*g.height],[`faceDischargeY`,n.faceDischargeY,`float32`,g.width*(g.height+1)],[`parameters`,n.parameters,`float32`,12],[`output.mass`,k.mass,`float32`,v],[`output.concentration`,k.concentration,`float32`,v],[`output.validity`,k.validity,`uint32`,v],...xe.map(e=>[`output.status.${e}`,O[e],`uint32`,1]),[`output.status.simulatedTime`,O.simulatedTime,`float32`,1],...U.map(e=>[`output.status.massBalance.${e}`,O.massBalance[e],`float32`,1])])a(r,e,i,s),c(i,[o],`${r} ${e}`),t(r,(i.buffer.usage&_.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`),M??=i.buffer.graph,t(r,i.buffer.graph===M,`${e} must belong to the same graph as depth`),e.startsWith(`output.`)&&(j[e]=i);x(r,j,{separateDispatches:!0});let N=[[`output.mass`,`output.concentration`,`output.validity`],[`output.status.boundViolationCount`,...U.map(e=>`output.status.massBalance.${e}`)],be.map(e=>`output.status.${e}`)];for(let e of N)x(r,Object.fromEntries(e.map(e=>[e,j[e]])),{strictAlignedBindings:!0});u(r,j,A),this.id=r,this.props={...n,grid:g,cellSizeMode:o,boundary:f,scheme:p,carrier:m,depth:T,output:k},this.bindingViews={...A,...j},this.estimatedCommandNodeCount=10+2*n.maximumIterations+9*C(v).length,l(r,this.estimatedCommandNodeCount)}getCommandNodes(e){return r(this.id,e,Object.values(this.bindingViews)),b(e,this.id,this.bindingViews),ye(e,this.id,this.props)}},Z=48,Q=27,$=1296,we=[0,1],Te=F({parameters:L,caption:`Grey marks the initial pulse. Color shows the transported concentration.`,createInputs(){return{mass:Float32Array.from({length:$},(e,t)=>{let n=t%Z+.5-11,r=Math.floor(t/Z)+.5-Q/2;return Math.exp(-.5*((n/2.6)**2+(r/2.2)**2))}),depth:new Float32Array($).fill(1),faceDischargeX:new Float32Array(1323).fill(1),faceDischargeY:new Float32Array(1344)}},build(e,t){let n=P({width:Z,height:Q,cellSize:1}),r=e.upload(`initial-mass`,`float32`,t.mass),i=e.upload(`water-depth`,`float32`,t.depth),a=e.allocate(`concentration`,`float32`,$),o=e.allocate(`tracer-settings`,`float32`,12),s=t=>e.allocate(t,`uint32`,1).view,c=t=>e.allocate(t,`float32`,1).view;return e.graph.add(new Ce({grid:n,depth:N(i.view,n),mass:r.view,faceDischargeX:e.upload(`column-discharge`,`float32`,t.faceDischargeX).view,faceDischargeY:e.upload(`row-discharge`,`float32`,t.faceDischargeY).view,parameters:o.view,scheme:`muscl`,boundary:`open`,maximumIterations:68,output:{mass:e.allocate(`transported-mass`,`float32`,$).view,concentration:a.view,validity:e.allocate(`concentration-validity`,`uint32`,$).view,status:{validity:s(`validity`),approximation:s(`approximation`),complete:s(`complete`),iterationCount:s(`iteration-count`),converged:s(`converged`),iterationLimitReached:s(`iteration-limit-reached`),boundViolationCount:s(`bound-violation-count`),simulatedTime:c(`simulated-time`),massBalance:{initialMass:c(`ledger-initial-mass`),totalMass:c(`ledger-total-mass`),inflow:c(`ledger-inflow`),outflow:c(`ledger-outflow`),reactionLoss:c(`ledger-reaction-loss`),residual:c(`ledger-residual`)}}}})),{outputs:{mass:r,concentration:a},update({timeStep:e,diffusivity:t}){o.write(ne({timeStep:e,diffusivity:t,inflowConcentration:0},n))}}},interaction:I(L,{kind:`pad`,hint:`time and spread`,x:`timeStep`,y:`diffusivity`,decorate:({timeStep:e,diffusivity:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`${e.toFixed(2)} s · ${t.toFixed(2)} m²/s`})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.mass,columns:Z,rows:Q,range:we,ramp:`grey`,fade:!0,smoothing:!0},{layer:`raster`,values:e.concentration,columns:Z,rows:Q,range:we,fade:!0,smoothing:!0}]});export{Te as default};