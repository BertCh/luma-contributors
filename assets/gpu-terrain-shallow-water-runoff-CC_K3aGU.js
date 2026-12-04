import{t as e}from"./gpu-raster-DyQ7IG51.js";import{D as t,I as n,N as r,_ as i,j as a,v as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as c,n as l,r as u}from"./construction-snapshot-DoJVhTks.js";import{b as d,c as f,d as p,i as m,u as h}from"./raster-band-utils-CSuUYOxG.js";import{r as g}from"./terrain-binding-preflight-BtK0W7sy.js";import{C as _,E as v,S as y,a as b,b as x,g as S,l as C,m as w,w as ee,y as T}from"./terrain-surface-runoff-kernels-CVdSe6r8.js";import{n as E}from"./terrain-surface-runoff-nodes-DpsZtAYJ.js";import{t as D}from"./gpu-reduction-3lRYdrui.js";import{n as O}from"./raster-grid-metadata-DO6MhI3g.js";import{r as k}from"./analysis-validation-error-CvcPbFHS.js";import{d as A,o as j,s as M}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as N}from"./adaptive-time-step-parameters-CWovqwqB.js";var P=`GPUTerrainShallowWaterRunoff`,F=264,I=8,L=[`initialStorage`,`rainIn`,`infiltrationLoss`,`outflow`,`stored`,`residual`],R=[`rainIn`,`infiltrationLoss`,`outflow`,`residual`],z=[`complete`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`,`validity`,`cflExceeded`,`rejectionCount`,`retryLimitReached`,`minimumDurationReached`],B=[...z,`simulatedTime`,`lastTimeStep`,`massBalance`],V=`
const RUNNING: u32 = 6u;
const REJECTIONS: u32 = 7u;
const STEP_REJECTIONS: u32 = 8u;
const RETRY_LIMIT: u32 = 9u;
const TERMINAL_CFL: u32 = 10u;
const MINIMUM_DURATION_REACHED: u32 = 11u;
const MINIMUM_DURATION: f32 = ${N};
`,H=`
override REQUESTED_STEPS: u32;
override ATTEMPT_BUDGET: u32;
`,te=`
const CELL_WORDS: u32 = 5u;
const PREDICTED_WORDS: u32 = 16u;
const FACE_WORDS: u32 = 5u;
const TRIAL_WORDS: u32 = 10u;
const LEDGER_WORDS: u32 = 8u;
const SUMMARY_WORDS: u32 = 5u;

fn finiteVector(values: vec3<f32>) -> bool {
  return isFiniteValue(values.x) && isFiniteValue(values.y) && isFiniteValue(values.z);
}

fn finiteFaces(values: vec4<f32>) -> bool {
  return finiteVector(values.xyz) && isFiniteValue(values.w);
}

fn waveSpeed(waterDepth: f32) -> f32 {
  return sqrt(GRAVITY) * sqrt(waterDepth);
}

fn pressure(waterDepth: f32) -> f32 {
  return (0.5 * GRAVITY * waterDepth) * waterDepth;
}

fn cellVelocity(conserved: vec3<f32>, dryDepth: f32) -> vec2<f32> {
  if (conserved.x <= dryDepth) { return vec2<f32>(0.0); }
  return conserved.yz / conserved.x;
}

fn speedMagnitude(velocity: vec2<f32>) -> f32 {
  let scale = max(abs(velocity.x), abs(velocity.y));
  if (scale == 0.0) { return 0.0; }
  return scale * length(velocity / scale);
}

fn normalOrder(values: vec3<f32>, columnFace: bool) -> vec3<f32> {
  return select(values.xzy, values, columnFace);
}

fn fluxFromVelocity(waterDepth: f32, velocity: vec2<f32>) -> vec3<f32> {
  let discharge = waterDepth * velocity.x;
  return vec3<f32>(discharge, discharge * velocity.x + pressure(waterDepth),
    discharge * velocity.y);
}

fn physicalFlux(normalState: vec3<f32>) -> vec3<f32> {
  return fluxFromVelocity(normalState.x, cellVelocity(normalState, 0.0));
}
`,ne=`
struct ShallowWaterEdge {
  depthWords: vec2<f32>,
  momentum: vec2<f32>,
}

fn edgeDepth(edge: ShallowWaterEdge) -> f32 {
  return edge.depthWords.x + edge.depthWords.y;
}

fn exceedsDryDepth(depthWords: vec2<f32>, dryDepth: f32) -> bool {
  let difference = addRunoffChange(depthWords, -dryDepth);
  return difference.x > 0.0 || (difference.x == 0.0 && difference.y > 0.0);
}

fn edgeConserved(edge: ShallowWaterEdge) -> vec3<f32> {
  return vec3<f32>(edgeDepth(edge), edge.momentum);
}
`,re=`
fn loadDepth(cell: u32) -> vec2<f32> {
  let base = acceptedOffset + CELL_WORDS * cell;
  return vec2<f32>(accepted[base], accepted[base + 1u]);
}

fn loadCell(cell: u32) -> vec3<f32> {
  let base = acceptedOffset + CELL_WORDS * cell;
  let words = loadDepth(cell);
  return vec3<f32>(words.x + words.y, accepted[base + 2u], accepted[base + 3u]);
}

fn getDryDepth() -> f32 {
  return settings[settingsOffset + ${_.dryDepth}u];
}

fn cellRate(conserved: vec3<f32>, size: vec2<f32>) -> f32 {
  let velocity = cellVelocity(conserved, getDryDepth());
  let rate = (abs(velocity) + vec2<f32>(waveSpeed(conserved.x))) / size;
  return rate.x + rate.y;
}

fn isUsableCell(cell: u32, conserved: vec3<f32>, size: vec2<f32>) -> bool {
  let base = acceptedOffset + CELL_WORDS * cell;
  return finiteVector(conserved) && conserved.x >= 0.0 && isNonnegative(accepted[base]) &&
    isNonnegative(accepted[base + 4u]) &&
    (conserved.x > 0.0 || all(conserved.yz == vec2<f32>(0.0))) &&
    isNonnegative(cellRate(conserved, size)) &&
    isNonnegative(speedMagnitude(cellVelocity(conserved, getDryDepth())));
}

fn hasUsableGeometry(size: vec2<f32>) -> bool {
  let area = size.x * size.y;
  return size.x > 0.0 && size.y > 0.0 && area > 0.0 && isFiniteValue(area);
}
`,ie=`
  let size = getGroundCellSize(index / WIDTH);
  var rate = INVALID_DEPTH;
  if (hasUsableGeometry(size)) {
    rate = 0.0;
    if (isActive(index)) {
      let conserved = loadCell(index);
      let storageVolume = getStorageVolume(loadDepth(index), size.x * size.y);
      rate = select(INVALID_DEPTH, cellRate(conserved, size),
        isUsableCell(index, conserved, size) && isNonnegative(storageVolume));
    }
  }
  terms[termsOffset + index] = rate;
`;function ae(e,t){return`
  let duration = settings[settingsOffset + ${_.timeStep}u];
  let courant = settings[settingsOffset + ${_.courantFactor}u];
  let initialRate = maximumRate[maximumRateOffset];
  let stored = initialStorage[initialStorageOffset];
  let valid = initialRate < INVALID_DEPTH && isNonnegative(stored) &&
    isFiniteValue(duration) && duration >= MINIMUM_DURATION &&
    isFiniteValue(courant) && courant > 0.0 && courant <= 1.0 &&
    isNonnegative(settings[settingsOffset + ${_.dryDepth}u]) &&
    isNonnegative(settings[settingsOffset + ${_.rainfallRate}u]) &&
    isNonnegative(settings[settingsOffset + ${_.manningRoughness}u]) &&
    isNonnegative(settings[settingsOffset + ${_.infiltrationRate}u]);
  control[controlOffset + LAST_STEP] = 0.0;
  control[controlOffset + ELAPSED] = 0.0;
  control[controlOffset + ELAPSED_REMAINDER] = 0.0;
  control[controlOffset + STEPS] = 0.0;
  control[controlOffset + FAILURE] = select(NUMERICAL_FAILURE, 0.0, valid);
  control[controlOffset + TRIAL_STEP] = 0.0;
  control[controlOffset + RUNNING] = 0.0;
  control[controlOffset + REJECTIONS] = 0.0;
  control[controlOffset + STEP_REJECTIONS] = 0.0;
  control[controlOffset + RETRY_LIMIT] = 0.0;
  control[controlOffset + TERMINAL_CFL] = 0.0;
  control[controlOffset + MINIMUM_DURATION_REACHED] = 0.0;
  acceptedSummary[acceptedSummaryOffset] = stored;
  for (var field = 1u; field < SUMMARY_WORDS; field++) {
    acceptedSummary[acceptedSummaryOffset + field] = 0.0;
  }
  if (valid && REQUESTED_STEPS != 0u && ATTEMPT_BUDGET != 0u) {
    control[controlOffset + RUNNING] = 1.0;
    ${e}
  } else {
    ${t}
  }
`}function oe(e,t){return`
  if (control[controlOffset + RUNNING] == 0.0 ||
      control[controlOffset + STEP_REJECTIONS] != 0.0) { return; }
  let estimatedRate = maximumRate[maximumRateOffset];
  var duration = settings[settingsOffset + ${_.timeStep}u];
  ${e?``:`
  if (estimatedRate > 0.0) {
    duration = min(duration, settings[settingsOffset + ${_.courantFactor}u] / estimatedRate);
  }`}
  if (estimatedRate >= INVALID_DEPTH || !isFiniteValue(duration) || duration < MINIMUM_DURATION) {
    control[controlOffset + RUNNING] = 0.0;
    control[controlOffset + MINIMUM_DURATION_REACHED] = select(0.0, 1.0, duration < MINIMUM_DURATION);
    ${t}
    return;
  }
  control[controlOffset + TRIAL_STEP] = duration;
`}var se=`
fn minmod(first: vec3<f32>, second: vec3<f32>) -> vec3<f32> {
  return select(vec3<f32>(0.0), sign(first) * min(abs(first), abs(second)),
    sign(first) == sign(second));
}

fn surfaceIncrement(center: u32, neighbor: u32) -> f32 {
  let centerDepth = loadDepth(center);
  let neighborDepth = loadDepth(neighbor);
  let change = getRunoffDifference(neighborDepth.x, centerDepth.x);
  var surface = addRunoffChange(getBedDifference(center, neighbor), change.x);
  surface = addRunoffChange(surface, change.y);
  surface = addRunoffChange(surface, neighborDepth.y);
  surface = addRunoffChange(surface, -centerDepth.y);
  return surface.x + surface.y;
}

fn dryNeighbor(cell: u32, dryDepth: f32) -> bool {
  if (!isActive(cell)) { return false; }
  return !exceedsDryDepth(loadDepth(cell), dryDepth);
}

fn slope(cell: u32, previous: u32, following: u32, center: vec3<f32>) -> vec3<f32> {
  if (!isActive(previous) || !isActive(following)) { return vec3<f32>(0.0); }
  let before = loadCell(previous);
  let after = loadCell(following);
  let centerVelocity = cellVelocity(center, 0.0);
  // The bed is constant within this cell, so free-surface slopes are also its depth slopes.
  let backward = vec3<f32>(-surfaceIncrement(cell, previous), centerVelocity - cellVelocity(before, 0.0));
  let forward = vec3<f32>(surfaceIncrement(cell, following), cellVelocity(after, 0.0) - centerVelocity);
  return minmod(backward, forward);
}

fn reconstructEdge(depthWords: vec2<f32>, velocity: vec2<f32>, change: vec3<f32>) -> ShallowWaterEdge {
  let depth = addRunoffChange(depthWords, change.x);
  return ShallowWaterEdge(depth, (velocity + change.yz) * (depth.x + depth.y));
}

fn advanceEdge(edge: ShallowWaterEdge, change: vec3<f32>) -> ShallowWaterEdge {
  return ShallowWaterEdge(addRunoffChange(edge.depthWords, change.x), edge.momentum + change.yz);
}

fn isWetEdge(edge: ShallowWaterEdge, dryDepth: f32) -> bool {
  return exceedsDryDepth(edge.depthWords, dryDepth) && finiteVector(edgeConserved(edge));
}

fn writePrediction(cell: u32, side: u32, edge: ShallowWaterEdge) {
  let first = predictedOffset + PREDICTED_WORDS * cell + 4u * side;
  predicted[first] = edge.depthWords.x;
  predicted[first + 1u] = edge.depthWords.y;
  predicted[first + 2u] = edge.momentum.x;
  predicted[first + 3u] = edge.momentum.y;
}
`,ce=`
  // Inactive cell edges are never gathered. Each active cell writes four independent edge states.
  if (!isActive(index)) { return; }
  let dryDepth = getDryDepth();
  let center = loadCell(index);
  let depthWords = loadDepth(index);
  let wetCenter = exceedsDryDepth(depthWords, dryDepth);
  let cellEdge = ShallowWaterEdge(depthWords, select(vec2<f32>(0.0), center.yz, wetCenter));
  var west = cellEdge;
  var east = cellEdge;
  var north = cellEdge;
  var south = cellEdge;
  let faces = getCellFaces(index);
  let westCell = getFaceCells(faces.x).x;
  let eastCell = getFaceCells(faces.y).y;
  let northCell = getFaceCells(faces.z).x;
  let southCell = getFaceCells(faces.w).y;
  if (wetCenter && !dryNeighbor(westCell, dryDepth) && !dryNeighbor(eastCell, dryDepth) &&
      !dryNeighbor(northCell, dryDepth) && !dryNeighbor(southCell, dryDepth)) {
    let columnSlope = slope(index, westCell, eastCell, center);
    let rowSlope = slope(index, northCell, southCell, center);
    // A stationary cell with flat free-surface reconstruction has no Hancock update.
    // Evaluating the flux differences can contract one pressure product into a subtraction.
    let stationary = all(center.yz == vec2f(0.0)) && all(columnSlope == vec3f(0.0)) &&
      all(rowSlope == vec3f(0.0));
    let velocity = cellVelocity(center, 0.0);
    let westEdge = reconstructEdge(depthWords, velocity, -0.5 * columnSlope);
    let eastEdge = reconstructEdge(depthWords, velocity, 0.5 * columnSlope);
    let northEdge = reconstructEdge(depthWords, velocity, -0.5 * rowSlope);
    let southEdge = reconstructEdge(depthWords, velocity, 0.5 * rowSlope);
    if (!stationary && isWetEdge(westEdge, dryDepth) && isWetEdge(eastEdge, dryDepth) &&
        isWetEdge(northEdge, dryDepth) && isWetEdge(southEdge, dryDepth)) {
      let size = getGroundCellSize(index / WIDTH);
      let halfDuration = 0.5 * control[controlOffset + TRIAL_STEP];
      // Unsplit Hancock predictor. The cell's bed is constant at all four local edges.
      let columnDelta = physicalFlux(edgeConserved(eastEdge)) - physicalFlux(edgeConserved(westEdge));
      let rowDelta = physicalFlux(edgeConserved(southEdge).xzy) - physicalFlux(edgeConserved(northEdge).xzy);
      let change = -(halfDuration / size.x) * columnDelta - (halfDuration / size.y) * rowDelta.xzy;
      let predictedWest = advanceEdge(westEdge, change);
      let predictedEast = advanceEdge(eastEdge, change);
      let predictedNorth = advanceEdge(northEdge, change);
      let predictedSouth = advanceEdge(southEdge, change);
      if (isWetEdge(predictedWest, dryDepth) && isWetEdge(predictedEast, dryDepth) &&
          isWetEdge(predictedNorth, dryDepth) && isWetEdge(predictedSouth, dryDepth)) {
        west = predictedWest;
        east = predictedEast;
        north = predictedNorth;
        south = predictedSouth;
      }
    }
  }
  writePrediction(index, 0u, west);
  writePrediction(index, 1u, east);
  writePrediction(index, 2u, north);
  writePrediction(index, 3u, south);
`,le=`
fn readPrediction(cell: u32, side: u32) -> ShallowWaterEdge {
  let first = predictedOffset + PREDICTED_WORDS * cell + 4u * side;
  return ShallowWaterEdge(vec2<f32>(predicted[first], predicted[first + 1u]),
    vec2<f32>(predicted[first + 2u], predicted[first + 3u]));
}

fn cutToSill(depthWords: vec2<f32>, bedRise: vec2<f32>) -> vec2<f32> {
  let reduced = addRunoffChange(addRunoffChange(depthWords, -bedRise.x), -bedRise.y);
  return select(vec2<f32>(0.0), reduced, reduced.x > 0.0 || (reduced.x == 0.0 && reduced.y > 0.0));
}

fn faceState(depthWords: vec2<f32>, wetSide: vec3<f32>) -> vec3<f32> {
  let waterDepth = depthWords.x + depthWords.y;
  return vec3<f32>(waterDepth, select(vec2<f32>(0.0), wetSide.yz, waterDepth > 0.0));
}

fn pressureDifference(first: f32, second: f32) -> f32 {
  if (first == second) { return 0.0; }
  return ((0.5 * GRAVITY) * (first - second)) * (first + second);
}

// Toro's shallow-water HLLC contact. The normal equations have the same intermediate
// mass/normal-momentum flux as HLL. In the intermediate fan the contact upwinds the
// tangential velocity, with the sign of intermediate mass flux (h_star * contact speed).
// States contain depth and velocities in the normal/tangential basis. Applying
// the face cutoff again to a positive cut depth would discard its wet-side velocity.
fn hllc(first: vec3<f32>, second: vec3<f32>) -> vec4<f32> {
  if (first.x == 0.0 && second.x == 0.0) { return vec4<f32>(0.0); }
  let firstVelocity = first.yz;
  let secondVelocity = second.yz;
  let firstWave = waveSpeed(first.x);
  let secondWave = waveSpeed(second.x);
  // Einfeldt/Vila-style outer bounds, including the exact wet-side head and dry-side
  // rarefaction tip for a wet/dry jump.
  var lower = min(firstVelocity.x - firstWave, secondVelocity.x - 2.0 * secondWave + firstWave);
  var upper = max(secondVelocity.x + secondWave, firstVelocity.x + 2.0 * firstWave - secondWave);
  if (first.x == 0.0) {
    lower = secondVelocity.x - 2.0 * secondWave;
    upper = secondVelocity.x + secondWave;
  } else if (second.x == 0.0) {
    lower = firstVelocity.x - firstWave;
    upper = firstVelocity.x + 2.0 * firstWave;
  }
  let signal = max(abs(lower), abs(upper));
  let firstFlux = fluxFromVelocity(first.x, firstVelocity);
  let secondFlux = fluxFromVelocity(second.x, secondVelocity);
  if (lower >= 0.0) { return vec4<f32>(firstFlux, signal); }
  if (upper <= 0.0) { return vec4<f32>(secondFlux, signal); }
  var normal = firstFlux.xy;
  if (first.x != second.x || firstVelocity.x != secondVelocity.x) {
    let firstWeight = upper / (upper - lower);
    let secondWeight = -lower / (upper - lower);
    let firstMomentum = first.x * firstVelocity.x;
    let secondMomentum = second.x * secondVelocity.x;
    normal = firstWeight * firstFlux.xy + secondWeight * secondFlux.xy +
      (lower * firstWeight) * vec2<f32>(second.x - first.x, secondMomentum - firstMomentum);
  }
  let tangent = normal.x * select(secondVelocity.y, firstVelocity.y, normal.x >= 0.0);
  return vec4<f32>(normal, tangent, signal);
}
`;function ue(e){return`
  let base = trialFacesOffset + FACE_WORDS * index;
  let cells = getFaceCells(index);
  let firstActive = isActive(cells.x);
  let secondActive = isActive(cells.y);
  for (var word = 0u; word < FACE_WORDS; word++) { trialFaces[base + word] = 0.0; }
  if (!firstActive && !secondActive) { return; }
  let columnFace = index < COLUMN_FACE_COUNT;
  let dryDepth = getDryDepth();
  let firstSide = select(3u, 1u, columnFace);
  let secondSide = select(2u, 0u, columnFace);
  let empty = ShallowWaterEdge(vec2<f32>(0.0), vec2<f32>(0.0));
  var first = empty;
  var second = empty;
  var firstMean = 0.0;
  var secondMean = 0.0;
  if (firstActive) {
    first = readPrediction(cells.x, firstSide);
    firstMean = loadCell(cells.x).x;
  }
  if (secondActive) {
    second = readPrediction(cells.y, secondSide);
    secondMean = loadCell(cells.y).x;
  }
  var firstCut = first.depthWords;
  var secondCut = second.depthWords;
  if (firstActive && secondActive) {
    let rise = getBedDifference(cells.x, cells.y);
    if (!isFiniteValue(rise.x) || !isFiniteValue(rise.y)) {
      trialFaces[base + 4u] = getQuietNaN();
      return;
    }
    if (rise.x > 0.0 || (rise.x == 0.0 && rise.y > 0.0)) {
      firstCut = cutToSill(first.depthWords, rise);
    } else {
      secondCut = cutToSill(second.depthWords, -rise);
    }
  }
  let firstVelocity = cellVelocity(edgeConserved(first), 0.0);
  let secondVelocity = cellVelocity(edgeConserved(second), 0.0);
  let firstUncut = normalOrder(vec3<f32>(edgeDepth(first), firstVelocity), columnFace);
  let secondUncut = normalOrder(vec3<f32>(edgeDepth(second), secondVelocity), columnFace);
  let wall = !(firstActive && secondActive) && (!${e} || (cells.x != NO_CELL && cells.y != NO_CELL));
  let conducts = !wall && (exceedsDryDepth(firstCut, dryDepth) || exceedsDryDepth(secondCut, dryDepth));
  var flux = vec4<f32>(0.0);
  var firstPressureAnomaly = 0.0;
  var secondPressureAnomaly = 0.0;
  if (conducts) {
    let firstState = faceState(firstCut, firstUncut);
    let secondState = faceState(secondCut, secondUncut);
    flux = hllc(firstState, secondState);
    // Equal cut depths at rest have the same hydrostatic pressure on both sides.
    if (firstState.x != secondState.x || firstState.y != 0.0 || secondState.y != 0.0) {
      firstPressureAnomaly = flux.y - pressure(firstState.x);
      secondPressureAnomaly = flux.y - pressure(secondState.x);
    }
  } else {
    // A closed or cutoff face has no exchange. Each side feels its own reflected pressure.
    let reflection = vec3<f32>(1.0, -1.0, 1.0);
    let firstWall = hllc(firstUncut, firstUncut * reflection);
    let secondWall = hllc(secondUncut * reflection, secondUncut);
    flux.w = max(firstWall.w, secondWall.w);
    if (firstUncut.y != 0.0 || !isFiniteValue(firstWall.y)) {
      firstPressureAnomaly = firstWall.y - pressure(firstUncut.x);
    }
    if (secondUncut.y != 0.0 || !isFiniteValue(secondWall.y)) {
      secondPressureAnomaly = secondWall.y - pressure(secondUncut.x);
    }
  }
  let faceWidth = getFaceGeometry(index, cells).x;
  let permitted = conducts && (cells.x != NO_CELL || flux.x <= 0.0) &&
    (cells.y != NO_CELL || flux.x >= 0.0);
  // Audusse hydrostatic pressure correction, in anomaly form relative to each cell
  // mean. Constant pressure has zero gradient, even where row face lengths differ.
  let firstNormal = firstPressureAnomaly + pressureDifference(firstUncut.x, firstMean);
  let secondNormal = secondPressureAnomaly + pressureDifference(secondUncut.x, secondMean);
  let water = select(0.0, flux.x * faceWidth, permitted);
  let tangent = select(0.0, flux.z * faceWidth, permitted);
  let writtenFirst = select(0.0, firstNormal * faceWidth, firstActive);
  let writtenSecond = select(0.0, secondNormal * faceWidth, secondActive);
  let speedMeasure = flux.w * faceWidth;
  let usable = finiteFaces(flux) && finiteFaces(vec4<f32>(water, tangent, writtenFirst, writtenSecond)) &&
    isNonnegative(faceWidth) && isNonnegative(speedMeasure);
  trialFaces[base] = water;
  trialFaces[base + 1u] = writtenFirst;
  trialFaces[base + 2u] = writtenSecond;
  trialFaces[base + 3u] = tangent;
  trialFaces[base + 4u] = select(getQuietNaN(), speedMeasure, usable);
`}var de=`
fn loadFaceComponent(faces: vec4<u32>, field: u32) -> vec4<f32> {
  let words = vec4<u32>(trialFacesOffset + field) + FACE_WORDS * faces;
  return vec4<f32>(trialFaces[words.x], trialFaces[words.y], trialFaces[words.z], trialFaces[words.w]);
}
`,fe=`
  let next = tentativeOffset + TRIAL_WORDS * index;
  for (var word = 0u; word < TRIAL_WORDS; word++) { tentative[next + word] = 0.0; }
  if (!isActive(index)) { return; }
  let duration = control[controlOffset + TRIAL_STEP];
  let cell = loadCell(index);
  let depthWords = loadDepth(index);
  let row = index / WIDTH;
  let column = index % WIDTH;
  let size = getGroundCellSize(row);
  let area = size.x * size.y;
  let faces = getCellFaces(index);
  let signals = loadFaceComponent(faces, 4u);
  let faceRate = (max(signals.x, signals.y) + max(signals.z, signals.w)) / area;
  let rate = max(faceRate, cellRate(cell, size));
  let discharge = loadFaceComponent(faces, 0u);
  let moved = duration * discharge * vec4<f32>(-1.0, 1.0, -1.0, 1.0);
  let movedDepth = moved / area;
  let transport = addRunoffFaceChanges(depthWords, -movedDepth);
  let transportDepth = transport.x + transport.y;
  let maxMovedDepth = max(max(abs(movedDepth.x), abs(movedDepth.y)), max(abs(movedDepth.z), abs(movedDepth.w)));
  let roundoff = 9.5367431640625e-7 * max(cell.x, maxMovedDepth);
  let transportUsable = isFiniteValue(transportDepth) && transportDepth >= -roundoff;
  let nonnegativeTransport = select(vec2<f32>(0.0), transport, transportDepth >= 0.0);

  // The mass flux has one owner per face. The normal momentum contribution is side-specific
  // because its pressure correction is the cell's discrete bed source.
  let firstNormal = loadFaceComponent(faces, 1u);
  let secondNormal = loadFaceComponent(faces, 2u);
  let tangent = loadFaceComponent(faces, 3u);
  let columnFlux = (firstNormal.y - secondNormal.x) + (tangent.w - tangent.z);
  let rowFlux = (tangent.y - tangent.x) + (firstNormal.w - secondNormal.z);
  let initialMomentum = select(vec2<f32>(0.0), cell.yz, cell.x > getDryDepth());
  var momentumAfter = initialMomentum - (duration / area) * vec2<f32>(columnFlux, rowFlux);
  let momentumUsable = isFiniteValue(momentumAfter.x) && isFiniteValue(momentumAfter.y);

  let forcingBase = forcingOffset + 3u * index;
  let rain = duration * forcing[forcingBase];
  let supplied = addRunoffChange(nonnegativeTransport, rain);
  let capacity = duration * forcing[forcingBase + 2u];
  let absorbsSupply = capacity > supplied.x || (capacity == supplied.x && supplied.y <= 0.0);
  let infiltration = select(vec2<f32>(capacity, 0.0), supplied, absorbsSupply);
  var updated = addRunoffChange(supplied, -infiltration.x);
  updated = addRunoffChange(updated, -infiltration.y);
  let updatedDepth = updated.x + updated.y;
  if (updatedDepth <= getDryDepth()) {
    momentumAfter = vec2<f32>(0.0);
  } else {
    if (infiltration.x != 0.0 || infiltration.y != 0.0) {
      momentumAfter *= min(1.0, updatedDepth / (supplied.x + supplied.y));
    }
    let roughness = forcing[forcingBase + 1u];
    if (roughness > 0.0 && any(momentumAfter != vec2<f32>(0.0))) {
      let speed = speedMagnitude(momentumAfter / updatedDepth);
      let drag = (GRAVITY * duration * roughness * roughness * speed) / pow(updatedDepth, 4.0 / 3.0);
      // A nonfinite drag is a refused trial rather than a silently zeroed velocity.
      if (!isNonnegative(drag)) {
        tentative[next + 9u] = NUMERICAL_FAILURE;
        return;
      }
      momentumAfter /= 1.0 + drag;
    }
  }

  let outerVolumes = max(vec4<f32>(0.0), vec4<f32>(
    select(0.0, moved.x, column == 0u), select(0.0, moved.y, column + 1u == WIDTH),
    select(0.0, moved.z, row == 0u), select(0.0, moved.w, row + 1u == HEIGHT)
  ));
  let outflow = addRunoffFaceChanges(vec2<f32>(0.0), outerVolumes);
  var storageChange = addRunoffChange(updated, -depthWords.x);
  storageChange = addRunoffChange(storageChange, -depthWords.y);
  var residual = addRunoffChange(storageChange * area, -rain * area);
  residual = addRunoffChange(residual, infiltration.x * area);
  residual = addRunoffChange(residual, infiltration.y * area);
  residual = addRunoffFaceChanges(residual, moved);
  let oldHistory = accepted[acceptedOffset + CELL_WORDS * index + 4u];
  tentative[next] = updated.x;
  tentative[next + 1u] = updated.y;
  tentative[next + 2u] = momentumAfter.x;
  tentative[next + 3u] = momentumAfter.y;
  tentative[next + 4u] = max(oldHistory, max(cell.x, updatedDepth));
  tentative[next + 5u] = rain * area;
  tentative[next + 6u] = getStorageVolume(infiltration, area);
  tentative[next + 7u] = outflow.x + outflow.y;
  tentative[next + 8u] = residual.x + residual.y;

  let updatedState = vec3<f32>(updatedDepth, momentumAfter);
  let updatedRate = cellRate(updatedState, size);
  let usable = transportUsable && momentumUsable && finiteFaces(signals) && finiteFaces(moved) &&
    isNonnegative(rate) && isNonnegative(updated.x) && isNonnegative(updatedDepth) &&
    isNonnegative(rain) && isNonnegative(capacity) &&
    isNonnegative(getStorageVolume(updated, area)) &&
    isNonnegative(updatedRate) && updatedRate < INVALID_DEPTH &&
    isNonnegative(speedMagnitude(cellVelocity(updatedState, getDryDepth())));
  let unsafeCfl = rate > 0.0 && duration > settings[settingsOffset + ${_.courantFactor}u] / rate;
  tentative[next + 9u] = select(NUMERICAL_FAILURE, select(0.0, CFL_FAILURE, unsafeCfl), usable);
`,pe=`
  let next = tentativeOffset + TRIAL_WORDS * index;
  let account = LEDGER_WORDS * index;
  var usable = true;
  for (var field = 0u; field < 4u; field++) {
    let word = account + 2u * field;
    let previous = vec2<f32>(ledger[ledgerOffset + word], ledger[ledgerOffset + word + 1u]);
    let total = addRunoffChange(previous, tentative[next + 5u + field]);
    nextLedger[nextLedgerOffset + word] = total.x;
    nextLedger[nextLedgerOffset + word + 1u] = total.y;
    usable = usable && isFiniteValue(total.x) && isFiniteValue(total.y) && (field == 3u || total.x >= 0.0);
  }
  if (!usable) { tentative[next + 9u] = NUMERICAL_FAILURE; }
`;function me(e,t,n,r){return`
  ${r}
  if (control[controlOffset + RUNNING] == 0.0) { return; }
  let duration = control[controlOffset + TRIAL_STEP];
  let elapsed = addRunoffChange(
    vec2<f32>(control[controlOffset + ELAPSED], control[controlOffset + ELAPSED_REMAINDER]), duration
  );
  var refusal = maximumCode[maximumCodeOffset];
  if (!isNonnegative(elapsed.x + elapsed.y)) { refusal = NUMERICAL_FAILURE; }
  for (var field = 0u; field < SUMMARY_WORDS; field++) {
    let value = summary[summaryOffset + field];
    if (!isFiniteValue(value) || (field != SUMMARY_WORDS - 1u && value < 0.0)) {
      refusal = NUMERICAL_FAILURE;
    }
  }
  if (refusal == 0.0) {
    control[controlOffset + LAST_STEP] = duration;
    control[controlOffset + ELAPSED] = elapsed.x;
    control[controlOffset + ELAPSED_REMAINDER] = elapsed.y;
    control[controlOffset + STEPS] += 1.0;
    control[controlOffset + STEP_REJECTIONS] = 0.0;
    for (var field = 0u; field < SUMMARY_WORDS; field++) {
      acceptedSummary[acceptedSummaryOffset + field] = summary[summaryOffset + field];
    }
    ${n}
    if (control[controlOffset + STEPS] == f32(REQUESTED_STEPS)) {
      control[controlOffset + RUNNING] = 0.0;
      ${t}
    }
    return;
  }

  control[controlOffset + REJECTIONS] += 1.0;
  let rejectedHere = control[controlOffset + STEP_REJECTIONS] + 1.0;
  control[controlOffset + STEP_REJECTIONS] = rejectedHere;
  let attempts = control[controlOffset + STEPS] + control[controlOffset + REJECTIONS];
  let retryLimit = ${e?`false`:`rejectedHere > f32(MAXIMUM_RETRIES)`};
  let budgetReached = attempts >= f32(ATTEMPT_BUDGET);
  let durationLimit = !${e} && !retryLimit && !budgetReached && duration < 2.0 * MINIMUM_DURATION;
  if (${e} || retryLimit || budgetReached || durationLimit) {
    control[controlOffset + RUNNING] = 0.0;
    control[controlOffset + RETRY_LIMIT] = select(0.0, 1.0, retryLimit);
    control[controlOffset + TERMINAL_CFL] = select(0.0, 1.0, refusal == CFL_FAILURE);
    control[controlOffset + MINIMUM_DURATION_REACHED] = select(0.0, 1.0, durationLimit);
    ${t}
  } else {
    control[controlOffset + TRIAL_STEP] = 0.5 * duration;
  }
`}var he=`
  let next = tentativeOffset + TRIAL_WORDS * index;
  let current = acceptedOffset + CELL_WORDS * index;
  for (var word = 0u; word < CELL_WORDS; word++) {
    accepted[current + word] = tentative[next + word];
  }
  let account = LEDGER_WORDS * index;
  for (var word = 0u; word < LEDGER_WORDS; word++) {
    ledger[ledgerOffset + account + word] = nextLedger[nextLedgerOffset + account + word];
  }
`,U=8,W=256,G=3*W*Uint32Array.BYTES_PER_ELEMENT;function K(e,t,n,r){let{limits:i}=e.device;k(t,i.maxComputeWorkgroupSizeX>=W&&i.maxComputeInvocationsPerWorkgroup>=W,`device workgroup limits must support ${W} invocations for GPUReduction`),k(t,i.maxComputeWorkgroupStorageSize>=G,`device maxComputeWorkgroupStorageSize must be at least ${G} bytes`),k(t,i.maxStorageBuffersPerShaderStage>=8,`device maxStorageBuffersPerShaderStage must be at least 8`),k(t,i.maxComputeWorkgroupSizeY>=U&&Math.ceil(n.width/U)<=i.maxComputeWorkgroupsPerDimension&&Math.ceil(n.height/U)<=i.maxComputeWorkgroupsPerDimension,`grid extent and device limits must fit the 8-by-8 raster converter dispatch`),k(t,!r.some(e=>e.storage.kind===`texture`)||i.maxSampledTexturesPerShaderStage>=1,`device maxSampledTexturesPerShaderStage must be at least 1 for texture-backed bands`)}function q(e,t,n,r,i){let{grid:a,state:o,output:s}=n,{status:l}=s,u=l.massBalance,d=P,f=[],p=(n,r)=>c(e,`${t}-${n}`,`float32`,r),h=A,g=(e,t)=>h(e,t,`read_write`),v=(n,r)=>{f.push(M(e,{id:`${t}-${n}`,operation:d,...r}))},ee=(n,r)=>{let i=m(e,`${t}-${n}`,r,a,!0);return f.push(...i.nodes),[h(`sourceValues`,i.band.storage.values),h(`sourceValidity`,i.band.validity)]},O=h(`settings`,n.parameters),N=p(`bed`,r),F=p(`forcing`,3*r),I=p(`accepted-cells`,5*r),L=p(`accepted-ledger`,8*r),z=p(`accepted-summary`,5),B=p(`cell-terms`,r),U=p(`maximum-rate`,1),W=p(`control`,12),G=E(r),K=j(e,{id:`${t}-trial-dispatch`,operation:d,shapes:[[r],[i],...G]}),q=K.getGate(0),J=K.getGate(1),Y=(n,r,i,a=!1)=>{let o=new D({id:`${t}-${n}`,input:B,output:r,operation:i}).getCommandNodes(e);if(!a)f.push(...o);else{k(t,o.length===G.length,`GPUReduction must match the documented 256-row hierarchy and finalizer`);for(let[e,n]of o.entries()){k(t,n.type===`compute`,`GPUReduction round nodes must be compute nodes`);let r=K.getGate(e+2);f.push({...n,condition:r.condition,resources:[...n.resources??[],...r.extraResources]})}}},ge=x(a.width,a.height),X=C+te,_e=X+ge+T(n.cellSizeMode??`uniform`),Z=_e+y(!1)+re,ve=b+S(void 0),Q=X+V,ye=Q+H,be=n.stepCount>0?n.maximumIterations:0,$={REQUESTED_STEPS:n.stepCount,ATTEMPT_BUDGET:be},xe=n.timeStepping===`fixed`;v(`initialize-terrain`,{invocationCount:r,bindings:[...ee(`dem`,{...n.elevation,offset:0}),O,g(`terrain`,N),g(`forcing`,F),g(`ledger`,L)],declarations:X,body:`
  let bed = sourceValues[sourceValuesOffset + index];
  terrain[terrainOffset + index] = select(getQuietNaN(), bed,
    sourceValidity[sourceValidityOffset + index] != 0u && isFiniteValue(bed));
  let rates = forcingOffset + 3u * index;
  forcing[rates] = settings[settingsOffset + ${_.rainfallRate}u];
  forcing[rates + 1u] = settings[settingsOffset + ${_.manningRoughness}u];
  forcing[rates + 2u] = settings[settingsOffset + ${_.infiltrationRate}u];
  let account = ledgerOffset + LEDGER_WORDS * index;
  for (var word = 0u; word < LEDGER_WORDS; word++) { ledger[account + word] = 0.0; }`});for(let[e,t,i]of[[0,`rainfall`,n.rainfall],[1,`roughness`,n.roughness],[2,`infiltration`,n.infiltration]])i&&v(`apply-${t}`,{invocationCount:r,bindings:[...ee(t,i),g(`forcing`,F)],declarations:C,body:`
  let value = sourceValues[sourceValuesOffset + index];
  if (sourceValidity[sourceValidityOffset + index] != 0u && isNonnegative(value)) {
    forcing[forcingOffset + 3u * index + ${e}u] = value;
  }`});v(`load-accepted-cells`,{invocationCount:r,bindings:[h(`depth`,o.depth),h(`depthRemainder`,o.depthRemainder),h(`momentum`,o.momentum),h(`maximumDepth`,o.maximumDepth),g(`accepted`,I)],declarations:X,body:`
  let base = acceptedOffset + CELL_WORDS * index;
  accepted[base] = depth[depthOffset + index];
  accepted[base + 1u] = depthRemainder[depthRemainderOffset + index];
  accepted[base + 2u] = momentum[momentumOffset + 2u * index];
  accepted[base + 3u] = momentum[momentumOffset + 2u * index + 1u];
  accepted[base + 4u] = maximumDepth[maximumDepthOffset + index];`});let Se=(e,t)=>{v(`measure-${e}`,{invocationCount:r,bindings:[h(`accepted`,I),h(`terrain`,N),O,g(`terms`,B)],declarations:Z,body:`${n.cellSizeMode===`geographic`?`
  if (!(abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0)) {
    terms[termsOffset + index] = INVALID_DEPTH;
    return;
  }`:``}${ie}`,...t?q:{}}),Y(`maximum-${e}`,U,`max`,t)};if(Se(`initial-rate`,!1),v(`measure-initial-storage`,{invocationCount:r,bindings:[h(`accepted`,I),h(`terrain`,N),O,g(`terms`,B)],declarations:Z,body:`
  terms[termsOffset + index] = 0.0;
  if (isActive(index)) {
    let size = getGroundCellSize(index / WIDTH);
    let volume = getStorageVolume(loadDepth(index), size.x * size.y);
    if (hasUsableGeometry(size) && isNonnegative(volume)) { terms[termsOffset + index] = volume; }
  }`}),Y(`sum-initial-storage`,u.initialStorage,`sum`),v(`initialize-control`,{invocationCount:1,bindings:[O,h(`maximumRate`,U),h(`initialStorage`,u.initialStorage),g(`control`,W),g(`acceptedSummary`,z),K.binding],declarations:ye,constants:$,body:ae(K.armWGSL,K.disarmWGSL)}),be>0){let a=j(e,{id:`${t}-commit-dispatch`,operation:d,shapes:[[r],[i]]}),s=p(`predicted`,16*r),c=p(`trial-faces`,5*i),l=p(`tentative-cells`,10*r),u=p(`tentative-ledger`,8*r),f=p(`trial-summary`,5),m=p(`maximum-refusal-code`,1),_=Array.from({length:5},(t,n)=>e.createDataView(f.buffer,{format:`float32`,byteOffset:f.byteOffset+n*Float32Array.BYTES_PER_ELEMENT,length:1}));for(let e=0;e<be;e++){let t=`attempt-${e}`;Se(`${t}-rate`,!0),v(`${t}-select-duration`,{invocationCount:1,bindings:[O,h(`maximumRate`,U),g(`control`,W),K.binding],declarations:Q,body:oe(xe,K.disarmWGSL)}),v(`${t}-predict`,{invocationCount:r,bindings:[O,h(`terrain`,N),h(`control`,W),h(`accepted`,I),g(`predicted`,s)],declarations:Z+ve+ne+se,body:ce,...q}),v(`${t}-solve-faces`,{invocationCount:i,bindings:[O,h(`terrain`,N),h(`accepted`,I),h(`predicted`,s),g(`trialFaces`,c)],declarations:Z+ve+ne+le,body:ue(n.boundary===`open`),...J}),v(`${t}-project-cells`,{invocationCount:r,bindings:[O,h(`terrain`,N),h(`control`,W),h(`accepted`,I),h(`trialFaces`,c),h(`forcing`,F),g(`tentative`,l)],declarations:Z+b+w+de,body:fe,...q}),v(`${t}-project-ledger`,{invocationCount:r,bindings:[g(`tentative`,l),h(`ledger`,L),g(`nextLedger`,u)],declarations:X+b,body:pe,...q}),v(`${t}-measure-refusal`,{invocationCount:r,bindings:[h(`tentative`,l),g(`terms`,B)],declarations:X,body:`terms[termsOffset + index] = tentative[tentativeOffset + TRIAL_WORDS * index + 9u];`,...q}),Y(`${t}-maximum-refusal`,m,`max`,!0),v(`${t}-measure-storage`,{invocationCount:r,bindings:[O,h(`tentative`,l),g(`terms`,B)],declarations:_e,body:`
  let next = tentativeOffset + TRIAL_WORDS * index;
  terms[termsOffset + index] = getStorageVolume(
    vec2<f32>(tentative[next], tentative[next + 1u]), getCellArea(index));`,...q}),Y(`${t}-sum-storage`,_[0],`sum`,!0);for(let[e,n]of R.entries())v(`${t}-measure-${n}`,{invocationCount:r,bindings:[h(`nextLedger`,u),g(`terms`,B)],declarations:X,body:`
  let word = nextLedgerOffset + LEDGER_WORDS * index + ${2*e}u;
  terms[termsOffset + index] = nextLedger[word] + nextLedger[word + 1u];`,...q}),Y(`${t}-sum-${n}`,_[e+1],`sum`,!0);v(`${t}-decide`,{invocationCount:1,bindings:[h(`maximumCode`,m),h(`summary`,f),g(`acceptedSummary`,z),g(`control`,W),K.binding,{...a.binding,name:`commitDispatch`}],declarations:ye+b+`
override MAXIMUM_RETRIES: u32 = 0u;`,constants:xe?$:{...$,MAXIMUM_RETRIES:n.maximumRetries},body:me(xe,K.disarmWGSL,a.armWGSL.replaceAll(`dispatch`,`commitDispatch`),a.disarmWGSL.replaceAll(`dispatch`,`commitDispatch`))}),v(`${t}-commit-cells`,{invocationCount:r,bindings:[h(`tentative`,l),g(`accepted`,I),h(`nextLedger`,u),g(`ledger`,L)],declarations:X,body:he,...a.getGate(0)}),v(`${t}-commit-faces`,{invocationCount:i,bindings:[h(`trialFaces`,c),g(`discharge`,o.faceDischarge)],declarations:X,body:`discharge[dischargeOffset + index] = trialFaces[trialFacesOffset + FACE_WORDS * index];`,...a.getGate(1)})}}v(`publish-cells`,{invocationCount:r,bindings:[h(`control`,W),h(`accepted`,I),g(`depth`,o.depth),g(`depthRemainder`,o.depthRemainder),g(`momentum`,o.momentum),g(`maximumDepth`,o.maximumDepth)],declarations:X,body:`
  if (control[controlOffset + STEPS] == 0.0) { return; }
  let base = acceptedOffset + CELL_WORDS * index;
  depth[depthOffset + index] = accepted[base];
  depthRemainder[depthRemainderOffset + index] = accepted[base + 1u];
  momentum[momentumOffset + 2u * index] = accepted[base + 2u];
  momentum[momentumOffset + 2u * index + 1u] = accepted[base + 3u];
  maximumDepth[maximumDepthOffset + index] = accepted[base + 4u];`}),v(`publish-cell-velocity`,{invocationCount:r,bindings:[O,h(`terrain`,N),h(`accepted`,I),g(`velocity`,s.velocityMagnitude),g(`cellValidity`,s.validity)],declarations:Z,body:`
  cellValidity[cellValidityOffset + index] = 0u;
  velocity[velocityOffset + index] = 0.0;
  if (!isActive(index) || !isNonnegative(getDryDepth())) { return; }
  let size = getGroundCellSize(index / WIDTH);
  let cell = loadCell(index);
  if (!hasUsableGeometry(size) || !isUsableCell(index, cell, size)) { return; }
  cellValidity[cellValidityOffset + index] = 1u;
  velocity[velocityOffset + index] = speedMagnitude(cellVelocity(cell, getDryDepth()));`});let Ce=p(`retained-face-terms`,i),we=p(`invalid-retained-faces`,1);return v(`measure-retained-faces`,{invocationCount:i,bindings:[h(`control`,W),h(`discharge`,o.faceDischarge),g(`faceTerms`,Ce)],declarations:C,body:`
  var invalid = 0.0;
  if (control[controlOffset + STEPS] == 0.0 && !isFiniteValue(discharge[dischargeOffset + index])) {
    invalid = 1.0;
  }
  faceTerms[faceTermsOffset + index] = invalid;`}),f.push(...new D({id:`${t}-maximum-retained-face-validity`,input:Ce,output:we,operation:`max`}).getCommandNodes(e)),v(`publish-status`,{invocationCount:1,bindings:[h(`control`,W),g(`complete`,l.complete),g(`converged`,l.converged),g(`validity`,l.validity),g(`approximation`,l.approximation),g(`cflExceeded`,l.cflExceeded),g(`iterationLimitReached`,l.iterationLimitReached),h(`invalidRetainedFaces`,we)],declarations:ye,constants:$,body:`
  let validControls = control[controlOffset + FAILURE] == 0.0;
  let usable = validControls && invalidRetainedFaces[invalidRetainedFacesOffset] == 0.0;
  let acceptedCount = control[controlOffset + STEPS];
  let finished = usable && acceptedCount == f32(REQUESTED_STEPS);
  let attempts = acceptedCount + control[controlOffset + REJECTIONS];
  complete[completeOffset] = select(0u, 1u, finished);
  converged[convergedOffset] = complete[completeOffset];
  validity[validityOffset] = select(0u, 1u, usable);
  approximation[approximationOffset] = 1u;
  cflExceeded[cflExceededOffset] = u32(control[controlOffset + TERMINAL_CFL]);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u,
    validControls && acceptedCount < f32(REQUESTED_STEPS) && attempts >= f32(ATTEMPT_BUDGET));`}),v(`publish-time`,{invocationCount:1,bindings:[h(`control`,W),g(`iterationCount`,l.iterationCount),g(`rejectionCount`,l.rejectionCount),g(`elapsed`,l.simulatedTime),g(`lastStep`,l.lastTimeStep),g(`retryLimitReached`,l.retryLimitReached),g(`minimumDurationReached`,l.minimumDurationReached)],declarations:Q,body:`
  iterationCount[iterationCountOffset] = u32(control[controlOffset + STEPS]);
  rejectionCount[rejectionCountOffset] = u32(control[controlOffset + REJECTIONS]);
  elapsed[elapsedOffset] = control[controlOffset + ELAPSED] + control[controlOffset + ELAPSED_REMAINDER];
  lastStep[lastStepOffset] = control[controlOffset + LAST_STEP];
  retryLimitReached[retryLimitReachedOffset] = u32(control[controlOffset + RETRY_LIMIT]);
  minimumDurationReached[minimumDurationReachedOffset] = u32(control[controlOffset + MINIMUM_DURATION_REACHED]);`}),v(`publish-mass`,{invocationCount:1,bindings:[h(`acceptedSummary`,z),g(`stored`,u.stored),...R.map(e=>g(e,u[e]))],body:`
  stored[storedOffset] = acceptedSummary[acceptedSummaryOffset];
  ${R.map((e,t)=>`${e}[${e}Offset] = acceptedSummary[acceptedSummaryOffset + ${t+1}u];`).join(`
  `)}`}),f}function J(e,t,n){k(e,typeof n==`object`&&!!n,`${t} must supply a raster band`);let r=l(n,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),i=r.storage;k(e,typeof i==`object`&&!!i,`${t}.storage must be a buffer or texture`);let a=i.kind;k(e,a===`buffer`||a===`texture`,`${t}.storage must be a buffer or texture`);let o=a===`buffer`?{kind:`buffer`,...l(i,[`values`])}:{kind:`texture`,...l(i,[`view`,`channel`])};return k(e,o.kind===`buffer`?o.values!=null:o.view!=null,o.kind===`buffer`?`${t}.storage.values must be a view`:`${t}.storage.view must be a texture view`),f({...r,storage:o})}var Y=class{id;estimatedCommandNodeCount;props;cellCount;faceCount;constructor(t){let c=l(t,[`id`,`grid`,`cellSizeMode`,`elevation`,`rainfall`,`roughness`,`infiltration`,`parameters`,`state`,`timeStepping`,`boundary`,`stepCount`,`maximumIterations`,`maximumRetries`,`output`]),f=c.id??`terrain-shallow-water-runoff`;this.id=f,k(f,c.grid!==null&&typeof c.grid==`object`,`grid must supply raster metadata`);let p=l(c.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);k(f,Array.isArray(p.affine)&&p.affine.length===6,`grid.affine must contain six finite values`);let m=O(p),g=c.cellSizeMode??`uniform`,_=c.boundary??`closed`,y=c.timeStepping??`adaptive`;k(f,_===`closed`||_===`open`,`boundary must be closed or open`),k(f,y===`fixed`||y===`adaptive`,`timeStepping must be fixed or adaptive`),this.cellCount=v(f,m,g),this.faceCount=ee(m.width,m.height),i(f,`stepCount`,c.stepCount,0,256);let b=y===`fixed`?0:I,x=c.maximumRetries??b,S=c.maximumIterations??(c.stepCount===0?0:c.stepCount+x);i(f,`maximumRetries`,x,0,b),i(f,`maximumIterations`,S,0,F);let C=J(f,`elevation`,c.elevation),w=c.rainfall===void 0?void 0:J(f,`rainfall`,c.rainfall),T=c.roughness===void 0?void 0:J(f,`roughness`,c.roughness),D=c.infiltration===void 0?void 0:J(f,`infiltration`,c.infiltration);k(f,c.state!=null,`state must supply depth, depthRemainder, momentum, faceDischarge and maximumDepth`);let A=l(c.state,[`depth`,`depthRemainder`,`momentum`,`faceDischarge`,`maximumDepth`]);k(f,c.output!=null,`output must supply velocityMagnitude, validity and status`);let j=l(c.output,[`velocityMagnitude`,`validity`,`status`]);k(f,j.status!==null&&typeof j.status==`object`,`output.status must supply the shallow-water status fields`);let M=u(f,j.status,B);k(f,M.massBalance!==null&&typeof M.massBalance==`object`,`output.status.massBalance must supply the volume fields`);let N=u(f,M.massBalance,L,`output.status.massBalance`),P={...M,massBalance:N},R={...j,status:P};r(f,`parameters`,c.parameters,10),a(c.parameters,[`float32`],`${f} parameters`,f);let V=new Map([[n(c.parameters),`parameters`]]);for(let[t,i]of Object.entries({elevation:C,rainfall:w,roughness:T,infiltration:D}))if(i){if(h(i,m,`${f} ${t}`),i.scale!==void 0&&s(f,`${t}.scale`,i.scale),i.offset!==void 0&&s(f,`${t}.offset`,i.offset),i.storage.kind===`buffer`){let e=i.storage.values;r(f,`${t}.storage.values`,e,this.cellCount),a(e,[i.format],`${f} ${t}.storage.values`,f),V.set(n(e),`${t}.storage.values`)}i.validity&&(r(f,`${t}.validity`,i.validity,this.cellCount),a(i.validity,[`uint32`],`${f} ${t}.validity`,f),V.set(n(i.validity),`${t}.validity`)),i.storage.kind===`buffer`?new e({id:`${f} ${t}`,metadata:m,bands:[i]}):d(`${f} ${t}`,i,m)}for(let[e,t,i,o]of[[`state.depth`,A.depth,`float32`,this.cellCount],[`state.depthRemainder`,A.depthRemainder,`float32`,this.cellCount],[`state.maximumDepth`,A.maximumDepth,`float32`,this.cellCount],[`state.momentum`,A.momentum,`float32x2`,this.cellCount],[`state.faceDischarge`,A.faceDischarge,`float32`,this.faceCount],[`output.velocityMagnitude`,R.velocityMagnitude,`float32`,this.cellCount],[`output.validity`,R.validity,`uint32`,this.cellCount],...z.map(e=>[`output.status.${e}`,P[e],`uint32`,1]),[`output.status.simulatedTime`,P.simulatedTime,`float32`,1],[`output.status.lastTimeStep`,P.lastTimeStep,`float32`,1],...L.map(e=>[`output.status.massBalance.${e}`,N[e],`float32`,1])]){r(f,e,t,o),a(t,[i],`${f} ${e}`,f),e.startsWith(`state.`)&&k(f,!t.buffer.transient,`${e} must use a persistent graph buffer`);let s=V.get(n(t));k(f,s===void 0,`${e} must use a distinct physical buffer; conflicts with ${s}`),V.set(n(t),e)}this.props={...c,grid:m,cellSizeMode:g,boundary:_,timeStepping:y,elevation:C,rainfall:w,roughness:T,infiltration:D,state:A,output:R,maximumIterations:S,maximumRetries:x};let H=E(this.cellCount).length,te=E(this.faceCount).length,ne=[w,T,D].filter(Boolean).length,re=c.stepCount>0?S:0;this.estimatedCommandNodeCount=12+te+2*ne+2*H+re*(15+7*H),o(f,this.estimatedCommandNodeCount)}getCommandNodes(e){let{props:n,id:r,cellCount:i,faceCount:a}=this,o=n.stepCount>0&&n.maximumIterations>0,s=E(i).length;g(e,r,n,{"accepted cell ledger":32*i,"predicted cell edges":o?64*i:0,"tentative faces":o?20*a:0,"retained face validity":4*a,"rollback control":4*Math.max(12,3*(2+s))});let c=[n.elevation,n.rainfall,n.roughness,n.infiltration].filter(e=>!!e);for(let t of c)p(r,e,t,[]);return t(r,e,[n.parameters,...Object.values(n.state),n.output.velocityMagnitude,n.output.validity,...Object.values(n.output.status.massBalance),...z.map(e=>n.output.status[e]),n.output.status.simulatedTime,n.output.status.lastTimeStep]),K(e,r,n.grid,c),q(e,r,n,i,a)}};export{Y as t};