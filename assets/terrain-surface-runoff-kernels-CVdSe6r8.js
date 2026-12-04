import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,f as n,r,s as i,u as a}from"./raster-grid-004g_EJ0.js";import{t as o}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as s}from"./scaled-quotient-wgsl-UDyhQag6.js";import{p as c,s as l}from"./wgsl-common-BKrfDSni.js";import{_ as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f}from"./raster-grid-metadata-DO6MhI3g.js";import{m as p,p as m}from"./raster-band-utils-CSuUYOxG.js";var h=2**24,g={rainfallRate:4,manningRoughness:5,infiltrationRate:6,timeStep:7,courantFactor:8,dryDepth:9},_=9.81;function v(e,t){return x(`GPUTerrainSurfaceRunoff`,e,t),(e+1)*t+e*(t+1)}function y(t,r,i=`uniform`){let a=`GPUTerrainSurfaceRunoff`;b(a,r,i);let o=new Float32Array(10);n(o,r,{cellSizeIndex:0,northEdgeIndex:2});let{rainfallRate:s=0,manningRoughness:c=.03,infiltrationRate:l=0,timeStep:u=1,courantFactor:f=.5,dryDepth:p=1e-5}=t,m={rainfallRate:s,manningRoughness:c,infiltrationRate:l,timeStep:u,courantFactor:f,dryDepth:p};for(let[e,t]of Object.entries(g)){let n=e;d(a,n,m[n],0,n===`courantFactor`?1:1/0),o[t]=m[n]}return e(a,o[g.timeStep]>0,`timeStep must be positive in float32`),e(a,o[g.courantFactor]>0,`courantFactor must be positive in float32`),o}function b(t,n,i){x(t,n.width,n.height);let o=f(t,n);a(t,i),p(t,n),m(t,n,i),e(t,n.pixelInterpretation===`area`||n.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let{cellSize:s,northEdge:c,southEdge:l}=r(n);d(t,`grid.affine first row edge`,c),d(t,`grid.affine last row edge`,l);let u=Math.fround(s[0]*s[1]);return i===`uniform`&&e(t,u>0&&Number.isFinite(u),`grid.affine cell area must be positive and finite in float32`),i===`geographic`&&e(t,Math.abs(c)<=90&&Math.abs(l)<=90,`grid.affine geographic row edges must lie in [-90, 90] degrees`),o}function x(e,t,n){u(e,`grid.width`,t,1,h),u(e,`grid.height`,n,1,h),u(e,`grid cell count`,t*n,1,h)}var S=`
${c}
${l}
const GRAVITY: f32 = ${_};
const INVALID_DEPTH: f32 = 3.402823466e+38;
const CFL_FAILURE: f32 = 1.0;
const NUMERICAL_FAILURE: f32 = 2.0;
// The elapsed time is kept as a compensated pair until publication.
const LAST_STEP: u32 = 0u;
const ELAPSED: u32 = 1u;
const STEPS: u32 = 2u;
const FAILURE: u32 = 3u;
const TRIAL_STEP: u32 = 4u;
const ELAPSED_REMAINDER: u32 = 5u;

fn isNonnegative(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0;
}
`;function C(e,t){return`
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const CELL_COUNT: u32 = ${e*t}u;
const COLUMN_FACE_COUNT: u32 = ${(e+1)*t}u;
const NO_CELL: u32 = 0xffffffffu;

fn getCellFaces(cell: u32) -> vec4<u32> {
  let row = cell / WIDTH;
  let column = cell % WIDTH;
  let west = row * (WIDTH + 1u) + column;
  let north = COLUMN_FACE_COUNT + row * WIDTH + column;
  return vec4<u32>(west, west + 1u, north, north + WIDTH);
}

// Face orientation is increasing column or row. Missing cell indices mark outer faces.
fn getFaceCells(face: u32) -> vec2<u32> {
  if (face < COLUMN_FACE_COUNT) {
    let column = face % (WIDTH + 1u);
    let rowStart = face / (WIDTH + 1u) * WIDTH;
    return vec2<u32>(
      select(NO_CELL, rowStart + column - 1u, column > 0u),
      select(NO_CELL, rowStart + column, column < WIDTH)
    );
  }
  let row = (face - COLUMN_FACE_COUNT) / WIDTH;
  let column = (face - COLUMN_FACE_COUNT) % WIDTH;
  return vec2<u32>(
    select(NO_CELL, (row - 1u) * WIDTH + column, row > 0u),
    select(NO_CELL, row * WIDTH + column, row < HEIGHT)
  );
}
`}function w(e){let n=e===`uniform`?`return columnSize;`:`let rowFraction = f32(rowEdge) / f32(HEIGHT);
  let edge = mix(settings[settingsOffset + 2u], settings[settingsOffset + 3u], rowFraction);
  ${e===`geographic`?`if (abs(edge) >= 90.0) { return 0.0; }`:``}
  ${i(e)}
  return columnSize * groundScale.x;`;return`
${t(e,{cellSizeIndex:0,northEdgeIndex:2})}

fn getCellArea(cell: u32) -> f32 {
  let size = getGroundCellSize(cell / WIDTH);
  return size.x * size.y;
}

fn getStorageVolume(depthWords: vec2<f32>, area: f32) -> f32 {
  return depthWords.x * area + depthWords.y * area;
}

fn getRowFaceWidth(rowEdge: u32) -> f32 {
  let columnSize = settings[settingsOffset];
  ${n}
}

// Face width and center-to-center distance use one symmetric metric on both sides.
fn getFaceGeometry(face: u32, cells: vec2<u32>) -> vec2<f32> {
  let first = select(cells.y, cells.x, cells.x != NO_CELL);
  let second = select(cells.x, cells.y, cells.y != NO_CELL);
  let spacing = 0.5 * getGroundCellSize(first / WIDTH) + 0.5 * getGroundCellSize(second / WIDTH);
  let distanceScale = select(1.0, 0.5, cells.x == NO_CELL || cells.y == NO_CELL);
  if (face < COLUMN_FACE_COUNT) { return vec2<f32>(spacing.y, spacing.x * distanceScale); }
  let rowEdge = (face - COLUMN_FACE_COUNT) / WIDTH;
  return vec2<f32>(getRowFaceWidth(rowEdge), spacing.y * distanceScale);
}
`}function T(e,t){return`
  control[controlOffset + LAST_STEP] = 0.0;
  control[controlOffset + ELAPSED] = 0.0;
  control[controlOffset + ELAPSED_REMAINDER] = 0.0;
  control[controlOffset + STEPS] = 0.0;
  control[controlOffset + TRIAL_STEP] = 0.0;
  let timeStep = settings[settingsOffset + ${g.timeStep}u];
  let courantFactor = settings[settingsOffset + ${g.courantFactor}u];
  let columnSpacing = minimumColumn[minimumColumnOffset];
  let rowSpacing = minimumRow[minimumRowOffset];
  ${e}
  if (
    !isFiniteValue(columnSpacing) || columnSpacing <= 0.0 ||
    !isFiniteValue(rowSpacing) || rowSpacing <= 0.0 ||
    !isFiniteValue(timeStep) || timeStep <= 0.0 ||
    !isFiniteValue(courantFactor) || courantFactor <= 0.0 || courantFactor > 1.0 ||
    !isNonnegative(settings[settingsOffset + ${g.dryDepth}u]) ||
    !isNonnegative(settings[settingsOffset + ${g.rainfallRate}u]) ||
    !isNonnegative(settings[settingsOffset + ${g.manningRoughness}u]) ||
    !isNonnegative(settings[settingsOffset + ${g.infiltrationRate}u])
  ) {
    control[controlOffset + FAILURE] = NUMERICAL_FAILURE;
    ${t}
    return;
  }
  control[controlOffset + FAILURE] = 0.0;
`}function E(e,t){return`
  if (control[controlOffset + FAILURE] != 0.0) { return; }
  let maximum = maximumDepth[maximumDepthOffset];
  if (maximum >= INVALID_DEPTH) {
    control[controlOffset + FAILURE] = NUMERICAL_FAILURE;
    ${t}
    return;
  }
  let requested = settings[settingsOffset + ${g.timeStep}u];
  var duration = requested;
  if (maximum > 0.0) {
    // Compute sqrt(g) * sqrt(h) to avoid overflow in the product.
    let waveSpeed = sqrt(GRAVITY) * sqrt(maximum);
    let columnSpacing = minimumColumn[minimumColumnOffset];
    let rowSpacing = minimumRow[minimumRowOffset];
    let shorter = min(columnSpacing, rowSpacing);
    let ratio = shorter / max(columnSpacing, rowSpacing);
    // 1 / sqrt(dx^-2 + dy^-2), written without squaring dimensional spacings.
    let combinedSpacing = shorter / sqrt(1.0 + ratio * ratio);
    let bound = settings[settingsOffset + ${g.courantFactor}u] * (combinedSpacing / waveSpeed);
    ${e?`if (requested > bound) {
      control[controlOffset + FAILURE] = CFL_FAILURE;
      ${t}
      return;
    }`:`duration = min(requested, bound);`}
  }
  if (!isFiniteValue(duration) || duration <= 0.0) {
    control[controlOffset + FAILURE] = NUMERICAL_FAILURE;
    ${t}
    return;
  }
  control[controlOffset + TRIAL_STEP] = duration;
`}function D(e){return`
fn isActive(cell: u32) -> bool {
  if (cell == NO_CELL) { return false; }
  return ${e?`terrain[terrainOffset + 2u * cell + 1u] != 0u`:`isFiniteValue(terrain[terrainOffset + cell])`};
}
`}function O(e){return`
fn getBedDifference(first: u32, second: u32) -> vec2<f32> {
  ${e===void 0?`let firstBed = terrain[terrainOffset + first];
  let secondBed = terrain[terrainOffset + second];
  return getRunoffDifference(secondBed, firstBed);`:`let firstBed = terrain[terrainOffset + 2u * first];
  let secondBed = terrain[terrainOffset + 2u * second];
  let magnitude = max(firstBed, secondBed) - min(firstBed, secondBed);
  let scale = select(-(${e}), ${e}, secondBed >= firstBed);
  // Subtract in integer space. Split the magnitude into exactly representable float32 words.
  let high = f32(magnitude & 0xffff0000u) * scale;
  let low = f32(magnitude & 0xffffu) * scale;
  return addRunoffChange(vec2<f32>(high, 0.0), low);`}
}
`}var k=`
  let cellDepth = depth[depthOffset + index];
  let remainder = depthRemainder[depthRemainderOffset + index];
  let history = maximumDepth[maximumDepthOffset + index];
  var term = 0.0;
  if (isActive(index)) {
    let activeDepth = cellDepth + remainder;
    term = select(INVALID_DEPTH, activeDepth, isNonnegative(cellDepth) &&
      isNonnegative(activeDepth) && isNonnegative(history));
  }
  terms[termsOffset + index] = term;
`;function A(e){return`
fn canCarryWater(cells: vec2<u32>) -> bool {
  if (!${e} && (cells.x == NO_CELL || cells.y == NO_CELL)) { return false; }
  return (cells.x == NO_CELL || isActive(cells.x)) && (cells.y == NO_CELL || isActive(cells.y));
}
`}var j=`
  let cells = getFaceCells(index);
  trial[trialOffset + index] = 0.0;
  if (!canCarryWater(cells)) { return; }
  let geometry = getFaceGeometry(index, cells);
  if (geometry.x <= 0.0) { return; }
  let first = select(cells.y, cells.x, cells.x != NO_CELL);
  let second = select(cells.x, cells.y, cells.y != NO_CELL);
  let depthFirst = select(0.0, depth[depthOffset + first], cells.x != NO_CELL);
  let depthSecond = select(0.0, depth[depthOffset + second], cells.y != NO_CELL);
  let remainderFirst = select(0.0, depthRemainder[depthRemainderOffset + first], cells.x != NO_CELL);
  let remainderSecond = select(0.0, depthRemainder[depthRemainderOffset + second], cells.y != NO_CELL);
  let bedDifference = getBedDifference(first, second);
  let secondBedHigher = bedDifference.x > 0.0 || (bedDifference.x == 0.0 && bedDifference.y > 0.0);
  let lowerBedOffset = select(bedDifference, -bedDifference, secondBedHigher);
  let lowerBedDepth = select(depthSecond, depthFirst, secondBedHigher);
  let lowerBedRemainder = select(remainderSecond, remainderFirst, secondBedHigher);
  let higherBedDepth = select(depthFirst + remainderFirst, depthSecond + remainderSecond, secondBedHigher);
  // Adding the lower cell's depth cancels the bed offset's high word near a sill.
  // Keep the low word through that cancellation for both the dry cutoff and momentum.
  let lowerSurface = addRunoffChange(addRunoffChange(lowerBedOffset, lowerBedDepth), lowerBedRemainder);
  let flowDepth = max(higherBedDepth, lowerSurface.x + lowerSurface.y);
  if (flowDepth <= settings[settingsOffset + ${g.dryDepth}u]) { return; }

  let previous = discharge[dischargeOffset + index] / geometry.x;
  let duration = control[controlOffset + TRIAL_STEP];
  let depthDifference = getRunoffDifference(depthSecond, depthFirst);
  // Add the primary differences first so their cancellation exposes both subtraction errors.
  var gradient = addRunoffChange(bedDifference, depthDifference.x);
  gradient = addRunoffChange(gradient, depthDifference.y);
  gradient = addRunoffChange(gradient, remainderSecond);
  gradient = addRunoffChange(gradient, -remainderFirst);
  let surfaceDifference = gradient.x + gradient.y;
  let roughness = 0.5 * forcing[forcingOffset + 3u * first + 1u] +
    0.5 * forcing[forcingOffset + 3u * second + 1u];
  var drag = 0.0;
  if (roughness > 0.0 && previous != 0.0) {
    drag = (GRAVITY * duration * roughness * roughness * abs(previous)) /
      pow(flowDepth, 7.0 / 3.0);
  }
  let flux = (previous - GRAVITY * duration * flowDepth *
    (surfaceDifference / geometry.y)) / (1.0 + drag) * geometry.x;
  if (!isFiniteValue(previous) || !isFiniteValue(flux)) {
    trial[trialOffset + index] = getQuietNaN();
    return;
  }
  var limited = flux;
  if (cells.x == NO_CELL) { limited = min(0.0, flux); }
  if (cells.y == NO_CELL) { limited = max(0.0, flux); }
  trial[trialOffset + index] = limited;
`,M=`
fn getOutwardFluxes(cell: u32) -> vec4<f32> {
  let faces = getCellFaces(cell);
  return vec4<f32>(
    -trial[trialOffset + faces.x], trial[trialOffset + faces.y],
    -trial[trialOffset + faces.z], trial[trialOffset + faces.w]
  );
}

fn sumPositiveFluxes(fluxes: vec4<f32>) -> f32 {
  let positive = max(fluxes, vec4<f32>(0.0));
  return (positive.x + positive.y) + (positive.z + positive.w);
}
`,N=`
${o}

fn getRunoffDifference(second: f32, first: f32) -> vec2<f32> {
  let difference = second - first;
  return vec2<f32>(difference, getAdditionRoundingError(second, -first, difference));
}

// The low word retains increments rounded out of the high word.
fn addRunoffChange(amount: vec2<f32>, change: f32) -> vec2<f32> {
  let rounded = amount.x + change;
  let correction = amount.y + getAdditionRoundingError(amount.x, change, rounded);
  let high = rounded + correction;
  return vec2<f32>(high, getAdditionRoundingError(rounded, correction, high));
}
`,P=`
fn addRunoffFaceChanges(amount: vec2<f32>, changes: vec4<f32>) -> vec2<f32> {
  var result = addRunoffChange(amount, changes.x);
  result = addRunoffChange(result, changes.y);
  result = addRunoffChange(result, changes.z);
  return addRunoffChange(result, changes.w);
}
`,F=`
${s}

fn needsScaledFluxDivision(divisor: f32) -> bool {
  // A backend may use a float32 reciprocal. Keep it in the normal finite range.
  return divisor < 1.0e-37 || divisor > 1.0e37;
}
`,I=`
  let waterBase = cellWaterOffset + 5u * index;
  if (!isActive(index)) {
    cellWater[waterBase] = 0.0;
    cellWater[waterBase + 1u] = 0.0;
    cellWater[waterBase + 2u] = 0.0;
    cellWater[waterBase + 3u] = 0.0;
    cellWater[waterBase + 4u] = 0.0;
    return;
  }
  let forcingBase = forcingOffset + 3u * index;
  let duration = control[controlOffset + TRIAL_STEP];
  let rain = duration * forcing[forcingBase];
  let current = vec2<f32>(depth[depthOffset + index], depthRemainder[depthRemainderOffset + index]);
  let supplied = addRunoffChange(current, rain);
  let capacity = duration * forcing[forcingBase + 2u];
  let exhaustsSupply = capacity > supplied.x || (capacity == supplied.x && supplied.y <= 0.0);
  let infiltration = select(vec2<f32>(capacity, 0.0), supplied, exhaustsSupply);
  let remaining = addRunoffChange(supplied, -infiltration.x);
  let available = select(max(0.0, remaining.x), 0.0, exhaustsSupply) * getCellArea(index);
  let outward = getOutwardFluxes(index);
  let largest = max(0.0, max(max(outward.x, outward.y), max(outward.z, outward.w)));
  var allowed = largest;
  if (largest > 0.0 && isFiniteValue(largest)) {
    let positive = max(outward, vec4<f32>(0.0));
    var relative: vec4<f32>;
    if (needsScaledFluxDivision(largest)) {
      relative = vec4<f32>(
        getScaledQuotient(positive.x, largest, 1.0, 0i),
        getScaledQuotient(positive.y, largest, 1.0, 0i),
        getScaledQuotient(positive.z, largest, 1.0, 0i),
        getScaledQuotient(positive.w, largest, 1.0, 0i)
      );
    } else {
      relative = positive / largest;
    }
    let relativeTotal = sumPositiveFluxes(relative);
    allowed = min(largest, (available / relativeTotal) / duration);
  }
  cellWater[waterBase] = largest;
  cellWater[waterBase + 1u] = allowed;
  cellWater[waterBase + 2u] = rain;
  cellWater[waterBase + 3u] = infiltration.x;
  cellWater[waterBase + 4u] = infiltration.y;
`,L=`
  let candidate = trial[trialOffset + index];
  if (candidate == 0.0 || !isFiniteValue(candidate)) { return; }
  let cells = getFaceCells(index);
  let donor = select(cells.y, cells.x, candidate > 0.0);
  // Normalize first so the limiter never has to represent an enormous sum or a tiny ratio.
  let waterBase = cellWaterOffset + 5u * donor;
  let largest = cellWater[waterBase];
  let allowed = cellWater[waterBase + 1u];
  if (allowed < largest) {
    if (needsScaledFluxDivision(largest)) {
      let candidateParts = frexp(candidate);
      let allowanceParts = frexp(allowed);
      trial[trialOffset + index] = getScaledQuotient(
        candidateParts.fract * allowanceParts.fract, largest, 1.0,
        candidateParts.exp + allowanceParts.exp
      );
    } else {
      trial[trialOffset + index] = (candidate / largest) * allowed;
    }
  }
`,R=`
  let next = prospectiveOffset + 6u * index;
  if (!isActive(index)) {
    for (var word = 0u; word < 6u; word++) {
      prospective[next + word] = 0.0;
    }
    return;
  }

  let duration = control[controlOffset + TRIAL_STEP];
  let moved = duration * getOutwardFluxes(index);
  let row = index / WIDTH;
  let column = index % WIDTH;
  let area = getCellArea(index);
  let waterBase = cellWaterOffset + 5u * index;
  let rain = cellWater[waterBase + 2u];
  let infiltration = vec2<f32>(cellWater[waterBase + 3u], cellWater[waterBase + 4u]);
  let current = vec2<f32>(depth[depthOffset + index], depthRemainder[depthRemainderOffset + index]);
  var updated = addRunoffChange(current, rain);
  updated = addRunoffChange(updated, -infiltration.x);
  updated = addRunoffChange(updated, -infiltration.y);
  let outgoingDepths = max(moved, vec4<f32>(0.0)) / area;
  // Allow eight float32 epsilon units for face scaling, transport and area conversions.
  let budgetRoundoff = 9.5367431640625e-7 * max(updated.x, sumPositiveFluxes(outgoingDepths));
  updated = addRunoffFaceChanges(updated, -outgoingDepths);
  let donorWithinBudget = updated.x + updated.y >= -budgetRoundoff;
  if (updated.x < 0.0 || (updated.x == 0.0 && updated.y < 0.0)) {
    updated = vec2<f32>(0.0);
  }
  updated = addRunoffFaceChanges(updated, max(-moved, vec4<f32>(0.0)) / area);
  let boundaryOutflow = max(vec4<f32>(0.0), vec4<f32>(
    select(0.0, moved.x, column == 0u), select(0.0, moved.y, column + 1u == WIDTH),
    select(0.0, moved.z, row == 0u), select(0.0, moved.w, row + 1u == HEIGHT)
  ));
  let outflow = addRunoffFaceChanges(vec2<f32>(0.0), boundaryOutflow);

  // Use the original signed face volumes so interior transfers cancel in the physical ledger.
  var storageChange = addRunoffChange(updated, -current.x);
  storageChange = addRunoffChange(storageChange, -current.y);
  var imbalance = addRunoffChange(storageChange * area, -rain * area);
  imbalance = addRunoffChange(imbalance, infiltration.x * area);
  imbalance = addRunoffChange(imbalance, infiltration.y * area);
  imbalance = addRunoffFaceChanges(imbalance, moved);
  let valid = donorWithinBudget &&
    isFiniteValue(moved.x) && isFiniteValue(moved.y) && isFiniteValue(moved.z) && isFiniteValue(moved.w) &&
    isNonnegative(updated.x) && updated.x < INVALID_DEPTH && isFiniteValue(updated.y) &&
    isNonnegative(updated.x * area) && isNonnegative(outflow.x) && isFiniteValue(imbalance.x);
  prospective[next] = select(getQuietNaN(), updated.x, valid);
  prospective[next + 1u] = updated.y;
  prospective[next + 2u] = outflow.x;
  prospective[next + 3u] = outflow.y;
  prospective[next + 4u] = imbalance.x;
  prospective[next + 5u] = imbalance.y;
`,z=`
  let next = prospectiveOffset + 6u * index;
  let account = 8u * index;
  let water = cellWaterOffset + 5u * index;
  let area = getCellArea(index);
  let changes = array<vec2<f32>, 4>(
    vec2<f32>(cellWater[water + 2u] * area, 0.0),
    vec2<f32>(cellWater[water + 3u], cellWater[water + 4u]) * area,
    vec2<f32>(prospective[next + 2u], prospective[next + 3u]),
    vec2<f32>(prospective[next + 4u], prospective[next + 5u])
  );
  var valid = isNonnegative(prospective[next]);
  for (var field = 0u; field < 4u; field++) {
    let word = account + 2u * field;
    let current = vec2<f32>(ledger[ledgerOffset + word], ledger[ledgerOffset + word + 1u]);
    var total = addRunoffChange(current, changes[field].x);
    total = addRunoffChange(total, changes[field].y);
    valid = valid && isFiniteValue(total.x) && isFiniteValue(total.y) &&
      (field == 3u || total.x >= 0.0);
    nextLedger[nextLedgerOffset + word] = total.x;
    nextLedger[nextLedgerOffset + word + 1u] = total.y;
  }
  terms[termsOffset + index] = select(1.0, 0.0, valid);
`;function B(e){return`
  if (control[controlOffset + FAILURE] != 0.0) { return; }
  let duration = control[controlOffset + TRIAL_STEP];
  let elapsed = addRunoffChange(
    vec2<f32>(control[controlOffset + ELAPSED], control[controlOffset + ELAPSED_REMAINDER]), duration
  );
  var valid = failure[failureOffset] == 0.0 && isFiniteValue(elapsed.x) &&
    isFiniteValue(elapsed.y) && isNonnegative(initialStorage[initialStorageOffset]);
  for (var field = 0u; field < 5u; field++) {
    let total = summary[summaryOffset + field];
    valid = valid && isFiniteValue(total) && (field == 4u || total >= 0.0);
  }
  if (!valid) {
    control[controlOffset + FAILURE] = NUMERICAL_FAILURE;
    ${e}
    return;
  }
  control[controlOffset + LAST_STEP] = duration;
  control[controlOffset + ELAPSED] = elapsed.x;
  control[controlOffset + ELAPSED_REMAINDER] = elapsed.y;
  control[controlOffset + STEPS] += 1.0;
`}var V=`
  if (!isActive(index)) {
    depth[depthOffset + index] = 0.0;
    depthRemainder[depthRemainderOffset + index] = 0.0;
    maximumDepth[maximumDepthOffset + index] = 0.0;
    return;
  }
  let next = prospectiveOffset + 6u * index;
  let highDepth = prospective[next];
  maximumDepth[maximumDepthOffset + index] = max(
    maximumDepth[maximumDepthOffset + index], max(depth[depthOffset + index], highDepth));
  depth[depthOffset + index] = highDepth;
  depthRemainder[depthRemainderOffset + index] = prospective[next + 1u];
  let account = 8u * index;
  for (var word = 0u; word < 8u; word++) {
    ledger[ledgerOffset + account + word] = nextLedger[nextLedgerOffset + account + word];
  }
`,H=`
fn getSpecificDischarge(face: u32) -> f32 {
  let cells = getFaceCells(face);
  if (!canCarryWater(cells)) { return 0.0; }
  let faceWidth = getFaceGeometry(face, cells).x;
  if (faceWidth <= 0.0) { return 0.0; }
  return discharge[dischargeOffset + face] / faceWidth;
}
`,U=`
  terms[termsOffset + index] = 0.0;
  validity[validityOffset + index] = 0u;
  velocity[velocityOffset + index] = 0.0;
  if (!isActive(index)) { return; }

  let cellDepth = depth[depthOffset + index];
  let threshold = settings[settingsOffset + ${g.dryDepth}u];
  let faces = getCellFaces(index);
  let west = getSpecificDischarge(faces.x);
  let east = getSpecificDischarge(faces.y);
  let north = getSpecificDischarge(faces.z);
  let south = getSpecificDischarge(faces.w);
  let size = getGroundCellSize(index / WIDTH);
  let totalDepth = cellDepth + depthRemainder[depthRemainderOffset + index];
  let usable = isNonnegative(cellDepth) && isNonnegative(totalDepth) && cellDepth < INVALID_DEPTH &&
    isFiniteValue(size.x) && isFiniteValue(size.y) && size.x > 0.0 && size.y > 0.0 &&
    isNonnegative(threshold) &&
    isFiniteValue(west) && isFiniteValue(east) && isFiniteValue(north) && isFiniteValue(south);
  var speed = 0.0;
  if (usable && cellDepth > threshold && cellDepth > 0.0) {
    let components = vec2<f32>(0.5 * west + 0.5 * east, 0.5 * north + 0.5 * south) / cellDepth;
    let scale = max(abs(components.x), abs(components.y));
    if (scale > 0.0) { speed = scale * length(components / scale); }
  }
  let valid = usable && isNonnegative(speed);
  terms[termsOffset + index] = select(1.0, 0.0, valid);
  validity[validityOffset + index] = select(0u, 1u, valid);
  velocity[velocityOffset + index] = select(0.0, speed, valid);
`;export{g as C,b as E,D as S,y as T,A as _,N as a,C as b,k as c,R as d,U as f,O as g,B as h,V as i,S as l,P as m,j as n,F as o,H as p,z as r,L as s,I as t,M as u,T as v,v as w,E as x,w as y};