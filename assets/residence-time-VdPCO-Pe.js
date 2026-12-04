import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,M as n,N as r,_ as i,j as a,t as o,v as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as c,n as l,r as u,t as d}from"./residence-time-parameters-DcLAm6Xl.js";import{d as f,n as p}from"./construction-snapshot-DoJVhTks.js";import{b as m}from"./spatial-context-DmS4L1rK.js";import{n as h}from"./temporal-context-xddVhAJD.js";import{s as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as _,r as v}from"./wgsl-common-BKrfDSni.js";import{s as y,t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as x}from"./lagrangian-vortex-parameters-CYDVuVfn.js";import{n as ee}from"./raster-grid-metadata-DO6MhI3g.js";import{r as S}from"./raster-storage-preflight-7PdhsIKy.js";import{t as te}from"./raster-view-validation-CV1Y_wvR.js";import{i as ne}from"./spectral-poisson-parameters-BJ8Vky-9.js";import{t as C}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as w}from"./vector-field-sampling-KzXxZj8z.js";import{n as T}from"./uint64-wgsl-j3I60ZlC.js";import{n as E}from"./define-run-CmSjKmXo.js";import{B as D,V as O,a as k}from"./pointer-overlay-BrluZLp7.js";import{Mo as A}from"./entry-preview-BpX85BBF.js";var j=`
${T}
const MAXIMUM_CELL_VISITS_PER_ITERATION = 128u;
// Twenty-four bisections suffice to bracket a normalized time to within a few f32 ULPs.
const MAXIMUM_EVENT_BISECTIONS = 24u;
const EVENT_TIME_TOLERANCE = ${2**-21};

struct StepCurve {
  initial: vec2<f32>,
  linear: vec2<f32>,
  quadratic: vec2<f32>,
  cubic: vec2<f32>,
  valid: bool,
  retryAtBoundary: bool,
  endTime: f32,
}

struct CurveAxis {
  initial: f32,
  linear: f32,
  quadratic: f32,
  cubic: f32,
}

struct Crossing {
  lower: f32,
  upper: f32,
}

struct CrossingProduct {
  significand: vec2<u32>,
  exponent: i32,
}

struct PathMeasurement {
  firstExitFraction: f32,
  insideFraction: f32,
  coveredFraction: f32,
  originRegionId: u32,
  valid: bool,
  outsideField: bool,
  limitReached: bool,
}

fn getCurvePosition(curve: StepCurve, fraction: f32) -> vec2<f32> {
  return curve.initial + fraction * (curve.linear + fraction * (curve.quadratic + fraction * curve.cubic));
}

fn getInteriorTurn(value: f32) -> f32 {
  return select(1.0, value, value > 0.0 && value < 1.0);
}

fn getTurningPoints(axis: CurveAxis) -> vec2<f32> {
  if (axis.quadratic == 0.0 && axis.cubic == 0.0) { return vec2<f32>(1.0); }
  // Normalize before constructing the derivative and discriminant to avoid overflow.
  let scale = max(abs(axis.linear), max(abs(axis.quadratic), abs(axis.cubic)));
  if (scale == 0.0) { return vec2<f32>(1.0); }
  let quadratic = 3.0 * (axis.cubic / scale);
  let linear = 2.0 * (axis.quadratic / scale);
  let constant = axis.linear / scale;
  if (quadratic == 0.0) {
    if (linear == 0.0) { return vec2<f32>(1.0); }
    return vec2<f32>(getInteriorTurn(-constant / linear), 1.0);
  }
  let discriminant = linear * linear - 4.0 * quadratic * constant;
  if (discriminant <= 0.0) { return vec2<f32>(1.0); }
  let radical = sqrt(discriminant);
  let stableRootNumerator = -0.5 * (linear + select(-radical, radical, linear >= 0.0));
  if (stableRootNumerator == 0.0) { return vec2<f32>(1.0); }
  return vec2<f32>(
    getInteriorTurn(stableRootNumerator / quadratic),
    getInteriorTurn(constant / stableRootNumerator)
  );
}

fn sortTurningPoints(column: vec2<f32>, row: vec2<f32>) -> vec4<f32> {
  let columnLower = min(column.x, column.y);
  let columnUpper = max(column.x, column.y);
  let rowLower = min(row.x, row.y);
  let rowUpper = max(row.x, row.y);
  let middleFirst = max(columnLower, rowLower);
  let middleSecond = min(columnUpper, rowUpper);
  return vec4<f32>(
    min(columnLower, rowLower), min(middleFirst, middleSecond),
    max(middleFirst, middleSecond), max(columnUpper, rowUpper)
  );
}

fn getBoundary(cell: i32, direction: i32) -> f32 {
  return f32(cell + select(0, 1, direction > 0));
}

fn hasExactOffset(initial: f32, boundary: f32, offset: f32) -> bool {
  // The rounding-error helper omits errors from very small operands. A nonzero integer
  // boundary absorbs an initial coordinate that small, so the offset is inexact in that case.
  let magnitude = bitcast<u32>(initial) & 0x7fffffffu;
  return (boundary == 0.0 || magnitude == 0u || magnitude >> 23u >= 24u) &&
    getAdditionRoundingError(initial, -boundary, offset) == 0.0;
}

fn getCrossingProduct(distance: f32, speed: f32) -> CrossingProduct {
  let distanceBits = bitcast<u32>(distance) & 0x7fffffffu;
  let speedBits = bitcast<u32>(speed) & 0x7fffffffu;
  if (distanceBits == 0u || speedBits == 0u) {
    return CrossingProduct(vec2<u32>(0u), -300i);
  }
  let distanceExponent = distanceBits >> 23u;
  let speedExponent = speedBits >> 23u;
  let product = multiplyUint32Wide(
    (distanceBits & 0x7fffffu) | select(0u, 0x800000u, distanceExponent != 0u),
    (speedBits & 0x7fffffu) | select(0u, 0x800000u, speedExponent != 0u)
  );
  let leadingBit = select(firstLeadingBit(product.y), 32u + firstLeadingBit(product.x), product.x != 0u);
  return CrossingProduct(
    shiftLeftUint64(product, 47u - leadingBit),
    i32(max(distanceExponent, 1u) + max(speedExponent, 1u) + leadingBit) - 300i
  );
}

// Compare |columnOffset / columnSpeed| and |rowOffset / rowSpeed| without dividing.
fn compareLinearCrossings(columnOffset: f32, columnSpeed: f32, rowOffset: f32, rowSpeed: f32) -> i32 {
  let columnProduct = getCrossingProduct(columnOffset, rowSpeed);
  let rowProduct = getCrossingProduct(rowOffset, columnSpeed);
  if (columnProduct.exponent != rowProduct.exponent) {
    return select(-1i, 1i, columnProduct.exponent > rowProduct.exponent);
  }
  return compareUint64(columnProduct.significand, rowProduct.significand);
}

fn getCrossing(
  axis: CurveAxis, cell: i32, direction: i32, intervalEndValue: f32, entryTime: f32, endTime: f32
) -> Crossing {
  let boundary = getBoundary(cell, direction);
  if (direction == 0 || (intervalEndValue - boundary) * f32(direction) <= 0.0) {
    return Crossing(2.0, 2.0);
  }
  // Solve the residual in local coordinates. A linear root needs no bisection.
  let offset = axis.initial - boundary;
  if (axis.quadratic == 0.0 && axis.cubic == 0.0) {
    let fraction = clamp(-offset / axis.linear, entryTime, endTime);
    return Crossing(fraction, fraction);
  }
  var lower = entryTime;
  var upper = endTime;
  for (var search = 0u; search < MAXIMUM_EVENT_BISECTIONS; search += 1u) {
    let middle = (lower + upper) * 0.5;
    if (middle == lower || middle == upper) { break; }
    let residual = offset + middle * (axis.linear + middle * (axis.quadratic + middle * axis.cubic));
    if (residual == 0.0) { return Crossing(middle, middle); }
    if (residual * f32(direction) < 0.0) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return Crossing(lower, upper);
}

fn measurePath(
  anchor: vec2<i32>, curve: StepCurve, previousRegion: u32, traceSources: bool
) -> PathMeasurement {
  let column = CurveAxis(curve.initial.x, curve.linear.x, curve.quadratic.x, curve.cubic.x);
  let row = CurveAxis(curve.initial.y, curve.linear.y, curve.quadratic.y, curve.cubic.y);
  let linearPair = all(curve.quadratic == vec2<f32>(0.0)) && all(curve.cubic == vec2<f32>(0.0));
  let turns = sortTurningPoints(getTurningPoints(column), getTurningPoints(row));
  var result = PathMeasurement(-1.0, 0.0, 0.0, previousRegion, true, false, false);
  var priorCellIndex = NO_REGION;
  var visitCount = 0u;
  var intervalStart = 0.0;
  for (var piece = 0u; piece < 5u; piece += 1u) {
    if (intervalStart == 1.0) { break; }
    let intervalEnd = select(turns[min(piece, 3u)], 1.0, piece == 4u);
    if (intervalEnd <= intervalStart) { continue; }
    let startPosition = getCurvePosition(curve, intervalStart);
    let endPosition = getCurvePosition(curve, intervalEnd);
    if (!isFiniteVector(startPosition) || !isFiniteVector(endPosition)) {
      result.valid = false;
      return result;
    }
    let direction = vec2<i32>(sign(endPosition - startPosition));
    let startFloor = floor(startPosition);
    // At a boundary use the cell on the side occupied immediately after the join.
    // A stationary axis uses its half-open cell. No endpoint-only cell is visited.
    var cell = vec2<i32>(startFloor) - vec2<i32>(
      i32(direction.x < 0 && startPosition.x == startFloor.x),
      i32(direction.y < 0 && startPosition.y == startFloor.y)
    );
    var entered = intervalStart;
    var hasCertifiedDuration = false;
    // One extra probe detects the field exit or the first cell after the visit cap.
    for (var visit = 0u; visit <= MAXIMUM_CELL_VISITS_PER_ITERATION; visit += 1u) {
      let absoluteCell = anchor + cell;
      if (!isFieldCell(absoluteCell)) {
        result.outsideField = true;
        if (result.firstExitFraction < 0.0) { result.firstExitFraction = entered; }
        return result;
      }
      let columnCrossing = getCrossing(column, cell.x, direction.x, endPosition.x, entered, intervalEnd);
      let rowCrossing = getCrossing(row, cell.y, direction.y, endPosition.y, entered, intervalEnd);
      let earlier = min(columnCrossing.lower, rowCrossing.lower);
      let columnTime = (columnCrossing.lower + columnCrossing.upper) * 0.5;
      let rowTime = (rowCrossing.lower + rowCrossing.upper) * 0.5;
      var order = i32(sign(columnTime - rowTime));
      var orderUnresolved = false;
      var certifiedOrder = false;
      if (columnCrossing.lower < 2.0 && rowCrossing.lower < 2.0 && (
          (columnCrossing.lower <= rowCrossing.upper && rowCrossing.lower <= columnCrossing.upper) ||
          (linearPair && abs(columnTime - rowTime) <= EVENT_TIME_TOLERANCE))) {
        let boundary = vec2<f32>(getBoundary(cell.x, direction.x), getBoundary(cell.y, direction.y));
        let offset = curve.initial - boundary;
        let offsetsExact = hasExactOffset(column.initial, boundary.x, offset.x) &&
          hasExactOffset(row.initial, boundary.y, offset.y);
        let orientation = f32(direction.x * direction.y);
        let sameOffset = (column.initial == orientation * row.initial && boundary.x == orientation * boundary.y) ||
          (offsetsExact && offset.x == orientation * offset.y);
        if (sameOffset && column.linear == orientation * row.linear &&
            column.quadratic == orientation * row.quadratic && column.cubic == orientation * row.cubic) {
          // Identical oriented residual polynomials have the same crossing on this piece.
          order = 0i;
        } else if (offsetsExact && linearPair) {
          order = compareLinearCrossings(offset.x, column.linear, offset.y, row.linear);
          certifiedOrder = order != 0i;
        } else {
          orderUnresolved = true;
        }
      }
      let crossingUnresolved = orderUnresolved ||
        columnCrossing.upper - columnCrossing.lower > EVENT_TIME_TOLERANCE ||
        rowCrossing.upper - rowCrossing.lower > EVENT_TIME_TOLERANCE;
      // A linear quotient without an exact comparison is only a rounded estimate.
      let prefixEnd = select(earlier, earlier - EVENT_TIME_TOLERANCE, orderUnresolved && linearPair);
      let leaving = max(entered, min(intervalEnd, select(min(columnTime, rowTime), prefixEnd, crossingUnresolved)));
      if (leaving > entered || hasCertifiedDuration) {
        let cellIndex = getCellIndex(absoluteCell);
        if (cellIndex != priorCellIndex) {
          if (visitCount == MAXIMUM_CELL_VISITS_PER_ITERATION) {
            result.limitReached = true;
            return result;
          }
          visitCount += 1u;
          priorCellIndex = cellIndex;
        }
        let membership = readMask(cellIndex);
        if (membership == UNKNOWN_ROI) {
          result.valid = false;
          return result;
        }
        if (membership == INSIDE_ROI) {
          result.insideFraction += leaving - entered;
        } else if (result.firstExitFraction < 0.0) {
          result.firstExitFraction = entered;
        }
        result.coveredFraction = leaving;
        result.originRegionId = getOriginRegion(cellIndex, result.originRegionId, traceSources);
      }
      if (crossingUnresolved) {
        result.limitReached = true;
        return result;
      }
      entered = leaving;
      if (leaving >= intervalEnd) { break; }
      // An exactly ordered pair certifies a positive-duration cell between the events
      // even if rounding left no representable time between them.
      hasCertifiedDuration = certifiedOrder;
      cell += vec2<i32>(
        select(0, direction.x, order <= 0i),
        select(0, direction.y, order >= 0i)
      );
    }
    if (entered < intervalEnd) {
      result.limitReached = true;
      return result;
    }
    intervalStart = intervalEnd;
  }
  return result;
}
`,M=65536,N=1<<17,P=1<<18,F=1<<19;function I(e,t,n){return w(e,t,n).replace(/fn sampleField\([\s\S]*?(?=  let v00 =)/,`fn sampleField(anchor: vec2<i32>, position: vec2<f32>) -> vec3<f32> {
  let lastCell = vec2<i32>(i32(FIELD_WIDTH) - 1, i32(FIELD_HEIGHT) - 1);
  let localGrid = clamp(position - 0.5, vec2<f32>(-anchor), vec2<f32>(lastCell - anchor));
  let localCorner = floor(localGrid);
  let corner = vec2<u32>(anchor + vec2<i32>(localCorner));
  let column0 = corner.x;
  let row0 = corner.y;
  let column1 = min(column0 + 1u, FIELD_WIDTH - 1u);
  let row1 = min(row0 + 1u, FIELD_HEIGHT - 1u);
  let fraction = localGrid - localCorner;
`).replace(`  let bottom =`,`  // Preserve a constant stencil exactly after checking all four corners.
  if (all(v00 == v10) && all(v00 == v01) && all(v00 == v11)) { return vec3<f32>(v00, 1.0); }
  let bottom =`)}function L(e){let{width:t,height:n,maximumIterations:r,hasEndSlice:i,maskNoDataValue:a,hasMaskValidity:o,hasSourceRegions:s,sourceNoDataValue:c,hasSourceValidity:u}=e,f=i?I(`velocitiesEnd`,t,n).replace(/\b(FIELD_WIDTH|FIELD_HEIGHT|isNanFloat|readFieldVelocity|isNanVelocity|sampleField)\b/g,`$1End`):``;return`
${v}
${_}
${C}
${I(`velocitiesStart`,t,n)}
${f}
const MAXIMUM_ITERATIONS = ${r}u;
const NO_REGION = ${l}u;
const OUTSIDE_ROI = 0u;
const INSIDE_ROI = 1u;
const UNKNOWN_ROI = 2u;
const FIELD_SHAPE = vec2<i32>(i32(FIELD_WIDTH), i32(FIELD_HEIGHT));
const MAXIMUM_BOUNDARY_RETRIES = 24u;

struct Timing {
  timeStep: f32,
  horizon: f32,
  firstSliceOffset: f32,
  lastSliceOffset: f32,
}

struct TrajectoryResult {
  residenceTimeBits: u32,
  exposureTimeBits: u32,
  originRegionId: u32,
  statusBits: u32,
}

fn invalidTrajectory(iterationCount: u32) -> TrajectoryResult {
  let nanBits = bitcast<u32>(getNaN());
  return TrajectoryResult(nanBits, nanBits, NO_REGION, iterationCount);
}

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn isFiniteVector(value: vec2<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn sampleVelocity(
  anchor: vec2<i32>, position: vec2<f32>, relativeTime: f32, timing: Timing, inverseAffine: mat2x2<f32>
) -> vec3<f32> {
  if (!isFiniteVector(position)) {
    return vec3<f32>(0.0);
  }
  ${i?`
  var worldVelocity = vec2<f32>(0.0);
  if (relativeTime <= timing.firstSliceOffset) {
    let first = sampleField(anchor, position);
    if (first.z == 0.0) { return vec3<f32>(0.0); }
    worldVelocity = first.xy;
  } else if (relativeTime >= timing.lastSliceOffset) {
    let last = sampleFieldEnd(anchor, position);
    if (last.z == 0.0) { return vec3<f32>(0.0); }
    worldVelocity = last.xy;
  } else {
    let weight = (relativeTime - timing.firstSliceOffset) /
      (timing.lastSliceOffset - timing.firstSliceOffset);
    let first = sampleField(anchor, position);
    let last = sampleFieldEnd(anchor, position);
    if (first.z == 0.0 || last.z == 0.0) { return vec3<f32>(0.0); }
    worldVelocity = first.xy * (1.0 - weight) + last.xy * weight;
  }`:`
  let first = sampleField(anchor, position);
  if (first.z == 0.0) { return vec3<f32>(0.0); }
  let worldVelocity = first.xy;`}
  let velocity = inverseAffine * worldVelocity;
  return vec3<f32>(velocity, select(0.0, 1.0, isFiniteVector(velocity)));
}

fn invalidCurve(anchor: vec2<i32>, stagePosition: vec2<f32>) -> StepCurve {
  let outside = isFiniteVector(stagePosition) &&
    (any(stagePosition < vec2<f32>(-anchor)) || any(stagePosition >= vec2<f32>(FIELD_SHAPE - anchor)));
  let zero = vec2<f32>(0.0);
  return StepCurve(zero, zero, zero, zero, false, outside, 0.0);
}

// Cubic dense RK4 extension. Work in displacements before differencing, and keep
// common power-of-two headroom for sums of displacements near the float32 limit.
fn getDenseAxis(slopes: vec4<f32>, timeStep: f32) -> vec3<f32> {
  let needsHeadroom = abs(timeStep) > 0.0625 &&
    any(abs(slopes) >= vec4<f32>(${2**124} / abs(timeStep)));
  let displacements = (timeStep * select(1.0, 0.125, needsHeadroom)) * slopes;
  let scale = select(1.0, 8.0, needsHeadroom);
  let middleChange = (displacements.y - displacements.x) + (displacements.z - displacements.x);
  let fourthChange = displacements.w - displacements.x;
  return scale * vec3<f32>(
    displacements.x,
    middleChange - 0.5 * fourthChange,
    (2.0 / 3.0) * (fourthChange - middleChange)
  );
}

fn getRungeKuttaCurve(
  anchor: vec2<i32>, position: vec2<f32>, startTime: f32, endTime: f32, timeStep: f32,
  timing: Timing, inverseAffine: mat2x2<f32>
) -> StepCurve {
  let halfStep = timeStep * 0.5;
  let middleTime = startTime + halfStep;
  let first = sampleVelocity(anchor, position, startTime, timing, inverseAffine);
  if (first.z == 0.0) { return invalidCurve(anchor, position); }
  let secondPosition = position + halfStep * first.xy;
  let second = sampleVelocity(anchor, secondPosition, middleTime, timing, inverseAffine);
  if (second.z == 0.0) { return invalidCurve(anchor, secondPosition); }
  let thirdPosition = position + halfStep * second.xy;
  let third = sampleVelocity(anchor, thirdPosition, middleTime, timing, inverseAffine);
  if (third.z == 0.0) { return invalidCurve(anchor, thirdPosition); }
  let fourthPosition = position + timeStep * third.xy;
  let fourth = sampleVelocity(anchor, fourthPosition, endTime, timing, inverseAffine);
  if (fourth.z == 0.0) { return invalidCurve(anchor, fourthPosition); }
  let column = getDenseAxis(vec4<f32>(first.x, second.x, third.x, fourth.x), timeStep);
  let row = getDenseAxis(vec4<f32>(first.y, second.y, third.y, fourth.y), timeStep);
  let linear = vec2<f32>(column.x, row.x);
  let quadratic = vec2<f32>(column.y, row.y);
  let cubic = vec2<f32>(column.z, row.z);
  return StepCurve(position, linear, quadratic, cubic,
    isFiniteVector(linear) && isFiniteVector(quadratic) && isFiniteVector(cubic), false, abs(endTime));
}

fn isFieldCell(cell: vec2<i32>) -> bool {
  return all(cell >= vec2<i32>(0)) && all(cell < FIELD_SHAPE);
}

fn getCellIndex(cell: vec2<i32>) -> u32 {
  return u32(cell.y) * FIELD_WIDTH + u32(cell.x);
}

fn readMask(cellIndex: u32) -> u32 {
  ${o?`if (maskValidity[maskValidityOffset + cellIndex] == 0u) { return UNKNOWN_ROI; }`:``}
  let value = mask[maskOffset + cellIndex];
  ${a===void 0?``:`if (value == ${a}u) { return UNKNOWN_ROI; }`}
  return select(OUTSIDE_ROI, INSIDE_ROI, value != 0u);
}

fn getOriginRegion(cellIndex: u32, previousRegion: u32, traceSources: bool) -> u32 {
  ${s?`
  if (!traceSources || previousRegion != NO_REGION) { return previousRegion; }
  ${u?`if (sourceValidity[sourceValidityOffset + cellIndex] == 0u) { return NO_REGION; }`:``}
  let value = sourceRegions[sourceRegionsOffset + cellIndex];
  ${c===void 0?``:`if (value == ${c}u) { return NO_REGION; }`}
  return value;`:`return NO_REGION;`}
}

${j}

fn retryBoundaryAdvance(
  anchor: vec2<i32>, position: vec2<f32>, elapsed: f32, endTime: f32, timeDirection: f32,
  timing: Timing, inverseAffine: mat2x2<f32>, initial: StepCurve
) -> StepCurve {
  var lower = elapsed;
  var upper = endTime;
  var accepted = initial;
  for (var retry = 0u; retry < MAXIMUM_BOUNDARY_RETRIES; retry += 1u) {
    let candidateEnd = lower + (upper - lower) * 0.5;
    if (candidateEnd <= lower || candidateEnd >= upper) { break; }
    let candidate = getRungeKuttaCurve(
      anchor, position, timeDirection * elapsed, timeDirection * candidateEnd,
      timeDirection * (candidateEnd - elapsed), timing, inverseAffine
    );
    if (!candidate.valid) {
      upper = candidateEnd;
      continue;
    }
    accepted = candidate;
    let path = measurePath(anchor, candidate, NO_REGION, false);
    if (!path.valid || path.outsideField || path.limitReached) { break; }
    lower = candidateEnd;
  }
  return accepted;
}

fn encodeMeasuredTime(value: f32, scaled: bool) -> u32 {
  if (!scaled) { return bitcast<u32>(value); }
  if (value >= ${2**-94}) { return bitcast<u32>(value * ${2**-32}); }
  // Encode subnormal times directly, since a floating-point multiply may flush them to zero.
  // One subnormal unit (2^-149) is 2^-117 in the scaled time domain.
  let units = value * ${2**117};
  let lower = u32(floor(units));
  let fraction = units - f32(lower);
  return lower + select(0u, 1u, fraction > 0.5 || (fraction == 0.5 && (lower & 1u) != 0u));
}

fn integrateResidenceTime(index: u32) -> TrajectoryResult {
  if (readMask(index) != INSIDE_ROI) { return invalidTrajectory(0u); }
  let timing = Timing(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let nominalStepCount = readParameter(4u);
  let stepMagnitude = abs(timing.timeStep);
  let timeDirection = sign(timing.timeStep);
  let inverseAffine = mat2x2<f32>(
    vec2<f32>(readParameter(5u), readParameter(7u)),
    vec2<f32>(readParameter(6u), readParameter(8u))
  );
  if (!isFiniteValue(stepMagnitude) || stepMagnitude < 0x1p-126 ||
      !isFiniteValue(timing.horizon) || (timing.horizon != 0.0 && timing.horizon < 0x1p-126) ||
      !isFiniteValue(nominalStepCount) || nominalStepCount != floor(nominalStepCount) ||
      nominalStepCount < select(0.0, 1.0, timing.horizon > 0.0) ||
      nominalStepCount > ${d+1}.0 ||
      !isFiniteVector(inverseAffine[0]) || !isFiniteVector(inverseAffine[1])) {
    return invalidTrajectory(0u);
  }
  ${i?`
  let sliceSpan = timing.lastSliceOffset - timing.firstSliceOffset;
  if (!isFiniteValue(sliceSpan) || sliceSpan < 0x1p-126) { return invalidTrajectory(0u); }
  `:``}
  // Keep integer cell coordinates separate, so small steps are independent of distance
  // from the grid origin, including in the bilinear velocity sampling stencils.
  var anchor = vec2<i32>(i32(index % FIELD_WIDTH), i32(index / FIELD_WIDTH));
  var position = vec2<f32>(0.5);
  let traceSources = timing.timeStep < 0.0;
  var originRegionId = getOriginRegion(index, NO_REGION, traceSources);
  let scaleMeasurements = timing.horizon < ${2**-96};
  let measurementScale = select(1.0, 4294967296.0, scaleMeasurements);
  var firstExitTime = -1.0;
  var exposureTime = 0.0;
  var exposureRoundingError = 0.0;
  var elapsed = 0.0;
  var measuredElapsed = 0.0;
  var outsideField = false;
  var traversalLimitReached = false;
  var iterationCount = 0u;
  var nominalStep = 0u;
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration += 1u) {
    if (elapsed >= timing.horizon) { break; }
    var nominalEnd = timing.horizon;
    let stepNumber = f32(nominalStep + 1u);
    if (stepNumber < nominalStepCount) {
      let beforeHorizon = bitcast<f32>(bitcast<u32>(timing.horizon) - 1u);
      nominalEnd = min(stepNumber * stepMagnitude, beforeHorizon);
    }
    var nextElapsed = nominalEnd;
    ${i?`
    let firstBoundary = timeDirection * timing.firstSliceOffset;
    let lastBoundary = timeDirection * timing.lastSliceOffset;
    if (firstBoundary > elapsed) { nextElapsed = min(nextElapsed, firstBoundary); }
    if (lastBoundary > elapsed) { nextElapsed = min(nextElapsed, lastBoundary); }`:``}
    if (nextElapsed <= elapsed) { break; }
    var curve = getRungeKuttaCurve(
      anchor, position, timeDirection * elapsed, timeDirection * nextElapsed,
      timeDirection * (nextElapsed - elapsed), timing, inverseAffine
    );
    if (curve.retryAtBoundary) {
      // Bracket a usable trial that crosses the absorbing edge. If none can be
      // resolved, continue from the largest usable prefix found within the bracket.
      curve = retryBoundaryAdvance(
        anchor, position, elapsed, nextElapsed, timeDirection, timing, inverseAffine, curve
      );
      nextElapsed = curve.endTime;
    }
    if (!curve.valid) { return invalidTrajectory(iterationCount); }
    let duration = (nextElapsed - elapsed) * measurementScale;
    let scaledElapsed = elapsed * measurementScale;
    let scaledNextElapsed = nextElapsed * measurementScale;
    let measured = measurePath(anchor, curve, originRegionId, traceSources);
    if (!measured.valid) { return invalidTrajectory(iterationCount); }
    if (firstExitTime < 0.0 && measured.firstExitFraction >= 0.0) {
      firstExitTime = min(scaledElapsed + duration * measured.firstExitFraction, scaledNextElapsed);
    }
    let insideTime = duration * min(measured.insideFraction, measured.coveredFraction);
    let nextExposure = exposureTime + insideTime;
    exposureRoundingError += getAdditionRoundingError(exposureTime, insideTime, nextExposure);
    exposureTime = nextExposure;
    originRegionId = measured.originRegionId;
    outsideField = measured.outsideField;
    traversalLimitReached = measured.limitReached;
    iterationCount += 1u;
    if (outsideField || traversalLimitReached) {
      measuredElapsed = min(scaledElapsed + duration * measured.coveredFraction, scaledNextElapsed);
      break;
    }
    let landing = getCurvePosition(curve, 1.0);
    let cellShift = floor(landing);
    anchor += vec2<i32>(cellShift);
    position = landing - cellShift;
    elapsed = nextElapsed;
    measuredElapsed = scaledNextElapsed;
    if (elapsed == nominalEnd) { nominalStep += 1u; }
  }
  let exitUnknown = firstExitTime < 0.0;
  let censored = exitUnknown && !traversalLimitReached;
  let iterationLimitReached = !outsideField && !traversalLimitReached && elapsed < timing.horizon;
  return TrajectoryResult(
    encodeMeasuredTime(select(firstExitTime, measuredElapsed, exitUnknown), scaleMeasurements),
    encodeMeasuredTime(
      select(min(exposureTime + exposureRoundingError, measuredElapsed), measuredElapsed, exitUnknown),
      scaleMeasurements
    ),
    originRegionId,
    iterationCount | ${M}u | select(0u, ${N}u, censored) |
      select(0u, ${P}u, iterationLimitReached) |
      select(0u, ${F}u, traversalLimitReached)
  );
}
`}var R=`
  let result = integrateResidenceTime(index);
  let base = trajectoryOffset + 4u * index;
  trajectory[base] = result.residenceTimeBits;
  trajectory[base + 1u] = result.exposureTimeBits;
  trajectory[base + 2u] = result.originRegionId;
  trajectory[base + 3u] = result.statusBits;
`,z=`
  parameters[parametersOffset + index] = timing[timingOffset + index];
  if (index < 4u) {
    parameters[parametersOffset + 5u + index] =
      inverseAffine[inverseAffineOffset + index];
  }
`,re=`
  let base = trajectoryOffset + 4u * index;
  let statusBits = trajectory[base + 3u];
  residenceTime[residenceTimeOffset + index] = bitcast<f32>(trajectory[base]);
  exposureTime[exposureTimeOffset + index] = bitcast<f32>(trajectory[base + 1u]);
  validity[validityOffset + index] = u32((statusBits & ${M}u) != 0u);
  censored[censoredOffset + index] = u32((statusBits & ${N}u) != 0u);
  iterationCount[iterationCountOffset + index] = statusBits & 65535u;
  iterationLimitReached[iterationLimitReachedOffset + index] =
    u32((statusBits & ${P}u) != 0u);
  traversalLimitReached[traversalLimitReachedOffset + index] =
    u32((statusBits & ${F}u) != 0u);
`,ie=`
  originRegionId[originRegionIdOffset + index] = trajectory[trajectoryOffset + 4u * index + 2u];
`,ae=`
  let sourceBase = sourceVelocityOffset + 2u * index;
  let preparedBase = preparedVelocityOffset + 2u * index;
  let valid = sourceValidity[sourceValidityOffset + index] != 0u;
  preparedVelocity[preparedBase] = select(getNaN(), sourceVelocity[sourceBase], valid);
  preparedVelocity[preparedBase + 1u] = select(getNaN(), sourceVelocity[sourceBase + 1u], valid);
`,B=`GPUResidenceTime`,V=9,H=[`iterationCount`,`iterationLimitReached`,`approximation`],oe={encodings:[`float32-relative`]},se=class{id;cellCount;estimatedCommandNodeCount;props;inverseAffine;constructor(t){let o=p(t,[`id`,`grid`,`spatialContext`,`temporalContext`,`mask`,`velocitiesStart`,`velocitiesEnd`,`sourceRegions`,`maximumIterations`,`parameters`,`output`]),l=o.id??`residence-time`,u=ee(o.grid),f=c(l,u),g=u.width*u.height;ne(l,u.coordinateReferenceSystem);let{frame:_}=m(`${l} spatialContext`,o.spatialContext,{coordinateSpaces:[`planar`],metricsByCoordinateSpace:{planar:[`none`,`native`]}});e(l,_?.unit?.degreesPerUnit===void 0&&(_?.crs===void 0||!x(_.crs)),`spatialContext.frame must identify planar linear coordinates`),e(l,o.temporalContext!=null,`temporalContext is required`),h(`${l} temporalContext`,p(o.temporalContext,[`axis`,`encoding`,`epoch`,`unit`,`timeZone`]),oe);let v=U(l,`mask`,o.mask,g),y=o.sourceRegions&&U(l,`sourceRegions`,o.sourceRegions,g),b=W(l,`velocitiesStart`,o.velocitiesStart,g),S=o.velocitiesEnd&&W(l,`velocitiesEnd`,o.velocitiesEnd,g),C=p(o.output,[`residenceTime`,`exposureTime`,`validity`,`censored`,`traversalLimitReached`,`originRegionId`,`status`]),w=C.status;e(l,!!w,`output.status is required`),n(l,w,H,e=>`output.status.${String(e)} has no writer; supported fields are ${H.join(`, `)}`);let T=Object.freeze({...C,status:p(w,H)}),E=T.status.approximation;E!==void 0&&(a(E,[`uint32`],`${l} output.status.approximation`),r(l,`output.status.approximation`,E,1)),i(l,`maximumIterations`,o.maximumIterations,0,d),e(l,!!y==!!T.originRegionId,`sourceRegions and output.originRegionId must be supplied together`),a(o.parameters,[`float32`],`${l} parameters`),e(l,o.parameters.length>=5,`parameters must contain at least 5 float32 rows`);let D=J(T),O=Y(T);for(let t of[...D,...O?[O]:[]]){let n=t.name===`iterationCount`||t.name===`iterationLimitReached`?`output.status.${t.name}`:`output.${t.name}`;a(t.view,[t.type===`f32`?`float32`:`uint32`],`${l} ${n}`),e(l,t.view.length>=g,`${n} must contain at least ${g} rows`)}let k=Object.freeze({grid:u,maximumIterations:o.maximumIterations,parameters:o.parameters,mask:v,sourceRegions:y,velocitiesStart:b,velocitiesEnd:S,output:T}),A=D.map(e=>e.view),j=O?[O.view]:[],M=E?[E]:[];te(l,K(k).filter(e=>e!==void 0),[...A,...j,...M],[{inputs:[],outputs:A},{inputs:[],outputs:j},{inputs:[],outputs:M}]),this.estimatedCommandNodeCount=4+Number(!!b.validity)+Number(!!S?.validity)+Number(!!O)+Number(!!E),s(l,this.estimatedCommandNodeCount),this.id=l,this.cellCount=g,this.props=k,this.inverseAffine=Float32Array.from(f)}getCommandNodes(e){let{id:n,cellCount:r,props:i}=this,{grid:a,mask:o,sourceRegions:s,output:c}=i,l=J(c),u=Y(c),d=c.status.approximation,p=[...K(i),...l.map(e=>e.view),u?.view,d];t(n,e,p),S(e,n,p,{inverseAffine:this.inverseAffine.byteLength,frameParameters:V*Float32Array.BYTES_PER_ELEMENT,trajectory:r*16,velocitiesStart:i.velocitiesStart.validity?r*8:0,velocitiesEnd:i.velocitiesEnd?.validity?r*8:0});let m=g(e,`${n}-inverse-affine`,this.inverseAffine),h=f(e,`${n}-frame`,`float32`,V),_=X(e,`${n}-start`,i.velocitiesStart,r),v=i.velocitiesEnd&&X(e,`${n}-end`,i.velocitiesEnd,r),x=f(e,`${n}-trajectory`,`uint32x4`,r);return[...m.nodes,y(e,{id:`${n}-pack-frame`,operation:B,invocationCount:5,bindings:[{name:`timing`,view:i.parameters,type:`f32`,access:`read`},{name:`inverseAffine`,view:m.parameters,type:`f32`,access:`read`},{name:`parameters`,view:h,type:`f32`,access:`read_write`}],body:z}),..._.node?[_.node]:[],...v?.node?[v.node]:[],y(e,{id:`${n}-integrate`,operation:B,invocationCount:r,bindings:[{name:`parameters`,view:h,type:`f32`,access:`read`},{name:`velocitiesStart`,view:_.view,type:`f32`,access:`read`},...v?[{name:`velocitiesEnd`,view:v.view,type:`f32`,access:`read`}]:[],...q(`mask`,o),...s?q(`sourceRegions`,s,`sourceValidity`):[],{name:`trajectory`,view:x,type:`u32`,access:`read_write`}],declarations:L({width:a.width,height:a.height,maximumIterations:i.maximumIterations,hasEndSlice:!!v,maskNoDataValue:o.noDataValue,hasMaskValidity:!!o.validity,hasSourceRegions:!!s,sourceNoDataValue:s?.noDataValue,hasSourceValidity:!!s?.validity}),body:R}),y(e,{id:`${n}-publish`,operation:B,invocationCount:r,bindings:[{name:`trajectory`,view:x,type:`u32`,access:`read`},...l],body:re}),...u?[y(e,{id:`${n}-publish-origin`,operation:B,invocationCount:r,bindings:[{name:`trajectory`,view:x,type:`u32`,access:`read`},u],body:ie})]:[],...d?[b(e,{id:`${n}-publish-approximation`,operation:B,view:d,type:`u32`,value:`1u`})]:[]]}};function U(t,n,r,a){let o=p(r,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]),s=p(o.storage,[`kind`,`values`]);return e(t,o.format===`uint32`&&s.kind===`buffer`,`${n} must be a uint32 buffer band`),e(t,(o.scale??1)===1&&(o.offset??0)===0,`${n}.scale and ${n}.offset must be 1 and 0`),o.noDataValue!==void 0&&i(t,`${n}.noDataValue`,o.noDataValue,0),G(t,`${n}.storage.values`,s.values,`uint32`,a),o.validity&&G(t,`${n}.validity`,o.validity,`uint32`,a),Object.freeze({...o,storage:s})}function W(e,t,n,r){let i=p(n,[`values`,`validity`]);return G(e,`${t}.values`,i.values,`float32x2`,r),i.validity&&G(e,`${t}.validity`,i.validity,`uint32`,r),i}function G(e,t,n,i,o){a(n,[i],`${e} ${t}`),r(e,t,n,o)}function K(e){return[e.parameters,e.mask.storage.values,e.mask.validity,e.velocitiesStart.values,e.velocitiesStart.validity,e.velocitiesEnd?.values,e.velocitiesEnd?.validity,e.sourceRegions?.storage.values,e.sourceRegions?.validity]}function q(e,t,n=`maskValidity`){return[{name:e,view:t.storage.values,type:`u32`,access:`read`},...t.validity?[{name:n,view:t.validity,type:`u32`,access:`read`}]:[]]}function J(e){return[{name:`residenceTime`,view:e.residenceTime,type:`f32`,access:`read_write`},{name:`exposureTime`,view:e.exposureTime,type:`f32`,access:`read_write`},{name:`validity`,view:e.validity,type:`u32`,access:`read_write`},{name:`censored`,view:e.censored,type:`u32`,access:`read_write`},{name:`iterationCount`,view:e.status.iterationCount,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:e.status.iterationLimitReached,type:`u32`,access:`read_write`},{name:`traversalLimitReached`,view:e.traversalLimitReached,type:`u32`,access:`read_write`}]}function Y(e){return e.originRegionId&&{name:`originRegionId`,view:e.originRegionId,type:`u32`,access:`read_write`}}function X(e,t,n,r){if(!n.validity)return{view:n.values};let i=f(e,`${t}-velocity`,`float32x2`,r);return{view:i,node:y(e,{id:`${t}-prepare-velocity`,operation:B,invocationCount:r,bindings:[{name:`sourceVelocity`,view:n.values,type:`f32`,access:`read`},{name:`sourceValidity`,view:n.validity,type:`u32`,access:`read`},{name:`preparedVelocity`,view:i,type:`f32`,access:`read_write`}],declarations:v,body:ae})}}var Z=72,Q=42,$=3024,ce=7,le=E({parameters:A,caption:`Color shows total time inside the mask. Move across it to compare exposure and first exit.`,createInputs(){let e=new Uint32Array($),t=new Float32Array(2*$),n=new Float32Array(2*$);for(let r=0;r<Q;r++){let i=(r+.5)/Q,a=16+6*Math.sin(Math.PI*i),o=.58+.035*Math.cos(2*Math.PI*i);for(let s=0;s<Z;s++){let c=(s+.5)/Z,l=r*Z+s,u=((c-.46)/.31)**2+((i-.5)/.39)**2<1,d=i>.24&&Math.abs(c-o)<.035;e[l]=Number(u&&!d),t[2*l]=a,n[2*l]=-a}}return{mask:e,velocitiesStart:t,velocitiesEnd:n}},build(e,t){let n=e.upload(`roi-mask`,`uint32`,t.mask),r=e.upload(`velocity-start`,`float32x2`,t.velocitiesStart),i=e.upload(`velocity-end`,`float32x2`,t.velocitiesEnd),a=e.own(new o(e.device,{id:`residence-timing`,format:`float32`,length:5})),s=e.allocate(`first-exit`,`float32`,$),c=e.allocate(`exposure`,`float32`,$),l=e.allocate(`censored`,`uint32`,$);return e.graph.add(new se({grid:{width:Z,height:Q,affine:[1,0,0,0,-1,Q],pixelInterpretation:`area`},temporalContext:{epoch:0n,unit:`second`,encoding:`float32-relative`,axis:{kind:`irregular`}},mask:{id:`roi`,format:`uint32`,storage:{kind:`buffer`,values:n.view}},velocitiesStart:{values:r.view},velocitiesEnd:{values:i.view},maximumIterations:32,parameters:a.importToGraph(e.graph),output:{residenceTime:s.view,exposureTime:c.view,validity:e.allocate(`validity`,`uint32`,$).view,censored:l.view,status:{iterationCount:e.allocate(`iterations`,`uint32`,$).view,iterationLimitReached:e.allocate(`iteration-limit`,`uint32`,$).view},traversalLimitReached:e.allocate(`traversal-limit`,`uint32`,$).view}})),{outputs:{mask:n,residence:s,exposure:c,censored:l},update:({timeHorizon:e,startTime:t})=>a.write(u({timeStep:.25,timeHorizon:e,startTime:t,sliceTimes:[0,4]}))}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.mask,columns:Z,rows:Q,range:[0,1],ramp:`grey`},{layer:`raster`,values:e.exposure,columns:Z,rows:Q,range:[0,ce]}],interaction:k(A,{kind:`time`,hint:`scrub observation time`,x:`timeHorizon`,decorate(e,t,{inputs:n,outputs:r,world:i,peek:a}){let o=[0,0,i.width,i.height],s=D(Z,Q,o,t.x,t.y),c=[{shape:`crosshair`,at:O(Z,Q,o,s.column,s.row)}];if(n.mask[s.index]===0)return{glyphs:c,readout:`Outside the release mask`};let l=a(r.residence)?.[s.index],u=a(r.exposure)?.[s.index],d=a(r.censored)?.[s.index];return l===void 0||u===void 0||d===void 0?{glyphs:c}:!Number.isFinite(l)||!Number.isFinite(u)?{glyphs:c,readout:`No usable duration`}:{glyphs:c,readout:`Exit ${d?`≥`:``}${l.toFixed(2)} s · In ${u.toFixed(2)} s`}}})});export{le as default};