import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{D as a,I as o,M as s,N as c,O as l,_ as u,j as d,v as f,w as p,x as m,y as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as ee}from"./gpu-network-noding-BYJW212j.js";import{n as te}from"./raster-grid-metadata-DO6MhI3g.js";import{t as g}from"./gpu-scan-DYqXBYCv.js";import{o as _,s as v,t as y,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{r as C}from"./raster-storage-preflight-7PdhsIKy.js";import{n as w,t as T}from"./philox-random-CF1QEW4n.js";import{t as E}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{l as D}from"./raster-grid-004g_EJ0.js";import{t as O}from"./gpu-raster-grid-Czdi1kaA.js";import{n as k}from"./define-run-CmSjKmXo.js";import{a as ne}from"./pointer-overlay-BrluZLp7.js";import{o as re,s as A}from"./labels-DCti69jO.js";import{tc as j}from"./entry-preview-BpX85BBF.js";var M=`tensor-street-tracing`,ie=`GPUTensorFieldStreetTracing`,N=0xe8d4a51000,P=1e6,F=1e-20,I=1024,L=2**-21,R=15e37;function z(t,n,r=new Float32Array(12)){let i=M;e(i,r.length>=12,`destination must hold at least 12 float32 words`);let a=U(i,n,t.localOrigin),o=Math.fround(t.stepLength),s=Math.fround(t.separationDistance),c=t.maximumSlope??1,l=t.terrainWeight??0,u=t.seedJitter??1,d=Math.fround(N);return m(i,`stepLength`,o,0,d),e(i,o>0&&o*V(a)<=.5,`stepLength must be positive and at most 0.5 / maximum inverse-affine row norm`),m(i,`separationDistance`,s,0,d),e(i,s>0,`separationDistance must be positive in float32`),e(i,Math.hypot(...H(a,n))*L<=s/8,`localOrigin must bound float32 coordinate error to at most separationDistance / 8`),m(i,`maximumSlope`,c,0,P),m(i,`terrainWeight`,l,0,P),m(i,`seedJitter`,u,0,1),r.set(a),r[7]=u,r.set([o,s,c,l],8),r}function B(t,n=new Float32Array(t.length*8)){let r=M;u(r,`elements length`,t.length,0,64);let i=t.length*8;e(r,n.length>=i,`destination must hold at least ${i} basis words`);for(let[i,a]of t.entries()){let{center:t,kind:o}=a,s=a.weight??1,c=a.decay??0,l=`elements[${i}]`;e(r,o===`grid`||o===`radial`,`${l}.kind must be grid or radial`),e(r,t.length===2,`${l}.center must contain two coordinates`),m(r,`${l}.center[0]`,t[0],-0xe8d4a51000,N),m(r,`${l}.center[1]`,t[1],-0xe8d4a51000,N),m(r,`${l}.weight`,s,0,P),m(r,`${l}.decay`,c,0,P);let u=o===`grid`?a.angle:0;m(r,`${l}.angle`,u),n.set([t[0],t[1],Math.cos(2*u),Math.sin(2*u),s,c,Number(o===`radial`),0],i*8)}return n}function V(e){return Math.max(Math.hypot(e[5]/e[6],e[3]/e[6]),Math.hypot(e[4]/e[6],e[2]/e[6]))}function H(e,t){let[n,r,i,a,o,s]=e;return[Math.abs(n)+t.width*Math.abs(i)+t.height*Math.abs(a),Math.abs(r)+t.width*Math.abs(o)+t.height*Math.abs(s)]}function U(t,n,r){let{parameterValues:i}=D(t,{grid:n,localOrigin:r,cellSizeMode:`uniform`}),[,,a,o,s,c,u]=i;e(t,Math.abs(u)>=1e-20&&Math.max(Math.hypot(a,s),Math.hypot(o,c))*V(i)<=1024,`grid.affine must have absolute float32 determinant >= ${F} and maximum axis norm times inverse row norm <= ${I}`);let d=Math.max(...H(i,n));return l(t,`grid.affine local coordinate bound`,d,Math.fround(N)),i}var ae=`
${x}
fn finiteVector(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
fn parameter(word: u32) -> f32 {
  return settings[settingsOffset + word];
}
fn columnAxis() -> vec2f { return vec2f(parameter(2u), parameter(4u)); }
fn rowAxis() -> vec2f { return vec2f(parameter(3u), parameter(5u)); }
fn affineExtent() -> vec2f {
  return abs(vec2f(parameter(0u), parameter(1u))) +
    abs(columnAxis()) * f32(WIDTH) + abs(rowAxis()) * f32(HEIGHT);
}
fn coordinateError() -> f32 {
  return length(affineExtent()) * ${b(L)};
}
fn inverseColumn() -> vec2f { return vec2f(parameter(5u), -parameter(3u)) / parameter(6u); }
fn inverseRow() -> vec2f { return vec2f(-parameter(4u), parameter(2u)) / parameter(6u); }
fn pixelToWorld(position: vec2f) -> vec2f {
  let pixel = position + vec2f(PIXEL_SHIFT);
  return vec2f(parameter(0u), parameter(1u)) + columnAxis() * pixel.x + rowAxis() * pixel.y;
}
`,oe=`
${E}
fn majorDirection(tensor: vec2f) -> vec2f {
  if (!finiteVector(tensor) || all(tensor == vec2f(0.0))) { return vec2f(0.0); }
  // The major eigenvector of T is the minor eigenvector of -T.
  return getSmallestSymmetricEigen2(-tensor.x, -tensor.y, tensor.x).vector;
}
fn perpendicular(direction: vec2f) -> vec2f { return vec2f(-direction.y, direction.x); }
`;function se({grid:e}){return`
const WIDTH: u32 = ${e.width}u;
const HEIGHT: u32 = ${e.height}u;
const PIXEL_SHIFT: f32 = ${e.pixelInterpretation===`point`?`-0.5`:`0.0`};
`}function ce(e){let t=(e.basis?.length??0)/8;return`
const MAXIMUM_COORDINATE: f32 = ${b(N)};
const MAXIMUM_WEIGHT: f32 = ${b(P)};
const GRID_DIRECTION_NORM_TOLERANCE: f32 = 0.000001;
fn bounded(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
fn validParameters() -> bool {
  let origin = vec2f(parameter(0u), parameter(1u));
  let column = columnAxis();
  let row = rowAxis();
  let determinant = parameter(6u);
  if (!finiteVector(origin) || !finiteVector(column) || !finiteVector(row) ||
      !isFiniteValue(determinant) ||
      abs(determinant) < ${b(F)}) { return false; }
  let expectedDeterminant = column.x * row.y - row.x * column.y;
  if (!isFiniteValue(expectedDeterminant) ||
      abs(determinant - expectedDeterminant) > abs(determinant) * 0.00025) { return false; }
  let inverseNorm = max(length(inverseColumn()), length(inverseRow()));
  let conditionNumber = max(length(column), length(row)) * inverseNorm;
  let extent = affineExtent();
  let stepLength = parameter(8u);
  let separation = parameter(9u);
  let tolerance = snapTolerance[snapToleranceOffset];
  return finiteVector(extent) && all(extent <= vec2f(MAXIMUM_COORDINATE)) &&
    bounded(conditionNumber, 0.0, ${b(I)}) &&
    bounded(stepLength, 0.0, MAXIMUM_COORDINATE) && stepLength > 0.0 && stepLength * inverseNorm <= 0.5 &&
    bounded(separation, 0.0, MAXIMUM_COORDINATE) && separation > 0.0 && bounded(parameter(7u), 0.0, 1.0) &&
    coordinateError() <= separation / 8.0 &&
    bounded(parameter(10u), 0.0, MAXIMUM_WEIGHT) && bounded(parameter(11u), 0.0, MAXIMUM_WEIGHT) &&
    bounded(tolerance, 0.0, MAXIMUM_COORDINATE)
    ${e.elevation?``:`&& parameter(11u) == 0.0`};
}
fn validBasis() -> bool {
  ${e.basis?`
  for (var element = 0u; element < ${t}u; element++) {
    let base = basisOffset + 8u * element;
    if (!bounded(basis[base], -MAXIMUM_COORDINATE, MAXIMUM_COORDINATE) ||
        !bounded(basis[base + 1u], -MAXIMUM_COORDINATE, MAXIMUM_COORDINATE) ||
        !bounded(basis[base + 2u], -1.0, 1.0) || !bounded(basis[base + 3u], -1.0, 1.0) ||
        !bounded(basis[base + 4u], 0.0, MAXIMUM_WEIGHT) ||
        !bounded(basis[base + 5u], 0.0, MAXIMUM_WEIGHT) || !isFiniteValue(basis[base + 6u]) ||
        (basis[base + 6u] != 0.0 && basis[base + 6u] != 1.0)) { return false; }
    let direction = vec2f(basis[base + 2u], basis[base + 3u]);
    if (basis[base + 6u] == 0.0 && abs(dot(direction, direction) - 1.0) > GRID_DIRECTION_NORM_TOLERANCE) {
      return false;
    }
  }`:``}
  return true;
}
`}function le(e){let{elevation:t,waterMask:n}=e,r=(e.basis?.length??0)/8,i=t?.noDataValue;return`
fn cellIndex(cell: vec2u) -> u32 { return cell.y * WIDTH + cell.x; }
fn doubledDirection(direction: vec2f) -> vec2f {
  return vec2f(direction.x * direction.x - direction.y * direction.y, 2.0 * direction.x * direction.y);
}
${t?`
fn readHeight(cell: vec2u) -> vec2f {
  let cellRow = cellIndex(cell);
  let raw = elevations[elevationsOffset + cellRow];
  let value = raw * ${b(t.scale??1)} + ${b(t.offset??0)};
  if (!isFiniteValue(raw) || abs(raw) > ${b(R)}
      || !isFiniteValue(value)
      ${t.validity?`|| heightValidity[heightValidityOffset + cellRow] == 0u`:``}
      ${i!==void 0&&!Number.isNaN(i)?`|| raw == ${b(i)}`:``}) {
    return vec2f(0.0);
  }
  return vec2f(raw, 1.0);
}
fn terrainGradient(cell: vec2u) -> vec3f {
  let center = readHeight(cell);
  if (center.y == 0.0) { return vec3f(0.0); }
  let west = vec2u(max(cell.x, 1u) - 1u, cell.y);
  let east = vec2u(min(cell.x + 1u, WIDTH - 1u), cell.y);
  let earlier = vec2u(cell.x, max(cell.y, 1u) - 1u);
  let later = vec2u(cell.x, min(cell.y + 1u, HEIGHT - 1u));
  let westHeight = readHeight(west);
  let eastHeight = readHeight(east);
  let earlierHeight = readHeight(earlier);
  let laterHeight = readHeight(later);
  if (westHeight.y * eastHeight.y * earlierHeight.y * laterHeight.y == 0.0) {
    return vec3f(0.0);
  }
  let scale = ${b(t.scale??1)};
  if (scale == 0.0) { return vec3f(0.0, 0.0, 1.0); }
  // Calibration offset cancels, so differencing the raw values retains small slopes.
  let columnDerivative = (eastHeight.x - westHeight.x) * (scale / f32(max(east.x - west.x, 1u)));
  let rowDerivative = (laterHeight.x - earlierHeight.x) * (scale / f32(max(later.y - earlier.y, 1u)));
  return vec3f(columnDerivative * inverseColumn() + rowDerivative * inverseRow(), 1.0);
}
`:``}
fn evaluateCell(index: u32) -> vec3f {
  if (state[stateOffset] == 0u) { return vec3f(0.0); }
  ${n?`
  let water = waterCells[waterCellsOffset + index];
  if (water != 0u
      ${n.validity?`|| waterValidity[waterValidityOffset + index] == 0u`:``}
      ${n.noDataValue===void 0?``:`|| water == ${n.noDataValue}u`}) {
    return vec3f(0.0);
  }`:``}
  let cell = vec2u(index % WIDTH, index / WIDTH);
  var tensor = vec2f(0.0);
  ${t?`
  let terrain = terrainGradient(cell);
  let gradient = terrain.xy;
  if (terrain.z == 0.0 || !finiteVector(gradient)) { return vec3f(0.0); }
  let slope = length(gradient);
  if (!isFiniteValue(slope) || slope > parameter(10u)) { return vec3f(0.0); }
  if (slope > 0.0) {
    // Rotate the major axis a quarter turn from the gradient. Doubling the angle negates the tensor.
    tensor = -doubledDirection(gradient / slope) * (slope * parameter(11u));
  }`:``}
  ${e.basis?`
  let world = pixelToWorld(vec2f(cell) + vec2f(0.5));
  for (var element = 0u; element < ${r}u; element++) {
    let base = basisOffset + 8u * element;
    let delta = world - vec2f(basis[base], basis[base + 1u]);
    let scaledDelta = sqrt(basis[base + 5u]) * delta;
    var component = vec2f(basis[base + 2u], basis[base + 3u]);
    if (basis[base + 6u] == 1.0) { component = -doubledDirection(delta); }
    tensor += component * (basis[base + 4u] * exp(-dot(scaledDelta, scaledDelta)));
  }`:``}
  if (!finiteVector(tensor)) { return vec3f(0.0); }
  return vec3f(tensor, 1.0);
}
`}function ue(e){return`
const STEPS_PER_DIRECTION: u32 = ${e.stepsPerDirection}u;
const PATH_STRIDE: u32 = 2u * STEPS_PER_DIRECTION + 1u;
const SPAN_STRIDE: u32 = 5u;
const UNDECIDED: u32 = 0u;
const ACCEPTED: u32 = 1u;
const REJECTED: u32 = 2u;
fn readCandidate(slot: u32) -> vec2f {
  let component = candidatesOffset + 2u * slot;
  return vec2f(candidates[component], candidates[component + 1u]);
}
`}function de(e){return`
${w}
const SEED_COLUMNS: u32 = ${e.seedColumns}u;
const SEED_ROWS: u32 = ${e.seedRows}u;
fn readCell(cell: vec2u) -> vec3f {
  let word = fieldOffset + 3u * (cell.y * WIDTH + cell.x);
  return vec3f(field[word], field[word + 1u], field[word + 2u]);
}
fn inside(position: vec2f) -> bool {
  return finiteVector(position) && all(position >= vec2f(0.0)) &&
    all(position < vec2f(f32(WIDTH), f32(HEIGHT)));
}
fn allowedSegment(first: vec2f, second: vec2f) -> bool {
  if (!inside(first) || !inside(second)) { return false; }
  let lower = vec2u(floor(min(first, second)));
  let upper = vec2u(floor(max(first, second)));
  // Inverse-affine row norms bound a requested step to half a pixel in either axis.
  if (any(upper - lower > vec2u(1u))) { return false; }
  for (var row = lower.y; row <= upper.y; row++) {
    for (var column = lower.x; column <= upper.x; column++) {
      if (readCell(vec2u(column, row)).z == 0.0) { return false; }
    }
  }
  return true;
}
// The positive normalization for usable taps changes neither the directions nor the zeros.
// Its omission leaves a bilinear numerator on each patch between sample centers.
fn sampleTensorNumerator(position: vec2f) -> vec2f {
  let last = vec2u(WIDTH - 1u, HEIGHT - 1u);
  let center = clamp(position - vec2f(0.5), vec2f(0.0), vec2f(last));
  let lower = vec2u(floor(center));
  let fraction = center - vec2f(lower);
  var total = vec2f(0.0);
  for (var corner = 0u; corner < 4u; corner++) {
    let offset = vec2u(corner & 1u, corner >> 1u);
    let weight = select(vec2f(1.0) - fraction, fraction, offset != vec2u(0u));
    let value = readCell(min(lower + offset, last));
    let combined = weight.x * weight.y * value.z;
    total += combined * value.xy;
  }
  return total;
}
fn sampleTensor(position: vec2f) -> vec2f {
  if (!inside(position) || readCell(vec2u(floor(position))).z == 0.0) { return vec2f(0.0); }
  return sampleTensorNumerator(position);
}

const TENSOR_SUBDIVISION_DEPTH: u32 = 8u;
struct TensorPatch {
  first: vec2f,
  control: vec2f,
  last: vec2f,
  depth: u32,
}
fn tensorPatchMayVanish(first: vec2f, middle: vec2f, last: vec2f) -> bool {
  let extent = max(max(abs(first), abs(middle)), abs(last));
  let magnitude = max(extent.x, extent.y);
  if (magnitude == 0.0) { return true; }
  let tolerance = vec2f(0.000004 * magnitude);
  // Along a straight segment, a bilinear tensor numerator is a quadratic. These
  // three Bernstein controls bound both components over the entire subsegment.
  var pending: array<TensorPatch, TENSOR_SUBDIVISION_DEPTH + 1u>;
  pending[0] = TensorPatch(first, 2.0 * middle - 0.5 * (first + last), last, 0u);
  var count = 1u;
  for (var inspection = 0u; inspection < (2u << TENSOR_SUBDIVISION_DEPTH) - 1u; inspection++) {
    if (count == 0u) { return false; }
    count--;
    let interval = pending[count];
    let lower = min(interval.first, min(interval.control, interval.last));
    let upper = max(interval.first, max(interval.control, interval.last));
    if (any(lower > tolerance) || any(upper < -tolerance)) { continue; }
    if (interval.depth == TENSOR_SUBDIVISION_DEPTH) { return true; }
    let leftControl = 0.5 * (interval.first + interval.control);
    let rightControl = 0.5 * (interval.control + interval.last);
    let split = 0.5 * (leftControl + rightControl);
    pending[count] = TensorPatch(split, rightControl, interval.last, interval.depth + 1u);
    pending[count + 1u] = TensorPatch(interval.first, leftControl, split, interval.depth + 1u);
    count += 2u;
  }
  return count != 0u;
}
fn patchMayVanish(start: vec2f, difference: vec2f, lower: f32, upper: f32) -> bool {
  if (lower >= upper) { return false; }
  return tensorPatchMayVanish(
    sampleTensorNumerator(start + difference * lower),
    sampleTensorNumerator(start + difference * (0.5 * (lower + upper))),
    sampleTensorNumerator(start + difference * upper)
  );
}
fn knotFraction(first: f32, last: f32) -> f32 {
  if (first == last) { return 1.0; }
  let knot = floor(min(first, last) - 0.5) + 1.5;
  let fraction = (knot - first) / (last - first);
  return select(1.0, fraction, fraction > 0.0 && fraction < 1.0);
}
fn segmentMayVanish(first: vec2f, last: vec2f) -> bool {
  // A step or closure spans less than one pixel per axis, hence at most two knots.
  let columnKnot = knotFraction(first.x, last.x);
  let rowKnot = knotFraction(first.y, last.y);
  let earlier = min(columnKnot, rowKnot);
  let later = max(columnKnot, rowKnot);
  let difference = last - first;
  return patchMayVanish(first, difference, 0.0, earlier) ||
    patchMayVanish(first, difference, earlier, later) ||
    patchMayVanish(first, difference, later, 1.0);
}
fn alignDirection(position: vec2f, family: u32, previous: vec2f) -> vec2f {
  let direction = majorDirection(sampleTensor(position));
  let oriented = select(direction, perpendicular(direction), family == 1u);
  return select(oriented, -oriented, dot(oriented, previous) < 0.0);
}
fn pixelDisplacement(direction: vec2f) -> vec2f {
  let planar = direction * parameter(8u);
  return vec2f(dot(inverseColumn(), planar), dot(inverseRow(), planar));
}
fn writeCandidate(slot: u32, point: vec2f) {
  let component = candidatesOffset + 2u * slot;
  candidates[component] = point.x;
  candidates[component + 1u] = point.y;
}
const TRACE_WALKING: u32 = 0u;
const TRACE_STOPPED: u32 = 1u;
const TRACE_CLOSED: u32 = 2u;
const MINIMUM_CLOSURE_STEPS: u32 = 6u;
const CLOSURE_DISTANCE_IN_STEPS: f32 = 1.05;
struct TraceArm {
  position: vec2f,
  direction: vec2f,
  steps: u32,
  mode: u32,
}
fn advanceArm(
  arm: TraceArm, other: TraceArm, family: u32, centerSlot: u32, sign: i32
) -> TraceArm {
  if (arm.mode != TRACE_WALKING || arm.steps == STEPS_PER_DIRECTION) { return arm; }
  let stopped = TraceArm(arm.position, arm.direction, arm.steps, TRACE_STOPPED);
  let first = alignDirection(arm.position, family, arm.direction);
  if (all(first == vec2f(0.0))) { return stopped; }
  let midpoint = arm.position + 0.5 * pixelDisplacement(first);
  if (!allowedSegment(arm.position, midpoint) || segmentMayVanish(arm.position, midpoint)) {
    return stopped;
  }
  let middle = alignDirection(midpoint, family, first);
  if (all(middle == vec2f(0.0))) { return stopped; }

  var next = arm.position + pixelDisplacement(middle);
  var mode = TRACE_WALKING;
  let gap = other.position - arm.position;
  let planarGap = columnAxis() * gap.x + rowAxis() * gap.y;
  let distance = length(planarGap);
  // Wait until the tips have separated, then connect approaching opposite tangents.
  // Write the other tip verbatim so the retained ring closes with identical endpoints.
  if (arm.steps + other.steps >= MINIMUM_CLOSURE_STEPS && distance > 0.0 &&
      distance <= CLOSURE_DISTANCE_IN_STEPS * parameter(8u) &&
      dot(middle, planarGap) > 0.5 * distance && dot(middle, other.direction) < -0.5 &&
      allowedSegment(arm.position, other.position) && !segmentMayVanish(arm.position, other.position)) {
    next = other.position;
    mode = TRACE_CLOSED;
  }
  if (!allowedSegment(arm.position, next) || segmentMayVanish(arm.position, next) ||
      all(pixelToWorld(arm.position) == pixelToWorld(next))) {
    return stopped;
  }
  let steps = arm.steps + 1u;
  writeCandidate(u32(i32(centerSlot) + sign * i32(steps)), next);
  return TraceArm(next, middle, steps, select(mode, TRACE_STOPPED, mode != TRACE_CLOSED && steps == STEPS_PER_DIRECTION));
}
fn traceSeed(index: u32) {
  let spanBase = spansOffset + SPAN_STRIDE * index;
  spans[spanBase] = 0u;
  spans[spanBase + 1u] = 0u;
  spans[spanBase + 2u] = 0u;
  spans[spanBase + 3u] = 0u;
  spans[spanBase + 4u] = REJECTED;
  if (atomicLoad(&state[stateOffset]) == 0u) { return; }
  let seedIndex = index / 2u;
  let family = index % 2u;
  let draw = philox4x32(vec4u(seedIndex, 0u, 0u, 0u),
    vec2u(seedWord[seedWordOffset], ${T.streamlinesJitter.id}u));
  let jitter = mix(vec2f(0.5), vec2f(philoxOpenUnitFloat(draw.x), philoxOpenUnitFloat(draw.y)), parameter(7u));
  let lattice = vec2f(f32(seedIndex % SEED_COLUMNS), f32(seedIndex / SEED_COLUMNS));
  let start = (lattice + jitter) * vec2f(f32(WIDTH) / f32(SEED_COLUMNS), f32(HEIGHT) / f32(SEED_ROWS));
  let direction = alignDirection(start, family, vec2f(0.0));
  if (all(direction == vec2f(0.0))) { return; }
  let centerSlot = index * PATH_STRIDE + STEPS_PER_DIRECTION;
  writeCandidate(centerSlot, start);
  var backward = TraceArm(start, -direction, 0u, TRACE_WALKING);
  var forward = TraceArm(start, direction, 0u, TRACE_WALKING);
  for (var increment = 0u; increment < STEPS_PER_DIRECTION; increment++) {
    backward = advanceArm(backward, forward, family, centerSlot, -1);
    if (backward.mode == TRACE_CLOSED) { break; }
    forward = advanceArm(forward, backward, family, centerSlot, 1);
    if (forward.mode == TRACE_CLOSED || (backward.mode == TRACE_STOPPED && forward.mode == TRACE_STOPPED)) {
      break;
    }
  }
  if (backward.steps + forward.steps == 0u) { return; }
  spans[spanBase] = backward.steps;
  spans[spanBase + 1u] = forward.steps;
  spans[spanBase + 4u] = UNDECIDED;
  keys[keysOffset + index] = ((draw.z >> 16u) << 16u) | (0xffffu - seedIndex);
  atomicOr(&state[stateOffset + 2u], 1u);
}
`}var fe=`
struct CellBounds { lower: vec2u, upper: vec2u, }
fn getCellBounds(first: vec2f, second: vec2f) -> CellBounds {
  let rowNorms = vec2f(length(inverseColumn()), length(inverseRow()));
  let separation = parameter(9u) + 2.0 * coordinateError();
  // The packed determinant can differ from the affine's exact determinant. Cover the
  // validation tolerance before transforming the enlarged world-space separation.
  let radius = (0.5005 * separation) * rowNorms;
  let pitch = max(1.0, 2.0 * max(radius.x, radius.y));
  let last = vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u));
  // One small pixel-space halo accounts for a few float32 ulps at the maximum grid axis.
  let halo = radius + vec2f(0.002);
  let lower = clamp(floor((min(first, second) - halo) / pitch), vec2f(0.0), last);
  let upper = clamp(floor((max(first, second) + halo) / pitch), vec2f(0.0), last);
  return CellBounds(vec2u(lower), vec2u(upper));
}
fn occupancyCell(family: u32, column: u32, row: u32) -> u32 {
  return (family * HEIGHT + row) * WIDTH + column;
}
`,pe=`
fn canReserve(bounds: CellBounds, family: u32) -> bool {
  for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
    for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
      if (occupied[occupiedOffset + occupancyCell(family, column, row)] != 0u) { return false; }
    }
  }
  return true;
}
fn claimLine(index: u32) {
  let spanBase = spansOffset + index * SPAN_STRIDE;
  if (spans[spanBase + 4u] != UNDECIDED) { return; }
  let centerSlot = index * PATH_STRIDE + STEPS_PER_DIRECTION;
  let center = readCandidate(centerSlot);
  let family = index % 2u;
  if (!canReserve(getCellBounds(center, center), family)) {
    spans[spanBase + 4u] = REJECTED;
    return;
  }
  var backward = 0u;
  for (var distance = 0u; distance < STEPS_PER_DIRECTION; distance++) {
    if (distance >= spans[spanBase]) { break; }
    let slot = centerSlot - distance;
    if (!canReserve(getCellBounds(readCandidate(slot - 1u), readCandidate(slot)), family)) { break; }
    backward++;
  }
  var forward = 0u;
  for (var distance = 0u; distance < STEPS_PER_DIRECTION; distance++) {
    if (distance >= spans[spanBase + 1u]) { break; }
    let slot = centerSlot + distance;
    if (!canReserve(getCellBounds(readCandidate(slot), readCandidate(slot + 1u)), family)) { break; }
    forward++;
  }
  if (backward + forward == 0u) {
    spans[spanBase + 4u] = REJECTED;
    return;
  }
  spans[spanBase + 2u] = backward;
  spans[spanBase + 3u] = forward;
  let key = keys[keysOffset + index];
  let first = centerSlot - backward;
  let last = centerSlot + forward;
  for (var segment = 0u; segment < PATH_STRIDE - 1u; segment++) {
    let slot = first + segment;
    if (slot >= last) { break; }
    let bounds = getCellBounds(readCandidate(slot), readCandidate(slot + 1u));
    for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
      for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
        atomicMax(&claims[claimsOffset + occupancyCell(family, column, row)], key);
      }
    }
  }
}
`,me=`
fn decideLine(index: u32) {
  let spanBase = spansOffset + index * SPAN_STRIDE;
  if (spans[spanBase + 4u] != UNDECIDED) { return; }
  let centerSlot = index * PATH_STRIDE + STEPS_PER_DIRECTION;
  let first = centerSlot - spans[spanBase + 2u];
  let last = centerSlot + spans[spanBase + 3u];
  let key = keys[keysOffset + index];
  let family = index % 2u;
  for (var segment = 0u; segment < PATH_STRIDE - 1u; segment++) {
    let slot = first + segment;
    if (slot >= last) { break; }
    let bounds = getCellBounds(readCandidate(slot), readCandidate(slot + 1u));
    for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
      for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
        if (claims[claimsOffset + occupancyCell(family, column, row)] != key) {
          atomicOr(&state[stateOffset + 2u], 1u);
          return;
        }
      }
    }
  }
  // Accepted lines of this family claimed disjoint cells. Multiple visits within this invocation
  // may write the same cell, but no two invocations can write it.
  spans[spanBase + 4u] = ACCEPTED;
  for (var segment = 0u; segment < PATH_STRIDE - 1u; segment++) {
    let slot = first + segment;
    if (slot >= last) { break; }
    let bounds = getCellBounds(readCandidate(slot), readCandidate(slot + 1u));
    for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
      for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
        occupied[occupiedOffset + occupancyCell(family, column, row)] = 1u;
      }
    }
  }
}
`;function W(e,t,n,i,a){let{output:o,elevation:s,waterMask:c}=n,l=n.grid.width*n.grid.height,u=2*n.seedColumns*n.seedRows,d=u*(2*n.stepsPerDirection+1),f=2*l,p=ie;C(e,t,[n.parameters,n.seed,n.basis,n.snapTolerance,s?.storage.values,s?.validity,c?.storage.values,c?.validity,o.eigenvectors,o.positions,o.lines.ids,o.lineOffsets,o.positionCount,...Object.values(o.lines.status),...Object.values(o.status)],{field:12*l,candidates:8*d,spans:4*u*5,occupancy:4*f});let m=a.getCommandNodes(e),h=(n,i)=>r(e,`${t}-${n}`,`uint32`,i),ee=h(`state`,4),te=h(`spans`,u*5),b=h(`keys`,u),x=h(`claims`,f),w=h(`occupied`,f),T=h(`point-counts`,u),E=h(`point-offsets`,u),D=h(`line-flags`,u),O=h(`line-ranks`,u),k=h(`published-counts`,2),ne=r(e,`${t}-field`,`float32x3`,l),re=r(e,`${t}-candidates`,`float32x2`,d),A=_(e,{id:`${t}-indirect`,operation:p,shapes:[[f],[u]]}),j=[],M=(n,r)=>v(e,{id:`${t}-${n}`,operation:p,variant:n.replace(/-\d+$/,``),...r}),N=se(n)+ae,P=ue(n),F=N+P+fe,I={name:`settings`,view:n.parameters,type:`f32`,access:`read`},L={name:`state`,view:ee,type:`u32`,access:`read`},R={...L,access:`read_write`,type:`atomic<u32>`},z={name:`spans`,view:te,type:`u32`,access:`read`},B={name:`candidates`,view:re,type:`f32`,access:`read`},V={name:`keys`,view:b,type:`u32`,access:`read`},H={name:`field`,view:ne,type:`f32`,access:`read`},U={name:`occupied`,view:w,type:`u32`,access:`read`},W={name:`claims`,view:x,type:`u32`,access:`read`},G=n.basis?[{name:`basis`,view:n.basis,type:`f32`,access:`read`}]:[],K=[];s&&(K.push({name:`elevations`,view:s.storage.values,type:`f32`,access:`read`}),s.validity&&K.push({name:`heightValidity`,view:s.validity,type:`u32`,access:`read`})),c&&(K.push({name:`waterCells`,view:c.storage.values,type:`u32`,access:`read`}),c.validity&&K.push({name:`waterValidity`,view:c.validity,type:`u32`,access:`read`})),j.push(M(`initialize`,{invocationCount:1,bindings:[I,...G,{...L,access:`read_write`},{name:`snapTolerance`,view:n.snapTolerance,type:`f32`,access:`read`}],declarations:N+ce(n),body:`
  state[stateOffset] = u32(validParameters() && validBasis());
  state[stateOffset + 1u] = 0u;
  state[stateOffset + 2u] = 0u;
  state[stateOffset + 3u] = 0u;`}),M(`tensor-field`,{invocationCount:l,bindings:[I,L,...G,...K,{...H,access:`read_write`}],declarations:N+le(n),body:`
  let tensor = evaluateCell(index);
  let base = fieldOffset + 3u * index;
  field[base] = tensor.x;
  field[base + 1u] = tensor.y;
  field[base + 2u] = tensor.z;`})),o.eigenvectors&&j.push(M(`eigenvectors`,{invocationCount:l,bindings:[H,I,{name:`vectors`,view:o.eigenvectors,type:`f32`,access:`read_write`}],declarations:N+oe+S,body:`
  let sourceWord = fieldOffset + index * 3u;
  let base = vectorsOffset + index * 4u;
  let major = majorDirection(vec2f(field[sourceWord], field[sourceWord + 1u]));
  let directions = select(vec4f(major, perpendicular(major)),
    vec4f(getNaN()), all(major == vec2f(0.0)));
  vectors[base] = directions.x;
  vectors[base + 1u] = directions.y;
  vectors[base + 2u] = directions.z;
  vectors[base + 3u] = directions.w;`})),j.push(y(e,{id:`${t}-reset-occupied`,operation:p,view:w,type:`u32`,value:`0u`}),M(`trace-seeds`,{invocationCount:u,bindings:[I,R,H,{...B,access:`read_write`},{...z,access:`read_write`},{...V,access:`read_write`},{name:`seedWord`,view:n.seed,type:`u32`,access:`read`}],declarations:N+oe+P+de(n),body:`traceSeed(index);`}));let q=(e,t)=>M(e,{invocationCount:1,bindings:[{...L,access:`read_write`},A.binding],body:`
  ${t?`state[stateOffset + 1u] += u32(dispatch[dispatchOffset] != 0u);`:``}
  let pending = state[stateOffset + 2u];
  state[stateOffset + 3u] = pending;
  state[stateOffset + 2u] = 0u;
  ${A.armWGSL}
  if (pending == 0u) { ${A.disarmWGSL} }`});j.push(q(`arm-gate`,!1));for(let e=0;e<i;e++)j.push(M(`clear-claims-${e}`,{invocationCount:f,...A.getGate(0),bindings:[{...W,access:`read_write`}],body:`claims[claimsOffset + index] = 0u;`}),M(`claim-${e}`,{invocationCount:u,...A.getGate(1),bindings:[I,B,V,U,{...z,access:`read_write`},{...W,type:`atomic<u32>`,access:`read_write`}],declarations:F+pe,body:`claimLine(index);`}),M(`decide-${e}`,{invocationCount:u,...A.getGate(1),bindings:[I,B,V,W,R,{...z,access:`read_write`},{...U,access:`read_write`}],declarations:F+me,body:`decideLine(index);`}),q(`advance-gate-${e}`,!0));j.push(M(`measure-lines`,{invocationCount:u,bindings:[z,{name:`pointSizes`,view:T,type:`u32`,access:`read_write`},{name:`lineFlags`,view:D,type:`u32`,access:`read_write`}],body:`
  let spanBase = spansOffset + 5u * index;
  let accepted = spans[spanBase + 4u] == 1u;
  lineFlags[lineFlagsOffset + index] = u32(accepted);
  pointSizes[pointSizesOffset + index] = select(0u, 1u + spans[spanBase + 2u] + spans[spanBase + 3u], accepted);`}),...new g({id:`${t}-point-scan`,input:T,output:E,mode:`exclusive`}).getCommandNodes(e),...new g({id:`${t}-line-scan`,input:D,output:O,mode:`inclusive`}).getCommandNodes(e),y(e,{id:`${t}-reset-publication`,operation:p,view:k,type:`u32`,value:`0u`}));let J=`
fn outputLine(slot: u32) -> u32 {
  let size = pointSizes[pointSizesOffset + slot];
  if (size == 0u) { return 0xffffffffu; }
  let rank = lineRanks[lineRanksOffset + slot] - 1u;
  let end = pointOffsets[pointOffsetsOffset + slot] + size;
  if (rank >= ${o.lines.ids.length}u || end > ${o.positions.length}u) { return 0xffffffffu; }
  return rank;
}`,Y=[{name:`pointSizes`,view:T,type:`u32`,access:`read`},{name:`pointOffsets`,view:E,type:`u32`,access:`read`},{name:`lineRanks`,view:O,type:`u32`,access:`read`}];return j.push(M(`publish-positions`,{invocationCount:u,bindings:[...Y,I,B,z,{name:`positions`,view:o.positions,type:`f32`,access:`read_write`}],declarations:N+P+J,body:`
  if (outputLine(index) == 0xffffffffu) { return; }
  let spanBase = spansOffset + index * SPAN_STRIDE;
  let first = index * PATH_STRIDE + STEPS_PER_DIRECTION - spans[spanBase + 2u];
  let positionStart = pointOffsets[pointOffsetsOffset + index];
  let size = pointSizes[pointSizesOffset + index];
  for (var vertex = 0u; vertex < PATH_STRIDE; vertex++) {
    if (vertex >= size) { break; }
    let world = pixelToWorld(readCandidate(first + vertex));
    let destination = positionsOffset + 2u * (positionStart + vertex);
    positions[destination] = world.x;
    positions[destination + 1u] = world.y;
  }`}),M(`publish-lines`,{invocationCount:u,bindings:[...Y,{name:`lineIds`,view:o.lines.ids,type:`u32`,access:`read_write`},{name:`lineOffsets`,view:o.lineOffsets,type:`u32`,access:`read_write`},{name:`published`,view:k,type:`atomic<u32>`,access:`read_write`}],declarations:J,body:`
  let rank = outputLine(index);
  if (rank == 0xffffffffu) { return; }
  let end = pointOffsets[pointOffsetsOffset + index] + pointSizes[pointSizesOffset + index];
  lineIds[lineIdsOffset + rank] = index;
  lineOffsets[lineOffsetsOffset + rank + 1u] = end;
  atomicMax(&published[publishedOffset], rank + 1u);
  atomicMax(&published[publishedOffset + 1u], end);`}),M(`pad-offsets`,{invocationCount:o.lineOffsets.length,bindings:[{name:`published`,view:k,type:`u32`,access:`read`},{name:`lineOffsets`,view:o.lineOffsets,type:`u32`,access:`read_write`}],body:`
  if (index == 0u) { lineOffsets[lineOffsetsOffset] = 0u; }
  if (index > published[publishedOffset]) {
    lineOffsets[lineOffsetsOffset + index] = published[publishedOffset + 1u];
  }`}),M(`line-status`,{invocationCount:1,bindings:[Y[2],L,{name:`published`,view:k,type:`u32`,access:`read`},{name:`countOut`,view:o.lines.status.count,type:`u32`,access:`read_write`},{name:`requiredOut`,view:o.lines.status.requiredCount,type:`u32`,access:`read_write`},{name:`overflowOut`,view:o.lines.status.overflow,type:`u32`,access:`read_write`},{name:`candidateOverflowOut`,view:o.lines.status.candidateOverflow,type:`u32`,access:`read_write`},{name:`positionCountOut`,view:o.positionCount,type:`u32`,access:`read_write`}],body:`
  let required = lineRanks[lineRanksOffset + ${u-1}u];
  let count = published[publishedOffset];
  countOut[countOutOffset] = count;
  requiredOut[requiredOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(count < required);
  candidateOverflowOut[candidateOverflowOutOffset] = state[stateOffset + 3u];
  positionCountOut[positionCountOutOffset] = published[publishedOffset + 1u];`}),M(`iteration-status`,{invocationCount:1,bindings:[L,{name:`validityOut`,view:o.status.validity,type:`u32`,access:`read_write`},{name:`iterationCountOut`,view:o.status.iterationCount,type:`u32`,access:`read_write`},{name:`convergedOut`,view:o.status.converged,type:`u32`,access:`read_write`},{name:`limitOut`,view:o.status.iterationLimitReached,type:`u32`,access:`read_write`},{name:`approximationOut`,view:o.status.approximation,type:`u32`,access:`read_write`}],body:`
  let valid = state[stateOffset];
  let pending = state[stateOffset + 3u];
  validityOut[validityOutOffset] = valid;
  iterationCountOut[iterationCountOutOffset] = state[stateOffset + 1u];
  convergedOut[convergedOutOffset] = u32(valid != 0u && pending == 0u);
  limitOut[limitOutOffset] = pending;
  approximationOut[approximationOutOffset] = valid;`}),...m,M(`network-status`,{invocationCount:1,bindings:[L,{name:`lineOverflow`,view:o.lines.status.overflow,type:`u32`,access:`read`},{name:`networkOverflow`,view:o.network.status.overflow,type:`u32`,access:`read_write`},{name:`uncertain`,view:o.network.status.uncertainCount,type:`u32`,access:`read`},{name:`pieceCandidates`,view:o.network.pieces.status.candidateOverflow,type:`u32`,access:`read_write`},{name:`completeOut`,view:o.status.complete,type:`u32`,access:`read_write`}],body:`
  let inheritedLoss = state[stateOffset + 3u] != 0u || lineOverflow[lineOverflowOffset] != 0u;
  let candidateLoss = inheritedLoss || pieceCandidates[pieceCandidatesOffset] != 0u;
  let incomplete = state[stateOffset] == 0u || candidateLoss ||
    networkOverflow[networkOverflowOffset] != 0u || uncertain[uncertainOffset] != 0u;
  pieceCandidates[pieceCandidatesOffset] = u32(candidateLoss);
  networkOverflow[networkOverflowOffset] = u32(incomplete);
  completeOut[completeOutOffset] = u32(!incomplete);`})),j}var G=4096,K=1048576,q=4096,J=128,Y=128,he=262144,ge=4096,_e=class{id;props;maximumIterations;estimatedCommandNodeCount;spatialContext;network;inputViews;outputViews;constructor(r){let a=i(r,[`id`,`grid`,`spatialContext`,`cellSizeMode`,`basis`,`elevation`,`waterMask`,`parameters`,`seed`,`snapTolerance`,`seedColumns`,`seedRows`,`stepsPerDirection`,`maximumIterations`,`intersectionCapacity`,`output`]),m=a.id??`tensor-street-tracing`;this.id=m;let g=te(a.grid);u(m,`grid.width`,g.width,1,G),u(m,`grid.height`,g.height,1,G);let _=g.width*g.height;l(m,`grid.width * grid.height`,_,K),e(m,a.cellSizeMode===void 0||a.cellSizeMode===`uniform`,`cellSizeMode must be uniform for planar distance and network costs`),this.spatialContext=t(m,a.spatialContext,{...n,measure:`distance`}),U(m,g,[g.affine[2],g.affine[5]]),u(m,`seedColumns`,a.seedColumns,1,q),u(m,`seedRows`,a.seedRows,1,q);let v=a.seedColumns*a.seedRows;l(m,`seedColumns * seedRows`,v,q),u(m,`stepsPerDirection`,a.stepsPerDirection,1,J),this.maximumIterations=a.maximumIterations??32,u(m,`maximumIterations`,this.maximumIterations,0,Y),u(m,`intersectionCapacity`,a.intersectionCapacity,1,he),this.estimatedCommandNodeCount=ge+4*this.maximumIterations,f(m,this.estimatedCommandNodeCount);let y=a.elevation&&ve(m,`elevation`,a.elevation,`float32`,_),b=a.waterMask&&ve(m,`waterMask`,a.waterMask,`uint32`,_);e(m,!!(a.basis||y),`basis or elevation must supply a tensor field`),a.basis&&(d(a.basis,[`float32`],{id:m,contributor:M},`basis`),u(m,`basis row count (eight float32 words per row)`,a.basis.length/8,1,64)),d(a.parameters,[`float32`],{id:m,contributor:M},`parameters`),c(m,`parameters`,a.parameters,12),X(m,`seed`,a.seed),d(a.snapTolerance,[`float32`],{id:m,contributor:M},`snapTolerance`),c(m,`snapTolerance`,a.snapTolerance,1);let x=i(a.output,[`lines`,`lineOffsets`,`positions`,`positionCount`,`eigenvectors`,`network`,`status`]),S=i(x.lines,[`ids`,`status`]);s(m,S.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`],e=>`output.lines.status.${String(e)} must name a supported compact line status`),s(m,x.status,[`validity`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`],e=>`output.status.${String(e)} must name a supported tracing status`);let C=i(S.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`]),w=i(x.status,[`validity`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`]),T=ye(m,x.network),E=Object.freeze({...S,status:C});h(m,E,`output.lines`);let D=2*v;u(m,`output.lines.ids length`,S.ids.length,1,D),d(x.lineOffsets,[`uint32`],{id:m,contributor:M},`output.lineOffsets`),c(m,`output.lineOffsets`,x.lineOffsets,S.ids.length+1),d(x.positions,[`float32x2`],{id:m,contributor:M},`output.positions`),u(m,`output.positions length`,x.positions.length,2,D*(2*a.stepsPerDirection+1)),x.eigenvectors&&(d(x.eigenvectors,[`float32x4`],{id:m,contributor:M},`output.eigenvectors`),c(m,`output.eigenvectors`,x.eigenvectors,_));let O={"output.lines.status.count":C.count,"output.lines.status.requiredCount":C.requiredCount,"output.lines.status.overflow":C.overflow,"output.lines.status.candidateOverflow":C.candidateOverflow,"output.positionCount":x.positionCount,"output.status.validity":w.validity,"output.status.iterationCount":w.iterationCount,"output.status.converged":w.converged,"output.status.iterationLimitReached":w.iterationLimitReached,"output.status.approximation":w.approximation,"output.status.complete":w.complete,"output.network.status.overflow":T.status.overflow,"output.network.status.uncertainCount":T.status.uncertainCount,"output.network.pieces.status.candidateOverflow":T.pieces.status.candidateOverflow,"output.network.pieces.status.count":T.pieces.status.count,"output.network.pieces.status.overflow":T.pieces.status.overflow,"output.network.nodes.status.count":T.nodes.status.count};for(let[e,t]of Object.entries(O))X(m,e,t);for(let[e,t]of Object.entries({"output.network.pieces.status.requiredCount":T.pieces.status.requiredCount,"output.network.pieces.status.vertexCount":T.pieces.status.vertexCount,"output.network.pieces.status.requiredVertexCount":T.pieces.status.requiredVertexCount,"output.network.nodes.status.requiredCount":T.nodes.status.requiredCount}))t&&X(m,e,t);this.inputViews={basis:a.basis,parameters:a.parameters,seed:a.seed,snapTolerance:a.snapTolerance,"elevation.storage.values":y?.storage.values,"elevation.validity":y?.validity,"waterMask.storage.values":b?.storage.values,"waterMask.validity":b?.validity},this.outputViews={...O,"output.lines.ids":S.ids,"output.lineOffsets":x.lineOffsets,"output.positions":x.positions,"output.eigenvectors":x.eigenvectors,"output.network.pieces.geometry.positions":T.pieces.geometry.positions,"output.network.pieces.geometry.lineOffsets":T.pieces.geometry.lineOffsets,"output.network.pieces.geometry.featureOffsets":T.pieces.geometry.featureOffsets,"output.network.pieces.sourceFeatureRows":T.pieces.sourceFeatureRows,"output.network.pieces.sourceFeatureIds":T.pieces.sourceFeatureIds,"output.network.pieces.sourcePartRows":T.pieces.sourcePartRows,"output.network.pieces.vertexSourceEdges":T.pieces.vertexSourceEdges,"output.network.pieces.status.requiredCount":T.pieces.status.requiredCount,"output.network.pieces.status.vertexCount":T.pieces.status.vertexCount,"output.network.pieces.status.requiredVertexCount":T.pieces.status.requiredVertexCount,"output.network.nodes.positions":T.nodes.positions,"output.network.nodes.status.requiredCount":T.nodes.status.requiredCount,"output.network.edges.fromNodes":T.edges.fromNodes,"output.network.edges.toNodes":T.edges.toNodes,"output.network.edges.lengths":T.edges.lengths,"output.network.topology.offsets":T.topology.offsets,"output.network.topology.neighbors":T.topology.neighbors,"output.network.topology.weights":T.topology.weights,"output.network.topology.edgeIds":T.topology.edgeIds},p(m,this.outputViews,this.inputViews);let k=new Map;for(let[t,n]of Object.entries(this.outputViews)){if(!n)continue;let r=o(n),i=k.get(r);e(m,i===void 0,`${t} must use a separate buffer from ${i}`),k.set(r,t)}this.props=Object.freeze({...a,grid:g,spatialContext:this.spatialContext,elevation:y,waterMask:b,output:Object.freeze({...x,lines:E,network:T,status:w})}),this.network=new ee({id:`${m}-network`,spatialContext:this.spatialContext,lines:{kind:`lines`,positions:x.positions,lineOffsets:x.lineOffsets,sourceIds:S.ids},tolerance:a.snapTolerance,intersectionCapacity:a.intersectionCapacity,output:T})}get outputTopology(){let{network:e}=this.props.output;return{...e,topology:{...e.topology,nodePositions:e.nodes.positions}}}getCommandNodes(e){return a(this.id,e,[...Object.values(this.inputViews),...Object.values(this.outputViews)]),W(e,this.id,this.props,this.maximumIterations,this.network)}};function X(e,t,n){d(n,[`uint32`],{id:e,contributor:M},t),c(e,t,n,1)}function ve(t,n,r,a,o){let s=i(r,[`id`,`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]),l=i(s.storage,[`kind`,`values`]);e(t,s.format===a&&l.kind===`buffer`,`${n} must be a ${a} buffer band`),d(l.values,[a],{id:t,contributor:M},`${n}.storage.values`);let f=l.values;return c(t,`${n}.storage.values`,f,o),s.validity&&(d(s.validity,[`uint32`],{id:t,contributor:M},`${n}.validity`),c(t,`${n}.validity`,s.validity,o)),a===`uint32`?(e(t,(s.scale??1)===1&&(s.offset??0)===0,`${n} scale and offset must be 1 and 0`),s.noDataValue!==void 0&&u(t,`${n}.noDataValue`,s.noDataValue,0)):(m(t,`${n}.scale`,s.scale??1),m(t,`${n}.offset`,s.offset??0),s.noDataValue!==void 0&&!Number.isNaN(s.noDataValue)&&m(t,`${n}.noDataValue`,s.noDataValue)),Object.freeze({...s,format:a,storage:Object.freeze({kind:`buffer`,values:f})})}function ye(t,n){let r=i(n,[`pieces`,`nodes`,`edges`,`topology`,`status`]),a=i(r.pieces,[`geometry`,`sourceFeatureRows`,`sourceFeatureIds`,`sourcePartRows`,`vertexSourceEdges`,`status`]),o=i(r.nodes,[`positions`,`status`]),{sourceIds:c,...l}=i(a.geometry,[`kind`,`positions`,`lineOffsets`,`featureOffsets`,`sourceIds`]);return e(t,c===void 0,`output.network.pieces.geometry.sourceIds must be omitted. Use output.network.pieces.sourceFeatureIds`),s(t,a.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`vertexCount`,`requiredVertexCount`],e=>`output.network.pieces.status.${String(e)} must name a supported network piece status`),s(t,r.status,[`overflow`,`uncertainCount`],e=>`output.network.status.${String(e)} must name a supported network status`),s(t,o.status,[`count`,`requiredCount`],e=>`output.network.nodes.status.${String(e)} must name a supported network node status`),Object.freeze({pieces:Object.freeze({...a,geometry:Object.freeze(l),status:i(a.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`vertexCount`,`requiredVertexCount`])}),nodes:Object.freeze({...o,status:i(o.status,[`count`,`requiredCount`])}),edges:i(r.edges,[`fromNodes`,`toNodes`,`lengths`]),topology:i(r.topology,[`offsets`,`neighbors`,`weights`,`edgeIds`]),status:i(r.status,[`overflow`,`uncertainCount`])})}var Z=24,Q=18,be=8,xe=6,Se=30,Ce=96,we=5856,Te=512,$=768,Ee=k({parameters:j,caption:`Major and minor streets follow a synthetic grid and radial field around a water mask.`,createInputs({world:e}){return{grid:O({width:Z,height:Q,cellSize:1,origin:[0,Q]}),basis:B([{kind:`grid`,center:[12,9],angle:.32,weight:.65},{kind:`radial`,center:[7,10],weight:.25,decay:.045}]),water:Uint32Array.from({length:432},(e,t)=>{let n=Math.floor(t/Z),r=t%Z;return Number(Math.abs(r-(17+1.6*Math.sin(n*.32)))<1)}),scaleX:e.width/Z,scaleY:e.height/Q}},build(e,{grid:t,basis:n,water:r}){let i=e.upload(`water`,`uint32`,r),a=e.allocate(`parameters`,`float32`,12),o=e.allocate(`line-ids`,`uint32`,Ce),s=e.allocate(`line-offsets`,`uint32`,97),c=e.allocate(`line-count`,`uint32`,1),l=e.allocate(`positions`,`float32x2`,we),u=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new _e({grid:t,basis:e.upload(`basis`,`float32`,n).view,waterMask:{id:`water`,format:`uint32`,storage:{kind:`buffer`,values:i.view}},parameters:a.view,seed:e.upload(`seed`,`uint32`,Uint32Array.of(5)).view,snapTolerance:e.upload(`snap-tolerance`,`float32`,Float32Array.of(0)).view,seedColumns:be,seedRows:xe,stepsPerDirection:Se,intersectionCapacity:4096,output:{lines:{ids:o.view,status:{count:c.view,requiredCount:u(`line-required-count`),overflow:u(`line-overflow`),candidateOverflow:u(`line-candidate-overflow`)}},lineOffsets:s.view,positions:l.view,positionCount:u(`position-count`),status:{validity:u(`validity`),iterationCount:u(`iteration-count`),converged:u(`converged`),iterationLimitReached:u(`iteration-limit-reached`),approximation:u(`approximation`),complete:u(`complete`)},network:{nodes:{positions:e.allocate(`node-positions`,`float32x2`,Te).view,status:{count:u(`node-count`)}},edges:{fromNodes:e.allocate(`edge-from`,`uint32`,$).view,toNodes:e.allocate(`edge-to`,`uint32`,$).view,lengths:e.allocate(`edge-lengths`,`float32`,$).view},topology:{offsets:e.allocate(`csr-offsets`,`uint32`,513).view,neighbors:e.allocate(`csr-neighbors`,`uint32`,2*$).view,weights:e.allocate(`csr-weights`,`float32`,2*$).view},pieces:{geometry:{kind:`lines`,positions:e.allocate(`piece-positions`,`float32x2`,we).view,lineOffsets:e.allocate(`piece-offsets`,`uint32`,769).view},sourceFeatureRows:e.allocate(`piece-source-rows`,`uint32`,$).view,sourceFeatureIds:e.allocate(`piece-source-ids`,`uint32`,$).view,status:{count:u(`piece-count`),overflow:u(`piece-overflow`),candidateOverflow:u(`piece-candidate-overflow`)}},status:{overflow:u(`network-overflow`),uncertainCount:u(`uncertain-count`)}}}})),{outputs:{source:i,lineIds:o,lineOffsets:s,lineCount:c,positions:l},update:({separationDistance:e,stepLength:n})=>a.write(z({separationDistance:e,stepLength:n,seedJitter:.25},t))}},async afterRun({inputs:{scaleX:e,scaleY:t},outputs:n,upload:r}){let[[i],a,o,s]=await Promise.all([A(n.lineCount),A(n.lineIds),A(n.lineOffsets),re(n.positions)]),c=[[],[]];for(let n=0;n<i;n++){let r=c[a[n]%2];for(let i=o[n];i+1<o[n+1];i++)r.push(s[2*i]*e,s[2*i+1]*t,s[2*i+2]*e,s[2*i+3]*t)}return c.map((e,t)=>({segments:r(`streets-${t}`,`float32x4`,e.length?Float32Array.from(e):new Float32Array(4)),count:e.length/4}))},interaction:ne(j,{kind:`pad`,hint:`adjust street spacing`,x:`separationDistance`,y:`stepLength`,decorate(e,t){return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]}}}),draw:({outputs:e,extra:t,theme:n})=>[{layer:`raster`,values:e.source,columns:Z,rows:Q,context:!0,ramp:`sequential`,range:[0,1],fade:!0,alpha:.34},...(t??[]).map(({segments:e,count:t},r)=>({layer:`lines`,segments:e,count:t,color:[...n.categories[r],1],radius:r===0?1.5:1}))]});export{Ee as default};