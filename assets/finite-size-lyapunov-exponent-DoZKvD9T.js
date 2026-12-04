import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,N as n,O as r,_ as i,j as a,n as o,t as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u,t as d}from"./flow-raster-placement--EOQUyg6.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{n as p}from"./temporal-context-xddVhAJD.js";import{n as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as v}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{p as y,r as b}from"./wgsl-common-BKrfDSni.js";import{n as x}from"./define-run-CmSjKmXo.js";import{B as S,V as C,a as w}from"./pointer-overlay-BrluZLp7.js";import{ks as T}from"./entry-preview-BpX85BBF.js";var E=`GPUFiniteSizeLyapunovExponent`,D=65535,O=o/(2*Float32Array.BYTES_PER_ELEMENT),k=2048,A=2**-17,j=2**-126,M=Object.freeze({reached:1,timeLimitReached:2,leftDomain:4,invalidParameters:8,numericalFailure:16});function N(t,n=new Float32Array(8)){let r=E;e(r,n.length>=8,`parameter target must contain at least 8 float32 elements`);let[i,a,o,s]=u(r,t,`fieldPlacement`),[c,f]=d(r,t.localOrigin);l(r,`fieldPlacement origin[0] - localOrigin[0]`,i-c),l(r,`fieldPlacement origin[1] - localOrigin[1]`,a-f);for(let[t,n]of[o,s].entries()){let i=Math.fround(n);e(r,Number.isFinite(i)&&Math.abs(i)>=j,`fieldPlacement cellSize[${t}] must be signed normal float32`)}let p=Math.fround(t.initialSeparation),m=Math.fround(t.separationRatio),h=Math.fround(p*m);e(r,Number.isFinite(p)&&p>=j,`initialSeparation must be positive normal float32`),e(r,Number.isFinite(m)&&m>1,`separationRatio must be finite and greater than 1 in float32`),e(r,Number.isFinite(h)&&h>p,`separationRatio * initialSeparation must be finite and greater than initialSeparation in float32`);let g=Math.fround(t.timeBudget);e(r,Number.isFinite(g)&&(t.timeBudget===0||g>=j),`timeBudget must be zero or positive normal float32`);let _=Math.fround(t.snapshotDuration??0);return e(r,t.snapshotDuration===void 0||Number.isFinite(_)&&_>=j,`snapshotDuration must be positive normal float32 when supplied`),n.set([i-c,a-f,o,s,p,m,g,_]),n}function P(e,t){let n=`velocities${e}`,r=`validity${e}`,i=e===`Start`?``:`End`,a=`readFieldVelocity${i}`;return`
fn ${a}(column: u32, row: u32) -> vec2f {
  let index = row * FIELD_SIZE.x + column;
  ${t?`
  if (${r}[${r}Offset + index] == 0u) {
    return vec2f(getNaN());
  }`:``}
  let base = ${n}Offset + 2u * index;
  return vec2f(${n}[base], ${n}[base + 1u]);
}

fn sampleField${i}(local: vec2f, anchor: vec2f) -> vec3f {
  let grid = getSamplingGrid(local);
  let first = vec2u(grid);
  let last = min(first + vec2u(1u), FIELD_SIZE - vec2u(1u));
  let fraction = grid - vec2f(first);
  let lowerLeft = ${a}(first.x, first.y);
  let lowerRight = ${a}(last.x, first.y);
  let upperLeft = ${a}(first.x, last.y);
  let upperRight = ${a}(last.x, last.y);
  if (!isFinitePoint(lowerLeft) || !isFinitePoint(lowerRight) ||
      !isFinitePoint(upperLeft) || !isFinitePoint(upperRight)) {
    return vec3f(0.0);
  }
  // Remove the same background velocity for every particle before interpolation.
  let bottom = mix(lowerLeft - anchor, lowerRight - anchor, vec2f(fraction.x));
  let top = mix(upperLeft - anchor, upperRight - anchor, vec2f(fraction.x));
  return vec3f(mix(bottom, top, vec2f(fraction.y)), 1.0);
}
`}function F(e,t,n,r){let{hasEndSnapshot:i,hasStartValidity:a,hasEndValidity:o}=r,s=M;return{declarations:`
${b}
${y}
${v}
${P(`Start`,a)}
${i?P(`End`,o):``}
const MAXIMUM_STEPS = ${n}u;
const MAXIMUM_EVENT_INTERVALS = 256u;
const MAXIMUM_EVENT_DEPTH = 64u;
const MAXIMUM_FOOTPRINT_AXIS = 8u;
const MAXIMUM_INTERVAL_TRIALS = 32u;
const RELATIVE_TIME_TOLERANCE = ${A}f;
const MINIMUM_NORMAL = ${j}f;
const ADVANCING = 0u;
const REACHED = ${s.reached}u;
const TIME_LIMIT_REACHED = ${s.timeLimitReached}u;
const LEFT_DOMAIN = ${s.leftDomain}u;
const INVALID_PARAMETERS = ${s.invalidParameters}u;
const NUMERICAL_FAILURE = ${s.numericalFailure}u;
const CLUSTER_SIZE = 5u;
const FIELD_SIZE = vec2u(${e}u, ${t}u);

struct SplitPosition {
  high: vec2f,
  low: vec2f,
}
struct FieldPlacement {
  cellSize: vec2f,
  farEdge: SplitPosition,
}
alias ParticleVectors = array<vec2f, CLUSTER_SIZE>;
struct Cluster {
  // The centre is measured from the packed affine origin. Neighbour offsets are from the centre.
  center: SplitPosition,
  offsets: ParticleVectors,
}
struct ClusterVelocities {
  // Row zero is the centre velocity. The other four rows hold velocities relative to it.
  values: ParticleVectors,
  usable: bool,
}
struct Trajectory {
  start: Cluster,
  initialDelta: ParticleVectors,
  finalDelta: ParticleVectors,
  usable: bool,
}
struct IntervalEvents {
  passage: bool,
  domainExit: bool,
}
struct Event {
  time: f32,
  code: u32,
}
struct IntervalResult {
  cluster: Cluster,
  event: Event,
}
struct TraceResult {
  exponent: f32,
  code: u32,
}

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn isFinitePoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y);
}

fn additionError(first: vec2f, second: vec2f, sum: vec2f) -> vec2f {
  return vec2f(getAdditionRoundingError(first.x, second.x, sum.x),
    getAdditionRoundingError(first.y, second.y, sum.y));
}

fn addDisplacement(position: SplitPosition, displacement: vec2f) -> SplitPosition {
  if (all(displacement == vec2f(0.0))) {
    return position;
  }
  let sum = position.high + displacement;
  // Retain sub-ULP motion across RK2 stages, dense event checks and accepted steps.
  let residual = position.low + additionError(position.high, displacement, sum);
  let high = sum + residual;
  return SplitPosition(high, additionError(sum, residual, high));
}

// A 24-bit cell significand times a 16-bit dimension fits in two exact float32 limbs.
fn getAxisLength(cellSize: f32, count: u32) -> vec2f {
  let bits = bitcast<u32>(cellSize);
  let exponent = i32(bits >> 23u) - 150i;
  let significand = (bits & 0x7fffffu) | 0x800000u;
  let lowerProduct = (significand & 0xffffu) * count;
  let upperProduct = (significand >> 16u) * count + (lowerProduct >> 16u);
  let first = f32(upperProduct) * 65536.0;
  let second = f32(lowerProduct & 0xffffu);
  let units = first + second;
  return vec2f(ldexp(units, exponent), ldexp(getAdditionRoundingError(first, second, units), exponent));
}

fn isInsideAxis(high: f32, low: f32, edgeHigh: f32, edgeLow: f32) -> bool {
  return (high > 0.0 || (high == 0.0 && low >= 0.0)) &&
    (high < edgeHigh || (high == edgeHigh && low < edgeLow));
}

// Test the packed affine in world units, then convert interior points for texel sampling.
// An interior point may round to FIELD_SIZE in grid units and still sample the last texel.
fn getFieldPoint(position: SplitPosition, placement: FieldPlacement) -> vec3f {
  let direction = sign(placement.cellSize);
  let high = position.high * direction;
  let low = position.low * direction;
  if (!isFinitePoint(high) || !isFinitePoint(low) ||
      !isInsideAxis(high.x, low.x, placement.farEdge.high.x, placement.farEdge.low.x) ||
      !isInsideAxis(high.y, low.y, placement.farEdge.high.y, placement.farEdge.low.y)) {
    return vec3f(0.0);
  }
  return vec3f(high / abs(placement.cellSize), 1.0);
}

fn readCornerUsable(column: u32, row: u32) -> bool {
  return isFinitePoint(readFieldVelocity(column, row))
    ${i?`&& isFinitePoint(readFieldVelocityEnd(column, row))`:``};
}

fn getSamplingGrid(local: vec2f) -> vec2f {
  return clamp(local - vec2f(0.5), vec2f(0.0), vec2f(FIELD_SIZE - vec2u(1u)));
}

fn isFootprintUsable(lower: vec2f, upper: vec2f) -> bool {
  let first = vec2u(getSamplingGrid(lower));
  let last = min(vec2u(getSamplingGrid(upper)) + vec2u(1u), FIELD_SIZE - vec2u(1u));
  if (any(last - first >= vec2u(MAXIMUM_FOOTPRINT_AXIS))) {
    return false;
  }
  for (var row = 0u; row < MAXIMUM_FOOTPRINT_AXIS && first.y + row <= last.y; row++) {
    for (var column = 0u; column < MAXIMUM_FOOTPRINT_AXIS && first.x + column <= last.x; column++) {
      if (!readCornerUsable(first.x + column, first.y + row)) {
        return false;
      }
    }
  }
  return true;
}

fn sampleClusterVelocities(cluster: Cluster, placement: FieldPlacement, time: f32, duration: f32) -> ClusterVelocities {
  var unavailable: ClusterVelocities;
  let center = getFieldPoint(cluster.center, placement);
  if (center.z == 0.0) {
    return unavailable;
  }
  let corner = vec2u(getSamplingGrid(center.xy));
  let anchorStart = readFieldVelocity(corner.x, corner.y);
  ${i?`
  let anchorEnd = readFieldVelocityEnd(corner.x, corner.y);
  let weight = vec2f(min(time, duration) / duration);
  let anchor = mix(anchorStart, anchorEnd, weight);`:`let anchor = anchorStart;`}
  var velocities: ParticleVectors;
  var centerRelative: vec2f;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    var point = center;
    if (particle != 0u) {
      point = getFieldPoint(addDisplacement(cluster.center, cluster.offsets[particle]), placement);
    }
    if (point.z == 0.0) {
      return unavailable;
    }
    let first = sampleField(point.xy, anchorStart);
    ${i?`
    let second = sampleFieldEnd(point.xy, anchorEnd);
    let relative = mix(first.xy, second.xy, weight);
    let available = first.z != 0.0 && second.z != 0.0;`:`
    let relative = first.xy;
    let available = first.z != 0.0;`}
    if (!available || !isFinitePoint(relative)) {
      return unavailable;
    }
    if (particle == 0u) {
      centerRelative = relative;
      velocities[0] = anchor + relative;
    } else {
      velocities[particle] = relative - centerRelative;
    }
  }
  return ClusterVelocities(velocities, true);
}

fn prepareTrajectory(cluster: Cluster, placement: FieldPlacement, time: f32, step: f32, duration: f32) -> Trajectory {
  var unavailable: Trajectory;
  let halfStep = 0.5 * step;
  let initial = sampleClusterVelocities(cluster, placement, time, duration);
  if (!initial.usable) {
    return unavailable;
  }
  let midpointCenter = addDisplacement(cluster.center, halfStep * initial.values[0]);
  var midpointOffsets: ParticleVectors;
  for (var particle = 1u; particle < CLUSTER_SIZE; particle++) {
    midpointOffsets[particle] = cluster.offsets[particle] + halfStep * initial.values[particle];
  }
  let middle = sampleClusterVelocities(Cluster(midpointCenter, midpointOffsets), placement, time + halfStep, duration);
  if (!middle.usable) {
    return unavailable;
  }

  var initialDelta: ParticleVectors;
  var finalDelta: ParticleVectors;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    initialDelta[particle] = step * initial.values[particle];
    finalDelta[particle] = step * middle.values[particle];
    if (!isFinitePoint(initialDelta[particle]) || !isFinitePoint(finalDelta[particle])) {
      return unavailable;
    }
  }
  return Trajectory(cluster, initialDelta, finalDelta, true);
}

// Equal fractions evaluate the dense trajectory. Distinct fractions give its Bezier control point.
fn getCurveWeights(first: f32, second: f32) -> vec2f {
  return vec2f(0.5 * (first * (1.0 - second) + second * (1.0 - first)), first * second);
}

fn curveCenter(trajectory: Trajectory, weights: vec2f) -> SplitPosition {
  let center = addDisplacement(trajectory.start.center, weights.x * trajectory.initialDelta[0]);
  return addDisplacement(center, weights.y * trajectory.finalDelta[0]);
}

fn curveOffset(trajectory: Trajectory, particle: u32, weights: vec2f) -> vec2f {
  return (trajectory.start.offsets[particle] + weights.x * trajectory.initialDelta[particle]) +
    weights.y * trajectory.finalDelta[particle];
}

fn reachesSeparation(offset: vec2f, separation: f32) -> bool {
  // Scale only when both components are smaller, avoiding overflow in the squared norm.
  if (any(abs(offset) >= vec2f(separation))) {
    return true;
  }
  let scaled = offset / separation;
  return dot(scaled, scaled) >= 1.0;
}

fn inspectInterval(trajectory: Trajectory, lower: f32, upper: f32, placement: FieldPlacement, separation: f32) -> IntervalEvents {
  let firstWeights = getCurveWeights(lower, lower);
  let middleWeights = getCurveWeights(lower, upper);
  let lastWeights = getCurveWeights(upper, upper);
  let centerFirst = curveCenter(trajectory, firstWeights);
  let centerMiddle = curveCenter(trajectory, middleWeights);
  let centerLast = curveCenter(trajectory, lastWeights);
  var possible: IntervalEvents;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    var first = centerFirst;
    var middle = centerMiddle;
    var last = centerLast;
    if (particle != 0u) {
      let offsetFirst = curveOffset(trajectory, particle, firstWeights);
      let offsetMiddle = curveOffset(trajectory, particle, middleWeights);
      let offsetLast = curveOffset(trajectory, particle, lastWeights);
      // The curve remains in the convex hull of its three Bezier control points.
      possible.passage = possible.passage || reachesSeparation(offsetFirst, separation) ||
        reachesSeparation(offsetMiddle, separation) || reachesSeparation(offsetLast, separation);
      first = addDisplacement(first, offsetFirst);
      middle = addDisplacement(middle, offsetMiddle);
      last = addDisplacement(last, offsetLast);
    }
    if (!possible.domainExit) {
      let localFirst = getFieldPoint(first, placement);
      let localMiddle = getFieldPoint(middle, placement);
      let localLast = getFieldPoint(last, placement);
      possible.domainExit =
        localFirst.z == 0.0 || localMiddle.z == 0.0 || localLast.z == 0.0 ||
        !isFootprintUsable(
          min(localFirst.xy, min(localMiddle.xy, localLast.xy)),
          max(localFirst.xy, max(localMiddle.xy, localLast.xy))
        );
    }
  }
  return possible;
}

fn endpointLeavesDomain(trajectory: Trajectory, fraction: f32, placement: FieldPlacement) -> bool {
  let weights = getCurveWeights(fraction, fraction);
  let center = curveCenter(trajectory, weights);
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    var position = center;
    if (particle != 0u) {
      position = addDisplacement(center, curveOffset(trajectory, particle, weights));
    }
    let local = getFieldPoint(position, placement);
    if (local.z == 0.0 || !isFootprintUsable(local.xy, local.xy)) {
      return true;
    }
  }
  return false;
}

fn endpointReaches(trajectory: Trajectory, fraction: f32, separation: f32) -> bool {
  let weights = getCurveWeights(fraction, fraction);
  for (var particle = 1u; particle < CLUSTER_SIZE; particle++) {
    if (reachesSeparation(curveOffset(trajectory, particle, weights), separation)) {
      return true;
    }
  }
  return false;
}

fn findFirstEvent(trajectory: Trajectory, placement: FieldPlacement, time: f32, step: f32, separation: f32) -> Event {
  var lower = 0.0;
  var upper = 1.0;
  var pending: array<f32, MAXIMUM_EVENT_DEPTH>;
  var pendingCount = 0u;
  for (var visit = 0u; visit < MAXIMUM_EVENT_INTERVALS; visit++) {
    let possible = inspectInterval(trajectory, lower, upper, placement, separation);
    if (!possible.passage && !possible.domainExit) {
      if (pendingCount == 0u) {
        return Event(0.0, ADVANCING);
      }
      lower = upper;
      pendingCount--;
      upper = pending[pendingCount];
      continue;
    }

    let elapsedUpper = time + upper * step;
    if (!possible.domainExit && (upper - lower) * step <= RELATIVE_TIME_TOLERANCE * elapsedUpper &&
        endpointReaches(trajectory, upper, separation)) {
      return Event(elapsedUpper, REACHED);
    }
    if (!possible.passage && endpointLeavesDomain(trajectory, upper, placement)) {
      return Event(0.0, LEFT_DOMAIN);
    }

    // Visit the left interval first. When both events are possible, keep subdividing even after
    // meeting the relative time tolerance until the earlier event is separated from the other.
    let middle = lower + 0.5 * (upper - lower);
    if (middle <= lower || middle >= upper || pendingCount >= MAXIMUM_EVENT_DEPTH) {
      break;
    }
    pending[pendingCount] = upper;
    pendingCount++;
    upper = middle;
  }
  return Event(0.0, NUMERICAL_FAILURE);
}

fn getTrialEnd(start: f32, end: f32, duration: f32) -> f32 {
  return select(end, duration, start < duration && duration < end);
}

fn integrateInterval(initial: Cluster, placement: FieldPlacement, start: f32, end: f32, duration: f32, separation: f32) -> IntervalResult {
  var cluster = initial;
  var time = start;
  var trialEnd = getTrialEnd(time, end, duration);
  for (var trial = 0u; trial < MAXIMUM_INTERVAL_TRIALS; trial++) {
    let step = trialEnd - time;
    if (step < MINIMUM_NORMAL) {
      break;
    }
    let trajectory = prepareTrajectory(cluster, placement, time, step, duration);
    if (!trajectory.usable) {
      trialEnd = time + 0.5 * step;
      continue;
    }
    let event = findFirstEvent(trajectory, placement, time, step, separation);
    if (event.code != ADVANCING) {
      return IntervalResult(cluster, event);
    }
    let displacement = trajectory.finalDelta[0];
    let nextCenter = addDisplacement(cluster.center, displacement);
    let lostX = displacement.x != 0.0 && nextCenter.high.x == cluster.center.high.x &&
      nextCenter.low.x == cluster.center.low.x;
    let lostY = displacement.y != 0.0 && nextCenter.high.y == cluster.center.high.y &&
      nextCenter.low.y == cluster.center.low.y;
    if (lostX || lostY) {
      return IntervalResult(cluster, Event(0.0, NUMERICAL_FAILURE));
    }
    var offsets: ParticleVectors;
    for (var particle = 1u; particle < CLUSTER_SIZE; particle++) {
      offsets[particle] = curveOffset(trajectory, particle, vec2f(0.0, 1.0));
    }
    cluster = Cluster(nextCenter, offsets);
    time = trialEnd;
    if (time == end) {
      return IntervalResult(cluster, Event(0.0, ADVANCING));
    }
    trialEnd = getTrialEnd(time, end, duration);
  }
  return IntervalResult(cluster, Event(0.0, NUMERICAL_FAILURE));
}

fn traceSeed(seed: vec2f) -> TraceResult {
  let extent = vec4f(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let initialSeparation = readParameter(4u);
  let separationRatio = readParameter(5u);
  let timeBudget = readParameter(6u);
  let duration = ${i?`readParameter(7u)`:`0.0`};
  let targetSeparation = initialSeparation * separationRatio;
  let nominalStep = timeBudget / f32(MAXIMUM_STEPS);
  if (!isFinitePoint(extent.xy) || !isFinitePoint(extent.zw) ||
      any(abs(extent.zw) < vec2f(MINIMUM_NORMAL)) ||
      !isFiniteValue(initialSeparation) || initialSeparation < MINIMUM_NORMAL ||
      !isFiniteValue(separationRatio) || separationRatio <= 1.0 ||
      !isFiniteValue(targetSeparation) || targetSeparation <= initialSeparation ||
      !isFiniteValue(timeBudget) || timeBudget < 0.0 ||
      (timeBudget > 0.0 && nominalStep < MINIMUM_NORMAL)
      ${i?`|| !isFiniteValue(duration) || duration < MINIMUM_NORMAL`:``}) {
    return TraceResult(getNaN(), INVALID_PARAMETERS);
  }

  let horizontal = vec2f(initialSeparation, 0.0);
  let vertical = vec2f(0.0, initialSeparation);
  let edgeX = getAxisLength(abs(extent.z), FIELD_SIZE.x);
  let edgeY = getAxisLength(abs(extent.w), FIELD_SIZE.y);
  let placement = FieldPlacement(extent.zw,
    SplitPosition(vec2f(edgeX.x, edgeY.x), vec2f(edgeX.y, edgeY.y)));
  let seedCenter = addDisplacement(SplitPosition(seed, vec2f(0.0)), -extent.xy);
  var cluster = Cluster(seedCenter, ParticleVectors(vec2f(0.0), -horizontal, horizontal, -vertical, vertical));
  var roundedSeparationInvalid = false;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    let offset = cluster.offsets[particle];
    let local = getFieldPoint(addDisplacement(seedCenter, offset), placement);
    if (local.z == 0.0 || !isFootprintUsable(local.xy, local.xy)) {
      return TraceResult(getNaN(), LEFT_DOMAIN);
    }
    let position = seed + offset;
    roundedSeparationInvalid = roundedSeparationInvalid ||
      (particle != 0u && (all(position == seed) || reachesSeparation(position - seed, targetSeparation)));
  }
  if (roundedSeparationInvalid) {
    return TraceResult(getNaN(), NUMERICAL_FAILURE);
  }
  if (timeBudget == 0.0) {
    return TraceResult(getNaN(), TIME_LIMIT_REACHED);
  }

  for (var stepIndex = 0u; stepIndex < MAXIMUM_STEPS; stepIndex++) {
    let start = (f32(stepIndex) / f32(MAXIMUM_STEPS)) * timeBudget;
    let end = (f32(stepIndex + 1u) / f32(MAXIMUM_STEPS)) * timeBudget;
    let result = integrateInterval(cluster, placement, start, end, duration, targetSeparation);
    if (result.event.code == ADVANCING) {
      cluster = result.cluster;
      continue;
    }
    if (result.event.code == REACHED) {
      let exponent = log(separationRatio) / result.event.time;
      if (isFiniteValue(exponent) && exponent > 0.0) {
        return TraceResult(exponent, REACHED);
      }
      return TraceResult(getNaN(), NUMERICAL_FAILURE);
    }
    return TraceResult(getNaN(), result.event.code);
  }
  return TraceResult(getNaN(), TIME_LIMIT_REACHED);
}
`,body:`
  let seedBase = seedsOffset + 2u * index;
  let result = traceSeed(vec2<f32>(seeds[seedBase], seeds[seedBase + 1u]));
  fsle[fsleOffset + index] = result.exponent;
  status[statusOffset + index] = result.code;
`}}var I={encodings:[`float32-relative`]},L=class{id;inputs;output;fieldWidth;fieldHeight;maximumSteps;constructor(t){let o=m(t,[`id`,`spatialContext`,`temporalContext`,`seeds`,`velocitiesStart`,`velocitiesEnd`,`validityStart`,`validityEnd`,`fieldWidth`,`fieldHeight`,`maximumSteps`,`parameters`,`output`]),s=o.id??`GPUFiniteSizeLyapunovExponent`,{fieldWidth:l,fieldHeight:u,maximumSteps:d,temporalContext:h}=o;f(`${s} spatialContext`,o.spatialContext,{coordinateSpaces:[`planar`],measure:`distance`}),h!==void 0&&(e(s,h!=null,`temporalContext must declare float32-relative time`),p(`${s} temporalContext`,m(h,[`axis`,`encoding`,`epoch`,`unit`,`timeZone`]),I));let _=m(o,[`seeds`,`velocitiesStart`,`velocitiesEnd`,`validityStart`,`validityEnd`,`parameters`]);e(s,o.output!=null,`output must supply fsle and status views`);let v=m(o.output,[`fsle`,`status`]);i(s,`fieldWidth`,l,1,D),i(s,`fieldHeight`,u,1,D),i(s,`maximumSteps`,d,1,k);let y=l*u;r(s,`fieldWidth * fieldHeight`,y,O),a(_.seeds,[`float32x2`],`${s} seeds`,s),r(s,`seeds.length`,_.seeds.length,O),a(_.velocitiesStart,[`float32x2`],`${s} velocitiesStart`,s),n(s,`velocitiesStart`,_.velocitiesStart,y),_.velocitiesEnd!==void 0&&(a(_.velocitiesEnd,[`float32x2`],`${s} velocitiesEnd`,s),n(s,`velocitiesEnd`,_.velocitiesEnd,y)),e(s,_.validityEnd===void 0||_.velocitiesEnd!==void 0,`validityEnd requires velocitiesEnd`);for(let[e,t]of[[`validityStart`,_.validityStart],[`validityEnd`,_.validityEnd]])t!==void 0&&(a(t,[`uint32`],`${s} ${e}`,s),n(s,e,t,y));a(_.parameters,[`float32`],`${s} parameters`,s),n(s,`parameters`,_.parameters,8),a(v.fsle,[`float32`],`${s} output.fsle`,s),a(v.status,[`uint32`],`${s} output.status`,s),n(s,`output.fsle`,v.fsle,_.seeds.length),n(s,`output.status`,v.status,_.seeds.length);let b={"output.fsle":v.fsle,"output.status":v.status};c(s,b,_),g(s,b),this.id=s,this.inputs=_,this.output=v,this.fieldWidth=l,this.fieldHeight=u,this.maximumSteps=d}getCommandNodes(e){let{id:n,inputs:r,output:i}=this,{seeds:a,velocitiesStart:o,velocitiesEnd:s,validityStart:c,validityEnd:l,parameters:u}=r;if(a.length===0)return t(n,e,[a,o,s,c,l,u,i.fsle,i.status]),[];h(e,n,{...r,"output.fsle":i.fsle,"output.status":i.status});let{declarations:d,body:f}=F(this.fieldWidth,this.fieldHeight,this.maximumSteps,{hasEndSnapshot:s!==void 0,hasStartValidity:c!==void 0,hasEndValidity:l!==void 0});return[_(e,{id:`${n}-trace`,operation:E,invocationCount:a.length,bindings:[{name:`seeds`,view:a,type:`f32`,access:`read`},{name:`velocitiesStart`,view:o,type:`f32`,access:`read`},...s?[{name:`velocitiesEnd`,view:s,type:`f32`,access:`read`}]:[],...c?[{name:`validityStart`,view:c,type:`u32`,access:`read`}]:[],...l?[{name:`validityEnd`,view:l,type:`u32`,access:`read`}]:[],{name:`parameters`,view:u,type:`f32`,access:`read`},{name:`fsle`,view:i.fsle,type:`f32`,access:`read_write`},{name:`status`,view:i.status,type:`u32`,access:`read_write`}],declarations:d,body:f})]}},R=96,z=48,B=64,V=32,H=2048,U=[0,0,2,1],W={origin:[0,1],cellSize:[1/48,-1/48]},G={[M.timeLimitReached]:`time budget reached`,[M.leftDomain]:`left velocity field`,[M.invalidParameters]:`invalid parameters`,[M.numericalFailure]:`unresolved crossing`},K=x({parameters:T,caption:`The steady double gyre shows where particles reach the target separation fastest.`,createInputs(){let e=new Float32Array(9216),t=.1*Math.PI;for(let n=0;n<4608;n++){let[r,i]=C(R,z,U,n%R,Math.floor(n/R));e[2*n]=-t*Math.sin(Math.PI*r)*Math.cos(Math.PI*i),e[2*n+1]=t*Math.cos(Math.PI*r)*Math.sin(Math.PI*i)}let n=new Float32Array(2*H);for(let e=0;e<H;e++)n.set(C(B,V,U,e%B,Math.floor(e/B)),2*e);return{velocities:e,seeds:n}},build(e,{velocities:t,seeds:n}){let r=e.own(new s(e.device,{id:`fsle-settings`,format:`float32`,length:8})),i=e.allocate(`fsle`,`float32`,H),a=e.allocate(`fsle-status`,`uint32`,H);return e.graph.add(new L({seeds:e.upload(`seeds`,`float32x2`,n).view,velocitiesStart:e.upload(`double-gyre-velocity`,`float32x2`,t).view,fieldWidth:R,fieldHeight:z,maximumSteps:96,temporalContext:{unit:`second`,epoch:0n,encoding:`float32-relative`,axis:{kind:`irregular`}},parameters:r.importToGraph(e.graph),output:{fsle:i.view,status:a.view}})),{outputs:{exponent:i,status:a},update:({timeBudget:e,separationRatio:t})=>r.write(N({fieldPlacement:W,initialSeparation:.015625,timeBudget:e,separationRatio:t}))}},draw:({outputs:e})=>[{layer:`raster`,values:e.exponent,columns:B,rows:V,ramp:`sequential`,range:[0,1]}],interaction:w(T,{kind:`pad`,hint:`set time and separation`,x:`timeBudget`,y:`separationRatio`,decorate(e,t,{world:n,outputs:r,peek:i}){let a=[0,0,n.width,n.height],{column:o,row:s,index:c}=S(B,V,a,t.x,t.y),l=C(B,V,a,o,s),u=i(r.exponent)?.[c],d=i(r.status)?.[c];return{glyphs:[{shape:`crosshair`,at:l}],readout:u!==void 0&&Number.isFinite(u)?`FSLE ${u.toFixed(2)} s⁻¹`:d===void 0?void 0:G[d]}}})});export{K as default};