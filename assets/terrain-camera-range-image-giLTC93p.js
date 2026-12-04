import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,c as n,n as r,o as i,r as a,s as o,t as s}from"./camera-range-image-parameters-DB_Ah6LQ.js";import{c,d as l,n as u}from"./construction-snapshot-DoJVhTks.js";import{t as d}from"./gpu-raster-DyQ7IG51.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{D as p,M as m,N as h,O as g,_,j as v,v as y,x as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as x,s as S,t as C,u as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as T,c as E,d as D,f as O,i as k,r as ee}from"./raster-band-utils-CSuUYOxG.js";import{n as te}from"./raster-grid-metadata-DO6MhI3g.js";import{i as A,n as j,r as ne}from"./gpu-raster-extrema-pyramid-CFppLtRK.js";import{n as re,r as M}from"./terrain-binding-preflight-BtK0W7sy.js";import{p as N}from"./wgsl-common-BKrfDSni.js";import{n as P}from"./uint64-wgsl-j3I60ZlC.js";import{t as F}from"./point-horizon-parameters-CzMHhDyf.js";import{t as I}from"./raster-band-CkYV6eRc.js";import{t as L}from"./gpu-raster-grid-Czdi1kaA.js";import{n as R}from"./define-run-CmSjKmXo.js";import{a as z}from"./pointer-overlay-BrluZLp7.js";import{F as B}from"./entry-preview-BpX85BBF.js";var V=`
${N}

fn parameter(slot: u32) -> f32 { return settings[settingsOffset + slot]; }
fn opticalAxis() -> vec3f {
  return vec3f(parameter(${a.rotation+2}u),
               parameter(${a.rotation+5}u),
               parameter(${a.rotation+8}u));
}
fn missingValue(bits: u32) -> f32 {
  return bitcast<f32>(bits | (u32(arrayLength(&settings)) & 0u));
}`;function H(e){return`
${V}
${A(e)}
${P}

override IMAGE_WIDTH: u32;
override STRIDE: u32;
override MAXIMUM_ITERATIONS: u32;
const GRID_WIDTH: u32 = ${e.width}u;
const GRID_LAST_SAMPLE = vec2u(${e.width-1}u, ${e.height-1}u);
const EARTH_RADIUS: f32 = ${w(F)};
const MAXIMUM_TRACE_DISTANCE: f32 = ${w(t)};
const MAXIMUM_FINITE_RANGE: f32 = 3.4028234663852886e38;
const MINIMUM_NORMAL_FLOAT: f32 = 1.1754943508222875e-38;
// Power-of-two scaling keeps even finite extreme elevations and bilinear differences in range.
const HEIGHT_SCALE: f32 = 0.0625;
const SKIP_ROUNDING_GUARD: f32 = 0.000001;
const TRACE_COMPLETE: u32 = 0u;
const TRACE_ITERATION_LIMIT: u32 = 1u;
const TRACE_INVALID: u32 = 2u;

struct TerrainRay {
  originInteger: vec2f,
  originFraction: vec2f,
  velocity: vec2f,
  groundSpeed: f32,
  upScaled: f32,
  curvatureScaled: f32,
}

struct TerrainTrace {
  distance: f32,
  iterationCount: u32,
  status: u32,
}

fn cameraDirection(index: u32) -> vec3f {
  let imageSample = vec2u(index % IMAGE_WIDTH, index / IMAGE_WIDTH) * STRIDE + vec2u(STRIDE / 2u);
  let pixel = vec2f(imageSample) + vec2f(0.5);
  let down = (pixel.y - parameter(${a.principalY}u)) / parameter(${a.focalY}u);
  let right = (pixel.x - parameter(${a.principalX}u) -
    parameter(${a.skew}u) * down) / parameter(${a.focalX}u);
  let scale = max(1.0, max(abs(right), abs(down)));
  let camera = vec3f(right, down, 1.0) / scale;
  let east = vec3f(parameter(${a.rotation}u),
    parameter(${a.rotation+1}u), parameter(${a.rotation+2}u));
  let north = vec3f(parameter(${a.rotation+3}u),
    parameter(${a.rotation+4}u), parameter(${a.rotation+5}u));
  let up = vec3f(parameter(${a.rotation+6}u),
    parameter(${a.rotation+7}u), parameter(${a.rotation+8}u));
  return normalize(vec3f(dot(east, camera), dot(north, camera), dot(up, camera)));
}

// Rigi uses a runtime bitwise identity to preserve the order of split-coordinate subtraction.
fn keepFloat32(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(parameter(${a.zero}u)));
}

fn eyeRelativeHeight(elevation: f32) -> f32 {
  let high = keepFloat32(elevation * HEIGHT_SCALE - parameter(${a.eyeUp}u) * HEIGHT_SCALE);
  return high - parameter(${a.eyeUpRemainder}u) * HEIGHT_SCALE;
}

fn getScaledLength(vector: vec3f) -> f32 {
  let scale = max(abs(vector.x), max(abs(vector.y), abs(vector.z)));
  if (scale == 0.0) { return 0.0; }
  return scale * length(vector / scale);
}

fn rayHeight(ray: TerrainRay, distance: f32) -> f32 {
  let groundDistance = distance * ray.groundSpeed;
  return fma(ray.curvatureScaled * groundDistance, groundDistance, distance * ray.upScaled);
}

fn minimumRayHeight(ray: TerrainRay, interval: vec2f) -> f32 {
  let slopePerGroundMeter = 2.0 * ray.curvatureScaled * ray.groundSpeed;
  if (slopePerGroundMeter > 0.0 && ray.upScaled < 0.0) {
    let derivativeAtExit = fma(slopePerGroundMeter, interval.y * ray.groundSpeed, ray.upScaled);
    if (derivativeAtExit > 0.0) {
      let vertexGround = -ray.upScaled / slopePerGroundMeter;
      let vertex = clamp(vertexGround / ray.groundSpeed, interval.x, interval.y);
      return rayHeight(ray, vertex);
    }
  }
  return min(rayHeight(ray, interval.x), rayHeight(ray, interval.y));
}

fn offsetToBoundary(boundary: u32, originInteger: f32, originFraction: f32) -> f32 {
  return keepFloat32(f32(boundary) - originInteger) - originFraction;
}

fn clipAxis(
  interval: vec2f, originInteger: f32, originFraction: f32, velocity: f32, lower: u32, upper: u32
) -> vec2f {
  let offsetLower = offsetToBoundary(lower, originInteger, originFraction);
  let offsetUpper = offsetToBoundary(upper, originInteger, originFraction);
  if (velocity == 0.0) {
    if (offsetLower <= 0.0 && offsetUpper >= 0.0) { return interval; }
    return vec2f(1.0, 0.0);
  }
  let first = offsetLower / velocity;
  let second = offsetUpper / velocity;
  return vec2f(max(interval.x, min(first, second)), min(interval.y, max(first, second)));
}

fn getBlockInterval(ray: TerrainRay, lower: vec2u, upper: vec2u, limit: f32) -> vec2f {
  if (any(lower >= GRID_LAST_SAMPLE)) { return vec2f(1.0, 0.0); }
  let columns = clipAxis(
    vec2f(0.0, limit), ray.originInteger.x, ray.originFraction.x, ray.velocity.x, lower.x, upper.x
  );
  if (columns.x > columns.y) { return columns; }
  return clipAxis(columns, ray.originInteger.y, ray.originFraction.y, ray.velocity.y, lower.y, upper.y);
}

fn squareRootAtExponent(significand: f32, exponent: i32) -> f32 {
  let halfExponent = exponent >> 1u;
  let oddExponent = exponent - 2 * halfExponent;
  return ldexp(sqrt(ldexp(significand, oddExponent)), halfExponent);
}

// The inputs to this fallback are positive magnitudes with 24-bit significands. Form the two
// exact 48-bit products and compare them at a common exponent before converting any difference
// back to float32. The integer arithmetic also preserves exact equality at a double root.
fn getUncertainDiscriminantRadical(quadratic: f32, linearMagnitude: f32, constant: f32) -> f32 {
  let linearParts = frexp(linearMagnitude);
  let quadraticParts = frexp(quadratic);
  let constantParts = frexp(constant);
  let linearSignificand = u32(ldexp(linearParts.fract, 24));
  let square = multiplyUint32Wide(linearSignificand, linearSignificand);
  let product = multiplyUint32Wide(u32(ldexp(quadraticParts.fract, 24)),
    u32(ldexp(constantParts.fract, 24)));
  let squareExponent = 2 * linearParts.exp - 48;
  let productExponent = quadraticParts.exp + constantParts.exp - 46;
  let exponentDifference = squareExponent - productExponent;

  // Each unshifted product is in [2^46, 2^48). A gap larger than two decides the sign.
  if (exponentDifference < -2) { return -1.0; }
  if (exponentDifference > 2) {
    let difference = uint64ToFloat(square) - ldexp(uint64ToFloat(product), -exponentDifference);
    return squareRootAtExponent(difference, squareExponent);
  }
  let alignedSquare = shiftLeftUint64(square, u32(max(0, exponentDifference)));
  let alignedProduct = shiftLeftUint64(product, u32(max(0, -exponentDifference)));
  if (isLessUint64(alignedSquare, alignedProduct)) { return -1.0; }
  let difference = subtractUint64(alignedSquare, alignedProduct);
  return squareRootAtExponent(uint64ToFloat(difference), min(squareExponent, productExponent));
}

fn discriminantRadical(quadratic: f32, linear: f32, constant: f32) -> f32 {
  let square = linear * linear;
  let product = (4.0 * quadratic) * constant;
  let discriminant = square - product;
  if (quadratic < 0.0) { return sqrt(discriminant); }
  // The products and subtraction round separately. Four float32 epsilons cover the relative
  // rounding, with one smallest normal added for products that can be flushed to zero.
  let error = 0.000000476837158203125 * (square + product) + MINIMUM_NORMAL_FLOAT;
  if (discriminant > error) { return sqrt(discriminant); }
  if (discriminant < -error) { return -1.0; }
  return getUncertainDiscriminantRadical(quadratic, abs(linear), constant);
}

// Starting outside the solid, solve the first zero of the quadratic on the unit interval.
// The sign-dependent formulas avoid cancellation when one root is much nearer than the other.
fn firstQuadraticContact(quadratic: f32, linear: f32, constant: f32) -> f32 {
  if (constant <= 0.0) { return 0.0; }
  if (quadratic >= 0.0 && linear >= 0.0) { return -1.0; }
  if (quadratic == 0.0) { return -constant / linear; }
  let coefficientScale = max(abs(quadratic), max(abs(linear), constant));
  let shift = clamp(-frexp(coefficientScale).exp, -126, 126);
  let scaledQuadratic = ldexp(quadratic, shift);
  let scaledLinear = ldexp(linear, shift);
  let scaledConstant = ldexp(constant, shift);
  if (scaledQuadratic == 0.0) { return -constant / linear; }
  if (scaledConstant == 0.0 && scaledLinear < 0.0) { return -constant / linear; }
  if (scaledQuadratic > 0.0 && scaledLinear == 0.0) { return -1.0; }
  let radical = discriminantRadical(scaledQuadratic, scaledLinear, scaledConstant);
  if (radical < 0.0) { return -1.0; }
  if (scaledLinear >= 0.0) {
    return (-scaledLinear - radical) / (2.0 * scaledQuadratic);
  }
  return (2.0 * scaledConstant) / (radical - scaledLinear);
}

fn cellFraction(originInteger: f32, originFraction: f32, velocity: f32, cell: u32, distance: f32) -> f32 {
  let lower = offsetToBoundary(cell, originInteger, originFraction);
  if (velocity != 0.0) {
    // At a slab endpoint, use the exact fraction. Re-evaluating distance * velocity can land
    // just inside the cell, enough to perturb a grazing root of the quadratic.
    if (distance == lower / velocity) { return 0.0; }
    if (distance == offsetToBoundary(cell + 1u, originInteger, originFraction) / velocity) { return 1.0; }
  }
  return clamp(fma(distance, velocity, -lower), 0.0, 1.0);
}

fn cellPosition(ray: TerrainRay, cell: vec2u, distance: f32) -> vec2f {
  return vec2f(
    cellFraction(ray.originInteger.x, ray.originFraction.x, ray.velocity.x, cell.x, distance),
    cellFraction(ray.originInteger.y, ray.originFraction.y, ray.velocity.y, cell.y, distance)
  );
}

fn intersectBilinearCell(ray: TerrainRay, cell: vec2u, interval: vec2f) -> f32 {
  let start = elevationValuesOffset + cell.y * GRID_WIDTH + cell.x;
  let elevations = vec4f(elevationValues[start], elevationValues[start + 1u],
    elevationValues[start + GRID_WIDTH], elevationValues[start + GRID_WIDTH + 1u]);
  if (!(isFiniteValue(elevations.x) && isFiniteValue(elevations.y) &&
        isFiniteValue(elevations.z) && isFiniteValue(elevations.w))) { return -1.0; }

  let lowerLeft = eyeRelativeHeight(elevations.x);
  let lowerRight = eyeRelativeHeight(elevations.y);
  let upperLeft = eyeRelativeHeight(elevations.z);
  let upperRight = eyeRelativeHeight(elevations.w);
  let eastSlope = lowerRight - lowerLeft;
  let rowSlope = upperLeft - lowerLeft;
  let mixedSlope = (upperRight - upperLeft) - eastSlope;

  let first = cellPosition(ray, cell, interval.x);
  let last = cellPosition(ray, cell, interval.y);
  let travel = last - first;
  let span = interval.y - interval.x;
  let heightAtEntry = mix(mix(lowerLeft, lowerRight, first.x), mix(upperLeft, upperRight, first.x), first.y);
  if (ray.groundSpeed == 0.0) {
    if (heightAtEntry >= 0.0) { return 0.0; }
    if (ray.upScaled >= 0.0) { return -1.0; }
    let contact = heightAtEntry / ray.upScaled;
    return select(-1.0, contact, contact <= interval.y);
  }
  let heightLinear = dot(vec2f(eastSlope, rowSlope) + mixedSlope * first.yx, travel);
  let heightQuadratic = mixedSlope * travel.x * travel.y;
  let constant = rayHeight(ray, interval.x) - heightAtEntry;
  let groundSpan = span * ray.groundSpeed;
  let groundEntry = interval.x * ray.groundSpeed;
  let linear = fma((2.0 * ray.curvatureScaled * groundEntry), groundSpan, span * ray.upScaled) -
    heightLinear;
  let quadratic = (ray.curvatureScaled * groundSpan) * groundSpan - heightQuadratic;
  let contact = firstQuadraticContact(quadratic, linear, constant);
  if (contact >= 0.0 && contact <= 1.0) { return fma(span, contact, interval.x); }

  // Keep inclusive distance and cell boundaries when the root expression rounds just past 1.
  let heightAtExit = mix(mix(lowerLeft, lowerRight, last.x), mix(upperLeft, upperRight, last.x), last.y);
  if (rayHeight(ray, interval.y) <= heightAtExit) { return interval.y; }
  return -1.0;
}

fn childOffset(ordinal: u32, directionMask: u32) -> vec2u {
  let bits = ordinal ^ directionMask;
  return vec2u(bits & 1u, bits >> 1u);
}

fn traceTerrain(ray: TerrainRay, distanceLimit: f32) -> TerrainTrace {
  let root = PYRAMID_LEVEL_COUNT - 1u;
  let directionMask = select(0u, 1u, ray.velocity.x < 0.0) | select(0u, 2u, ray.velocity.y < 0.0);
  var level = root;
  var blockCoordinates = vec2u(0u);
  var returningToParent = false;
  var bestDistance = distanceLimit;
  var found = false;
  // Each iteration either tests one block or resumes a parent after its last child. No stack, and
  // no data-sized level walk. Children follow the signs of the ray; shared borders remain closed
  // so valid cells can still supply hits when an adjacent cell is no-data.
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    if (!returningToParent) {
      let blockSize = pyramidLevelBlockSize(level);
      let lower = blockCoordinates * blockSize;
      let upper = min(lower + vec2u(blockSize), GRID_LAST_SAMPLE);
      let interval = getBlockInterval(ray, lower, upper, bestDistance);
      if (interval.x <= interval.y && (!found || interval.x < bestDistance)) {
        if (level == 0u) {
          let contact = intersectBilinearCell(ray, lower, interval);
          if (contact >= 0.0) {
            found = true;
            bestDistance = contact;
            if (contact == 0.0) { return TerrainTrace(0.0, iteration + 1u, TRACE_COMPLETE); }
          }
        } else {
          let peak = pyramid[pyramidOffset + pyramidLevelIndex(level, lower.x, lower.y)];
          let relativePeak = eyeRelativeHeight(peak);
          // Allow for float32 endpoint and bound arithmetic. An uncertain bound descends.
          let boundDistance = select(interval.y, interval.x, ray.upScaled >= 0.0);
          let boundGround = boundDistance * ray.groundSpeed;
          let guard = SKIP_ROUNDING_GUARD * (
            abs(peak * HEIGHT_SCALE) + abs(parameter(${a.eyeUp}u) * HEIGHT_SCALE) +
            boundDistance * abs(ray.upScaled) + (ray.curvatureScaled * boundGround) * boundGround
          );
          if (relativePeak + guard >= minimumRayHeight(ray, interval)) {
            blockCoordinates = blockCoordinates * 2u + childOffset(0u, directionMask);
            level--;
            continue;
          }
        }
      }
    }
    if (level == root) {
      return TerrainTrace(select(-1.0, bestDistance, found), iteration + 1u, TRACE_COMPLETE);
    }
    let ordinal = ((blockCoordinates.x & 1u) | ((blockCoordinates.y & 1u) << 1u)) ^ directionMask;
    let parent = blockCoordinates / 2u;
    returningToParent = ordinal == 3u;
    if (returningToParent) {
      blockCoordinates = parent;
      level++;
    } else {
      blockCoordinates = parent * 2u + childOffset(ordinal + 1u, directionMask);
    }
  }
  return TerrainTrace(select(-1.0, bestDistance, found), MAXIMUM_ITERATIONS, TRACE_ITERATION_LIMIT);
}

// Rigi's true ENU geometry from ground arc distance and apparent intersection height.
// Refraction affects the selected contact via ray.curvatureScaled, then drops out of the transform.
fn calculateHitEnu(direction: vec3f, ray: TerrainRay, distance: f32) -> vec3f {
  if (parameter(${a.curved}u) == 0.0) { return direction * distance; }
  let horizontal = direction.xy * distance;
  let arc = ray.groundSpeed * distance;
  let angle = arc / EARTH_RADIUS;
  let halfSine = sin(0.5 * angle);
  let oneMinusCosine = 2.0 * halfSine * halfSine;
  let height = rayHeight(ray, distance) / HEIGHT_SCALE;
  let eyeRadius = EARTH_RADIUS + parameter(${a.eyeUp}u) + parameter(${a.eyeUpRemainder}u);
  var sineOverAngle = 1.0;
  if (angle > 0.0) { sineOverAngle = sin(angle) / angle; }
  let tangent = horizontal * ((eyeRadius + height) / EARTH_RADIUS) * sineOverAngle;
  return vec3f(tangent, height * (1.0 - oneMinusCosine) - eyeRadius * oneMinusCosine);
}
`}var U=`
  let direction = cameraDirection(index);
  let groundSpeed = getScaledLength(vec3f(direction.xy, 0.0));
  let ray = TerrainRay(
    vec2f(parameter(${a.eyeColumnInteger}u), parameter(${a.eyeRowInteger}u)),
    vec2f(parameter(${a.eyeColumnFraction}u), parameter(${a.eyeRowFraction}u)),
    vec2f(
      dot(vec2f(parameter(${a.inverseAffine}u), parameter(${a.inverseAffine+1}u)), direction.xy),
      dot(vec2f(parameter(${a.inverseAffine+2}u), parameter(${a.inverseAffine+3}u)), direction.xy)
    ),
    groundSpeed,
    direction.z * HEIGHT_SCALE,
    parameter(${a.curvatureCoefficient}u) * HEIGHT_SCALE
  );
  let maximumDistance = parameter(${a.maximumDistance}u);
  let curved = parameter(${a.curved}u);
  var trace = TerrainTrace(-1.0, 0u, TRACE_INVALID);
  if (isFiniteValue(ray.originInteger.x) && isFiniteValue(ray.originInteger.y) &&
      isFiniteValue(ray.originFraction.x) && isFiniteValue(ray.originFraction.y) &&
      isFiniteValue(groundSpeed) &&
      isFiniteValue(ray.velocity.x) && isFiniteValue(ray.velocity.y) &&
      isFiniteValue(ray.upScaled) && isFiniteValue(ray.curvatureScaled) &&
      isFiniteValue(parameter(${a.eyeUp}u)) &&
      isFiniteValue(parameter(${a.eyeUpRemainder}u)) &&
      bitcast<u32>(parameter(${a.zero}u)) == 0u &&
      (curved == 0.0 || curved == 1.0) && ray.curvatureScaled >= 0.0 &&
      maximumDistance > 0.0 && maximumDistance <= MAXIMUM_TRACE_DISTANCE) {
    // A vertical ray always stays at zero ground distance. Keep its internal slant bound finite.
    var distanceLimit = MAXIMUM_FINITE_RANGE;
    if (groundSpeed > maximumDistance / MAXIMUM_FINITE_RANGE) {
      distanceLimit = min(maximumDistance / groundSpeed, MAXIMUM_FINITE_RANGE);
    }
    trace = traceTerrain(ray, distanceLimit);
  }
  var range = missingValue(0x7f800000u);
  var hit = vec3f(missingValue(0x7fc00000u));
  if (trace.distance >= 0.0) {
    let enu = calculateHitEnu(direction, ray, trace.distance);
    let candidateRange = getScaledLength(enu);
    if (isFiniteValue(candidateRange)) {
      range = candidateRange;
      hit = enu;
    } else if (trace.status == TRACE_COMPLETE) {
      trace.status = TRACE_INVALID;
    }
  }
  if (trace.iterationCount > atomicLoad(&summary[summaryOffset])) {
    atomicMax(&summary[summaryOffset], trace.iterationCount);
  }
  if (trace.status != TRACE_COMPLETE) { atomicAdd(&summary[summaryOffset + 1u], 1u); }
  if (trace.status == TRACE_ITERATION_LIMIT) { atomicOr(&summary[summaryOffset + 2u], 1u); }
  rangeOutput[rangeOutputOffset + index] = range;
  eastOutput[eastOutputOffset + index] = hit.x;
  northOutput[northOutputOffset + index] = hit.y;
  upOutput[upOutputOffset + index] = hit.z;`,W=V,G=`
  let hasHit = isFiniteValue(rangeOutput[rangeOutputOffset + index]);
  var depth = missingValue(0x7fc00000u);
  if (hasHit) {
    let hit = vec3f(eastOutput[eastOutputOffset + index], northOutput[northOutputOffset + index], upOutput[upOutputOffset + index]);
    depth = dot(hit, opticalAxis());
  }
  depthOutput[depthOutputOffset + index] = depth;
  skyOutput[skyOutputOffset + index] = select(1u, 0u, hasHit);`,K=[`range`,`zDepth`,`hitEast`,`hitNorth`,`hitUp`],q=[...K,`sky`,`status`],J=[`complete`,`converged`,`iterationCount`,`iterationLimitReached`,`unresolvedCount`],Y=5,ie=2,ae=8,X=8,oe=256,se={coordinateSpace:`planar`,metric:`native`,units:`meters`},ce=class{id;width;height;estimatedCommandNodeCount;graph;props;stride;pixelCount;maximumIterations;layout;constructor(t,r){let a=u(r,[`id`,`grid`,`spatialContext`,`cellSizeMode`,`elevation`,`imageWidth`,`imageHeight`,`stride`,`maximumIterations`,`parameters`,`output`]),o=a.id??`GPUTerrainCameraRangeImage`,l=te(a.grid),x=E(a.elevation),S=a.parameters;e(o,a.output&&typeof a.output==`object`,`output must contain the caller-owned image bands and status`);let C=u(a.output,q);e(o,C.status&&typeof C.status==`object`,`output.status must contain the five scalar status views`),m(o,C.status,J,e=>`output.status.${String(e)} is unsupported; use ${J.join(`, `)}`);let w=u(C.status,J),k={...C,status:w},A=a.spatialContext?c(a.spatialContext):se;f(`${o} spatialContext`,{...A,units:A.units??`meters`},{coordinateSpaces:[`planar`],units:[`meters`],measure:`distance`}),e(o,a.cellSizeMode===void 0||a.cellSizeMode===`uniform`,`cellSizeMode must be uniform for a local ENU grid`),n(o,l);let j=a.stride??1,{width:N,height:P,pixelCount:F}=i(o,a.imageWidth,a.imageHeight,j),I=a.maximumIterations??16384;_(o,`maximumIterations`,I,1,s),v(S,[`float32`],`${o} parameters`,o),h(o,`parameters`,S,28);for(let e of K)v(k[e],[`float32`],`${o} output.${e}`,o),h(o,`output.${e}`,k[e],F);v(k.sky,[`uint32`],`${o} output.sky`,o),h(o,`output.sky`,k.sky,F);for(let e of J)v(w[e],[`uint32`],`${o} output.status.${e}`,o),h(o,`output.status.${e}`,w[e],1);x.scale!==void 0&&b(o,`elevation.scale`,x.scale),x.offset!==void 0&&b(o,`elevation.offset`,x.offset),x.storage.kind===`texture`?T(`${o} elevation`,x,l):new d({id:`${o} elevation`,metadata:l,bands:[x]}),D(o,t,x,[]);let L=[...K.map(e=>k[e]),k.sky,...Object.values(w)];p(o,t,[S,...L]),O(o,L,[S,...ee(x)]);let R=ne(l,{firstBlockSize:1,footprint:`bilinear`}),z=R.levels.length+ie+Y;y(o,z);let B=t.device.limits;_(o,`device.limits.maxStorageBuffersPerShaderStage`,B.maxStorageBuffersPerShaderStage,ae);for(let e of[`maxComputeInvocationsPerWorkgroup`,`maxComputeWorkgroupSizeX`])_(o,`device.limits.${e}`,B[e],oe);_(o,`device.limits.maxComputeWorkgroupSizeY`,B.maxComputeWorkgroupSizeY,X);for(let e of[`width`,`height`])g(o,`grid.${e} canonicalization workgroups`,Math.ceil(l[e]/X),B.maxComputeWorkgroupsPerDimension);let V={grid:l,elevation:x,parameters:S,output:k};M(t,o,V,{"canonical elevation":Float32Array.BYTES_PER_ELEMENT*l.width*l.height,"max pyramid":Float32Array.BYTES_PER_ELEMENT*R.length,"pyramid fused parameters":re(R),"ray summary":Uint32Array.BYTES_PER_ELEMENT*3,"output image band":Float32Array.BYTES_PER_ELEMENT*F,parameters:Float32Array.BYTES_PER_ELEMENT*28}),this.id=o,this.graph=t,this.props=V,this.width=N,this.height=P,this.pixelCount=F,this.stride=j,this.maximumIterations=I,this.layout=R,this.estimatedCommandNodeCount=z}getCommandNodes(t){let{id:n,props:i,layout:a,pixelCount:o}=this;e(n,t===this.graph,`graph must match the graph supplied at construction`),M(t,n,i);let{grid:s,elevation:c,parameters:u,output:d}=i,{status:f}=d,p=k(t,n,c,s,!0),m=l(t,`${n}-max-pyramid`,`float32`,a.length),h=l(t,`${n}-ray-summary`,`uint32`,3),g=r,_=x(`settings`,u),v=[x(`rangeOutput`,d.range,`read_write`),x(`eastOutput`,d.hitEast,`read_write`),x(`northOutput`,d.hitNorth,`read_write`),x(`upOutput`,d.hitUp,`read_write`)];return[...p.nodes,...j(t,{id:`${n}-max-pyramid`,layout:a,values:p.band.storage.values,validity:p.band.validity,maximum:m}),C(t,{id:`${n}-reset-summary`,operation:g,view:h,type:`u32`,value:`0u`}),S(t,{id:`${n}-trace`,operation:g,variant:`trace`,invocationCount:o,bindings:[_,x(`elevationValues`,p.band.storage.values),x(`pyramid`,m),x(`summary`,h,`atomic`),...v],declarations:H(a),constants:{IMAGE_WIDTH:this.width,STRIDE:this.stride,MAXIMUM_ITERATIONS:this.maximumIterations},body:U}),S(t,{id:`${n}-publish-image`,operation:g,variant:`publish-image`,invocationCount:o,bindings:[_,...v.map(e=>({...e,access:`read`})),x(`depthOutput`,d.zDepth,`read_write`),x(`skyOutput`,d.sky,`read_write`)],declarations:W,body:G}),S(t,{id:`${n}-publish-status`,operation:g,variant:`publish-status`,invocationCount:1,bindings:[x(`summary`,h),...J.map(e=>x(e,f[e],`read_write`))],body:`
          let unresolved = summary[summaryOffset + 1u];
          let finished = select(0u, 1u, unresolved == 0u);
          complete[completeOffset] = finished;
          converged[convergedOffset] = finished;
          iterationCount[iterationCountOffset] = summary[summaryOffset];
          iterationLimitReached[iterationLimitReachedOffset] = summary[summaryOffset + 2u];
          unresolvedCount[unresolvedCountOffset] = unresolved;`})]}},Z=12*Math.PI/180,Q=Math.sin(Z),$=Math.cos(Z),le=R({parameters:B,createInputs({aspect:e}){return{grid:L({width:128,height:96,cellSize:10,origin:[0,960]}),elevation:Float32Array.from({length:12288},(e,t)=>{let n=t%128,r=(Math.floor(t/128)-48)/48,i=(n-42-8*Math.sin(4*r))/12,a=(n-83+11*r)/17;return(130+100*Math.exp(-(((r-.36)/.32)**2)))*Math.exp(-(i**2))+(120+180*Math.exp(-(((r+.34)/.38)**2)))*Math.exp(-(a**2))}),imageWidth:Math.max(24,Math.min(160,Math.round(72*e))),imageHeight:72}},build(e,{grid:t,elevation:n,imageWidth:r,imageHeight:i}){let a=e.upload(`terrain`,`float32`,n),s=e.allocate(`camera`,`float32`,28),c=r*i,l=e.allocate(`range`,`float32`,c),u=e.allocate(`sky`,`uint32`,c);e.graph.add(new ce(e.graph,{grid:t,elevation:I(a.view,t),imageWidth:r,imageHeight:i,parameters:s.view,output:{range:l.view,zDepth:e.allocate(`z-depth`,`float32`,c).view,hitEast:e.allocate(`hit-east`,`float32`,c).view,hitNorth:e.allocate(`hit-north`,`float32`,c).view,hitUp:e.allocate(`hit-up`,`float32`,c).view,sky:u.view,status:{complete:e.allocate(`complete`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view}}}));let d=i*1.1;return{outputs:{terrain:a,range:l,sky:u},update({eye:e,maximumDistance:n}){s.write(o({intrinsics:[d,0,r/2,0,d,i/2,0,0,1],cameraToEnu:[0,-Q,$,-1,0,0,0,-$,-Q],eye:[-20,480,e],maximumDistance:n,earthCurvature:!1},t))}}},interaction:z(B,{kind:`pad`,hint:`set range and elevation`,x:`maximumDistance`,y:`eye`,decorate:({maximumDistance:e,eye:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Limit ${e} m · eye ${t} m`})}),draw:({inputs:e,outputs:t,theme:n})=>[{layer:`raster`,context:!0,values:t.terrain,columns:e.grid.width,rows:e.grid.height,range:[0,300],hillshade:.6},{layer:`raster`,values:t.sky,columns:e.imageWidth,rows:e.imageHeight,ramp:`categorical`,categories:[n.muted,n.background]},{layer:`raster`,values:t.range,columns:e.imageWidth,rows:e.imageHeight,range:[100,1050],smoothing:!0}]});export{le as default};