import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-raster-DyQ7IG51.js";import{b as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,i as s,s as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,D as u,M as d,N as f,O as p,P as m,_ as h,j as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as y,r as b}from"./raster-component-forest-D3t3vqRS.js";import{i as x,n as S,r as C,t as w}from"./splat-scene-BBLMb_cA.js";import{d as T,m as E,s as D,t as O,u as k}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as A}from"./gpu-reduction-3lRYdrui.js";import{t as j}from"./gpu-segmented-reduction-CKOHljCl.js";import{t as M}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as N}from"./weak-component-forest-DgpVziQK.js";import{p as P}from"./wgsl-common-BKrfDSni.js";import{_ as ee,a as F,c as I,d as L,f as R,g as te,h as ne,i as z,l as B,m as re,n as ie,o as ae,r as oe,s as se,t as ce,u as le,v as ue}from"./splat-walkable-surface-parameters-CJwXGUyg.js";import{n as de}from"./define-run-CmSjKmXo.js";import{B as fe,V}from"./pointer-overlay-BrluZLp7.js";import{r as pe}from"./graph-k_NDdRny.js";import{fn as me}from"./entry-preview-BpX85BBF.js";var H=`
const FRAME_SIGMA: u32 = 0u;
const FRAME_MINIMUM_OPACITY: u32 = 1u;
const FRAME_MINIMUM_COSINE: u32 = 2u;
const FRAME_MAXIMUM_STEP: u32 = 3u;
const FRAME_MINIMUM_HEADROOM: u32 = 4u;
const FRAME_FLAT_SLOWNESS: u32 = 5u;
const FRAME_MINIMUM_FLOOR: u32 = 6u;
const FRAME_MAXIMUM_FLOOR: u32 = 7u;
`,he=`
${P}
const MAXIMUM_LOCAL_DISTANCE: f32 = ${k(F)};
fn isNavScalarInRange(value: f32, minimumValue: f32, maximumValue: f32) -> bool {
  return isFiniteValue(value) && value >= minimumValue && value <= maximumValue;
}
`,U=`
${he}
${H}
const MINIMUM_BODY_RADIUS: f32 = ${k(le)};
fn isNavFrameValid() -> bool {
  let minimumFloor = frame[frameOffset + FRAME_MINIMUM_FLOOR];
  let maximumFloor = frame[frameOffset + FRAME_MAXIMUM_FLOOR];
  let opacityWord = bitcast<u32>(frame[frameOffset + FRAME_MINIMUM_OPACITY]);
  // Refuse subnormal thresholds even on adapters that flush them in float comparisons.
  let opacityValid = (opacityWord & 0x7fffffffu) == 0u ||
    (opacityWord >= 0x00800000u && opacityWord <= 0x3f800000u);
  return isNavScalarInRange(frame[frameOffset + FRAME_SIGMA],
      ${k(R)}, ${k(16)}) &&
    opacityValid &&
    isNavScalarInRange(frame[frameOffset + FRAME_MINIMUM_COSINE],
      ${k(B)}, 1.0) &&
    isNavScalarInRange(frame[frameOffset + FRAME_MAXIMUM_STEP], 0.0, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(frame[frameOffset + FRAME_MINIMUM_HEADROOM],
      ${k(I)}, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(frame[frameOffset + FRAME_FLAT_SLOWNESS],
      ${k(L)}, ${k(ae)}) &&
    isNavScalarInRange(minimumFloor, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(maximumFloor, minimumFloor, MAXIMUM_LOCAL_DISTANCE);
}
`,W=`
const GRID_ORIGIN_X: u32 = 0u;
const GRID_ORIGIN_Y: u32 = 1u;
const GRID_COLUMN_SIZE: u32 = 2u;
const GRID_ROW_SIZE: u32 = 3u;
const GRID_PIXEL_OFFSET: u32 = 4u;
const GRID_MINIMUM_ELEVATION: u32 = 5u;
const GRID_LAYER_HEIGHT: u32 = 6u;
`,ge=`
const SHAPE_WORDS: u32 = 16u;
const SHAPE_SKIPPED: u32 = 0u;
const SHAPE_READY: u32 = 1u;
const SHAPE_INVALID: u32 = 2u;
const SHAPE_UNRESOLVED: u32 = 3u;
const SHAPE_STATE: u32 = 3u;
`,_e=`
${ge}
struct NavEllipsoid {
  center: vec3f,
  axes: mat3x3f,
  radii: vec3f,
}
fn getNavPreparedGroup(base: u32) -> vec4u {
  return vec4u(prepared[base], prepared[base + 1u], prepared[base + 2u], prepared[base + 3u]);
}
fn readNavEllipsoid(base: u32) -> NavEllipsoid {
  let center = getNavPreparedGroup(base);
  let first = getNavPreparedGroup(base + 4u);
  let second = getNavPreparedGroup(base + 8u);
  let third = getNavPreparedGroup(base + 12u);
  return NavEllipsoid(bitcast<vec3f>(center.xyz), mat3x3f(
    bitcast<vec3f>(first.xyz), bitcast<vec3f>(second.xyz), bitcast<vec3f>(third.xyz)),
    bitcast<vec3f>(vec3u(first.w, second.w, third.w)));
}
fn getNavMaximumRadius(radii: vec3f) -> f32 {
  return max(radii.x, max(radii.y, radii.z));
}
`,ve=`
const FRACTION_STEPS: u32 = 65535u;
fn getNavFraction(value: f32) -> f32 {
  return clamp(value, 0.0, 1.0) * f32(FRACTION_STEPS);
}
`,G=`
override WIDTH: u32;
override HEIGHT: u32;
override LAYERS: u32;
`,ye=`
${he}
${W}
${G}
const MINIMUM_CELL_SIZE: f32 = ${k(I)};
const MAXIMUM_CELL_SIZE: f32 = ${k(z)};
fn isNavLatticeValid() -> bool {
  let originX = lattice[latticeOffset + GRID_ORIGIN_X];
  let originY = lattice[latticeOffset + GRID_ORIGIN_Y];
  let columnSize = lattice[latticeOffset + GRID_COLUMN_SIZE];
  let rowSize = lattice[latticeOffset + GRID_ROW_SIZE];
  let pixelOffset = lattice[latticeOffset + GRID_PIXEL_OFFSET];
  let minimumElevation = lattice[latticeOffset + GRID_MINIMUM_ELEVATION];
  let layerHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT];
  let offsetWord = bitcast<u32>(pixelOffset) & 0x7fffffffu;
  if ((offsetWord != 0u && bitcast<u32>(pixelOffset) != 0x3f000000u) ||
      !isNavScalarInRange(originX, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) ||
      !isNavScalarInRange(originY, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) ||
      !isNavScalarInRange(abs(columnSize), MINIMUM_CELL_SIZE, MAXIMUM_CELL_SIZE) ||
      !isNavScalarInRange(abs(rowSize), MINIMUM_CELL_SIZE, MAXIMUM_CELL_SIZE) ||
      !isNavScalarInRange(minimumElevation, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) ||
      !isNavScalarInRange(layerHeight, MINIMUM_CELL_SIZE, MAXIMUM_CELL_SIZE)) { return false; }
  let lastX = fma(f32(WIDTH - 1u) + pixelOffset, columnSize, originX);
  let lastY = fma(f32(HEIGHT - 1u) + pixelOffset, rowSize, originY);
  let gridTop = fma(f32(LAYERS), layerHeight, minimumElevation);
  return isNavScalarInRange(lastX, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(lastY, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
    isNavScalarInRange(gridTop, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE);
}
`,be=`
${M}
${W}
${G}
${_e}
${ve}
override MAXIMUM_REACH: u32;

// The center and axes are kept in a local frame; offsets in this function are relative to
// the ellipsoid center. Whiten the line, project its origin onto the line's normal plane,
// and solve the remaining one-dimensional intersection with the unit sphere.
fn scatterNavColumn(shape: NavEllipsoid, column: u32, row: u32, displacement: vec2f,
    heightAboveBottom: f32, heightRemainder: f32) {
  let radiusScale = getNavMaximumRadius(shape.radii);
  let inverseAxes = transpose(shape.axes);
  let relativeRadii = shape.radii / radiusScale;
  let vertical = inverseAxes[2] / relativeRadii;
  let verticalLength = length(vertical);
  let direction = vertical / verticalLength;
  let displaced = (inverseAxes * vec3f(displacement / radiusScale, 0.0)) / relativeRadii;
  let projection = dot(displaced, direction);
  let nearest = fma(vec3f(-projection), direction, displaced);
  let remaining = 1.0 - dot(nearest, nearest);
  if (remaining < 0.0) { return; }
  let radial = sqrt(remaining);
  let layerHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT];
  let verticalMetersPerUnit = radiusScale / verticalLength;
  let bottomMeters = fma(-projection - radial, verticalMetersPerUnit, heightAboveBottom) + heightRemainder;
  let topMeters = fma(-projection + radial, verticalMetersPerUnit, heightAboveBottom) + heightRemainder;
  if (topMeters < 0.0 || bottomMeters >= f32(LAYERS) * layerHeight) { return; }
  let bottom = bottomMeters / layerHeight;
  let top = topMeters / layerHeight;

  let gradient = shape.axes * (fma(vec3f(radial), direction, nearest) / relativeRadii);
  let cosine = clamp(gradient.z / length(gradient), 0.0, 1.0);
  let firstLayer = u32(clamp(floor(bottom), 0.0, f32(LAYERS - 1u)));
  let lastLayer = u32(clamp(floor(top), 0.0, f32(LAYERS - 1u)));
  let horizontalIndex = column + WIDTH * row;
  for (var layer = firstLayer; layer <= lastLayer; layer += 1u) {
    let voxelIndex = horizontalIndex + WIDTH * HEIGHT * layer;
    let base = voxelsOffset + 3u * voxelIndex;
    // Round the obstruction bottom downward and its top upward. Inverted bottom keys make
    // atomicMax select the lowest bottom; the extra one reserves zero for an empty voxel.
    let bottomKey = FRACTION_STEPS + 1u - u32(floor(getNavFraction(bottom - f32(layer))));
    let heightKey = u32(ceil(getNavFraction(top - f32(layer))));
    // Material continuing through a layer wins the top test and supplies no floor normal.
    // The same tie rule selects the steeper cosine when quantized top heights agree.
    let passesThrough = topMeters >= f32(layer + 1u) * layerHeight;
    let cosineKey = select(u32(floor(getNavFraction(cosine))), 0u, passesThrough);
    let topKey = (heightKey << 16u) | (FRACTION_STEPS - cosineKey);
    atomicMax(&voxels[base], bottomKey);
    atomicMax(&voxels[base + 1u], topKey);
    if (!passesThrough) {
      // Positive float32 words have the same order as their heights. Reserve +0 for
      // either signed zero, and keep full precision for step heights.
      atomicMax(&voxels[base + 2u], select(0u, bitcast<u32>(topMeters), topMeters > 0.0));
    }
  }
}
`,xe=`
  let base = preparedOffset + SHAPE_WORDS * index;
  let shapeState = prepared[base + SHAPE_STATE];
  invalidFlags[invalidFlagsOffset + index] = u32(shapeState == SHAPE_INVALID);
  unresolvedFlags[unresolvedFlagsOffset + index] = u32(shapeState == SHAPE_UNRESOLVED);
  reachFlags[reachFlagsOffset + index] = 0u;
  if (shapeState != SHAPE_READY || latticeReady[latticeReadyOffset] == 0u) { return; }
  let shape = readNavEllipsoid(base);
  let origin = vec2f(lattice[latticeOffset + GRID_ORIGIN_X], lattice[latticeOffset + GRID_ORIGIN_Y]);
  let spacing = vec2f(lattice[latticeOffset + GRID_COLUMN_SIZE], lattice[latticeOffset + GRID_ROW_SIZE]);
  let pixelOffset = lattice[latticeOffset + GRID_PIXEL_OFFSET];
  let inverseAxes = transpose(shape.axes);
  let halfWidth = length(inverseAxes[0] * shape.radii);
  let halfDepth = length(inverseAxes[1] * shape.radii);
  let halfHeight = length(inverseAxes[2] * shape.radii);

  let gridBottom = lattice[latticeOffset + GRID_MINIMUM_ELEVATION];
  let gridHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT] * f32(LAYERS);
  let heightAboveBottom = shape.center.z - gridBottom;
  let heightRemainder = getAdditionRoundingError(shape.center.z, -gridBottom, heightAboveBottom);
  if ((heightAboveBottom + halfHeight) + heightRemainder < 0.0 ||
      (heightAboveBottom - halfHeight) + heightRemainder >= gridHeight) { return; }

  let relativeCenter = shape.center.xy - origin;
  // Keep the low word of (center - origin). A sampled world coordinate may cancel
  // the high word while leaving a residual comparable to a small ellipsoid's radius.
  let centerRemainder = vec2f(
    getAdditionRoundingError(shape.center.x, -origin.x, relativeCenter.x),
    getAdditionRoundingError(shape.center.y, -origin.y, relativeCenter.y));
  let pixelCenter = relativeCenter / spacing - vec2f(pixelOffset);
  // Form the footprint endpoints in meters so the subtraction can retain a small
  // difference between a distant center and a wide ellipsoid's extent. Pad outward
  // for rounding in the projected radii and near integer pixel centers.
  let spacingMagnitude = abs(spacing);
  let axisSigns = sign(spacing);
  let signedCenter = relativeCenter * axisSigns;
  let signedRemainder = centerRemainder * axisSigns;
  let extents = vec2f(halfWidth, halfDepth);
  let padding = max(spacingMagnitude * 0.002, extents * 0.000000954);
  let lowerMeters = (signedCenter - extents) + signedRemainder - padding;
  let upperMeters = (signedCenter + extents) + signedRemainder + padding;
  let lowerBound = max(ceil(lowerMeters / spacingMagnitude - vec2f(pixelOffset)), vec2f(0.0));
  let upperBound = min(floor(upperMeters / spacingMagnitude - vec2f(pixelOffset)),
    vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u)));
  if (any(lowerBound > upperBound)) { return; }
  let nearestPixel = vec2i(floor(pixelCenter + vec2f(0.5)));
  let lower = max(vec2i(lowerBound), nearestPixel - vec2i(i32(MAXIMUM_REACH)));
  let upper = min(vec2i(upperBound), nearestPixel + vec2i(i32(MAXIMUM_REACH)));
  if (any(lower > vec2i(lowerBound)) || any(upper < vec2i(upperBound))) {
    reachFlags[reachFlagsOffset + index] = 1u;
  }
  for (var row = lower.y; row <= upper.y; row += 1) {
    for (var column = lower.x; column <= upper.x; column += 1) {
      let pixel = vec2f(f32(column), f32(row)) + vec2f(pixelOffset);
      let displacement = fma(pixel, spacing, -relativeCenter) - centerRemainder;
      scatterNavColumn(shape, u32(column), u32(row), displacement, heightAboveBottom, heightRemainder);
    }
  }
`,Se=`
${H}
${W}
${G}
${ve}
`,Ce=`
  // Scratch rows contain meters above the base and cosine; zero cosine is no floor.
  let result = floorsOffset + 2u * index;
  floors[result] = 0.0;
  floors[result + 1u] = 0.0;
  if (ready[readyOffset] == 0u) { return; }
  let minimumElevation = lattice[latticeOffset + GRID_MINIMUM_ELEVATION];
  let layerHeight = lattice[latticeOffset + GRID_LAYER_HEIGHT];
  let minimumFloor = frame[frameOffset + FRAME_MINIMUM_FLOOR];
  let maximumFloor = frame[frameOffset + FRAME_MAXIMUM_FLOOR];
  let minimumCosine = frame[frameOffset + FRAME_MINIMUM_COSINE];
  let headroom = frame[frameOffset + FRAME_MINIMUM_HEADROOM];
  var nearestObstruction = f32(LAYERS);
  // Descend once. Each candidate sees the bottom of the nearest occupied layer above
  // it. A lower qualifying candidate replaces any higher one already written.
  for (var layer = LAYERS; layer > 0u; layer -= 1u) {
    let layerIndex = layer - 1u;
    let voxel = voxelsOffset + 3u * (index + layerIndex * WIDTH * HEIGHT);
    let bottomKey = voxels[voxel];
    if (bottomKey == 0u) { continue; }
    let topKey = voxels[voxel + 1u];
    let headroomTop = f32(layerIndex) + f32(topKey >> 16u) / f32(FRACTION_STEPS);
    let cosine = f32(FRACTION_STEPS - (topKey & FRACTION_STEPS)) / f32(FRACTION_STEPS);
    let height = bitcast<f32>(voxels[voxel + 2u]);
    let elevation = height + minimumElevation;
    if (cosine >= minimumCosine && (nearestObstruction - headroomTop) * layerHeight >= headroom &&
        elevation >= minimumFloor && elevation <= maximumFloor) {
      floors[result] = height;
      floors[result + 1u] = cosine;
    }
    nearestObstruction = f32(layerIndex) + f32(FRACTION_STEPS + 1u - bottomKey) / f32(FRACTION_STEPS);
  }
`,we=`
${M}
${H}
${W}
override WIDTH: u32;
override HEIGHT: u32;
fn isNavCliff(neighbor: u32, height: f32, maximumStep: f32) -> bool {
  let base = floorsOffset + 2u * neighbor;
  if (floors[base + 1u] <= 0.0) { return false; }
  let lower = min(floors[base], height);
  let higher = max(floors[base], height);
  let difference = higher - lower;
  return difference > maximumStep ||
    (difference == maximumStep && getAdditionRoundingError(higher, -lower, difference) > 0.0);
}
`,Te=`
  let base = floorsOffset + 2u * index;
  let height = floors[base];
  let cosine = floors[base + 1u];
  let column = index % WIDTH;
  let row = index / WIDTH;
  let maximumStep = frame[frameOffset + FRAME_MAXIMUM_STEP];
  var walkable = cosine > 0.0;
  if (walkable && column > 0u) {
    walkable = !isNavCliff(index - 1u, height, maximumStep);
  }
  if (walkable && column + 1u < WIDTH) {
    walkable = !isNavCliff(index + 1u, height, maximumStep);
  }
  if (walkable && row > 0u) {
    walkable = !isNavCliff(index - WIDTH, height, maximumStep);
  }
  if (walkable && row + 1u < HEIGHT) {
    walkable = !isNavCliff(index + WIDTH, height, maximumStep);
  }
  validity[validityOffset + index] = u32(walkable);
  if (walkable) {
    elevation[elevationOffset + index] =
      bitcast<u32>(height + lattice[latticeOffset + GRID_MINIMUM_ELEVATION]);
    slowness[slownessOffset + index] = bitcast<u32>(frame[frameOffset + FRAME_FLAT_SLOWNESS] / cosine);
  } else {
    // Write quiet NaN through u32 bindings to preserve the missing value on every adapter.
    elevation[elevationOffset + index] = 0x7fc00000u;
    slowness[slownessOffset + index] = 0x7fc00000u;
  }
`,Ee=`
${_e}
${M}
const CONTACT_ROUNDING_PAD: f32 = 0.00001;
const CONTACT_TOLERANCE: f32 = 4.0 * CONTACT_ROUNDING_PAD;

fn getNavCapsuleContact(shape: NavEllipsoid, position: vec3f, radius: f32, halfLength: f32) -> u32 {
  let largestRadius = getNavMaximumRadius(shape.radii);
  let scale = max(largestRadius, radius);
  let delta = position - shape.center;
  // Restore the part lost in the center subtraction when a long capsule endpoint nearly
  // cancels it. Near cancellation the subsequent sum or difference is exact.
  let axialRemainder = getAdditionRoundingError(position.z, -shape.center.z, delta.z);
  let originalLower = (delta.z - halfLength) + axialRemainder;
  let originalUpper = (delta.z + halfLength) + axialRemainder;
  let broadReach = largestRadius + radius + 5.0 * CONTACT_ROUNDING_PAD * scale;
  if (any(abs(delta.xy) > vec2f(broadReach)) ||
      originalLower > broadReach || originalUpper < -broadReach) { return 0u; }

  let inverseAxes = transpose(shape.axes);
  let relativeRadii = shape.radii / scale;
  let squareRadii = relativeRadii * relativeRadii;
  let horizontal = delta.xy / scale;
  // Any nearest axis point is a clamp of an ellipsoid point's Z to the original segment.
  // Restrict the search to those Z intervals, with padding for float32 axis rotation.
  let axialReach = largestRadius + CONTACT_ROUNDING_PAD * scale;
  let segmentLower = clamp(-axialReach, originalLower, originalUpper) / scale;
  let segmentUpper = clamp(axialReach, originalLower, originalUpper) / scale;
  let contactLimit = radius / scale + CONTACT_TOLERANCE;
  var lower = segmentLower;
  var upper = segmentUpper;
  for (var round = 0u; round < 22u; round += 1u) {
    let height = 0.5 * (lower + upper);
    let axisPoint = vec3f(horizontal, height);
    let pointInAxes = inverseAxes * axisPoint;
    let unitPoint = pointInAxes / relativeRadii;
    if (dot(unitPoint, unitPoint) <= 1.0) { return 1u; }

    // The stationary projection has u_i = r_i p_i / (r_i^2 + lambda) in unit-sphere
    // coordinates. Its length decreases with lambda. The norm of the numerator is
    // an upper bound because replacing all denominators by lambda increases the norm.
    let numerator = relativeRadii * pointInAxes;
    var lambdaLower = 0.0;
    var lambdaUpper = length(numerator);
    for (var refinement = 0u; refinement < 28u; refinement += 1u) {
      let lambda = 0.5 * (lambdaLower + lambdaUpper);
      let unitCandidate = numerator / (squareRadii + vec3f(lambda));
      if (dot(unitCandidate, unitCandidate) > 1.0) {
        lambdaLower = lambda;
      } else {
        lambdaUpper = lambda;
      }
    }
    let projected = numerator / (squareRadii + vec3f(lambdaUpper));
    let ellipsoidPoint = shape.axes * (relativeRadii * normalize(projected));
    let nearestAxisPoint = vec3f(horizontal, clamp(ellipsoidPoint.z, segmentLower, segmentUpper));
    if (length(nearestAxisPoint - ellipsoidPoint) + CONTACT_ROUNDING_PAD <= contactLimit) {
      return 1u;
    }
    let difference = axisPoint - ellipsoidPoint;
    let separation = length(difference);
    if (separation > 0.0) {
      let normal = difference / separation;
      let support = length(relativeRadii * (inverseAxes * normal));
      let endpoint = select(segmentUpper, segmentLower, normal.z >= 0.0);
      let lowerBound = dot(normal, vec3f(horizontal, endpoint)) - support;
      if (lowerBound - CONTACT_ROUNDING_PAD > contactLimit) { return 0u; }
    }
    if (difference.z > 0.0) {
      upper = height;
    } else {
      lower = height;
    }
    if (upper - lower <= 0.0000005) { break; }
  }
  return 2u;
}
`,K=`GPUSplatWalkableSurface`;function De(e,t,n,i,a,o,s){let{positions:c,radii:l,halfLengths:u}=n,d=c.length,f=r(e,`${t}-capsule-invalid-flags`,`uint32`,d),p=r(e,`${t}-capsule-unresolved-flags`,`uint32`,d),m=[];if(d>0){m.push(D(e,{id:`${t}-validate-capsules`,operation:K,invocationCount:d,bindings:[T(`positions`,c),T(`radii`,l),T(`halfLengths`,u),T(`frame`,a),T(`invalidFlags`,f,`read_write`)],declarations:U+Oe,body:`
        let center = readNavCapsuleCenter(index);
        let valid = isNavScalarInRange(center.x, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(center.y, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(center.z, -MAXIMUM_LOCAL_DISTANCE, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(radii[radiiOffset + index], MINIMUM_BODY_RADIUS, MAXIMUM_LOCAL_DISTANCE) &&
          isNavScalarInRange(halfLengths[halfLengthsOffset + index], 0.0, MAXIMUM_LOCAL_DISTANCE);
        invalidFlags[invalidFlagsOffset + index] = u32(!valid);
      `}));let r=s>0?ke(e,t,m,n,o,f,s):void 0;m.push(D(e,{id:`${t}-publish-capsules`,operation:K,invocationCount:d,bindings:[T(`frame`,a),T(`invalidFlags`,f),...r?[T(`capsuleCodes`,r)]:[],T(`collides`,i.collides,`read_write`),T(`validity`,i.validity,`read_write`),T(`unresolvedFlags`,p,`read_write`)],declarations:U,body:`
        let validInput = invalidFlags[invalidFlagsOffset + index] == 0u;
        let code = ${r?`capsuleCodes[capsuleCodesOffset + index]`:`0u`};
        let unresolved = validInput && (!isNavFrameValid() || code == 2u);
        collides[collidesOffset + index] = u32(validInput && (unresolved || code == 1u));
        validity[validityOffset + index] = u32(validInput && !unresolved);
        unresolvedFlags[unresolvedFlagsOffset + index] = u32(unresolved);
      `}))}let{invalidCount:h,unresolvedCount:g,complete:_}=i.status;return m.push(...q(e,`${t}-capsules-invalid-count`,f,h,`sum`),...q(e,`${t}-capsules-unresolved-count`,p,g,`sum`),D(e,{id:`${t}-publish-capsules-status`,operation:K,invocationCount:1,bindings:[T(`invalidCount`,h),T(`unresolvedCount`,g),T(`complete`,_,`read_write`)],body:`complete[completeOffset] = u32(invalidCount[invalidCountOffset] == 0u && unresolvedCount[unresolvedCountOffset] == 0u);`})),m}var Oe=`
fn readNavCapsuleCenter(capsuleIndex: u32) -> vec3f {
  let base = positionsOffset + 3u * capsuleIndex;
  return vec3f(positions[base], positions[base + 1u], positions[base + 2u]);
}
`;function ke(e,t,n,{positions:i,radii:a,halfLengths:o},s,c,l){let u=i.length,d=l*u,f=r(e,`${t}-capsule-pair-codes`,`uint32`,d),p=r(e,`${t}-capsule-codes`,`uint32`,u),m=r(e,`${t}-capsule-segment-offsets`,`uint32`,u+1),h=`override SCENE_COUNT: u32;`,g={SCENE_COUNT:l};return n.push(D(e,{id:`${t}-capsule-segments`,operation:K,invocationCount:u+1,bindings:[T(`segments`,m,`read_write`)],constants:g,declarations:h,body:`segments[segmentsOffset + index] = SCENE_COUNT * index;`}),D(e,{id:`${t}-test-capsule-pairs`,operation:K,invocationCount:d,bindings:[T(`positions`,i),T(`radii`,a),T(`halfLengths`,o),T(`prepared`,s),T(`invalidFlags`,c),T(`pairCodes`,f,`read_write`)],constants:g,declarations:h+Ee+Oe,body:`
        let capsuleIndex = index / SCENE_COUNT;
        let base = preparedOffset + (index % SCENE_COUNT) * SHAPE_WORDS;
        let shapeState = prepared[base + SHAPE_STATE];
        var code = 0u;
        if (invalidFlags[invalidFlagsOffset + capsuleIndex] == 0u) {
          if (shapeState == SHAPE_READY) {
            code = getNavCapsuleContact(readNavEllipsoid(base), readNavCapsuleCenter(capsuleIndex),
              radii[radiiOffset + capsuleIndex], halfLengths[halfLengthsOffset + capsuleIndex]);
          } else if (shapeState != SHAPE_SKIPPED) {
            code = 2u;
          }
        }
        pairCodes[pairCodesOffset + index] = code;
      `}),...new j({id:`${t}-reduce-capsule-pairs`,input:f,segmentOffsets:m,output:p,operation:`max`}).getCommandNodes(e)),p}function q(e,t,n,r,i){return n.length===0?[O(e,{id:t,operation:K,view:r,type:`u32`,value:`0u`})]:new A({id:t,input:n,output:r,operation:i}).getCommandNodes(e)}var J=`GPUSplatWalkableSurface`;function Ae(e,t){let{id:n,grid:i,scene:a,output:o,cellCount:s,layerCount:l,maximumReachCells:u,capsules:d}=t,{occupancy:f,status:p}=o,{parameters:m,nodes:h}=c(e,`${n}-lattice`,t.latticeValues),{parameters:g,nodes:_}=c(e,`${n}-frame`,t.frameValues),v=[...h,..._],y=s*l,b=a.positions.length,x=r(e,`${n}-layer-accumulator`,`uint32`,3*y),S=r(e,`${n}-prepared`,`uint32`,16*b),C=r(e,`${n}-invalid-flags`,`uint32`,b),w=r(e,`${n}-unresolved-flags`,`uint32`,b),E=r(e,`${n}-reach-flags`,`uint32`,b),k=r(e,`${n}-lattice-ready`,`uint32`,1),A=r(e,`${n}-raster-ready`,`uint32`,1),j=r(e,`${n}-floors`,`float32x2`,s),M={WIDTH:i.width,HEIGHT:i.height,LAYERS:l};v.push(D(e,{id:`${n}-validate-lattice`,operation:J,invocationCount:1,bindings:[T(`lattice`,m),T(`latticeReady`,k,`read_write`)],constants:M,declarations:ye,body:`latticeReady[latticeReadyOffset] = u32(isNavLatticeValid());`}),O(e,{id:`${n}-clear-layers`,operation:J,view:x,type:`u32`,value:`0u`})),b>0&&(v.push(je(e,t,g,S)),v.push(D(e,{id:`${n}-slice-ellipsoids`,operation:J,invocationCount:b,bindings:[T(`lattice`,m),T(`latticeReady`,k),T(`prepared`,S),T(`voxels`,x,`atomic`),T(`invalidFlags`,C,`read_write`),T(`unresolvedFlags`,w,`read_write`),T(`reachFlags`,E,`read_write`)],constants:{...M,MAXIMUM_REACH:u},declarations:be,body:xe})));for(let[t,r,i,a]of[[`invalid-count`,C,p.invalidCount,`sum`],[`unresolved-count`,w,p.unresolvedCount,`sum`],[`candidate-overflow`,E,p.candidateOverflow,`max`]])v.push(...q(e,`${n}-${t}`,r,i,a));v.push(D(e,{id:`${n}-raster-ready`,operation:J,invocationCount:1,bindings:[T(`frame`,g),T(`latticeReady`,k),T(`invalidCount`,p.invalidCount),T(`unresolvedCount`,p.unresolvedCount),T(`candidateOverflow`,p.candidateOverflow),T(`ready`,A,`read_write`)],declarations:U,body:`
        ready[readyOffset] = u32(latticeReady[latticeReadyOffset] != 0u && isNavFrameValid() &&
          invalidCount[invalidCountOffset] == 0u &&
          unresolvedCount[unresolvedCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u);
      `}),D(e,{id:`${n}-publish-occupancy`,operation:J,invocationCount:y,bindings:[T(`voxels`,x),T(`occupancy`,f,`read_write`)],body:`
        occupancy[occupancyOffset + index] =
          u32(voxels[voxelsOffset + 3u * index] != 0u);
      `}),D(e,{id:`${n}-choose-floors`,operation:J,invocationCount:s,bindings:[T(`lattice`,m),T(`frame`,g),T(`voxels`,x),T(`ready`,A),T(`floors`,j,`read_write`)],constants:M,declarations:Se,body:Ce}),D(e,{id:`${n}-publish-slowness`,operation:J,invocationCount:s,bindings:[T(`lattice`,m),T(`frame`,g),T(`floors`,j),T(`validity`,o.validity,`read_write`),{name:`elevation`,view:o.elevation,type:`u32`,access:`read_write`},{name:`slowness`,view:o.slowness,type:`u32`,access:`read_write`}],constants:{WIDTH:i.width,HEIGHT:i.height},declarations:we,body:Te})),v.push(...Me(e,t));let{collisions:N}=o;return d&&N&&v.push(...De(e,n,d,N,g,S,b)),v.push(D(e,{id:`${n}-publish-status`,operation:J,invocationCount:1,bindings:[T(`ready`,A),T(`converged`,p.converged),...N?[T(`collisionComplete`,N.status.complete)]:[],T(`approximation`,p.approximation,`read_write`),T(`complete`,p.complete,`read_write`)],body:`
      approximation[approximationOffset] = 1u;
      complete[completeOffset] = u32(ready[readyOffset] != 0u && converged[convergedOffset] != 0u
        ${N?`&& collisionComplete[collisionCompleteOffset] != 0u`:``});
    `})),v}function je(e,{id:t,scene:n},r,i){let{positions:a,scales:o,rotations:s,opacities:c,mask:l}=n;return D(e,{id:`${t}-prepare-scene`,operation:J,invocationCount:a.length,bindings:[T(`positions`,a),T(`scales`,o),T(`rotations`,s),T(`opacities`,c),...l?[T(`sceneMask`,l)]:[],T(`frame`,r),T(`prepared`,i,`read_write`)],declarations:x+U+ge+`
      fn storeNavShapeGroup(base: u32, values: vec3f, fourth: u32) {
        prepared[base] = bitcast<u32>(values.x);
        prepared[base + 1u] = bitcast<u32>(values.y);
        prepared[base + 2u] = bitcast<u32>(values.z);
        prepared[base + 3u] = fourth;
      }
    `,body:`
      let base = preparedOffset + SHAPE_WORDS * index;
      prepared[base + SHAPE_STATE] = SHAPE_SKIPPED;
      ${l?`if (sceneMask[sceneMaskOffset + index] == 0u) { return; }`:``}
      let positionBase = positionsOffset + 3u * index;
      let scaleBase = scalesOffset + 3u * index;
      let rotationBase = rotationsOffset + 4u * index;
      let center = vec3f(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
      let deviations = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
      let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
        rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
      let opacity = opacities[opacitiesOffset + index];
      if (!isSplatRowValid(center, deviations, rotation, opacity)) {
        prepared[base + SHAPE_STATE] = SHAPE_INVALID;
        return;
      }
      if (!isNavFrameValid() || opacity < frame[frameOffset + FRAME_MINIMUM_OPACITY]) { return; }
      let radii = deviations * frame[frameOffset + FRAME_SIGMA];
      let largest = max(radii.x, max(radii.y, radii.z));
      let smallest = min(radii.x, min(radii.y, radii.z));
      if (any(abs(center) > vec3f(MAXIMUM_LOCAL_DISTANCE)) || !isFiniteValue(largest) ||
          largest > MAXIMUM_LOCAL_DISTANCE || smallest < MINIMUM_BODY_RADIUS ||
          smallest < largest * ${k(se)}) {
        prepared[base + SHAPE_STATE] = SHAPE_UNRESOLVED;
        return;
      }
      let axes = getSplatRotationMatrix(rotation);
      storeNavShapeGroup(base, center, SHAPE_READY);
      storeNavShapeGroup(base + 4u, axes[0], bitcast<u32>(radii.x));
      storeNavShapeGroup(base + 8u, axes[1], bitcast<u32>(radii.y));
      storeNavShapeGroup(base + 12u, axes[2], bitcast<u32>(radii.z));
    `})}function Me(e,{id:t,grid:n,regionInput:i,cellCount:a,maximumIterations:o,output:s}){let c=`${t}-regions`,{layout:l}=E(e,{id:c,operation:J,bindings:[],invocationCount:a,workgroupSize:256}),u=r(e,`${c}-vertex-mask`,`uint32`,a),d=r(e,`${c}-parents`,`uint32`,a),f=r(e,`${c}-forest-ready`,`uint32`,1),{converged:p,iterationLimitReached:m}=s.status;return[...b(e,c,J,{grid:n,input:i,connectivity:4,maximumIterations:o},s.status,u,d,f,l.x*l.y*l.z),D(e,{id:`${c}-labels`,operation:J,variant:`minimum-cell-labels`,invocationCount:a,bindings:[T(`parents`,d),T(`labels`,s.regionLabels,`read_write`)],body:`labels[labelsOffset + index] = parents[parentsOffset + index];`}),D(e,{id:`${c}-status`,operation:J,variant:`component-status`,invocationCount:1,bindings:[T(`converged`,p),T(`iterationLimitReached`,m,`read_write`)],body:`iterationLimitReached[iterationLimitReachedOffset] = u32(converged[convergedOffset] == 0u);`})]}var Y=[`invalidCount`,`unresolvedCount`,`candidateOverflow`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`],X=[`invalidCount`,`unresolvedCount`,`complete`],Z=[`occupancy`,`elevation`,`slowness`,`validity`,`regionLabels`],Ne=24,Pe=class{id;spatialContext;estimatedCommandNodeCount;plan;bindingViews;constructor(r){let o=i(r,[`id`,`scene`,`grid`,`minimumElevation`,`layerHeight`,`layerCount`,`parameters`,`latticeParameters`,`spatialContext`,`maximumReachCells`,`maximumIterations`,`capsules`,`output`,`sigmaLevel`,`minimumOpacity`,`maximumSlopeDegrees`,`maximumStepHeight`,`minimumHeadroom`,`flatSlowness`,`minimumFloorElevation`,`maximumFloorElevation`]),c=o.id??`gpu-splat-walkable-surface`;this.id=c,this.spatialContext=n(c,o.spatialContext??{coordinateSpace:`planar`,metric:`native`,units:`meters`},{coordinateSpaces:[`planar`],metrics:[`native`],units:[`meters`],measure:`distance`}),e(c,this.spatialContext.units===`meters`,`spatialContext.units must be meters`);let l=ee(c,o.grid),{minimumElevation:u,layerHeight:f,layerCount:b,parameters:x,latticeParameters:T}=o,E=ue(c,l,b),D=ne(c,l,u,f,b);T!==void 0&&Q(c,`latticeParameters`,T,`float32`,7);let O=o.maximumIterations??32,k=o.maximumReachCells??8;h(c,`maximumIterations`,O,1,y),h(c,`maximumReachCells`,k,1,8);let A=te(c,o);x!==void 0&&Q(c,`parameters`,x,`float32`,8),e(c,o.scene!=null,`scene must contain packed Gaussian columns`);let j=w(o.scene),M=S(c,j);p(c,`scene row count`,M,oe);let P={"scene.positions":j.positions,"scene.scales":j.scales,"scene.rotations":j.rotations,"scene.opacities":j.opacities,"scene.mask":j.mask,parameters:x,latticeParameters:T};e(c,o.output!=null,`output must contain packed raster views and status`);let F=i(o.output,[...Z,`status`,`collisions`]);e(c,F.status!=null,`output.status must contain one-row uint32 views`),C(c,F.status,Y);let I=a(c,F.status,Y),L={};for(let e of Z){let t=e===`elevation`||e===`slowness`?`float32`:`uint32`,n=e===`occupancy`?E*b:E,r=`output.${e}`;Q(c,r,F[e],t,n),L[r]=F[e]}for(let e of Y){let t=`output.status.${e}`;Q(c,t,I[e],`uint32`,1),L[t]=I[e]}let R=o.capsules&&i(o.capsules,[`search`,`positions`,`radii`,`halfLengths`]);e(c,!!R==!!F.collisions,`capsules and output.collisions must be supplied together`);let z;if(R&&F.collisions){e(c,R.search===`exhaustive`,`capsules.search must be 'exhaustive'`),g(R.positions,[`float32x3`],`${c} capsules.positions`);let t=R.positions.length;p(c,`capsules row count`,t,ce),p(c,`scene row count * capsules row count`,M*t,ie),Q(c,`capsules.radii`,R.radii,`float32`,t),Q(c,`capsules.halfLengths`,R.halfLengths,`float32`,t),P[`capsules.positions`]=R.positions,P[`capsules.radii`]=R.radii,P[`capsules.halfLengths`]=R.halfLengths;let n=i(F.collisions,[`collides`,`validity`,`status`]);e(c,n.status!==null&&typeof n.status==`object`,`output.collisions.status must contain one-row uint32 views`),d(c,n.status,X,e=>`output.collisions.status.${String(e)} is unsupported; accepted fields are ${X.join(`, `)}`);let r=a(c,n.status,X,`output.collisions.status`);for(let e of[`collides`,`validity`]){let r=`output.collisions.${e}`;Q(c,r,n[e],`uint32`,t),L[r]=n[e]}for(let e of X){let t=`output.collisions.status.${e}`;Q(c,t,r[e],`uint32`,1),L[t]=r[e]}m(c,{"output.collisions.status.complete":r.complete},{"output.collisions.status.invalidCount":r.invalidCount,"output.collisions.status.unresolvedCount":r.unresolvedCount}),z={...n,status:r}}v(c,L,{...P,"scene.colors":j.colors,"scene.semanticIds":j.semanticIds}),s(c,L),m(c,{"output.regionLabels":F.regionLabels,"output.status.converged":I.converged,"output.status.iterationCount":I.iterationCount,"output.status.iterationLimitReached":I.iterationLimitReached},{"output.validity":F.validity}),m(c,{"output.status.complete":I.complete,"output.status.approximation":I.approximation},{"output.status.converged":I.converged,"output.collisions.status.complete":z?.status.complete}),m(c,{"output.status.iterationCount":I.iterationCount,"output.status.iterationLimitReached":I.iterationLimitReached},{"output.status.converged":I.converged});let B={id:`walkability`,format:`uint32`,storage:{kind:`buffer`,values:F.validity},noDataValue:0};new t({id:`${c} grid`,metadata:l,bands:[B]}),this.bindingViews={...P,...L},this.estimatedCommandNodeCount=42+4*O+N(E)+(R?Ne:0),_(c,this.estimatedCommandNodeCount),this.plan={id:c,scene:j,grid:l,latticeValues:T??D,regionInput:B,frameValues:x??A,cellCount:E,layerCount:b,maximumReachCells:k,maximumIterations:O,capsules:R,output:{...F,status:I,collisions:z}}}getCommandNodes(t){let{id:n,scene:r,cellCount:i,layerCount:a,capsules:s}=this.plan;u(n,t,Object.values(this.bindingViews)),o(t,n,this.bindingViews);let{device:c}=t,{limits:d}=c;e(n,c.type===`webgpu`,`device must support WebGPU`),e(n,d.maxComputeWorkgroupSizeX>=256&&d.maxComputeInvocationsPerWorkgroup>=256,`device must support 256-thread linear workgroups`),p(n,`storage bindings per shader stage`,7,d.maxStorageBuffersPerShaderStage);let f=s?.positions.length??0;for(let[e,t]of[[`voxel accumulator`,3*i*a],[`prepared scene`,16*r.positions.length],[`component neighbors`,2*i],[`component gate`,6],[`capsule pairs`,r.positions.length*f],[`capsule segment offsets`,f+1],[`grid parameters`,7],[`frame parameters`,8]]){let r=t*Uint32Array.BYTES_PER_ELEMENT;p(n,`${e} allocation byteLength`,r,d.maxBufferSize),l(c,n,e,r,`reduce the grid, scene or query batch`)}return Ae(t,this.plan)}};function Q(t,n,r,i,a){e(t,r!=null,`${n} must be one packed ${i} view`),g(r,[i],`${t} ${n}`),f(t,n,r,a)}var $=16,Fe=8,Ie=de({parameters:me,caption:`Colors show connected floor regions in a synthetic scene with a low roof and a raised crossing.`,createInputs({world:e}){let t=Math.max(16,Math.min(40,Math.round($*e.width))),n=[0,0,e.width,1],r=4*Math.floor(t/8),i=[],a=[],o=[],s=[];for(let e=0;e<$;e++)for(let c=0;c<t;c++){let l=c===r,u=l&&e>=3&&e<=5,d=l&&e>=10&&e<=12;if(l&&!u&&!d)continue;let f=c+.5,p=$-e-.5;i.push(f,p,d?.9375:.4375),a.push(.42,.42,.125),o.push(1,0,0,0),u&&(i.push(f,p,1.5),a.push(.27,.27,.5),o.push(1,0,0,0)),s.push(...V(t,$,n,c,e))}return{bounds:n,columns:t,centers:Float32Array.from(s),positions:Float32Array.from(i),scales:Float32Array.from(a),rotations:Float32Array.from(o),opacities:new Float32Array(i.length/3).fill(1)}},build(e,t){let n=t.columns*$,r=e.allocate(`settings`,`float32`,8),i=e.upload(`centers`,`float32x2`,t.centers),a=e.allocate(`occupancy`,`uint32`,n*Fe),o=e.allocate(`elevation`,`float32`,n),s=e.allocate(`slowness`,`float32`,n),c=e.allocate(`validity`,`uint32`,n),l=e.allocate(`region-labels`,`uint32`,n),u=pe(e,`walkable-surface`,[`invalidCount`,`unresolvedCount`,`candidateOverflow`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`]);return e.graph.add(new Pe({scene:{positions:e.upload(`positions`,`float32x3`,t.positions).view,scales:e.upload(`scales`,`float32x3`,t.scales).view,rotations:e.upload(`rotations`,`float32x4`,t.rotations).view,opacities:e.upload(`opacities`,`float32`,t.opacities).view},grid:{width:t.columns,height:$,affine:[1,0,0,0,-1,$],pixelInterpretation:`area`},minimumElevation:0,layerHeight:.5,layerCount:Fe,parameters:r.view,output:{occupancy:a.view,elevation:o.view,slowness:s.view,validity:c.view,regionLabels:l.view,status:u.views}})),{outputs:{centers:i,elevation:o,slowness:s,validity:c,regionLabels:l,complete:u.buffers.complete},update:({maximumStepHeight:e,minimumHeadroom:t})=>r.write(re({sigmaLevel:1,maximumStepHeight:e,minimumHeadroom:t,minimumFloorElevation:0,maximumFloorElevation:1.25}))}},interaction:{kind:`probe`,hint:`probe the floor`,rest:[.25,.65],resolve(e,{inputs:{bounds:t,columns:n},outputs:r,peek:i}){let{column:a,row:o,index:s}=fe(n,$,t,e.x,e.y),c=i(r.validity)?.[s],l=i(r.regionLabels)?.[s],u=i(r.elevation)?.[s],d=i(r.slowness)?.[s],f=i(r.complete)?.[0],p=`Reading floor…`;return f===0?p=`Incomplete floor analysis`:c===0?p=`Blocked cell`:c===1&&l!==void 0&&u!==void 0&&d!==void 0&&(p=`Region ${l} · ${u.toFixed(2)} m · ${d.toFixed(2)} s/m`),{glyphs:[{shape:`crosshair`,at:V(n,$,t,a,o)}],readout:p}}},draw:({inputs:e,outputs:t})=>[{layer:`dots`,context:!0,positions:t.centers,radius:2},{layer:`raster`,values:t.regionLabels,columns:e.columns,rows:$,ramp:`categorical`,alpha:.8}]});export{Ie as default};