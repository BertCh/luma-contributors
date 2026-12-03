// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Cell code bits 0–13 remain the corner and face decisions. @internal */
export const VOLUME_ISOSURFACE_TUNNEL_WGSL = /* wgsl */ `
const VOLUME_NO_BRIDGE = 12u;

struct VolumeTunnel {
  loops: vec2u,
  edges: array<vec2u, 12>,
  bridgeRows: array<u32, 12>,
  length: u32,
  bridgeCount: u32,
  moves: u32,
}

fn getVolumeLoopStart(loops: VolumeLoops, loopIndex: u32) -> u32 {
  var first = 0u;
  // contract-allow: single-invocation A cube has at most four loops.
  for (var earlier = 0u; earlier < MAXIMUM_VOLUME_LOOPS; earlier++) {
    if (earlier == loopIndex) { break; }
    first += loops.lengths[earlier];
  }
  return first;
}

fn isVolumeFaceBridge(edges: vec2u) -> bool {
  return (VOLUME_EDGE_FACE_MASKS[edges.x] & VOLUME_EDGE_FACE_MASKS[edges.y]) != 0u;
}

fn getVolumeStripEdges(
  loops: VolumeLoops, starts: vec2u, lengths: vec2u, rotation: u32, steps: vec2u
) -> vec2u {
  // One contour is walked backwards so the strip induces both original face windings.
  let reverseStep = (rotation + lengths.y - steps.y % lengths.y) % lengths.y;
  return vec2u(loops.edges[starts.x + steps.x % lengths.x], loops.edges[starts.y + reverseStep]);
}

fn getVolumeTunnel(loops: VolumeLoops, code: u32) -> VolumeTunnel {
  var tunnel: VolumeTunnel;
  let pair = (code >> 14u) & 3u;
  if (pair == 0u) { return tunnel; }
  tunnel.loops = vec2u(select(0u, 1u, pair == 3u), select(1u, 2u, pair > 1u));
  let starts = vec2u(getVolumeLoopStart(loops, tunnel.loops.x), getVolumeLoopStart(loops, tunnel.loops.y));
  let lengths = vec2u(loops.lengths[tunnel.loops.x], loops.lengths[tunnel.loops.y]);
  tunnel.length = lengths.x + lengths.y;
  tunnel.moves = code >> 20u;
  let rotation = (code >> 16u) & 15u;
  var steps = vec2u(0u);
  // contract-allow: single-invocation Two cube contours have at most 12 crossings in total.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= tunnel.length) { break; }
    let edges = getVolumeStripEdges(loops, starts, lengths, rotation, steps);
    tunnel.edges[step] = edges;
    tunnel.bridgeRows[step] = VOLUME_NO_BRIDGE;
    if (isVolumeFaceBridge(edges)) {
      tunnel.bridgeRows[step] = tunnel.bridgeCount;
      tunnel.bridgeCount++;
    }
    let advanceFirst = (tunnel.moves & (1u << step)) != 0u;
    steps += select(vec2u(0u, 1u), vec2u(1u, 0u), advanceFirst);
  }
  return tunnel;
}

fn usesVolumeTunnelLoop(tunnel: VolumeTunnel, loopIndex: u32) -> bool {
  return tunnel.length != 0u && any(tunnel.loops == vec2u(loopIndex));
}
`;

/** Slice tests and strip construction used only in the count pass. @internal */
export const VOLUME_ISOSURFACE_INTERIOR_WGSL = /* wgsl */ `
const VOLUME_INTERIOR_SEPARATE = 0u;
const VOLUME_INTERIOR_JOIN = 1u;
const VOLUME_INTERIOR_UNCERTAIN = 2u;
// The shifted corner values are scaled to [-1, 1]. Allow 128 binary32 unit roundoffs
// against each sum of operand magnitudes. This covers scaled subtraction, product
// rounding and reassociation, and the short reductions below. The normal floor
// covers errors from flushed subnormals, including in the normalized corner values.
const VOLUME_INTERIOR_ROUNDING = 0x1p-17f;
const VOLUME_INTERIOR_ERROR_FLOOR = 0x1p-120f;

struct VolumeInteriorPlan {
  code: u32,
  resolved: bool,
}

fn joinVolumeCornerRegions(regions: ptr<function, array<u32, 8>>, first: u32, second: u32) {
  let oldLabel = (*regions)[second];
  let newLabel = (*regions)[first];
  if (oldLabel == newLabel) { return; }
  // contract-allow: single-invocation A cube has eight corner labels.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    if ((*regions)[corner] == oldLabel) { (*regions)[corner] = newLabel; }
  }
}

fn getVolumeBoundaryRegions(code: u32) -> array<u32, 8> {
  var regions = array<u32, 8>(0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u);
  // contract-allow: single-invocation A cube has 12 edges.
  for (var edge = 0u; edge < VOLUME_EDGE_COUNT; edge++) {
    let corners = VOLUME_EDGES[edge];
    if (isBelowVolumeIso(code, corners.x) == isBelowVolumeIso(code, corners.y)) {
      joinVolumeCornerRegions(&regions, corners.x, corners.y);
    }
  }
  // contract-allow: single-invocation A cube has six faces.
  for (var face = 0u; face < VOLUME_FACE_COUNT; face++) {
    let corners = VOLUME_FACE_CORNERS[face];
    let firstSign = isBelowVolumeIso(code, corners.x);
    if (firstSign == isBelowVolumeIso(code, corners.z) &&
        firstSign != isBelowVolumeIso(code, corners.y) && firstSign != isBelowVolumeIso(code, corners.w)) {
      let first = (code & (1u << (VOLUME_CORNER_COUNT + face))) != 0u;
      joinVolumeCornerRegions(&regions, select(corners.y, corners.x, first), select(corners.w, corners.z, first));
    }
  }
  return regions;
}

fn getVolumeInteriorSamples(samples: array<f32, 8>, isovalue: f32, code: u32) -> array<f32, 8> {
  var distances: array<VolumeMagnitude, 8>;
  var exponent = -512;
  // contract-allow: single-invocation A cube has eight corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    let distance = getVolumeDistance(samples[corner], isovalue);
    distances[corner] = distance;
    if (distance.significand > 0.0) { exponent = max(exponent, distance.exponent); }
  }
  var shifted: array<f32, 8>;
  // contract-allow: single-invocation A cube has eight corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    let distance = distances[corner];
    let magnitude = ldexp(distance.significand, min(distance.exponent - exponent, 0));
    shifted[corner] = select(magnitude, -magnitude, isBelowVolumeIso(code, corner));
  }
  return shifted;
}

fn testVolumeSliceDiagonal(lower: vec4f, upper: vec4f, polarity: f32) -> u32 {
  // In a slice, A and C are linked by their sign region if they have that sign and
  // Q = A*C - B*D > 0. Adjacent equal-sign slice corners already link on a cube face.
  // For distinct boundary regions Q cannot be positive at either end of the interval
  // where A and C have the requested sign. Thus a new link needs an interior maximum.
  let bottomProducts = lower.xy * lower.zw;
  let topProducts = upper.xy * upper.zw;
  let mixedProducts = lower * upper.zwxy;
  let bottom = bottomProducts.x - bottomProducts.y;
  let top = topProducts.x - topProducts.y;
  let mixed = mixedProducts.x + mixedProducts.z - mixedProducts.y - mixedProducts.w;
  let bottomMagnitude = dot(abs(bottomProducts), vec2f(1.0));
  let topMagnitude = dot(abs(topProducts), vec2f(1.0));
  let mixedMagnitude = dot(abs(mixedProducts), vec4f(1.0));
  let coefficientError = VOLUME_INTERIOR_ROUNDING * vec3f(bottomMagnitude, topMagnitude, mixedMagnitude) +
    vec3f(VOLUME_INTERIOR_ERROR_FLOOR);
  if (all(vec3f(bottom, top, mixed) < -coefficientError)) { return VOLUME_INTERIOR_SEPARATE; }

  // Q(t) = bottom*(1-t)^2 + mixed*t*(1-t) + top*t^2.
  let bottomSlope = mixed - 2.0 * bottom;
  let negativeTopSlope = mixed - 2.0 * top;
  let slopes = vec2f(bottomSlope, negativeTopSlope);
  let slopeError = VOLUME_INTERIOR_ROUNDING * (vec2f(mixedMagnitude) +
    2.0 * vec2f(bottomMagnitude, topMagnitude)) + vec2f(VOLUME_INTERIOR_ERROR_FLOOR);
  if (any(slopes < -slopeError)) { return VOLUME_INTERIOR_SEPARATE; }
  if (any(slopes <= slopeError)) { return VOLUME_INTERIOR_UNCERTAIN; }

  let sum = bottomSlope + negativeTopSlope;
  let height = bottomSlope / sum;
  // Perturbing s0/(s0+s1) changes it by (s1*ds0 - s0*ds1)/(sum*perturbedSum).
  // Ratios keep the denominator from underflowing for very small determinants.
  let minimumSum = sum - slopeError.x - slopeError.y;
  if (minimumSum < VOLUME_INTERIOR_ERROR_FLOOR) { return VOLUME_INTERIOR_UNCERTAIN; }
  let heightError = dot(slopes.yx / sum, slopeError / minimumSum) +
    VOLUME_INTERIOR_ROUNDING * height;
  let lowerTerm = lower * (1.0 - height);
  let upperTerm = upper * height;
  let section = lowerTerm + upperTerm;
  let interpolationError = VOLUME_INTERIOR_ROUNDING * (abs(lowerTerm) + abs(upperTerm)) +
    vec4f(VOLUME_INTERIOR_ERROR_FLOOR);
  let change = upper - lower;
  let stationaryError = interpolationError.xz +
    (abs(change.xz) + VOLUME_INTERIOR_ROUNDING * (abs(upper.xz) + abs(lower.xz))) * heightError;
  let signedDiagonal = polarity * section.xz;
  if (any(signedDiagonal < -stationaryError)) { return VOLUME_INTERIOR_SEPARATE; }

  let products = section.xy * section.zw;
  let determinant = products.x - products.y;
  let determinantError = dot(abs(section.xy) + interpolationError.xy, interpolationError.zw) +
    dot(interpolationError.xy, abs(section.zw)) +
    VOLUME_INTERIOR_ROUNDING * dot(abs(products), vec2f(1.0)) + VOLUME_INTERIOR_ERROR_FLOOR;
  // The maximum differs from Q(height) by |a|*delta^2. Half the sum of
  // the endpoint slopes equals |a|, with the same error bounds.
  let maximumCurvature = 0.5 * (sum + slopeError.x + slopeError.y) *
    (1.0 + VOLUME_INTERIOR_ROUNDING);
  if (determinant < -determinantError - maximumCurvature * heightError * heightError) {
    return VOLUME_INTERIOR_SEPARATE;
  }
  if (determinant > determinantError && all(signedDiagonal > stationaryError)) {
    return VOLUME_INTERIOR_JOIN;
  }
  return VOLUME_INTERIOR_UNCERTAIN;
}

fn getVolumeEdgeMidpointTwice(edge: u32) -> vec3i {
  let corners = VOLUME_EDGES[edge];
  return vec3i(getVolumeCornerLocation(corners.x) + getVolumeCornerLocation(corners.y));
}

fn getVolumeBridgeCost(edges: vec2u) -> u32 {
  let delta = abs(getVolumeEdgeMidpointTwice(edges.x) - getVolumeEdgeMidpointTwice(edges.y));
  // Prefer avoiding a private split whenever possible. 256 exceeds the full strip's
  // maximum squared midpoint cost (12 bridges times 12 per bridge).
  return u32(delta.x * delta.x + delta.y * delta.y + delta.z * delta.z) +
    select(0u, 256u, isVolumeFaceBridge(edges));
}

fn planVolumeStrip(loops: VolumeLoops, first: u32, second: u32) -> u32 {
  let starts = vec2u(getVolumeLoopStart(loops, first), getVolumeLoopStart(loops, second));
  let lengths = vec2u(loops.lengths[first], loops.lengths[second]);
  // Each loop has 3–9 edges; both together have at most 12. Each state stores the cost
  // above bit 11 and the first-contour moves in bits 0–11. Force steps A,B at both ends:
  // interior states cannot wrap just one contour and repeat a bridge before closure.
  var best = 0xffffffffu;
  var bestRotation = 0u;
  var paths: array<u32, 100>;
  // contract-allow: single-invocation At most nine second-contour rotations.
  for (var rotation = 0u; rotation < 9u; rotation++) {
    if (rotation >= lengths.y) { break; }
    let initial = getVolumeBridgeCost(getVolumeStripEdges(loops, starts, lengths, rotation, vec2u(0u))) +
      getVolumeBridgeCost(getVolumeStripEdges(loops, starts, lengths, rotation, vec2u(1u, 0u)));
    // contract-allow: single-invocation A contour has at most nine edges.
    for (var firstStep = 1u; firstStep < 9u; firstStep++) {
      if (firstStep >= lengths.x) { break; }
      // contract-allow: single-invocation A contour has at most nine edges.
      for (var secondStep = 1u; secondStep < 9u; secondStep++) {
        if (secondStep >= lengths.y) { break; }
        let state = 10u * firstStep + secondStep;
        let cost = getVolumeBridgeCost(getVolumeStripEdges(
          loops, starts, lengths, rotation, vec2u(firstStep, secondStep)
        ));
        var path = 0xffffffffu;
        if (firstStep == 1u && secondStep == 1u) { path = (initial << 12u) | 1u; }
        if (firstStep > 1u) { path = paths[state - 10u] | (1u << (firstStep + secondStep - 1u)); }
        if (secondStep > 1u) { path = min(path, paths[state - 1u]); }
        paths[state] = path + (cost << 12u);
      }
    }
    let lastCost = getVolumeBridgeCost(getVolumeStripEdges(
      loops, starts, lengths, rotation, vec2u(lengths.x, lengths.y - 1u)
    ));
    let lastState = 10u * (lengths.x - 1u) + lengths.y - 1u;
    let candidate = (paths[lastState] + (lastCost << 12u)) | (1u << (lengths.x + lengths.y - 2u));
    if (candidate < best) {
      best = candidate;
      bestRotation = rotation;
    }
  }
  let pair = first + second;
  return ((best & 4095u) << 20u) | (bestRotation << 16u) | (pair << 14u);
}

fn connectVolumeSliceRegions(
  regions: ptr<function, array<u32, 8>>, shifted: array<f32, 8>, code: u32, sweep: u32
) -> bool {
  let face = 2u * sweep;
  let corners = VOLUME_FACE_CORNERS[face];
  let stride = VOLUME_FACE_CORNERS[face + 1u].x;
  // Both slice diagonals and signs are needed to distinguish the two 13.5 tunnel sides.
  // contract-allow: single-invocation A slice has two diagonals.
  for (var diagonal = 0u; diagonal < 2u; diagonal++) {
    let order = select(corners, corners.yzwx, diagonal == 1u);
    let lower = vec4f(shifted[order.x], shifted[order.y], shifted[order.z], shifted[order.w]);
    let opposite = order + vec4u(stride);
    let upper = vec4f(shifted[opposite.x], shifted[opposite.y], shifted[opposite.z], shifted[opposite.w]);
    // contract-allow: single-invocation There are two signs to connect.
    for (var side = 0u; side < 2u; side++) {
      let below = side == 0u;
      let first = select(opposite.x, order.x, isBelowVolumeIso(code, order.x) == below);
      let second = select(opposite.z, order.z, isBelowVolumeIso(code, order.z) == below);
      if (isBelowVolumeIso(code, first) != below || isBelowVolumeIso(code, second) != below ||
          (*regions)[first] == (*regions)[second]) { continue; }
      let result = testVolumeSliceDiagonal(lower, upper, select(1.0, -1.0, below));
      if (result == VOLUME_INTERIOR_UNCERTAIN) { return false; }
      if (result == VOLUME_INTERIOR_JOIN) { joinVolumeCornerRegions(regions, first, second); }
    }
  }
  return true;
}

fn resolveVolumeInterior(
  samples: array<f32, 8>, isovalue: f32, loops: VolumeLoops, code: u32
) -> VolumeInteriorPlan {
  if (loops.count < 2u) { return VolumeInteriorPlan(code, true); }
  let boundaryRegions = getVolumeBoundaryRegions(code);
  let shifted = getVolumeInteriorSamples(samples, isovalue, code);
  var regions = boundaryRegions;
  var resolved = false;
  // A projection can have a flat determinant even for a regular field. Retry the
  // orthogonal projections from the boundary labels before reporting uncertainty.
  // contract-allow: single-invocation A cube has three perpendicular sweep axes.
  for (var sweep = 0u; sweep < 3u; sweep++) {
    regions = boundaryRegions;
    if (connectVolumeSliceRegions(&regions, shifted, code, sweep)) {
      resolved = true;
      break;
    }
  }
  if (!resolved) { return VolumeInteriorPlan(code, false); }

  var sides: array<vec2u, 4>;
  var cursor = 0u;
  // contract-allow: single-invocation A cube has at most four contour loops.
  for (var loopIndex = 0u; loopIndex < MAXIMUM_VOLUME_LOOPS; loopIndex++) {
    if (loopIndex >= loops.count) { break; }
    let corners = VOLUME_EDGES[loops.edges[cursor]];
    let labels = vec2u(regions[corners.x], regions[corners.y]);
    sides[loopIndex] = select(labels.yx, labels, isBelowVolumeIso(code, corners.x));
    cursor += loops.lengths[loopIndex];
  }
  var pair = vec2u(MAXIMUM_VOLUME_LOOPS);
  // contract-allow: single-invocation A cube has at most four contour loops.
  for (var first = 0u; first < MAXIMUM_VOLUME_LOOPS; first++) {
    if (first >= loops.count) { break; }
    // contract-allow: single-invocation A cube has at most four contour loops.
    for (var second = first + 1u; second < MAXIMUM_VOLUME_LOOPS; second++) {
      if (second >= loops.count) { break; }
      if (all(sides[first] == sides[second])) {
        // A regular trilinear cube has at most one annulus, with at most one other disk.
        if (pair.x != MAXIMUM_VOLUME_LOOPS || loops.count > 3u) { return VolumeInteriorPlan(code, false); }
        pair = vec2u(first, second);
      }
    }
  }
  if (pair.x == MAXIMUM_VOLUME_LOOPS) { return VolumeInteriorPlan(code, true); }
  return VolumeInteriorPlan(code | planVolumeStrip(loops, pair.x, pair.y), true);
}
`;

/** Positions for exceptional strip diagonals whose chord would lie on a cube face. @internal */
export const VOLUME_ISOSURFACE_TUNNEL_VERTEX_WGSL = /* wgsl */ `
fn getVolumeTunnelVertex(cell: vec3u, samples: array<f32, 8>, edges: vec2u) -> VolumeVertex {
  let firstCorners = VOLUME_EDGES[edges.x];
  let secondCorners = VOLUME_EDGES[edges.y];
  let firstAxis = (firstCorners.x ^ firstCorners.y) >> 1u;
  let secondAxis = (secondCorners.x ^ secondCorners.y) >> 1u;
  let first = getVolumeEdgeCrossing(cell + getVolumeCornerLocation(firstCorners.x), firstAxis);
  let second = getVolumeEdgeCrossing(cell + getVolumeCornerLocation(secondCorners.x), secondAxis);
  let midpoint = 0.5 * (vec3f(first.endpoint - cell) + first.displacement +
    vec3f(second.endpoint - cell) + second.displacement);
  // Keep the private vertex strictly inside in local coordinates, including at rounded crossings.
  let point = mix(midpoint, vec3f(0.5), 0.125);
  let normal = getVolumeWorldNormal(
    getVolumeHubDerivative(samples, point, 0u), getVolumeHubDerivative(samples, point, 1u),
    getVolumeHubDerivative(samples, point, 2u), getVolumeEdgeDirection(firstAxis, first)
  );
  return VolumeVertex(getVolumeHubPosition(cell, point), normal);
}
`;
