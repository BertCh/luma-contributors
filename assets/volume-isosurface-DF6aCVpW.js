import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as i,D as a,M as o,N as s,O as c,_ as l,j as u,n as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as h}from"./spatial-context-DmS4L1rK.js";import{d as g,n as _}from"./construction-snapshot-DoJVhTks.js";import{a as v,i as y,s as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as x}from"./gpu-scan-DYqXBYCv.js";import{a as S,p as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n as T}from"./uint64-wgsl-j3I60ZlC.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{Js as O}from"./entry-preview-BpX85BBF.js";var k=`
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
`,A=`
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
`,j=`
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
`,M=19,N=`
${T}
${w(M)}

const VOLUME_INTEGER_WORDS = ${M}u;
const VOLUME_SIGN_BIT = 0x80000000u;
const VOLUME_MAXIMUM_FINITE = 0x1.fffffep127f;

fn addVolumeProduct(
  accumulator: ptr<function, array<u32, ${M}>>,
  multiplicand: f32, multiplier: f32, factor: u32, negate: bool
) {
  addExactFloat32Product(accumulator, bitcast<u32>(multiplicand), bitcast<u32>(multiplier),
    factor, negate);
}

fn isVolumeIntegerNegative(accumulator: ptr<function, array<u32, 19>>) -> bool {
  return ((*accumulator)[VOLUME_INTEGER_WORDS - 1u] & VOLUME_SIGN_BIT) != 0u;
}

// A signed significand times 2^exponent, with an unbiased exponent.
struct VolumeMagnitude {
  significand: f32,
  exponent: i32,
}

fn getVolumeIntegerMagnitude(accumulator: ptr<function, array<u32, 19>>) -> VolumeMagnitude {
  let negative = isVolumeIntegerNegative(accumulator);
  let signMask = select(0u, 0xffffffffu, negative);
  var carry = select(0u, 1u, negative);
  var leadingWord = 0u;
  var leadingIndex = 0u;
  var lowerWord = 0u;
  var lowerWordSticky = 0u;
  var earlierWords = 0u;
  var previous = 0u;
  // contract-allow: single-invocation Sign conversion visits exactly 19 accumulator words.
  for (var word = 0u; word < VOLUME_INTEGER_WORDS; word++) {
    let inverted = (*accumulator)[word] ^ signMask;
    let magnitude = inverted + carry;
    carry = select(0u, 1u, magnitude < inverted);
    if (magnitude != 0u) {
      leadingWord = magnitude;
      leadingIndex = word;
      lowerWord = previous;
      lowerWordSticky = earlierWords;
    }
    earlierWords |= previous;
    previous = magnitude;
  }
  if (leadingWord == 0u) { return VolumeMagnitude(0.0, 0); }
  let shift = countLeadingZeros(leadingWord);
  var aligned = leadingWord << shift;
  if (shift != 0u) {
    aligned |= extractBits(lowerWord, 32u - shift, shift);
  }
  let leading = extractBits(aligned, 8u, 24u);
  let remainder = aligned & 255u;
  let sticky = (lowerWord << shift) | lowerWordSticky;
  let roundUp = remainder > 128u || (remainder == 128u && (sticky != 0u || (leading & 1u) != 0u));
  let significand = leading + select(0u, 1u, roundUp);
  let fraction: f32 = f32(significand) * 0x1p-24f;
  let normalized = frexp(fraction);
  let exponent = i32(leadingIndex * 32u + 32u - shift) - 298 + normalized.exp;
  return VolumeMagnitude(select(normalized.fract, -normalized.fract, negative), exponent);
}

fn getVolumeIntegerSign(accumulator: ptr<function, array<u32, 19>>) -> i32 {
  if (isVolumeIntegerNegative(accumulator)) { return -1; }
  // contract-allow: single-invocation A positive sum has a set bit in at most 19 words.
  for (var word = 0u; word < VOLUME_INTEGER_WORDS; word++) {
    if ((*accumulator)[word] != 0u) { return 1; }
  }
  return 0;
}
`,P=`gpu-volume-isosurface`,F=2**23,I=2**-126,L=(2-2**-23)*2**127;function R(e,{nx:t,ny:n,nz:r}){for(let[i,a]of Object.entries({nx:t,ny:n,nz:r}))l(e,`grid.${i}`,a,2,F,`GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES`);let i=t*n*r;return c(e,`grid.nx * grid.ny * grid.nz`,i,F,`GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES`),i}function z(t,n,r){return e(t,(Array.isArray(r)||ArrayBuffer.isView(r))&&r.length===3,`${n} must have three coordinates`),[r[0],r[1],r[2]]}function B(t,n,r){let{nx:i,ny:a,nz:o}=n,s=z(t,`grid.origin`,n.origin),c=z(t,`grid.spacing`,n.spacing);m(t,`isovalue`,r);for(let[n,r]of[i,a,o].entries()){m(t,`grid.origin[${n}]`,s[n]),m(t,`grid.spacing[${n}]`,c[n],I);let i=(r-1)*Math.fround(c[n]),a=Math.max(Math.fround(s[n]),0);e(t,Math.min(i,a)<=L-Math.max(i,a),`grid.origin[${n}] and grid.spacing[${n}] must give finite float32 sample coordinates`)}return new Float32Array([...s,...c,r])}function V(t,n=0){return e(P,t!=null,`grid must be given`),R(P,t),B(P,t,n)}var ee=`
fn getVolumeOrigin() -> vec3f {
  return vec3f(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]);
}
fn getVolumeSpacing() -> vec3f {
  return vec3f(
    settings[settingsOffset + 3u], settings[settingsOffset + 4u], settings[settingsOffset + 5u]
  );
}
fn getVolumeIsovalue() -> f32 {
  return settings[settingsOffset + 6u];
}
fn isVolumeAffineAxisValid(origin: f32, spacing: f32, steps: u32) -> bool {
  let spacingBits = bitcast<u32>(spacing);
  let originBits = bitcast<u32>(origin);
  if (spacingBits < 0x00800000u || spacingBits >= 0x7f800000u ||
      (originBits & 0x7fffffffu) >= 0x7f800000u) { return false; }
  let positiveOrigin = (originBits & VOLUME_SIGN_BIT) == 0u;
  let spacingExponent = spacingBits >> 23u;
  let stepBits = 32u - countLeadingZeros(steps);
  // Away from the upper end of binary32, both nonnegative contributions are below 2^126.
  if (spacingExponent + stepBits <= 252u && (!positiveOrigin || originBits < 0x7e800000u)) {
    return true;
  }
  // Compare the unrounded displacement and endpoint to the finite limit before doing any
  // affine arithmetic. A negative origin cannot overflow when a finite displacement is added.
  var remaining: array<u32, 19>;
  addVolumeProduct(&remaining, VOLUME_MAXIMUM_FINITE, 1.0, 1u, false);
  addVolumeProduct(&remaining, spacing, 1.0, steps, true);
  if (positiveOrigin) { addVolumeProduct(&remaining, origin, 1.0, 1u, true); }
  return !isVolumeIntegerNegative(&remaining);
}
fn hasValidVolumeSettings() -> bool {
  let spacing = getVolumeSpacing();
  let origin = getVolumeOrigin();
  return isFiniteValue(getVolumeIsovalue()) &&
    isVolumeAffineAxisValid(origin.x, spacing.x, VOLUME_COLUMNS - 1u) &&
    isVolumeAffineAxisValid(origin.y, spacing.y, VOLUME_ROWS - 1u) &&
    isVolumeAffineAxisValid(origin.z, spacing.z, VOLUME_LAYERS - 1u);
}
`,H=`
override VOLUME_COLUMNS: u32;
override VOLUME_ROWS: u32;
fn getVolumeLocation(index: u32, columns: u32, rows: u32) -> vec3u {
  return vec3u(index % columns, index / columns % rows, index / (columns * rows));
}
fn getVolumeCell(index: u32) -> vec3u {
  return getVolumeLocation(index, VOLUME_COLUMNS - 1u, VOLUME_ROWS - 1u);
}
fn getVolumeSampleIndex(location: vec3u) -> u32 {
  return location.x + VOLUME_COLUMNS * (location.y + VOLUME_ROWS * location.z);
}
`,U=`
override VOLUME_LAYERS: u32;
${C}
${N}
${ee}
fn getVolumeDimensions() -> vec3u {
  return vec3u(VOLUME_COLUMNS, VOLUME_ROWS, VOLUME_LAYERS);
}
`,te=`
${S}
const VOLUME_FLOAT32_EXPONENT_BIAS: i32 = 127;

fn getVolumeFieldKey(value: f32) -> u32 {
  // The integer key preserves subnormal order and treats the two zero encodings as equal.
  if ((bitcast<u32>(value) & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}
fn getVolumeExponent(value: f32) -> i32 {
  // The exponent field of zero/subnormals uses the minimum normal scale without a hidden bit.
  return i32(max((bitcast<u32>(value) >> 23u) & 255u, 1u)) - VOLUME_FLOAT32_EXPONENT_BIAS;
}
fn getVolumeScaledValue(value: f32, sharedExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let significand: f32 = f32(getExactFloat32Significand(bits)) * 0x1p-23f;
  let magnitude = ldexp(significand, getVolumeExponent(value) - sharedExponent);
  return select(magnitude, -magnitude, (bits & 0x80000000u) != 0u);
}
fn getVolumeDistance(first: f32, second: f32) -> VolumeMagnitude {
  if (getVolumeFieldKey(first) == getVolumeFieldKey(second)) {
    return VolumeMagnitude(0.0, 0);
  }
  let sharedExponent = max(getVolumeExponent(first), getVolumeExponent(second));
  let scaled = abs(getVolumeScaledValue(first, sharedExponent) -
    getVolumeScaledValue(second, sharedExponent));
  let parts = frexp(scaled);
  // Restore the shared unbiased scale before using this span in original field units.
  return VolumeMagnitude(parts.fract, parts.exp + sharedExponent);
}
fn getVolumeMagnitudeProduct(first: VolumeMagnitude, second: VolumeMagnitude) -> VolumeMagnitude {
  let parts = frexp(first.significand * second.significand);
  return VolumeMagnitude(parts.fract, parts.exp + first.exponent + second.exponent);
}
fn isVolumeMagnitudeLess(first: VolumeMagnitude, second: VolumeMagnitude) -> bool {
  if (first.significand == 0.0 || second.significand == 0.0) {
    return first.significand < second.significand;
  }
  return first.exponent < second.exponent ||
    (first.exponent == second.exponent && first.significand < second.significand);
}

fn connectFirstVolumeDiagonal(samples: vec4f, isovalue: f32) -> bool {
  // In a checkerboard both products are nonnegative. Compare their magnitudes at a shared
  // implicit scale so products at opposite extremes can be compared without overflow/underflow.
  let firstProduct = getVolumeMagnitudeProduct(
    getVolumeDistance(samples.x, isovalue), getVolumeDistance(samples.z, isovalue)
  );
  let secondProduct = getVolumeMagnitudeProduct(
    getVolumeDistance(samples.y, isovalue), getVolumeDistance(samples.w, isovalue)
  );
  let exponent = max(firstProduct.exponent, secondProduct.exponent);
  let first = ldexp(firstProduct.significand, firstProduct.exponent - exponent);
  let second = ldexp(secondProduct.significand, secondProduct.exponent - exponent);
  // Each range-scaled difference and the product lose at most a few ulps in total.
  // Use a wider margin before accepting the f32 sign.
  if (abs(first - second) > 0x1p-18f * max(first, second)) { return first > second; }

  // (A-I)(C-I) - (B-I)(D-I) = AC - BD - AI - CI + BI + DI.
  var determinant: array<u32, 19>;
  addVolumeProduct(&determinant, samples.x, samples.z, 1u, false);
  addVolumeProduct(&determinant, samples.y, samples.w, 1u, true);
  addVolumeProduct(&determinant, samples.x, isovalue, 1u, true);
  addVolumeProduct(&determinant, samples.z, isovalue, 1u, true);
  addVolumeProduct(&determinant, samples.y, isovalue, 1u, false);
  addVolumeProduct(&determinant, samples.w, isovalue, 1u, false);
  return !isVolumeIntegerNegative(&determinant);
}
`,W=`
const VOLUME_EDGE_COUNT = 12u;
const VOLUME_FACE_COUNT = 6u;
const VOLUME_CORNER_COUNT = 8u;
const MAXIMUM_VOLUME_LOOPS = 4u;
const NO_VOLUME_EDGE = 12u;

// Corner bits are x + 2*y + 4*z. Each edge goes from its lower sample to its higher sample.
const VOLUME_EDGES = array<vec2u, 12>(
  vec2u(0u, 1u), vec2u(0u, 2u), vec2u(0u, 4u), vec2u(1u, 3u),
  vec2u(1u, 5u), vec2u(2u, 3u), vec2u(2u, 6u), vec2u(3u, 7u),
  vec2u(4u, 5u), vec2u(4u, 6u), vec2u(5u, 7u), vec2u(6u, 7u)
);
// Both cells see the identical cyclic corner order on their shared face.
const VOLUME_FACE_CORNERS = array<vec4u, 6>(
  vec4u(0u, 1u, 3u, 2u), vec4u(4u, 5u, 7u, 6u),
  vec4u(0u, 1u, 5u, 4u), vec4u(2u, 3u, 7u, 6u),
  vec4u(0u, 2u, 6u, 4u), vec4u(1u, 3u, 7u, 5u)
);
const VOLUME_FACE_EDGES = array<vec4u, 6>(
  vec4u(0u, 3u, 5u, 1u), vec4u(8u, 10u, 11u, 9u),
  vec4u(0u, 4u, 8u, 2u), vec4u(5u, 7u, 11u, 6u),
  vec4u(1u, 6u, 9u, 2u), vec4u(3u, 7u, 10u, 4u)
);
const VOLUME_EDGE_FACE_MASKS = array<u32, 12>(
  5u, 17u, 20u, 33u, 36u, 9u, 24u, 40u, 6u, 18u, 34u, 10u
);
// Canonical face order has outward normal on upper Z, lower Y and upper X.
const OUTWARD_VOLUME_FACE_MASK = (1u << 1u) | (1u << 2u) | (1u << 5u);

fn getVolumeCornerLocation(corner: u32) -> vec3u {
  return vec3u(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
}
fn getVolumeEdgeSlot(cell: vec3u, edge: u32) -> u32 {
  let corners = VOLUME_EDGES[edge];
  let axisBit = corners.x ^ corners.y;
  let axis = axisBit >> 1u;
  return 3u * getVolumeSampleIndex(cell + getVolumeCornerLocation(corners.x)) + axis;
}
fn isBelowVolumeIso(code: u32, corner: u32) -> bool {
  return (code & (1u << corner)) != 0u;
}
fn linkVolumeFacePair(
  links: ptr<function, array<u32, 12>>, code: u32, face: u32, first: u32, second: u32
) {
  let edges = VOLUME_FACE_EDGES[face];
  let outward = (OUTWARD_VOLUME_FACE_MASK & (1u << face)) != 0u;
  // Opposite cell sides traverse the same face segment in opposite directions.
  let forward = isBelowVolumeIso(code, VOLUME_FACE_CORNERS[face][first]) != outward;
  (*links)[edges[select(second, first, forward)]] = edges[select(first, second, forward)];
}

struct VolumeLoops {
  edges: array<u32, 12>,
  lengths: array<u32, 4>,
  count: u32,
}
fn getVolumeLoops(code: u32) -> VolumeLoops {
  var result: VolumeLoops;
  if ((code & 255u) == 0u || (code & 255u) == 255u) { return result; }

  var links = array<u32, 12>(
    NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE,
    NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE,
    NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE, NO_VOLUME_EDGE
  );
  // contract-allow: single-invocation A cube has 6 faces.
  for (var face = 0u; face < VOLUME_FACE_COUNT; face++) {
    let corners = VOLUME_FACE_CORNERS[face];
    var crossings: array<u32, 4>;
    var crossingCount = 0u;
    // contract-allow: single-invocation A square face has 4 sides.
    for (var side = 0u; side < 4u; side++) {
      if (isBelowVolumeIso(code, corners[side]) != isBelowVolumeIso(code, corners[(side + 1u) % 4u])) {
        crossings[crossingCount] = side;
        crossingCount++;
      }
    }
    if (crossingCount == 2u) {
      linkVolumeFacePair(&links, code, face, crossings[0], crossings[1]);
    } else if (crossingCount == 4u) {
      if ((code & (1u << (VOLUME_CORNER_COUNT + face))) != 0u) {
        linkVolumeFacePair(&links, code, face, 0u, 1u);
        linkVolumeFacePair(&links, code, face, 2u, 3u);
      } else {
        linkVolumeFacePair(&links, code, face, 0u, 3u);
        linkVolumeFacePair(&links, code, face, 1u, 2u);
      }
    }
  }

  var visited = 0u;
  var cursor = 0u;
  // contract-allow: single-invocation A cube has 12 edges.
  for (var start = 0u; start < VOLUME_EDGE_COUNT; start++) {
    if (links[start] == NO_VOLUME_EDGE || (visited & (1u << start)) != 0u) { continue; }
    var edge = start;
    let first = cursor;
    // contract-allow: single-invocation A cube contour has at most 12 edges.
    for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
      result.edges[cursor] = edge;
      cursor++;
      visited |= 1u << edge;
      edge = links[edge];
      if (edge == start) { break; }
    }
    result.lengths[result.count] = cursor - first;
    result.count++;
  }
  return result;
}

// Return a boundary fan root only when every new diagonal is off the cube faces.
fn getVolumeFanRoot(loops: VolumeLoops, first: u32, length: u32) -> u32 {
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var root = 0u; root < VOLUME_EDGE_COUNT; root++) {
    if (root >= length) { break; }
    let rootFaces = VOLUME_EDGE_FACE_MASKS[loops.edges[first + root]];
    var allowed = true;
    // contract-allow: single-invocation A cube contour has at most 12 edges.
    for (var step = 2u; step < VOLUME_EDGE_COUNT; step++) {
      if (step + 1u >= length) { break; }
      let edge = loops.edges[first + (root + step) % length];
      if ((rootFaces & VOLUME_EDGE_FACE_MASKS[edge]) != 0u) {
        allowed = false;
        break;
      }
    }
    if (allowed) { return root; }
  }
  return NO_VOLUME_EDGE;
}
`,ne=`
struct VolumeVertex {
  position: vec3f,
  normal: vec3f,
}
struct VolumeWeights {
  first: VolumeMagnitude,
  second: VolumeMagnitude,
}
struct VolumeEdgeCrossing {
  endpoint: vec3u,
  displacement: vec3f,
  weights: VolumeWeights,
  fromUpper: bool,
  lowerValue: f32,
  upperValue: f32,
}
fn getVolumeCoordinateWeights(coordinate: f32) -> VolumeWeights {
  return VolumeWeights(getVolumeDistance(1.0, coordinate), getVolumeDistance(coordinate, 0.0));
}
fn mixVolumeMagnitudes(first: VolumeMagnitude, second: VolumeMagnitude, weights: VolumeWeights) -> VolumeMagnitude {
  let firstTerm = getVolumeMagnitudeProduct(first, weights.first);
  let secondTerm = getVolumeMagnitudeProduct(second, weights.second);
  if (firstTerm.significand == 0.0) { return secondTerm; }
  if (secondTerm.significand == 0.0) { return firstTerm; }
  let exponent = max(firstTerm.exponent, secondTerm.exponent);
  let sum = frexp(ldexp(firstTerm.significand, firstTerm.exponent - exponent) +
    ldexp(secondTerm.significand, secondTerm.exponent - exponent));
  return VolumeMagnitude(sum.fract, exponent + sum.exp);
}
fn getVolumeAxisDirection(axis: u32) -> vec3u {
  return select(vec3u(0u), vec3u(1u), vec3u(0u, 1u, 2u) == vec3u(axis));
}
fn getVolumeUnitNormal(direction: vec3f, fallback: vec3f) -> vec3f {
  let magnitude = max(max(abs(direction.x), abs(direction.y)), abs(direction.z));
  if (magnitude < 0x1p-126f || !isFiniteValue(magnitude)) { return fallback; }
  let scaled = direction / magnitude;
  return scaled * inverseSqrt(dot(scaled, scaled));
}
fn getVolumeSignedDerivative(first: f32, second: f32, exponentAdjustment: i32) -> VolumeMagnitude {
  let distance = getVolumeDistance(first, second);
  return VolumeMagnitude(
    select(distance.significand, -distance.significand, getVolumeFieldKey(first) < getVolumeFieldKey(second)),
    distance.exponent + exponentAdjustment
  );
}
fn getVolumeDerivative(location: vec3u, axis: u32, centre: f32) -> VolumeMagnitude {
  var lower = location;
  var upper = location;
  lower[axis] = max(lower[axis], 1u) - 1u;
  upper[axis] = min(upper[axis] + 1u, getVolumeDimensions()[axis] - 1u);
  let lowerIndex = getVolumeSampleIndex(lower);
  let upperIndex = getVolumeSampleIndex(upper);
  let lowerValue = field[fieldOffset + lowerIndex];
  let upperValue = field[fieldOffset + upperIndex];
  let hasLower = lower[axis] != location[axis] && isVolumeSampleUsable(lowerIndex, lowerValue);
  let hasUpper = upper[axis] != location[axis] && isVolumeSampleUsable(upperIndex, upperValue);
  if (hasLower && hasUpper) { return getVolumeSignedDerivative(upperValue, lowerValue, -1); }
  if (hasLower) { return getVolumeSignedDerivative(centre, lowerValue, 0); }
  if (hasUpper) { return getVolumeSignedDerivative(upperValue, centre, 0); }
  return VolumeMagnitude(0.0, 0);
}
fn getVolumeWorldDerivative(local: VolumeMagnitude, axis: u32) -> VolumeMagnitude {
  let spacing = frexp(getVolumeSpacing()[axis]);
  let quotient = frexp(local.significand / spacing.fract);
  return VolumeMagnitude(quotient.fract, local.exponent + quotient.exp - spacing.exp);
}
fn getVolumeEdgeDerivative(
  nearPoint: vec3u, farPoint: vec3u, nearValue: f32, farValue: f32, weights: VolumeWeights, axis: u32
) -> VolumeMagnitude {
  return getVolumeWorldDerivative(
    mixVolumeMagnitudes(
      getVolumeDerivative(nearPoint, axis, nearValue), getVolumeDerivative(farPoint, axis, farValue), weights
    ),
    axis
  );
}
fn getVolumeWorldNormal(
  horizontal: VolumeMagnitude, vertical: VolumeMagnitude, depth: VolumeMagnitude, fallback: vec3f
) -> vec3f {
  let significands = vec3f(horizontal.significand, vertical.significand, depth.significand);
  let nonzero = significands != vec3f(0.0);
  if (!any(nonzero)) { return fallback; }
  let exponents = vec3i(horizontal.exponent, vertical.exponent, depth.exponent);
  let nonzeroExponents = select(vec3i(-1024), exponents, nonzero);
  let commonExponent = max(max(nonzeroExponents.x, nonzeroExponents.y), nonzeroExponents.z);
  return getVolumeUnitNormal(ldexp(significands, min(vec3i(0), exponents - commonExponent)), fallback);
}

fn getVolumeAffineCoordinate(origin: f32, spacing: f32, index: u32) -> f32 {
  if (index == 0u) { return origin; }
  var coordinate: array<u32, 19>;
  addVolumeProduct(&coordinate, origin, 1.0, 1u, false);
  addVolumeProduct(&coordinate, spacing, 1.0, index, false);
  let magnitude = getVolumeIntegerMagnitude(&coordinate);
  // Every subnormal affine sample is an exact multiple of the smallest binary32 value.
  if (magnitude.exponent <= -126) {
    let word = u32(ldexp(abs(magnitude.significand), magnitude.exponent + 149));
    return bitcast<f32>(word | select(0u, VOLUME_SIGN_BIT, magnitude.significand < 0.0));
  }
  return ldexp(magnitude.significand, magnitude.exponent);
}

fn compareVolumeQuotientToMidpoint(
  numerator: array<u32, 19>, negativeNumerator: bool, fieldMinimum: f32,
  fieldMaximum: f32, lowerWord: u32, upperWord: u32
) -> i32 {
  // Compare 2*abs(numerator) against (lower+upper)*abs(second-first) exactly.
  var difference = numerator;
  let lower = bitcast<f32>(lowerWord);
  let upper = bitcast<f32>(upperWord);
  addVolumeProduct(&difference, lower, fieldMaximum, 1u, !negativeNumerator);
  addVolumeProduct(&difference, upper, fieldMaximum, 1u, !negativeNumerator);
  addVolumeProduct(&difference, lower, fieldMinimum, 1u, negativeNumerator);
  addVolumeProduct(&difference, upper, fieldMinimum, 1u, negativeNumerator);
  return getVolumeIntegerSign(&difference) * select(1, -1, negativeNumerator);
}

fn getVolumeCrossingCoordinate(
  origin: f32, spacing: f32, lowerIndex: u32, first: f32, second: f32, isovalue: f32
) -> f32 {
  // Form the numerator before rounding or dividing. This retains a residual as small as
  // the isovalue when the two large coordinate contributions cancel around the midpoint.
  // world = (origin*(second-first) + spacing*(index*second-(index+1)*first+iso)) / (second-first).
  var twiceNumerator: array<u32, 19>;
  addVolumeProduct(&twiceNumerator, origin, second, 2u, false);
  addVolumeProduct(&twiceNumerator, origin, first, 2u, true);
  addVolumeProduct(&twiceNumerator, spacing, second, 2u * lowerIndex, false);
  addVolumeProduct(&twiceNumerator, spacing, first, 2u * (lowerIndex + 1u), true);
  addVolumeProduct(&twiceNumerator, spacing, isovalue, 2u, false);
  let magnitude = getVolumeIntegerMagnitude(&twiceNumerator);
  if (magnitude.significand == 0.0) { return 0.0; }
  let negativeNumerator = magnitude.significand < 0.0;
  let descending = getVolumeFieldKey(second) < getVolumeFieldKey(first);
  let fieldMinimum = select(first, second, descending);
  let fieldMaximum = select(second, first, descending);
  let span = getVolumeDistance(first, second);
  let quotient = frexp(abs(magnitude.significand) / span.significand);
  let exponent = magnitude.exponent - span.exponent + quotient.exp - 1;
  let maximumWord = bitcast<u32>(VOLUME_MAXIMUM_FINITE);
  var word = maximumWord;
  if (exponent <= -126) {
    // Form the bits directly so subnormal coordinates do not depend on ldexp preserving them.
    word = u32(round(ldexp(quotient.fract, exponent + 149)));
  } else if (exponent <= 128) {
    word = min(maximumWord, bitcast<u32>(ldexp(quotient.fract, exponent)));
  }
  // The normalized division gives a seed within a few ulps. Use the exact remainder,
  // including discarded field and numerator bits, to choose between adjacent values.
  // contract-allow: single-invocation Eight corrections cover the error of the normalized f32 division.
  for (var correction = 0u; correction < 8u; correction++) {
    let odd = (word & 1u) != 0u;
    if (word > 0u) {
      let side = compareVolumeQuotientToMidpoint(twiceNumerator, negativeNumerator,
        fieldMinimum, fieldMaximum, word - 1u, word);
      if (side < 0 || (side == 0 && odd)) { word--; continue; }
    }
    if (word < maximumWord) {
      let side = compareVolumeQuotientToMidpoint(twiceNumerator, negativeNumerator,
        fieldMinimum, fieldMaximum, word, word + 1u);
      if (side > 0 || (side == 0 && odd)) { word++; continue; }
    }
    break;
  }
  let coordinate = bitcast<f32>(word | select(0u, VOLUME_SIGN_BIT, negativeNumerator != descending));
  let lower = getVolumeAffineCoordinate(origin, spacing, lowerIndex);
  let upper = getVolumeAffineCoordinate(origin, spacing, lowerIndex + 1u);
  if (getVolumeFieldKey(coordinate) < getVolumeFieldKey(lower)) { return lower; }
  if (getVolumeFieldKey(coordinate) > getVolumeFieldKey(upper)) { return upper; }
  return coordinate;
}

fn getVolumeEdgeCrossing(lower: vec3u, axis: u32) -> VolumeEdgeCrossing {
  let direction = getVolumeAxisDirection(axis);
  let upper = lower + direction;
  let lowerValue = field[fieldOffset + getVolumeSampleIndex(lower)];
  let upperValue = field[fieldOffset + getVolumeSampleIndex(upper)];
  let isovalue = getVolumeIsovalue();
  let lowerDistance = getVolumeDistance(lowerValue, isovalue);
  let upperDistance = getVolumeDistance(upperValue, isovalue);
  let fromUpper = isVolumeMagnitudeLess(upperDistance, lowerDistance);
  let near = select(lower, upper, fromUpper);
  var nearDistance = lowerDistance;
  var farDistance = upperDistance;
  if (fromUpper) {
    nearDistance = upperDistance;
    farDistance = lowerDistance;
  }
  var weights = VolumeWeights(VolumeMagnitude(0.5, 1), VolumeMagnitude(0.0, 0));
  if (nearDistance.significand != 0.0) {
    let ratio = frexp(nearDistance.significand / farDistance.significand);
    let exponent = nearDistance.exponent - farDistance.exponent + ratio.exp;
    let denominator = 1.0 + ldexp(ratio.fract, exponent);
    let nearWeight = frexp(1.0 / denominator);
    let farWeight = frexp(ratio.fract / denominator);
    weights = VolumeWeights(VolumeMagnitude(nearWeight.fract, nearWeight.exp),
      VolumeMagnitude(farWeight.fract, exponent + farWeight.exp));
  }
  let fraction = ldexp(weights.second.significand, weights.second.exponent);
  let displacement = vec3f(direction) * select(fraction, -fraction, fromUpper);
  return VolumeEdgeCrossing(near, displacement, weights, fromUpper, lowerValue, upperValue);
}

fn getVolumeAffinePosition(location: vec3u) -> vec3f {
  let origin = getVolumeOrigin();
  let spacing = getVolumeSpacing();
  return vec3f(
    getVolumeAffineCoordinate(origin.x, spacing.x, location.x),
    getVolumeAffineCoordinate(origin.y, spacing.y, location.y),
    getVolumeAffineCoordinate(origin.z, spacing.z, location.z)
  );
}

fn getVolumeEdgeDirection(axis: u32, crossing: VolumeEdgeCrossing) -> vec3f {
  return vec3f(getVolumeAxisDirection(axis)) *
    select(-1.0, 1.0, getVolumeFieldKey(crossing.lowerValue) < getVolumeFieldKey(crossing.upperValue));
}

fn getVolumeEdgeVertex(lower: vec3u, axis: u32) -> VolumeVertex {
  let crossing = getVolumeEdgeCrossing(lower, axis);
  let upper = lower + getVolumeAxisDirection(axis);
  let near = crossing.endpoint;
  let far = select(upper, lower, crossing.fromUpper);
  let nearValue = select(crossing.lowerValue, crossing.upperValue, crossing.fromUpper);
  let farValue = select(crossing.upperValue, crossing.lowerValue, crossing.fromUpper);
  let normal = getVolumeWorldNormal(
    getVolumeEdgeDerivative(near, far, nearValue, farValue, crossing.weights, 0u),
    getVolumeEdgeDerivative(near, far, nearValue, farValue, crossing.weights, 1u),
    getVolumeEdgeDerivative(near, far, nearValue, farValue, crossing.weights, 2u),
    getVolumeEdgeDirection(axis, crossing)
  );
  var position = getVolumeAffinePosition(lower);
  position[axis] = getVolumeCrossingCoordinate(getVolumeOrigin()[axis], getVolumeSpacing()[axis],
    lower[axis], crossing.lowerValue, crossing.upperValue, getVolumeIsovalue());
  return VolumeVertex(position, normal);
}

fn getVolumeTrilinearValue(samples: array<VolumeMagnitude, 8>, point: vec3f) -> VolumeMagnitude {
  let horizontal = getVolumeCoordinateWeights(point.x);
  let vertical = getVolumeCoordinateWeights(point.y);
  let depth = getVolumeCoordinateWeights(point.z);
  let lower = mixVolumeMagnitudes(
    mixVolumeMagnitudes(samples[0], samples[1], horizontal),
    mixVolumeMagnitudes(samples[2], samples[3], horizontal), vertical
  );
  let upper = mixVolumeMagnitudes(
    mixVolumeMagnitudes(samples[4], samples[5], horizontal),
    mixVolumeMagnitudes(samples[6], samples[7], horizontal), vertical
  );
  return mixVolumeMagnitudes(lower, upper, depth);
}

fn getVolumeHubCrossing(
  rawSamples: array<f32, 8>, loops: VolumeLoops, first: u32, length: u32, centre: vec3f
) -> vec3f {
  let isovalue = getVolumeIsovalue();
  var samples: array<VolumeMagnitude, 8>;
  // contract-allow: single-invocation A cube has 8 corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    samples[corner] = getVolumeSignedDerivative(rawSamples[corner], isovalue, 0);
  }
  let value = getVolumeTrilinearValue(samples, centre);
  if (value.significand == 0.0) { return centre; }
  let below = value.significand < 0.0;
  var bracket = NO_VOLUME_EDGE;
  var equalCorner = NO_VOLUME_EDGE;
  // Try corners belonging to this contour before leaving its neighbourhood.
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= length) { break; }
    let corners = VOLUME_EDGES[loops.edges[first + step]];
    let firstValue = samples[corners.x].significand;
    let secondValue = samples[corners.y].significand;
    if ((firstValue < 0.0) != below && firstValue != 0.0) { bracket = corners.x; break; }
    if ((secondValue < 0.0) != below && secondValue != 0.0) { bracket = corners.y; break; }
    if (firstValue == 0.0) { equalCorner = corners.x; }
    if (secondValue == 0.0) { equalCorner = corners.y; }
  }
  // A level attained only at the cube boundary can have no strictly interior root.
  if (bracket == NO_VOLUME_EDGE) {
    if (equalCorner != NO_VOLUME_EDGE) { return vec3f(getVolumeCornerLocation(equalCorner)); }
    return centre;
  }
  var lower = centre;
  var upper = vec3f(getVolumeCornerLocation(bracket));
  var lowerValue = value;
  var upperValue = samples[bracket];
  // contract-allow: single-invocation 150 halvings span binary32 precision from 1 to the smallest subnormal in [0, 1].
  for (var iteration = 0u; iteration < 150u; iteration++) {
    let midpoint = 0.5 * lower + 0.5 * upper;
    if (all(midpoint == lower) || all(midpoint == upper)) { break; }
    let midpointValue = getVolumeTrilinearValue(samples, midpoint);
    if (midpointValue.significand == 0.0) { return midpoint; }
    if ((midpointValue.significand < 0.0) == below) {
      lower = midpoint;
      lowerValue = midpointValue;
    } else {
      upper = midpoint;
      upperValue = midpointValue;
    }
  }
  let lowerResidual = VolumeMagnitude(abs(lowerValue.significand), lowerValue.exponent);
  let upperResidual = VolumeMagnitude(abs(upperValue.significand), upperValue.exponent);
  return select(upper, lower, isVolumeMagnitudeLess(lowerResidual, upperResidual));
}

fn getVolumeHubDerivative(samples: array<f32, 8>, point: vec3f, axis: u32) -> VolumeMagnitude {
  // Differentiation along an axis leaves the bilinear interpolation of its four axial differences.
  let axisBit = 1u << axis;
  let firstOtherAxis = (axis + 1u) % 3u;
  let secondOtherAxis = (axis + 2u) % 3u;
  let firstBit = 1u << firstOtherAxis;
  let secondBit = 1u << secondOtherAxis;
  let bothBits = firstBit | secondBit;
  let firstWeights = getVolumeCoordinateWeights(point[firstOtherAxis]);
  let lower = mixVolumeMagnitudes(
    getVolumeSignedDerivative(samples[axisBit], samples[0], 0),
    getVolumeSignedDerivative(samples[axisBit | firstBit], samples[firstBit], 0), firstWeights
  );
  let upper = mixVolumeMagnitudes(
    getVolumeSignedDerivative(samples[axisBit | secondBit], samples[secondBit], 0),
    getVolumeSignedDerivative(samples[axisBit | bothBits], samples[bothBits], 0), firstWeights
  );
  return getVolumeWorldDerivative(
    mixVolumeMagnitudes(lower, upper, getVolumeCoordinateWeights(point[secondOtherAxis])), axis
  );
}

fn getVolumeHubPosition(cell: vec3u, crossing: vec3f) -> vec3f {
  let base = getVolumeAffinePosition(cell);
  let spacing = getVolumeSpacing();
  var position = vec3f(0.0);
  // contract-allow: single-invocation The affine has exactly 3 axes.
  for (var axis = 0u; axis < 3u; axis++) {
    if (max(base[axis], spacing[axis]) <= 0x1p126f) {
      position[axis] = fma(crossing[axis], spacing[axis], base[axis]);
    } else {
      // Keep rounded intermediates finite at the end of the preflighted affine range.
      let halfPosition = fma(crossing[axis], 0.5 * spacing[axis], 0.5 * base[axis]);
      position[axis] = 2.0 * min(halfPosition, 0.5 * VOLUME_MAXIMUM_FINITE);
    }
  }
  return position;
}

fn getVolumeHubVertex(cell: vec3u, loops: VolumeLoops, first: u32, length: u32) -> VolumeVertex {
  var samples: array<f32, 8>;
  // contract-allow: single-invocation A cube has 8 corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    let sampleIndex = getVolumeSampleIndex(cell + getVolumeCornerLocation(corner));
    samples[corner] = field[fieldOffset + sampleIndex];
  }
  var localSum = vec3f(0.0);
  var fallback = vec3f(0.0);
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= length) { break; }
    let corners = VOLUME_EDGES[loops.edges[first + step]];
    let axis = (corners.x ^ corners.y) >> 1u;
    let edge = getVolumeEdgeCrossing(cell + getVolumeCornerLocation(corners.x), axis);
    localSum += vec3f(edge.endpoint - cell) + edge.displacement;
    if (step == 0u) { fallback = getVolumeEdgeDirection(axis, edge); }
  }
  let crossing = getVolumeHubCrossing(samples, loops, first, length, localSum / f32(length));
  let normal = getVolumeWorldNormal(
    getVolumeHubDerivative(samples, crossing, 0u),
    getVolumeHubDerivative(samples, crossing, 1u),
    getVolumeHubDerivative(samples, crossing, 2u),
    fallback
  );
  return VolumeVertex(getVolumeHubPosition(cell, crossing), normal);
}
`,G=`GPUVolumeIsosurface`,K=`
override EDGE_SLOT_COUNT: u32;
fn getVolumeSlotStart(slot: u32) -> u32 {
  if (slot == 0u) { return 0u; }
  return vertexPrefix[vertexPrefixOffset + slot - 1u];
}
`,re=`
fn appendVolumeTunnelTriangle(row: ptr<function, u32>, cellIndex: u32, vertices: vec3u) -> bool {
  if (!writeVolumeTriangle(*row, cellIndex, vertices)) { return false; }
  (*row) = (*row) + 1u;
  return true;
}

fn writeVolumeTunnelStep(
  row: ptr<function, u32>, cellIndex: u32, vertices: vec3u, bridges: vec2u, privateStart: u32
) -> bool {
  // The directed triangle is (boundary start, boundary end, opposite vertex).
  // Insert bridge vertices only on its second and third sides, preserving the boundary edge.
  if (bridges.x != VOLUME_NO_BRIDGE) {
    let after = privateStart + bridges.x;
    if (!appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, vertices.x, vertices.y))) { return false; }
    if (bridges.y != VOLUME_NO_BRIDGE) {
      let before = privateStart + bridges.y;
      return appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, vertices.z, before)) &&
        appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, before, vertices.x));
    }
    return appendVolumeTunnelTriangle(row, cellIndex, vec3u(after, vertices.z, vertices.x));
  }
  if (bridges.y != VOLUME_NO_BRIDGE) {
    let before = privateStart + bridges.y;
    return appendVolumeTunnelTriangle(row, cellIndex, vec3u(before, vertices.x, vertices.y)) &&
      appendVolumeTunnelTriangle(row, cellIndex, vec3u(before, vertices.y, vertices.z));
  }
  return appendVolumeTunnelTriangle(row, cellIndex, vertices);
}
`;function ie(e,t){let{id:n,edgeSlotCount:i,cellCount:a,resolveInterior:o,output:s}=t,{nodes:c,parameters:l}=b(e,`${n}-parameters`,t.parameters??t.initialParameters),u=i+a,d=g(e,`${n}-vertex-counts`,`uint32`,u),f=g(e,`${n}-vertex-prefix`,`uint32`,u),p=g(e,`${n}-triangle-counts`,`uint32`,a),m=g(e,`${n}-triangle-prefix`,`uint32`,a),h=g(e,`${n}-cell-codes`,`uint32`,a),_=g(e,`${n}-first-dropped`,`uint32`,o?2:1),v={...t,parameters:l,vertexCounts:d,vertexPrefix:f,triangleCounts:p,trianglePrefix:m,cellCodes:h,firstDropped:_},y=()=>r(e,{id:`${n}-clear-first-dropped`,operation:G,view:_,type:`u32`,value:`0xffffffffu`});o&&c.push(y()),c.push(r(e,{id:`${n}-clear-vertex-counts`,operation:G,view:d,type:`u32`,value:`0u`}),ae(e,v),...new x({id:`${n}-scan-vertices`,input:d,output:f,mode:`inclusive`}).getCommandNodes(e),...new x({id:`${n}-scan-triangles`,input:p,output:m,mode:`inclusive`}).getCommandNodes(e)),s.positions.length>0&&c.push(oe(e,v));let S=s.triangles.length>0&&s.positions.length>0;return S&&(o||c.push(y()),c.push(se(e,v))),c.push(...ce(e,v,S)),c}function q({values:e,validity:n,parameters:r}){return[t(`field`,e),t(`settings`,r),...n?[t(`validity`,n)]:[]]}function J({validity:e}){return`
${H}
${U}
${te}
fn isVolumeSampleUsable(sampleIndex: u32, value: f32) -> bool {
  return isFiniteValue(value)${e?` && validity[validityOffset + sampleIndex] != 0u`:``};
}
${W}
`}function ae(e,r){let{id:i,dimensions:a,edgeSlotCount:o,cellCount:s,cellCodes:c,vertexCounts:l,triangleCounts:u,resolveInterior:d,firstDropped:f}=r,[p,m,h]=a;return n(e,{id:`${i}-count`,operation:G,variant:`marching-cubes-count`,bindings:[...q(r),t(`cellCodes`,c,`read_write`),t(`vertexCounts`,l,`atomic`),t(`triangleCounts`,u,`read_write`),...d?[t(`firstDropped`,f,`atomic`)]:[]],constants:{VOLUME_COLUMNS:p,VOLUME_ROWS:m,VOLUME_LAYERS:h,EDGE_SLOT_COUNT:o},declarations:`
${J(r)}
${d?k+A:``}
override EDGE_SLOT_COUNT: u32;
`,invocationCount:s,body:`
cellCodes[cellCodesOffset + index] = 0u;
triangleCounts[triangleCountsOffset + index] = 0u;
if (!hasValidVolumeSettings()) { return; }

let cell = getVolumeCell(index);
let isovalue = getVolumeIsovalue();
let isovalueKey = getVolumeFieldKey(isovalue);
var samples: array<f32, 8>;
var code = 0u;
${d?`var topologyResolved = true;`:``}
// contract-allow: single-invocation A cube has 8 corners.
for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
  let sampleIndex = getVolumeSampleIndex(cell + getVolumeCornerLocation(corner));
  let value = field[fieldOffset + sampleIndex];
  if (!isVolumeSampleUsable(sampleIndex, value)) { return; }
  samples[corner] = value;
  ${d?`topologyResolved = topologyResolved && getVolumeFieldKey(value) != isovalueKey;`:``}
  code |= select(0u, 1u << corner, getVolumeFieldKey(value) < isovalueKey);
}
if (code == 0u || code == 255u) {
  ${d?`if (!topologyResolved) { atomicMin(&firstDropped[firstDroppedOffset + 1u], index); }`:``}
  return;
}

// contract-allow: single-invocation A cube has 6 faces.
for (var face = 0u; face < VOLUME_FACE_COUNT; face++) {
  let corners = VOLUME_FACE_CORNERS[face];
  let first = isBelowVolumeIso(code, corners.x);
  if (first == isBelowVolumeIso(code, corners.z) &&
      first != isBelowVolumeIso(code, corners.y) && first != isBelowVolumeIso(code, corners.w)) {
    let faceSamples = vec4f(
      samples[corners.x], samples[corners.y], samples[corners.z], samples[corners.w]
    );
    if (connectFirstVolumeDiagonal(faceSamples, isovalue)) {
      code |= 1u << (VOLUME_CORNER_COUNT + face);
      // In MC33, a tie is the only determinant for which both diagonals win.
      ${d?`topologyResolved = topologyResolved && !connectFirstVolumeDiagonal(faceSamples.yzwx, isovalue);`:``}
    }
  }
}
let loops = getVolumeLoops(code);
var cursor = 0u;
var requiredTriangles = 0u;
var requiredHubs = 0u;
${d?`
if (topologyResolved) {
  let plan = resolveVolumeInterior(samples, isovalue, loops, code);
  code = plan.code;
  topologyResolved = plan.resolved;
}
if (!topologyResolved) { atomicMin(&firstDropped[firstDroppedOffset + 1u], index); }
let tunnel = getVolumeTunnel(loops, code);
requiredTriangles += tunnel.length + 2u * tunnel.bridgeCount;
requiredHubs += tunnel.bridgeCount;
`:``}
// contract-allow: single-invocation A cube has at most 4 contour loops.
for (var loopIndex = 0u; loopIndex < MAXIMUM_VOLUME_LOOPS; loopIndex++) {
  if (loopIndex >= loops.count) { break; }
  let length = loops.lengths[loopIndex];
  ${d?`if (!usesVolumeTunnelLoop(tunnel, loopIndex)) {`:``}
    let usesHub = getVolumeFanRoot(loops, cursor, length) == NO_VOLUME_EDGE;
    requiredTriangles += select(length - 2u, length, usesHub);
    requiredHubs += select(0u, 1u, usesHub);
  ${d?`}`:``}
  // contract-allow: single-invocation A cube contour has at most 12 edges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= length) { break; }
    let slot = getVolumeEdgeSlot(cell, loops.edges[cursor + step]);
    atomicOr(&vertexCounts[vertexCountsOffset + slot], 1u);
  }
  cursor += length;
}
cellCodes[cellCodesOffset + index] = code;
triangleCounts[triangleCountsOffset + index] = requiredTriangles;
atomicStore(&vertexCounts[vertexCountsOffset + EDGE_SLOT_COUNT + index], requiredHubs);
`})}function oe(e,r){let{id:i,dimensions:a,edgeSlotCount:o,cellCount:s,cellCodes:c,vertexPrefix:l,resolveInterior:u,output:d}=r,[f,p,m]=a;return n(e,{id:`${i}-vertices`,operation:G,variant:`marching-cubes-vertices`,bindings:[...q(r),t(`cellCodes`,c),t(`vertexPrefix`,l),t(`positions`,d.positions,`read_write`),t(`normals`,d.normals,`read_write`)],constants:{VOLUME_COLUMNS:f,VOLUME_ROWS:p,VOLUME_LAYERS:m,EDGE_SLOT_COUNT:o,VERTEX_CAPACITY:d.positions.length},declarations:`
${J(r)}
${ne}
${u?k+j:``}
${K}
override VERTEX_CAPACITY: u32;

fn writeVolumeVertex(row: u32, position: vec3f, normal: vec3f) {
  let word = 3u * row;
  positions[positionsOffset + word] = position.x;
  positions[positionsOffset + word + 1u] = position.y;
  positions[positionsOffset + word + 2u] = position.z;
  normals[normalsOffset + word] = normal.x;
  normals[normalsOffset + word + 1u] = normal.y;
  normals[normalsOffset + word + 2u] = normal.z;
}
`,invocationCount:o+s,body:`
let first = getVolumeSlotStart(index);
let end = vertexPrefix[vertexPrefixOffset + index];
if (first == end || first >= VERTEX_CAPACITY) { return; }
if (index < EDGE_SLOT_COUNT) {
  let lower = getVolumeLocation(index / 3u, VOLUME_COLUMNS, VOLUME_ROWS);
  let axis = index % 3u;
  let vertex = getVolumeEdgeVertex(lower, axis);
  writeVolumeVertex(first, vertex.position, vertex.normal);
  return;
}
let cellIndex = index - EDGE_SLOT_COUNT;
let cell = getVolumeCell(cellIndex);
let code = cellCodes[cellCodesOffset + cellIndex];
let loops = getVolumeLoops(code);
var cursor = 0u;
var outputRow = first;
${u?`
let tunnel = getVolumeTunnel(loops, code);
if (tunnel.bridgeCount != 0u) {
  var samples: array<f32, 8>;
  // contract-allow: single-invocation A cube has eight corner samples.
  for (var corner = 0u; corner < VOLUME_CORNER_COUNT; corner++) {
    samples[corner] = field[fieldOffset + getVolumeSampleIndex(cell + getVolumeCornerLocation(corner))];
  }
  // contract-allow: single-invocation A cube has at most 12 tunnel bridges.
  for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
    if (step >= tunnel.length || outputRow >= VERTEX_CAPACITY) { break; }
    if (tunnel.bridgeRows[step] != VOLUME_NO_BRIDGE) {
      let vertex = getVolumeTunnelVertex(cell, samples, tunnel.edges[step]);
      writeVolumeVertex(outputRow, vertex.position, vertex.normal);
      outputRow++;
    }
  }
}
`:``}
// contract-allow: single-invocation A cube has at most 4 contour loops.
for (var loopIndex = 0u; loopIndex < MAXIMUM_VOLUME_LOOPS; loopIndex++) {
  if (loopIndex >= loops.count || outputRow >= VERTEX_CAPACITY) { break; }
  let length = loops.lengths[loopIndex];
  if (${u?`!usesVolumeTunnelLoop(tunnel, loopIndex) && `:``}getVolumeFanRoot(loops, cursor, length) == NO_VOLUME_EDGE) {
    let vertex = getVolumeHubVertex(cell, loops, cursor, length);
    writeVolumeVertex(outputRow, vertex.position, vertex.normal);
    outputRow++;
  }
  cursor += length;
}
`})}function se(e,{id:r,dimensions:i,edgeSlotCount:a,cellCount:o,cellCodes:s,vertexPrefix:c,trianglePrefix:l,firstDropped:u,resolveInterior:d,output:f}){let[p,m]=i;return n(e,{id:`${r}-triangles`,operation:G,variant:`marching-cubes-triangles`,bindings:[t(`cellCodes`,s),t(`vertexPrefix`,c),t(`trianglePrefix`,l),t(`triangles`,f.triangles,`read_write`),t(`sourceCellRows`,f.sourceCellRows,`read_write`),t(`firstDropped`,u,`atomic`)],constants:{VOLUME_COLUMNS:p,VOLUME_ROWS:m,EDGE_SLOT_COUNT:a,TRIANGLE_CAPACITY:f.triangles.length,VERTEX_CAPACITY:f.positions.length},declarations:`
${H}
${W}
${d?k:``}
${K}
override TRIANGLE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;

fn writeVolumeTriangle(row: u32, cellIndex: u32, indices: vec3u) -> bool {
  if (row >= TRIANGLE_CAPACITY) { return false; }
  if (any(indices >= vec3u(VERTEX_CAPACITY))) {
    atomicMin(&firstDropped[firstDroppedOffset], row);
    return false;
  }
  let word = 3u * row;
  triangles[trianglesOffset + word] = indices.x;
  triangles[trianglesOffset + word + 1u] = indices.y;
  triangles[trianglesOffset + word + 2u] = indices.z;
  sourceCellRows[sourceCellRowsOffset + row] = cellIndex;
  return true;
}
fn getVolumeCubeVertex(cell: vec3u, edge: u32) -> u32 {
  return getVolumeSlotStart(getVolumeEdgeSlot(cell, edge));
}
${d?re:``}
`,invocationCount:o,body:`
let code = cellCodes[cellCodesOffset + index];
if (code == 0u) { return; }
var outputRow = 0u;
if (index > 0u) { outputRow = trianglePrefix[trianglePrefixOffset + index - 1u]; }
if (outputRow >= TRIANGLE_CAPACITY) { return; }

let cell = getVolumeCell(index);
let loops = getVolumeLoops(code);
var hubRow = getVolumeSlotStart(EDGE_SLOT_COUNT + index);
var cursor = 0u;
${d?`
let tunnel = getVolumeTunnel(loops, code);
// contract-allow: single-invocation A cube tunnel has at most 12 strip steps.
for (var step = 0u; step < VOLUME_EDGE_COUNT; step++) {
  if (step >= tunnel.length) { break; }
  let following = (step + 1u) % tunnel.length;
  let before = tunnel.edges[step];
  let after = tunnel.edges[following];
  let advancesFirst = (tunnel.moves & (1u << step)) != 0u;
  let boundaryStart = getVolumeCubeVertex(cell, select(after.y, before.x, advancesFirst));
  let boundaryEnd = getVolumeCubeVertex(cell, select(before.y, after.x, advancesFirst));
  let opposite = getVolumeCubeVertex(cell, select(before.x, before.y, advancesFirst));
  let afterBoundary = select(tunnel.bridgeRows[step], tunnel.bridgeRows[following], advancesFirst);
  let beforeBoundary = select(tunnel.bridgeRows[following], tunnel.bridgeRows[step], advancesFirst);
  if (!writeVolumeTunnelStep(&outputRow, index, vec3u(boundaryStart, boundaryEnd, opposite),
    vec2u(afterBoundary, beforeBoundary), hubRow)) { return; }
}
hubRow += tunnel.bridgeCount;
`:``}
// contract-allow: single-invocation A cube has at most 4 contour loops.
for (var loopIndex = 0u; loopIndex < MAXIMUM_VOLUME_LOOPS; loopIndex++) {
  if (loopIndex >= loops.count) { break; }
  let length = loops.lengths[loopIndex];
  ${d?`
  if (usesVolumeTunnelLoop(tunnel, loopIndex)) {
    cursor += length;
    continue;
  }
  `:``}
  let root = getVolumeFanRoot(loops, cursor, length);
  let usesHub = root == NO_VOLUME_EDGE;
  let first = select(root, 0u, usesHub);
  let anchor = select(getVolumeCubeVertex(cell, loops.edges[cursor + first]), hubRow, usesHub);
  let triangleCount = select(length - 2u, length, usesHub);
  // contract-allow: single-invocation A cube emits at most 12 triangles.
  for (var triangle = 0u; triangle < VOLUME_EDGE_COUNT; triangle++) {
    if (triangle >= triangleCount) { break; }
    let step = first + triangle + select(1u, 0u, usesHub);
    let second = getVolumeCubeVertex(cell, loops.edges[cursor + step % length]);
    let third = getVolumeCubeVertex(cell, loops.edges[cursor + (step + 1u) % length]);
    if (!writeVolumeTriangle(outputRow, index, vec3u(anchor, second, third))) { return; }
    outputRow++;
  }
  hubRow += select(0u, 1u, usesHub);
  cursor += length;
}
`})}function ce(e,{id:r,dimensions:i,cellCount:a,edgeSlotCount:o,firstDropped:s,parameters:c,vertexPrefix:l,trianglePrefix:u,resolveInterior:d,output:f},p){let[m,h,g]=i,{status:_}=f,v=f.positions.length,y=f.triangles.length,b=o+a-1;return[n(e,{id:`${r}-vertex-status`,operation:G,variant:`marching-cubes-vertex-status`,bindings:[t(`vertexPrefix`,l),t(`written`,_.vertexCount,`read_write`),t(`required`,_.requiredVertexCount,`read_write`)],invocationCount:1,declarations:`override LAST_VERTEX_SLOT: u32;
override VERTEX_CAPACITY: u32;`,constants:{LAST_VERTEX_SLOT:b,VERTEX_CAPACITY:v},body:`
let total = vertexPrefix[vertexPrefixOffset + LAST_VERTEX_SLOT];
required[requiredOffset] = total;
written[writtenOffset] = min(total, VERTEX_CAPACITY);
`}),n(e,{id:`${r}-triangle-status`,operation:G,variant:`marching-cubes-triangle-status`,bindings:[t(`settings`,c),t(`vertexPrefix`,l),t(`trianglePrefix`,u),...p||d?[t(`firstDropped`,s)]:[],t(`written`,_.count,`read_write`),t(`required`,_.requiredCount,`read_write`),t(`overflow`,_.overflow,`read_write`),t(`complete`,_.complete,`read_write`)],invocationCount:1,declarations:`
${H}
${U}
override LAST_VERTEX_SLOT: u32;
override LAST_CELL: u32;
override VERTEX_CAPACITY: u32;
${p?`override TRIANGLE_CAPACITY: u32;`:``}
`,constants:{VOLUME_COLUMNS:m,VOLUME_ROWS:h,VOLUME_LAYERS:g,LAST_VERTEX_SLOT:b,LAST_CELL:a-1,VERTEX_CAPACITY:v,...p?{TRIANGLE_CAPACITY:y}:{}},body:`
let total = trianglePrefix[trianglePrefixOffset + LAST_CELL];
let kept = ${p?`min(min(total, TRIANGLE_CAPACITY), firstDropped[firstDroppedOffset])`:`0u`};
let drops = kept < total || vertexPrefix[vertexPrefixOffset + LAST_VERTEX_SLOT] > VERTEX_CAPACITY;
required[requiredOffset] = total;
written[writtenOffset] = kept;
overflow[overflowOffset] = select(0u, 1u, drops);
complete[completeOffset] = select(0u, 1u, !drops && hasValidVolumeSettings()${d?` && firstDropped[firstDroppedOffset + 1u] == 0xffffffffu`:``});
`})]}var Y=[`count`,`requiredCount`,`vertexCount`,`requiredVertexCount`,`overflow`,`complete`],X=Math.floor(d/12),le=class{id;spatialContext;estimatedCommandNodeCount;dimensions;edgeSlotCount;cellCount;resolveInterior;initialParameters;inputs;output;ownershipViews;bindingViews;constructor(t){let{id:n=P,grid:r,values:i,validity:a,isovalue:c=0,topology:d=`face-decider`,parameters:m,spatialContext:g,output:v}=_(t,[`id`,`grid`,`values`,`validity`,`isovalue`,`topology`,`parameters`,`spatialContext`,`output`]);this.id=n,e(n,d===`face-decider`||d===`mc33`,`topology must be 'face-decider' or 'mc33'`),this.resolveInterior=d===`mc33`,this.spatialContext=h(n,g,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(n,r!=null,`grid must be given`);let b=_(r,[`nx`,`ny`,`nz`,`origin`,`spacing`]),x=R(n,b),{nx:S,ny:C,nz:w}=b;this.dimensions=[S,C,w],this.edgeSlotCount=3*x,this.cellCount=(S-1)*(C-1)*(w-1),this.initialParameters=B(n,b,c),u(i,[`float32`],`${n} values`,n),s(n,`values`,i,x),a!==void 0&&(u(a,[`uint32`],`${n} validity`,n),s(n,`validity`,a,x)),m!==void 0&&(u(m,[`float32`],`${n} parameters`,n),s(n,`parameters`,m,7)),this.inputs={values:i,validity:a,parameters:m},e(n,v!=null,`output must be given`);let{positions:T,normals:E,triangles:D,sourceCellRows:O,status:k}=_(v,[`positions`,`normals`,`triangles`,`sourceCellRows`,`status`]);u(T,[`float32x3`],`${n} output.positions`,n),u(E,[`float32x3`],`${n} output.normals`,n),u(D,[`uint32x3`],`${n} output.triangles`,n),u(O,[`uint32`],`${n} output.sourceCellRows`,n),l(n,`output.positions.length`,T.length,0,X,`MAXIMUM_MESH_ROWS`),l(n,`output.triangles.length`,D.length,0,X,`MAXIMUM_MESH_ROWS`),s(n,`output.normals`,E,T.length),s(n,`output.sourceCellRows`,O,D.length),e(n,k!=null,`output.status must provide all six status views`),o(n,k,Y,e=>`output.status.${String(e)} must be one of ${Y.join(`, `)}`);let A=_(k,Y);for(let e of Y){let t=A[e];u(t,[`uint32`],`${n} output.status.${e}`,n),s(n,`output.status.${e}`,t,1)}this.output={positions:T,normals:E,triangles:D,sourceCellRows:O,status:A};let j={"output.positions":T,"output.normals":E},M={"output.triangles":D,"output.sourceCellRows":O},N={"output.status.vertexCount":A.vertexCount,"output.status.requiredVertexCount":A.requiredVertexCount},F={"output.status.count":A.count,"output.status.requiredCount":A.requiredCount,"output.status.overflow":A.overflow,"output.status.complete":A.complete},I={...j,...M,...N,...F},L=T.length>0?j:{},z=T.length>0&&D.length>0?M:{},V={...L,...z,...N,...F};p(n,V,this.inputs),y(n,V,{separateDispatches:!0});for(let e of[L,z,N,F])y(n,e);this.ownershipViews=Object.values({...this.inputs,...I}),this.bindingViews={...this.inputs,...V},this.estimatedCommandNodeCount=22,f(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,dimensions:n,edgeSlotCount:r,cellCount:o,initialParameters:s,inputs:c,output:u}=this;a(t,e,this.ownershipViews),v(e,t,this.bindingViews);let d=(r+o)*Uint32Array.BYTES_PER_ELEMENT;return l(t,`vertex scan scratch byteLength`,d,0,e.device.limits.maxBufferSize,`device maxBufferSize`),i(e.device,t,`vertex scan scratch`,d,`reduce grid.nx, grid.ny or grid.nz`),ie(e,{id:t,dimensions:n,edgeSlotCount:r,cellCount:o,resolveInterior:this.resolveInterior,initialParameters:s,output:u,...c})}},Z={nx:13,ny:13,nz:9,origin:[-3,-3,-2],spacing:[.5,.5,.5]},Q=2048,$=4096,ue=E({parameters:O,caption:`Change the isovalue or stretch the same sampled volume along z.`,createInputs({world:e}){let{nx:t,ny:n,nz:r}=Z;return{samples:Float32Array.from({length:t*n*r},(e,r)=>{let i=Z.origin[0]+r%t*Z.spacing[0],a=Z.origin[1]+Math.floor(r/t)%n*Z.spacing[1],o=Z.origin[2]+Math.floor(r/(t*n))*Z.spacing[2];return(Math.hypot(i,a)-1.65)**2+o**2-.62**2}),world:e}},build(e,{samples:t,world:r}){let i=e.upload(`samples`,`float32`,t),a=e.allocate(`parameters`,`float32`,7),o=e.allocate(`positions`,`float32x3`,Q),s=e.allocate(`triangles`,`uint32x3`,$),c=e.allocate(`count`,`uint32`,1),l=e.allocate(`vertex-count`,`uint32`,1);e.graph.add(new le({grid:Z,values:i.view,parameters:a.view,output:{positions:o.view,normals:e.allocate(`normals`,`float32x3`,Q).view,triangles:s.view,sourceCellRows:e.allocate(`source-cell-rows`,`uint32`,$).view,status:{count:c.view,vertexCount:l.view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,requiredVertexCount:e.allocate(`required-vertex-count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}}));let u=e.allocate(`projected`,`float32x2`,Q),d=Math.min(r.width/5.6,r.height/4.6);return e.graph.add({getCommandNodes:e=>[n(e,{id:`project-isosurface`,operation:`VolumeIsosurfaceDisplay`,invocationCount:Q,bindings:[{name:`positions`,view:o.view,type:`f32`,access:`read`},{name:`vertexCount`,view:l.view,type:`u32`,access:`read`},{name:`projected`,view:u.view,type:`f32`,access:`read_write`}],body:`
if (index >= vertexCount[vertexCountOffset]) { return; }
let source = positionsOffset + 3u * index;
let horizontal = positions[source];
let vertical = 0.66 * positions[source + 1u] + 0.75 * positions[source + 2u];
let targetIndex = projectedOffset + 2u * index;
projected[targetIndex] = ${(r.width/2).toFixed(8)} + ${d.toFixed(8)} * horizontal;
projected[targetIndex + 1u] = 0.5 + ${d.toFixed(8)} * vertical;`})]}),{outputs:{projected:u,triangles:s,count:c},update(e){let t=e[`grid.spacing`],n={...Z,origin:[Z.origin[0],Z.origin[1],-((Z.nz-1)*t)/2],spacing:[Z.spacing[0],Z.spacing[1],t]};a.write(V(n,e.isovalue))}}},interaction:D(O,{kind:`pad`,hint:`adjust the surface`,x:`isovalue`,y:`grid.spacing`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`triangles`,positions:e.projected,triangles:e.triangles,count:e.count}]});export{ue as default};