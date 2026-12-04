import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{t as r}from"./common-BvC4CAOY.js";import{C as i,F as a,_ as o,j as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as u,s as d,t as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{t as m}from"./gpu-scan-DYqXBYCv.js";import{t as h}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as g}from"./status-MPS6789t.js";import{n as _}from"./exact-orientation-wgsl-Dp1z44NC.js";import{u as v}from"./wgsl-common-BKrfDSni.js";import{a as y,i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";var x=[`count`,`requiredCount`,`overflow`,`duplicateCount`,`invalidCount`,`candidateOverflow`,`uncertainCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`,`unresolvedCount`];function S(e,r){let i=t(r,x);for(let t of[`complete`,`unresolvedCount`])n(e,i[t]===void 0,`output.status.${t} is unsupported; use output.status.converged and capacity diagnostics`);return i}var C=4096,w=2048,T=1073741823;function E(e,t,n=0){let r=2*t+Math.max(n,1)+7;return o(e,`scratch triangle count`,r,8,T),r}function D(e,t,n,r=0){let a=E(t,n,r);return i(e,t,`triangle topology scratch`,16*a,`reduce positions rows or groups.count`),a}function O(e){if(e<1)return 0;let t=4*Math.ceil(Math.log2(e+2))+32+Math.ceil(.5*Math.sqrt(e));return r(2*e+32,t,C)}function k(e,t=0){let n=O(e),r=E(`GPUDelaunayTessellation`,e,t);return e<=2048&&r<=4104?Math.min(n,4*Math.ceil(Math.log2(e+2))+32+Math.ceil(.5*Math.sqrt(e))):n}var A=`GPUDelaunayTessellation`;function j(e,t,n){let{id:r,pointCount:i,positionsBinding:a,binding:o,triangleVertices:s,triangleAdjacency:c,replacement:l,children:u,votes:f,pointLocations:p,state:m}=t;if(i>2048||t.scratchTriangleCapacity>4104)return[];let{TOPOLOGY_WRITE_WGSL:h,INSERTION_PRIORITY_WGSL:g,INSERTION_VOTE_BODY_WGSL:_,INSERTION_SPLIT_BODY_WGSL:v,REPAIR_ADJACENCY_BODY_WGSL:y,RELOCATE_BODY_WGSL:b,FLIP_EVALUATE_BODY_WGSL:x,FLIP_APPLY_BODY_WGSL:S}=n,w=[];if(k(i,t.groupCount)<O(i)){let n=`const ITERATION_LIMIT: u32 = ${Math.min(O(i),C)}u;`,T=e=>e.replace(/state\[stateOffset(?: \+ \d+u)?\]/g,e=>`atomicLoad(&${e})`),E=e=>e.replace(/atomicMin\(&votes\[([^\]]+)\], ([^)]+)\)/g,`votes[$1] = min(votes[$1], $2)`);w.push(d(e,{id:`${r}-continue-insertion`,operation:A,variant:`serial-insertion-continuation`,bindings:[a,o(`triangleVertices`,s,`read_write`),o(`triangleAdjacency`,c,`read_write`),o(`replacement`,l,`read_write`),o(`children`,u,`read_write`),o(`votes`,f,`read_write`),o(`pointLocations`,p,`read_write`),o(`state`,m,`read_write`,`atomic<u32>`)],invocationCount:1,workgroupSize:32,declarations:`${t.orientationDeclarations}
${n}
const PHASE_OFFSET: u32 = 0u;
${h}
${g}
fn voteForInsertion(index: u32) { ${E(_)} }
fn splitInsertion(index: u32) { ${v} }
fn repairInsertion(index: u32) { ${T(y)} }
fn relocateInsertion(index: u32) { ${b} }`,body:`loop {
    if (atomicLoad(&state[stateOffset + 1u]) != 0u || atomicLoad(&state[stateOffset + 2u]) == 0u ||
        atomicLoad(&state[stateOffset + 6u]) >= ITERATION_LIMIT) { break; }
    atomicAdd(&state[stateOffset + 3u], 2u);
    atomicAdd(&state[stateOffset + 6u], 1u);
    // Force legalization even if the last parallel round found no illegal edge.
    atomicStore(&state[stateOffset + 4u], 1u);
    atomicStore(&state[stateOffset + 5u], 0u);
    for (var site = 0u; site < POINT_COUNT; site++) { voteForInsertion(site); }
    for (var site = 0u; site < POINT_COUNT; site++) { splitInsertion(site); }
    for (var triangle = 0u; triangle < atomicLoad(&state[stateOffset]); triangle++) { repairInsertion(triangle); }
    for (var site = 0u; site < POINT_COUNT; site++) { relocateInsertion(site); }
  }`}),d(e,{id:`${r}-continue-flips`,operation:A,variant:`serial-flip-continuation`,bindings:[a,o(`triangleVertices`,s,`read_write`),o(`triangleAdjacency`,c,`read_write`),o(`replacement`,l,`read_write`),o(`children`,u,`read_write`),o(`votes`,f,`read_write`),o(`state`,m,`read_write`)],invocationCount:1,workgroupSize:32,declarations:`${t.flipDeclarations}
${n}
const PHASE_OFFSET: u32 = 1u;
${h}
fn evaluateFlip(index: u32) {
${E(x).replace(/atomicLoad\(&([^)]*)\)/g,`$1`).replace(`atomicAdd(&state[stateOffset + 4u], 1u)`,`state[stateOffset + 4u] = state[stateOffset + 4u] + 1u`)}
}
fn applyFlip(index: u32) { ${S} }
fn repairFlip(index: u32) { ${y} }`,body:`loop {
    if (state[stateOffset + 1u] != 0u || state[stateOffset + 2u] != 0u ||
        state[stateOffset + 4u] == 0u || state[stateOffset + 6u] >= ITERATION_LIMIT) { break; }
    state[stateOffset + 3u] = state[stateOffset + 3u] + 2u;
    state[stateOffset + 6u] = state[stateOffset + 6u] + 1u;
    state[stateOffset + 4u] = 0u;
    for (var triangle = 0u; triangle < state[stateOffset]; triangle++) { evaluateFlip(triangle); }
    for (var triangle = 0u; triangle < state[stateOffset]; triangle++) { applyFlip(triangle); }
    for (var triangle = 0u; triangle < state[stateOffset]; triangle++) { repairFlip(triangle); }
  }
  state[stateOffset + 7u] = select(0u, 1u, state[stateOffset + 2u] > 0u || state[stateOffset + 4u] > 0u);`}))}return w}function M(e,t){let r=Object.entries(t).filter(e=>!!e[1]);for(let t=0;t<r.length;t++){let[i,o]=r[t];if(o.length===0)continue;let s=o.buffer.defaultBuffer?a(o.buffer.defaultBuffer):o.buffer;for(let c=t+1;c<r.length;c++){let[t,l]=r[c];if(l.length===0)continue;let u=l.buffer.defaultBuffer?a(l.buffer.defaultBuffer):l.buffer;n(e,s!==u||o.byteOffset+o.length*o.rowByteLength<=l.byteOffset||l.byteOffset+l.length*l.rowByteLength<=o.byteOffset,`${i} and ${t} logical byte ranges must not overlap`)}}}var N=`GPUDelaunayTessellation`,P=1431655765;function F(e,t){return{"output.triangles":e.triangles,...Object.fromEntries(Object.entries(e.status).map(([e,t])=>[`output.status.${e}`,t])),"output.groups.triangleCounts":t?e.groups?.triangleCounts:void 0,"output.groups.triangleOffsets":t?e.groups?.triangleOffsets:void 0,"output.groups.status.converged":t?e.groups?.status.converged:void 0}}var I=9,L=512,R=I*C+L,z=55,B=`const INVALID_SITE_KEY: u32 = 0xffffffffu;`,V=`
const INCIRCLE_FILTER_BOUND: f32 = 1.0e-6;
// 2^-30: nonzero coordinates below this could underflow the float filter.
const INCIRCLE_TINY_COORDINATE: f32 = 9.313225746154785e-10;
// 2^-90: below this permanent, underflow error could exceed the filter slack.
const INCIRCLE_MINIMUM_PERMANENT: f32 = 8.077935669463161e-28;
const INCIRCLE_MAXIMUM_SPAN: i32 = ${z};
// Workspace layout in 16-bit limbs: six 5-limb differences, two 11-limb scratch values, an
// 11-limb lift, an 11-limb minor, a 22-limb product, and 22-limb positive and negative sums.
const INCIRCLE_DIFFERENCES: u32 = 0u;
const INCIRCLE_SCRATCH_A: u32 = 30u;
const INCIRCLE_SCRATCH_B: u32 = 41u;
const INCIRCLE_LIFT: u32 = 52u;
const INCIRCLE_MINOR: u32 = 63u;
const INCIRCLE_PRODUCT: u32 = 74u;
const INCIRCLE_POSITIVE: u32 = 96u;
const INCIRCLE_NEGATIVE: u32 = 118u;
const INCIRCLE_WORKSPACE_LIMBS: u32 = 140u;

fn incircleCopy(work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>, destination: u32, source: u32, limbs: u32) {
  for (var limb = 0u; limb < limbs; limb++) { (*work)[destination + limb] = (*work)[source + limb]; }
}

// destination += source over limbs; callers guarantee the sum fits.
fn incircleAdd(work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>, destination: u32, source: u32, limbs: u32) {
  var carry = 0u;
  for (var limb = 0u; limb < limbs; limb++) {
    let sum = (*work)[destination + limb] + (*work)[source + limb] + carry;
    (*work)[destination + limb] = sum & 0xffffu;
    carry = sum >> 16u;
  }
}

// destination -= source over limbs; callers guarantee destination >= source.
fn incircleSubtract(work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>, destination: u32, source: u32, limbs: u32) {
  var borrow = 0u;
  for (var limb = 0u; limb < limbs; limb++) {
    let difference = (*work)[destination + limb] + 0x10000u - (*work)[source + limb] - borrow;
    (*work)[destination + limb] = difference & 0xffffu;
    borrow = 1u - (difference >> 16u);
  }
}

fn incircleCompare(work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>, firstOffset: u32, secondOffset: u32, limbs: u32) -> i32 {
  for (var limb = limbs; limb > 0u; limb--) {
    let left = (*work)[firstOffset + limb - 1u];
    let right = (*work)[secondOffset + limb - 1u];
    if (left != right) { return select(-1, 1, left > right); }
  }
  return 0;
}

// destination[0, leftLimbs + rightLimbs) = left * right; destination must not overlap either
// factor. Limbs stay below 2^16 after each row and the running carry is at most 2^16, so no
// u32 operation overflows.
fn incircleMultiply(
  work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>,
  destination: u32, leftOffset: u32, leftLimbs: u32, rightOffset: u32, rightLimbs: u32
) {
  for (var limb = 0u; limb < leftLimbs + rightLimbs; limb++) { (*work)[destination + limb] = 0u; }
  for (var i = 0u; i < leftLimbs; i++) {
    let leftLimb = (*work)[leftOffset + i];
    if (leftLimb != 0u) {
      var carry = 0u;
      for (var j = 0u; j < rightLimbs; j++) {
        let product = leftLimb * (*work)[rightOffset + j];
        let sum = (*work)[destination + i + j] + (product & 0xffffu) + carry;
        (*work)[destination + i + j] = sum & 0xffffu;
        carry = (sum >> 16u) + (product >> 16u);
      }
      (*work)[destination + i + rightLimbs] = carry;
    }
  }
}

// Writes |value| * 2^-minimumExponent as a 5-limb integer.
fn incircleLoadMagnitude(
  work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>, destination: u32, valueBits: u32, alignmentExponent: i32
) {
  let absoluteBits = valueBits & 0x7fffffffu;
  let biasedExponent = absoluteBits >> 23u;
  let significand = select(0x800000u | (absoluteBits & 0x7fffffu), absoluteBits, biasedExponent == 0u);
  let shift = select(i32(biasedExponent) - 150, -149, biasedExponent == 0u) - alignmentExponent;
  for (var limb = 0u; limb < 5u; limb++) {
    let relative = 16 * i32(limb) - shift;
    var value = 0u;
    if (relative >= 0 && relative < 24) {
      value = significand >> u32(relative);
    } else if (relative < 0 && relative > -16) {
      value = significand << u32(-relative);
    }
    (*work)[destination + limb] = value & 0xffffu;
  }
}

// Writes |first - second| into difference slot and returns whether it is negative.
fn incircleDifference(
  work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>, slot: u32, first: u32, second: u32, alignmentExponent: i32
) -> bool {
  let differenceOffset = INCIRCLE_DIFFERENCES + 5u * slot;
  incircleLoadMagnitude(work, INCIRCLE_SCRATCH_A, first, alignmentExponent);
  incircleLoadMagnitude(work, INCIRCLE_SCRATCH_B, second, alignmentExponent);
  let firstNegative = (first >> 31u) == 1u;
  let secondNegative = (second >> 31u) == 1u;
  if (firstNegative != secondNegative) {
    incircleCopy(work, differenceOffset, INCIRCLE_SCRATCH_A, 5u);
    incircleAdd(work, differenceOffset, INCIRCLE_SCRATCH_B, 5u);
    return firstNegative;
  }
  if (incircleCompare(work, INCIRCLE_SCRATCH_A, INCIRCLE_SCRATCH_B, 5u) >= 0) {
    incircleCopy(work, differenceOffset, INCIRCLE_SCRATCH_A, 5u);
    incircleSubtract(work, differenceOffset, INCIRCLE_SCRATCH_B, 5u);
    return firstNegative;
  }
  incircleCopy(work, differenceOffset, INCIRCLE_SCRATCH_B, 5u);
  incircleSubtract(work, differenceOffset, INCIRCLE_SCRATCH_A, 5u);
  return !firstNegative;
}

// Adds sign * lift(x, y) * (p * q - r * t) for difference slots to the exact sums.
fn incircleAccumulateRow(
  work: ptr<function, array<u32, INCIRCLE_WORKSPACE_LIMBS>>,
  negatives: ptr<function, array<u32, 6>>,
  x: u32, y: u32, p: u32, q: u32, r: u32, t: u32, rowNegative: bool
) {
  let differences = INCIRCLE_DIFFERENCES;
  incircleMultiply(work, INCIRCLE_SCRATCH_A, differences + 5u * x, 5u, differences + 5u * x, 5u);
  incircleMultiply(work, INCIRCLE_SCRATCH_B, differences + 5u * y, 5u, differences + 5u * y, 5u);
  (*work)[INCIRCLE_SCRATCH_A + 10u] = 0u;
  (*work)[INCIRCLE_SCRATCH_B + 10u] = 0u;
  incircleCopy(work, INCIRCLE_LIFT, INCIRCLE_SCRATCH_A, 11u);
  incircleAdd(work, INCIRCLE_LIFT, INCIRCLE_SCRATCH_B, 11u);

  incircleMultiply(work, INCIRCLE_SCRATCH_A, differences + 5u * p, 5u, differences + 5u * q, 5u);
  incircleMultiply(work, INCIRCLE_SCRATCH_B, differences + 5u * r, 5u, differences + 5u * t, 5u);
  (*work)[INCIRCLE_SCRATCH_A + 10u] = 0u;
  (*work)[INCIRCLE_SCRATCH_B + 10u] = 0u;
  let firstNegative = ((*negatives)[p] ^ (*negatives)[q]) == 1u;
  let secondNegative = ((*negatives)[r] ^ (*negatives)[t]) == 1u;
  var minorNegative = firstNegative;
  if (firstNegative != secondNegative) {
    incircleCopy(work, INCIRCLE_MINOR, INCIRCLE_SCRATCH_A, 11u);
    incircleAdd(work, INCIRCLE_MINOR, INCIRCLE_SCRATCH_B, 11u);
  } else if (incircleCompare(work, INCIRCLE_SCRATCH_A, INCIRCLE_SCRATCH_B, 11u) >= 0) {
    incircleCopy(work, INCIRCLE_MINOR, INCIRCLE_SCRATCH_A, 11u);
    incircleSubtract(work, INCIRCLE_MINOR, INCIRCLE_SCRATCH_B, 11u);
  } else {
    incircleCopy(work, INCIRCLE_MINOR, INCIRCLE_SCRATCH_B, 11u);
    incircleSubtract(work, INCIRCLE_MINOR, INCIRCLE_SCRATCH_A, 11u);
    minorNegative = !firstNegative;
  }

  incircleMultiply(work, INCIRCLE_PRODUCT, INCIRCLE_LIFT, 11u, INCIRCLE_MINOR, 11u);
  if (minorNegative != rowNegative) {
    incircleAdd(work, INCIRCLE_NEGATIVE, INCIRCLE_PRODUCT, 22u);
  } else {
    incircleAdd(work, INCIRCLE_POSITIVE, INCIRCLE_PRODUCT, 22u);
  }
}

// Exact sign of the incircle determinant: -1, 0 or 1, or 2 when it cannot be evaluated.
fn incircleExact(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, point: vec2<f32>) -> i32 {
  var bits = array<u32, 8>(
    bitcast<u32>(a.x), bitcast<u32>(a.y), bitcast<u32>(b.x), bitcast<u32>(b.y),
    bitcast<u32>(c.x), bitcast<u32>(c.y), bitcast<u32>(point.x), bitcast<u32>(point.y));
  var minimumExponent: i32 = 100000;
  var maximumExponent: i32 = -100000;
  for (var coordinate = 0u; coordinate < 8u; coordinate++) {
    let magnitude = bits[coordinate] & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) { return 2; }
    if (magnitude != 0u) {
      let exponentBits = magnitude >> 23u;
      let exponent = select(i32(exponentBits) - 150, -149, exponentBits == 0u);
      minimumExponent = min(minimumExponent, exponent);
      maximumExponent = max(maximumExponent, exponent);
    }
  }
  if (minimumExponent > maximumExponent) { return 0; }
  // Aligned coordinates have at most 24 + 55 = 79 bits, so differences fit 5 limbs, lifts and
  // minors 11 limbs, and the three 322-bit terms 22 limbs.
  if (maximumExponent - minimumExponent > INCIRCLE_MAXIMUM_SPAN) { return 2; }
  var work: array<u32, INCIRCLE_WORKSPACE_LIMBS>;
  // Sign bits of the six differences, 1 when negative.
  var negatives: array<u32, 6>;
  for (var slot = 0u; slot < 6u; slot++) {
    let negative = incircleDifference(&work, slot, bits[slot], bits[6u + (slot & 1u)], minimumExponent);
    negatives[slot] = select(0u, 1u, negative);
  }
  // Slots: 0 adx, 1 ady, 2 bdx, 3 bdy, 4 cdx, 5 cdy, all relative to point.
  // alift * (bdx cdy - cdx bdy) - blift * (adx cdy - cdx ady) + clift * (adx bdy - bdx ady)
  incircleAccumulateRow(&work, &negatives, 0u, 1u, 2u, 5u, 4u, 3u, false);
  incircleAccumulateRow(&work, &negatives, 2u, 3u, 0u, 5u, 4u, 1u, true);
  incircleAccumulateRow(&work, &negatives, 4u, 5u, 0u, 3u, 2u, 1u, false);
  return incircleCompare(&work, INCIRCLE_POSITIVE, INCIRCLE_NEGATIVE, 22u);
}

// Sign of the incircle determinant for the counter-clockwise triangle abc: 1 when point is strictly
// inside the circumcircle, -1 strictly outside, 0 on it. Unrepresentable inputs (non-finite, or an
// exponent span over 55 bits) keep the float sign.
fn incircleSign(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, point: vec2<f32>) -> i32 {
  let av = a - point;
  let bv = b - point;
  let cv = c - point;
  let bcLeft = bv.x * cv.y;
  let bcRight = cv.x * bv.y;
  let caLeft = cv.x * av.y;
  let caRight = av.x * cv.y;
  let abLeft = av.x * bv.y;
  let abRight = bv.x * av.y;
  let aLift = av.x * av.x + av.y * av.y;
  let bLift = bv.x * bv.x + bv.y * bv.y;
  let cLift = cv.x * cv.x + cv.y * cv.y;
  let determinant = aLift * (bcLeft - bcRight) + bLift * (caLeft - caRight) + cLift * (abLeft - abRight);
  let permanent = (abs(bcLeft) + abs(bcRight)) * aLift + (abs(caLeft) + abs(caRight)) * bLift +
    (abs(abLeft) + abs(abRight)) * cLift;
  let first = vec4<f32>(a, b);
  let second = vec4<f32>(c, point);
  let tiny = any((abs(first) < vec4<f32>(INCIRCLE_TINY_COORDINATE)) & (first != vec4<f32>(0.0))) ||
    any((abs(second) < vec4<f32>(INCIRCLE_TINY_COORDINATE)) & (second != vec4<f32>(0.0)));
  if (!tiny && permanent >= INCIRCLE_MINIMUM_PERMANENT) {
    let bound = INCIRCLE_FILTER_BOUND * permanent;
    if (determinant > bound) { return 1; }
    if (-determinant > bound) { return -1; }
  }
  let exact = incircleExact(a, b, c, point);
  if (exact == 2) { return i32(sign(determinant)); }
  return exact;
}`,ee=`
fn compareCoordinates(a: f32, b: f32) -> i32 {
  return select(select(0, -1, a < b), 1, a > b);
}
// Sign of orient(r, S_k, p): the tilted direction d_k decides, axis comparison first.
fn orientRealSuper(r: vec2<f32>, superIndex: u32, p: vec2<f32>) -> i32 {
  let dx = compareCoordinates(p.x, r.x);
  let dy = compareCoordinates(p.y, r.y);
  if (superIndex == 0u) { return select(dx, dy, dy != 0); }
  if (superIndex == 1u) { return select(dy, -dx, dx != 0); }
  return select(dx, -dy, dy != 0);
}
// Sign of orient(point(a), point(b), point(p)) for a real site p; a and b may be super vertices.
fn orientSymbolic(a: u32, b: u32, p: u32) -> i32 {
  let point = pointAt(p);
  if (a < POINT_COUNT && b < POINT_COUNT) { return orientSign(pointAt(a), pointAt(b), point); }
  if (a < POINT_COUNT) { return orientRealSuper(pointAt(a), b - POINT_COUNT, point); }
  if (b < POINT_COUNT) { return -orientRealSuper(pointAt(b), a - POINT_COUNT, point); }
  return select(-1, 1, b - POINT_COUNT == (a - POINT_COUNT + 1u) % 3u);
}`,te=`
// p is collinear with a and b: strictly inside the chord, exact comparisons only.
fn isInsideOpenSegment(a: vec2<f32>, b: vec2<f32>, p: vec2<f32>) -> bool {
  if (a.x != b.x) { return p.x > min(a.x, b.x) && p.x < max(a.x, b.x); }
  return p.y > min(a.y, b.y) && p.y < max(a.y, b.y);
}

// Sign of orient(x, y, z) when at least two of the three are super vertices, from their indices
// only: rotations of (S0, S1, S2) are counter-clockwise, and with one real vertex the two super
// vertices that follow it in cyclic order decide, as in orientSymbolic.
fn orientMostlySuper(x: u32, y: u32, z: u32) -> i32 {
  var rows = array<u32, 3>(x, y, z);
  var realSlot = 3u;
  for (var slot = 0u; slot < 3u; slot++) {
    if (rows[slot] < POINT_COUNT) { realSlot = slot; }
  }
  if (realSlot == 3u) {
    return select(-1, 1, rows[1] - POINT_COUNT == (rows[0] - POINT_COUNT + 1u) % 3u);
  }
  let first = rows[(realSlot + 1u) % 3u] - POINT_COUNT;
  let second = rows[(realSlot + 2u) % 3u] - POINT_COUNT;
  return select(-1, 1, second == (first + 1u) % 3u);
}

// D(x, y, z, p) for a counter-clockwise triangle x y z and a real site p: 1 inside, -1 outside.
// Never 0.
fn getInsideSign(x: u32, y: u32, z: u32, p: u32) -> i32 {
  var rows = array<u32, 4>(x, y, z, p);
  var farthestSlot = 3u;
  for (var slot = 0u; slot < 3u; slot++) {
    if (rows[slot] >= POINT_COUNT && (farthestSlot == 3u || rows[slot] > rows[farthestSlot])) {
      farthestSlot = slot;
    }
  }
  if (farthestSlot == 3u) {
    let incircle = incircleSign(pointAt(x), pointAt(y), pointAt(z), pointAt(p));
    if (incircle != 0) { return incircle; }
  }
  // One orientation decides the rest: the chord of a circle through a super vertex, or the
  // cofactor of the dominant site of a cocircular quadruple.
  var first = 0u;
  var second = 0u;
  var third = p;
  var cofactorSign = 1;
  if (farthestSlot != 3u) {
    first = rows[(farthestSlot + 1u) % 3u];
    second = rows[(farthestSlot + 2u) % 3u];
  } else {
    var dominant = 0u;
    for (var slot = 1u; slot < 4u; slot++) {
      if (rows[slot] < rows[dominant]) { dominant = slot; }
    }
    var others = array<u32, 3>(0u, 0u, 0u);
    var otherCount = 0u;
    for (var slot = 0u; slot < 4u; slot++) {
      if (slot != dominant) {
        others[otherCount] = rows[slot];
        otherCount++;
      }
    }
    first = others[0];
    second = others[1];
    third = others[2];
    cofactorSign = select(1, -1, (dominant & 1u) == 1u);
  }
  let side = orientSymbolic(first, second, third);
  if (farthestSlot != 3u) {
    if (side != 0) { return side; }
    return select(-1, 1, isInsideOpenSegment(pointAt(first), pointAt(second), pointAt(p)));
  }
  return cofactorSign * side;
}

// Whether edge a -> b of T1 = (a, b, c), shared with T2 = (b, a, d), must flip: D(a, b, c, d) > 0.
// The arguments are permuted so the query is a real site (an interior edge has one): D(a, b, c, d)
// = D(b, a, d, c) (two swaps), = -D(b, c, d, a) (a 4-cycle), = D(a, c, d, b) (a 3-cycle).
fn isFlipRequired(a: u32, b: u32, c: u32, d: u32) -> bool {
  var x = a;
  var y = b;
  var z = c;
  var p = d;
  var parity = 1;
  var knownCounterClockwise = true;
  if (d >= POINT_COUNT) {
    if (c < POINT_COUNT) {
      x = b; y = a; z = d; p = c;
    } else if (a < POINT_COUNT) {
      x = b; y = c; z = d; p = a; parity = -1; knownCounterClockwise = false;
    } else {
      x = a; y = c; z = d; p = b; knownCounterClockwise = false;
    }
  }
  // Both c and d are super vertices here, so x y z has at most one real vertex.
  if (!knownCounterClockwise && orientMostlySuper(x, y, z) < 0) {
    let swap = x;
    x = y;
    y = swap;
    parity = -parity;
  }
  return parity * getInsideSign(x, y, z, p) > 0;
}`,H=`
fn getInsertionPriority(row: u32) -> u32 {
  var hash = row;
  hash = hash ^ (hash >> 16u);
  hash = hash * 0x85ebca6bu;
  hash = hash ^ (hash >> 13u);
  hash = hash * 0xc2b2ae35u;
  hash = hash ^ (hash >> 16u);
  return hash;
}`,U=`
fn getFlipPriority(edgeId: u32) -> u32 {
  var hash = edgeId & 0x7fffffffu;
  hash = hash ^ (hash >> 15u);
  hash = (hash * 0x2c1b3c6du) & 0x7fffffffu;
  hash = hash ^ (hash >> 12u);
  hash = (hash * 0x297a2d39u) & 0x7fffffffu;
  hash = hash ^ (hash >> 15u);
  return hash;
}`;function ne(e){if(!Number.isSafeInteger(e)||e<0)throw Error(`pointCount must be a non-negative safe integer`);return Math.max(0,2*e-5)}function re(e){return t(e,[`id`,`spatialContext`,`positions`,`groups`,`output`])}function ie(e,n){let r=t(e.output,[`triangles`,`status`,`groups`]),i=r.groups&&t(r.groups,[`triangleCounts`,`triangleOffsets`,`status`]);return Object.freeze({...e,groups:e.groups&&t(e.groups,[`ids`,`count`]),output:Object.freeze({...r,status:S(n,r.status),groups:i&&Object.freeze({...i,status:t(i.status,[`converged`])})})})}var ae=class{id;props;spatialContext;estimatedCommandNodeCount;constructor(e){let t=re(e);this.id=t.id??`delaunay-tessellation`;let n=ie(t,this.id);this.props=n,this.spatialContext=p(this.id,n.spatialContext);let{id:r}=this,{output:i}=n;s(n.positions,[`float32x2`],`${r} positions`),s(i.triangles,[`uint32x3`],`${r} output.triangles`),g(`${r} output.status`,i.status),o(r,`output.triangles rows`,i.triangles.length,0,P),n.groups&&o(r,`groups.count`,n.groups.count),E(r,n.positions.length,n.groups?.count??0);let a=F(i,!!n.groups);M(r,a);let u=i.status;if(b(r,{invalidCount:u.invalidCount,duplicateCount:u.duplicateCount,requiredCount:u.requiredCount}),b(r,{invalidCount:u.invalidCount,converged:u.converged,iterationCount:u.iterationCount,iterationLimitReached:u.iterationLimitReached,approximation:u.approximation}),b(r,{requiredCount:u.requiredCount,count:u.count,overflow:u.overflow}),i.triangles.length>0&&b(r,{requiredCount:u.requiredCount,triangles:i.triangles}),n.groups){let e=i.groups;b(r,{counts:e?.triangleCounts,converged:e?.status.converged}),b(r,{counts:e?.triangleCounts,requiredCount:u.requiredCount}),b(r,{counts:e?.triangleCounts,offsets:e?.triangleOffsets}),b(r,{converged:e?.status.converged,invalidCount:u.invalidCount})}if(l(r,Object.values(a),[n.positions,n.groups?.ids]),!i.status.requiredCount)throw Error(`${r} output.status.requiredCount is required`);if(n.groups){let{ids:e,count:t}=n.groups;if(s(e,[`uint32`],`${r} groups.ids`),e.length!==n.positions.length||!Number.isInteger(t)||t<1)throw Error(`${r} groups.ids must have one row per position and count at least 1`);let a=i.groups;if(!a)throw Error(`${r} output.groups is required with groups`);for(let e of[a.triangleCounts,a.status.converged,a.triangleOffsets])if(e&&(s(e,[`uint32`],`${r} output.groups`),e.length!==t))throw Error(`${r} output.groups views must have one row per group`)}if(i.status.duplicateCount&&(s(i.status.duplicateCount,[`uint32`],`${r} output.status.duplicateCount`),i.status.duplicateCount.length<1))throw Error(`${r} output.status.duplicateCount must contain one row`);this.estimatedCommandNodeCount=I*k(n.positions.length,n.groups?.count??0)+L,c(r,this.estimatedCommandNodeCount,R)}getCommandNodes(t){let{id:n,props:r}=this,{output:i}=r,{status:a}=i;y(t,n,{positions:r.positions,"groups.ids":r.groups?.ids,...F(i,!!r.groups)});let o=r.positions.length,s=r.groups?.count??0,c=D(t.device,n,o,s),l=(r,i)=>e(t,`${n}-${r}`,`uint32`,Math.max(i,1)),u=l(`triangle-vertices`,4*c),p=l(`triangle-adjacency`,4*c),m=l(`replacement`,3*c),h=l(`children`,4*c),g=l(`votes`,c),v=l(`point-locations`,o),b=l(`duplicate-flags`,o),x=l(`seeds`,4*Math.max(s,1)),S=l(`site-group-keys`,s?o:0),C=l(`group-invalid`,s),w=l(`state`,8),T=a.invalidCount??l(`invalid-count`,1),E=a.duplicateCount??l(`duplicate-count`,1),O=G({pointCount:o,scratchTriangleCapacity:c}),k=`${O}
${K}
${_}
${ee}`,A=`${k}
${V}
${te}
${U}`,j={name:`positions`,view:r.positions,type:`f32`,access:`read`},M=(e,t,n=`read`,r=`u32`)=>({name:e,view:t,type:r,access:n}),P=[f(t,{id:`${n}-initialize-state`,operation:N,view:w,type:`u32`,value:`0u`,componentCount:8}),d(t,{id:`${n}-initialize-status`,operation:N,variant:`initialize-status`,bindings:[M(`seeds`,x,`read_write`),M(`invalidCount`,T,`read_write`),M(`duplicateCount`,E,`read_write`),M(`requiredCount`,a.requiredCount,`read_write`)],invocationCount:1,body:`${s?``:`seeds[seedsOffset] = 0xffffffffu;
  seeds[seedsOffset + 1u] = 0xffffffffu;
  seeds[seedsOffset + 2u] = 0xffffffffu;
  seeds[seedsOffset + 3u] = 0u;`}
  invalidCount[invalidCountOffset] = 0u;
  duplicateCount[duplicateCountOffset] = 0u;
  requiredCount[requiredCountOffset] = 0u;`})];if(s){let e=i.groups;P.push(d(t,{id:`${n}-initialize-groups`,operation:N,variant:`initialize-groups`,bindings:[M(`seeds`,x,`read_write`),M(`groupInvalid`,C,`read_write`),M(`triangleCounts`,e.triangleCounts,`read_write`),M(`converged`,e.status.converged,`read_write`)],invocationCount:s,body:`seeds[seedsOffset + 4u * index] = 0xffffffffu;
  seeds[seedsOffset + 4u * index + 1u] = 0xffffffffu;
  seeds[seedsOffset + 4u * index + 2u] = 0xffffffffu;
  seeds[seedsOffset + 4u * index + 3u] = 0u;
  groupInvalid[groupInvalidOffset + index] = 0u;
  triangleCounts[triangleCountsOffset + index] = 0u;
  converged[convergedOffset + index] = 0u;`}))}o>0&&(P.push(...this._getSiteClassificationNodes(t,{invalidCount:T,duplicateCount:E,duplicateFlags:b,seeds:x,siteGroupKeys:S,groupInvalid:C})),P.push(d(t,{id:`${n}-initialize-triangles`,operation:N,variant:`initialize-triangles`,bindings:[M(`triangleVertices`,u,`read_write`),M(`triangleAdjacency`,p,`read_write`),M(`votes`,g,`read_write`),M(`state`,w,`read_write`),M(`invalidCount`,T)],invocationCount:c,declarations:`const POINT_COUNT: u32 = ${o}u;
const NONE: u32 = 0xffffffffu;
const GROUP_COUNT: u32 = ${s}u;`,body:`let base = 4u * index;
  let triangulate = ${s?`index < GROUP_COUNT`:`index == 0u && invalidCount[invalidCountOffset] == 0u`};
  triangleVertices[triangleVerticesOffset + base] = select(NONE, POINT_COUNT, triangulate);
  triangleVertices[triangleVerticesOffset + base + 1u] = select(NONE, POINT_COUNT + 1u, triangulate);
  triangleVertices[triangleVerticesOffset + base + 2u] = select(NONE, POINT_COUNT + 2u, triangulate);
  triangleVertices[triangleVerticesOffset + base + 3u] = 0u;
  for (var word = 0u; word < 3u; word++) { triangleAdjacency[triangleAdjacencyOffset + base + word] = NONE; }
  triangleAdjacency[triangleAdjacencyOffset + base + 3u] = 0u;
  votes[votesOffset + index] = NONE;
  if (triangulate && index == 0u) {
    state[stateOffset] = ${s?`GROUP_COUNT`:`1u`};
    // Force one flip evaluation even when every site is a duplicate.
    state[stateOffset + 4u] = 1u;
  }`}),d(t,{id:`${n}-initialize-sites`,operation:N,variant:`initialize-sites`,bindings:[M(`duplicateFlags`,b),M(`invalidCount`,T),M(`pointLocations`,v,`read_write`),M(`state`,w,`read_write`,`atomic<u32>`),...s?[M(`siteGroupKeys`,S),M(`groupInvalid`,C)]:[]],invocationCount:o,declarations:`const NONE: u32 = 0xffffffffu;
const GROUP_COUNT: u32 = ${s}u;`,body:s?`let group = siteGroupKeys[siteGroupKeysOffset + index];
  let located = invalidCount[invalidCountOffset] == 0u && group < GROUP_COUNT &&
    groupInvalid[groupInvalidOffset + min(group, GROUP_COUNT - 1u)] == 0u &&
    duplicateFlags[duplicateFlagsOffset + index] == 0u;
  pointLocations[pointLocationsOffset + index] = select(NONE, (group << 2u) | 3u, located);
  if (located) { atomicAdd(&state[stateOffset + 2u], 1u); }`:`let located = invalidCount[invalidCountOffset] == 0u && duplicateFlags[duplicateFlagsOffset + index] == 0u;
  pointLocations[pointLocationsOffset + index] = select(NONE, 3u, located);
  if (located) { atomicAdd(&state[stateOffset + 2u], 1u); }`})),P.push(...this._getStepNodes(t,{pointCount:o,groupCount:s,siteGroupKeys:S,scratchTriangleCapacity:c,positionsBinding:j,binding:M,triangleVertices:u,triangleAdjacency:p,replacement:m,children:h,votes:g,pointLocations:v,seeds:x,state:w,orientationDeclarations:k,flipDeclarations:A,sharedDeclarations:O}))),P.push(...this._getOutputNodes(t,{pointCount:o,groupCount:s,siteGroupKeys:S,groupInvalid:C,scratchTriangleCapacity:c,triangleVertices:u,state:w,invalidCount:T}));for(let e of[`candidateOverflow`,`uncertainCount`]){let i=r.output.status[e];i&&P.push(f(t,{id:`${n}-publish-${e}`,operation:N,view:i,type:`u32`,value:`0u`,componentCount:1}))}return P}_getSiteClassificationNodes(t,n){let{id:r,props:i}=this,a=i.positions.length;if(i.groups?.count??0)return this._getGroupSiteClassificationNodes(t,n);let o=e(t,`${r}-site-rows`,`uint32`,a),s=e(t,`${r}-site-x-keys`,`uint32`,a),c=e(t,`${r}-site-y-keys`,`uint32`,a),l=e(t,`${r}-exponent-range`,`uint32`,2),u=h(t,{id:`${r}-site-sort`,operation:N,indices:o,keys:[{view:s},{view:c}]});return[d(t,{id:`${r}-classify-sites`,operation:N,variant:`parallel-site-validation`,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`siteRows`,view:o,type:`u32`,access:`read_write`},{name:`siteXKeys`,view:s,type:`u32`,access:`read_write`},{name:`siteYKeys`,view:c,type:`u32`,access:`read_write`},{name:`invalidCount`,view:n.invalidCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:a,declarations:`${B}
${v}
// Float equality, not bit equality, decides duplicates: -0 and +0 share one key.
fn coordinateKey(value: f32) -> u32 {
  return select(bitcast<u32>(value), 0u, value == 0.0);
}`,body:`let base = positionsOffset + 2u * index;
  let point = vec2<f32>(positions[base], positions[base + 1u]);
  let valid = isFiniteBits(point.x) && isFiniteBits(point.y);
  if (!valid) { atomicAdd(&invalidCount[invalidCountOffset], 1u); }
  siteRows[siteRowsOffset + index] = index;
  // Non-finite rows take a NaN bit pattern that no finite key equals, so they never pair.
  siteXKeys[siteXKeysOffset + index] = select(INVALID_SITE_KEY, coordinateKey(point.x), valid);
  siteYKeys[siteYKeysOffset + index] = select(INVALID_SITE_KEY, coordinateKey(point.y), valid);`}),d(t,{id:`${r}-exponent-range-initialize`,operation:N,variant:`exponent-range-initialize`,bindings:[{name:`range`,view:l,type:`u32`,access:`read_write`}],invocationCount:1,body:`range[rangeOffset] = 0xffffffffu; range[rangeOffset + 1u] = 0u;`}),d(t,{id:`${r}-exponent-range`,operation:N,variant:`exponent-range`,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`range`,view:l,type:`atomic<u32>`,access:`read_write`}],invocationCount:a*2,body:`let magnitude = bitcast<u32>(positions[positionsOffset + index]) & 0x7fffffffu;
if (magnitude != 0u && magnitude < 0x7f800000u) {
  let biased = max(magnitude >> 23u, 1u);
  atomicMin(&range[rangeOffset], biased); atomicMax(&range[rangeOffset + 1u], biased);
}`}),d(t,{id:`${r}-exponent-span-check`,operation:N,variant:`exponent-span-check`,bindings:[{name:`range`,view:l,type:`u32`,access:`read`},{name:`invalidCount`,view:n.invalidCount,type:`u32`,access:`read_write`}],invocationCount:1,body:`let minimum = range[rangeOffset]; let maximum = range[rangeOffset + 1u];
if (minimum != 0xffffffffu && maximum - minimum > ${z}u) { invalidCount[invalidCountOffset] += 1u; }`}),...u.nodes,d(t,{id:`${r}-flag-duplicate-sites`,operation:N,variant:`sorted-duplicate-sites`,bindings:[{name:`sortedRows`,view:u.sortedIndices,type:`u32`,access:`read`},{name:`sortedXKeys`,view:u.sortedPrimaryKeys,type:`u32`,access:`read`},{name:`siteYKeys`,view:c,type:`u32`,access:`read`},{name:`duplicateFlags`,view:n.duplicateFlags,type:`u32`,access:`read_write`},{name:`seeds`,view:n.seeds,type:`atomic<u32>`,access:`read_write`},{name:`duplicateCount`,view:n.duplicateCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:a,declarations:B,body:`let row = sortedRows[sortedRowsOffset + index];
  let xKey = sortedXKeys[sortedXKeysOffset + index];
  var duplicate = false;
  if (index > 0u && xKey != INVALID_SITE_KEY) {
    let previousRow = sortedRows[sortedRowsOffset + index - 1u];
    duplicate = sortedXKeys[sortedXKeysOffset + index - 1u] == xKey &&
      siteYKeys[siteYKeysOffset + previousRow] == siteYKeys[siteYKeysOffset + row];
  }
  duplicateFlags[duplicateFlagsOffset + row] = select(0u, 1u, duplicate);
  if (duplicate) { atomicAdd(&duplicateCount[duplicateCountOffset], 1u); }
  if (index == 0u) { atomicStore(&seeds[seedsOffset], row); }
  if (!duplicate && xKey != INVALID_SITE_KEY) { atomicMax(&seeds[seedsOffset + 3u], index); }`}),d(t,{id:`${r}-select-seed-edge`,operation:N,variant:`select-seed-edge`,bindings:[{name:`sortedRows`,view:u.sortedIndices,type:`u32`,access:`read`},{name:`seeds`,view:n.seeds,type:`u32`,access:`read_write`}],invocationCount:1,body:`seeds[seedsOffset + 1u] = sortedRows[sortedRowsOffset + seeds[seedsOffset + 3u]];`}),d(t,{id:`${r}-select-seed-triangle`,operation:N,variant:`select-seed-triangle`,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`seeds`,view:n.seeds,type:`atomic<u32>`,access:`read_write`},{name:`invalidCount`,view:n.invalidCount,type:`u32`,access:`read`}],invocationCount:a,declarations:`${K}
${_}`,body:`if (invalidCount[invalidCountOffset] != 0u) { return; }
  let first = atomicLoad(&seeds[seedsOffset]);
  let second = atomicLoad(&seeds[seedsOffset + 1u]);
  if (orientSign(pointAt(first), pointAt(second), pointAt(index)) != 0) {
    atomicMin(&seeds[seedsOffset + 2u], index);
  }`})]}_getGroupSiteClassificationNodes(t,n){let{id:i,props:a}=this,o=a.positions.length,{ids:s,count:c}=a.groups,l=e(t,`${i}-site-rows`,`uint32`,o),u=e(t,`${i}-site-x-keys`,`uint32`,o),f=e(t,`${i}-site-y-keys`,`uint32`,o),p=e(t,`${i}-exponent-range`,`uint32`,2*c),m=r(32-Math.clz32(c),1,32),g=h(t,{id:`${i}-site-sort`,operation:N,indices:l,keys:[{view:n.siteGroupKeys,keyBits:m},{view:u},{view:f}]}),y=`const GROUP_COUNT: u32 = ${c}u;
const NONE: u32 = 0xffffffffu;`;return[d(t,{id:`${i}-classify-sites`,operation:N,variant:`parallel-group-site-validation`,bindings:[{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`groupIds`,view:s,type:`u32`,access:`read`},{name:`siteRows`,view:l,type:`u32`,access:`read_write`},{name:`siteXKeys`,view:u,type:`u32`,access:`read_write`},{name:`siteYKeys`,view:f,type:`u32`,access:`read_write`},{name:`siteGroupKeys`,view:n.siteGroupKeys,type:`u32`,access:`read_write`},{name:`groupInvalid`,view:n.groupInvalid,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:`${B}
${v}
${y}
// Float equality, not bit equality, decides duplicates: -0 and +0 share one key.
fn coordinateKey(value: f32) -> u32 {
  return select(bitcast<u32>(value), 0u, value == 0.0);
}`,body:`let base = positionsOffset + 2u * index;
  let point = vec2<f32>(positions[base], positions[base + 1u]);
  let group = groupIds[groupIdsOffset + index];
  let member = group < GROUP_COUNT;
  let valid = isFiniteBits(point.x) && isFiniteBits(point.y);
  if (member && !valid) { atomicOr(&groupInvalid[groupInvalidOffset + group], 1u); }
  siteRows[siteRowsOffset + index] = index;
  siteGroupKeys[siteGroupKeysOffset + index] = select(GROUP_COUNT, group, member && valid);
  siteXKeys[siteXKeysOffset + index] = select(INVALID_SITE_KEY, coordinateKey(point.x), valid);
  siteYKeys[siteYKeysOffset + index] = select(INVALID_SITE_KEY, coordinateKey(point.y), valid);`}),d(t,{id:`${i}-exponent-range-initialize`,operation:N,variant:`group-exponent-range-initialize`,bindings:[{name:`range`,view:p,type:`u32`,access:`read_write`}],invocationCount:c,body:`range[rangeOffset + 2u * index] = 0xffffffffu; range[rangeOffset + 2u * index + 1u] = 0u;`}),d(t,{id:`${i}-exponent-range`,operation:N,variant:`group-exponent-range`,bindings:[{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`siteGroupKeys`,view:n.siteGroupKeys,type:`u32`,access:`read`},{name:`range`,view:p,type:`atomic<u32>`,access:`read_write`}],invocationCount:o*2,declarations:y,body:`let group = siteGroupKeys[siteGroupKeysOffset + index / 2u];
if (group >= GROUP_COUNT) { return; }
let magnitude = bitcast<u32>(positions[positionsOffset + index]) & 0x7fffffffu;
if (magnitude != 0u && magnitude < 0x7f800000u) {
  let biased = max(magnitude >> 23u, 1u);
  atomicMin(&range[rangeOffset + 2u * group], biased); atomicMax(&range[rangeOffset + 2u * group + 1u], biased);
}`}),d(t,{id:`${i}-exponent-span-check`,operation:N,variant:`group-exponent-span-check`,bindings:[{name:`range`,view:p,type:`u32`,access:`read`},{name:`groupInvalid`,view:n.groupInvalid,type:`atomic<u32>`,access:`read_write`}],invocationCount:c,body:`let minimum = range[rangeOffset + 2u * index]; let maximum = range[rangeOffset + 2u * index + 1u];
if (minimum != 0xffffffffu && maximum - minimum > ${z}u) { atomicOr(&groupInvalid[groupInvalidOffset + index], 1u); }`}),...g.nodes,d(t,{id:`${i}-flag-duplicate-sites`,operation:N,variant:`sorted-group-duplicate-sites`,bindings:[{name:`sortedRows`,view:g.sortedIndices,type:`u32`,access:`read`},{name:`sortedGroupKeys`,view:g.sortedPrimaryKeys,type:`u32`,access:`read`},{name:`siteXKeys`,view:u,type:`u32`,access:`read`},{name:`siteYKeys`,view:f,type:`u32`,access:`read`},{name:`duplicateFlags`,view:n.duplicateFlags,type:`u32`,access:`read_write`},{name:`seeds`,view:n.seeds,type:`atomic<u32>`,access:`read_write`},{name:`duplicateCount`,view:n.duplicateCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:y,body:`let row = sortedRows[sortedRowsOffset + index];
  let group = sortedGroupKeys[sortedGroupKeysOffset + index];
  var duplicate = false;
  if (group < GROUP_COUNT) {
    let first = index == 0u || sortedGroupKeys[sortedGroupKeysOffset + index - 1u] != group;
    if (!first) {
      let previousRow = sortedRows[sortedRowsOffset + index - 1u];
      duplicate = siteXKeys[siteXKeysOffset + previousRow] == siteXKeys[siteXKeysOffset + row] &&
        siteYKeys[siteYKeysOffset + previousRow] == siteYKeys[siteYKeysOffset + row];
    }
    if (duplicate) { atomicAdd(&duplicateCount[duplicateCountOffset], 1u); }
    if (first) { atomicStore(&seeds[seedsOffset + 4u * group], row); }
    if (!duplicate) { atomicMax(&seeds[seedsOffset + 4u * group + 3u], index); }
  }
  duplicateFlags[duplicateFlagsOffset + row] = select(0u, 1u, duplicate);`}),d(t,{id:`${i}-select-seed-edge`,operation:N,variant:`select-group-seed-edge`,bindings:[{name:`sortedRows`,view:g.sortedIndices,type:`u32`,access:`read`},{name:`seeds`,view:n.seeds,type:`u32`,access:`read_write`}],invocationCount:c,declarations:y,body:`if (seeds[seedsOffset + 4u * index] == NONE) { return; }
  seeds[seedsOffset + 4u * index + 1u] = sortedRows[sortedRowsOffset + seeds[seedsOffset + 4u * index + 3u]];`}),d(t,{id:`${i}-select-seed-triangle`,operation:N,variant:`select-group-seed-triangle`,bindings:[{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`seeds`,view:n.seeds,type:`atomic<u32>`,access:`read_write`},{name:`siteGroupKeys`,view:n.siteGroupKeys,type:`u32`,access:`read`},{name:`groupInvalid`,view:n.groupInvalid,type:`u32`,access:`read`}],invocationCount:o,declarations:`${K}
${_}
${y}`,body:`let group = siteGroupKeys[siteGroupKeysOffset + index];
  if (group >= GROUP_COUNT || groupInvalid[groupInvalidOffset + group] != 0u) { return; }
  let first = atomicLoad(&seeds[seedsOffset + 4u * group]);
  let second = atomicLoad(&seeds[seedsOffset + 4u * group + 1u]);
  if (first == NONE || second == NONE) { return; }
  if (orientSign(pointAt(first), pointAt(second), pointAt(index)) != 0) {
    atomicMin(&seeds[seedsOffset + 4u * group + 2u], index);
  }`})]}_getStepNodes(e,t){let{id:n}=this,{pointCount:r,scratchTriangleCapacity:i,positionsBinding:a,binding:o,triangleVertices:s,triangleAdjacency:c,replacement:l,children:f,votes:p,pointLocations:m,seeds:h,state:g}=t,_=u(e,{id:`${n}-insertion-dispatch`,operation:N,shapes:[[r],[i]]}),v=u(e,{id:`${n}-flip-dispatch`,operation:N,shapes:[[i],[r]]}),y=(n,r,a)=>d(e,{id:`${n}-repair-adjacency`,operation:N,variant:r===0?`insertion-adjacency-repair`:`flip-adjacency-repair`,...a,bindings:[o(`triangleVertices`,s),o(`triangleAdjacency`,c,`read_write`),o(`replacement`,l),o(`votes`,p,`read_write`),o(`state`,g)],invocationCount:i,declarations:`${t.sharedDeclarations}
const PHASE_OFFSET: u32 = ${r}u;`,body:X}),b=(n,i,c)=>d(e,{id:`${n}-relocate`,operation:N,variant:i===0?`insertion-relocation`:`flip-relocation`,...c,bindings:[a,o(`pointLocations`,m,`read_write`),o(`triangleVertices`,s),o(`children`,f),o(`state`,g,`read_write`,`atomic<u32>`)],invocationCount:r,declarations:`${t.orientationDeclarations}
const PHASE_OFFSET: u32 = ${i}u;`,body:Z}),x=[],S=k(r,t.groupCount);for(let u=0;u<S;u++){let S=`${n}-step-${u}`,C=_.getGate(0),w=_.getGate(1),T=v.getGate(0),E=v.getGate(1);x.push(d(e,{id:`${S}-gate`,operation:N,variant:`step-gate`,bindings:[o(`state`,g,`read_write`),{..._.binding,name:`insertionDispatch`},{...v.binding,name:`flipDispatch`}],invocationCount:1,body:`state[stateOffset + 7u] = select(0u, 1u,
    state[stateOffset + 2u] > 0u || state[stateOffset + 4u] > 0u);
  let isActive = state[stateOffset + 1u] == 0u && state[stateOffset + 7u] != 0u;
  let isInserting = isActive && state[stateOffset + 2u] > 0u;
  state[stateOffset + 3u] = state[stateOffset + 3u] + 2u;
  if (isActive) {
    state[stateOffset + 4u] = 0u;
    state[stateOffset + 5u] = 0u;
    state[stateOffset + 6u] = state[stateOffset + 6u] + 1u;
  }
  if (isInserting) {
    ${W(_.armWGSL,`insertionDispatch`)}
  } else {
    ${W(_.disarmWGSL,`insertionDispatch`)}
  }
  if (isActive) {
    ${W(v.armWGSL,`flipDispatch`)}
  } else {
    ${W(v.disarmWGSL,`flipDispatch`)}
  }`}),d(e,{id:`${S}-insert-vote`,operation:N,variant:`insertion-vote`,...C,bindings:[o(`pointLocations`,m),o(`seeds`,h),o(`state`,g),o(`triangleAdjacency`,c),o(`votes`,p,`read_write`,`atomic<u32>`),...t.groupCount?[o(`siteGroupKeys`,t.siteGroupKeys)]:[]],invocationCount:r,declarations:`const NONE: u32 = 0xffffffffu;
const GROUP_COUNT: u32 = ${t.groupCount}u;
${H}`,body:`let seedStep = state[stateOffset + 6u];
  if (seedStep <= 3u) {
    ${t.groupCount?`let group = siteGroupKeys[siteGroupKeysOffset + index];
    if (group >= GROUP_COUNT || index != seeds[seedsOffset + 4u * group + seedStep - 1u]) { return; }`:`if (index != seeds[seedsOffset + seedStep - 1u]) { return; }`}
  }
  ${$}`}),d(e,{id:`${S}-insert-split`,operation:N,variant:`insertion-split`,...C,bindings:[o(`pointLocations`,m,`read_write`),o(`triangleVertices`,s,`read_write`),o(`triangleAdjacency`,c,`read_write`),o(`replacement`,l,`read_write`),o(`children`,f,`read_write`),o(`votes`,p),o(`state`,g,`read_write`,`atomic<u32>`)],invocationCount:r,declarations:`${t.sharedDeclarations}
${q}
${H}`,body:J}),y(`${S}-insertion`,0,w),b(`${S}-insertion`,0,C),d(e,{id:`${S}-flip-evaluate`,operation:N,variant:`flip-evaluation`,...T,bindings:[a,o(`triangleVertices`,s),o(`triangleAdjacency`,c),o(`votes`,p,`read_write`,`atomic<u32>`),o(`state`,g,`read_write`,`atomic<u32>`)],invocationCount:i,declarations:t.flipDeclarations,body:Q}),d(e,{id:`${S}-flip-apply`,operation:N,variant:`flip-application`,...T,bindings:[o(`triangleVertices`,s,`read_write`),o(`triangleAdjacency`,c,`read_write`),o(`replacement`,l,`read_write`),o(`children`,f,`read_write`),o(`votes`,p),o(`state`,g)],invocationCount:i,declarations:`${t.sharedDeclarations}
${q}
${U}`,body:Y}),y(`${S}-flip`,1,T),b(`${S}-flip`,1,E))}return x.push(...j(e,{...t,id:n},{TOPOLOGY_WRITE_WGSL:q,INSERTION_PRIORITY_WGSL:H,INSERTION_VOTE_BODY_WGSL:$,INSERTION_SPLIT_BODY_WGSL:J,REPAIR_ADJACENCY_BODY_WGSL:X,RELOCATE_BODY_WGSL:Z,FLIP_EVALUATE_BODY_WGSL:Q,FLIP_APPLY_BODY_WGSL:Y})),x}_getOutputNodes(t,n){let{id:i,props:a}=this,{output:o}=a,{status:s}=o,{pointCount:c,groupCount:l,scratchTriangleCapacity:u,triangleVertices:f,state:p,invalidCount:g}=n,_=e(t,`${i}-output-group-keys`,`uint32`,l?u:0),v=e(t,`${i}-output-rows`,`uint32`,u),y=e(t,`${i}-output-first-keys`,`uint32`,u),b=e(t,`${i}-output-second-keys`,`uint32`,u),x=h(t,{id:`${i}-output-sort`,operation:N,indices:v,keys:l?[{view:_,keyBits:r(32-Math.clz32(l),1,32)},{view:y},{view:b}]:[{view:y},{view:b}]}),S=`${G({pointCount:c,scratchTriangleCapacity:u})}
${oe}
const GROUP_COUNT: u32 = ${l}u;`,C=[d(t,{id:`${i}-finalize`,operation:N,variant:`finalize`,bindings:[{name:`state`,view:p,type:`u32`,access:`read_write`},{name:`invalidCount`,view:g,type:`u32`,access:`read_write`},...[`converged`,`iterationCount`,`iterationLimitReached`,`approximation`].flatMap(e=>s[e]?[{name:e,view:s[e],type:`u32`,access:`read_write`}]:[])],invocationCount:1,body:`let exhausted = state[stateOffset + 1u] == 0u &&
    (state[stateOffset + 2u] > 0u || state[stateOffset + 4u] > 0u);
  invalidCount[invalidCountOffset] += select(state[stateOffset + 1u], 1u, exhausted);
  ${s.converged?`converged[convergedOffset] = select(0u, 1u, invalidCount[invalidCountOffset] == 0u);`:``}
  ${s.iterationCount?`iterationCount[iterationCountOffset] = state[stateOffset + 6u];`:``}
  ${s.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, exhausted);`:``}
  ${s.approximation?`approximation[approximationOffset] = select(0u, 1u, exhausted);`:``}`}),...l?[d(t,{id:`${i}-classify-output`,operation:N,variant:`group-output-classification`,bindings:[{name:`triangleVertices`,view:f,type:`u32`,access:`read`},{name:`state`,view:p,type:`u32`,access:`read`},{name:`siteGroupKeys`,view:n.siteGroupKeys,type:`u32`,access:`read`},{name:`groupInvalid`,view:n.groupInvalid,type:`u32`,access:`read`},{name:`sortRows`,view:v,type:`u32`,access:`read_write`},{name:`firstKeys`,view:y,type:`u32`,access:`read_write`},{name:`secondKeys`,view:b,type:`u32`,access:`read_write`},{name:`triangleGroupKeys`,view:_,type:`u32`,access:`read_write`}],invocationCount:u,declarations:S,body:`sortRows[sortRowsOffset + index] = index;
  var accepted = state[stateOffset + 1u] == 0u &&
    index < min(state[stateOffset], SCRATCH_TRIANGLE_CAPACITY);
  var canonical = vec3<u32>(NONE, NONE, NONE);
  var group = GROUP_COUNT;
  if (accepted) {
    canonical = getCanonicalTriangle(index);
    accepted = canonical.x < POINT_COUNT && canonical.y < POINT_COUNT && canonical.z < POINT_COUNT;
  }
  if (accepted) {
    group = siteGroupKeys[siteGroupKeysOffset + canonical.x];
    accepted = group < GROUP_COUNT && groupInvalid[groupInvalidOffset + min(group, GROUP_COUNT - 1u)] == 0u;
  }
  triangleGroupKeys[triangleGroupKeysOffset + index] = select(GROUP_COUNT, group, accepted);
  firstKeys[firstKeysOffset + index] = select(NONE, canonical.x, accepted);
  secondKeys[secondKeysOffset + index] = select(NONE, canonical.y, accepted);`}),d(t,{id:`${i}-group-counts`,operation:N,variant:`group-triangle-counts`,bindings:[{name:`triangleGroupKeys`,view:_,type:`u32`,access:`read`},{name:`triangleCounts`,view:o.groups.triangleCounts,type:`atomic<u32>`,access:`read_write`},{name:`requiredCount`,view:s.requiredCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:u,declarations:`const GROUP_COUNT: u32 = ${l}u;`,body:`let group = triangleGroupKeys[triangleGroupKeysOffset + index];
  if (group < GROUP_COUNT) {
    atomicAdd(&triangleCounts[triangleCountsOffset + group], 1u);
    atomicAdd(&requiredCount[requiredCountOffset], 1u);
  }`})]:[d(t,{id:`${i}-classify-output`,operation:N,variant:`output-classification`,bindings:[{name:`triangleVertices`,view:f,type:`u32`,access:`read`},{name:`state`,view:p,type:`u32`,access:`read`},{name:`sortRows`,view:v,type:`u32`,access:`read_write`},{name:`firstKeys`,view:y,type:`u32`,access:`read_write`},{name:`secondKeys`,view:b,type:`u32`,access:`read_write`},{name:`requiredCount`,view:s.requiredCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:u,declarations:S,body:`sortRows[sortRowsOffset + index] = index;
  var accepted = state[stateOffset + 1u] == 0u &&
    index < min(state[stateOffset], SCRATCH_TRIANGLE_CAPACITY);
  var canonical = vec3<u32>(NONE, NONE, NONE);
  if (accepted) {
    canonical = getCanonicalTriangle(index);
    accepted = canonical.x < POINT_COUNT && canonical.y < POINT_COUNT && canonical.z < POINT_COUNT;
  }
  firstKeys[firstKeysOffset + index] = select(NONE, canonical.x, accepted);
  secondKeys[secondKeysOffset + index] = select(NONE, canonical.y, accepted);
  if (accepted) { atomicAdd(&requiredCount[requiredCountOffset], 1u); }`})],...x.nodes];if(o.triangles.length>0&&C.push(d(t,{id:`${i}-materialize`,operation:N,variant:`parallel-materialization`,bindings:[{name:`triangleVertices`,view:f,type:`u32`,access:`read`},{name:`sortedRows`,view:x.sortedIndices,type:`u32`,access:`read`},{name:`requiredCount`,view:s.requiredCount,type:`u32`,access:`read`},{name:`trianglesOut`,view:o.triangles,type:`u32`,access:`read_write`}],invocationCount:o.triangles.length,declarations:S,body:`if (index >= requiredCount[requiredCountOffset]) { return; }
  let canonical = getCanonicalTriangle(sortedRows[sortedRowsOffset + index]);
  let destinationBase = trianglesOutOffset + 3u * index;
  trianglesOut[destinationBase] = canonical.x;
  trianglesOut[destinationBase + 1u] = canonical.y;
  trianglesOut[destinationBase + 2u] = canonical.z;`})),l){let e=o.groups;e.triangleOffsets&&C.push(...new m({id:`${i}-group-scan`,input:e.triangleCounts,output:e.triangleOffsets,mode:`exclusive`}).getCommandNodes(t)),C.push(d(t,{id:`${i}-group-status`,operation:N,variant:`group-status`,bindings:[{name:`invalidCount`,view:g,type:`u32`,access:`read`},{name:`groupInvalid`,view:n.groupInvalid,type:`u32`,access:`read`},{name:`converged`,view:e.status.converged,type:`u32`,access:`read_write`}],invocationCount:l,body:`converged[convergedOffset + index] =
    select(0u, 1u, invalidCount[invalidCountOffset] == 0u && groupInvalid[groupInvalidOffset + index] == 0u);`}))}return C.push(d(t,{id:`${i}-publish-status`,operation:N,variant:`publish-status`,bindings:[{name:`requiredCountIn`,view:s.requiredCount,type:`u32`,access:`read`},{name:`countOut`,view:s.count,type:`u32`,access:`read_write`},{name:`overflowOut`,view:s.overflow,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const OUTPUT_CAPACITY: u32 = ${o.triangles.length}u;`,body:`let requiredCount = requiredCountIn[requiredCountInOffset];
  countOut[countOutOffset] = min(requiredCount, OUTPUT_CAPACITY);
  overflowOut[overflowOutOffset] = select(0u, 1u, requiredCount > OUTPUT_CAPACITY);`})),C}};function W(e,t){return e.split(`dispatch[dispatchOffset`).join(`${t}[${t}Offset`)}function G(e){return`
const POINT_COUNT: u32 = ${e.pointCount}u;
const SCRATCH_TRIANGLE_CAPACITY: u32 = ${e.scratchTriangleCapacity}u;
const NONE: u32 = 0xffffffffu;
// Adjacency references are 3 * triangle + edge; bit 31 marks a reference written fresh by the
// operation of the current phase.
const FRESH: u32 = 0x80000000u;
fn getVertex(triangle: u32, vertex: u32) -> u32 {
  return triangleVertices[triangleVerticesOffset + 4u * triangle + vertex];
}
fn getStamp(triangle: u32) -> u32 {
  return triangleVertices[triangleVerticesOffset + 4u * triangle + 3u];
}`}var K=`
// Real sites only: rows at or above POINT_COUNT are symbolic super vertices with no coordinates.
fn pointAt(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`,q=`
fn writeTriangle(triangle: u32, a: u32, b: u32, c: u32, phase: u32) {
  let base = triangleVerticesOffset + 4u * triangle;
  triangleVertices[base] = a;
  triangleVertices[base + 1u] = b;
  triangleVertices[base + 2u] = c;
  triangleVertices[base + 3u] = phase;
}
fn writeAdjacency(triangle: u32, edge0: u32, edge1: u32, edge2: u32) {
  let base = triangleAdjacencyOffset + 4u * triangle;
  triangleAdjacency[base] = edge0;
  triangleAdjacency[base + 1u] = edge1;
  triangleAdjacency[base + 2u] = edge2;
  triangleAdjacency[base + 3u] = 0u;
}
fn getAdjacency(triangle: u32, edge: u32) -> u32 {
  return triangleAdjacency[triangleAdjacencyOffset + 4u * triangle + edge % 3u];
}
// The new owner of old edge 'edge' of a consumed triangle, read by the adjacency repair.
fn writeReplacement(triangle: u32, edge: u32, reference: u32) {
  replacement[replacementOffset + 3u * triangle + edge % 3u] = reference;
}
// The triangles that now cover a consumed triangle, read by the relocation.
fn writeChildren(triangle: u32, first: u32, second: u32, third: u32) {
  let base = childrenOffset + 4u * triangle;
  children[base] = first;
  children[base + 1u] = second;
  children[base + 2u] = third;
}
fn getReference(triangle: u32, edge: u32) -> u32 {
  return 3u * triangle + edge;
}`,J=`let location = pointLocations[pointLocationsOffset + index];
  if (location == NONE) { return; }
  let triangle = location >> 2u;
  let code = location & 3u;
  let priority = getInsertionPriority(index);
  if (votes[votesOffset + triangle] != priority) { return; }
  var neighbor = NONE;
  var neighborEdge = 0u;
  if (code < 3u) {
    let reference = getAdjacency(triangle, code);
    neighbor = reference / 3u;
    neighborEdge = reference % 3u;
    if (votes[votesOffset + neighbor] != priority) { return; }
  }
  let first = atomicAdd(&state[stateOffset], 2u);
  if (first + 2u > SCRATCH_TRIANGLE_CAPACITY) {
    atomicStore(&state[stateOffset + 1u], 1u);
    return;
  }
  let second = first + 1u;
  let phase = atomicLoad(&state[stateOffset + 3u]);
  let site = index;
  if (code == 3u) {
    // (a, b, c) -> (a, b, q), (b, c, q), (c, a, q); edge 0 of each is old edge 0, 1, 2.
    let a = getVertex(triangle, 0u);
    let b = getVertex(triangle, 1u);
    let c = getVertex(triangle, 2u);
    let old0 = getAdjacency(triangle, 0u);
    let old1 = getAdjacency(triangle, 1u);
    let old2 = getAdjacency(triangle, 2u);
    writeTriangle(triangle, a, b, site, phase);
    writeTriangle(first, b, c, site, phase);
    writeTriangle(second, c, a, site, phase);
    writeAdjacency(triangle, old0, FRESH | getReference(first, 2u), FRESH | getReference(second, 1u));
    writeAdjacency(first, old1, FRESH | getReference(second, 2u), FRESH | getReference(triangle, 1u));
    writeAdjacency(second, old2, FRESH | getReference(triangle, 2u), FRESH | getReference(first, 1u));
    writeReplacement(triangle, 0u, getReference(triangle, 0u));
    writeReplacement(triangle, 1u, getReference(first, 0u));
    writeReplacement(triangle, 2u, getReference(second, 0u));
    writeChildren(triangle, triangle, first, second);
  } else {
    // Edge a -> b of (a, b, c), shared with (b, a, d): (a, q, c), (q, b, c), (b, q, d), (q, a, d).
    let a = getVertex(triangle, code);
    let b = getVertex(triangle, (code + 1u) % 3u);
    let c = getVertex(triangle, (code + 2u) % 3u);
    let d = getVertex(neighbor, (neighborEdge + 2u) % 3u);
    let nextOld = getAdjacency(triangle, code + 1u);
    let previousOld = getAdjacency(triangle, code + 2u);
    let neighborNextOld = getAdjacency(neighbor, neighborEdge + 1u);
    let neighborPreviousOld = getAdjacency(neighbor, neighborEdge + 2u);
    writeTriangle(triangle, a, site, c, phase);
    writeTriangle(first, site, b, c, phase);
    writeTriangle(neighbor, b, site, d, phase);
    writeTriangle(second, site, a, d, phase);
    writeAdjacency(triangle, FRESH | getReference(second, 0u), FRESH | getReference(first, 2u), previousOld);
    writeAdjacency(first, FRESH | getReference(neighbor, 0u), nextOld, FRESH | getReference(triangle, 1u));
    writeAdjacency(neighbor, FRESH | getReference(first, 0u), FRESH | getReference(second, 2u), neighborPreviousOld);
    writeAdjacency(second, FRESH | getReference(triangle, 0u), neighborNextOld, FRESH | getReference(neighbor, 1u));
    writeReplacement(triangle, code + 1u, getReference(first, 1u));
    writeReplacement(triangle, code + 2u, getReference(triangle, 2u));
    writeReplacement(neighbor, neighborEdge + 1u, getReference(second, 1u));
    writeReplacement(neighbor, neighborEdge + 2u, getReference(neighbor, 2u));
    writeChildren(triangle, triangle, first, NONE);
    writeChildren(neighbor, neighbor, second, NONE);
  }
  pointLocations[pointLocationsOffset + index] = NONE;
  atomicSub(&state[stateOffset + 2u], 1u);
  atomicAdd(&state[stateOffset + 5u], 1u);`,Y=`if (index >= min(state[stateOffset], SCRATCH_TRIANGLE_CAPACITY)) { return; }
  // The vote is the priority of one owned edge of this triangle, or of a neighbor's edge (then no
  // owned edge matches and this thread returns before reading anything else).
  let key = votes[votesOffset + index];
  var edge = 3u;
  for (var candidate = 0u; candidate < 3u; candidate++) {
    if (getFlipPriority(3u * index + candidate) == key) { edge = candidate; }
  }
  if (edge == 3u) { return; }
  let reference = getAdjacency(index, edge);
  let neighbor = reference / 3u;
  let neighborEdge = reference % 3u;
  if (votes[votesOffset + neighbor] != key) { return; }
  let phase = state[stateOffset + 3u] + 1u;
  let a = getVertex(index, edge);
  let b = getVertex(index, (edge + 1u) % 3u);
  let c = getVertex(index, (edge + 2u) % 3u);
  let d = getVertex(neighbor, (neighborEdge + 2u) % 3u);
  let nextOld = getAdjacency(index, edge + 1u);
  let previousOld = getAdjacency(index, edge + 2u);
  let neighborNextOld = getAdjacency(neighbor, neighborEdge + 1u);
  let neighborPreviousOld = getAdjacency(neighbor, neighborEdge + 2u);
  writeTriangle(index, c, a, d, phase);
  writeTriangle(neighbor, d, b, c, phase);
  writeAdjacency(index, previousOld, neighborNextOld, FRESH | getReference(neighbor, 2u));
  writeAdjacency(neighbor, neighborPreviousOld, nextOld, FRESH | getReference(index, 2u));
  writeReplacement(index, edge + 2u, getReference(index, 0u));
  writeReplacement(neighbor, neighborEdge + 1u, getReference(index, 1u));
  writeReplacement(neighbor, neighborEdge + 2u, getReference(neighbor, 0u));
  writeReplacement(index, edge + 1u, getReference(neighbor, 1u));
  writeChildren(index, index, neighbor, NONE);
  writeChildren(neighbor, index, neighbor, NONE);`,oe=`
fn getCanonicalTriangle(triangle: u32) -> vec3<u32> {
  let a = getVertex(triangle, 0u);
  let b = getVertex(triangle, 1u);
  let c = getVertex(triangle, 2u);
  if (b < a && b < c) { return vec3<u32>(b, c, a); }
  if (c < a && c < b) { return vec3<u32>(c, a, b); }
  return vec3<u32>(a, b, c);
}`,X=`if (index >= min(state[stateOffset], SCRATCH_TRIANGLE_CAPACITY)) { return; }
  let phase = state[stateOffset + 3u] + PHASE_OFFSET;
  votes[votesOffset + index] = NONE;
  for (var edge = 0u; edge < 3u; edge++) {
    let reference = triangleAdjacency[triangleAdjacencyOffset + 4u * index + edge];
    if (reference == NONE) { continue; }
    var resolved = reference;
    if ((reference & FRESH) != 0u) {
      resolved = reference & ~FRESH;
    } else if (getStamp(reference / 3u) == phase) {
      resolved = replacement[replacementOffset + reference];
    }
    triangleAdjacency[triangleAdjacencyOffset + 4u * index + edge] = resolved;
  }`,Z=`let location = pointLocations[pointLocationsOffset + index];
  if (location == NONE) { return; }
  let triangle = location >> 2u;
  let phase = atomicLoad(&state[stateOffset + 3u]) + PHASE_OFFSET;
  if (getStamp(triangle) != phase) { return; }
  var found = NONE;
  var foundCode = 3u;
  for (var slot = 0u; slot < 3u; slot++) {
    let candidate = children[childrenOffset + 4u * triangle + slot];
    if (candidate == NONE || found != NONE) { continue; }
    var outside = false;
    var zeroEdge = 3u;
    for (var edge = 0u; edge < 3u; edge++) {
      let side = orientSymbolic(getVertex(candidate, edge), getVertex(candidate, (edge + 1u) % 3u), index);
      if (side < 0) { outside = true; }
      if (side == 0) { zeroEdge = edge; }
    }
    if (!outside) {
      found = candidate;
      foundCode = zeroEdge;
    }
  }
  if (found == NONE) {
    atomicStore(&state[stateOffset + 1u], 1u);
    return;
  }
  pointLocations[pointLocationsOffset + index] = (found << 2u) | foundCode;`,Q=`if (index >= min(atomicLoad(&state[stateOffset]), SCRATCH_TRIANGLE_CAPACITY)) { return; }
  for (var edge = 0u; edge < 3u; edge++) {
    let reference = triangleAdjacency[triangleAdjacencyOffset + 4u * index + edge];
    if (reference == NONE || reference / 3u <= index) { continue; }
    let neighbor = reference / 3u;
    let a = getVertex(index, edge);
    let b = getVertex(index, (edge + 1u) % 3u);
    let c = getVertex(index, (edge + 2u) % 3u);
    let d = getVertex(neighbor, (reference % 3u + 2u) % 3u);
    if (isFlipRequired(a, b, c, d)) {
      let key = getFlipPriority(3u * index + edge);
      atomicMin(&votes[votesOffset + index], key);
      atomicMin(&votes[votesOffset + neighbor], key);
      atomicAdd(&state[stateOffset + 4u], 1u);
    }
  }`,$=`let location = pointLocations[pointLocationsOffset + index];
  if (location == NONE) { return; }
  let triangle = location >> 2u;
  let code = location & 3u;
  let priority = getInsertionPriority(index);
  atomicMin(&votes[votesOffset + triangle], priority);
  if (code < 3u) {
    let reference = triangleAdjacency[triangleAdjacencyOffset + 4u * triangle + code];
    atomicMin(&votes[votesOffset + reference / 3u], priority);
  }`;export{w as a,D as c,M as i,ae as n,k as o,ne as r,E as s,V as t};