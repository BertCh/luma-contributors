import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,M as c,N as l,_ as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./spatial-output-validation-j0DABPkV.js";import{t as g}from"./gpu-reduction-3lRYdrui.js";import{n as _}from"./point-neighbor-grid-index-VRPoS6gn.js";import{p as v,r as y}from"./wgsl-common-BKrfDSni.js";import{d as b,o as x,s as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as w}from"./uint64-wgsl-j3I60ZlC.js";import{n as T}from"./define-run-CmSjKmXo.js";import{a as E}from"./pointer-overlay-BrluZLp7.js";import{uf as D}from"./entry-preview-BpX85BBF.js";import{u as O}from"./shape-segments-C12eHnty.js";var ee=`
const DISPLACEMENT_SIGN_BIT: u32 = 0x80000000u;
const DISPLACEMENT_MAGNITUDE_BITS: u32 = 0x7fffffffu;

fn equalDisplacementCoordinateBits(first: u32, second: u32) -> bool {
  return first == second || ((first | second) & DISPLACEMENT_MAGNITUDE_BITS) == 0u;
}

fn equalDisplacementPositions(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first);
  let secondBits = bitcast<vec2u>(second);
  return equalDisplacementCoordinateBits(firstBits.x, secondBits.x)
    && equalDisplacementCoordinateBits(firstBits.y, secondBits.y);
}
`,te=`
${w}
${ee}
const DISPLACEMENT_DISTANCE_DIGITS: u32 = 26u;

fn addDisplacementProduct(
  digits: ptr<function, array<i32, DISPLACEMENT_DISTANCE_DIGITS>>,
  firstBits: u32,
  secondBits: u32,
  sign: i32,
  doublingShift: u32
) {
  let firstExponent = (firstBits & DISPLACEMENT_MAGNITUDE_BITS) >> 23u;
  let secondExponent = (secondBits & DISPLACEMENT_MAGNITUDE_BITS) >> 23u;
  let firstSignificand = (firstBits & 0x7fffffu) | select(0u, 0x800000u, firstExponent != 0u);
  let secondSignificand = (secondBits & 0x7fffffu) | select(0u, 0x800000u, secondExponent != 0u);
  if (firstSignificand == 0u || secondSignificand == 0u) { return; }

  // Each operand is its significand times 2^(max(1, biasedExponent) - 150).
  let shift = max(1u, firstExponent) + max(1u, secondExponent) - 2u + doublingShift;
  let digit = shift / 16u;
  let product = shiftLeftUint64(multiplyUint32Wide(firstSignificand, secondSignificand), shift % 16u);
  let productSign = select(sign, -sign, ((firstBits ^ secondBits) & DISPLACEMENT_SIGN_BIT) != 0u);
  // Defer carry until all terms are added. Even 12 full terms fit in i32 in each digit.
  (*digits)[digit] += productSign * i32(product.y & 0xffffu);
  (*digits)[digit + 1u] += productSign * i32(product.y >> 16u);
  (*digits)[digit + 2u] += productSign * i32(product.x & 0xffffu);
  (*digits)[digit + 3u] += productSign * i32(product.x >> 16u);
}

fn addDisplacementAxisSquare(
  digits: ptr<function, array<i32, DISPLACEMENT_DISTANCE_DIGITS>>,
  first: f32,
  second: f32,
  sign: i32
) {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  if (equalDisplacementCoordinateBits(firstBits, secondBits)) { return; }
  // (first - second)^2 = first^2 + second^2 - 2 * first * second.
  addDisplacementProduct(digits, firstBits, firstBits, sign, 0u);
  addDisplacementProduct(digits, secondBits, secondBits, sign, 0u);
  addDisplacementProduct(digits, firstBits, secondBits, -sign, 1u);
}

fn addDisplacementDistanceSquare(
  digits: ptr<function, array<i32, DISPLACEMENT_DISTANCE_DIGITS>>,
  first: vec2f,
  second: vec2f,
  sign: i32
) {
  addDisplacementAxisSquare(digits, first.x, second.x, sign);
  addDisplacementAxisSquare(digits, first.y, second.y, sign);
}

fn compareDisplacementDistances(
  first: vec2f,
  second: vec2f,
  referenceFirst: vec2f,
  referenceSecond: vec2f
) -> i32 {
  let delta = first - second;
  let referenceDelta = referenceFirst - referenceSecond;
  let squared = dot(delta, delta);
  let referenceSquared = dot(referenceDelta, referenceDelta);
  let difference = squared - referenceSquared;
  // Cover the rounding in two subtractions, squared components, addition and the final
  // difference, plus any flushed subnormal intermediates.
  let bound = max(squared, referenceSquared) * 3.814697265625e-6 + 1e-35;
  if (abs(difference) > bound) { return select(-1i, 1i, difference > 0.0); }

  var digits: array<i32, DISPLACEMENT_DISTANCE_DIGITS>;
  addDisplacementDistanceSquare(&digits, first, second, 1i);
  addDisplacementDistanceSquare(&digits, referenceFirst, referenceSecond, -1i);
  var carry = 0i;
  var nonzero = 0u;
  for (var digit = 0u; digit < DISPLACEMENT_DISTANCE_DIGITS; digit++) {
    let value = digits[digit] + carry;
    nonzero |= bitcast<u32>(value) & 0xffffu;
    carry = value >> 16u;
  }
  if (carry < 0i) { return -1i; }
  return select(0i, 1i, carry > 0i || nonzero != 0u);
}

fn compareDisplacementToRadius(first: vec2f, second: vec2f, radius: f32) -> i32 {
  return compareDisplacementDistances(first, second, vec2f(radius, 0.0), vec2f(0.0));
}
`,ne=`
fn getDisplacementSeparationShortfall(
  first: vec2f,
  second: vec2f,
  separation: f32,
  approximateDistance: f32
) -> f32 {
  let approximateShortfall = separation - approximateDistance;
  if (approximateShortfall > separation * 3.814697265625e-6) { return approximateShortfall; }

  // The exact conflict flag guarantees a positive difference. Subtract the squares before
  // converting to float, then divide by separation + distance to recover the shortfall.
  var digits: array<i32, DISPLACEMENT_DISTANCE_DIGITS>;
  let separationBits = bitcast<u32>(separation);
  addDisplacementProduct(&digits, separationBits, separationBits, 1i, 0u);
  addDisplacementDistanceSquare(&digits, first, second, -1i);
  // Scale both terms by the same power of two. The extra digit of range keeps ldexp
  // from flushing the leading word of a normal-sized shortfall.
  let separationExponent = i32(separationBits >> 23u) - 127i;
  let scaleExponent = 16i - separationExponent;
  var carry = 0i;
  var scaledDifference = 0.0;
  for (var digit = 0u; digit < DISPLACEMENT_DISTANCE_DIGITS; digit++) {
    let value = digits[digit] + carry;
    let word = bitcast<u32>(value) & 0xffffu;
    if (word != 0u) {
      scaledDifference += ldexp(f32(word), i32(digit) * 16i - 298i + scaleExponent);
    }
    carry = value >> 16u;
  }
  return scaledDifference / ldexp(separation + approximateDistance, scaleExponent);
}
`,k=2**-20,A=2**30,j=2**-10,M=1024;function N(t){let n=`feature-displacement`,{minimumSeparation:r,maximumDisplacement:i,anchorWeight:a=1/16,movementTolerance:o=2**-16,separationPaddingRatio:s=1/16}=t;return m(n,`minimumSeparation`,r,k,A),m(n,`maximumDisplacement`,i,0,A),e(n,i===0||i>=k,`maximumDisplacement must be zero or in [${k}, ${A}]`),m(n,`anchorWeight`,a,j,M),m(n,`movementTolerance`,o,k,A),m(n,`separationPaddingRatio`,s,0,1),new Float32Array([r,i,a,o,s])}var P=2**18,F=`
${v}
struct Settings {
  separation: f32,
  cap: f32,
  anchorWeight: f32,
  movementTolerance: f32,
  paddingRatio: f32,
}

fn loadSettings() -> Settings {
  return Settings(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u],
    parameters[parametersOffset + 4u]);
}

fn inRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

fn validSettings(settings: Settings) -> bool {
  let minimumDistance = ${C(k)};
  let maximumDistance = ${C(A)};
  return inRange(settings.separation, minimumDistance, maximumDistance)
    && (settings.cap == 0.0 || inRange(settings.cap, minimumDistance, maximumDistance))
    && inRange(settings.anchorWeight, ${C(j)},
      ${C(M)})
    && inRange(settings.movementTolerance, minimumDistance, maximumDistance)
    && inRange(settings.paddingRatio, 0.0, ${C(1)});
}
`,I=`
fn loadPosition(row: u32) -> vec2f {
  let start = positionsOffset + row * 2u;
  return vec2f(positions[start], positions[start + 1u]);
}
`,re=`
const DISPLACEMENT_CONFLICT_BIT: u32 = 0x80000000u;

fn getDisplacementCandidateRow(entry: u32) -> u32 {
  return entry & ~DISPLACEMENT_CONFLICT_BIT;
}
`,ie=`
const DISPLACEMENT_MIN_NORMAL: f32 = ${C(2**-126)};
const DISPLACEMENT_TINY_SCALE: f32 = ${C(2**64)};

fn isAxisAlignedDisplacement(delta: vec2f) -> bool {
  return any((bitcast<vec2u>(delta) & vec2u(DISPLACEMENT_MAGNITUDE_BITS)) == vec2u(0u));
}

fn scaleTinyDisplacementCoordinate(value: f32, bits: u32) -> f32 {
  let magnitude = bits & DISPLACEMENT_MAGNITUDE_BITS;
  if (magnitude >= 0x00800000u) { return value * DISPLACEMENT_TINY_SCALE; }
  // Decode denormals as integers so a backend cannot flush them before scaling.
  let scaled = f32(magnitude) * ${C(2**-85)};
  return select(scaled, -scaled, (bits & DISPLACEMENT_SIGN_BIT) != 0u);
}

fn scaleTinyDisplacementDifference(first: f32, second: f32) -> f32 {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  if (equalDisplacementCoordinateBits(firstBits, secondBits)) { return 0.0; }
  return scaleTinyDisplacementCoordinate(first, firstBits)
    - scaleTinyDisplacementCoordinate(second, secondBits);
}

// xy is the direction; z is the approximate distance used in the least-squares target.
fn getDisplacementDirection(first: vec2f, second: vec2f, coincident: vec2f) -> vec3f {
  if (equalDisplacementPositions(first, second)) { return vec3f(coincident, 0.0); }
  var delta = first - second;
  var largest = max(abs(delta.x), abs(delta.y));
  var distanceScale = 1.0;
  if (largest < DISPLACEMENT_MIN_NORMAL) {
    // An unequal axis here can only have tiny or closely spaced tiny endpoints.
    delta = vec2f(scaleTinyDisplacementDifference(first.x, second.x),
      scaleTinyDisplacementDifference(first.y, second.y));
    largest = max(abs(delta.x), abs(delta.y));
    distanceScale = 1.0 / DISPLACEMENT_TINY_SCALE;
  }
  if (isAxisAlignedDisplacement(delta)) {
    return vec3f(sign(delta), largest * distanceScale);
  }
  let scaled = delta / largest;
  let scaledLength = length(scaled);
  return vec3f(scaled / scaledLength, largest * scaledLength * distanceScale);
}
`,ae=`
fn getCellKey(position: vec2f, settings: Settings) -> u32 {
  if (!validSettings(settings) || !isFiniteValue(position.x) || !isFiniteValue(position.y)) {
    return CELL_COUNT;
  }
  // Any potential output conflict has original distance at most separation + 2 * cap.
  // Double that radius for bucket width to leave a precision margin at cell boundaries.
  let width = 2.0 * (settings.separation + 2.0 * settings.cap);
  let scaled = position / width;
  if (any(abs(scaled) > vec2f(${C(P)}))) {
    return CELL_COUNT;
  }
  let cell = vec2i(floor(scaled));
  let side = vec2i(i32(GRID_SIDE));
  let wrapped = vec2u((cell % side + side) % side);
  return wrapped.x + GRID_SIDE * wrapped.y;
}
`,oe=`
keys[keysOffset + index] = getCellKey(loadPosition(index), loadSettings());
sourceRows[sourceRowsOffset + index] = index;
let element = index * 2u;
firstState[firstStateOffset + element] = 0.0;
firstState[firstStateOffset + element + 1u] = 0.0;
secondState[secondStateOffset + element] = 0.0;
secondState[secondStateOffset + element + 1u] = 0.0;
if (index == 0u) {
  executedIterations[executedIterationsOffset] = 0u;
  approximation[approximationOffset] = 1u;
}
`,se=`
let key = keys[keysOffset + index];
let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
candidates[base] = 0u;
overflowRows[overflowRowsOffset + index] = 0u;
activeRows[activeRowsOffset + index] = 0u;
if (key == CELL_COUNT) { return; }
let origin = loadPosition(index);
let separation = loadSettings().separation;
var stored = 0u;
var occupants = 0u;
var hasConflict = 0u;
for (var bucket = 0u; bucket < 9u; bucket++) {
  let column = (key % GRID_SIDE + GRID_SIDE + bucket % 3u - 1u) % GRID_SIDE;
  let row = (key / GRID_SIDE + GRID_SIDE + bucket / 3u - 1u) % GRID_SIDE;
  let cell = column + row * GRID_SIDE;
  let start = cellOffsets[cellOffsetsOffset + cell];
  let end = cellOffsets[cellOffsetsOffset + cell + 1u];
  occupants += end - start;
  // Only the stored prefix is read, even when this bucket contains most of the dataset.
  for (var slot = 0u; slot < CANDIDATE_CAPACITY + 1u; slot++) {
    if (start + slot >= end || stored == CANDIDATE_CAPACITY) { break; }
    let other = sortedRows[sortedRowsOffset + start + slot];
    if (other == index) { continue; }
    stored++;
    let conflict = compareDisplacementToRadius(origin, loadPosition(other), separation) < 0i;
    candidates[base + stored] = other | select(0u, DISPLACEMENT_CONFLICT_BIT, conflict);
    if (conflict) { hasConflict = 1u; }
  }
}
candidates[base] = stored;
overflowRows[overflowRowsOffset + index] = select(0u, 1u, occupants > CANDIDATE_CAPACITY + 1u);
activeRows[activeRowsOffset + index] = hasConflict;
`,ce=`
if (index < INVOCATION_COUNT) {
  let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
  let origin = loadPosition(index);
  let settings = loadSettings();
  let current = loadDisplacement(index);
  var gradient = settings.anchorWeight * current;
  var degree = 0u;
  for (var slot = 1u; slot <= min(CANDIDATE_CAPACITY, candidates[base]); slot++) {
    let entry = candidates[base + slot];
    if ((entry & DISPLACEMENT_CONFLICT_BIT) == 0u) { continue; }
    let other = getDisplacementCandidateRow(entry);
    let neighbor = loadPosition(other);
    // Coincident rows use the same axis with opposite signs at opposite ends of the pair.
    let coincident = vec2f(select(1.0, -1.0, index < other), 0.0);
    let direction = getDisplacementDirection(origin, neighbor, coincident);
    let normal = direction.xy;
    let shortfall = getDisplacementSeparationShortfall(origin, neighbor, settings.separation, direction.z);
    let targetGap = shortfall + settings.separation * settings.paddingRatio;
    let residual = dot(normal, current - loadDisplacement(other)) - targetGap;
    gradient += residual * normal;
    degree++;
  }
  // Each pair Hessian is bounded by twice its two endpoint blocks. This diagonal majorizer
  // damps the simultaneous updates, including rows with high degree or nonorthogonal normals.
  var next = current - gradient / (settings.anchorWeight + 2.0 * f32(degree));
  if (isAxisAlignedDisplacement(next)) {
    // A one-axis projection reaches the represented cap without a round trip through a norm.
    next = clamp(next, vec2f(-settings.cap), vec2f(settings.cap));
  } else {
    let movement = length(next);
    if (movement > settings.cap) { next *= settings.cap / movement; }
  }
  let element = index * 2u;
  nextDisplacement[nextDisplacementOffset + element] = next.x;
  nextDisplacement[nextDisplacementOffset + element + 1u] = next.y;
  if (!equalDisplacementPositions(next, current)) { atomicStore(&workgroupChanged, 1u); }
}
// Report at most one change to storage per workgroup, including a partial final group.
workgroupBarrier();
if (localInvocationIndex == 0u && atomicLoad(&workgroupChanged) != 0u) {
  atomicStore(&changed[changedOffset], 1u);
}
`,le=`
fn loadDisplacement(row: u32) -> vec2f {
  let start = displacementOffset + row * 2u;
  return vec2f(displacement[start], displacement[start + 1u]);
}
`,ue=`
fn loadDisplacementState(row: u32, useSecondState: bool) -> vec2f {
  let element = row * 2u;
  if (useSecondState) {
    let start = secondStateOffset + element;
    return vec2f(secondState[start], secondState[start + 1u]);
  }
  let start = firstStateOffset + element;
  return vec2f(firstState[start], firstState[start + 1u]);
}

fn hasOddIterationCount() -> bool {
  return (executedIterations[executedIterationsOffset] & 1u) != 0u;
}

fn loadDisplacement(row: u32) -> vec2f {
  return loadDisplacementState(row, hasOddIterationCount());
}
`,de=`
fn getOrderedDisplacementBits(bits: u32) -> u32 {
  return select(bits ^ DISPLACEMENT_SIGN_BIT, ~bits, (bits & DISPLACEMENT_SIGN_BIT) != 0u);
}

fn stepDisplacementTowardOriginal(value: f32, original: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let originalBits = bitcast<u32>(original);
  if (equalDisplacementCoordinateBits(bits, originalBits)) { return original; }
  let ordered = getOrderedDisplacementBits(bits);
  let next = select(ordered - 1u, ordered + 1u,
    ordered < getOrderedDisplacementBits(originalBits));
  return bitcast<f32>(select(~next, next ^ DISPLACEMENT_SIGN_BIT,
    (next & DISPLACEMENT_SIGN_BIT) != 0u));
}

fn proposePosition(row: u32, cap: f32) -> vec2f {
  let original = loadPosition(row);
  let movement = loadDisplacement(row);
  if (cap == 0.0 || equalDisplacementPositions(movement, vec2f(0.0))) { return original; }
  var proposed = original + movement;
  if (compareDisplacementToRadius(original, proposed, cap) <= 0i) { return proposed; }
  // Retreat by representable values only on axes which actually moved. A distant origin
  // on an unchanged axis cannot reduce movement on the other axis.
  for (var retreat = 0u; retreat < 8u; retreat++) {
    proposed = vec2f(stepDisplacementTowardOriginal(proposed.x, original.x),
      stepDisplacementTowardOriginal(proposed.y, original.y));
    if (compareDisplacementToRadius(original, proposed, cap) <= 0i) { return proposed; }
  }
  // Near cancellation, the ULP of the result can be much smaller than that of the move.
  // Bisect a common scale along the original displacement and keep only certified points.
  var accepted = original;
  var lower = 0.0;
  var upper = 1.0;
  for (var refinement = 0u; refinement < 24u; refinement++) {
    let fraction = (lower + upper) * 0.5;
    let trial = original + movement * fraction;
    if (compareDisplacementToRadius(original, trial, cap) <= 0i) {
      lower = fraction;
      accepted = trial;
    } else {
      upper = fraction;
    }
  }
  return accepted;
}
`,fe=`
fn loadProposedPosition(row: u32) -> vec2f {
  let start = proposedPositionsOffset + row * 2u;
  return vec2f(proposedPositions[start], proposedPositions[start + 1u]);
}
`,pe=`
proposalRows[proposalRowsOffset + index] = 0u;
let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
if (candidates[base] == 0u) { return; }
let settings = loadSettings();
let original = loadPosition(index);
let proposed = loadProposedPosition(index);
let before = loadDisplacementState(index, !hasOddIterationCount());
var checkResult = select(0u, 1u, distance(before, loadDisplacement(index)) > settings.movementTolerance);
for (var slot = 1u; slot <= min(CANDIDATE_CAPACITY, candidates[base]); slot++) {
  let other = getDisplacementCandidateRow(candidates[base + slot]);
  if (other <= index) { continue; }
  let otherOriginal = loadPosition(other);
  let otherProposed = loadProposedPosition(other);
  if (equalDisplacementPositions(original, proposed)
      && equalDisplacementPositions(otherOriginal, otherProposed)) { continue; }
  if (compareDisplacementToRadius(proposed, otherProposed, settings.separation) < 0i
      && compareDisplacementDistances(proposed, otherProposed, original, otherOriginal) < 0i) {
    checkResult = 2u;
    break;
  }
}
proposalRows[proposalRowsOffset + index] = checkResult;
`,me=`
let base = candidatesOffset + index * (CANDIDATE_CAPACITY + 1u);
let position = loadPosition(index);
let separation = loadSettings().separation;
var unresolved = 0u;
for (var slot = 1u; slot <= min(CANDIDATE_CAPACITY, candidates[base]); slot++) {
  let other = getDisplacementCandidateRow(candidates[base + slot]);
  if (other > index && compareDisplacementToRadius(position, loadPosition(other), separation) < 0i) {
    unresolved++;
  }
}
unresolvedRows[unresolvedRowsOffset + index] = unresolved;
`,L=64;function R(e,t,n){return{name:e,view:t,type:n,access:`read`}}function z(e,t,n){return{name:e,view:t,type:n,access:`read_write`}}function B(e,t){let{id:n,positions:i,parameters:a,output:s,candidateCapacity:c,gridSide:l,maximumIterations:u}=t,d=s.status,f=i.length,p=l**2;f>0&&(o(e.device,n,`positions rows × (candidateCapacity + 1) scratch`,f*(c+1)*Uint32Array.BYTES_PER_ELEMENT,`Reduce positions rows or candidateCapacity`),o(e.device,n,`gridSide squared plus one cell offsets`,(p+1)*Uint32Array.BYTES_PER_ELEMENT,`Reduce gridSide`));let m=(t,r,i)=>S(e,{id:`${n}-${t}${i===void 0?``:`-${i}`}`,operation:`GPUFeatureDisplacement`,variant:t,...r}),h=R(`parameters`,a,`f32`),v=z(`approximation`,d.approximation,`u32`),C=[z(`iterationCount`,d.iterationCount,`u32`),z(`converged`,d.converged,`u32`),z(`iterationLimitReached`,d.iterationLimitReached,`u32`)];if(f===0)return[m(`empty-counts`,{invocationCount:1,bindings:[z(`candidateOverflow`,d.candidateOverflow,`u32`),z(`unresolvedCount`,d.unresolvedCount,`u32`),z(`invalidCount`,d.invalidCount,`u32`)],body:`candidateOverflow[candidateOverflowOffset] = 0u;
unresolvedCount[unresolvedCountOffset] = 0u;
invalidCount[invalidCountOffset] = 0u;`}),m(`empty-iterations`,{invocationCount:1,bindings:[h,...C,v],declarations:F,body:`iterationCount[iterationCountOffset] = 0u;
converged[convergedOffset] = select(0u, 1u, validSettings(loadSettings()));
iterationLimitReached[iterationLimitReachedOffset] = 0u;
approximation[approximationOffset] = 1u;`})];let w=(t,i,a)=>r(e,`${n}-${t}`,i,a),T=w(`keys`,`uint32`,f),E=w(`source-rows`,`uint32`,f),D=w(`candidates`,`uint32`,f*(c+1)),O=w(`first-state`,`float32x2`,f),k=w(`second-state`,`float32x2`,f),A=w(`executed-iterations`,`uint32`,1),j=w(`overflow-rows`,`uint32`,f),M=w(`active-rows`,`uint32`,f),N=w(`active`,`uint32`,1),P=w(`proposed-positions`,`float32x2`,f),B=w(`proposal-rows`,`uint32`,f),V=w(`proposal-check`,`uint32`,1),H=w(`invalid-rows`,`uint32`,f),U=w(`unresolved-rows`,`uint32`,f),W=(e,t,n,r,i,a)=>m(e,{invocationCount:f,workgroupSize:L,bindings:t,declarations:n,body:r,...i},a),G=(t,r,i,a)=>new g({id:`${n}-reduce-${t}`,input:r,output:i,operation:a}).getCommandNodes(e),K=R(`positions`,i,`f32`),q=R(`keys`,T,`u32`),J=R(`candidates`,D,`u32`),he=R(`candidateOverflow`,d.candidateOverflow,`u32`),ge=R(`conflictsPresent`,N,`u32`),Y=`${F}\n${I}`,X=`const GRID_SIDE: u32 = ${l}u;
const CELL_COUNT: u32 = ${p}u;`,Z=`${`const CANDIDATE_CAPACITY: u32 = ${c}u;
${Y}\n${re}`}\n${te}`,_e=`${Z}
${ne}
${le}\n${ie}
var<workgroup> workgroupChanged: atomic<u32>;`,Q=[W(`initialize`,[K,h,z(`keys`,T,`u32`),z(`sourceRows`,E,`u32`),z(`firstState`,O,`f32`),z(`secondState`,k,`f32`),z(`executedIterations`,A,`u32`),v],`${X}\n${Y}\n${ae}`,oe)],$=_(e,{id:`${n}-grid`,rowCount:f,cellKeys:T,sourceRows:E,cellCount:p});if(Q.push(...$.nodes,W(`candidates`,[K,h,q,R(`cellOffsets`,$.cellOffsets,`u32`),R(`sortedRows`,$.sortedRows,`u32`),z(`candidates`,D,`u32`),z(`overflowRows`,j,`u32`),z(`activeRows`,M,`u32`)],`${X}\n${Z}`,se),...G(`overflow`,j,d.candidateOverflow,`max`),...G(`active`,M,N,`max`)),u>0){let t=b(`changed`,w(`changed`,`uint32`,1),`atomic`),r=x(e,{id:`${n}-iteration-dispatch`,operation:`GPUFeatureDisplacement`,shapes:[[f,L]]});Q.push(m(`prepare-iterations`,{invocationCount:1,bindings:[h,ge,he,r.binding,t],declarations:F,body:`atomicStore(&changed[changedOffset], 0u);
if (loadSettings().cap > 0.0 && conflictsPresent[conflictsPresentOffset] != 0u
    && candidateOverflow[candidateOverflowOffset] == 0u) {
  ${r.armWGSL}
} else {
  ${r.disarmWGSL}
}`}));for(let e=0;e<u;e++){let[n,i]=e%2==0?[O,k]:[k,O];Q.push(W(`iterate`,[K,h,J,R(`displacement`,n,`f32`),z(`nextDisplacement`,i,`f32`),t],_e,ce,{...r.getGate(0),guardIndex:!1},e),m(`advance-iterations`,{invocationCount:1,bindings:[r.binding,t,z(`executedIterations`,A,`u32`)],body:`if (dispatch[dispatchOffset] == 0u) { return; }
executedIterations[executedIterationsOffset] = executedIterations[executedIterationsOffset] + 1u;
if (atomicExchange(&changed[changedOffset], 0u) == 0u) {
  ${r.disarmWGSL}
}`},e))}}let ve=R(`executedIterations`,A,`u32`),ye=[R(`firstState`,O,`f32`),R(`secondState`,k,`f32`),ve],be=R(`proposalCheck`,V,`u32`),xe=R(`proposedPositions`,P,`f32`);return Q.push(W(`make-proposal`,[K,h,q,...ye,z(`proposedPositions`,P,`f32`)],`${X}\n${Y}\n${te}
${ue}\n${de}`,`var position = loadPosition(index);
if (keys[keysOffset + index] != CELL_COUNT) {
  position = proposePosition(index, loadSettings().cap);
}
let element = proposedPositionsOffset + index * 2u;
proposedPositions[element] = position.x;
proposedPositions[element + 1u] = position.y;`),W(`check-proposal`,[K,h,J,...ye,xe,z(`proposalRows`,B,`u32`)],`${Z}\n${ue}\n${fe}`,pe),...G(`proposal-check`,B,V,`max`),W(`publish-positions`,[K,q,xe,be,z(`publishedPositions`,s.positions,`f32`),z(`displacementMagnitude`,s.displacementMagnitude,`f32`),z(`validity`,s.validity,`u32`)],`${X}\n${I}\n${fe}
${ee}\n${ie}\n${y}`,`
let original = loadPosition(index);
let valid = keys[keysOffset + index] != CELL_COUNT;
var position = original;
var movement = getNaN();
if (valid) {
  if (proposalCheck[proposalCheckOffset] < 2u) {
    position = loadProposedPosition(index);
  }
  movement = getDisplacementDirection(position, original, vec2f(0.0)).z;
}
let element = publishedPositionsOffset + index * 2u;
publishedPositions[element] = position.x;
publishedPositions[element + 1u] = position.y;
displacementMagnitude[displacementMagnitudeOffset + index] = movement;
validity[validityOffset + index] = select(0u, 1u, valid);
`),W(`count-unresolved`,[R(`positions`,s.positions,`f32`),h,J,R(`validity`,s.validity,`u32`),z(`unresolvedRows`,U,`u32`),z(`invalidRows`,H,`u32`)],Z,`${me}
invalidRows[invalidRowsOffset + index] = 1u - validity[validityOffset + index];`),...G(`unresolved`,U,d.unresolvedCount,`sum`),...G(`invalid`,H,d.invalidCount,`sum`),m(`publish-iterations`,{invocationCount:1,bindings:[h,ge,he,be,ve,...C],declarations:`${F}
const MAXIMUM_ITERATIONS: u32 = ${u}u;`,body:`let settings = loadSettings();
let usable = validSettings(settings) && candidateOverflow[candidateOverflowOffset] == 0u;
let solve = usable && settings.cap > 0.0 && conflictsPresent[conflictsPresentOffset] != 0u;
let executed = executedIterations[executedIterationsOffset];
let settled = usable && (!solve || (executed > 0u && proposalCheck[proposalCheckOffset] == 0u));
iterationCount[iterationCountOffset] = executed;
converged[convergedOffset] = select(0u, 1u, settled);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, solve && !settled && executed == MAXIMUM_ITERATIONS);`})),Q}var V=2**20,H=256,U=512,W=256,G=[`candidateOverflow`,`unresolvedCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`],K=class{id;spatialContext;candidateCapacity;gridSide;maximumIterations;estimatedCommandNodeCount;positions;parameters;output;constructor(r){let{id:a=`feature-displacement`,spatialContext:o,positions:s,parameters:m,candidateCapacity:g=64,gridSide:_=64,maximumIterations:v=64,output:y}=i(r,[`id`,`spatialContext`,`positions`,`parameters`,`candidateCapacity`,`gridSide`,`maximumIterations`,`output`]);this.id=a;let b={id:a,contributor:`GPUFeatureDisplacement`};this.spatialContext=t(`${a} spatialContext`,o,{...n,measure:`distance`}),u(a,`candidateCapacity`,g,1,H),u(a,`gridSide`,_,3,U),u(a,`maximumIterations`,v,0,W),d(s,[`float32x2`],b,`positions`),u(a,`positions rows`,s.length,0,V),d(m,[`float32`],b,`parameters`),l(a,`parameters`,m,5),e(a,y&&typeof y==`object`,`output must be a port map`);let x=i(y,[`positions`,`displacementMagnitude`,`validity`,`status`]);e(a,x.status&&typeof x.status==`object`,`output.status must contain the supported one-row uint32 ports`),c(a,x.status,G,e=>`output.status.${String(e)} is unsupported`);let S=i(x.status,G),C={"output.positions":x.positions,"output.displacementMagnitude":x.displacementMagnitude,"output.validity":x.validity};d(x.positions,[`float32x2`],b,`output.positions`),d(x.displacementMagnitude,[`float32`],b,`output.displacementMagnitude`),d(x.validity,[`uint32`],b,`output.validity`);for(let[e,t]of Object.entries(C))l(a,e,t,s.length);let w={...C};for(let e of G){let t=`output.status.${e}`;d(S[e],[`uint32`],b,t),l(a,t,S[e],1),w[t]=S[e]}p(a,w,{positions:s,parameters:m}),h(a,w,[...s.length>0?[Object.values(C)]:[],{read:s.length>0?[S.candidateOverflow]:[],write:[S.iterationCount,S.converged,S.iterationLimitReached,S.approximation]},...s.length===0?[[S.candidateOverflow,S.unresolvedCount,S.invalidCount]]:[]]),this.positions=s,this.parameters=m,this.output=Object.freeze({...x,status:S}),this.candidateCapacity=g,this.gridSide=_,this.maximumIterations=v,this.estimatedCommandNodeCount=s.length===0?2:138+2*v,f(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,positions:n,parameters:r,output:i,candidateCapacity:o,gridSide:c,maximumIterations:l}=this,u={positions:n,"output.positions":i.positions,"output.displacementMagnitude":i.displacementMagnitude,"output.validity":i.validity};return n.length===0&&s(t,e,Object.values(u)),a(e,t,{parameters:r,...n.length>0?u:{},...Object.fromEntries(G.map(e=>[`output.status.${e}`,i.status[e]]))}),B(e,{id:t,positions:n,parameters:r,output:i,candidateCapacity:o,gridSide:c,maximumIterations:l})}},q=[[-.45,0],[.45,0],[.25,.75]],J=T({parameters:D,caption:`Tethers show where each symbol started. Color shows how far it moved.`,createInputs({world:e,random:t}){let n=[],r=Math.min(.105,e.width/7);for(let i of[.28,.72])for(let a of[.2,.5,.8]){let o=t()*2*Math.PI,s=Math.cos(o),c=Math.sin(o);for(let[t,o]of q)n.push(a*e.width+r*(t*s-o*c),i+r*(t*c+o*s))}return Float32Array.from(n)},build(e,t){let n=e.upload(`original-positions`,`float32x2`,t),r=n.length,i=e.allocate(`adjusted-positions`,`float32x2`,r),a=e.allocate(`displacement-magnitude`,`float32`,r),o=e.allocate(`parameters`,`float32`,5),s=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new K({positions:n.view,parameters:o.view,gridSide:7,candidateCapacity:r-1,maximumIterations:24,output:{positions:i.view,displacementMagnitude:a.view,validity:e.allocate(`validity`,`uint32`,r).view,status:{candidateOverflow:s(`candidate-overflow`),unresolvedCount:s(`unresolved-count`),invalidCount:s(`invalid-count`),iterationCount:s(`iteration-count`),converged:s(`converged`),iterationLimitReached:s(`iteration-limit-reached`),approximation:s(`approximation`)}}})),{outputs:{original:n,positions:i,magnitude:a,tethers:O(e,`displacement`,n,i)},update:({minimumSeparation:e,maximumDisplacement:t})=>o.write(N({minimumSeparation:e,maximumDisplacement:t,anchorWeight:.5,separationPaddingRatio:.25}))}},interaction:E(D,{kind:`pad`,hint:`adjust spacing and cap`,x:`minimumSeparation`,y:`maximumDisplacement`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e,theme:t})=>[{layer:`dots`,positions:e.original,context:!0,radius:4},{layer:`lines`,segments:e.tethers,radius:2.2,color:[...t.categories[1],.85]},{layer:`dots`,positions:e.positions,values:e.magnitude,range:[-.02,.06],radius:13}]});export{J as default};