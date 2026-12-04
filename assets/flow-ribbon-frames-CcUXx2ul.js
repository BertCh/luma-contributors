import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,N as a,_ as o,j as s,o as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{t as m}from"./gpu-reduction-3lRYdrui.js";import{b as h}from"./spatial-context-DmS4L1rK.js";import{r as g}from"./raster-storage-preflight-7PdhsIKy.js";import{t as _}from"./raster-view-validation-CV1Y_wvR.js";import{i as v}from"./spectral-poisson-parameters-BJ8Vky-9.js";import{t as y}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as b,t as x}from"./exact-orientation-wgsl-Dp1z44NC.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{tn as E}from"./entry-preview-BpX85BBF.js";var D=`GPUFlowRibbonFrames`,O=2**-126,k=c(36),A=2*O,j=2**-20;function M(t,n=new Float32Array(4)){let r=D,{ribbonWidth:i,initialNormal:a=[0,0,0]}=t;e(r,n.length===4,`destination must have exactly 4 rows`),u(r,`ribbonWidth`,i,A),e(r,Array.isArray(a)&&a.length===3,`initialNormal must have three components`);let[o,s,c]=a;return u(r,`initialNormal[0]`,o),u(r,`initialNormal[1]`,s),u(r,`initialNormal[2]`,c),e(r,o===0&&s===0&&c===0||Math.max(Math.abs(Math.fround(o)),Math.abs(Math.fround(s)),Math.abs(Math.fround(c)))>=O,`initialNormal must be zero or have a normal float32 component with magnitude at least 2^-126`),n[0]=i,n[1]=o,n[2]=s,n[3]=c,n}function N(e,t,n){return`
const SAMPLES_PER_TRAJECTORY: u32 = ${e}u;

fn getRibbonInputRow(row: u32) -> u32 {
  return ${n?`row % SAMPLES_PER_TRAJECTORY * ${t}u + row / SAMPLES_PER_TRAJECTORY`:`row`};
}
`}function P(e){return`
fn readRibbonPosition(row: u32) -> vec3<f32> {
  let word = positionsOffset + ${e}u * getRibbonInputRow(row);
  return vec3<f32>(positions[word], positions[word + 1u], ${e===2?`0.0`:`positions[word + 2u]`});
}
`}function ee(e){return`
fn isRibbonRequested(row: u32) -> bool {
  return ${e?`mask[maskOffset + getRibbonInputRow(row)] != 0u`:`true`};
}

fn isRibbonPositionUsable(row: u32, position: vec3<f32>) -> bool {
  return isRibbonRequested(row) && isFiniteRibbonVector(position);
}
`}var F=`
${S}
const MINIMUM_RIBBON_NORMAL: f32 = ${r(O)};
const RIBBON_HALF_FLOAT32_MAXIMUM: f32 = ${r((2-2**-23)*2**126)};
const RIBBON_REVERSAL_TOLERANCE: f32 = ${r(j)};
const RIBBON_UNREQUESTED: u32 = 0xffffffffu;

fn isFiniteRibbonVector(value: vec3<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getRibbonMaximumMagnitude(vector: vec3<f32>) -> f32 {
  let magnitude = abs(vector);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn getRibbonDirection(vector: vec3<f32>) -> vec3<f32> {
  let scale = getRibbonMaximumMagnitude(vector);
  if (!isFiniteRibbonVector(vector) || scale < MINIMUM_RIBBON_NORMAL) { return vec3<f32>(0.0); }
  // Rescale by a power of two first so division stays safe even on devices that lower it
  // to multiplication by a reciprocal and flush subnormal intermediates.
  var shifted = vector;
  var shiftedScale = scale;
  if (scale > ${r(2**63)}) {
    shifted *= ${r(2**-64)};
    shiftedScale *= ${r(2**-64)};
  } else if (scale < ${r(2**-63)}) {
    shifted *= ${r(2**64)};
    shiftedScale *= ${r(2**64)};
  }
  return normalize(shifted / shiftedScale);
}

fn ribbonDifferenceMayOverflow(first: f32, second: f32) -> bool {
  return ((first < 0.0) != (second < 0.0)) &&
    abs(first) * 0.5 + abs(second) * 0.5 >= RIBBON_HALF_FLOAT32_MAXIMUM;
}

fn getRibbonChordScale(first: vec3<f32>, second: vec3<f32>) -> f32 {
  // Only opposite signs can overflow subtraction. If any component might, use the same
  // half scale on all three axes. Large same-sign coordinates otherwise subtract directly.
  if (ribbonDifferenceMayOverflow(first.x, second.x) ||
      ribbonDifferenceMayOverflow(first.y, second.y) || ribbonDifferenceMayOverflow(first.z, second.z)) {
    return 0.5;
  }
  return 1.0;
}
`,I=`
fn writeRibbonSpan(row: u32, span: vec2<u32>) {
  let word = destinationSpansOffset + 2u * row;
  destinationSpans[word] = span.x;
  destinationSpans[word + 1u] = span.y;
}
`,L=`
fn readRibbonSpan(row: u32) -> vec2<u32> {
  let word = sourceSpansOffset + 2u * row;
  return vec2<u32>(sourceSpans[word], sourceSpans[word + 1u]);
}
`,te=`
  var span = vec2<u32>(index);
  let position = readRibbonPosition(index);
  if (isRibbonPositionUsable(index, position)) {
    let sampleIndex = index % SAMPLES_PER_TRAJECTORY;
    if (sampleIndex > 0u) {
      let previous = readRibbonPosition(index - 1u);
      if (isRibbonPositionUsable(index - 1u, previous) && all(position == previous)) {
        span.x = index - 1u;
      }
    }
    if (sampleIndex + 1u < SAMPLES_PER_TRAJECTORY) {
      let following = readRibbonPosition(index + 1u);
      if (isRibbonPositionUsable(index + 1u, following) && all(position == following)) {
        span.y = index + 1u;
      }
    }
  }
  writeRibbonSpan(index, span);
`,ne=`
  let span = readRibbonSpan(index);
  writeRibbonSpan(index, vec2<u32>(readRibbonSpan(span.x).x, readRibbonSpan(span.y).y));
`,R=`
const RIBBON_TANGENT_WORDS: u32 = 6u;
const RIBBON_TANGENT_GROUP_WORD: u32 = 3u;
const RIBBON_TANGENT_ENDPOINT_WORD: u32 = 4u;
const RIBBON_TANGENT_AXIS_WORD: u32 = 5u;
`,re=`
${R}
${y}

struct RibbonChord {
  direction: vec3<f32>,
  defaultAxis: u32,
}

fn getRibbonMagnitudeResidual(first: f32, second: f32, difference: f32) -> f32 {
  let residual = getAdditionRoundingError(second, -first, difference);
  return select(residual, -residual, difference < 0.0);
}

fn getRibbonChord(first: vec3<f32>, second: vec3<f32>) -> RibbonChord {
  let scale = getRibbonChordScale(first, second);
  let scaledFirst = first * scale;
  let scaledSecond = second * scale;
  let difference = scaledSecond - scaledFirst;
  let magnitude = abs(difference);
  let least = min(magnitude.x, min(magnitude.y, magnitude.z));
  var axis = 0u;
  if (magnitude.x != least) { axis = select(2u, 1u, magnitude.y == least); }
  // Rounding is monotone. Recovered residuals affect order only in a rounded tie.
  if (!((axis == 0u && magnitude.y == least) || (axis < 2u && magnitude.z == least))) {
    return RibbonChord(getRibbonDirection(difference), axis);
  }
  var residual = getRibbonMagnitudeResidual(scaledFirst[axis], scaledSecond[axis], difference[axis]);
  if (axis == 0u && magnitude.y == least) {
    let candidate = getRibbonMagnitudeResidual(scaledFirst.y, scaledSecond.y, difference.y);
    if (candidate < residual) { axis = 1u; residual = candidate; }
  }
  if (axis < 2u && magnitude.z == least) {
    let candidate = getRibbonMagnitudeResidual(scaledFirst.z, scaledSecond.z, difference.z);
    if (candidate < residual) { axis = 2u; }
  }
  return RibbonChord(getRibbonDirection(difference), axis);
}
`,z=`
  let span = readRibbonSpan(index);
  let position = readRibbonPosition(span.x);
  let requested = isRibbonRequested(index);
  var chord = RibbonChord(vec3<f32>(0.0), 0u);
  var endpoint = span.x;
  if (requested && isFiniteRibbonVector(position)) {
    if (span.y % SAMPLES_PER_TRAJECTORY + 1u < SAMPLES_PER_TRAJECTORY) {
      let following = readRibbonPosition(span.y + 1u);
      if (isRibbonPositionUsable(span.y + 1u, following)) {
        chord = getRibbonChord(position, following);
        endpoint = span.y + 1u;
      }
    }
    if (all(chord.direction == vec3<f32>(0.0)) && span.x % SAMPLES_PER_TRAJECTORY > 0u) {
      let previous = readRibbonPosition(span.x - 1u);
      if (isRibbonPositionUsable(span.x - 1u, previous)) {
        chord = getRibbonChord(previous, position);
        endpoint = span.x - 1u;
      }
    }
  }
  let word = tangentsOffset + RIBBON_TANGENT_WORDS * index;
  let directionWords = bitcast<vec3<u32>>(chord.direction);
  tangents[word] = directionWords.x;
  tangents[word + 1u] = directionWords.y;
  tangents[word + 2u] = directionWords.z;
  tangents[word + RIBBON_TANGENT_GROUP_WORD] = select(RIBBON_UNREQUESTED, span.x, requested);
  tangents[word + RIBBON_TANGENT_ENDPOINT_WORD] = endpoint;
  tangents[word + RIBBON_TANGENT_AXIS_WORD] = chord.defaultAxis;
`,B=`
${R}

fn readRibbonTangent(row: u32) -> vec3<f32> {
  let word = tangentsOffset + RIBBON_TANGENT_WORDS * row;
  return bitcast<vec3<f32>>(vec3<u32>(tangents[word], tangents[word + 1u], tangents[word + 2u]));
}

fn readRibbonTangentWord(row: u32, word: u32) -> u32 {
  return tangents[tangentsOffset + RIBBON_TANGENT_WORDS * row + word];
}
`,V=`
fn readRibbonWidth() -> f32 {
  return parameters[parametersOffset + 0u];
}

fn readRibbonInitialNormal() -> vec3<f32> {
  let word = parametersOffset + 1u;
  return vec3<f32>(parameters[word], parameters[word + 1u], parameters[word + 2u]);
}

fn isRibbonParameterRecordValid(width: f32, initialNormal: vec3<f32>) -> bool {
  let magnitude = bitcast<vec3<u32>>(initialNormal) & vec3<u32>(0x7fffffffu);
  let largest = max(magnitude.x, max(magnitude.y, magnitude.z));
  return isFiniteValue(width) && width >= ${r(A)} &&
    isFiniteRibbonVector(initialNormal) && (largest == 0u || largest >= 0x00800000u);
}
`,H=`
const RIBBON_NO_ANCHOR: u32 = 0x7fffffffu;
const RIBBON_INVERTED_BIT: u32 = 0x80000000u;
const RIBBON_TRANSPORT_WORDS: u32 = 5u;
const RIBBON_IDENTITY: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);

struct RibbonTransport {
  rotation: vec4<f32>,
  anchorAndInversion: u32,
}

fn multiplyRibbonRotations(later: vec4<f32>, earlier: vec4<f32>) -> vec4<f32> {
  return normalize(vec4<f32>(
    later.w * earlier.xyz + earlier.w * later.xyz + cross(later.xyz, earlier.xyz),
    later.w * earlier.w - dot(later.xyz, earlier.xyz)
  ));
}
`,U=`
fn writeRibbonTransport(row: u32, transport: RibbonTransport) {
  let words = bitcast<vec4<u32>>(transport.rotation);
  let word = destinationTransportOffset + RIBBON_TRANSPORT_WORDS * row;
  destinationTransport[word] = words.x;
  destinationTransport[word + 1u] = words.y;
  destinationTransport[word + 2u] = words.z;
  destinationTransport[word + 3u] = words.w;
  destinationTransport[word + 4u] = transport.anchorAndInversion;
}
`,W=`
fn readRibbonTransport(row: u32) -> RibbonTransport {
  let word = sourceTransportOffset + RIBBON_TRANSPORT_WORDS * row;
  let words = vec4<u32>(sourceTransport[word], sourceTransport[word + 1u],
    sourceTransport[word + 2u], sourceTransport[word + 3u]);
  return RibbonTransport(bitcast<vec4<f32>>(words), sourceTransport[word + 4u]);
}
`,G=`
${b}
${x}

fn getRibbonCornerCoordinate(first: f32, middle: f32, last: f32, scale: f32, power: i32) -> vec3<f32> {
  // A constant axis contributes nothing and should not set the exponent range of the predicate.
  if (first == middle && middle == last) { return vec3<f32>(0.0); }
  return ldexp(vec3<f32>(first, middle, last) * scale, vec3<i32>(power));
}

fn getRibbonCornerAxisSine(
  first: vec3<f32>, middle: vec3<f32>, last: vec3<f32>, estimate: vec3<f32>
) -> vec3<f32> {
  if (all(first == last)) { return vec3<f32>(0.0); }
  let scale = min(getRibbonChordScale(first, middle), getRibbonChordScale(middle, last));
  let largest = max(getRibbonMaximumMagnitude(middle * scale - first * scale),
    getRibbonMaximumMagnitude(last * scale - middle * scale));
  if (largest < MINIMUM_RIBBON_NORMAL || !isFiniteValue(largest)) { return estimate; }
  let power = max(-126, -frexp(largest).exp);
  let coordinateX = getRibbonCornerCoordinate(first.x, middle.x, last.x, scale, power);
  let coordinateY = getRibbonCornerCoordinate(first.y, middle.y, last.y, scale, power);
  let coordinateZ = getRibbonCornerCoordinate(first.z, middle.z, last.z, scale, power);
  let start = vec3<f32>(coordinateX.x, coordinateY.x, coordinateZ.x);
  let corner = vec3<f32>(coordinateX.y, coordinateY.y, coordinateZ.y);
  let end = vec3<f32>(coordinateX.z, coordinateY.z, coordinateZ.z);
  // (B - A) × (C - B) = (B - A) × (C - A). Evaluate the three triangular
  // determinants from the coordinates, before the chord rounding can erase C - A.
  let determinant = vec3<f32>(
    orientExactDeterminant(start.yz, corner.yz, end.yz),
    orientExactDeterminant(start.zx, corner.zx, end.zx),
    orientExactDeterminant(start.xy, corner.xy, end.xy)
  );
  let incoming = corner - start;
  let outgoing = end - corner;
  let incomingScale = getRibbonMaximumMagnitude(incoming);
  let outgoingScale = getRibbonMaximumMagnitude(outgoing);
  if (!isFiniteRibbonVector(determinant) || min(incomingScale, outgoingScale) < ${r(2**-63)}) {
    return estimate;
  }
  let relativeLength = length(incoming / incomingScale) * length(outgoing / outgoingScale);
  return ((determinant / incomingScale) / outgoingScale) / relativeLength;
}

fn refineRibbonAxisSine(row: u32, estimate: vec3<f32>) -> vec3<f32> {
  let corner = readRibbonTangentWord(row, RIBBON_TANGENT_GROUP_WORD);
  let incomingEnd = readRibbonTangentWord(row - 1u, RIBBON_TANGENT_ENDPOINT_WORD);
  let outgoingEnd = readRibbonTangentWord(row, RIBBON_TANGENT_ENDPOINT_WORD);
  if (incomingEnd != corner || outgoingEnd <= corner) { return estimate; }
  let start = readRibbonTangentWord(row - 1u, RIBBON_TANGENT_GROUP_WORD);
  return getRibbonCornerAxisSine(
    readRibbonPosition(start), readRibbonPosition(corner), readRibbonPosition(outgoingEnd), estimate
  );
}

fn getLocalRibbonTransport(row: u32, previous: vec3<f32>, current: vec3<f32>) -> RibbonTransport {
  if (all(previous == current)) { return RibbonTransport(RIBBON_IDENTITY, RIBBON_NO_ANCHOR); }
  let cosine = clamp(dot(previous, current), -1.0, 1.0);
  if (cosine >= 0.0) {
    let axisSine = cross(previous, current - previous);
    return RibbonTransport(normalize(vec4<f32>(axisSine, 1.0 + cosine)), RIBBON_NO_ANCHOR);
  }
  // Cross with the small residual to avoid subtracting two large products near a reversal.
  var axisSine = cross(previous, current + previous);
  if (length(axisSine) <= 4.0 * RIBBON_REVERSAL_TOLERANCE) {
    axisSine = refineRibbonAxisSine(row, axisSine);
  }
  let sine = length(axisSine);
  if (sine > RIBBON_REVERSAL_TOLERANCE) {
    // Near pi, 1 + cos(theta) rounds to zero before sin(theta) does. Recover the
    // half-angle cosine from sin(theta) = 2 sin(theta/2) cos(theta/2).
    let halfSine = sqrt((1.0 - cosine) * 0.5);
    return RibbonTransport(normalize(vec4<f32>(
      axisSine * (halfSine / sine), sine / (2.0 * halfSine)
    )), RIBBON_NO_ANCHOR);
  }
  // At a cusp, preserve the side vector through the tangent flip. Reflection across the
  // old tangent plane is a half-turn about the old tangent followed by central inversion.
  // A short correction then rotates the flipped tangent onto the actual outgoing tangent.
  let correction = normalize(vec4<f32>(-axisSine, 1.0 - cosine));
  return RibbonTransport(multiplyRibbonRotations(correction, vec4<f32>(previous, 0.0)),
    RIBBON_NO_ANCHOR | RIBBON_INVERTED_BIT);
}
`,ie=`
  var transport = RibbonTransport(RIBBON_IDENTITY, index);
  let tangent = readRibbonTangent(index);
  if (index % SAMPLES_PER_TRAJECTORY > 0u && any(tangent != vec3<f32>(0.0))) {
    let previous = readRibbonTangent(index - 1u);
    if (any(previous != vec3<f32>(0.0))) {
      transport = getLocalRibbonTransport(index, previous, tangent);
    }
  }
  writeRibbonTransport(index, transport);
  let usedFallback = (transport.anchorAndInversion & RIBBON_INVERTED_BIT) != 0u;
  fallbackFlags[fallbackFlagsOffset + index] = select(0u, 1u,
    usedFallback && isRibbonParameterRecordValid(readRibbonWidth(), readRibbonInitialNormal()));
`;function ae(e){return`
  var later = readRibbonTransport(index);
  // A reset already in the right interval cuts off the entire left interval.
  if ((later.anchorAndInversion & RIBBON_NO_ANCHOR) == RIBBON_NO_ANCHOR &&
      index % SAMPLES_PER_TRAJECTORY >= ${e}u) {
    let earlier = readRibbonTransport(index - ${e}u);
    let inversion = (later.anchorAndInversion ^ earlier.anchorAndInversion) & RIBBON_INVERTED_BIT;
    later = RibbonTransport(multiplyRibbonRotations(later.rotation, earlier.rotation),
      (earlier.anchorAndInversion & RIBBON_NO_ANCHOR) | inversion);
  }
  writeRibbonTransport(index, later);
`}var oe=`
${C}

fn getInitialRibbonNormal(tangent: vec3<f32>, directionHint: vec3<f32>, defaultAxis: u32) -> vec3<f32> {
  let hintCross = cross(tangent, getRibbonDirection(directionHint));
  if (length(hintCross) > RIBBON_REVERSAL_TOLERANCE) {
    return normalize(cross(hintCross, tangent));
  }
  var axis = vec3<f32>(0.0, 0.0, 1.0);
  if (defaultAxis == 0u) {
    axis = vec3<f32>(1.0, 0.0, 0.0);
  } else if (defaultAxis == 1u) {
    axis = vec3<f32>(0.0, 1.0, 0.0);
  }
  return normalize(cross(cross(tangent, axis), tangent));
}

fn rotateRibbonNormal(rotation: vec4<f32>, normal: vec3<f32>) -> vec3<f32> {
  let twiceCross = 2.0 * cross(rotation.xyz, normal);
  return normal + rotation.w * twiceCross + cross(rotation.xyz, twiceCross);
}

fn writeRibbonFrame(word: u32, direction: vec3<f32>) {
  frames[word] = direction.x;
  frames[word + 1u] = direction.y;
  frames[word + 2u] = direction.z;
}

fn writeRibbonEdge(word: u32, position: vec3<f32>) {
  ribbonEdges[word] = position.x;
  ribbonEdges[word + 1u] = position.y;
  ribbonEdges[word + 2u] = position.z;
}

fn areRibbonEdgesInRange(center: vec3<f32>, offset: vec3<f32>) -> bool {
  // For one of the two edges, each component adds the magnitudes of its operands. Check
  // that sum at half scale before forming either edge, so neither addition can overflow.
  return all(abs(center) * 0.5 + abs(offset) * 0.5 <= vec3<f32>(RIBBON_HALF_FLOAT32_MAXIMUM));
}

fn supportsRibbonOffset(normal: vec3<f32>, halfWidth: f32) -> bool {
  // Reject nonzero subnormal displacements before multiplication so validity cannot depend on
  // whether this device flushes them. The half width is at least the smallest normal float32.
  let magnitude = abs(normal);
  let minimumComponent = MINIMUM_RIBBON_NORMAL / halfWidth;
  return (magnitude.x == 0.0 || magnitude.x >= minimumComponent) &&
    (magnitude.y == 0.0 || magnitude.y >= minimumComponent) &&
    (magnitude.z == 0.0 || magnitude.z >= minimumComponent);
}
`,se=`
  let missing = vec3<f32>(getNaN());
  var tangent = missing;
  var normal = missing;
  var binormal = missing;
  var minusEdge = missing;
  var plusEdge = missing;
  var valid = false;
  let width = readRibbonWidth();
  let initialNormal = readRibbonInitialNormal();
  let currentTangent = readRibbonTangent(index);
  let groupStart = readRibbonTangentWord(index, RIBBON_TANGENT_GROUP_WORD);
  if (isRibbonParameterRecordValid(width, initialNormal) && any(currentTangent != vec3<f32>(0.0))) {
    // Identical samples use the same stored prefix, independent of scan tree grouping.
    let transport = readRibbonTransport(groupStart);
    let anchor = transport.anchorAndInversion & RIBBON_NO_ANCHOR;
    if (anchor != RIBBON_NO_ANCHOR) {
      let initial = getInitialRibbonNormal(readRibbonTangent(anchor), initialNormal,
        readRibbonTangentWord(anchor, RIBBON_TANGENT_AXIS_WORD));
      let signValue = select(1.0, -1.0, (transport.anchorAndInversion & RIBBON_INVERTED_BIT) != 0u);
      let rotated = signValue * rotateRibbonNormal(transport.rotation, initial);
      let currentBinormal = getRibbonDirection(cross(currentTangent, rotated));
      let currentNormal = getRibbonDirection(cross(currentBinormal, currentTangent));
      let center = readRibbonPosition(index);
      let halfWidth = 0.5 * width;
      if (supportsRibbonOffset(currentNormal, halfWidth)) {
        let offset = halfWidth * currentNormal;
        if (areRibbonEdgesInRange(center, offset)) {
          let minusPosition = center - offset;
          let plusPosition = center + offset;
          if (isFiniteRibbonVector(minusPosition) && isFiniteRibbonVector(plusPosition) &&
              any(minusPosition != plusPosition)) {
            valid = true;
            tangent = currentTangent;
            normal = currentNormal;
            binormal = currentBinormal;
            minusEdge = minusPosition;
            plusEdge = plusPosition;
          }
        }
      }
    }
  }
  let frameWord = framesOffset + 9u * index;
  writeRibbonFrame(frameWord, tangent);
  writeRibbonFrame(frameWord + 3u, normal);
  writeRibbonFrame(frameWord + 6u, binormal);
  let edgeWord = ribbonEdgesOffset + 6u * index;
  writeRibbonEdge(edgeWord, minusEdge);
  writeRibbonEdge(edgeWord + 3u, plusEdge);
  validity[validityOffset + index] = select(0u, 1u, valid);
  unresolvedFlags[unresolvedFlagsOffset + index] = select(0u, 1u, groupStart != RIBBON_UNREQUESTED && !valid);
`,ce=`
  approximation[approximationOffset] = select(0u, 1u, uncertainCount[uncertainCountOffset] != 0u);
`,K=D,q={id:K,contributor:K},J=[`uncertainCount`,`unresolvedCount`,`approximation`],le=[`float32x2`,`float32x3`,`float32x4`],ue={float32x2:2,float32x3:3,float32x4:4},de=class{id;trajectoryCount;samplesPerTrajectory;estimatedCommandNodeCount;ports;inputLayout;spanRoundCount;transportRoundCount;constructor(t){let n=f(t,[`id`,`positions`,`mask`,`samplesPerTrajectory`,`inputLayout`,`spatialContext`,`parameters`,`output`]),{positions:r,mask:i,parameters:a,samplesPerTrajectory:c,inputLayout:u=`trajectory-major`}=n,{frame:d}=h(`${K} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});d?.crs&&v(`${K} spatialContext.frame.crs`,{authority:d.crs}),e(K,d?.precision!==`float64-split`&&d?.unit?.degreesPerUnit===void 0,`spatialContext.frame must describe float32 Cartesian linear coordinates`),e(K,u===`trajectory-major`||u===`sample-major`,`inputLayout must be 'trajectory-major' or 'sample-major'`),s(r,le,q,`positions`);let m=r.length;o(K,`positions.length`,m,1,k),o(K,`samplesPerTrajectory`,c,1,m),e(K,m%c===0,`samplesPerTrajectory must divide positions.length exactly`),i!==void 0&&Y(`mask`,i,`uint32`,m),Y(`parameters`,a,`float32`,4),e(K,n.output!=null,`output must supply caller-owned destinations`);let g=f(n.output,[`frames`,`ribbonEdges`,`validity`,`status`]);e(K,g.status!=null,`output.status must supply uncertainCount, unresolvedCount and approximation`);let y=Object.freeze({...g,status:p(q,g.status,J)});Y(`output.frames`,y.frames,`float32x3`,m*3),Y(`output.ribbonEdges`,y.ribbonEdges,`float32x3`,m*2),Y(`output.validity`,y.validity,`uint32`,m);for(let e of J)Y(`output.status.${e}`,y.status[e],`uint32`,1);this.ports=Object.freeze({positions:r,mask:i,parameters:a,output:y});let{uncertainCount:b,unresolvedCount:x,approximation:S}=y.status;_(K,X(this.ports),Z(y),[{inputs:[r,a],outputs:[y.frames,y.ribbonEdges,y.validity]},{inputs:[],outputs:[b]},{inputs:[],outputs:[x]},{inputs:[b],outputs:[S]}]),this.spanRoundCount=Math.ceil(Math.log2(Math.max(1,c-1))),this.transportRoundCount=Math.ceil(Math.log2(c)),this.estimatedCommandNodeCount=5+this.spanRoundCount+this.transportRoundCount+10,l(K,this.estimatedCommandNodeCount),this.id=n.id??`flow-ribbon-frames`,this.trajectoryCount=m/c,this.samplesPerTrajectory=c,this.inputLayout=u}getCommandNodes(e){let{id:r,ports:a,samplesPerTrajectory:o,trajectoryCount:s,spanRoundCount:c,transportRoundCount:l}=this,{positions:u,mask:f,parameters:p,output:h}=a,_=u.length,v=[...X(a),...Z(h)];i(K,e,v),g(e,K,v,{spans:_*8,tangents:_*6*4,transport:_*5*4,statusFlags:_*4});let y=N(o,s,this.inputLayout===`sample-major`),b=y+P(ue[u.format]),x=b+ee(f!==void 0),S=[t(`positions`,u),...f?[t(`mask`,f)]:[]],C=t(`parameters`,p),w=d(e,`${r}-tangents`,`uint32`,_*6),T=d(e,`${r}-fallback-flags`,`uint32`,_),E=d(e,`${r}-unresolved-flags`,`uint32`,_),D=[],O=d(e,`${r}-spans-a`,`uint32x2`,_);if(D.push(n(e,{id:`${r}-initial-spans`,operation:K,invocationCount:_,bindings:[...S,t(`destinationSpans`,O,`read_write`)],declarations:F+x+I,body:te})),c>0){let i=d(e,`${r}-spans-b`,`uint32x2`,_);for(let a=0;a<c;a++)D.push(n(e,{id:`${r}-extend-spans-${a}`,operation:K,invocationCount:_,bindings:[t(`sourceSpans`,O),t(`destinationSpans`,i,`read_write`)],declarations:L+I,body:ne})),[O,i]=[i,O]}D.push(n(e,{id:`${r}-prepare-tangents`,operation:K,invocationCount:_,bindings:[...S,t(`sourceSpans`,O),t(`tangents`,w,`read_write`)],declarations:F+x+L+re,body:z}));let k=t(`tangents`,w),A=_*5,j=d(e,`${r}-transport-a`,`uint32`,A);if(D.push(n(e,{id:`${r}-local-transport`,operation:K,invocationCount:_,bindings:[t(`positions`,u),k,C,t(`destinationTransport`,j,`read_write`),t(`fallbackFlags`,T,`read_write`)],declarations:b+F+B+V+H+U+G,body:ie})),l>0){let i=d(e,`${r}-transport-b`,`uint32`,A);for(let a=0;a<l;a++)D.push(n(e,{id:`${r}-prefix-transport-${a}`,operation:K,invocationCount:_,bindings:[t(`sourceTransport`,j),t(`destinationTransport`,i,`read_write`)],declarations:y+H+W+U,body:ae(2**a)})),[j,i]=[i,j]}D.push(n(e,{id:`${r}-publish-ribbon`,operation:K,invocationCount:_,bindings:[t(`positions`,u),k,C,t(`sourceTransport`,j),t(`frames`,h.frames,`read_write`),t(`ribbonEdges`,h.ribbonEdges,`read_write`),t(`validity`,h.validity,`read_write`),t(`unresolvedFlags`,E,`read_write`)],declarations:F+b+B+V+H+W+oe,body:se}));let{uncertainCount:M,unresolvedCount:R,approximation:q}=h.status;return D.push(...new m({id:`${r}-count-fallbacks`,operation:`sum`,input:T,output:M}).getCommandNodes(e),...new m({id:`${r}-count-unresolved`,operation:`sum`,input:E,output:R}).getCommandNodes(e),n(e,{id:`${r}-publish-approximation`,operation:K,invocationCount:1,bindings:[t(`uncertainCount`,M),t(`approximation`,q,`read_write`)],body:ce})),D}};function Y(e,t,n,r){s(t,[n],q,e),a(K,e,t,r)}function X(e){return[e.positions,e.parameters,...e.mask?[e.mask]:[]]}function Z(e){return[e.frames,e.ribbonEdges,e.validity,...J.map(t=>e.status[t])]}var Q=97,$=4,fe=w({parameters:E,caption:`Change the width and starting direction of a ribbon on a synthetic helix.`,createInputs:({world:e})=>{let t=Math.min(e.width,1.4),n=new Float32Array(291),r=new Float32Array(384);for(let i=0;i<Q;i++){let a=i/96,o=(a*2.6-.25)*Math.PI,s=.72*(a-.5),c=.19*Math.cos(o),l=.19*Math.sin(o);n.set([s,c,l],i*3);let u=[e.width/2+t*(s+.3*l),.5+t*(.82*c+.45*l)];i>0&&r.set(u,i*4-2),i<96&&r.set(u,i*4)}return{positions:n,centerline:r,scale:t,centerX:e.width/2}},build(e,t){let r=e.upload(`positions`,`float32x3`,t.positions),i=e.upload(`centerline`,`float32x4`,t.centerline),a=e.allocate(`shape`,`float32`,4),o=e.allocate(`ribbon-edges`,`float32x3`,194),s=e.allocate(`validity`,`uint32`,Q);e.graph.add(new de({positions:r.view,samplesPerTrajectory:Q,parameters:a.view,output:{frames:e.allocate(`frames`,`float32x3`,291).view,ribbonEdges:o.view,validity:s.view,status:{uncertainCount:e.allocate(`uncertain-count`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}}));let c=e.allocate(`rails`,`float32x4`,192),l=e.allocate(`ties`,`float32x4`,Math.ceil(Q/$));return e.graph.add({getCommandNodes:e=>[n(e,{id:`project-flow-ribbon`,operation:`project-flow-ribbon`,bindings:[{name:`edgeWords`,view:o.view,type:`f32`,access:`read`},{name:`validity`,view:s.view,type:`u32`,access:`read`},{name:`rails`,view:c.view,type:`f32`,access:`read_write`},{name:`ties`,view:l.view,type:`f32`,access:`read_write`}],invocationCount:Q,declarations:`
fn projectEdge(row: u32) -> vec2f {
  let word = edgeWordsOffset + 3u * row;
  let depth = edgeWords[word + 2u];
  return vec2f(${t.centerX.toFixed(8)}, 0.5) + ${t.scale.toFixed(8)} *
    vec2f(edgeWords[word] + 0.3 * depth, 0.82 * edgeWords[word + 1u] + 0.45 * depth);
}`,body:`
  let valid = validity[validityOffset + index] != 0u;
  let edgeRow = 2u * index;
  if (index + 1u < ${Q}u) {
    for (var side = 0u; side < 2u; side += 1u) {
      var line = vec4f(-10.0);
      if (valid && validity[validityOffset + index + 1u] != 0u) {
        line = vec4f(projectEdge(edgeRow + side), projectEdge(edgeRow + side + 2u));
      }
      let word = railsOffset + 4u * (edgeRow + side);
      rails[word] = line.x;
      rails[word + 1u] = line.y;
      rails[word + 2u] = line.z;
      rails[word + 3u] = line.w;
    }
  }
  if (index % ${$}u == 0u) {
    var tie = vec4f(-10.0);
    if (valid) {
      tie = vec4f(projectEdge(edgeRow), projectEdge(edgeRow + 1u));
    }
    let word = tiesOffset + 4u * (index / ${$}u);
    ties[word] = tie.x;
    ties[word + 1u] = tie.y;
    ties[word + 2u] = tie.z;
    ties[word + 3u] = tie.w;
  }`})]}),{outputs:{centerline:i,rails:c,ties:l},update:e=>{let t=e.initialNormal*Math.PI/180;a.write(M({ribbonWidth:e.ribbonWidth,initialNormal:[0,Math.cos(t),Math.sin(t)]}))}}},interaction:T(E,{kind:`pad`,hint:`set width and tilt`,x:`ribbonWidth`,y:`initialNormal`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`lines`,segments:e.centerline,context:!0,radius:1},{layer:`lines`,segments:e.ties,radius:1,color:[.93,.56,.21,.8]},{layer:`lines`,segments:e.rails,radius:1.5,color:[.04,.64,.7,1]}]});export{fe as default};