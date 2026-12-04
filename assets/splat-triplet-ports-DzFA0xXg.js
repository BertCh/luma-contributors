import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as t,D as n,N as r,O as i,j as a,o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as l}from"./wgsl-common-BKrfDSni.js";import{i as u,o as d}from"./splat-scene-BBLMb_cA.js";var f=o(9*Float32Array.BYTES_PER_ELEMENT);function p(e,t){return`vec3f(${e}[${t}], ${e}[${t} + 1u], ${e}[${t} + 2u])`}function m(e,t,n){return`${e}[${t}] = ${n}.x;
${e}[${t} + 1u] = ${n}.y;
${e}[${t} + 2u] = ${n}.z;`}var h=`
${l}

const SPLAT_TRIPLET_INVALID: u32 = 0u;
const SPLAT_TRIPLET_DEGENERATE: u32 = 1u;
const SPLAT_TRIPLET_VALID: u32 = 2u;
const SPLAT_TRIPLET_MINIMUM_EDGE: f32 = 0x1p-63f;
const SPLAT_TRIPLET_MAXIMUM_EDGE: f32 = 0x1p63f;
const SPLAT_TRIPLET_MINIMUM_SINE_SQUARED: f32 = 0x1p-24f;

struct SplatTripletPlane {
  normal: vec3f,
  code: u32,
}

fn isSplatTripletFinitePoint(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}

fn getMaximumSplatTripletComponent(edge: vec3f) -> f32 {
  let magnitude = abs(edge);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn getSplatTripletPlane(firstEdge: vec3f, secondEdge: vec3f) -> SplatTripletPlane {
  if (!isSplatTripletFinitePoint(firstEdge) || !isSplatTripletFinitePoint(secondEdge)) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_INVALID);
  }
  let firstMaximum = getMaximumSplatTripletComponent(firstEdge);
  let secondMaximum = getMaximumSplatTripletComponent(secondEdge);
  if (firstMaximum == 0.0 || secondMaximum == 0.0) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_DEGENERATE);
  }
  if (min(firstMaximum, secondMaximum) < SPLAT_TRIPLET_MINIMUM_EDGE
      || max(firstMaximum, secondMaximum) > SPLAT_TRIPLET_MAXIMUM_EDGE) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_INVALID);
  }
  // Scale each edge independently so unequal lengths do not affect the angular test.
  let firstDirection = firstEdge / firstMaximum;
  let secondDirection = secondEdge / secondMaximum;
  let winding = cross(firstDirection, secondDirection);
  let windingSquared = dot(winding, winding);
  let lengthsSquared = dot(firstDirection, firstDirection) * dot(secondDirection, secondDirection);
  if (windingSquared <= SPLAT_TRIPLET_MINIMUM_SINE_SQUARED * lengthsSquared) {
    return SplatTripletPlane(vec3f(0.0), SPLAT_TRIPLET_DEGENERATE);
  }
  return SplatTripletPlane(winding * inverseSqrt(windingSquared), SPLAT_TRIPLET_VALID);
}
`,g=`
${u}
${h}

fn isSplatTripletShapeValid(position: vec3f, scale: vec3f, rotation: vec4f) -> bool {
  let scaleWords = bitcast<vec3u>(scale);
  let scaleMagnitudes = scaleWords & vec3u(0x7fffffffu);
  let rotationMagnitudes = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  return isSplatTripletFinitePoint(position)
      && all(select(scaleWords, vec3u(0u), scaleMagnitudes == vec3u(0u)) < vec3u(0x7f800000u))
      && all(rotationMagnitudes < vec4u(0x7f800000u))
      && any(rotationMagnitudes != vec4u(0u));
}
`;function _(e){return`
let positionIndex = scenePositionsOffset + 3u * index;
let scaleIndex = sceneScalesOffset + 3u * index;
let rotationIndex = sceneRotationsOffset + 4u * index;
let pointsIndex = outputPositionsOffset + 9u * index;
var centre = vec3f(0.0);
var firstPoint = vec3f(0.0);
var secondPoint = vec3f(0.0);
var valid = false;
let included = ${e?`sceneMask[sceneMaskOffset + index] != 0u`:`true`};
if (included) {
  let position = ${p(`scenePositions`,`positionIndex`)};
  let scale = ${p(`sceneScales`,`scaleIndex`)};
  let rotation = vec4f(sceneRotations[rotationIndex], sceneRotations[rotationIndex + 1u],
    sceneRotations[rotationIndex + 2u], sceneRotations[rotationIndex + 3u]);
  if (isSplatTripletShapeValid(position, scale, rotation)) {
    let scaleWords = bitcast<vec3u>(scale) & vec3u(0x7fffffffu);
    // The first minimum wins ties. Choosing the remaining axes in cyclic order
    // makes their cross product point along the omitted rotation column.
    var firstAxis = 0u;
    var secondAxis = 1u;
    if (scaleWords.x <= scaleWords.y && scaleWords.x <= scaleWords.z) {
      firstAxis = 1u;
      secondAxis = 2u;
    } else if (scaleWords.y <= scaleWords.z) {
      firstAxis = 2u;
      secondAxis = 0u;
    }
    let axes = getSplatRotationMatrix(rotation);
    let candidateFirst = position + scale[firstAxis] * axes[firstAxis];
    let candidateSecond = position + scale[secondAxis] * axes[secondAxis];
    let centreWords = bitcast<vec3u>(position);
    if (isSplatTripletFinitePoint(candidateFirst) && isSplatTripletFinitePoint(candidateSecond)
        && any(bitcast<vec3u>(candidateFirst) != centreWords)
        && any(bitcast<vec3u>(candidateSecond) != centreWords)) {
      // Check triangle usability at float32 precision, including collapse at a distant origin.
      let plane = getSplatTripletPlane(candidateFirst - position, candidateSecond - position);
      valid = plane.code == SPLAT_TRIPLET_VALID;
      if (valid) {
        centre = position;
        firstPoint = candidateFirst;
        secondPoint = candidateSecond;
      }
    }
  }
}
invalidRows[invalidRowsOffset + index] = u32(included && !valid);
outputValidity[outputValidityOffset + index] = u32(valid);
${m(`outputPositions`,`pointsIndex`,`centre`)}
${m(`outputPositions`,`(pointsIndex + 3u)`,`firstPoint`)}
${m(`outputPositions`,`(pointsIndex + 6u)`,`secondPoint`)}`}var v=`
${h}
${d}

fn negateTripletTerm(term: FrameDyadic) -> FrameDyadic {
  return FrameDyadic(term.words, term.exponent, term.negative ^ 1u);
}

fn getTripletMinor(first: f32, offDiagonal: f32, second: f32) -> FrameDyadic {
  // Nearby products fit exactly in the alignment window. If one product is too small
  // to survive alignment, the other is dominant and determines the sign.
  return sumFrameTerms(getFrameProduct(first, second),
    negateTripletTerm(getFrameProduct(offDiagonal, offDiagonal)),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
}

fn getTripletProduct3(first: f32, second: f32, third: f32) -> FrameDyadic {
  let parts = getFrameFloatParts(third);
  var product = getFrameScaledProduct(first, second, vec2u(0u, parts.mantissa), parts.exponent);
  product.negative ^= parts.negative;
  return product;
}

fn isTripletDeterminantNonnegative(first: vec3f, second: vec3f) -> bool {
  let diagonal = getTripletProduct3(first.x, second.x, second.z);
  var mixed = getTripletProduct3(first.y, first.z, second.y);
  mixed.exponent += 1;
  let firstSquare = negateTripletTerm(getTripletProduct3(first.x, second.y, second.y));
  let secondSquare = negateTripletTerm(getTripletProduct3(second.x, first.z, first.z));
  let thirdSquare = negateTripletTerm(getTripletProduct3(second.z, first.y, first.y));
  let determinant = sumFrameTerms(diagonal, mixed, firstSquare, secondSquare, thirdSquare);
  if (determinant.negative != 0u) { return false; }
  let commonExponent = max(max(diagonal.exponent, mixed.exponent),
    max(firstSquare.exponent, max(secondSquare.exponent, thirdSquare.exponent)));
  // Alignment can discard less than five units at the common exponent. A nonnegative sum
  // with at least eight such units has a certified sign. FrameDyadic's leading bit is 120.
  if (determinant.words.x != 0u && determinant.exponent >= commonExponent - 117) {
    return true;
  }
  let terms = array<FrameDyadic, 5>(diagonal, mixed, firstSquare, secondSquare, thirdSquare);
  for (var termIndex = 0u; termIndex < 5u; termIndex++) {
    let term = terms[termIndex];
    let shift = u32(commonExponent - term.exponent);
    if (any(shiftFrameWordsLeft(shiftFrameWordsRight(term.words, shift), shift) != term.words)) {
      return false;
    }
  }
  return true;
}

fn isTripletCovarianceUsable(first: vec3f, second: vec3f) -> bool {
  if (!isSplatTripletFinitePoint(first) || !isSplatTripletFinitePoint(second)
      || min(first.x, min(second.x, second.z)) < 0.0) {
    return false;
  }
  let minorXY = getTripletMinor(first.x, first.y, second.x);
  let minorXZ = getTripletMinor(first.x, first.z, second.z);
  let minorYZ = getTripletMinor(second.x, second.y, second.z);
  // PSD requires nonnegative principal minors. A strictly positive 2x2 minor
  // additionally certifies that the packed covariance retains a second variance.
  return (minorXY.negative | minorXZ.negative | minorYZ.negative) == 0u
    && (minorXY.words.x | minorXZ.words.x | minorYZ.words.x) != 0u
    && isTripletDeterminantNonnegative(first, second);
}
`,y=`// GASP keeps the first edge and uses the perpendicular component of the second.
      // The double cross evaluates the projection without subtracting a parallel vector.
      let firstDirection = firstEdge / getMaximumSplatTripletComponent(firstEdge);
      let perpendicularEdge = cross(cross(firstDirection, secondEdge), firstDirection)
        / dot(firstDirection, firstDirection);`,b=`let firstWords = bitcast<vec3u>(firstEdge.x * firstEdge
        + perpendicularEdge.x * perpendicularEdge);
      let secondWords = bitcast<vec3u>(vec3f(
        firstEdge.y * firstEdge.yz + perpendicularEdge.y * perpendicularEdge.yz,
        firstEdge.z * firstEdge.z + perpendicularEdge.z * perpendicularEdge.z));`;function x(e){return`
let pointsIndex = tripletPositionsOffset + 9u * index;
let positionIndex = outputPositionsOffset + 3u * index;
let covarianceIndex = outputCovarianceOffset + 6u * index;
let normalIndex = outputNormalsOffset + 3u * index;
var centre = vec3f(0.0);
var normal = vec3f(0.0);
var covarianceFirst = vec3u(0u);
var covarianceSecond = vec3u(0u);
var code = SPLAT_TRIPLET_INVALID;
let included = ${e?`tripletMask[tripletMaskOffset + index] != 0u`:`true`};
if (included) {
  let first = ${p(`tripletPositions`,`pointsIndex`)};
  let second = ${p(`tripletPositions`,`(pointsIndex + 3u)`)};
  let third = ${p(`tripletPositions`,`(pointsIndex + 6u)`)};
  if (isSplatTripletFinitePoint(first) && isSplatTripletFinitePoint(second)
      && isSplatTripletFinitePoint(third)) {
    let firstEdge = second - first;
    let secondEdge = third - first;
    let plane = getSplatTripletPlane(firstEdge, secondEdge);
    code = plane.code;
    if (code == SPLAT_TRIPLET_VALID) {
      ${y}
      ${b}
      if (isTripletCovarianceUsable(bitcast<vec3f>(firstWords), bitcast<vec3f>(secondWords))) {
        centre = first;
        normal = plane.normal;
        covarianceFirst = firstWords;
        covarianceSecond = secondWords;
      } else {
        code = SPLAT_TRIPLET_INVALID;
      }
    } else if (code == SPLAT_TRIPLET_DEGENERATE) {
      centre = first;
    }
  }
}
invalidRows[invalidRowsOffset + index] = u32(included && code == SPLAT_TRIPLET_INVALID);
outputDegenerate[outputDegenerateOffset + index] = u32(code == SPLAT_TRIPLET_DEGENERATE);
outputValidity[outputValidityOffset + index] = u32(code == SPLAT_TRIPLET_VALID);
${m(`outputPositions`,`positionIndex`,`centre`)}
${m(`outputNormals`,`normalIndex`,`normal`)}
${m(`outputCovariance`,`covarianceIndex`,`covarianceFirst`)}
${m(`outputCovariance`,`(covarianceIndex + 3u)`,`covarianceSecond`)}`}var S=`
${v}

const SPLAT_TRIPLET_MOTION_CENTRE_VALID: u32 = 1u;
const SPLAT_TRIPLET_MOTION_AXES_VALID: u32 = 2u;
const SPLAT_TRIPLET_MOTION_DEGENERATE: u32 = 4u;
const SPLAT_TRIPLET_MOTION_INVALID: u32 = 8u;

struct SplatTripletMotionFrame {
  firstAxis: vec3f,
  secondAxis: vec3f,
  code: u32,
}

struct SplatTripletMotion {
  centreDisplacement: vec3f,
  firstAxisChange: vec3f,
  secondAxisChange: vec3f,
  rowStatus: u32,
}

fn wouldSplatTripletComponentOverflow(first: f32, second: f32) -> bool {
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  let firstMagnitude = firstWord & 0x7fffffffu;
  let secondMagnitude = secondWord & 0x7fffffffu;
  let larger = max(firstMagnitude, secondMagnitude);
  if (larger < 0x7f000000u || ((firstWord ^ secondWord) & 0x80000000u) == 0u) {
    return false;
  }
  // In the top binade the remaining headroom to MAX(f32) is an exact multiple of 2^104.
  // Reject exact results beyond MAX(f32), where rounding up could produce infinity.
  let headroom = f32(0x7f7fffffu - larger) * 0x1p104f;
  return min(firstMagnitude, secondMagnitude) > bitcast<u32>(headroom);
}

fn wouldSplatTripletDifferenceOverflow(first: vec3f, second: vec3f) -> bool {
  return wouldSplatTripletComponentOverflow(first.x, second.x)
    || wouldSplatTripletComponentOverflow(first.y, second.y)
    || wouldSplatTripletComponentOverflow(first.z, second.z);
}

fn getSplatTripletReferenceFrame(centre: vec3f, firstPoint: vec3f, secondPoint: vec3f)
    -> SplatTripletMotionFrame {
  var frame = SplatTripletMotionFrame(vec3f(0.0), vec3f(0.0), SPLAT_TRIPLET_INVALID);
  if (!isSplatTripletFinitePoint(centre) || !isSplatTripletFinitePoint(firstPoint)
      || !isSplatTripletFinitePoint(secondPoint)
      || wouldSplatTripletDifferenceOverflow(firstPoint, centre)
      || wouldSplatTripletDifferenceOverflow(secondPoint, centre)) {
    return frame;
  }
  let firstEdge = firstPoint - centre;
  let secondEdge = secondPoint - centre;
  let plane = getSplatTripletPlane(firstEdge, secondEdge);
  if (plane.code == SPLAT_TRIPLET_DEGENERATE) {
    frame.code = SPLAT_TRIPLET_DEGENERATE;
  } else if (plane.code == SPLAT_TRIPLET_VALID) {
      ${y}
      ${b}
    if (isTripletCovarianceUsable(bitcast<vec3f>(firstWords), bitcast<vec3f>(secondWords))) {
      frame = SplatTripletMotionFrame(firstEdge, perpendicularEdge, SPLAT_TRIPLET_VALID);
    }
  }
  return frame;
}

fn measureSplatTripletMotion(deformedCode: u32, deformedCentre: vec3f, firstPoint: vec3f,
    secondPoint: vec3f, originalCentre: vec3f, original: SplatTripletMotionFrame)
    -> SplatTripletMotion {
  let zero = vec3f(0.0);
  let invalidMotion = SplatTripletMotion(zero, zero, zero, SPLAT_TRIPLET_MOTION_INVALID);
  if (original.code == SPLAT_TRIPLET_INVALID
      || wouldSplatTripletDifferenceOverflow(deformedCentre, originalCentre)) {
    return invalidMotion;
  }
  let displacement = deformedCentre - originalCentre;
  if (deformedCode == SPLAT_TRIPLET_DEGENERATE || original.code == SPLAT_TRIPLET_DEGENERATE) {
    return SplatTripletMotion(displacement, zero, zero,
      SPLAT_TRIPLET_MOTION_CENTRE_VALID | SPLAT_TRIPLET_MOTION_DEGENERATE);
  }
  let firstEdge = firstPoint - deformedCentre;
  let secondEdge = secondPoint - deformedCentre;
  ${y}
  // The projection has at most the second edge's norm, so the bounded axis differences fit.
  return SplatTripletMotion(displacement, firstEdge - original.firstAxis,
    perpendicularEdge - original.secondAxis,
    SPLAT_TRIPLET_MOTION_CENTRE_VALID | SPLAT_TRIPLET_MOTION_AXES_VALID);
}
`;function C(e,t){return`
let pointsIndex = tripletPositionsOffset + 9u * index;
let referenceIndex = referencePositionsOffset + 9u * index;
let motionIndex = motionVectorsOffset + 9u * index;
let motionStatusIndex = motionRowStatusOffset + index;
var motion = SplatTripletMotion(vec3f(0.0), vec3f(0.0), vec3f(0.0), 0u);
if (${e?`tripletMask[tripletMaskOffset + index] != 0u`:`true`} && ${t?`referenceMask[referenceMaskOffset + index] != 0u`:`true`}) {
  motion.rowStatus = SPLAT_TRIPLET_MOTION_INVALID;
  if (motionRowStatus[motionStatusIndex] != 0u) {
    let deformedCode = select(
      select(SPLAT_TRIPLET_INVALID, SPLAT_TRIPLET_DEGENERATE,
        deformedDegenerate[deformedDegenerateOffset + index] != 0u),
      SPLAT_TRIPLET_VALID, deformedValidity[deformedValidityOffset + index] != 0u);
    let deformedCentre = ${p(`tripletPositions`,`pointsIndex`)};
    let originalCentre = ${p(`referencePositions`,`referenceIndex`)};
    if (deformedCode != SPLAT_TRIPLET_INVALID) {
      let original = getSplatTripletReferenceFrame(originalCentre,
        ${p(`referencePositions`,`(referenceIndex + 3u)`)},
        ${p(`referencePositions`,`(referenceIndex + 6u)`)});
      motion = measureSplatTripletMotion(deformedCode, deformedCentre,
        ${p(`tripletPositions`,`(pointsIndex + 3u)`)},
        ${p(`tripletPositions`,`(pointsIndex + 6u)`)}, originalCentre, original);
    }
  }
}
motionRowStatus[motionStatusIndex] = motion.rowStatus;
${m(`motionVectors`,`motionIndex`,`motion.centreDisplacement`)}
${m(`motionVectors`,`(motionIndex + 3u)`,`motion.firstAxisChange`)}
${m(`motionVectors`,`(motionIndex + 6u)`,`motion.secondAxisChange`)}`}function w(e,t,n,i,o){a(n,[i],e,t),o!==void 0&&r(e,t,n,o)}function T(e,t,n){s(e,n,t);let r={};for(let[t,i]of Object.entries(n))s(e,{[t]:i},r),r[t]=i}function E(e,r,a,o,s,l,u){n(r,e,[...Object.values(a),...Object.values(o),...Object.values(s)]),c(e,r,l>0?{...a,...o,...s}:s),l>0&&(i(r,`storage bindings per triplet kernel`,u,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),t(e.device,r,`invalid row scratch`,l*Uint32Array.BYTES_PER_ELEMENT,`reduce the number of splats per batch`))}function D(t,n,r,i,a,o){return e(t,{id:`${n}-copy-identities`,operation:r,invocationCount:i.sourceIds.length,bindings:[{name:`inputMaterialIds`,view:i.materialIds,type:`u32`,access:`read`},{name:`inputSourceIds`,view:i.sourceIds,type:`u32`,access:`read`},{name:`outputMaterialIds`,view:a.materialIds,type:`u32`,access:`read_write`},{name:`outputSourceIds`,view:a.sourceIds,type:`u32`,access:`read_write`},...o?[{name:`referenceSourceIds`,view:o.referenceSourceIds,type:`u32`,access:`read`},{name:`motionRowStatus`,view:o.rowStatus,type:`u32`,access:`read_write`}]:[]],body:`outputMaterialIds[outputMaterialIdsOffset + index] = inputMaterialIds[inputMaterialIdsOffset + index];
outputSourceIds[outputSourceIdsOffset + index] = inputSourceIds[inputSourceIdsOffset + index];${o?`
motionRowStatus[motionRowStatusOffset + index] = u32(inputSourceIds[inputSourceIdsOffset + index]
  == referenceSourceIds[referenceSourceIdsOffset + index]);`:``}`})}export{v as a,x as c,f as d,w as i,_ as l,E as n,g as o,T as r,S as s,D as t,C as u};