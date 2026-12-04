import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{D as a,N as o,O as s,_ as c,j as l,o as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m,i as h,s as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as _}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{c as v,r as y,s as b}from"./fixed-point-accumulator-UHrsJ1AF.js";import{t as x}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as S}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{a as C,p as w,t as T}from"./wgsl-common-BKrfDSni.js";import{d as E,s as D,u as O}from"./wgsl-kernel-nodes-fscJqtt3.js";var k=`
struct RasterizeScaledValue {
  fraction: f32,
  exponent: i32,
}

fn getRasterizeParts(value: f32) -> RasterizeScaledValue {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return RasterizeScaledValue(0.0, 0); }
  let biasedExponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  let leading = i32(firstLeadingBit(significand));
  let fraction = ldexp(f32(significand), -leading);
  return RasterizeScaledValue(select(fraction, -fraction, (bits >> 31u) != 0u),
    i32(max(biasedExponent, 1u)) - 150 + leading);
}
`,A=`
const MEAN_WORDS = 10u;
const WEIGHTED_VALUE_WORDS = 15u;
const MEAN_UNIT = -149i;
const WEIGHTED_VALUE_UNIT = -320i;
`,j=`
fn addRasterizeWideSum(
  base: u32, wordCount: u32, value: f32, exponent: i32, unitExponent: i32
) {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return; }
  let biasedExponent = magnitude >> 23u;
  var significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  var shift = i32(max(biasedExponent, 1u)) - 150 + exponent - unitExponent;
  if (shift < 0) {
    if (shift < -24) { return; }
    // Round below the accumulator's unit, nearest with ties to even.
    let right = u32(-shift);
    let retained = significand >> right;
    let leftover = significand & ((1u << right) - 1u);
    let halfway = 1u << (right - 1u);
    significand = retained + u32(leftover > halfway || (leftover == halfway && (retained & 1u) != 0u));
    shift = 0;
  }
  let firstWord = u32(shift) / 32u;
  let bit = u32(shift) % 32u;
  let lowWord = significand << bit;
  let highWord = (significand >> 1u) >> (31u - bit);
  let negative = (bits >> 31u) != 0u;
  var carry = 0u;
  // Each atomic returns the old word. The carry or borrow applies to the next word regardless
  // of interleaving. Any modular wrap during an encoding cancels by publication.
  for (var word = firstWord; word < wordCount; word += 1u) {
    var segment = 0u;
    if (word == firstWord) {
      segment = lowWord;
    } else if (word == firstWord + 1u) {
      segment = highWord;
    } else if (carry == 0u) {
      break;
    }
    let term = segment + carry;
    carry = u32(term < segment);
    if (term == 0u) { continue; }
    if (negative) {
      let prior = atomicSub(&sums[base + word], term);
      carry += u32(prior < term);
    } else {
      let prior = atomicAdd(&sums[base + word], term);
      carry += u32(prior + term < prior);
    }
  }
}
`,M=`
fn readRasterizeWideSum(base: u32, wordCount: u32, unitExponent: i32) -> RasterizeScaledValue {
  let negative = (sums[base + wordCount - 1u] >> 31u) != 0u;
  var carry = u32(negative);
  var highest = 0u;
  var high = 0u;
  var low = 0u;
  var previous = 0u;
  var earlierNonzero = false;
  var sticky = false;
  for (var word = 0u; word < wordCount; word += 1u) {
    let stored = sums[base + word];
    let magnitude = select(stored, ~stored + carry, negative);
    carry = u32(carry == 1u && magnitude == 0u);
    if (magnitude != 0u) {
      highest = word;
      high = magnitude;
      low = previous;
      sticky = earlierNonzero;
    }
    earlierNonzero = earlierNonzero || previous != 0u;
    previous = magnitude;
  }
  if (high == 0u) { return RasterizeScaledValue(0.0, 0); }
  let leadingBit = i32(firstLeadingBit(high));
  let fraction = getFixedPointFloat(vec3u(low | u32(sticky), high, 0u), -32 - leadingBit);
  return RasterizeScaledValue(select(fraction, -fraction, negative),
    unitExponent + 32 * i32(highest) + leadingBit);
}

fn divideRasterizeSum(
  total: RasterizeScaledValue, denominator: f32, smallest: f32, largest: f32
) -> f32 {
  if (total.fraction == 0.0) { return clamp(0.0, smallest, largest); }
  let quotient = frexp(total.fraction / denominator);
  let exponent = total.exponent + quotient.exp;
  // A rounded quotient can reach the next binade at the extreme of the float32 range.
  if (exponent > 128) { return select(largest, smallest, total.fraction < 0.0); }
  return clamp(ldexp(quotient.fract, exponent), smallest, largest);
}
`,N=`
fn getRasterizeWeight(nearest: f32, distance: f32, power: f32) -> RasterizeScaledValue {
  if (bitcast<u32>(nearest) == bitcast<u32>(distance)) {
    return RasterizeScaledValue(1.0, 0);
  }
  let nearParts = getRasterizeParts(nearest);
  let farParts = getRasterizeParts(distance);
  if (power == 1.0) {
    return RasterizeScaledValue(nearParts.fraction / farParts.fraction,
      nearParts.exponent - farParts.exponent);
  }
  let logRatio = f32(nearParts.exponent - farParts.exponent) +
    log2(nearParts.fraction / farParts.fraction);
  let logWeight = min(0.0, power * logRatio);
  let exponent = floor(logWeight);
  return RasterizeScaledValue(exp2(logWeight - exponent), i32(exponent));
}
`,P=`gpu-pointcloud-rasterize`,F=28,I=6,L=2**17,R=u(4*(F+1)),z=u(12),B=-9999,V=2**-126,H=2**127,U=34028234663852886e22/2;function W(e){return K(P,e,G(P,e.grid))}function G(t,n){e(t,n!=null,`grid must be provided`),c(t,`grid.width`,n.width,1,L),c(t,`grid.height`,n.height,1,L),s(t,`grid cell count`,n.width*n.height,R),e(t,n.pixelInterpretation===`area`||n.pixelInterpretation===`point`,`grid.pixelInterpretation must be 'area' or 'point'`),e(t,Array.isArray(n.affine)&&n.affine.length===6,`grid.affine must contain six coefficients`);let r=Array.from(n.affine);r.forEach((e,n)=>p(t,`grid.affine[${n}]`,e));let i=r.map(Math.fround),[a,o,l,u,d,f]=i,m=a*d-o*u;e(t,m!==0,`grid.affine must be invertible in float32`);let h=[d,-o,-u,a].map(e=>Math.fround(e/m)),[g,_,v,y]=h,b=Math.max(Math.abs(a)+Math.abs(o),Math.abs(u)+Math.abs(d)),x=Math.max(Math.abs(g)+Math.abs(_),Math.abs(v)+Math.abs(y));s(t,`grid.affine condition number`,b*x,32);let S=Math.fround(Math.hypot(g,_)),C=Math.fround(Math.hypot(v,y));return e(t,Math.min(S,C)>=V&&Number.isFinite(Math.max(S,C))&&Number.isFinite(Math.fround(b*(Math.max(n.width,n.height)+1)))&&Math.max(Math.abs(r[2]),Math.abs(r[5]))<=17014117331926443e22,`grid.affine must have normal finite inverse axis norms, finite grid offsets, and an origin within half the float32 range`),Float32Array.of(...i,...h,S,C,Math.sign(m),r[2]-l,r[5]-f)}function K(t,n,r){let i=n.mode??`radius`;e(t,i===`radius`||i===`bin`,`mode must be 'radius' or 'bin'`);let a=n.emptyCellValue??-9999;p(t,`emptyCellValue`,a);let o=r[2],c=r[5],l=r[13],u=r[14];if(i===`bin`)return Float32Array.of(0,1,a,o,c,l,u);let[d,f,,m,h]=r,g=n.radius??Math.max(Math.hypot(d+f,m+h),Math.hypot(d-f,m-h));p(t,`radius`,g,V,H),s(t,`radius projected onto either grid axis in cells`,Math.fround(Math.fround(g)*Math.max(r[10],r[11])),16);let _=n.power??1;return p(t,`power`,_,V,8),Float32Array.of(g,_,a,o,c,l,u)}var q=`
${w}
fn readSetting(word: u32) -> f32 {
  return settings[settingsOffset + word];
}
fn getEmptyCellValue() -> f32 {
  let value = readSetting(2u);
  return select(${O(B)}, value, isFiniteValue(value));
}`,J=`
fn readAffine(word: u32) -> f32 {
  return affine[affineOffset + word];
}
fn getRasterOrigin() -> vec2f {
  return vec2f(readSetting(3u), readSetting(4u));
}
fn getRasterOriginError() -> vec2f {
  return vec2f(readSetting(5u), readSetting(6u));
}
fn getInverseColumn() -> vec2f {
  return vec2f(readAffine(6u), readAffine(7u));
}
fn getInverseRow() -> vec2f {
  return vec2f(readAffine(8u), readAffine(9u));
}
fn getRasterPixel(point: vec2f) -> vec2f {
  // Scaling only large coordinates makes subtraction safe without shrinking small inputs.
  let shift = select(0, -1, any(abs(point) > vec2f(${O(U)})));
  let offset = (ldexp(point, vec2i(shift)) - ldexp(getRasterOrigin(), vec2i(shift))) -
    ldexp(getRasterOriginError(), vec2i(shift));
  let pixel = vec2f(dot(getInverseColumn(), offset), dot(getInverseRow(), offset));
  return ldexp(pixel, vec2i(-shift));
}
fn getRadiusReach(radius: f32) -> vec2f {
  return radius * vec2f(readAffine(10u), readAffine(11u));
}
`,Y=`
${x}
${S}

struct RasterizeDisplacement {
  delta: vec2f,
  error: vec2f,
  termScale: vec2f,
  shift: vec2i,
}

struct RasterizeComponent {
  delta: f32,
  error: f32,
  termScale: f32,
}

// Keep the low word of the affine centre before subtracting native point coordinates.
fn getRasterDisplacementComponent(
  coordinate: f32, origin: f32, originError: f32,
  columnScale: f32, rowScale: f32, pixel: vec2f, retainResiduals: bool
) -> RasterizeComponent {
  let columnTerm = columnScale * pixel.x;
  let rowTerm = rowScale * pixel.y;
  let linear = columnTerm + rowTerm;
  let centre = origin + linear;
  let delta = coordinate - centre;
  let termScale = max(max(abs(columnTerm), abs(rowTerm)), max(abs(origin), abs(coordinate)));
  if (!retainResiduals && abs(delta) > termScale * 0.000001) {
    return RasterizeComponent(delta, 0.0, termScale);
  }

  let centreError = getAdditionRoundingError(origin, linear, centre) + originError;
  let linearError = getAdditionRoundingError(columnTerm, rowTerm, linear);
  let productError = getMultiplicationRoundingError(columnScale, pixel.x, columnTerm) +
    getMultiplicationRoundingError(rowScale, pixel.y, rowTerm);
  let linearCorrection = linearError + productError;
  let originCorrected = delta - centreError;
  let corrected = originCorrected - linearCorrection;
  let error = getAdditionRoundingError(coordinate, -centre, delta) +
    getAdditionRoundingError(delta, -centreError, originCorrected) +
    getAdditionRoundingError(originCorrected, -linearCorrection, corrected);
  return RasterizeComponent(corrected, error, termScale);
}

fn getRasterDisplacement(
  point: vec2f, pixel: vec2f, retainResiduals: bool
) -> RasterizeDisplacement {
  let origin = getRasterOrigin();
  let columnAxis = vec2f(readAffine(0u), readAffine(3u));
  let rowAxis = vec2f(readAffine(1u), readAffine(4u));
  let linearMagnitude = abs(columnAxis * pixel.x) + abs(rowAxis * pixel.y);
  // If needed, quarter all world terms exactly before adding them. The shifted sum of the
  // point, the origin, and the largest supported local grid offset is within float32.
  let danger = max(max(abs(point), abs(origin)), linearMagnitude);
  let shift = select(vec2i(0), vec2i(-2),
    danger > vec2f(${O(U/2)}));
  let scaledPoint = ldexp(point, shift);
  let scaledOrigin = ldexp(origin, shift);
  let scaledOriginError = ldexp(getRasterOriginError(), shift);
  let scaledColumn = ldexp(columnAxis, shift);
  let scaledRow = ldexp(rowAxis, shift);
  let horizontal = getRasterDisplacementComponent(
    scaledPoint.x, scaledOrigin.x, scaledOriginError.x,
    scaledColumn.x, scaledRow.x, pixel, retainResiduals);
  let vertical = getRasterDisplacementComponent(
    scaledPoint.y, scaledOrigin.y, scaledOriginError.y,
    scaledColumn.y, scaledRow.y, pixel, retainResiduals);
  return RasterizeDisplacement(vec2f(horizontal.delta, vertical.delta),
    vec2f(horizontal.error, vertical.error), vec2f(horizontal.termScale, vertical.termScale), shift);
}
`,X=`
fn isBeforeRasterEdge(point: vec2f, edge: vec2f, columnEdge: bool) -> bool {
  // The two displacement components can cancel in the signed edge test even when
  // neither is close to zero. Keep their residuals until after forming the determinant.
  let displacement = getRasterDisplacement(point, edge, true);
  let normal = select(vec2f(-readAffine(3u), readAffine(0u)),
    vec2f(readAffine(4u), -readAffine(1u)), columnEdge);
  let direction = readAffine(12u);
  if (normal.y == 0.0) {
    return (displacement.delta.x + displacement.error.x) * sign(normal.x) * direction < 0.0;
  }
  if (normal.x == 0.0) {
    return (displacement.delta.y + displacement.error.y) * sign(normal.y) * direction < 0.0;
  }
  let commonShift = min(displacement.shift.x, displacement.shift.y);
  let delta = ldexp(displacement.delta, vec2i(commonShift) - displacement.shift);
  let error = ldexp(displacement.error, vec2i(commonShift) - displacement.shift);
  let extent = max(max(abs(delta.x), abs(delta.y)), max(abs(error.x), abs(error.y)));
  if (extent == 0.0) { return false; }
  let displacementExponent = frexp(extent).exp;
  let normalExponent = frexp(max(abs(normal.x), abs(normal.y))).exp;
  let scaledDelta = ldexp(delta, vec2i(-displacementExponent));
  let scaledNormal = ldexp(normal, vec2i(-normalExponent));
  let products = scaledDelta * scaledNormal;
  let side = products.x + products.y;
  if (abs(side) > (abs(products.x) + abs(products.y)) * 0.000001 +
      ldexp(max(abs(error.x), abs(error.y)), -displacementExponent) * 2.0) {
    return side * direction < 0.0;
  }
  let productError = getMultiplicationRoundingError(scaledDelta.x, scaledNormal.x, products.x) +
    getMultiplicationRoundingError(scaledDelta.y, scaledNormal.y, products.y);
  let correction = getAdditionRoundingError(products.x, products.y, side) + productError +
    dot(ldexp(error, vec2i(-displacementExponent)), scaledNormal);
  return (side + correction) * direction < 0.0;
}

fn getRasterBin(point: vec2f, corner: vec2f) -> vec2i {
  let estimated = floor(corner);
  let lower = estimated + vec2f(CENTRE_SHIFT - 0.5);
  var location = vec2i(estimated);
  // The inverse is only a candidate. Check both forward edges before accepting its pixel.
  if (isBeforeRasterEdge(point, lower, true)) {
    location.x -= 1;
  } else if (!isBeforeRasterEdge(point, lower + vec2f(1.0, 0.0), true)) {
    location.x += 1;
  }
  if (isBeforeRasterEdge(point, lower, false)) {
    location.y -= 1;
  } else if (!isBeforeRasterEdge(point, lower + vec2f(0.0, 1.0), false)) {
    location.y += 1;
  }
  return location;
}
`,ee=`
fn scaleRasterDisplacementTerm(value: f32, shift: i32) -> f32 {
  let parts = getRasterizeParts(value);
  if (parts.fraction == 0.0) { return 0.0; }
  return ldexp(parts.fraction, parts.exponent + shift);
}

// Evaluate the cancellation against the boundary in squared units, using an exact
// binary scale so the products are bounded independently of the world-coordinate scale.
fn isInsideRasterRadius(displacement: RasterizeDisplacement, radius: f32) -> bool {
  // Decode before scaling so a radius of 2^127 uses a unit significand. The only
  // powers applied to the displacement are the differences between its exponent and
  // the radius exponent, even when the two world coordinates are close to float32 max.
  let radiusParts = getRasterizeParts(radius);
  let shift = -vec2i(radiusParts.exponent) - displacement.shift;
  let delta = vec2f(scaleRasterDisplacementTerm(displacement.delta.x, shift.x),
    scaleRasterDisplacementTerm(displacement.delta.y, shift.y));
  let error = vec2f(scaleRasterDisplacementTerm(displacement.error.x, shift.x),
    scaleRasterDisplacementTerm(displacement.error.y, shift.y));
  let scaledRadius = radiusParts.fraction;
  // A component with zero residual already certifies exclusion if it reaches the
  // radius. A nonzero residual still needs the compensated squared comparison.
  if ((displacement.error.x == 0.0 && abs(delta.x) >= scaledRadius) ||
      (displacement.error.y == 0.0 && abs(delta.y) >= scaledRadius)) { return false; }
  let squares = delta * delta;
  let boundary = scaledRadius * scaledRadius;
  // Subtract the boundary from the larger square first to preserve a small second square.
  let larger = max(squares.x, squares.y);
  let smaller = min(squares.x, squares.y);
  let difference = larger - boundary;
  let score = difference + smaller;
  let squareError = getMultiplicationRoundingError(delta.x, delta.x, squares.x) +
    getMultiplicationRoundingError(delta.y, delta.y, squares.y) -
    getMultiplicationRoundingError(scaledRadius, scaledRadius, boundary);
  let additionError = getAdditionRoundingError(larger, -boundary, difference) +
    getAdditionRoundingError(difference, smaller, score);
  let displacementError = 2.0 * dot(delta, error) + dot(error, error);
  return score + (squareError + additionError + displacementError) < 0.0;
}

fn getRasterDistance(delta: vec2f, magnitude: f32) -> f32 {
  // Axial distances are the exactly representable displacement magnitude.
  if (min(abs(delta.x), abs(delta.y)) == 0.0) { return magnitude; }
  // Normalize with exponent differences. Dividing by a world-space magnitude above
  // 2^126 can lower to a subnormal reciprocal that flushes to zero before the norm.
  let exponent = getRasterizeParts(magnitude).exponent;
  let scaledDelta = vec2f(scaleRasterDisplacementTerm(delta.x, -exponent),
    scaleRasterDisplacementTerm(delta.y, -exponent));
  return ldexp(length(scaledDelta), exponent);
}
`;function te(e){let t=O(V),n=O(H);return`
fn hasRasterizeSettings() -> bool {
  if (!isFiniteValue(readSetting(2u)) || !isFiniteValue(readSetting(3u)) ||
      !isFiniteValue(readSetting(4u)) ||
      !isFiniteValue(readSetting(5u)) || !isFiniteValue(readSetting(6u)) ||
      any(abs(getRasterOriginError()) > abs(getRasterOrigin()) * 5.960464477539063e-8) ||
      any(abs(getRasterOrigin()) > vec2f(${O(U)}))) {
    return false;
  }
  ${e===`radius`?`let radius = readSetting(0u);
  let power = readSetting(1u);
  return isFiniteValue(radius) && radius >= ${t} && radius <= ${n} &&
    isFiniteValue(power) && power >= ${t} && power <= 8.0 &&
    all(getRadiusReach(radius) <= vec2f(MAXIMUM_RADIUS_CELLS));`:`return true;`}
}
`}var Z=`
// One population record: count, ordered min and max, nearest positive distance, first exact row.
const POPULATION_WORDS = 5u;
const CELL_COUNT_WORD = 0u;
const MINIMUM_WORD = 1u;
const MAXIMUM_WORD = 2u;
const NEAREST_DISTANCE_WORD = 3u;
const EXACT_ROW_WORD = 4u;
const NO_ROW = 0xffffffffu;

// Weight, raw value and weighted value each occupy their own group of cell accumulators.
// The final section contains the decoded float32 means.
const SUM_WORDS = ${F}u;

// Two 96-bit sums: normalized centred residual and its square.
const DEVIATION_WORDS = ${I}u;
`,Q=`
${T}
${y}
fn getMinimum(cell: u32) -> f32 {
  return decodeOrderedKey(population[populationOffset + POPULATION_WORDS * cell + MINIMUM_WORD]);
}
fn getMaximum(cell: u32) -> f32 {
  return decodeOrderedKey(population[populationOffset + POPULATION_WORDS * cell + MAXIMUM_WORD]);
}
fn getValueExponent(cell: u32) -> i32 {
  let exponent = max(getFixedPointExponentBits(getMinimum(cell)), getFixedPointExponentBits(getMaximum(cell)));
  return i32(max(exponent, 1u)) - 127;
}
`;function $(e,t=!1){return`
${t?`cellRows[cellRowsOffset + index] = NO_ROW;
`:``}if (!hasRasterizeSettings()) { return; }
${e.mask?`if (mask[maskOffset + index] == 0u) { return; }`:``}
let positionBase = positionsOffset + 3u * index;
let point = vec2f(positions[positionBase], positions[positionBase + 1u]);
let value = ${e.values?`inputValues[inputValuesOffset + index]`:`positions[positionBase + 2u]`};
if (!isFiniteValue(point.x) || !isFiniteValue(point.y) || !isFiniteValue(value)) { return; }

let pixel = getRasterPixel(point);
if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y)) { return; }
let dimensions = vec2f(f32(GRID_WIDTH), f32(GRID_HEIGHT));
${e.mode===`bin`?`// Convert native affine coordinates to half-open pixel-corner coordinates.
let corner = pixel + vec2f(0.5 - CENTRE_SHIFT);
// Allow one pixel of slack on both ends for inverse rounding at boundary edges.
if (any(corner < vec2f(-1.0)) || any(corner >= dimensions + vec2f(1.0))) { return; }
let location = getRasterBin(point, corner);
if (any(location < vec2i(0)) || any(vec2u(location) >= vec2u(GRID_WIDTH, GRID_HEIGHT))) { return; }
${t?`let cellRow = u32(location.y) * GRID_WIDTH + u32(location.x);
cellRows[cellRowsOffset + index] = cellRow;
addObservation(cellRow, index, value, 0.0);`:`addObservation(u32(location.y) * GRID_WIDTH + u32(location.x), index, value, 0.0);`}`:`let radius = readSetting(0u);
let reach = getRadiusReach(radius);
let centred = pixel - vec2f(CENTRE_SHIFT);
let padding = vec2f(1.0);
let lower = max(floor(centred - reach - padding), vec2f(0.0));
let upper = min(ceil(centred + reach + padding), dimensions - vec2f(1.0));
if (any(lower > upper)) { return; }
let first = vec2u(lower);
let last = vec2u(upper);

// The extra four cells cover rounding and the one-cell padding at either end.
// At most (2 * MAXIMUM_RADIUS_CELLS + 5)^2 candidates per input point.
for (var rowOffset = 0u; rowOffset < MAXIMUM_STENCIL_WIDTH; rowOffset += 1u) {
  let row = first.y + rowOffset;
  if (row > last.y) { break; }
  for (var columnOffset = 0u; columnOffset < MAXIMUM_STENCIL_WIDTH; columnOffset += 1u) {
    let column = first.x + columnOffset;
    if (column > last.x) { break; }
    let centre = vec2f(f32(column), f32(row)) + vec2f(CENTRE_SHIFT);
    let displacement = getRasterDisplacement(point, centre, false);
    let restoreLimit = select(
      vec2f(${O(2*U)}),
      vec2f(${O(U/2)}),
      displacement.shift < vec2i(0));
    if (any(abs(displacement.delta) > restoreLimit)) { continue; }
    let delta = ldexp(displacement.delta, -displacement.shift);
    let magnitude = max(abs(delta.x), abs(delta.y));
    // Bound the error of the affine subtraction and the rounded norm before falling back.
    let scales = ldexp(displacement.termScale * 0.000002, -displacement.shift);
    let tolerance = max(radius * 0.000002, max(scales.x, scales.y));
    if (magnitude - radius > tolerance) { continue; }
    var distance = getRasterDistance(delta, magnitude);
    if (abs(distance - radius) <= tolerance) {
      let refinedDisplacement = getRasterDisplacement(point, centre, true);
      let corrected = ldexp(refinedDisplacement.delta + refinedDisplacement.error, -refinedDisplacement.shift);
      let correctedMagnitude = max(abs(corrected.x), abs(corrected.y));
      // A large affine origin can make the first filter inconclusive far outside a small radius.
      if (correctedMagnitude * 0.5 > radius || !isInsideRasterRadius(refinedDisplacement, radius)) { continue; }
      distance = getRasterDistance(corrected, correctedMagnitude);
    } else if (distance >= radius) {
      continue;
    }
    addObservation(row * GRID_WIDTH + column, index, value, distance);
  }
}`}`}function ne(e,t){let{id:r,grid:i,mode:a,positions:o,values:s,mask:c,output:l}=t,u=i.width*i.height,d=g(e,`${r}-affine`,t.gridValues),f=g(e,`${r}-settings`,t.parameterValues),p=n(e,`${r}-population`,`uint32`,5*u),m=n(e,`${r}-sums`,`uint32`,(F+1)*u),h=n(e,`${r}-deviations`,`uint32`,I*u),_=[...d.nodes,...f.nodes],y=E,x=y(`settings`,f.parameters),S=y(`affine`,d.parameters),w=y(`population`,p),T=`
${q}
${J}
const MAXIMUM_RADIUS_CELLS = 16.0;
${te(a)}
`,O=v(o.length),P=`
const WEIGHT_UNIT = ${1+O-95}i;
const RESIDUAL_UNIT = ${2+O-95}i;
const SQUARE_UNIT = ${4+O-95}i;
`,L=`
${A}
fn getWeightBase(cell: u32) -> u32 {
  return sumsOffset + 3u * cell;
}
fn getMeanBase(cell: u32) -> u32 {
  return sumsOffset + 3u * ${u}u + MEAN_WORDS * cell;
}
fn getWeightedValueBase(cell: u32) -> u32 {
  return sumsOffset + (3u + MEAN_WORDS) * ${u}u + WEIGHTED_VALUE_WORDS * cell;
}
fn getDecodedMeanWord(cell: u32) -> u32 {
  return sumsOffset + SUM_WORDS * ${u}u + cell;
}
`,R=l.status?.complete;_.push(D(e,{id:`${r}-clear`,operation:`pointcloud-rasterize`,bindings:[y(`population`,p,`read_write`),y(`sums`,m,`read_write`),y(`deviations`,h,`read_write`),...R?[x,S,y(`complete`,R,`read_write`)]:[]],invocationCount:u,declarations:`${Z}${R?T:``}`,body:`
let base = populationOffset + POPULATION_WORDS * index;
population[base + CELL_COUNT_WORD] = 0u;
population[base + MINIMUM_WORD] = 0xffffffffu;
population[base + MAXIMUM_WORD] = 0u;
population[base + NEAREST_DISTANCE_WORD] = 0x7f7fffffu;
population[base + EXACT_ROW_WORD] = NO_ROW;
for (var word = 0u; word < SUM_WORDS; word += 1u) {
  sums[sumsOffset + SUM_WORDS * index + word] = 0u;
}
sums[sumsOffset + SUM_WORDS * ${u}u + index] = 0u;
for (var word = 0u; word < DEVIATION_WORDS; word += 1u) {
  deviations[deviationsOffset + DEVIATION_WORDS * index + word] = 0u;
}
${R?`if (index == 0u) { complete[completeOffset] = u32(hasRasterizeSettings()); }`:``}
`}));let z=o.length>0,B=[y(`positions`,o),...s?[y(`inputValues`,s)]:[],...c?[y(`mask`,c)]:[],x,S],V=`
${T}
${Z}
const GRID_WIDTH = ${i.width}u;
const GRID_HEIGHT = ${i.height}u;
const CENTRE_SHIFT = ${i.pixelInterpretation===`area`?`0.5`:`0.0`};
const MAXIMUM_STENCIL_WIDTH = 37u;
${Y}
${k}
${a===`bin`?X:ee}
`,H=$(t);return z&&_.push(D(e,{id:`${r}-population`,operation:`pointcloud-rasterize`,bindings:[...B,y(`population`,p,`atomic`),...l.cellRows?[y(`cellRows`,l.cellRows,`read_write`)]:[]],invocationCount:o.length,declarations:`
${V}
${C}
fn addObservation(cell: u32, rowIndex: u32, value: f32, distance: f32) {
  let base = populationOffset + POPULATION_WORDS * cell;
  atomicAdd(&population[base + CELL_COUNT_WORD], 1u);
  atomicMin(&population[base + MINIMUM_WORD], getOrderedKey(value));
  atomicMax(&population[base + MAXIMUM_WORD], getOrderedKey(value));
  if (distance == 0.0) {
    atomicMin(&population[base + EXACT_ROW_WORD], rowIndex);
  } else {
    atomicMin(&population[base + NEAREST_DISTANCE_WORD], bitcast<u32>(distance));
  }
}
`,body:l.cellRows?$(t,!0):H}),D(e,{id:`${r}-sums`,operation:`pointcloud-rasterize`,bindings:[...B,w,y(`sums`,m,`atomic`)],invocationCount:o.length,declarations:`
${V}
${Q}
${P}
${L}
${b(`sums`)}
${j}
${N}
fn addObservation(cell: u32, rowIndex: u32, value: f32, distance: f32) {
  let base = populationOffset + POPULATION_WORDS * cell;
  addRasterizeWideSum(getMeanBase(cell), MEAN_WORDS, value, 0, MEAN_UNIT);
  if (population[base + EXACT_ROW_WORD] == NO_ROW) {
    let nearest = bitcast<f32>(population[base + NEAREST_DISTANCE_WORD]);
    let weight = getRasterizeWeight(nearest, distance, readSetting(1u));
    let valueParts = getRasterizeParts(value);
    // Accumulate both words of the fraction product before cancellation.
    let product = weight.fraction * valueParts.fraction;
    let productError = getMultiplicationRoundingError(weight.fraction, valueParts.fraction, product);
    let productExponent = weight.exponent + valueParts.exponent;
    let weightedValueBase = getWeightedValueBase(cell);
    addRasterizeWideSum(weightedValueBase, WEIGHTED_VALUE_WORDS, product,
      productExponent, WEIGHTED_VALUE_UNIT);
    addRasterizeWideSum(weightedValueBase, WEIGHTED_VALUE_WORDS, productError,
      productExponent, WEIGHTED_VALUE_UNIT);
    // Put the exponent into the fixed-point unit instead of forming a tiny f32 weight.
    addFixedPointToSums(cell, quantizeFixedPoint(weight.fraction, WEIGHT_UNIT - weight.exponent));
  }
}
`,body:H})),_.push(D(e,{id:`${r}-centre`,operation:`pointcloud-rasterize`,bindings:[w,y(`sums`,m,`read_write`),x,y(`pointCount`,l.pointCount,`read_write`),y(`minimum`,l.minimum,`read_write`),y(`maximum`,l.maximum,`read_write`),y(`validity`,l.validity,`read_write`)],invocationCount:u,declarations:`
${q}
${Z}
${Q}
${L}
${k}
${M}`,body:`
let count = population[populationOffset + POPULATION_WORDS * index + CELL_COUNT_WORD];
pointCount[pointCountOffset + index] = count;
validity[validityOffset + index] = u32(count > 0u);
if (count == 0u) {
  let emptyValue = getEmptyCellValue();
  minimum[minimumOffset + index] = emptyValue;
  maximum[maximumOffset + index] = emptyValue;
  return;
}
let smallest = getMinimum(index);
let largest = getMaximum(index);
minimum[minimumOffset + index] = smallest;
maximum[maximumOffset + index] = largest;
let total = readRasterizeWideSum(getMeanBase(index), MEAN_WORDS, MEAN_UNIT);
let meanValue = divideRasterizeSum(total, f32(count), smallest, largest);
sums[getDecodedMeanWord(index)] = bitcast<u32>(meanValue);
`})),z&&_.push(D(e,{id:`${r}-deviations`,operation:`pointcloud-rasterize`,bindings:[...B,w,y(`sums`,m),y(`deviations`,h,`atomic`)],invocationCount:o.length,declarations:`
${V}
${Q}
${P}
${L}
${b(`deviations`)}
fn addObservation(cell: u32, rowIndex: u32, value: f32, distance: f32) {
  let exponent = getValueExponent(cell);
  let meanValue = bitcast<f32>(sums[getDecodedMeanWord(cell)]);
  let residual = ldexp(value, -exponent) - ldexp(meanValue, -exponent);
  addFixedPointToDeviations(2u * cell, quantizeFixedPoint(residual, RESIDUAL_UNIT));
  addFixedPointToDeviations(2u * cell + 1u, quantizeFixedPoint(residual * residual, SQUARE_UNIT));
}
`,body:H})),_.push(D(e,{id:`${r}-publish`,operation:`pointcloud-rasterize`,bindings:[w,y(`sums`,m),y(`deviations`,h),x,...z?[s?y(`inputValues`,s):y(`positions`,o)]:[],y(`mean`,l.mean,`read_write`),y(`standardDeviation`,l.standardDeviation,`read_write`),y(`idw`,l.idw,`read_write`)],invocationCount:u,declarations:`
${q}
${Z}
${Q}
${P}
${L}
${k}
${M}
fn readDeviationSum(cell: u32, word: u32, unitExponent: i32) -> f32 {
  let base = deviationsOffset + DEVIATION_WORDS * cell + word;
  return getFixedPointFloat(vec3u(deviations[base], deviations[base + 1u], deviations[base + 2u]), unitExponent);
}
`,body:`
let base = populationOffset + POPULATION_WORDS * index;
let count = population[base + CELL_COUNT_WORD];
if (count == 0u) {
  let emptyValue = getEmptyCellValue();
  mean[meanOffset + index] = emptyValue;
  standardDeviation[standardDeviationOffset + index] = emptyValue;
  idw[idwOffset + index] = emptyValue;
  return;
}
let smallest = getMinimum(index);
let largest = getMaximum(index);
if (smallest == largest) {
  mean[meanOffset + index] = smallest;
  standardDeviation[standardDeviationOffset + index] = 0.0;
} else {
  let exponent = getValueExponent(index);
  let normalizedMinimum = ldexp(smallest, -exponent);
  let normalizedMaximum = ldexp(largest, -exponent);
  let residualMean = readDeviationSum(index, 0u, RESIDUAL_UNIT) / f32(count);
  let squaredResidualMean = readDeviationSum(index, 3u, SQUARE_UNIT) / f32(count);
  // Correct for the rounded centre, then take the population standard deviation.
  let deviation = sqrt(max(0.0, squaredResidualMean - residualMean * residualMean));
  mean[meanOffset + index] = bitcast<f32>(sums[getDecodedMeanWord(index)]);
  standardDeviation[standardDeviationOffset + index] =
    ldexp(min(deviation, max(abs(normalizedMinimum), abs(normalizedMaximum))), exponent);
}

${z?`let exactRow = population[base + EXACT_ROW_WORD];
if (exactRow != NO_ROW) {
  idw[idwOffset + index] = ${s?`inputValues[inputValuesOffset + exactRow]`:`positions[positionsOffset + 3u * exactRow + 2u]`};
  return;
}`:``}
if (smallest == largest) {
  idw[idwOffset + index] = smallest;
  return;
}
let weightBase = getWeightBase(index);
let weightTotal = getFixedPointFloat(
  vec3u(sums[weightBase], sums[weightBase + 1u], sums[weightBase + 2u]), WEIGHT_UNIT);
let weightedValue = readRasterizeWideSum(getWeightedValueBase(index), WEIGHTED_VALUE_WORDS, WEIGHTED_VALUE_UNIT);
idw[idwOffset + index] = divideRasterizeSum(weightedValue, weightTotal, smallest, largest);
`})),_}var re=[[`pointCount`,`uint32`],[`minimum`,`float32`],[`maximum`,`float32`],[`mean`,`float32`],[`standardDeviation`,`float32`],[`idw`,`float32`],[`validity`,`uint32`]],ie=class{id;spatialContext;estimatedCommandNodeCount;props;gridValues;parameterValues;constructor(n){let a=r(n,[`id`,`spatialContext`,`cellSizeMode`,`grid`,`mode`,`positions`,`values`,`mask`,`radius`,`power`,`emptyCellValue`,`parameters`,`output`]);this.id=a.id??`gpu-pointcloud-rasterize`;let s=this.id,u={id:s,contributor:`GPUPointCloudRasterize`};e(s,a.grid!=null,`grid must be provided`),e(s,a.output!=null,`output must be provided`);let p=r(a.grid,[`width`,`height`,`affine`,`pixelInterpretation`]),m=Object.freeze({...p,affine:Array.isArray(p.affine)?Object.freeze([...p.affine]):p.affine}),g=r(a.output,[`pointCount`,`minimum`,`maximum`,`mean`,`standardDeviation`,`idw`,`validity`,`cellRows`,`status`]);e(s,g.status!==null,`output.status must be a record`);let _=Object.freeze({...g,status:g.status&&i(s,g.status,[`complete`])}),v=Object.freeze({...a,grid:m,output:_,mode:a.mode??`radius`});this.props=v,this.spatialContext=t(s,a.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(s,a.cellSizeMode===void 0||a.cellSizeMode===`uniform`,`cellSizeMode must be 'uniform' for radius in planar units`),this.gridValues=G(s,m),e(s,v.mode===`radius`||v.mode===`bin`,`mode must be 'radius' or 'bin'`),v.parameters!==void 0&&(e(s,v.radius===void 0&&v.power===void 0&&v.emptyCellValue===void 0,`parameters must be supplied without inline radius, power or emptyCellValue`),l(v.parameters,[`float32`],u,`parameters`),o(s,`parameters`,v.parameters,7)),this.parameterValues=v.parameters??K(s,v,this.gridValues),l(v.positions,[`float32x3`],u,`positions`);for(let[t,n,r]of[[`values`,v.values,`float32`],[`mask`,v.mask,`uint32`]])n!==void 0&&(l(n,[r],u,t),e(s,n.length===v.positions.length,`${t} must have exactly positions.length rows`));c(s,`positions.length`,v.positions.length,0,z);let y=m.width*m.height;for(let[t,n]of re){let r=_[t];l(r,[n],u,`output.${t}`),e(s,r.length>=y,`output.${t} must have at least ${y} rows`)}_.cellRows!==void 0&&(e(s,v.mode===`bin`,`output.cellRows requires mode 'bin'`),l(_.cellRows,[`uint32`],u,`output.cellRows`),o(s,`output.cellRows`,_.cellRows,v.positions.length)),_.status?.complete!==void 0&&(l(_.status.complete,[`uint32`],u,`output.status.complete`),e(s,_.status.complete.length===1,`output.status.complete must have exactly one row`));let b=this.getOutputViews();h(s,b),f(s,b,this.getInputViews()),this.estimatedCommandNodeCount=8,d(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{grid:t,mode:n,positions:r,values:i,mask:o,output:s}=this.props,c=this.getInputViews(),l=this.getOutputViews();a(this.id,e,[...Object.values(c),...Object.values(l)]),m(e,this.id,{...c,...l,"output.cellRows":r.length?s.cellRows:void 0});let u=t.width*t.height;return _(e,this.id,{"cell population":u*4*5,"cell sums":u*4*(F+1),"cell deviations":u*4*I}),ne(e,{id:this.id,grid:t,mode:n,positions:r,values:i,mask:o,output:s,gridValues:this.gridValues,parameterValues:this.parameterValues})}getInputViews(){let{positions:e,values:t,mask:n,parameters:r}=this.props;return{positions:e,values:t,mask:n,parameters:r}}getOutputViews(){let{output:e}=this.props;return{"output.pointCount":e.pointCount,"output.minimum":e.minimum,"output.maximum":e.maximum,"output.mean":e.mean,"output.standardDeviation":e.standardDeviation,"output.idw":e.idw,"output.validity":e.validity,"output.cellRows":e.cellRows,"output.status.complete":e.status?.complete}}};export{W as n,G as r,ie as t};