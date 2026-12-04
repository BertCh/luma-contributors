import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-output-validation-j0DABPkV.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{n as o,t as s}from"./study-window-BV5H7ru0.js";import{s as c,t as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{C as d,D as f,_ as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as h}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as g}from"./exact-geometry-wgsl-CRlROAfp.js";import{a as _,n as v,o as y}from"./study-window-wgsl-b-lhXA3-.js";import{d as b,h as x,p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{n as w}from"./spatial-distance-compare-wgsl-Dg_8yqKc.js";import{t as T}from"./polygon-overlap-metric-Bydqa0Sq.js";import{t as E}from"./scaled-quotient-wgsl-UDyhQag6.js";import{n as D,t as O}from"./point-process-utils-BGEM_7jZ.js";import{t as k}from"./gpu-study-window-preparation-DK41b-i8.js";import{n as A}from"./define-run-CmSjKmXo.js";import{n as j}from"./inputs-whB07slW.js";import{d as M,s as N}from"./pointer-overlay-BrluZLp7.js";import{o as P}from"./interpolation-B80_wH1o.js";import{hm as F}from"./entry-preview-BpX85BBF.js";var I=`
${w}

fn getIsotropicPairDistance(displacement: vec2f) -> f32 {
  let scale = max(abs(displacement.x), abs(displacement.y));
  if (scale == 0.0 || !isFiniteFloat(scale)) { return scale; }
  if (scale >= ${2**-60}f && scale <= ${2**60}f) { return length(displacement); }
  return scale * length(displacement / scale);
}

fn isIsotropicPairWithinRadius(
  first: vec2f, second: vec2f, separation: f32, radius: f32
) -> bool {
  // The filter includes coordinate subtraction error. Restrict it to the normal
  // squared-distance range and decide ambiguous comparisons from the original words.
  let magnitude = max(max(abs(first), abs(second)), vec2f(radius));
  let scale = max(magnitude.x, magnitude.y);
  let error = scale * 0.000003814697265625;
  if (scale >= ${2**-50}f && scale <= ${2**59}f &&
      isFiniteFloat(separation) && abs(separation - radius) > error) {
    return separation < radius;
  }
  let deltaX = spatialSubtract(spatialInteger(second.x), spatialInteger(first.x));
  let deltaY = spatialSubtract(spatialInteger(second.y), spatialInteger(first.y));
  let squaredDistance = spatialAdd(spatialMultiply(deltaX, deltaX), spatialMultiply(deltaY, deltaY));
  let exactRadius = spatialInteger(radius);
  return spatialCompareMagnitude(squaredDistance, spatialMultiply(exactRadius, exactRadius)) <= 0i;
}

fn getIsotropicPairWeight(
  first: vec2f, second: vec2f, separation: f32, firstIntensity: f32, secondIntensity: f32
) -> f32 {
  let flags = u32(studyWindowSummaryValue(${s.flags}u));
  if ((flags & 1u) != 0u ||
      !isFiniteFloat(separation)) { return -4.0; }
  // Distinct coincident events have full weight at distance zero.
  var firstFraction = 1.0;
  var secondFraction = 1.0;
  if (separation > 0.0) {
    firstFraction = getStudyWindowCircleFraction(first, separation);
    secondFraction = getStudyWindowCircleFraction(second, separation);
  }
  if (!(firstFraction > 0.0 && secondFraction > 0.0) ||
      !isFiniteFloat(firstFraction) || !isFiniteFloat(secondFraction)) { return -4.0; }
  // 1/f + 1/g = (1 + min(f,g) / max(f,g)) / min(f,g). Apply the area and both
  // intensities to this combined weight before restoring its float32 exponent.
  let minimumFraction = min(firstFraction, secondFraction);
  let numerator = 1.0 + minimumFraction / max(firstFraction, secondFraction);
  let areaParts = frexp(studyWindowSummaryValue(${s.area}u));
  let firstParts = frexp(firstIntensity);
  let secondParts = frexp(secondIntensity);
  let fractionParts = frexp(minimumFraction);
  let quotient = frexp(numerator /
    (areaParts.fract * firstParts.fract * secondParts.fract * fractionParts.fract));
  let exponent = quotient.exp - areaParts.exp - firstParts.exp - secondParts.exp - fractionParts.exp;
  // A normalized mantissa times 2^-148 can reach the smallest positive float32.
  if (exponent > 128i || exponent < -148i) { return -4.0; }
  let weight = ldexp(quotient.fract, exponent);
  return select(-4.0, weight, weight > 0.0 && isFiniteFloat(weight));
}
`;function L(e,t){return`
${T}
fn overlapTriangle(first: vec2f, second: vec2f, shift: vec2f, third: vec2f, fourth: vec2f) -> f32 {
  var polygon: array<vec2f, 8>;
  var clipped: array<vec2f, 8>;
  polygon[0] = vec2f(0.0); polygon[1] = first; polygon[2] = second;
  var count = 3u;
  let clip = array<vec2f, 3>(shift, shift + third, shift + fourth);
  for (var edge = 0u; edge < 3u; edge++) {
    let start = clip[edge]; let finish = clip[(edge + 1u) % 3u];
    var nextCount = 0u;
    for (var vertex = 0u; vertex < count; vertex++) {
      let previous = polygon[(vertex + count - 1u) % count];
      let current = polygon[vertex];
      let previousSign = orientSign(start, finish, previous);
      let currentSign = orientSign(start, finish, current);
      if (previousSign == 2i || currentSign == 2i) { return -1.0; }
      if ((previousSign < 0i) != (currentSign < 0i)) {
        if (nextCount >= 8u) { return -1.0; }
        var intersection = previous;
        if (currentSign == 0i) { intersection = current; }
        else if (previousSign != 0i) {
          let previousDistance = overlapDeterminant(start, finish, previous);
          let currentDistance = overlapDeterminant(start, finish, current);
          let denominator = previousDistance - currentDistance;
          if (denominator == 0.0 || !isFiniteFloat(denominator)) { return -1.0; }
          let fraction = clamp(previousDistance / denominator, 0.0, 1.0);
          intersection = previous + fraction * (current - previous);
        }
        clipped[nextCount] = intersection; nextCount++;
      }
      if (currentSign >= 0i) {
        if (nextCount >= 8u) { return -1.0; }
        clipped[nextCount] = current; nextCount++;
      }
    }
    count = nextCount;
    if (count < 3u) { return 0.0; }
    for (var vertex = 0u; vertex < count; vertex++) { polygon[vertex] = clipped[vertex]; }
  }
  var area = 0.0;
  for (var vertex = 1u; vertex + 1u < count; vertex++) {
    area += studyWindowCross(polygon[vertex] - polygon[0], polygon[vertex + 1u] - polygon[0]);
  }
  return abs(area) * 0.5;
}
fn polygonTranslationOverlap(shift: vec2f) -> f32 {
  let origin = vec2f(studyWindowSummaryValue(0u), studyWindowSummaryValue(1u));
  let extent = vec2f(studyWindowSummaryValue(2u), studyWindowSummaryValue(3u)) - origin;
  if (abs(shift.x) >= extent.x || abs(shift.y) >= extent.y) { return 0.0; }
  if (all(shift == vec2f(0.0))) { return studyWindowSummaryValue(4u); }
  // Streaming binary reduction: each occupied bin contains 2^level intersections.
  // Even at the maximum 2^20 work budget, summation depth stays logarithmic.
  var areaBins: array<f32, 21>;
  var magnitudeBins: array<f32, 21>;
  var visited = 0u;
  for (var firstEdge = 0u; firstEdge < ${e}u; firstEdge++) {
    let first = studyWindowEdge(firstEdge);
    if (!studyWindowFinitePoint(first.xy) || !studyWindowFinitePoint(first.zw)) { continue; }
    var firstStart = first.xy - origin; var firstEnd = first.zw - origin;
    let firstSign = orientSign(vec2f(0.0), firstStart, firstEnd);
    if (firstSign == 2i) { return -2.0; }
    if (firstSign == 0i) { continue; }
    if (firstSign < 0i) { let saved = firstStart; firstStart = firstEnd; firstEnd = saved; }
    for (var secondEdge = 0u; secondEdge < ${e}u; secondEdge++) {
      let second = studyWindowEdge(secondEdge);
      if (!studyWindowFinitePoint(second.xy) || !studyWindowFinitePoint(second.zw)) { continue; }
      var secondStart = second.xy - origin; var secondEnd = second.zw - origin;
      let secondSign = orientSign(vec2f(0.0), secondStart, secondEnd);
      if (secondSign == 2i) { return -2.0; }
      if (secondSign == 0i) { continue; }
      if (visited >= ${t}u) { return -1.0; } visited++;
      if (secondSign < 0i) { let saved = secondStart; secondStart = secondEnd; secondEnd = saved; }
      let intersection = overlapTriangle(firstStart, firstEnd, shift, secondStart, secondEnd);
      if (intersection < 0.0 || !isFiniteFloat(intersection)) { return -2.0; }
      var contribution = f32(firstSign * secondSign) * intersection;
      var absoluteContribution = intersection;
      var occupied = visited - 1u;
      var level = 0u;
      while ((occupied & 1u) != 0u) {
        contribution += areaBins[level]; absoluteContribution += magnitudeBins[level];
        occupied >>= 1u; level++;
      }
      areaBins[level] = contribution; magnitudeBins[level] = absoluteContribution;
    }
  }
  var area = 0.0; var magnitude = 0.0;
  for (var level = 0u; level < 21u; level++) {
    if ((visited & (1u << level)) != 0u) { area += areaBins[level]; magnitude += magnitudeBins[level]; }
  }
  // Refuse an unresolved cancellation/sliver instead of inventing a large reciprocal weight.
  if (!isFiniteFloat(area) || area <= max(magnitude, studyWindowSummaryValue(4u)) * 0.00000762939453125) { return -2.0; }
  return area;
}
`}function R(e,t,n){let r=i(e,`${t}-radius-validity`,`uint32`,1);return{nodes:[l(e,{id:`${t}-initialize-radius-validity`,operation:`GPUInhomogeneousPointPattern`,view:r,type:`u32`,value:`1u`}),c(e,{id:`${t}-validate-radii`,operation:`GPUInhomogeneousPointPattern`,variant:`validate-radii`,invocationCount:n.length,bindings:[{name:`radii`,view:n,type:`f32`,access:`read`},{name:`radiusValidity`,view:r,type:`atomic<u32>`,access:`read_write`}],body:`// Positive finite float32 bit patterns are ordered by their unsigned integer values.
  let candidate = bitcast<u32>(radii[radiiOffset + index]);
  var previous = 0u;
  if (index > 0u) { previous = bitcast<u32>(radii[radiiOffset + index - 1u]); }
  if (candidate <= previous || candidate >= 0x7f800000u) {
    atomicStore(&radiusValidity[radiusValidityOffset], 0u);
  }`})],validity:r}}function z(e,t,n){let r=n.edgeCorrection??`border`,i=r===`isotropic`;return c(e,{id:`${t}-${r===`border`?`pair-correlation`:`${r}-annular`}`,operation:`GPUInhomogeneousPointPattern`,variant:r===`border`?`annular-pcf`:`${r}-annular-pcf`,invocationCount:n.radii.length,bindings:[{name:`radii`,view:n.radii,type:`f32`,access:`read`},{name:`values`,view:n.output.k,type:`f32`,access:`read`},{name:`result`,view:n.output.pairCorrelation,type:`f32`,access:`read_write`},...i?[{name:`status`,view:n.output.status,type:`u32`,access:`read_write`}]:[]],declarations:`${x}
${E}
${i?`${S}\n${C}`:``}

fn scaleAnnularValue(value: f32, exponent: i32) -> f32 {
  if (value == 0.0) { return value; }
  let parts = frexp(value);
  return ldexp(parts.fract, parts.exp - exponent);
}

fn getAnnularPairCorrelation(value: f32, previousValue: f32, radius: f32, previousRadius: f32) -> f32 {
  if (isNanValue(value)) { return value; }
  if (isNanValue(previousValue)) { return previousValue; }
  if (value == previousValue) { return value - previousValue; }
  // Within [2^-50, 2^62], the area of even adjacent float32 radii and its reciprocal are normal.
  if (radius >= ${2**-50}f && radius <= ${2**62}f) {
    ${i?`let area = 3.141592653589793 * ((radius - previousRadius) * (radius + previousRadius));
    let increment = value - previousValue;
    if (area < 1.0 && abs(increment) > area * 3.4028234663852886e38) { return getNaN(); }
    return increment / area;`:`return (value - previousValue) / (3.141592653589793 * (radius * radius - previousRadius * previousRadius));`}
  }
  let radiusParts = frexp(radius);
  let scaledPrevious = scaleAnnularValue(previousRadius, radiusParts.exp);
  let valueExponent = frexp(max(abs(value), abs(previousValue))).exp;
  let scaledIncrement = scaleAnnularValue(value, valueExponent) - scaleAnnularValue(previousValue, valueExponent);
  // Factor the difference of squares in the scaled domain and restore the area exponent
  // in the quotient. The K increment is also scaled in case its difference is subnormal.
  ${i?`let width = radiusParts.fract - scaledPrevious;
  if (!(width > 0.0)) { return getNaN(); }
  let scaledQuotient = getScaledQuotient(scaledIncrement, width,
    3.141592653589793 * (radiusParts.fract + scaledPrevious), 0i);
  let quotientParts = frexp(scaledQuotient);
  let exponent = quotientParts.exp + valueExponent - 2i * radiusParts.exp;
  // WGSL ldexp has an indeterminate result for exponents above the float32 limit.
  if (exponent > 128i || exponent < -148i) { return getNaN(); }
  return ldexp(quotientParts.fract, exponent);`:`return getScaledQuotient(scaledIncrement, radiusParts.fract - scaledPrevious,
    3.141592653589793 * (radiusParts.fract + scaledPrevious), valueExponent - 2i * radiusParts.exp);`}
}`,body:`var previousRadius = 0.0;
  var previousValue = 0.0;
  if (index > 0u) {
    previousRadius = radii[radiiOffset + index - 1u];
    previousValue = values[valuesOffset + index - 1u];
  }
  ${i?`let value = values[valuesOffset + index];
  if (status[statusOffset + index] != 0u) {
    result[resultOffset + index] = getNaN();
    return;
  }
  let correlation = getAnnularPairCorrelation(value, previousValue, radii[radiiOffset + index], previousRadius);
  let hasIncrement = bitcast<u32>(value) != bitcast<u32>(previousValue);
  if (!isFiniteValue(correlation) || (hasIncrement && correlation == 0.0)) {
    status[statusOffset + index] = 5u;
    result[resultOffset + index] = getNaN();
    return;
  }
  result[resultOffset + index] = correlation;`:`result[resultOffset + index] = getAnnularPairCorrelation(values[valuesOffset + index], previousValue,
    radii[radiiOffset + index], previousRadius);`}`})}function B(e,t,n,r,a,o){let l=t.positions.length,u=l*(l-1)/2,d=t.radii.length,f=t.edgeCorrection===`isotropic`,p=f?`isotropic`:`translation`,m=y(a),x=i(e,`${n}-${p}-pairs`,`float32`,Math.max(2,2*u)),S=i(e,`${n}-${p}-partials`,`float32`,l*d*3),C=t.pairCorrelation,w=Math.fround(C?.bandwidth??1);return[c(e,{id:`${n}-${f?`isotropic-weights`:`translation-overlaps`}`,operation:`GPUInhomogeneousPointPattern`,variant:f?`isotropic-weights`:`translation-overlaps`,invocationCount:Math.max(1,u),bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`boundary`,view:r,type:`f32`,access:`read`},{name:`intensity`,view:t.output.intensity,type:`f32`,access:`read`},{name:`radii`,view:t.radii,type:`f32`,access:`read`},v(a),...f?[{name:`radiusValidity`,view:o,type:`u32`,access:`read`}]:[],{name:`pairs`,view:x,type:`f32`,access:`read_write`}],declarations:`${b}\n${h}\n${g}\n${_(m)}\nfn point(row: u32) -> vec2f {
    return vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
  }\n${f?I:L(a.edges.length/4,t.maximumOverlapEdgePairs??65536)}`,body:`if (index >= ${u}u) { return; }
  var second = u32(floor((1.0 + sqrt(1.0 + 8.0 * f32(index))) * 0.5));
  if (second * (second - 1u) / 2u > index) { second--; }
  if ((second + 1u) * second / 2u <= index) { second++; }
  let first = index - second * (second - 1u) / 2u;
  pairs[pairsOffset + 2u * index] = -1.0;
  pairs[pairsOffset + 2u * index + 1u] = 0.0;
  ${f?`if (radiusValidity[radiusValidityOffset] == 0u) { return; }
  `:``}if (boundary[boundaryOffset + first] < 0.0 || boundary[boundaryOffset + second] < 0.0) { return; }
  ${f?`let firstPoint = point(first);
  let secondPoint = point(second);
  let separation = getIsotropicPairDistance(secondPoint - firstPoint);
  // Store the first eligible radius index. The rounded separation is only used for arc geometry.
  var lowerRadius = 0u;
  var upperRadius = ${d}u;
  while (lowerRadius < upperRadius) {
    let middleRadius = lowerRadius + (upperRadius - lowerRadius) / 2u;
    if (isIsotropicPairWithinRadius(firstPoint, secondPoint, separation, radii[radiiOffset + middleRadius])) {
      upperRadius = middleRadius;
    } else {
      lowerRadius = middleRadius + 1u;
    }
  }
  if (lowerRadius == ${d}u) { return; }
  pairs[pairsOffset + 2u * index] = f32(lowerRadius);`:`let displacement = point(second) - point(first);
  let separation = length(displacement);
  pairs[pairsOffset + 2u * index] = separation;
  if (separation > radii[radiiOffset + ${d-1}u] + ${C?w:0}f) { return; }`}
  let firstIntensity = intensity[intensityOffset + first];
  let secondIntensity = intensity[intensityOffset + second];
  if (!(firstIntensity > 0.0 && secondIntensity > 0.0) || !isFiniteFloat(firstIntensity) || !isFiniteFloat(secondIntensity)) { return; }
  ${f?`pairs[pairsOffset + 2u * index + 1u] =
    getIsotropicPairWeight(firstPoint, secondPoint, separation, firstIntensity, secondIntensity);`:`let overlap = polygonTranslationOverlap(displacement);
  var weight = -4.0;
  if (overlap == -1.0) { weight = -3.0; }
  if (overlap > 0.0) {
    weight = (1.0 / firstIntensity) / secondIntensity / overlap;
    if (!isFiniteFloat(weight)) { weight = -4.0; }
  }
  pairs[pairsOffset + 2u * index + 1u] = weight;`}`}),c(e,{id:`${n}-${p}-partials`,operation:`GPUInhomogeneousPointPattern`,variant:C?`kernel-pcf-partials`:`${p}-k-partials`,invocationCount:l*d,bindings:[{name:`boundary`,view:r,type:`f32`,access:`read`},{name:`intensity`,view:t.output.intensity,type:`f32`,access:`read`},...f?[]:[{name:`radii`,view:t.radii,type:`f32`,access:`read`}],{name:`pairs`,view:x,type:`f32`,access:`read`},{name:`partials`,view:S,type:`f32`,access:`read_write`}],declarations:`${b}
fn correlationKernel(offset: f32) -> f32 {
  let standardized = offset / ${w}f;
  return 0.75 / ${w}f * max(0.0, 1.0 - standardized * standardized);
}`,body:`let focus = index % ${l}u;
  ${f?`let radiusIndex = f32(index / ${l}u);`:`let radius = radii[radiiOffset + index / ${l}u];`}
  var code = 0.0; var count = 0.0; var correlation = 0.0;
  let lambda = intensity[intensityOffset + focus];
  if (boundary[boundaryOffset + focus] < 0.0) { code = 5.0; }
  else if (!(lambda > 0.0) || !isFiniteFloat(lambda)) { code = 2.0; }
  else {
    for (var other = 0u; other < ${l}u; other++) {
      ${f?`// Combine both directions once, in the partial for the higher row.
      `:``}if (other ${f?`>=`:`==`} focus) { continue; }
      let second = max(focus, other); let first = min(focus, other);
      let pair = second * (second - 1u) / 2u + first;
      ${f?`let firstRadius = pairs[pairsOffset + 2u * pair];
      if (firstRadius < 0.0 || firstRadius > radiusIndex) { continue; }`:`let separation = pairs[pairsOffset + 2u * pair];
      if (separation < 0.0 || separation > radius + ${C?w:0}f) { continue; }`}
      let weight = pairs[pairsOffset + 2u * pair + 1u];
      if (weight < 0.0) { code = max(code, -weight); continue; }
      ${f?`count += weight;`:`if (separation <= radius) { count += weight; }`}
      ${C?`
      let divisor = ${C.divisor===`distance`?`separation`:`radius`};
      if (!(divisor > 0.0)) { code = max(code, 2.0); continue; }
      var kernel = correlationKernel(radius - separation);
      ${C.zeroCorrection===`reflection`?`kernel += correlationKernel(radius + separation);`:``}
      correlation += weight * kernel / (6.283185307179586 * divisor);`:``}
    }
  }
  partials[partialsOffset + index * 3u] = count;
  partials[partialsOffset + index * 3u + 1u] = correlation;
  partials[partialsOffset + index * 3u + 2u] = code;`}),c(e,{id:`${n}-${p}-reduce`,operation:`GPUInhomogeneousPointPattern`,variant:C?`kernel-pcf-reduce`:`${p}-k-reduce`,invocationCount:d*256,workgroupSize:256,guardIndex:!1,bindings:[{name:`partials`,view:S,type:`f32`,access:`read`},{name:`radiusValidity`,view:o,type:`u32`,access:`read`},...f?[v(a)]:[],{name:`values`,view:t.output.k,type:`f32`,access:`read_write`},...f?[]:[{name:`correlation`,view:t.output.pairCorrelation,type:`f32`,access:`read_write`}],{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:`${b}
var<workgroup> partialCounts: array<f32, 256>;
var<workgroup> partialCorrelations: array<f32, 256>;
var<workgroup> partialCodes: array<u32, 256>;
var<workgroup> partialIncluded: array<u32, 256>;`,body:`if (workgroupIndex >= ${d}u) { return; }
  let radiusIndex = workgroupIndex;
  var count = 0.0; var pairCorrelation = 0.0; var code = 0u; var included = 0u;
  for (var focus = localInvocationIndex; focus < ${l}u; focus += 256u) {
    let base = partialsOffset + (radiusIndex * ${l}u + focus) * 3u;
    let partialCode = u32(partials[base + 2u]);
    if (partialCode == 5u) { continue; }
    included++;
    code = max(code, partialCode);
    count += partials[base]; pairCorrelation += partials[base + 1u];
  }
  partialCounts[localInvocationIndex] = count;
  partialCorrelations[localInvocationIndex] = pairCorrelation;
  partialCodes[localInvocationIndex] = code;
  partialIncluded[localInvocationIndex] = included;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      partialCounts[localInvocationIndex] += partialCounts[localInvocationIndex + stride];
      partialCorrelations[localInvocationIndex] += partialCorrelations[localInvocationIndex + stride];
      partialCodes[localInvocationIndex] = max(partialCodes[localInvocationIndex], partialCodes[localInvocationIndex + stride]);
      partialIncluded[localInvocationIndex] += partialIncluded[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex != 0u) { return; }
  count = partialCounts[0]; pairCorrelation = partialCorrelations[0];
  code = partialCodes[0]; included = partialIncluded[0];
  ${f?`let windowFlags = bitcast<f32>(studyWindow[studyWindowOffset + ${m.layout.summary+s.flags}u]);
  if (isFiniteFloat(windowFlags) && (u32(windowFlags) & 1u) != 0u) { code = 4u; }`:``}
  if (radiusValidity[radiusValidityOffset] == 0u || included == 0u || !isFiniteFloat(count) || !isFiniteFloat(pairCorrelation)) {
    code = 2u;
  }
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  values[valuesOffset + radiusIndex] = select(invalid, count, code == 0u);
  ${f?``:`correlation[correlationOffset + radiusIndex] = select(invalid, pairCorrelation, code == 0u);
  `}status[statusOffset + radiusIndex] = code;`}),...C?[]:[z(e,n,t)]]}var V=4096,H=256,U=1048576,W=class{id;props;spatialContext;constructor(n){let i=a(n,[`id`,`spatialContext`,`positions`,`studyWindow`,`suppliedIntensity`,`bandwidth`,`selfContribution`,`edgeCorrection`,`pairCorrelation`,`maximumPairCount`,`maximumOverlapEdgePairs`,`radii`,`output`]),s=Object.freeze({...i,...i.spatialContext?{spatialContext:r(i.spatialContext)}:{},...i.pairCorrelation?{pairCorrelation:a(i.pairCorrelation,[`kernel`,`bandwidth`,`divisor`,`zeroCorrection`])}:{},output:a(i.output,[`intensity`,`k`,`pairCorrelation`,`status`])}),c=s.id??`inhomogeneous-point-pattern`;this.id=c,this.props=s,this.spatialContext=u(c,s.spatialContext);let l=s.positions.length,d=s.radii.length;p(c,`positions rows`,l,1,V),p(c,`radii rows`,d,1,H),e(c,o(c,s.studyWindow,this.spatialContext)!==`rectangle`,`studyWindow must be a prepared planar polygon window`),e(c,s.selfContribution===void 0||[`include`,`exclude`].includes(s.selfContribution),`selfContribution must be 'include' or 'exclude'`),e(c,s.edgeCorrection===void 0||[`border`,`translation`,`isotropic`].includes(s.edgeCorrection),`edgeCorrection must be 'border', 'translation' or 'isotropic'`),s.pairCorrelation&&(e(c,s.edgeCorrection===`translation`&&s.pairCorrelation.kernel===`epanechnikov`,`pairCorrelation needs edgeCorrection 'translation' and the 'epanechnikov' kernel`),O(s.pairCorrelation.bandwidth,c,`pairCorrelation.bandwidth`),e(c,s.pairCorrelation.divisor===void 0||[`radius`,`distance`].includes(s.pairCorrelation.divisor),`pairCorrelation.divisor must be 'radius' or 'distance'`),e(c,s.pairCorrelation.zeroCorrection===void 0||[`none`,`reflection`].includes(s.pairCorrelation.zeroCorrection),`pairCorrelation.zeroCorrection must be 'none' or 'reflection'`)),s.maximumPairCount!==void 0&&e(c,Number.isSafeInteger(s.maximumPairCount)&&s.maximumPairCount>=l*(l-1)/2,`maximumPairCount must be an integer of at least rows * (rows - 1) / 2`),s.maximumOverlapEdgePairs!==void 0&&p(c,`maximumOverlapEdgePairs`,s.maximumOverlapEdgePairs,1,U),s.suppliedIntensity||O(s.bandwidth??NaN,c,`bandwidth`),D(c,`positions`,s.positions,[`float32x2`],l),D(c,`radii`,s.radii,[`float32`],d),s.suppliedIntensity&&D(c,`suppliedIntensity`,s.suppliedIntensity,[`float32`],l),D(c,`output.intensity`,s.output.intensity,[`float32`],l),D(c,`output.k`,s.output.k,[`float32`],d),D(c,`output.pairCorrelation`,s.output.pairCorrelation,[`float32`],d),D(c,`output.status`,s.output.status,[`uint32`],d),t(this.id,s.output,[...s.edgeCorrection===`translation`?[[s.output.k,s.output.pairCorrelation,s.output.status]]:[{read:s.edgeCorrection===`isotropic`?[]:[s.output.intensity],write:[s.output.k,s.output.status]},{read:[s.output.k],write:s.edgeCorrection===`isotropic`?[s.output.pairCorrelation,s.output.status]:[s.output.pairCorrelation]}]]),m(this.id,Object.values(s.output),[s.positions,s.radii,s.suppliedIntensity])}getCommandNodes(e){let{id:t,props:r}=this,a=r.positions.length,o=r.studyWindow.getViews(e);f(t,e,[r.positions,r.radii,r.suppliedIntensity,o.packed,...Object.values(r.output)]),m(t,Object.values(r.output),[o.packed]),n(e,t,{positions:r.positions,radii:r.radii,suppliedIntensity:r.suppliedIntensity,window:o.packed,...Object.fromEntries(Object.entries(r.output).map(([e,t])=>[`output.${e}`,t]))});let s=r.edgeCorrection===`translation`||r.edgeCorrection===`isotropic`,l=r.edgeCorrection??`border`;for(let[n,i]of[[`boundary distances`,a*4],[`border terms`,s?0:a*r.radii.length*4],[`${l} pairs`,s?Math.max(2,a*(a-1))*4:0],[`${l} partials`,s?a*r.radii.length*3*4:0]])d(e.device,t,n,i,`reduce positions or radii rows`);let u=i(e,`${t}-boundary`,`float32`,a),p=`${h}\n${g}\n${_(y(o,`epanechnikov`))}`,x=`fn point(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}`,S=Math.fround(r.bandwidth??1),C=c(e,{id:`${t}-intensity`,operation:`GPUInhomogeneousPointPattern`,variant:r.suppliedIntensity?`supplied`:`estimated`,invocationCount:a,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},v(o),...r.suppliedIntensity?[{name:`supplied`,view:r.suppliedIntensity,type:`f32`,access:`read`}]:[],{name:`intensity`,view:r.output.intensity,type:`f32`,access:`read_write`},{name:`boundary`,view:u,type:`f32`,access:`read_write`}],declarations:`${b}\n${p}\n${x}`,body:`let focus = point(index);
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  var estimate = invalid;
  var boundaryDistance = -1.0;
  if (isStudyWindowUsable() && isInsideStudyWindow(focus)) {
    boundaryDistance = getStudyWindowBoundaryDistance(focus, 3.402823e38);
    ${r.suppliedIntensity?`estimate = supplied[suppliedOffset + index];`:`
    var total = 0.0;
    for (var row = 0u; row < ${a}u; row++) {
      ${r.selfContribution===`include`?``:`if (row == index) { continue; }`}
      let source = point(row);
      if (!isInsideStudyWindow(source)) { continue; }
      let delta = (focus - source) / ${S}f;
      total += max(0.0, 1.0 - dot(delta, delta));
    }
    let mass = getStudyWindowKernelMass(focus, ${S}f);
    if (mass > 0.0) { estimate = total * (2.0 / 3.141592653589793) / ${S}f / ${S}f / mass; }`}
  }
  intensity[intensityOffset + index] = estimate;
  boundary[boundaryOffset + index] = boundaryDistance;`}),w=R(e,t,r.radii);if(s)return[C,...w.nodes,...B(e,r,t,u,o,w.validity)];let T=r.radii.length,E=i(e,`${t}-border-k-values`,`float32`,T*a);return[C,...w.nodes,c(e,{id:`${t}-border-k-terms`,operation:`GPUInhomogeneousPointPattern`,variant:`border-k-terms`,invocationCount:T*a,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`intensity`,view:r.output.intensity,type:`f32`,access:`read`},{name:`boundary`,view:u,type:`f32`,access:`read`},{name:`radii`,view:r.radii,type:`f32`,access:`read`},{name:`terms`,view:E,type:`f32`,access:`read_write`}],declarations:`${b}\n${x}`,body:`let radiusIndex = index / ${a}u;
  let focus = index % ${a}u;
  let radius = radii[radiiOffset + radiusIndex];
  let focusIntensity = intensity[intensityOffset + focus];
  var term = 0.0;
  if (boundary[boundaryOffset + focus] >= 0.0 && isFiniteFloat(focusIntensity) && focusIntensity > 0.0 && boundary[boundaryOffset + focus] > radius) {
    var neighbors = 0.0;
    for (var row = 0u; row < ${a}u; row++) {
      if (row == focus || boundary[boundaryOffset + row] < 0.0) { continue; }
      let sourceIntensity = intensity[intensityOffset + row];
      if (sourceIntensity > 0.0 && distance(point(focus), point(row)) <= radius) { neighbors += 1.0 / sourceIntensity; }
    }
    term = neighbors / focusIntensity;
  }
  terms[termsOffset + index] = term;`}),c(e,{id:`${t}-border-k`,operation:`GPUInhomogeneousPointPattern`,variant:`border-k`,invocationCount:T,bindings:[{name:`intensity`,view:r.output.intensity,type:`f32`,access:`read`},{name:`boundary`,view:u,type:`f32`,access:`read`},{name:`radii`,view:r.radii,type:`f32`,access:`read`},{name:`radiusValidity`,view:w.validity,type:`u32`,access:`read`},{name:`terms`,view:E,type:`f32`,access:`read`},{name:`result`,view:r.output.k,type:`f32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:b,body:`var value = bitcast<f32>(0x7fc00000u | (index & 0u));
  if (radiusValidity[radiusValidityOffset] == 0u) {
    result[resultOffset + index] = value;
    status[statusOffset + index] = 2u;
    return;
  }
  let radius = radii[radiiOffset + index];
  var valid = true;
  var denominator = 0.0;
  var numerator = 0.0;
  var included = 0u;
  for (var focus = 0u; focus < ${a}u; focus++) {
    if (boundary[boundaryOffset + focus] < 0.0) { continue; }
    included++;
    let focusIntensity = intensity[intensityOffset + focus];
    if (!isFiniteFloat(focusIntensity) || focusIntensity <= 0.0) { valid = false; continue; }
    if (boundary[boundaryOffset + focus] <= radius) { continue; }
    denominator += 1.0 / focusIntensity;
    numerator += terms[termsOffset + index * ${a}u + focus];
  }
  valid = valid && included > 0u && isFiniteFloat(numerator) && isFiniteFloat(denominator);
  let code = select(2u, select(1u, 0u, denominator > 0.0), valid);
  if (code == 0u) { value = numerator / denominator; }
  result[resultOffset + index] = value;
  status[statusOffset + index] = code;`}),z(e,t,r)]}},G=Float32Array.from({length:24},(e,t)=>.01+t*.01),K=[.04,.08,.4,.44],q=[.04,.1,.16,.24,.4],J=A({parameters:F,caption:`Event intensity (color) and the K function (inset) against complete spatial randomness.`,createInputs:({random:e,world:t})=>{let n=j(e,t,260,3,.25),[r]=P(n.positions,t.width*.7,.5,1);return{world:t,events:n,anchor:r}},build(e,{world:t,events:n},r){let i=new k({positions:e.upload(`window-positions`,`float32x2`,Float32Array.of(0,0,t.width,0,t.width,1,0,1,0,0)).view,ringOffsets:e.upload(`window-rings`,`uint32`,Uint32Array.of(0,5)).view,polygonOffsets:e.upload(`window-polygons`,`uint32`,Uint32Array.of(0,1)).view,featureOffsets:e.upload(`window-features`,`uint32`,Uint32Array.of(0,1)).view,samplingGrid:[32,32]});e.graph.add(i);let a=e.upload(`events`,`float32x2`,n.positions),o=e.allocate(`intensity`,`float32`,n.count),s=e.allocate(`k`,`float32`,G.length);e.graph.add(new W({positions:a.view,studyWindow:i,bandwidth:r.bandwidth,edgeCorrection:r.edgeCorrection===0?`border`:`translation`,selfContribution:r.selfContribution===0?`include`:`exclude`,radii:e.upload(`radii`,`float32`,G).view,output:{intensity:o.view,k:s.view,pairCorrelation:e.allocate(`pair-correlation`,`float32`,G.length).view,status:e.allocate(`status`,`uint32`,G.length).view}}));let c=Float32Array.from(G,e=>Math.PI*e*e);return{outputs:{positions:a,intensity:o,k:s,random:e.upload(`csr`,`float32`,c)}}},buildCache:5,rebuildOn:[`bandwidth`,`edgeCorrection`,`selfContribution`],interaction:{kind:`reach`,hint:`stretch the bandwidth`,rest:({inputs:e,toUnit:t})=>{let{positions:n}=e.events;return t([n[e.anchor*2]+.25,n[e.anchor*2+1]])},resolve(e,{inputs:t}){let{positions:n}=t.events,r=[n[t.anchor*2],n[t.anchor*2+1]],i=Math.hypot(e.x-r[0],e.y-r[1]),a=q[Math.min(q.length-1,Math.floor(i/.1))];return{settle:{bandwidth:M(N(F,`bandwidth`),a)},glyphs:[{shape:`ring`,at:r,radius:a},{shape:`dot`,at:r}],readout:`bandwidth ${a.toFixed(2)}`}}},draw:({outputs:e})=>[{layer:`dots`,positions:e.positions,values:e.intensity,radius:4},{layer:`chart`,kind:`line`,context:!0,values:e.random,range:[0,.2],rectangle:K,color:[.7,.7,.7,1]},{layer:`chart`,kind:`line`,values:e.k,range:[0,.2],rectangle:K,color:[1,.85,.3,1]}]});export{J as default};