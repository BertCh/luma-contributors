import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,c as n,d as r,f as i,g as a,i as o,l as s,m as c,n as l,o as u,p as d,r as f,s as p,t as m,u as h}from"./dixie-cube-BEZJ75_Q.js";import{d as g}from"./construction-snapshot-DoJVhTks.js";import{t as _}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as v}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{p as y,r as b}from"./wgsl-common-BKrfDSni.js";import{s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as S}from"./wgsl-poisson-observed-term-Q2vh0R0m.js";import{C,D as w,N as T,_ as E,j as D,w as O,x as k}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as A}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as j}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as M}from"./define-run-CmSjKmXo.js";import{n as N}from"./readback-cfnHpL6G.js";import{u_ as P}from"./entry-preview-BpX85BBF.js";var F=`GPULocationChangePoints`,I=80,L=4294967295,R={mean:1,poisson:1,variance:2,"mean-variance":2,slope:3},z=class{id;props;constructor(t){let n=d(t),r=n.id??`location-change-points`;c(r,n),this.id=r,this.props=n;let{values:i,cellCount:a,sliceCount:o,maximumChangePoints:s,parameters:l,output:u}=n;D(i,[`float32`],`${r} values`),T(r,`values`,i,a*o),D(l,[`float32`],`${r} parameters`),e(r,l.length>=2,`parameters needs 2 rows; received ${l.length}`),D(u.changePointCount,[`uint32`],`${r} changePointCount`),T(r,`changePointCount`,u.changePointCount,a),D(u.changePoints,[`uint32`],`${r} changePoints`),T(r,`changePoints`,u.changePoints,a*s),u.requiredChangePointCounts&&(D(u.requiredChangePointCounts,[`uint32`],`${r} requiredChangePointCounts`),T(r,`requiredChangePointCounts`,u.requiredChangePointCounts,a)),u.optimalCost&&(D(u.optimalCost,[`float32`],`${r} optimalCost`),T(r,`optimalCost`,u.optimalCost,a)),u.status?.overflow&&(D(u.status.overflow,[`uint32`],`${r} status.overflow`),T(r,`status.overflow`,u.status.overflow,1)),j(r,{...u,status:void 0,...u.status}),O(r,[u.changePointCount,u.changePoints,u.requiredChangePointCounts,u.optimalCost,u.status?.overflow],[i,l])}getParameterValues(e,t=new Float32Array(2)){let{id:n,props:r}=this;E(n,`target length`,t.length,2),k(n,`penalty`,e.penalty,0);let i=R[r.cost],a=e.minimumSegmentLength??i;return E(n,`minimumSegmentLength`,a,i,r.sliceCount),t.set([e.penalty,a]),t}getCommandNodes(e){let{id:t,props:n}=this;A(e,t,n);let{values:r,layout:i,cellCount:a,sliceCount:o,cost:s,maximumChangePoints:c,parameters:l,output:u}=n;w(t,e,[r,l,u.changePointCount,u.changePoints,u.requiredChangePointCounts,u.optimalCost,u.status?.overflow]),C(e.device,t,`values`,a*o*4,`reduce cellCount * sliceCount`),C(e.device,t,`changePoints`,a*c*4,`lower maximumChangePoints or split the cells`);let d=s===`poisson`?void 0:g(e,`${t}-rounding-zero`,`uint32`,1);return[...d||u.status?.overflow?[x(e,{id:`${t}-clear-status`,operation:F,variant:`clear-status`,bindings:[...d?[{name:`roundingZero`,view:d,type:`u32`,access:`read_write`}]:[],...u.status?.overflow?[{name:`overflowStatus`,view:u.status.overflow,type:`u32`,access:`read_write`}]:[]],invocationCount:1,body:`${d?`roundingZero[roundingZeroOffset] = 0u;`:``}\n${u.status?.overflow?`overflowStatus[overflowStatusOffset] = 0u;`:``}`})]:[],x(e,{id:`${t}-dynamic-program`,operation:F,variant:s,bindings:[{name:`values`,view:r,type:`f32`,access:`read`},{name:`parameters`,view:l,type:`f32`,access:`read`},...d?[{name:`roundingZero`,view:d,type:`u32`,access:`read`}]:[],{name:`changePointCount`,view:u.changePointCount,type:`u32`,access:`read_write`},{name:`changePoints`,view:u.changePoints,type:`u32`,access:`read_write`},...u.requiredChangePointCounts?[{name:`requiredChangePointCounts`,view:u.requiredChangePointCounts,type:`u32`,access:`read_write`}]:[],...u.optimalCost?[{name:`optimalCost`,view:u.optimalCost,type:`f32`,access:`read_write`}]:[],...u.status?.overflow?[{name:`overflowStatus`,view:u.status.overflow,type:`atomic<u32>`,access:`read_write`}]:[]],invocationCount:a*2,workgroupSize:2,declarations:B(s,i,a,o,c),body:H(s,u)})]}};function B(e,t,n,r,i){let o=r+1,s=e===`poisson`,c=e===`slope`,l=e===`mean`;return`
${y}
${b}
${v}
${_}
${s?S:``}
var<workgroup> position: array<u32, ${r}>;
var<workgroup> series: array<f32, ${r}>;
var<workgroup> bestCost: array<f32, ${o}>;
var<workgroup> previousEnd: array<u32, ${o}>;
${c?`var<workgroup> changeCounts: array<u32, ${o}>;`:``}
${l?`var<workgroup> wideCosts: array<u32, ${o}>;`:``}
const CELL_COUNT: u32 = ${n}u;
const SLICE_COUNT: u32 = ${r}u;
const MAXIMUM_CHANGE_POINTS: u32 = ${i}u;
const NO_CHANGE_POINT: u32 = ${L}u;
const TAU: f32 = 6.283185307179586;
// Smallest segment variance as a fraction of the series variance (segment variances are computed
// from the standardized values, so the comparison is in standardized units and does not depend on
// the unit of the data): a segment with a zero variance would otherwise cost minus infinity. The
// changepoint package substitutes 1e-11 in data units when a variance is not positive.
const VARIANCE_FLOOR: f32 = 1e-11;
${a(t)}
// Compensated sum of the whole series: (sum, accumulated rounding error). The error comes from the
// integer significands: the float form (sum - next) + value is algebraically zero and is folded away.
fn addCompensated(accumulator: vec2<f32>, value: f32) -> vec2<f32> {
  let sum = accumulator.x + value;
  return vec2<f32>(sum, accumulator.y + getAdditionRoundingError(accumulator.x, value, sum));
}
${s?``:`fn scaleObservation(value: f32, factor: f32, runtimeZero: u32) -> f32 {
  if (factor == 1.0) {
    return value;
  }
  // Keep Metal from subtracting the unscaled observations first.
  return bitcast<f32>(bitcast<u32>(value * factor) ^ runtimeZero);
}`}
${l?`// Only costs near or above the float32 limit are compared in wide units. Terms that
// become subnormal after scaling cannot affect a wide total at float32 precision.
fn lowerMeanCost(value: f32, shift: u32) -> f32 {
  let bits = bitcast<u32>(value) & 0x7fffffffu;
  if ((bits >> 23u) <= shift) {
    return 0.0;
  }
  return bitcast<f32>(bits - (shift << 23u));
}`:``}
${c?`fn getSlopeOptimalCost(residual: f32, scale: f32, shift: u32, changePenalty: f32, runtimeZero: u32) -> f32 {
  let scaledResidual = residual * scale;
  if (shift == 0u) {
    return scaledResidual;
  }
  // Wide, nonconstant inputs have a large scaled variance. Multiplying by it leaves
  // zero or a normal residual, whose exponent we can restore without forming 2^(2*shift).
  let bits = bitcast<u32>(scaledResidual) & 0x7fffffffu;
  if (bits == 0u) {
    return changePenalty;
  }
  if ((bits >> 23u) + 2u * shift >= 255u) {
    return bitcast<f32>(0x7f800000u ^ runtimeZero);
  }
  return bitcast<f32>(bits + ((2u * shift) << 23u)) + changePenalty;
}`:``}`}function V(e){switch(e){case`mean`:return`segmentCost = max(squares - total * total / segmentLength, 0.0);
      if (wideMeanMoments) {
        wideSegment = true;
      } else if (scaledMeanMoments) {
        // Fix the residual before restoring data units so Metal cannot expand the scale
        // into the individual terms, whose sum or product can overflow in data units.
        let residualBits = bitcast<u32>(segmentCost);
        wideSegment = (residualBits >> 23u) + 32u >= 255u;
        if (wideSegment) {
          segmentCost = lowerMeanCost(segmentCost, ${2*(I-16)}u);
        } else {
          segmentCost = bitcast<f32>(residualBits ^ runtimeZero) * 0x1p+32f;
        }
      }`;case`variance`:return`let variance = max(squares / segmentLength, VARIANCE_FLOOR);
      segmentCost = segmentLength * log(variance);`;case`mean-variance`:return`let variance = max((squares - total * total / segmentLength) / segmentLength, VARIANCE_FLOOR);
      segmentCost = segmentLength * log(variance);`;case`poisson`:return`segmentCost = -2.0 * getObservedTerm(max(total, 0.0), segmentLength * overallRate);`;case`slope`:return`let centeredSquares = squares - total * total / segmentLength;
      // Exact in u32: positions are below 256, so n * sum(t^2) stays below 2^32.
      let timeVariance = f32((end - start) * timeSecond - timeFirst * timeFirst) / segmentLength;
      let covariance = timeValue - f32(timeFirst) * total / segmentLength;
      var residual = centeredSquares;
      if (timeVariance > 0.0) {
        residual -= covariance * covariance / timeVariance;
      }
      segmentCost = max(residual, 0.0);`;default:return``}}function H(e,t){let n=e===`poisson`,r=e===`slope`,i=e===`mean`,a=!n&&!i,o=e!==`variance`&&!n,s=t.requiredChangePointCounts?`requiredChangePointCounts[requiredChangePointCountsOffset + cellIndex] = found;`:``,c=t.status?.overflow?`if (found > MAXIMUM_CHANGE_POINTS) {
    atomicOr(&overflowStatus[overflowStatusOffset], 1u);
  }`:``,l=t.optimalCost?`optimalCost[optimalCostOffset + cellIndex] = select(getNaN(), ${K(e)}, previousEnd[seriesLength] != 0xffffffffu);`:``,u=t.optimalCost?`optimalCost[optimalCostOffset + cellIndex] = getNaN();`:``;return`if (localInvocationIndex != 0u) {
    return;
  }
  let cellIndex = index / 2u;
  ${n?``:`let runtimeZero = roundingZero[roundingZeroOffset];`}
  var seriesLength = 0u;
  ${n?`var hasNegativeObservation = false;`:``}
  ${a?`var maximumMagnitude = 0u;`:``}
  for (var slice = 0u; slice < SLICE_COUNT; slice++) {
    let value = readSeriesValue(cellIndex, slice);
    if (isFiniteValue(value)) {
      ${n?`hasNegativeObservation = hasNegativeObservation || value < 0.0;`:``}
      ${a?`maximumMagnitude = max(maximumMagnitude, bitcast<u32>(value) & 0x7fffffffu);
      series[seriesLength] = value;`:``}
      position[seriesLength] = slice;
      seriesLength++;
    }
  }
  let minimumLength = max(u32(parameters[parametersOffset + 1u]), 1u);
  if (seriesLength < minimumLength${n?` || hasNegativeObservation`:``}) {
    changePointCount[changePointCountOffset + cellIndex] = 0u;
    for (var slot = 0u; slot < MAXIMUM_CHANGE_POINTS; slot++) {
      changePoints[changePointsOffset + cellIndex * MAXIMUM_CHANGE_POINTS + slot] = NO_CHANGE_POINT;
    }
    ${t.requiredChangePointCounts?`requiredChangePointCounts[requiredChangePointCountsOffset + cellIndex] = 0u;`:``}
    ${u}
    return;
  }
  ${a?`// Choose the power of two from finite input bits, before taking differences or squares.
  let magnitudeExponent = maximumMagnitude >> 23u;
  let standardizationShift = select(0u,
    max(magnitudeExponent, 177u) - 177u,
    magnitudeExponent >= 181u);
  let standardizationFactor = bitcast<f32>((127u - standardizationShift) << 23u);`:``}
  // Retain the center in coordinates relative to a finite observation. An absolute mean can
  // round onto one group even though every input and every offset is exactly representable.
  let seriesOrigin = ${a?`scaleObservation(series[0], standardizationFactor, runtimeZero)`:`0.0`};
  var sumAccumulator = vec2<f32>(0.0, 0.0);
  for (var row = 0u; row < seriesLength; row++) {
    ${r?`let scaledValue = scaleObservation(series[row], standardizationFactor, runtimeZero);
    let offset = getRoundedDifference(scaledValue, seriesOrigin, runtimeZero);
    series[row] = select(offset, scaledValue, standardizationShift > 0u);
    sumAccumulator = addCompensated(sumAccumulator, offset);`:`series[row] = ${a?`getRoundedDifference(scaleObservation(series[row], standardizationFactor, runtimeZero), seriesOrigin, runtimeZero)`:`readSeriesValue(cellIndex, position[row])`};
    sumAccumulator = addCompensated(sumAccumulator, series[row]);`}
  }
  let count = f32(seriesLength);
  let overallSum = sumAccumulator.x + sumAccumulator.y;
  let center = ${n?`0.0`:`select(0.0, overallSum / count, seriesLength > 0u)`};
  var squareAccumulator = vec2<f32>(0.0, 0.0);
  for (var row = 0u; row < seriesLength; row++) {
    let uncentered = ${r?`select(series[row], getRoundedDifference(series[row], seriesOrigin, runtimeZero), standardizationShift > 0u)`:`series[row]`};
    let deviation = ${n?`uncentered`:`getRoundedDifference(uncentered, center, runtimeZero)`};
    squareAccumulator = addCompensated(squareAccumulator, deviation * deviation);
  }
  let scale = select(0.0, (squareAccumulator.x + squareAccumulator.y) / count, seriesLength > 0u);
  let overallRate = select(0.0, overallSum / count, seriesLength > 0u);
  var found = 0u;
  ${i?`var hasVariation = false;
  for (var row = 1u; row < seriesLength; row++) { hasVariation = hasVariation || series[row] != series[0]; }`:``}
  let hasStructure = seriesLength >= 2u && ${n?`overallRate > 0.0`:i?`hasVariation`:`scale > 0.0`};
  if (hasStructure) {
    let deviationScale = ${n?`1.0`:`sqrt(scale)`};
    for (var row = 0u; row < seriesLength; row++) {
      ${r?`if (standardizationShift > 0u) { break; }`:``}
      let observed = series[row];
      series[row] = ${n||i?`observed`:`getRoundedDifference(observed, center, runtimeZero) / deviationScale`};
    }
    let dataPenalty = parameters[parametersOffset];
    ${r?`let penaltyInScaledUnits = dataPenalty / scale;
    let penaltyOnceScaled = bitcast<f32>(bitcast<u32>(penaltyInScaledUnits * standardizationFactor) ^ runtimeZero);
    let penalty = select(penaltyInScaledUnits, penaltyOnceScaled * standardizationFactor, standardizationShift > 0u);
    // Use the same rounded penalized comparison on both routes unless the wide penalty
    // is too small to stay normal on Metal. This preserves ties between candidates.
    let separateSlopePenalty = standardizationShift > 0u && dataPenalty > 0.0 &&
      bitcast<u32>(penalty) < 0x00800000u;
    changeCounts[0] = 0u;`:`let penalty = dataPenalty;`}
    bestCost[0] = 0.0;
    ${i?`wideCosts[0] = 0u;`:``}
    for (var end = 1u; end <= seriesLength; end++) {
      bestCost[end] = 0x1.fffffep+127f;
      previousEnd[end] = 0xffffffffu;
      ${r?`changeCounts[end] = 0u;`:``}
      ${i?`wideCosts[end] = 0u;`:``}
    }
    // Forward form of F(end) = min over start of F(start) + C(start, end) + penalty: starts are
    // visited in ascending order, so F(start) is final when its segments are relaxed, and the
    // strict comparison keeps the smallest start among equal candidates. Each segment's moments
    // are running sums that begin at its own start, about its own first value: no difference of
    // two long prefix sums is taken, so nothing has to survive a cancellation (a shader compiler
    // that reassociates float sums also reorders the difference of two compensated prefixes).
    for (var start = 0u; start < seriesLength; start++) {
      if (start > 0u && previousEnd[start] == 0xffffffffu) {
        continue;
      }
      let origin = ${o?`series[start]`:`0.0`};
      var total = 0.0;
      var squares = 0.0;
      ${i?`var scaledMeanMoments = false;
      var wideMeanMoments = false;`:``}
      ${r?`let timeOrigin = position[start];
      var timeValue = 0.0;
      var timeFirst = 0u;
      var timeSecond = 0u;`:``}
      for (var end = start + 1u; end <= seriesLength; end++) {
        ${i?`let observed = series[end - 1u];
        let observedBits = bitcast<u32>(observed);
        let originBits = bitcast<u32>(origin);
        let oppositeSigns = ((observedBits ^ originBits) & 0x80000000u) != 0u;
        let wideDifference: bool = oppositeSigns &&
          (max(observedBits & 0x7fffffffu, originBits & 0x7fffffffu) >= bitcast<u32>(0x1p+126f));
        var offsetValue = 0.0;
        if (!wideMeanMoments && !wideDifference) {
          offsetValue = getRoundedDifference(observed, origin, runtimeZero);
        }
        let magnitudeBits = bitcast<u32>(offsetValue) & 0x7fffffffu;
        // A pair separated by at least 2^65 has SSE above float32 range in every
        // extension. Keep its moments and cost in the same wide units as the DP.
        if (wideMeanMoments || wideDifference || magnitudeBits >= bitcast<u32>(0x1p+65f)) {
          if (!wideMeanMoments) {
            let shift = select(${I}u, ${I-16}u, scaledMeanMoments);
            total *= bitcast<f32>((127u - shift) << 23u);
            squares = lowerMeanCost(squares, 2u * shift);
            wideMeanMoments = true;
          }
          offsetValue = getRoundedDifference(
            scaleObservation(observed, 0x1p-${I}f, runtimeZero),
            scaleObservation(origin, 0x1p-${I}f, runtimeZero), runtimeZero);
        } else {
          if (!scaledMeanMoments && magnitudeBits >= bitcast<u32>(0x1p+54f)) {
            total *= 0x1p-16f;
            squares *= 0x1p-32f;
            scaledMeanMoments = true;
          }
          if (scaledMeanMoments) {
            offsetValue = scaleObservation(offsetValue, 0x1p-16f, runtimeZero);
          }
        }`:r?`var offsetValue = getRoundedDifference(series[end - 1u], origin, runtimeZero);
        if (standardizationShift > 0u) {
          // Subtract in the original segment's coordinates before standardizing.
          offsetValue /= deviationScale;
        }`:`let offsetValue = ${n?`series[end - 1u] - origin`:`getRoundedDifference(series[end - 1u], origin, runtimeZero)`};`}
        total += offsetValue;
        squares += offsetValue * offsetValue;
        ${r?`let relativeTime = position[end - 1u] - timeOrigin;
        timeValue += f32(relativeTime) * offsetValue;
        timeFirst += relativeTime;
        timeSecond += relativeTime * relativeTime;`:``}
        if (end - start < minimumLength) {
          continue;
        }
        let segmentLength = f32(end - start);
        var segmentCost = 0.0;
        ${i?`var wideSegment = false;`:``}
        {
          ${V(e)}
        }
        // There is no penalty on the first segment. Subtracting it at F(0) and adding it
        // back can erase a small residual when penalty is large, even without reassociation.
        ${r?`if (separateSlopePenalty) {
          // Keep the residual and change count separately so a small penalty can still
          // break residual ties and be published in data units even if it flushes here.
          let residual = bitcast<f32>(bitcast<u32>(bestCost[start] + segmentCost) ^ runtimeZero);
          let changeCount = changeCounts[start] + select(0u, 1u, start > 0u);
          let changeDifference = i32(changeCounts[end]) - i32(changeCount);
          let penaltyAllowance = (f32(changeDifference) * penaltyOnceScaled) * standardizationFactor;
          let residualDifference = getRoundedDifference(residual, bestCost[end], runtimeZero);
          let cheaperTie = residualDifference == 0.0 && penaltyAllowance == 0.0 &&
            dataPenalty > 0.0 && changeDifference > 0;
          if (previousEnd[end] == 0xffffffffu || residualDifference < penaltyAllowance || cheaperTie) {
            bestCost[end] = residual;
            previousEnd[end] = start;
            changeCounts[end] = changeCount;
          }
          continue;
        }`:``}
        let changePenalty = select(0.0, penalty, start > 0u);
        let candidate = bestCost[start] + segmentCost + changePenalty;
        ${i?`let widePrefix = wideCosts[start] != 0u;
        let useWideCost = widePrefix || wideSegment || !isFiniteValue(candidate);
        var comparisonCost = candidate;
        if (useWideCost) {
          let prefix = select(lowerMeanCost(bestCost[start], 160u), bestCost[start], widePrefix);
          let segment = select(lowerMeanCost(segmentCost, 160u), segmentCost, wideSegment);
          comparisonCost = prefix + segment + lowerMeanCost(changePenalty, 160u);
        }
        let costRange = select(0u, 1u, useWideCost);
        if (previousEnd[end] == 0xffffffffu || costRange < wideCosts[end] ||
            (costRange == wideCosts[end] && comparisonCost < bestCost[end])) {
          bestCost[end] = comparisonCost;
          previousEnd[end] = start;
          wideCosts[end] = costRange;
        }`:`if (candidate < bestCost[end] || (previousEnd[end] == 0xffffffffu && isFiniteValue(candidate))) {
          bestCost[end] = candidate;
          previousEnd[end] = start;
        }`}
      }
    }
    // Backtracking visits the partition from the end; the first walk counts the change points.
    var cursor = seriesLength;
    loop {
      if (cursor == 0u || previousEnd[cursor] == 0xffffffffu || previousEnd[cursor] == 0u) {
        break;
      }
      found++;
      cursor = previousEnd[cursor];
    }
    ${s}
    ${c}
    let kept = min(found, MAXIMUM_CHANGE_POINTS);
    changePointCount[changePointCountOffset + cellIndex] = kept;
    for (var slot = 0u; slot < MAXIMUM_CHANGE_POINTS; slot++) {
      changePoints[changePointsOffset + cellIndex * MAXIMUM_CHANGE_POINTS + slot] = NO_CHANGE_POINT;
    }
    // The second walk writes the earliest change points: the j-th from the end is slot found - 1 - j.
    cursor = seriesLength;
    for (var walked = 0u; walked < found; walked++) {
      let segmentStart = previousEnd[cursor];
      let slot = found - 1u - walked;
      if (slot < kept) {
        changePoints[changePointsOffset + cellIndex * MAXIMUM_CHANGE_POINTS + slot] = position[segmentStart];
      }
      cursor = segmentStart;
    }
    ${l}
  } else {
    changePointCount[changePointCountOffset + cellIndex] = 0u;
    for (var slot = 0u; slot < MAXIMUM_CHANGE_POINTS; slot++) {
      changePoints[changePointsOffset + cellIndex * MAXIMUM_CHANGE_POINTS + slot] = NO_CHANGE_POINT;
    }
    ${s}
    ${U(t,e)}
    ${W(u)}
  }`}function U(e,t){return e.optimalCost?`if (seriesLength >= 1u) {
      optimalCost[optimalCostOffset + cellIndex] = ${G(t)};
    }`:``}function W(e){return e?`if (seriesLength == 0u) {
      ${e}
    }`:``}function G(e){switch(e){case`mean`:case`slope`:return`0.0`;case`poisson`:return`select(0.0, -2.0 * overallSum * log(overallRate), overallRate > 0.0)`;default:return`count * (log(TAU) + log(VARIANCE_FLOOR) + 1.0)`}}function K(e){switch(e){case`slope`:return`getSlopeOptimalCost(bestCost[seriesLength], scale, standardizationShift, select(0.0, f32(found) * dataPenalty, separateSlopePenalty), runtimeZero)`;case`mean`:return`select(bestCost[seriesLength], bitcast<f32>(0x7f800000u ^ runtimeZero), wideCosts[seriesLength] != 0u)`;case`poisson`:return`bestCost[seriesLength] - 2.0 * overallSum * log(overallRate)`;default:return`bestCost[seriesLength] + count * (log(TAU) + log(scale) + 1.0 + 2.0 * log(2.0) * f32(standardizationShift))`}}var q=16,J=8,Y=[`mean`,`slope`],X=[1,3],Z=M({parameters:P,caption:`Dixie fire NDVI, 16 real Sentinel-2 scenes (2017-2024), segmented per cell by a penalized cost.`,createInputs:async({reportInputProgress:e})=>({cube:await u(q,e),focus:{cell:0}}),build(e,t,n){let r=e.allocate(`parameters`,`float32`,2),a=e.allocate(`change-point-count`,`uint32`,m),o=e.allocate(`change-points`,`uint32`,m*J),c=new z({values:e.upload(`cube`,`float32`,t.cube).view,layout:`cell-major`,cellCount:m,sliceCount:q,cost:Y[n.cost],maximumChangePoints:J,parameters:r.view,output:{changePointCount:a.view,changePoints:o.view}});e.graph.add(c);let l=Float32Array.from({length:m},(e,n)=>t.cube[n*q]);return{outputs:{changePointCount:a,changePoints:o,fractions:e.upload(`fractions`,`float32`,s(q)),series:e.allocate(`series`,`float32`,q),context:e.upload(`context`,`float32`,i(l))},update:e=>r.write(c.getParameterValues({penalty:e.penalty,minimumSegmentLength:Math.max(e.minimumSegmentLength,X[e.cost])}))}},rebuildOn:[`cost`],buildCache:2,async afterRun({outputs:e,upload:t}){let n=await N(e.changePointCount);return{counts:t(`counts`,`float32`,i(Float32Array.from(n)))}},interaction:{kind:`probe`,hint:`hover a cell`,rest:[.27,.45],resolve(e,{inputs:i,outputs:a,values:s,world:c,peek:u}){let d=n(e.x,e.y,c);d>=0&&(i.focus.cell=d);let m=i.focus.cell,g=i.cube.slice(m*q,(m+1)*q);a.series.write(g);let _=[{shape:`box`,...p(m,c)}],v=u(a.changePointCount)?.[m]??0,y=u(a.changePoints),b=[];if(y)for(let e=0;e<Math.min(v,J);e++){let t=y[m*J+e];t!==4294967295&&b.push(t)}let x=[0,...b,q],S=[];for(let e=0;e<x.length-1;e++){let t=0,n=0;for(let r=x[e];r<x[e+1];r++)Number.isFinite(g[r])&&(t+=g[r],n++);if(!n)continue;let i=r(Math.min(l[1],Math.max(l[0],t/n)),c);S.push(h(o[x[e]],q,c),i,h(o[x[e+1]-1],q,c),i)}for(let e=0;s.cost===0&&e<S.length;e+=4)_.push({shape:`line`,from:[S[e],S[e+1]],to:[S[e+2],S[e+3]]});for(let e of b){let n=h((o[e-1]+o[e])/2,q,c);_.push({shape:`line`,from:[n,t[1]*c.height],to:[n,t[3]*c.height],dashed:!0})}return{glyphs:_,spotlight:null,readout:`${v} change points${b.length?`: ${b.map(e=>f[e]).join(`, `)}`:``} · cell [${m%48}, ${Math.floor(m/48)}]`}}},draw:({outputs:e,extra:n})=>[{layer:`raster`,context:!0,values:e.context,columns:80,rows:30,ramp:`grey`,range:[0,1]},{layer:`raster`,values:n.counts,columns:80,rows:30,ramp:`sequential`,range:[0,3],alpha:.85},{layer:`chart`,kind:`scatter`,values:e.series,xValues:e.fractions,xRange:[0,1],ramp:`sequential`,range:[l[0],l[1]],rectangle:t,radius:4}]});export{Z as default};