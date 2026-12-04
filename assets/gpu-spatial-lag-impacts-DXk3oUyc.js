import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as i}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as a}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as o}from"./uint64-wgsl-j3I60ZlC.js";import{f as s,p as c,u as l}from"./spatial-maximum-likelihood-nodes-D7UdqALP.js";import{D as u,_ as d,j as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as h,u as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as _,r as v}from"./wgsl-common-BKrfDSni.js";function y(e){let t=n(e,[`id`,`coefficients`,`coefficientStride`,`rhoIndex`,`firstPredictorIndex`,`predictorCount`,`rowCount`,`maximumPower`,`traces`,`status`,`rhoBound`,`parameters`,`output`]),r=[`powerTraces`,`powerSums`,`infinityNorm`],i=[`impacts`];return Object.freeze({...t,traces:n(t.traces,r),output:n(t.output,i)})}function b(e){return`
${r}
${i}
${a}
${o}
const IMPACT_EPSILON: f32 = 0x1p-23;
const IMPACT_TOLERANCE: f32 = ${l};
// Even the largest binary32 significand is finite at this frexp exponent.
const IMPACT_MAXIMUM_FINITE_EXPONENT: i32 = 128;
const INDIRECT_IMPACT_SERIES: u32 = 0u;
const TOTAL_IMPACT_SERIES: u32 = 1u;
const DIRECT_IMPACT_SERIES: u32 = 2u;

struct ImpactFloatParts {
  fraction: f32,
  exponent: i32
}

fn getImpactFloatParts(value: f32) -> ImpactFloatParts {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude > 0u && magnitude < 0x00800000u) {
    // Decode the input before doing float arithmetic, which may flush a subnormal to zero.
    let parts = frexp(f32(magnitude));
    return ImpactFloatParts(select(parts.fract, -parts.fract, (bits >> 31u) != 0u), parts.exp - 149);
  }
  let parts = frexp(value);
  return ImpactFloatParts(parts.fract, parts.exp);
}

fn getImpactSignificand(parts: ImpactFloatParts) -> u32 {
  // Each nonzero fraction is normalized to [.5, 1) in magnitude.
  return (bitcast<u32>(parts.fraction) & 0x007fffffu) | 0x00800000u;
}

fn isImpactBoundSatisfied(rho: f32, norm: f32, boundBits: u32) -> bool {
  let rhoBits = bitcast<u32>(rho) & 0x7fffffffu;
  let normBits = bitcast<u32>(norm);
  let normMagnitude = normBits & 0x7fffffffu;
  if (boundBits == 0u || boundBits >= 0x7f800000u ||
      rhoBits >= 0x7f800000u || normMagnitude >= 0x7f800000u ||
      (normBits > 0x80000000u)) {
    return false;
  }
  if (rhoBits == 0u || normMagnitude == 0u) {
    return true;
  }
  let rhoParts = getImpactFloatParts(rho);
  let normParts = getImpactFloatParts(norm);
  let boundParts = getImpactFloatParts(bitcast<f32>(boundBits));
  let shift = boundParts.exponent - rhoParts.exponent - normParts.exponent;
  // The product of normalized fractions is in [.25, 1). Only two aligned
  // exponents can overlap. Compare the complete 48-bit product in that case.
  if (shift > 0) { return true; }
  if (shift < -1) { return false; }
  let product = multiplyUint32Wide(getImpactSignificand(rhoParts), getImpactSignificand(normParts));
  let limit = shiftLeftUint64(vec2<u32>(0u, getImpactSignificand(boundParts)), u32(24 + shift));
  return isLessUint64(product, limit);
}

fn publishImpact(parts: ImpactFloatParts) -> f32 {
  let sign = bitcast<u32>(parts.fraction) & 0x80000000u;
  if (parts.fraction == 0.0 || parts.exponent < -149) {
    return bitcast<f32>(sign);
  }
  if (parts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT) {
    return bitcast<f32>(sign | 0x7f800000u);
  }
  // Keep the first scale normal and finite even at the ends of the float32 range.
  let firstExponent = clamp(parts.exponent, -125, 126);
  return ldexp(ldexp(parts.fraction, firstExponent), parts.exponent - firstExponent);
}

fn carryImpactExponent(fraction: f32, exponent: i32) -> f32 {
  if (fraction == 0.0) {
    return bitcast<f32>(bitcast<u32>(fraction) & 0x80000000u);
  }
  let parts = frexp(fraction);
  return publishImpact(ImpactFloatParts(parts.fract, exponent + parts.exp));
}

fn impactProductMayOverflow(coefficient: f32, multiplier: f32) -> bool {
  let coefficientExponent = (bitcast<u32>(coefficient) >> 23u) & 255u;
  let multiplierExponent = (bitcast<u32>(multiplier) >> 23u) & 255u;
  // The two frexp exponents sum to the biased sum minus 252. A sum of 128
  // can be at the edge of the float32 range. Stay on the original path below it.
  return coefficientExponent + multiplierExponent >= 380u &&
    max(coefficientExponent, multiplierExponent) < 255u;
}

fn getAverageWideImpactParts(coefficient: f32, multiplier: f32) -> ImpactFloatParts {
  let coefficientParts = getImpactFloatParts(coefficient);
  let multiplierParts = getImpactFloatParts(multiplier);
  let parts = frexp(coefficientParts.fraction * multiplierParts.fraction / ROWS);
  return ImpactFloatParts(parts.fract,
    coefficientParts.exponent + multiplierParts.exponent + parts.exp);
}

fn averageWideImpact(coefficient: f32, multiplier: f32) -> f32 {
  if (multiplier == ROWS) { return coefficient; }
  return publishImpact(getAverageWideImpactParts(coefficient, multiplier));
}

fn subtractWideImpacts(total: ImpactFloatParts, direct: ImpactFloatParts, roundingMask: u32) -> f32 {
  // Align to the larger exponent so neither significand has to scale up.
  let commonExponent = max(total.exponent, direct.exponent);
  let alignedTotal = ldexp(total.fraction, total.exponent - commonExponent);
  let alignedDirect = ldexp(direct.fraction, direct.exponent - commonExponent);
  let difference = getRoundedDifference(alignedTotal, alignedDirect, roundingMask);
  if (difference == 0.0) { return 0.0; }
  return carryImpactExponent(difference, commonExponent);
}

struct ImpactEstimate {
  parts: ImpactFloatParts,
  relativeError: f32
}

fn canCertifyExactImpactOperand(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  // Nonzero operands of magnitude at least 2^-39 keep the rounding residuals
  // in the range covered by the shared addition and multiplication helpers.
  return magnitude == 0u || (magnitude >= 0x2c000000u && magnitude < 0x7f800000u);
}

fn estimateImpact(rhoParts: ImpactFloatParts, normParts: ImpactFloatParts,
    coefficient: ImpactFloatParts, accumulator: f32, accumulatorError: f32,
    roundingMask: u32) -> ImpactEstimate {
  let accumulatorParts = getImpactFloatParts(accumulator);
  let scaledRho = bitcast<f32>(bitcast<u32>(rhoParts.fraction * normParts.fraction) ^ roundingMask);
  let scaledAccumulator = bitcast<f32>(bitcast<u32>(scaledRho * accumulatorParts.fraction) ^ roundingMask);
  let numerator = bitcast<f32>(bitcast<u32>(scaledAccumulator * coefficient.fraction) ^ roundingMask);
  let quotient = bitcast<f32>(bitcast<u32>(numerator / ROWS) ^ roundingMask);
  let backProduct = bitcast<f32>(bitcast<u32>(quotient * ROWS) ^ roundingMask);
  // All significand products and the back product are normal. Their residuals
  // and the division's back-substitution error bound the publication error.
  let rhoError = abs(getMultiplicationRoundingError(rhoParts.fraction, normParts.fraction, scaledRho));
  let scaledError = abs(getMultiplicationRoundingError(scaledRho, accumulatorParts.fraction, scaledAccumulator));
  let productError = abs(getMultiplicationRoundingError(scaledAccumulator, coefficient.fraction, numerator));
  let divisionError = abs(getRoundedDifference(numerator, backProduct, roundingMask)) +
    abs(getMultiplicationRoundingError(quotient, ROWS, backProduct));
  let relativeError = (accumulatorError / abs(accumulator) + rhoError / abs(scaledRho) +
    scaledError / abs(scaledAccumulator) + productError / abs(numerator) +
    divisionError / abs(backProduct)) * (1.0 + 32.0 * IMPACT_EPSILON);
  let parts = frexp(quotient);
  let exponent = rhoParts.exponent + normParts.exponent + coefficient.exponent +
    accumulatorParts.exponent + parts.exp;
  return ImpactEstimate(ImpactFloatParts(parts.fract, exponent), relativeError);
}

fn refineLagImpact(rho: f32, norm: f32, coefficient: f32, original: f32, series: u32,
    allowExceptionalResults: bool) -> f32 {
  // The infinity norm from the traces has a clear sign bit. Use that runtime bit
  // as an integer barrier so each high word is rounded before its residual is read.
  let roundingMask = bitcast<u32>(norm) & 0x80000000u;
  let rhoParts = getImpactFloatParts(rho);
  let normParts = getImpactFloatParts(norm);
  let coefficientParts = getImpactFloatParts(coefficient);
  let rhoFraction = rhoParts.fraction * normParts.fraction;
  let rhoExponent = rhoParts.exponent + normParts.exponent;
  let scaledRho = carryImpactExponent(rhoFraction, rhoExponent);
  let rhoFractionError = getMultiplicationRoundingError(rhoParts.fraction, normParts.fraction, rhoFraction);
  let rhoResidual = carryImpactExponent(rhoFractionError, rhoExponent);
  let ratio = abs(scaledRho) + abs(rhoResidual);
  // Error propagation also applies above unit magnitude for a finite polynomial.
  if (!isFiniteValue(ratio)) {
    return original;
  }
  var leading = 0.0;
  var correction = 0.0;
  var errorBound = 0.0;
  var exactSeries = allowExceptionalResults && rhoFractionError == 0.0 && scaledRho != 0.0 &&
    canCertifyExactImpactOperand(scaledRho);
  for (var step = ${e+1}u; step > 0u; step--) {
    let power = step - 1u;
    var traceValue = 0.0;
    var sumValue = ROWS;
    if (power > 0u) {
      if (series == DIRECT_IMPACT_SERIES) {
        sumValue = powerTraces[powerTracesOffset + power - 1u];
      } else {
        sumValue = powerSums[powerSumsOffset + power - 1u];
        if (series == INDIRECT_IMPACT_SERIES) {
          traceValue = powerTraces[powerTracesOffset + power - 1u];
        }
      }
    } else if (series == INDIRECT_IMPACT_SERIES) {
      break;
    }
    let difference = getRoundedDifference(sumValue, traceValue, roundingMask);
    let product = bitcast<f32>(bitcast<u32>(leading * scaledRho) ^ roundingMask);
    let next = getRoundedDifference(product, -difference, roundingMask);
    let differenceError = getAdditionRoundingError(sumValue, -traceValue, difference);
    let productError = getMultiplicationRoundingError(leading, scaledRho, product);
    let sumError = getAdditionRoundingError(product, difference, next);
    if (exactSeries) {
      // The previous step already certified leading. Restrict the other operands and
      // results so that a zero residual cannot be an underflow or nonfinite sentinel.
      exactSeries = canCertifyExactImpactOperand(sumValue) && canCertifyExactImpactOperand(traceValue) &&
        canCertifyExactImpactOperand(product) && canCertifyExactImpactOperand(difference) &&
        canCertifyExactImpactOperand(next) && differenceError == 0.0 && productError == 0.0 &&
        sumError == 0.0;
    }
    let propagated = correction * scaledRho;
    let rhoError = leading * rhoResidual;
    let correctionMagnitude = abs(propagated) + abs(rhoError) + abs(differenceError) +
      abs(productError) + abs(sumError);
    // The new residual includes the high-word rounding errors. Bound rounding of its
    // products and additions, the omitted correction * rhoResidual cross term, and the
    // shared helpers' tiny omissions. The inflation covers rounding in the bound itself.
    errorBound = (errorBound * ratio + 8.0 * IMPACT_EPSILON * correctionMagnitude +
      abs(correction) * abs(rhoResidual) + 0x1p-103 * (abs(leading) + abs(correction)) +
      0x1p-101) * (1.0 + 16.0 * IMPACT_EPSILON);
    correction = propagated + rhoError + differenceError + productError + sumError;
    leading = next;
  }
  if (exactSeries && leading == 0.0) {
    return 0.0;
  }
  let accumulator = getRoundedDifference(leading, -correction, roundingMask);
  if (!isFiniteValue(accumulator) || accumulator == 0.0 || !isFiniteValue(errorBound)) {
    return original;
  }
  let accumulatorError = errorBound + abs(getAdditionRoundingError(leading, correction, accumulator));
  let unit = ImpactFloatParts(0.5, 1);
  var estimate: ImpactEstimate;
  if (series == INDIRECT_IMPACT_SERIES) {
    estimate = estimateImpact(rhoParts, normParts, coefficientParts, accumulator, accumulatorError, roundingMask);
  } else {
    estimate = estimateImpact(unit, unit, coefficientParts, accumulator, accumulatorError, roundingMask);
  }
  if (!(estimate.relativeError <= IMPACT_TOLERANCE / (1.0 + IMPACT_TOLERANCE))) {
    return original;
  }
  if (allowExceptionalResults && estimate.parts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT) {
    // Certify overflow only when the lower magnitude bound is at least 2^128.
    // With the admitted relative error, exponent 130 or larger always clears that
    // bound. At 129, 2^128 corresponds to a significand of .5. Allow for rounding
    // when forming the lower bound as well.
    let minimumFraction = abs(estimate.parts.fraction) *
      (1.0 - estimate.relativeError - 4.0 * IMPACT_EPSILON);
    if (estimate.parts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT + 1 || minimumFraction >= 0.5) {
      return publishImpact(estimate.parts);
    }
    return original;
  }
  let estimatedValue = publishImpact(estimate.parts);
  if (!isFiniteValue(estimatedValue) || abs(estimatedValue) < 0x1p-126) {
    return original;
  }
  // Replace a finite legacy word only when even the nearest end of the
  // interval proves it outside tolerance. Keep borderline legacy words.
  let relativeLimit = (IMPACT_TOLERANCE + (1.0 + IMPACT_TOLERANCE) * estimate.relativeError) *
    (1.0 + 8.0 * IMPACT_EPSILON);
  if (!isFiniteValue(original) ||
      abs(original - estimatedValue) > relativeLimit * abs(estimatedValue)) {
    return estimatedValue;
  }
  return original;
}
`}var x=2**-149,S=34028234663852886e22;function C(t,n,r){e(t,n===void 0||!r,`rhoBound and parameters are mutually exclusive`);let i=n??1;return m(t,`rhoBound`,i,x,S),Math.fround(i)}var w=`infinityNorm[infinityNormOffset]`,T=`GPUSpatialLagImpacts`,E=2**-23,D=2**-126,O=4294967295,k=class{id;props;rhoBound;constructor(e){e=y(e);let t=e.id??`spatial-lag-impacts`;this.id=t,this.props=e;let{predictorCount:n,maximumPower:r,coefficientStride:i,rhoIndex:a,rowCount:o}=e,s=e.firstPredictorIndex??1;if(d(t,`predictorCount`,n),d(t,`rowCount`,o),d(t,`maximumPower`,r,1,256),d(t,`coefficientStride`,i),d(t,`rhoIndex`,a,0,O),d(t,`firstPredictorIndex`,s,0,O),a>=s&&a<s+n)throw Error(`${t} rhoIndex must not be a predictor row`);this.rhoBound=C(t,e.rhoBound,e.parameters!==void 0),f(e.coefficients,[`float32`],`${t} coefficients`);let c=Math.max(a,s+n-1);if(d(t,`coefficient element count`,c*i+1,1,O),e.coefficients.length<c*i+1)throw Error(`${t} coefficients must hold every predictor row and the rho row`);if(f(e.traces.powerTraces,[`float32`],`${t} traces.powerTraces`),f(e.traces.powerSums,[`float32`],`${t} traces.powerSums`),e.traces.powerTraces.length<r||e.traces.powerSums.length<r)throw Error(`${t} traces must hold maximumPower float32 values each`);if(f(e.traces.infinityNorm,[`float32`],`${t} traces.infinityNorm`),e.traces.infinityNorm.length<1)throw Error(`${t} traces.infinityNorm must hold one float32 value`);if(e.status&&(f(e.status,[`uint32`],`${t} status`),d(t,`status.length`,e.status.length)),e.parameters!==void 0&&(f(e.parameters,[`float32`],`${t} parameters`),d(t,`parameters.length`,e.parameters.length,1,1)),f(e.output.impacts,[`float32`],`${t} output.impacts`),e.output.impacts.length<n*3)throw Error(`${t} output.impacts must hold predictorCount * 3 float32 values`);p(t,e.output,{coefficients:e.coefficients,...e.traces,status:e.status,parameters:e.parameters})}getCommandNodes(e){let{id:n,props:r}=this;t(e,n,{coefficients:r.coefficients,...r.traces,status:r.status,parameters:r.parameters,impacts:r.output.impacts});let{predictorCount:i,maximumPower:a,rowCount:o,coefficientStride:d,rhoIndex:f}=r,p=r.firstPredictorIndex??1,m=new Uint32Array(Float32Array.of(this.rhoBound).buffer)[0];u(n,e,[r.coefficients,r.traces.powerTraces,r.traces.powerSums,r.traces.infinityNorm,r.status,r.parameters,r.output.impacts]);let y=[{name:`coefficients`,view:r.coefficients,type:`f32`,access:`read`},{name:`powerTraces`,view:r.traces.powerTraces,type:`f32`,access:`read`},{name:`powerSums`,view:r.traces.powerSums,type:`f32`,access:`read`},{name:`infinityNorm`,view:r.traces.infinityNorm,type:`f32`,access:`read`},...r.status?[{name:`status`,view:r.status,type:`u32`,access:`read`}]:[],...r.parameters?[{name:`parameters`,view:r.parameters,type:`f32`,access:`read`}]:[],{name:`impacts`,view:r.output.impacts,type:`f32`,access:`read_write`}];return[h(e,{id:`${n}-impacts`,operation:T,variant:`impacts`,bindings:y,invocationCount:i,declarations:`${v}
${_}
const ROWS: f32 = ${o}.0;
const STRIDE: u32 = ${d}u;
const RHO_ROW: u32 = ${f}u;
const FIRST_ROW: u32 = ${p}u;
${r.parameters?``:`const RHO_BOUND_BITS: u32 = ${m}u;`}
${c(a,`powerTraces`,o,w)}
${s(a,`powerSums`,o,w)}
${b(a)}
fn averageImpact(beta: f32, multiplier: f32) -> f32 {
  if (impactProductMayOverflow(beta, multiplier)) {
    return averageWideImpact(beta, multiplier);
  }
  return beta * multiplier / ROWS;
}

fn recoverIndirectImpact(rho: f32, beta: f32, indirect: f32) -> f32 {
  let norm = ${w};
  let scaledRho = rho * norm;
  let ratio = max(abs(scaledRho), ${g(D)});
  var accumulator = 0.0;
  var propagatedMagnitude = 0.0;
  var magnitude = 0.0;
  var roundingMagnitude = 0.0;
  for (var power = ${a}u; power > 0u; power--) {
    let difference = powerSums[powerSumsOffset + power - 1u] - powerTraces[powerTracesOffset + power - 1u];
    accumulator = accumulator * scaledRho + difference;
    propagatedMagnitude = magnitude * ratio;
    magnitude = propagatedMagnitude + abs(difference);
    roundingMagnitude = roundingMagnitude * ratio + magnitude;
  }
  // Weight the roundoff of each Horner step by its remaining powers of |rho * norm|.
  // Also allow flush-to-zero in the Horner steps and the leading product used in them.
  let rhoUnderflowBound = select(0.0, propagatedMagnitude,
    abs(scaledRho) < ${g(D)});
  let errorBound = ${g(E)} *
    (2.0 * roundingMagnitude + 4.0 * magnitude) + rhoUnderflowBound +
    ${g(4*a*D)};
  // Leave half the tolerance for each side of the comparison with total - direct.
  if (!isFiniteValue(errorBound) || !isFiniteValue(accumulator) || accumulator == 0.0 ||
      errorBound > ${g(l/2)} * abs(accumulator)) {
    return indirect;
  }
  let recovered = evaluateIndirectImpact(rho, norm, beta, scaledRho, accumulator);
  if (isFiniteValue(recovered) && abs(recovered) >= ${g(D)} &&
      (!isFiniteValue(indirect) ||
      abs(indirect - recovered) > ${g(l)} * abs(recovered))) {
    return recovered;
  }
  return indirect;
}

fn evaluateIndirectImpact(rho: f32, norm: f32, beta: f32, scaledRho: f32, accumulator: f32) -> f32 {
  let multiplier = scaledRho * accumulator;
  if (min(abs(scaledRho), abs(multiplier)) >= ${g(D)}) {
    return averageImpact(beta, multiplier);
  }
  // Keep the leading rho * norm exponent until beta and the row average are included.
  let rhoParts = frexp(rho);
  let normParts = frexp(norm);
  let betaParts = frexp(beta);
  let accumulatorParts = frexp(accumulator);
  let resultParts = frexp(rhoParts.fract * normParts.fract * betaParts.fract * accumulatorParts.fract / ROWS);
  let exponent = rhoParts.exp + normParts.exp + betaParts.exp + accumulatorParts.exp + resultParts.exp;
  if (exponent > 128) {
    return bitcast<f32>((bitcast<u32>(resultParts.fract) & 0x80000000u) | 0x7f800000u);
  }
  return ldexp(resultParts.fract, exponent);
}`,body:`let rho = coefficients[coefficientsOffset + RHO_ROW * STRIDE];
  let beta = coefficients[coefficientsOffset + (FIRST_ROW + index) * STRIDE];
  var usable = isImpactBoundSatisfied(rho, ${w}, ${r.parameters?`bitcast<u32>(parameters[parametersOffset])`:`RHO_BOUND_BITS`});
${r.status?`  usable = usable && status[statusOffset] == 0u;
`:``}  var direct = getNaN();
  var indirect = getNaN();
  var total = getNaN();
  if (usable) {
    let trace = getSpatialMultiplierTrace(rho);
    let sum = getSpatialMultiplierTotal(rho);
    let directProductMayOverflow = impactProductMayOverflow(beta, trace);
    let totalProductMayOverflow = impactProductMayOverflow(beta, sum);
    // A multiplier equal to ROWS returns the finite coefficient on the wide path.
    if (directProductMayOverflow && totalProductMayOverflow && trace != ROWS && sum != ROWS) {
      let directParts = getAverageWideImpactParts(beta, trace);
      let totalParts = getAverageWideImpactParts(beta, sum);
      let signDifference = bitcast<u32>(totalParts.fraction) ^ bitcast<u32>(directParts.fraction);
      if (directParts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT &&
          totalParts.exponent > IMPACT_MAXIMUM_FINITE_EXPONENT && (signDifference >> 31u) == 0u) {
        let roundingMask = bitcast<u32>(${w}) & 0x80000000u;
        indirect = subtractWideImpacts(totalParts, directParts, roundingMask);
      }
      direct = publishImpact(directParts);
      total = publishImpact(totalParts);
    } else {
      direct = averageImpact(beta, trace);
      total = averageImpact(beta, sum);
    }
    // The indirect series can be finite even if a full impact overflows at publication.
    let directBits = bitcast<u32>(direct);
    let totalBits = bitcast<u32>(total);
    let directOverflow = (directBits & 0x7fffffffu) == 0x7f800000u;
    let totalOverflow = (totalBits & 0x7fffffffu) == 0x7f800000u;
    let fullImpactsOverflow = directOverflow || totalOverflow;
    let sameSignFullOverflow = directOverflow && totalOverflow && ((totalBits ^ directBits) >> 31u) == 0u;
    let canRecover = rho != 0.0 && ${w} != 0.0 && beta != 0.0 && isFiniteValue(beta) &&
      isFiniteValue(trace) && isFiniteValue(sum);
    if (!fullImpactsOverflow) {
      indirect = total - direct;
    } else if (totalOverflow && !sameSignFullOverflow) {
      indirect = total;
    } else if (!totalOverflow && directOverflow) {
      indirect = bitcast<f32>(directBits ^ 0x80000000u);
    }
    // Compare rounding in the full impacts with the accuracy needed by their difference.
    let subtractiveCancellation = isFiniteValue(indirect) &&
      abs(indirect) * ${g(l)} <=
        ${g(2*E)} * max(abs(total), abs(direct));
    if (canRecover && (fullImpactsOverflow || subtractiveCancellation)) {
      indirect = recoverIndirectImpact(rho, beta, indirect);
    }
    // Near the unit boundary, Horner's longer effective memory can also make the
    // two full polynomials inaccurate. Include this case even when subtraction
    // of their rounded values does not by itself appear dangerous.
    let nearUnitBoundary = abs(rho * ${w}) >= 0.875;
    if (canRecover && (subtractiveCancellation || nearUnitBoundary || !isFiniteValue(indirect) ||
        directProductMayOverflow || totalProductMayOverflow)) {
      indirect = refineLagImpact(rho, ${w}, beta, indirect, INDIRECT_IMPACT_SERIES, sameSignFullOverflow);
    }
    // Small full multipliers can lose relative accuracy in the constant term too.
    // Keep the ordinary full-impact arithmetic until that cancellation is plausible.
    if (canRecover && nearUnitBoundary) {
      if (abs(sum) < 0.125 * ROWS) {
        total = refineLagImpact(rho, ${w}, beta, total, TOTAL_IMPACT_SERIES, false);
      }
      if (abs(trace) < 0.125 * ROWS) {
        direct = refineLagImpact(rho, ${w}, beta, direct, DIRECT_IMPACT_SERIES, false);
      }
    }
  }
  impacts[impactsOffset + index * 3u] = direct;
  impacts[impactsOffset + index * 3u + 1u] = indirect;
  impacts[impactsOffset + index * 3u + 2u] = total;`})]}};export{k as t};