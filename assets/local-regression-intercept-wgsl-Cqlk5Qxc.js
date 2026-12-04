import{t as e}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t}from"./multiplication-rounding-error-wgsl-P721A62W.js";var n=`-0.5 * count * (LN_TWO_PI + log(max(residualSum / count, MINIMUM_VARIANCE)) + 1.0)`,r=`
  let correctedDenominator = count - trace - 2.0;
  var logLikelihood = getNaN();
  var corrected = getNaN();
  if (count > 0.0) {
    if (residualSquares == 0.0) {
      logLikelihood = bitcast<f32>(0x7f800000u | (index & 0u));
      if (correctedDenominator > 0.0) { corrected = bitcast<f32>(0xff800000u | (index & 0u)); }
    } else if (residualSquares > 0.0) {
      let logVariance = log(residualSquares) - log(count);
      logLikelihood = -0.5 * count * (logVariance + 1.8378770664093453 + 1.0);
      if (correctedDenominator > 0.0) {
        corrected = ${i(`count`,`trace`,`correctedDenominator`,`logVariance`,`1.8378770664093453`)};
      }
    }
  }
  for (var slot = 0u; slot < 12u; slot++) {
    summary[summaryOffset + slot] = getNaN();
  }
  summary[summaryOffset] = residualSquares;
  summary[summaryOffset + 1u] = trace;
  summary[summaryOffset + 2u] = select(getNaN(), corrected, count > 0.0 && correctedDenominator > 0.0);
  summary[summaryOffset + 3u] = select(getNaN(), 1.0 - residualSquares / totalSquares, totalSquares > 0.0);
  summary[summaryOffset + 4u] = count;
  summary[summaryOffset + 6u] = singular;
  summary[summaryOffset + 7u] = select(getNaN(), residualSquares / (count - trace), count > trace);
  summary[summaryOffset + 10u] = select(getNaN(), logLikelihood, count > 0.0);
  summary[summaryOffset + 11u] = included;`;function i(e,t,n,r,i){return`${e} * ${r} + ${e} * ${i} + ${e} * (${e} + ${t}) / ${n}`}var a=`
${e}
${t}
fn subtractLocalRegressionInterceptProduct(state: vec2f, slope: f32, origin: f32) -> vec2f {
  let product = slope * origin;
  let next = state.x - product;
  let correction = state.y + getAdditionRoundingError(state.x, -product, next)
    - getMultiplicationRoundingError(slope, origin, product);
  return vec2f(next, correction);
}
`;export{i,r as n,n as r,a as t};