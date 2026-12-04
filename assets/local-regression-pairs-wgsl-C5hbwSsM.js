import{t as e}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t}from"./multiplication-rounding-error-wgsl-P721A62W.js";var n=`
${e}
${t}
${r()}`;function r(){return`
fn addRegressionPairs(left: vec2f, right: vec2f) -> vec2f {
  let high = left.x + right.x;
  let low = getAdditionRoundingError(left.x, right.x, high) + left.y + right.y;
  let combined = high + low;
  return vec2f(combined, getAdditionRoundingError(high, low, combined));
}
fn multiplyRegressionPair(value: vec2f, factor: f32) -> vec2f {
  let high = value.x * factor;
  let low = getMultiplicationRoundingError(value.x, factor, high) + value.y * factor;
  return addRegressionPairs(vec2f(high, 0.0), vec2f(low, 0.0));
}
fn multiplyRegressionPairs(first: vec2f, second: vec2f) -> vec2f {
  return addRegressionPairs(multiplyRegressionPair(first, second.x), multiplyRegressionPair(first, second.y));
}
fn divideRegressionPair(value: vec2f, denominator: vec2f) -> vec2f {
  let high = value.x / denominator.x;
  let remainder = addRegressionPairs(value, -multiplyRegressionPair(denominator, high));
  return addRegressionPairs(vec2f(high, 0.0), vec2f((remainder.x + remainder.y) / denominator.x, 0.0));
}
fn getRegressionResponseOrigin(minimum: f32, maximum: f32) -> f32 {
  // Keep zero for mixed signs; otherwise use the endpoint closest to zero. A negligible
  // positive extreme must not move a small positive neighborhood's origin toward that extreme.
  if ((minimum > 0.0 && minimum >= maximum * 0.5) ||
      (maximum < 0.0 && minimum * 0.5 >= maximum)) {
    return minimum * 0.5 + maximum * 0.5;
  }
  return max(minimum, min(0.0, maximum));
}
`}export{r as n,n as t};