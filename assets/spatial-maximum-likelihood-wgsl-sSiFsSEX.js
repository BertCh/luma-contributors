import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t}from"./gpu-contributor-utils-OuVhDNj4.js";import{n}from"./spatial-maximum-likelihood-parameters-DDHmBJzI.js";import{t as r}from"./pairwise-sum-wgsl-iErcC5Or.js";function i(n,r){t(`spatial-maximum-likelihood-series`,`maximumPower`,n,2,256),e(`spatial-maximum-likelihood-series`,/^[A-Za-z_][A-Za-z0-9_]*$/.test(r),`bindingName must be a WGSL identifier`)}function a(e,t,n=`1.0`,r=!1){return i(e,t),`
fn getTraceOne(rho: f32) -> f32 {
  let norm = ${n};
  let t = rho * norm;
  var accumulator = 0.0;
  for (var step = 0u; step < ${e}u; step++) {
    let q = ${e}u - step;
    accumulator = accumulator * t + ${t}[${t}Offset + q - 1u];
  }
  return norm * (accumulator${r?` + getSeriesTailDerivative(t)`:``});
}

fn getLogDeterminantDerivative(rho: f32) -> f32 {
  return -getTraceOne(rho);
}

fn getTraceTwo(rho: f32) -> f32 {
  let norm = ${n};
  let t = rho * norm;
  var accumulator = 0.0;
  for (var step = 0u; step < ${e-1}u; step++) {
    let m = ${e-2}u - step;
    accumulator = accumulator * t + f32(m + 1u) * ${t}[${t}Offset + m + 1u];
  }
  return norm * norm * (accumulator${r?` + getSeriesTailSecond(t)`:``});
}
`}function o(e=n,t=32){return`
struct SearchResult {
  parameter: f32,
  localMaximumCount: u32,
  atBoundary: bool,
}

fn searchParameter(bound: f32) -> SearchResult {
  var best = getNaN();
  var bestObjective = -3.0e38;
  var bestAtBoundary = false;
  var count = 0u;
  let step = 2.0 * bound / ${e}.0;
  var previousParameter = -bound;
  var previous = getDerivative(previousParameter);
  // At a stationary lower endpoint inspect the closest representable inward point;
  // derivative zero alone also describes a minimum. Flat profiles retain the lower tie.
  let lowerInward = -bitcast<f32>(bitcast<u32>(bound) - 1u);
  let lowerInwardDerivative = getDerivative(lowerInward);
  if (previous < 0.0 || (previous == 0.0 && lowerInwardDerivative <= 0.0)) {
    let objective = getObjective(previousParameter);
    count = count + 1u;
    if (objective > bestObjective) {
      best = previousParameter;
      bestObjective = objective;
      bestAtBoundary = true;
    }
  }
  if (previous == 0.0 && lowerInwardDerivative > 0.0) {
    // A stationary minimum can precede an interior maximum in the first scan cell.
    // Seed that cell with the inward positive sign rather than the endpoint's zero.
    previous = lowerInwardDerivative;
    previousParameter = lowerInward;
  }
  var upperBoundaryCounted = false;
  for (var index = 1u; index <= ${e}u; index++) {
    var parameter = bound;
    if (index < ${e}u) {
      parameter = -bound + f32(index) * step;
    }
    let current = getDerivative(parameter);
    if (previous > 0.0 && current <= 0.0) {
      var low = previousParameter;
      var high = parameter;
      for (var iteration = 0u; iteration < ${t}u; iteration++) {
        let middle = 0.5 * (low + high);
        if (getDerivative(middle) > 0.0) {
          low = middle;
        } else {
          high = middle;
        }
      }
      // An exact stationary upper endpoint is a boundary candidate, just like the lower
      // endpoint. Preserve its value rather than rounding a bisection midpoint into the interior.
      let root = select(0.5 * (low + high), bound, index == ${e}u && current == 0.0 && high == bound);
      upperBoundaryCounted = upperBoundaryCounted || root == bound;
      let objective = getObjective(root);
      count = count + 1u;
      if (objective > bestObjective) {
        best = root;
        bestObjective = objective;
        bestAtBoundary = root == -bound || root == bound;
      }
    }
    previous = current;
    previousParameter = parameter;
  }
  let upperInward = bitcast<f32>(bitcast<u32>(bound) - 1u);
  let upperInwardDerivative = getDerivative(upperInward);
  if (!upperBoundaryCounted && (previous > 0.0 || (previous == 0.0 && upperInwardDerivative > 0.0))) {
    let objective = getObjective(bound);
    count = count + 1u;
    if (objective > bestObjective) {
      best = bound;
      bestObjective = objective;
      bestAtBoundary = true;
    }
  }
  return SearchResult(best, count, bestAtBoundary);
}
`}function s(e,t,n,i,a=`sum`){return r({count:i,name:a,term:`${e}[${e}Offset + ${t} + ${a}Item * ${n}]`})}function c(){return`
fn writeTableRow(row: u32, estimate: f32, standardError: f32) {
  let z = estimate / standardError;
  tableOut[tableOutOffset + row * 4u] = estimate;
  tableOut[tableOutOffset + row * 4u + 1u] = standardError;
  tableOut[tableOutOffset + row * 4u + 2u] = z;
  tableOut[tableOutOffset + row * 4u + 3u] = erfcValue(abs(z) * 0.70710678);
}
`}export{a as i,s as n,c as r,o as t};