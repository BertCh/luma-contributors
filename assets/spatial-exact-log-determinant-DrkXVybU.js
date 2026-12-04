import{j as e}from"./gpu-contributor-utils-OuVhDNj4.js";import{t}from"./pairwise-sum-wgsl-iErcC5Or.js";import{t as n}from"./multiplication-rounding-error-wgsl-P721A62W.js";var r=1024;function i(t,n,i){if(n.logDeterminant!==void 0&&![`series`,`exact`].includes(n.logDeterminant))throw Error(`${t} logDeterminant must be 'series' or 'exact'`);if(n.logDeterminant!==`exact`){if(n.eigenvalues)throw Error(`${t} eigenvalues need logDeterminant 'exact'`);return!1}if(i>1024)throw Error(`${t} logDeterminant 'exact' received ${i} spectrum values; supports at most ${r}; use the trace series or a panel entity spectrum`);if(!n.eigenvalues)throw Error(`${t} logDeterminant 'exact' needs eigenvalues (getSpatialWeightsEigenvalues)`);if(e(n.eigenvalues,[`float32`],`${t} eigenvalues`),n.eigenvalues.length!==i)throw Error(`${t} eigenvalues length ${n.eigenvalues.length} must equal spectrum row count ${i}`);return!0}function a(e,r,i=1){let a=n=>`${t({count:`${r}u`,name:`total`,setup:`let lambda = ${e}[${e}Offset + totalItem];
    let ratio = lambda / getSpatialExactFactor(rho, lambda);`,term:`(${n})`})}
  return total * ${i}.0;`;return`
${n}
fn getSpatialExactFactor(rho: f32, eigenvalue: f32) -> f32 {
  let product = rho * eigenvalue;
  if (product >= 0.5 && product <= 1.5) {
    // Rebalance exact powers of two so even very unequal operands are normal and bounded.
    let first = frexp(rho);
    let second = frexp(eigenvalue);
    let residual = getMultiplicationRoundingError(
      ldexp(first.fract, first.exp + second.exp), second.fract, product);
    // Form 1-product in integer significand units. Metal fast math must not regroup the
    // following correction as 1-(product+residual), which would discard the small factor.
    let productBits = bitcast<u32>(product);
    let exponent = i32((productBits >> 23u) & 0xffu) - 150;
    let significand = (productBits & 0x7fffffu) | 0x800000u;
    let unitSignificand = 1u << u32(-exponent);
    let roundedFactor = ldexp(f32(i32(unitSignificand) - i32(significand)), exponent);
    return roundedFactor - residual;
  }
  return 1.0 - product;
}

fn getSpatialLogAbsoluteFactor(rho: f32, eigenvalue: f32) -> f32 {
  let product = rho * eigenvalue;
  if (product >= 0.5 && product <= 1.5) {
    let factor = getSpatialExactFactor(rho, eigenvalue);
    if (factor != 0.0) { return log(abs(factor)); }
    // Nonfinite constant expressions are shader-creation errors in WGSL.
    var negativeInfinityBits = 0xff800000u;
    return bitcast<f32>(negativeInfinityBits);
  }
  // The log magnitude is representable even when finite operands overflow on multiplication.
  if ((bitcast<u32>(product) & 0x7fffffffu) == 0x7f800000u) {
    return log(abs(rho)) + log(abs(eigenvalue));
  }
  // WGSL has no log1p. Near zero this series retains terms lost by subtracting from 1.
  // At |product| < 0.01 the omitted term is below 2.1e-11.
  if (abs(product) < 0.01) {
    return -product * (1.0 + product * (0.5 + product * (1.0 / 3.0 + product * 0.25)));
  }
  return log(abs(1.0 - product));
}

fn getSpatialLogDeterminant(rho: f32) -> f32 {
  ${a(`getSpatialLogAbsoluteFactor(rho, lambda)`)}
}

fn getTraceOne(rho: f32) -> f32 {
  ${a(`ratio`)}
}

fn getLogDeterminantDerivative(rho: f32) -> f32 {
  return -getTraceOne(rho);
}

fn getTraceTwo(rho: f32) -> f32 {
  ${a(`ratio * ratio`)}
}
`}export{a as n,i as r,r as t};