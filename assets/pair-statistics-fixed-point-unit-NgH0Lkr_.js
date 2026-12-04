import{d as e}from"./construction-snapshot-DoJVhTks.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as n}from"./column-quantiles-nodes-BuLNKdBI.js";import{t as r}from"./pair-statistics-grid-CQCoViRy.js";import{t as i}from"./scaled-quotient-wgsl-UDyhQag6.js";var a=`
${i}
fn getPairStatisticsFixedPointScale(unit: f32, unitPower: i32) -> f32 {
  // First f32 above 2^-104: 2^24 / unit is finite at and above this value.
  // Keep the original arithmetic whenever its reciprocal is representable.
  // A nonzero stored exponent does not imply an unrepresentable reciprocal.
  // A subnormal physical unit may flush here: it is below the normal threshold either way,
  // and the fallback retains the original mantissa and exponent.
  let physicalUnit = ldexp(unit, unitPower);
  if (physicalUnit >= ${2**-104*(1+2**-23)}) { return 16777216.0 / physicalUnit; }
  return 0.0;
}
fn scalePairStatisticsAmount(amount: f32, unit: f32, unitPower: i32, scale: f32) -> f32 {
  if (scale > 0.0) { return amount * scale; }
  if (unit > 0.0) { return getScaledQuotient(amount, unit, 1.0, 24 - unitPower); }
  // Retain the original zero-unit arithmetic and nonfinite-term filtering.
  return amount * scale;
}
// The histogram's nonzero amount is a normal integer, and a selected scale is normal.
// Divide their exact 24-bit significands and round once, ties to even. Float division here
// could lower to a rounded (or flushed) reciprocal and lose the required quotient rounding.
fn getPairStatisticsDecodedQuotient(amount: f32, scale: f32) -> f32 {
  let amountBits = bitcast<u32>(amount);
  let magnitude = amountBits & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x7f800000u) { return amount; }
  let sign = amountBits & 0x80000000u;
  let scaleBits = bitcast<u32>(scale);
  var numerator = (magnitude & 0x7fffffu) | 0x800000u;
  let denominator = (scaleBits & 0x7fffffu) | 0x800000u;
  var exponent = i32(magnitude >> 23u) - i32(scaleBits >> 23u);
  if (numerator < denominator) { numerator <<= 1u; exponent -= 1; }
  if (exponent < -150) { return bitcast<f32>(sign); }
  if (exponent == -150) {
    return bitcast<f32>(sign | select(0u, 1u, numerator > denominator));
  }
  var quotient = 1u;
  var remainder = numerator - denominator;
  // At most 23 fractional bits; a subnormal result needs fewer before rounding.
  let fractionBits = u32(clamp(exponent + 149, 0, 23));
  for (var digit = 0u; digit < fractionBits; digit++) {
    remainder <<= 1u;
    quotient <<= 1u;
    if (remainder >= denominator) { remainder -= denominator; quotient |= 1u; }
  }
  let doubledRemainder = remainder << 1u;
  if (doubledRemainder > denominator || (doubledRemainder == denominator && (quotient & 1u) != 0u)) {
    quotient += 1u;
  }
  if (exponent < -126) { return bitcast<f32>(sign | quotient); }
  if (quotient == 0x1000000u) { quotient >>= 1u; exponent += 1; }
  if (exponent > 127) { return bitcast<f32>(sign | 0x7f800000u); }
  return bitcast<f32>(sign | (u32(exponent + 127) << 23u) | (quotient & 0x7fffffu));
}
fn decodePairStatisticsAmount(amount: f32, unit: f32, unitPower: i32, scale: f32) -> f32 {
  if (scale > 0.0) { return getPairStatisticsDecodedQuotient(amount, scale); }
  if (unit > 0.0) {
    // Multiplying unit by 2^-24 first could underflow. Combine bounded
    // mantissas and integer exponents so compiler reassociation cannot do so.
    let numerator = frexp(amount);
    let factor = frexp(unit);
    return ldexp(numerator.fract * factor.fract, numerator.exp + factor.exp - 24 + unitPower);
  }
  return 0.0;
}`,o=2**-32,s=2**-12,c=1.3489795,l=1e-30;function u(i,a){let{id:u,operation:d,values:f,mask:p,statistics:m}=a,h=f.length,g=e(i,`${u}-unit-parameters`,`float32`,6),_=e(i,`${u}-unit-quantiles`,`float32`,2),v=e(i,`${u}-unit-valid-count`,`uint32`,1),y=e(i,`${u}-unit-variance`,`float32`,2),b=a.population?e(i,`${u}-unit-population`,`uint32`,h):p,x=[];return a.population&&x.push(t(i,{id:`${u}-unit-population`,operation:d,variant:`unit-population`,invocationCount:h,bindings:[{name:`cellKeys`,view:a.population.cellKeys,type:`u32`,access:`read`},{name:`populationMask`,view:b,type:`u32`,access:`read_write`}],body:`populationMask[populationMaskOffset + index] = select(0u, 1u, cellKeys[cellKeysOffset + index] < ${a.population.cellCount}u);`})),x.push(t(i,{id:`${u}-unit-parameters`,operation:d,variant:`unit-parameters`,bindings:[{name:`quantileParameters`,view:g,type:`f32`,access:`read_write`}],invocationCount:1,body:`quantileParameters[quantileParametersOffset] = 3.0;
  quantileParameters[quantileParametersOffset + 1u] = 0.0;
  quantileParameters[quantileParametersOffset + 2u] = 1.0;
  quantileParameters[quantileParametersOffset + 3u] = 0.0;
  quantileParameters[quantileParametersOffset + 4u] = 0.25;
  quantileParameters[quantileParametersOffset + 5u] = 0.75;`}),...n(i,{id:`${u}-unit-quantile`,operation:d,values:f,mask:b,parameters:g,quantileCount:2,output:{quantiles:_,validCount:v}}),t(i,{id:`${u}-unit-variance`,operation:d,variant:`unit-variance`,bindings:[{name:`statistics`,view:m,type:`f32`,access:`read`},{name:`quantiles`,view:_,type:`f32`,access:`read`},{name:`unitVariance`,view:y,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${r}
const MOMENTS: u32 = ${h}u;`,body:`let variance = statistics[statisticsOffset + MOMENTS + 2u] / statistics[statisticsOffset + MOMENTS];
  let unitPower = select(0.0, -64.0, variance < ${2**-64});
  let scaledVariance = ldexp(variance, -i32(unitPower));
  let spread = ldexp((quantiles[quantilesOffset + 1u] - quantiles[quantilesOffset]) / ${c}, -i32(unitPower) / 2);
  let usable = isFiniteValue(spread) && spread > 0.0;
  let robustVariance = select(scaledVariance * ${s}, spread * spread, usable);
  let unit = clamp(robustVariance, scaledVariance * ${o}, scaledVariance);
  unitVariance[unitVarianceOffset + 1u] = unitPower;
  unitVariance[unitVarianceOffset] =
    select(0.0, unit, isFiniteValue(variance) && variance > ${l});`})),{nodes:x,unitVariance:y}}export{u as n,a as t};