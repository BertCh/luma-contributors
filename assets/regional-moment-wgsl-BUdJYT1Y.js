import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{o as r}from"./wgsl-common-BKrfDSni.js";import{t as i}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as a}from"./rounded-difference-wgsl-DgXXQtNj.js";import{i as o,o as s}from"./gpu-chunked-spatial-weights-CffV9fvY.js";function c(t,n,r=`weights.status`){e(t,n?.complete===void 0,`${r}.complete requires a completeness-aware consumer; verify completeness before supplying the CSR and omit this port`),e(t,n?.requiredCount===void 0||!!n.overflow,`${r}.requiredCount requires ${r}.overflow to certify final capacity; supply the producer overflow flag or provide a verified complete CSR without requiredCount`);for(let i of[`converged`,`iterationLimitReached`,`unresolvedCount`])e(t,n?.[i]===void 0,`${r}.${i} cannot be checked by this contributor; verify the CSR is complete and omit this port`)}function l(e,t){if(c(e,t.status),s(t))for(let[n,r]of t.chunks.entries())c(e,r.weights.status,`weights.chunks[${n}].weights.status`)}function u(e,i,a,s,c){let l=o(s);return n(e,i,Object.fromEntries(l.map((e,t)=>[`loss${t}`,e]))),l.flatMap((n,o)=>c.map((s,c)=>t(e,{id:`${i}-incomplete-${o}-${c}`,operation:a,variant:`incomplete-adjacency`,invocationCount:s.length,bindings:[{name:`loss`,view:n,type:`u32`,access:`read`},{name:`result`,view:s.view,type:s.view.format===`float32`?`f32`:`u32`,access:`read_write`}],declarations:s.value===`nan`?r:``,body:`if (loss[lossOffset] != 0u) {
  result[resultOffset + ${s.wordOffset??0}u + index] = ${s.value===`nan`?`getQuietNaN(index)`:s.value===`missing`?`0xffffffffu`:`0u`};
}`})))}var d=`${i}
${a}
// The shared helper reports no error when the smaller operand is below 2^-103, because a general
// error in that range can be subnormal. Two exact cases still hold a normal residual: when the
// exponents are more than 25 apart the whole smaller operand is the error, and otherwise every
// value is below 2^-77, so scaling by 2^64 is exact and lifts the error out of the subnormal range.
fn getRegionalAdditionError(first: f32, second: f32, sum: f32) -> f32 {
  let firstMagnitude = bitcast<u32>(first) & 0x7fffffffu;
  let secondMagnitude = bitcast<u32>(second) & 0x7fffffffu;
  let smallerMagnitude = min(firstMagnitude, secondMagnitude);
  let largerMagnitude = max(firstMagnitude, secondMagnitude);
  if (smallerMagnitude == 0u || smallerMagnitude >= 0x0c000000u || largerMagnitude >= 0x7f800000u) {
    return getAdditionRoundingError(first, second, sum);
  }
  if ((largerMagnitude >> 23u) > max(smallerMagnitude >> 23u, 1u) + 25u) {
    let smaller = select(first, second, firstMagnitude >= secondMagnitude);
    let larger = select(second, first, firstMagnitude >= secondMagnitude);
    return select(0.0, smaller, bitcast<u32>(sum) == bitcast<u32>(larger));
  }
  return ldexp(getAdditionRoundingError(ldexp(first, 64), ldexp(second, 64), ldexp(sum, 64)), -64);
}
fn addRegionalMoment(first: vec2<f32>, second: vec2<f32>, zero: u32) -> vec2<f32> {
  let total = getRoundedDifference(first.x, -second.x, zero);
  let residual = first.y + second.y + getRegionalAdditionError(first.x, second.x, total);
  let high = getRoundedDifference(total, -residual, zero);
  return vec2<f32>(high, getRegionalAdditionError(total, residual, high));
}
fn subtractRegionalValue(first: f32, second: f32, zero: u32) -> vec2<f32> {
  let high = getRoundedDifference(first, second, zero);
  return vec2<f32>(high, getRegionalAdditionError(first, -second, high));
}
// The split product of a split moment and a factor: an exact two-product of the high lanes from
// 12-bit significand halves (each partial product is exact), plus the low lane times the factor.
fn multiplyRegionalMoment(value: vec2<f32>, factor: f32, zero: u32) -> vec2<f32> {
  let product = getRoundedDifference(value.x * factor, 0.0, zero);
  let valueHigh = bitcast<f32>(bitcast<u32>(value.x) & 0xfffff000u);
  let factorHigh = bitcast<f32>(bitcast<u32>(factor) & 0xfffff000u);
  let valueLow = getRoundedDifference(value.x, valueHigh, zero);
  let factorLow = getRoundedDifference(factor, factorHigh, zero);
  var productError = getRoundedDifference(valueHigh * factorHigh, product, zero);
  productError = getRoundedDifference(productError, -(valueHigh * factorLow), zero);
  productError = getRoundedDifference(productError, -(valueLow * factorHigh), zero);
  productError = getRoundedDifference(productError, -(valueLow * factorLow), zero);
  return addRegionalMoment(vec2<f32>(product, 0.0), vec2<f32>(productError, value.y * factor), zero);
}
fn divideRegionalMoment(value: vec2<f32>, count: f32, zero: u32) -> vec2<f32> {
  let quotient = getRoundedDifference(value.x / count, 0.0, zero);
  // Split the product into 12-bit significands. Every product in the error expression is
  // exact; runtime bit barriers stop Metal from folding the error back to zero.
  let quotientHigh = bitcast<f32>(bitcast<u32>(quotient) & 0xfffff000u);
  let countHigh = bitcast<f32>(bitcast<u32>(count) & 0xfffff000u);
  let quotientLow = getRoundedDifference(quotient, quotientHigh, zero);
  let countLow = getRoundedDifference(count, countHigh, zero);
  let product = getRoundedDifference(quotient * count, 0.0, zero);
  var productError = getRoundedDifference(quotientHigh * countHigh, product, zero);
  productError = getRoundedDifference(productError, -(quotientHigh * countLow), zero);
  productError = getRoundedDifference(productError, -(quotientLow * countHigh), zero);
  productError = getRoundedDifference(productError, -(quotientLow * countLow), zero);
  let residual = addRegionalMoment(subtractRegionalValue(value.x, product, zero),
    vec2<f32>(value.y, -productError), zero);
  return addRegionalMoment(vec2<f32>(quotient, 0.0),
    vec2<f32>((residual.x + residual.y) / count, 0.0), zero);
}
`;export{u as n,l as r,d as t};