import{s as e,u as t}from"./wgsl-common-BKrfDSni.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{D as r,j as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as a}from"./raster-view-validation-CV1Y_wvR.js";import{n as o}from"./raster-binding-validation-DX5ukTOn.js";import{s}from"./wgsl-kernel-nodes-fscJqtt3.js";function c(e,t,n,r){for(let r of[...t,...n])i(r,[`float32`,`uint32`,`sint32`],e);a(e,t,n,r)}function l(e,t,n,i){r(e,t,[...n,...i]),o(t,e,[...n,...i])}function u(e,t,n=!1){return{name:e,view:t,type:t.format.startsWith(`uint32`)?`u32`:t.format.startsWith(`sint32`)?`i32`:`f32`,access:n?`read_write`:`read`}}var d=`${e}${t}
fn finite(value: f32) -> bool { return isFiniteBits(value); }
fn missing() -> f32 { return getQuietNaN(); }`;function f(e,t,n=!1){let r=n?`columnCount`:`${t}u`;return`
struct LeastSquaresResult { coefficients: array<f32, ${t}>, residual: f32, valid: bool }
fn leastSquares(design: array<f32, ${e*t}>, response: array<f32, ${e}>${n?`, columnCount: u32`:``}) -> LeastSquaresResult {
  var basis = design;
  var upper: array<f32, ${t*t}>;
  var projected: array<f32, ${t}>;
  var result: LeastSquaresResult;
  result.valid = false;
  var maximumNorm = 0.0;
  for (var column = 0u; column < ${r}; column++) {
    // Original norm, orthogonal projections and final norm have disjoint lifetimes.
    var columnAccumulator = 0.0;
    for (var row = 0u; row < ${e}u; row++) { columnAccumulator += basis[column * ${e}u + row] * basis[column * ${e}u + row]; }
    maximumNorm = max(maximumNorm, sqrt(columnAccumulator));
    for (var orthogonalizationRound = 0u; orthogonalizationRound < 2u; orthogonalizationRound++) {
      for (var previous = 0u; previous < column; previous++) {
        columnAccumulator = 0.0;
        for (var row = 0u; row < ${e}u; row++) { columnAccumulator += basis[previous * ${e}u + row] * basis[column * ${e}u + row]; }
        upper[previous * ${t}u + column] += columnAccumulator;
        for (var row = 0u; row < ${e}u; row++) { basis[column * ${e}u + row] -= columnAccumulator * basis[previous * ${e}u + row]; }
      }
    }
    columnAccumulator = 0.0;
    for (var row = 0u; row < ${e}u; row++) { columnAccumulator += basis[column * ${e}u + row] * basis[column * ${e}u + row]; }
    columnAccumulator = sqrt(columnAccumulator);
    if (!finite(columnAccumulator) || columnAccumulator <= maximumNorm * 1e-6) { return result; }
    upper[column * ${t}u + column] = columnAccumulator;
    for (var row = 0u; row < ${e}u; row++) {
      basis[column * ${e}u + row] /= columnAccumulator;
      projected[column] += basis[column * ${e}u + row] * response[row];
    }
  }
  for (var reverse = 0u; reverse < ${r}; reverse++) {
    let column = ${r} - 1u - reverse;
    var value = projected[column];
    for (var following = column + 1u; following < ${r}; following++) { value -= upper[column * ${t}u + following] * result.coefficients[following]; }
    result.coefficients[column] = value / upper[column * ${t}u + column];
    if (!finite(result.coefficients[column])) { return result; }
  }
  result.residual = 0.0;
  for (var row = 0u; row < ${e}u; row++) {
    var prediction = 0.0;
    for (var column = 0u; column < ${r}; column++) { prediction += design[column * ${e}u + row] * result.coefficients[column]; }
    result.residual += (prediction - response[row]) * (prediction - response[row]);
  }
  result.valid = finite(result.residual);
  return result;
}`}function p(e,t){let n=[s(e,{id:`${t.id}-count-clear`,operation:t.operation,bindings:[{name:`counted`,view:t.output,type:`u32`,access:`read_write`}],invocationCount:1,body:`counted[countedOffset] = 0u;`})];return t.count>0&&n.push(s(e,{id:`${t.id}-count`,operation:t.operation,bindings:[u(`countValues`,t.values),{name:`counted`,view:t.output,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.count,guardIndex:!1,declarations:`var<workgroup> workgroupCount: atomic<u32>;`,body:`if (localInvocationIndex == 0u) { atomicStore(&workgroupCount, 0u); }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let value = countValues[countValuesOffset + index];
    if (${t.condition}) { atomicAdd(&workgroupCount, 1u); }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let total = atomicLoad(&workgroupCount);
    if (total != 0u) { atomicAdd(&counted[countedOffset], total); }
  }`})),n}var m=256;function h(e,t){let r=Math.ceil(t.count/m);o(e,t.id,[...t.bindings.map(e=>e.view),t.outputValue,t.outputIndex],{"argmax group values and indices":r*4});let i=n(e,`${t.id}-group-values`,`float32`,r),a=n(e,`${t.id}-group-indices`,`uint32`,r),c=`var<workgroup> argmaxSharedValues: array<f32, ${m}>;
var<workgroup> argmaxSharedIndices: array<u32, ${m}>;`,l=`workgroupBarrier();
  for (var argmaxStride = ${m/2}u; argmaxStride > 0u; argmaxStride = argmaxStride >> 1u) {
    if (localInvocationIndex < argmaxStride) {
      let argmaxOtherValue = argmaxSharedValues[localInvocationIndex + argmaxStride];
      let argmaxOtherIndex = argmaxSharedIndices[localInvocationIndex + argmaxStride];
      let argmaxValue = argmaxSharedValues[localInvocationIndex];
      if (argmaxOtherValue > argmaxValue || (argmaxOtherValue == argmaxValue && argmaxOtherIndex < argmaxSharedIndices[localInvocationIndex])) {
        argmaxSharedValues[localInvocationIndex] = argmaxOtherValue;
        argmaxSharedIndices[localInvocationIndex] = argmaxOtherIndex;
      }
    }
    workgroupBarrier();
  }`;return[s(e,{id:`${t.id}-argmax-groups`,operation:t.operation,invocationCount:t.count,workgroupSize:m,guardIndex:!1,bindings:[...t.bindings,u(`groupValues`,i,!0),u(`groupIndices`,a,!0)],declarations:`${t.declarations??``}\n${c}`,body:`var argmaxBestValue = ${t.initialValue};
  var argmaxBestIndex = 0xffffffffu;
  if (index < INVOCATION_COUNT) {
    var candidateValue = ${t.initialValue};
    var candidateEligible = false;
    ${t.candidate}
    if (candidateEligible && candidateValue > ${t.initialValue}) {
      argmaxBestValue = candidateValue;
      argmaxBestIndex = index;
    }
  }
  argmaxSharedValues[localInvocationIndex] = argmaxBestValue;
  argmaxSharedIndices[localInvocationIndex] = argmaxBestIndex;
  ${l}
  if (localInvocationIndex == 0u && workgroupIndex < ${r}u) {
    groupValues[groupValuesOffset + workgroupIndex] = argmaxSharedValues[0];
    groupIndices[groupIndicesOffset + workgroupIndex] = argmaxSharedIndices[0];
  }`}),s(e,{id:`${t.id}-argmax-final`,operation:t.operation,invocationCount:m,workgroupSize:m,guardIndex:!1,bindings:[u(`groupValues`,i),u(`groupIndices`,a),u(`outputValue`,t.outputValue,!0),u(`outputIndex`,t.outputIndex,!0)],declarations:c,body:`var argmaxBestValue = ${t.initialValue};
  var argmaxBestIndex = 0xffffffffu;
  for (var argmaxGroup = localInvocationIndex; argmaxGroup < ${r}u; argmaxGroup += ${m}u) {
    let argmaxValue = groupValues[groupValuesOffset + argmaxGroup];
    let argmaxGroupIndex = groupIndices[groupIndicesOffset + argmaxGroup];
    if (argmaxValue > argmaxBestValue || (argmaxValue == argmaxBestValue && argmaxGroupIndex < argmaxBestIndex)) {
      argmaxBestValue = argmaxValue;
      argmaxBestIndex = argmaxGroupIndex;
    }
  }
  argmaxSharedValues[localInvocationIndex] = argmaxBestValue;
  argmaxSharedIndices[localInvocationIndex] = argmaxBestIndex;
  ${l}
  if (localInvocationIndex == 0u) {
    outputValue[outputValueOffset] = argmaxSharedValues[0];
    outputIndex[outputIndexOffset] = select(argmaxSharedIndices[0], 0u, argmaxSharedIndices[0] == 0xffffffffu);
  }`})]}export{u as a,f as i,h as n,l as o,p as r,c as s,d as t};