import{r as e}from"./analysis-validation-error-CvcPbFHS.js";var t={identity:`value`,relu:`max(value, 0.0)`,gelu:`activateGelu(value)`,silu:`activateSilu(value)`,sigmoid:`1.0 / (1.0 + exp(-value))`,tanh:`tanh(value)`},n=`
fn scaleActivationExponential(multiplier: f32, exponent: f32) -> f32 {
  if (exponent >= -70.0) { return multiplier * exp(exponent); }
  return sign(multiplier) * exp(exponent + log(abs(multiplier)));
}
`,r=`
fn activateGelu(value: f32) -> f32 {
  // Limit the cubic to the range where it can affect the float32 result.
  if (value > 16.0) { return value; }
  if (value < -16.0) { return 0.0; }
  let argument = 1.5957691216 * value * (1.0 + 0.044715 * value * value);
  if (argument >= 0.0) { return value / (1.0 + exp(-argument)); }
  return scaleActivationExponential(value / (1.0 + exp(argument)), argument);
}
`,i=`
fn activateSilu(value: f32) -> f32 {
  if (value >= 0.0) { return value / (1.0 + exp(-value)); }
  if (value < -128.0) { return 0.0; }
  return scaleActivationExponential(value / (1.0 + exp(value)), value);
}
`;function a(a,o){e(a,Object.hasOwn(t,o),`activation must be identity, relu, gelu, silu, sigmoid or tanh`);let s=o===`gelu`?n+r:o===`silu`?n+i:``;return`${s}fn activate(value: f32) -> f32 {
    ${s?`if ((bitcast<u32>(value) & 0x7fffffffu) >= 0x7f800000u) { return value; }`:``}
    return ${t[o]};
  }`}function o(e,t,n,r,i){return`values[valuesOffset + ${i}] = activate(${e?`${n} + bias[biasOffset + ${r}]`:n})${t?` + residual[residualOffset + ${i}]`:``};`}var s=8,c=8;function l(e,t,n,r=!1){let i=t<=16?2:t>=128&&e>=32?8:4,a=e<=16?2:4,o=a*s,l=i*s,u=4*(o+l*(r?2:1)),d=Math.max(1,Math.min(c,Math.floor(n/u)));return{rowsPerLane:a,columnsPerLane:i,tileRows:o,tileColumns:l,tileInner:d,workgroupStorageBytes:u*d}}function u(e,t,n,r=!1){let{rows:i,columns:a,inner:o,matrices:c}=e,{rowsPerLane:l,columnsPerLane:u,tileRows:d,tileColumns:f,tileInner:p,workgroupStorageBytes:m}=t,h=Math.ceil(a/f),g=Math.ceil(i/d)*h,_=c*g,v=Array.from({length:l},(e,t)=>t),y=Array.from({length:u},(e,t)=>t),b=v.flatMap(e=>y.map(t=>({row:e,column:t})));return{invocationCount:_*64,workgroupStorageBytes:m,guardIndex:!1,variant:`register-blocked-${d}x${f}x${p}`,declarations:`
var<workgroup> leftTile: array<f32, ${d*p}>;
var<workgroup> rightTile: array<f32, ${f*p}>;
${r?`var<workgroup> rightInvalidTile: array<u32, ${f*p}>;`:``}
${n}
`,body:`
  if (workgroupIndex >= ${_}u) { return; }
  let matrix = workgroupIndex / ${g}u;
  let tile = workgroupIndex % ${g}u;
  let firstRow = (tile / ${h}u) * ${d}u;
  let firstColumn = (tile % ${h}u) * ${f}u;
  let laneRow = (localInvocationIndex / ${s}u) * ${l}u;
  let laneColumn = (localInvocationIndex % ${s}u) * ${u}u;
  ${b.map(({row:e,column:t})=>`var sum_${e}_${t} = 0.0;`).join(`
  `)}
  ${r?y.map(e=>`var invalid_${e} = 0u;`).join(`
  `):``}
  for (var start = 0u; start < ${o}u; start += ${p}u) {
    for (var slot = localInvocationIndex; slot < ${d*p}u; slot += 64u) {
      let row = firstRow + slot / ${p}u;
      let channel = start + slot % ${p}u;
      var value = 0.0;
      if (row < ${i}u && channel < ${o}u) { value = loadLeft(matrix, row, channel); }
      leftTile[slot] = value;
    }
    for (var slot = localInvocationIndex; slot < ${f*p}u; slot += 64u) {
      let channel = start + slot / ${f}u;
      let column = firstColumn + slot % ${f}u;
      var value = 0.0;
      ${r?`var invalid = 0u;
      if (channel < ${o}u && column < ${a}u) {
        let loaded = loadRight(matrix, channel, column);
        value = loaded.value;
        invalid = loaded.invalid;
      }
      rightInvalidTile[slot] = invalid;`:`if (channel < ${o}u && column < ${a}u) { value = loadRight(matrix, channel, column); }`}
      rightTile[slot] = value;
    }
    workgroupBarrier();
    for (var channel = 0u; channel < ${p}u; channel++) {
      ${v.map(e=>`let left_${e} = leftTile[(laneRow + ${e}u) * ${p}u + channel];`).join(`
      `)}
      ${y.map(e=>`let right_${e} = rightTile[channel * ${f}u + laneColumn + ${e}u];`).join(`
      `)}
      ${r?y.map(e=>`invalid_${e} |= rightInvalidTile[channel * ${f}u + laneColumn + ${e}u];`).join(`
      `):``}
      ${b.map(({row:e,column:t})=>`sum_${e}_${t} += left_${e} * right_${t};`).join(`
      `)}
    }
    workgroupBarrier();
  }
  ${v.map(e=>`{
    let row = firstRow + laneRow + ${e}u;
    if (row < ${i}u) {
      ${y.map(t=>`{
        let column = firstColumn + laneColumn + ${t}u;
        if (column < ${a}u) { storeResult(matrix, row, column, sum_${e}_${t}${r?`, invalid_${t}`:``}); }
      }`).join(`
      `)}
    }
  }`).join(`
  `)}
`}}export{o as i,l as n,a as r,u as t};