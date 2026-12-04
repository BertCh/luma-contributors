import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{C as r,O as i,_ as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as o,i as s,n as c,r as l,t as u}from"./neural-kernel-D38m0asm.js";import{d,s as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p,r as m}from"./wgsl-common-BKrfDSni.js";var h=256,g=`
var<workgroup> partials: array<u32, 64>;
fn maxMagnitude(bits: u32, lane: u32) -> u32 {
  partials[lane] = bits;
  workgroupBarrier();
  for (var distance = 32u; distance > 0u; distance >>= 1u) {
    if (lane < distance) { partials[lane] = max(partials[lane], partials[lane + distance]); }
    workgroupBarrier();
  }
  let maximum = partials[0];
  workgroupBarrier();
  return maximum;
}
`;function _(e,n,r,i,a){let{input:o,residual:s,residualSum:l,values:u,parameters:h,scale:_,shift:v}=a,y=[],b=l??(s?t(e,`${n}-residual-sum-buffer`,`float32`,u.length):o);(s||l)&&y.push(f(e,{id:`${n}-residual-sum`,operation:n,invocationCount:u.length,workgroupSize:64,bindings:[d(`input`,o),...s?[d(`residual`,s)]:[],d(`sum`,b,`read_write`)],body:`
  sum[sumOffset + index] = input[inputOffset + index]${s?` + residual[residualOffset + index]`:``};
`}));let x=t(e,`${n}-input-exponents`,`uint32`,r);return y.push(f(e,{id:`${n}-relative-values`,operation:n,invocationCount:r*64,workgroupSize:64,guardIndex:!1,bindings:[d(`sum`,b),d(`values`,u,`read_write`),d(`inputExponents`,x,`read_write`)],declarations:c+g,body:`
  let lane = localInvocationIndex;
  let rowBase = workgroupIndex * ${i}u;
  var laneMagnitude = 0u;
  for (var channel = lane; channel < ${i}u; channel += 64u) {
    laneMagnitude = max(laneMagnitude, bitcast<u32>(sum[sumOffset + rowBase + channel]) & 0x7fffffffu);
  }
  let maximumBits = maxMagnitude(laneMagnitude, lane);
  let exponent = select(0, 1, maximumBits >= 0x7f000000u && maximumBits < 0x7f800000u);
  if (lane == 0u) { inputExponents[inputExponentsOffset + workgroupIndex] = u32(exponent); }
  let anchor = shrinkNeuralValue(sum[sumOffset + rowBase], exponent);
  for (var channel = lane; channel < ${i}u; channel += 64u) {
    let word = rowBase + channel;
    values[valuesOffset + word] = shrinkNeuralValue(sum[sumOffset + word], exponent) - anchor;
  }
`})),y.push(f(e,{id:`${n}-compute`,operation:n,invocationCount:r*64,workgroupSize:64,guardIndex:!1,bindings:[d(`values`,u,`read_write`),d(`parameters`,h),d(`inputExponents`,x),..._?[d(`scale`,_)]:[],...v?[d(`shift`,v)]:[]],declarations:`
${p}
${m}
${c}
${g}
fn sumLanes(value: f32, lane: u32) -> f32 {
  partials[lane] = bitcast<u32>(value);
  workgroupBarrier();
  for (var distance = 32u; distance > 0u; distance >>= 1u) {
    if (lane < distance) { partials[lane] = bitcast<u32>(bitcast<f32>(partials[lane]) + bitcast<f32>(partials[lane + distance])); }
    workgroupBarrier();
  }
  let total = bitcast<f32>(partials[0]);
  workgroupBarrier();
  return total;
}
`,body:`
  if (workgroupIndex >= ${r}u) { return; }
  let lane = localInvocationIndex;
  let rowBase = valuesOffset + workgroupIndex * ${i}u;
  let epsilon = parameters[parametersOffset];
  let validEpsilon = isFiniteValue(epsilon) && epsilon >= 0x1p-126f;
  let inputExponent = i32(inputExponents[inputExponentsOffset + workgroupIndex]);
  var laneMagnitude = 0u;
  for (var channel = lane; channel < ${i}u; channel += 64u) {
    laneMagnitude = max(laneMagnitude, bitcast<u32>(values[rowBase + channel]) & 0x7fffffffu);
  }
  let maximumBits = maxMagnitude(laneMagnitude, lane);
  let finiteRow = maximumBits < 0x7f800000u;
  // Normalize both the relative input and sqrt(epsilon) to common units. Using the
  // larger exponent allows scaling up tiny rows without overflowing the epsilon term.
  var epsilonRoot = 0.0;
  var exponent = 0;
  if (validEpsilon) {
    epsilonRoot = sqrt(epsilon);
    exponent = frexp(epsilonRoot).exp - inputExponent;
    if (finiteRow && maximumBits != 0u) {
      exponent = max(exponent, frexp(bitcast<f32>(maximumBits)).exp);
    }
  }
  var total = 0.0;
  for (var channel = lane; channel < ${i}u; channel += 64u) {
    if (finiteRow) { total += shrinkNeuralValue(values[rowBase + channel], exponent); }
  }
  let relativeMean = sumLanes(total, lane) / f32(${i}u);
  var squared = 0.0;
  for (var channel = lane; channel < ${i}u; channel += 64u) {
    if (finiteRow) {
      let centered = shrinkNeuralValue(values[rowBase + channel], exponent) - relativeMean;
      squared += centered * centered;
    }
  }
  let variance = sumLanes(squared, lane) / f32(${i}u);
  var stabilized = 0.0;
  if (validEpsilon) {
    let totalExponent = inputExponent + exponent;
    if (totalExponent == 0) {
      stabilized = variance + epsilon;
    } else {
      let scaledEpsilon = shrinkNeuralValue(epsilonRoot, totalExponent);
      stabilized = variance + scaledEpsilon * scaledEpsilon;
    }
  }
  for (var channel = lane; channel < ${i}u; channel += 64u) {
    let word = rowBase + channel;
    var result = getNaN();
    if (finiteRow && validEpsilon && stabilized > 0.0) {
      result = (shrinkNeuralValue(values[word], exponent) - relativeMean) * inverseSqrt(stabilized);
      ${_?`result *= scale[scaleOffset + channel];`:``}
      ${v?`result += shift[shiftOffset + channel];`:``}
    }
    values[word] = result;
  }
`})),y}var v=class extends l{constructor(t){let{id:c=`neural-residual-layer-norm`,device:l,output:d,rowCount:f,width:p,input:m,residual:g,scale:v,shift:y,parameters:b}=n(t,[`id`,`device`,`output`,`rowCount`,`width`,`input`,`residual`,`scale`,`shift`,`parameters`]);a(c,`rowCount`,f,1,u),a(c,`width`,p,1,u);let x=o(c,`input element count`,f,p);e(c,!!d,`output must supply values and status.complete`);let S=n(d,[`values`,`status`,`residualSum`]),{residualSum:C}=S,w=[s(c,`input`,m,`float32`,x),s(c,`parameters`,b,`float32`,1)];g!==void 0&&w.push(s(c,`residual`,g,`float32`,x)),v!==void 0&&w.push(s(c,`scale`,v,`float32`,p)),y!==void 0&&w.push(s(c,`shift`,y,`float32`,p)),C!==void 0&&w.push(s(c,`output.residualSum`,C,`float32`,x,`read_write`)),super(c,l,S,x,{bindings:w,invocationCount:Math.max(x,f*64),workgroupSize:[64,1],workgroupStorageBytes:h,computeNodeCount:g||C?3:2,bindingCount:3+Number(!!v)+Number(!!y),createProducer:e=>{if(g&&!C){let e=x*Float32Array.BYTES_PER_ELEMENT;r(l,c,`residual sum scratch`,e,`reduce rowCount or width`),i(c,`residual sum scratch byteLength`,e,l.limits.maxBufferSize)}let t={input:m,residual:g,residualSum:C,values:e,parameters:b,scale:v,shift:y};return{getCommandNodes:e=>_(e,c,f,p,t)}}})}};export{v as t};