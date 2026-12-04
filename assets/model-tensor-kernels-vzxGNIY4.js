import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,F as n,N as r,O as i,_ as a,j as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,i as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{o as d,p as f}from"./wgsl-common-BKrfDSni.js";import{n as p}from"./uint64-wgsl-j3I60ZlC.js";import{n as m}from"./construction-snapshot-DoJVhTks.js";import{n as h}from"./raster-grid-metadata-DO6MhI3g.js";import{n as g}from"./neural-quantized-weights-Duw_2nKQ.js";var _=2**22,v=1024;function y(t,n){e(t,!!n,`model must supply a capability record`);let r=m(n,[`id`,`task`,`input`,`output`,`weights`,`license`,`estimateMemory`]);for(let e of[`id`,`task`,`license`])j(t,`model.${e}`,r[e]);e(t,typeof r.estimateMemory==`function`,`model.estimateMemory must be a function`),e(t,!!r.input,`model.input must supply an input tensor schema`),e(t,!!r.output,`model.output must supply a prediction tensor schema`),e(t,!!r.weights,`model.weights must supply a safetensors format`);let i=m(r.input,[`bands`,`layout`,`dtype`,`tileSize`,`paddingMultiple`,`padding`,`receptiveField`,`recommendedHalo`]);P(t,`model.input.layout`,i.layout),F(t,`model.input.dtype`,i.dtype);let o=b(t,`model.input.bands`,i.bands),s=O(t,`model.input.tileSize`,i.tileSize);a(t,`model.input.paddingMultiple`,i.paddingMultiple,1,_),k(t,`model.input.tileSize`,s,s,i.paddingMultiple),e(t,i.padding===`zero`||i.padding===`edge`||i.padding===`reflect`,`model.input.padding must be zero, edge or reflect`);let c=O(t,`model.input.receptiveField`,i.receptiveField),l=O(t,`model.input.recommendedHalo`,i.recommendedHalo,0),u=x(t,r.output),d=m(r.weights,[`format`,`quantization`]);e(t,d.format===`safetensors`,`model.weights.format must be safetensors`),e(t,d.quantization!==null,`model.weights.quantization must supply bits and groupSize`);let f=d.quantization===void 0?void 0:m(d.quantization,[`bits`,`groupSize`]);if(f){e(t,f.bits===4||f.bits===8,`model.weights.quantization.bits must be 4 or 8`);try{g(new Uint8Array(1),new Uint16Array(1),f,1,1)}catch(e){let n=e instanceof Error?e.message.replace(/^neural-quantized-weights weights\.groupSize /,``):String(e);throw Error(`${t} model.weights.quantization.groupSize ${n}`,{cause:e})}}return Object.freeze({...r,input:Object.freeze({...i,bands:o,tileSize:s,receptiveField:c,recommendedHalo:l}),output:u,weights:Object.freeze({format:d.format,quantization:f})})}function b(t,n,r){e(t,Array.isArray(r),`${n} must be an array`),a(t,`${n} count`,r.length,1,64);let i=Array.from(r,(r,i)=>{let a=`${n}[${i}]`;e(t,!!r,`${a} must supply a name and normalization`);let o=m(r,[`name`,`normalization`]);return Object.freeze({name:o.name,normalization:E(t,`${a}.normalization`,o.normalization)})});return M(t,n,i.map(e=>e.name)),Object.freeze(i)}function x(t,n){let r=m(n,[`kind`,`layout`,`dtype`,`outputStride`,`predictionGrid`]),i={...r,predictionGrid:S(t,r.predictionGrid)};if(P(t,`model.output.layout`,i.layout),a(t,`model.output.outputStride`,i.outputStride,1,_),i.kind===`regression`){F(t,`model.output.dtype`,i.dtype);let{bandNames:e}=m(n,[`bandNames`]);return Object.freeze({...i,kind:`regression`,dtype:i.dtype,bandNames:N(t,`model.output.bandNames`,e,v)})}e(t,i.kind===`probability`||i.kind===`logit`||i.kind===`class-id`,`model.output.kind must be probability, logit, regression or class-id`);let{classNames:o}=m(n,[`classNames`]),s=N(t,`model.output.classNames`,o,v);return i.kind===`class-id`?(e(t,i.dtype===`uint32`,`model.output.dtype must be uint32 for class-id`),Object.freeze({...i,kind:i.kind,dtype:i.dtype,classNames:s})):(F(t,`model.output.dtype`,i.dtype),Object.freeze({...i,kind:i.kind,dtype:i.dtype,classNames:s}))}function S(t,n){let r=`model.output.predictionGrid`;if(n===void 0)return Object.freeze({kind:`half-pixel`});let i=n?.kind;if(i===`half-pixel`)return Object.freeze({kind:i});e(t,i===`explicit`,`${r}.kind must be half-pixel or explicit`);let{origin:a,extent:o}=m(n,[`origin`,`extent`]);e(t,Array.isArray(a)&&a.length===2,`${r}.origin must be [column, row]`);let[s,c]=a,l=_;for(let[n,i]of[s,c].entries())e(t,typeof i==`number`&&Number.isInteger(i*2)&&Math.abs(i)<=l,`${r}.origin[${n}] must be a half-pixel increment in [-${l}, ${l}]`);return Object.freeze({kind:i,origin:Object.freeze([s,c]),extent:typeof o==`function`?o:O(t,`${r}.extent`,o)})}function C(e,t,n,r){let{outputStride:i,predictionGrid:a}=t,o=T(e,t,n),s=(i-1)/2,c=a?.kind===`explicit`?a.origin:Object.freeze([s,s]),[l,u]=w(e,`width`,o[0],c[0],i,r[0]),[d,f]=w(e,`height`,o[1],c[1],i,r[1]);return{predictionSize:o,predictionOrigin:c,predictionCropOrigin:Object.freeze([l,d]),croppedPredictionSize:Object.freeze([u,f])}}function w(t,n,r,i,a,o){let s=Math.max(0,Math.floor((-.5-a/2-i)/a)+1),c=Math.min(r,Math.ceil((o-.5+a/2-i)/a));return e(t,c>s,`model.output.predictionGrid ${n} must overlap the model tile`),[s,c-s]}function T(e,t,n){let{predictionGrid:r,outputStride:i}=t;if(r?.kind!==`explicit`)return Object.freeze([Math.ceil(n[0]/i),Math.ceil(n[1]/i)]);let{extent:a}=r;if(typeof a!=`function`)return a;let o;try{o=a(n)}catch(t){throw Error(`${e} model.output.predictionGrid.extent must return a size for tile ${n.join(` × `)}`,{cause:t})}return O(e,`model.output.predictionGrid.extent`,o)}function E(t,n,r){e(t,!!r,`${n} must supply mean-std or min-max`);let i=r.kind;return i===`mean-std`?Object.freeze({kind:i,...m(r,[`mean`,`standardDeviation`])}):(e(t,i===`min-max`,`${n}.kind must be mean-std or min-max`),Object.freeze({kind:i,...m(r,[`minimum`,`maximum`])}))}function D(e,t,n){let r=n.kind===`mean-std`?n.mean:n.minimum,i=n.kind===`mean-std`?n.standardDeviation:Math.fround(n.maximum)-Math.fround(n.minimum);return c(e,`${t}.${n.kind===`mean-std`?`mean`:`minimum`}`,r),n.kind===`min-max`&&c(e,`${t}.maximum`,n.maximum),c(e,n.kind===`mean-std`?`${t}.standardDeviation`:`${t} maximum - minimum`,i,2**-126),[r,i]}function O(t,n,r,i=1){e(t,Array.isArray(r)&&r.length===2,`${n} must be [width, height]`);let[o,s]=r;return a(t,`${n}[0]`,o,i,_),a(t,`${n}[1]`,s,i,_),Object.freeze([o,s])}function k(t,n,r,a,o){for(let s of[0,1])i(t,`${n}[${s}]`,r[s],a[s]),e(t,r[s]%o===0,`${n}[${s}] must be a multiple of ${o}`)}function A(n,r,o,s,c){e(n,o?.type===`webgpu`,`device must be a WebGPU device`);for(let t of[`input`,`output`])e(n,r[t].dtype!==`float16`||o.features.has(`shader-f16`),`model.${t}.dtype float16 requires device feature shader-f16`);k(n,`padded tile size`,s,r.input.tileSize,r.input.paddingMultiple);for(let[e,t]of r.input.bands.entries())D(n,`model.input.bands[${e}].normalization`,t.normalization);let l;try{l=r.estimateMemory(s)}catch(e){throw Error(`${n} model.estimateMemory must return a memory estimate for tile ${s.join(` × `)}`,{cause:e})}e(n,!!l,`model.estimateMemory must return weightsBytes and peakActivationBytes`);let u=m(l,[`weightsBytes`,`peakActivationBytes`,`maximumAllocationBytes`,`maximumStorageBindingBytes`]);for(let e of[`weightsBytes`,`peakActivationBytes`])a(n,`model.estimateMemory.${e}`,u[e],0,2**53-1);let d=u.weightsBytes+u.peakActivationBytes;a(n,`model.estimateMemory total bytes`,d,0,2**53-1),c!==void 0&&(a(n,`memoryBudgetBytes`,c,0,2**53-1),i(n,`model.estimateMemory weightsBytes + peakActivationBytes`,d,c,`memoryBudgetBytes`)),u.maximumAllocationBytes!==void 0&&(a(n,`model.estimateMemory.maximumAllocationBytes`,u.maximumAllocationBytes,0,d),i(n,`model.estimateMemory.maximumAllocationBytes`,u.maximumAllocationBytes,o.limits.maxBufferSize,`device.limits.maxBufferSize`)),e(n,u.maximumAllocationBytes!==void 0||d<=o.limits.maxBufferSize,`model.estimateMemory.maximumAllocationBytes is required when total bytes exceed device.limits.maxBufferSize (${o.limits.maxBufferSize})`),u.maximumStorageBindingBytes!==void 0&&(a(n,`model.estimateMemory.maximumStorageBindingBytes`,u.maximumStorageBindingBytes,0,u.maximumAllocationBytes??d),t(o,n,`model.estimateMemory.maximumStorageBindingBytes`,u.maximumStorageBindingBytes,`split model weights or activations into smaller bindings`),i(n,`model.estimateMemory.maximumStorageBindingBytes`,u.maximumStorageBindingBytes,o.limits.maxBufferSize,`device.limits.maxBufferSize`));let f=u.maximumAllocationBytes??d;return e(n,u.maximumStorageBindingBytes!==void 0||f<=o.limits.maxStorageBufferBindingSize,`model.estimateMemory.maximumStorageBindingBytes is required when the allocation bound exceeds device.limits.maxStorageBufferBindingSize (${o.limits.maxStorageBufferBindingSize})`),u}function j(t,n,r){e(t,typeof r==`string`&&r.trim().length>0,`${n} must be a nonempty string`)}function M(t,n,r){for(let[e,i]of r.entries())j(t,`${n}[${e}]`,i);e(t,new Set(r).size===r.length,`${n} must contain unique names`)}function N(t,n,r,i){e(t,Array.isArray(r),`${n} must be an array`),a(t,`${n} count`,r.length,1,i);let o=Array.from(r);return M(t,n,o),Object.freeze(o)}function P(t,n,r){e(t,r===`NCHW`||r===`NHWC`,`${n} must be NCHW or NHWC`)}function F(t,n,r){e(t,r===`float32`||r===`float16`,`${n} must be float32 or float16`)}var I=4294967039,L=65504;function R(e,t,n){let r=`getGPUModelTensorGeometry`;return B(r,e,y(r,t),n)}function z(e,t,n,r,i,a){let o=y(e,n),s=B(e,t,o,i);return{model:o,geometry:s,memory:A(e,o,r,[s.tensorGrid.width,s.tensorGrid.height],a)}}function B(t,n,r,i){e(t,!!n,`sourceGrid must supply raster grid metadata`);let o=m(n,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(t,Array.isArray(o.affine),`sourceGrid.affine must contain six finite values`),o.level!==void 0&&a(t,`sourceGrid.level`,o.level,0,2**53-1);let s=o.levelZeroOrigin;e(t,s===void 0||Array.isArray(s)&&s.length===2&&Array.from(s).every(Number.isFinite),`sourceGrid.levelZeroOrigin must contain two finite coordinates`);let c=h(o),[l,u]=O(t,`sourceGrid dimensions`,[c.width,c.height]);e(t,c.pixelInterpretation===`area`||c.pixelInterpretation===`point`,`sourceGrid.pixelInterpretation must be area or point`),e(t,c.affine.length===6&&c.affine.every(Number.isFinite),`sourceGrid.affine must contain six finite values`);let[d,f,p,g,_,v]=c.affine,y=d*_-f*g;e(t,Number.isFinite(y)&&y!==0,`sourceGrid.affine must have a finite, nonzero determinant`);let b=O(t,`modelSize`,i??[l,u]),[x,S]=b,{paddingMultiple:w,tileSize:T}=r.input,E=Math.ceil(x/w)*w,D=Math.ceil(S/w)*w;k(t,`padded modelSize`,[E,D],T,w),H(t,`sourceGrid cell count`,l,u,1);let A=H(t,`input tensor element count`,E,D,r.input.bands.length),j=C(t,r.output,Object.freeze([E,D]),b),{predictionSize:M}=j,N=r.output.kind===`class-id`?1:r.output.kind===`regression`?r.output.bandNames.length:r.output.classNames.length,P=H(t,`prediction tensor element count`,...M,N),F=l/x,I=u/S,L=c.pixelInterpretation===`point`?(F-1)/2:0,R=c.pixelInterpretation===`point`?(I-1)/2:0,z=F===1&&I===1?c.affine:Object.freeze([d*F,f*I,p+d*L+f*R,g*F,_*I,v+g*L+_*R]);return e(t,z.every(Number.isFinite),`tensorGrid.affine must contain six finite values`),Object.freeze({sourceGrid:c,modelSize:b,tensorGrid:Object.freeze({width:E,height:D,affine:z,pixelInterpretation:c.pixelInterpretation,coordinateReferenceSystem:c.coordinateReferenceSystem}),...j,inputShape:V(r.input.layout,E,D,r.input.bands.length),predictionShape:V(r.output.layout,...M,N),tensorWordCount:U(A,r.input.dtype),predictionWordCount:U(P,r.output.dtype)})}function V(e,t,n,r){return Object.freeze(e===`NCHW`?[1,r,n,t]:[1,n,t,r])}function H(e,t,n,r,i){let o=n*r*i;return a(e,t,o,1,I),o}function U(e,t){return t===`float16`?Math.ceil(e/2):e}function W(t,n,r){e(t,Array.isArray(r),`bands must be an array of raster bands`);let i=new Map;for(let[n,a]of r.entries()){let r=a?.id;e(t,typeof r==`string`&&r.trim().length>0,`bands[${n}].id must be a nonempty string`),e(t,!i.has(r),`bands must contain unique ids, including "${r}"`),i.set(r,{band:a,index:n})}return n.bands.map(({name:n},r)=>{let a=i.get(n);e(t,a!==void 0,`bands must supply "${n}" for model.input.bands[${r}]`);let{band:o,index:s}=a,{storage:c,...l}=m(o,[`storage`,`format`,`validity`,`noDataValue`,`scale`,`offset`]),u=c?.kind;e(t,u===`buffer`||u===`texture`,`bands[${s}].storage.kind must be buffer or texture`);let d=u===`buffer`?{kind:u,...m(c,[`values`])}:{kind:u,...m(c,[`view`,`channel`])};return Object.freeze({...l,id:n,storage:Object.freeze(d)})})}function G(t,n,i,o=0){r(t,`bands`,i,n.bands.length);let s=n.dtype===`float16`?L:1/0;c(t,`fillValue`,o,-s,s);let l=new Uint32Array(1+i.length*6),u=new Float32Array(l.buffer);u[0]=o;for(let[r,o]of i.entries()){let i=`bands["${o.id}"]`,{format:s,noDataValue:d,scale:f=1,offset:p=0}=o;e(t,s===`float32`||s===`uint32`||s===`sint32`,`${i}.format must be float32, uint32 or sint32`),c(t,`${i}.scale`,f),c(t,`${i}.offset`,p);let[m,h]=D(t,`model.input.bands[${r}].normalization`,n.bands[r].normalization),g=1+r*6;u.set([m,h,f,p],g),d===void 0||s===`float32`&&Number.isNaN(d)||(l[g+4]=1,s===`float32`?(c(t,`${i}.noDataValue`,d),u[g+5]=d):(a(t,`${i}.noDataValue`,d,s===`sint32`?-2147483648:0,s===`sint32`?2147483647:4294967295),l[g+5]=d))}return l}var K={name:`modelTensorHalf`,source:`enable f16;`};function q(e,t,n,i,a){o(n,[i],{id:e,contributor:e},t),r(e,t,n,a)}function J(t,r,a,o,c){e(t,a.device===r,`graph.device must match device`),s(t,c,o),u(t,c,{strictAlignedBindings:!0});let d={...c,...o};l(a,t,d);let f=new Map;for(let[a,o]of Object.entries(d))if(o&&(i(t,`${a} buffer byteLength`,o.buffer.byteLength,r.limits.maxBufferSize),o.buffer.defaultBuffer)){let r=n(o.buffer.defaultBuffer),i=r.handle,s=typeof i==`object`&&i||typeof i==`function`?i:r,l=c[a]!==void 0,u=f.get(s);e(t,!u||u.handle===o.buffer||!(u.writable||l),`${a} and ${u?.port} refer to one physical buffer that participates in a write and must use one imported handle`),(!u||l)&&f.set(s,{handle:o.buffer,port:a,writable:l})}return Object.freeze(d)}function ee(e,n,r){for(let[a,o]of Object.entries(r))i(e,`${a} buffer byteLength`,o,n.limits.maxBufferSize),t(n,e,a,o,`reduce the model tile or source grid dimensions`)}function te(e,t,n,r){let{limits:a}=t;i(e,`workgroupSize.x`,64,a.maxComputeWorkgroupSizeX),i(e,`workgroupSize invocation count`,64,a.maxComputeInvocationsPerWorkgroup),i(e,`dispatch workgroup count`,Math.ceil(n/64),a.maxComputeWorkgroupsPerDimension**3),i(e,`storage buffer count`,r,a.maxStorageBuffersPerShaderStage),i(e,`bindings per bind group`,r,a.maxBindingsPerBindGroup),i(e,`bind group count`,1,a.maxBindGroups)}var Y=`
${p}
struct ModelSample {
  value: f32,
  valid: bool,
}

struct ModelCenter {
  whole: u32,
  remainder: u32,
  denominator: u32,
}

struct ModelAxis {
  lower: u32,
  nearest: u32,
  lowerWeight: f32,
  upperWeight: f32,
}

// Map to the input grid in corner coordinates. Keep the quotient and remainder exact even
// when a center is closer to a nearest-neighbor boundary than a float32 ULP.
fn mapModelCenter(pixel: u32, sourceSize: u32, destinationSize: u32) -> ModelCenter {
  let denominator = 2u * destinationSize;
  if (sourceSize == destinationSize) { return ModelCenter(pixel, destinationSize, denominator); }
  let wide = multiplyUint32Wide(2u * pixel + 1u, sourceSize);
  if (wide.x == 0u) {
    return ModelCenter(wide.y / denominator, wide.y % denominator, denominator);
  }
  let divided = divideUint64ByUint32(wide, denominator);
  return ModelCenter(divided.quotient.y, divided.remainder, denominator);
}

// Subtract the half-pixel corner-to-center shift and the prediction origin, then divide by
// stride. Integer comparisons choose neighbors before computing either interpolation weight.
fn getModelAxis(center: ModelCenter, originTwice: i32, stride: u32, first: u32, last: u32) -> ModelAxis {
  let offsetTwice = 1i + originTwice;
  var whole = i32(center.whole) - (offsetTwice >> 1u);
  var remainder = center.remainder;
  let halfDenominator = center.denominator / 2u;
  if ((offsetTwice & 1i) != 0i) {
    whole -= select(0i, 1i, remainder < halfDenominator);
    remainder = (remainder + halfDenominator) % center.denominator;
  }
  if (whole < 0i) { return ModelAxis(first, first, 1.0, 0.0); }
  let lower = u32(whole) / stride;
  if (lower < first) { return ModelAxis(first, first, 1.0, 0.0); }
  if (lower >= last) { return ModelAxis(last, last, 1.0, 0.0); }
  let strideRemainder = u32(whole) % stride;
  let roundsUp = 2u * strideRemainder >= stride ||
    (2u * strideRemainder + 1u == stride && remainder >= halfDenominator);
  // Compute complements independently so a tiny nonzero tap still participates in validity.
  let upper = (f32(strideRemainder) + f32(remainder) / f32(center.denominator)) / f32(stride);
  let lowerWeight = (f32(stride - 1u - strideRemainder) +
    f32(center.denominator - remainder) / f32(center.denominator)) / f32(stride);
  return ModelAxis(lower, lower + u32(roundsUp), lowerWeight, upper);
}

fn nearestModelCell(horizontal: ModelAxis, vertical: ModelAxis, rowWidth: u32) -> u32 {
  return vertical.nearest * rowWidth + horizontal.nearest;
}
`;function X(e=!1){return`
fn sampleModelBilinear(horizontal: ModelAxis, vertical: ModelAxis, rowWidth: u32, channel: u32) -> ModelSample {
  var value = 0.0;
  ${e?`
  var minimumTap = 1.0;
  var maximumTap = 0.0;`:``}
  for (var rowOffset = 0u; rowOffset < 2u; rowOffset++) {
    for (var columnOffset = 0u; columnOffset < 2u; columnOffset++) {
      let weight = select(horizontal.lowerWeight, horizontal.upperWeight, columnOffset != 0u)
        * select(vertical.lowerWeight, vertical.upperWeight, rowOffset != 0u);
      if (weight > 0.0) {
        let cell = (vertical.lower + rowOffset) * rowWidth + horizontal.lower + columnOffset;
        let tap = loadModelSample(cell, channel);
        if (!tap.valid) { return ModelSample(0.0, false); }
        value += weight * tap.value;
        ${e?`
        minimumTap = min(minimumTap, tap.value);
        maximumTap = max(maximumTap, tap.value);`:``}
      }
    }
  }
  ${e?`
  // Restore the convex bounds of the valid taps after floating-point rounding.
  value = clamp(value, minimumTap, maximumTap);`:``}
  return ModelSample(value, isFiniteValue(value));
}
`}function Z(e,t,n,r,i){return e===`NCHW`?`${n} * ${r}u + ${t}`:`${t} * ${i}u + ${n}`}function ne(e){return e===`edge`?`return min(pixel, size - 1u);`:e===`zero`?`return pixel;`:`
    if (size == 1u) { return 0u; }
    let period = 2u * (size - 1u);
    let phase = pixel % period;
    return min(phase, period - phase);
  `}var Q=`
fn readModelParameter(slot: u32) -> f32 {
  return bitcast<f32>(modelParameters[modelParametersOffset + slot]);
}
fn validModelBandParameters(start: u32, floatNodata: bool) -> bool {
  let flag = modelParameters[modelParametersOffset + start + 4u];
  let divisor = readModelParameter(start + 1u);
  return isFiniteValue(readModelParameter(start)) &&
    isFiniteValue(divisor) && divisor >= 1.1754943508222875e-38 &&
    isFiniteValue(readModelParameter(start + 2u)) &&
    isFiniteValue(readModelParameter(start + 3u)) &&
    flag <= 1u && (!floatNodata || flag == 0u || isFiniteValue(readModelParameter(start + 5u)));
}
`;function $(e){return e===`float16`?`isFiniteValue(fillValue) && abs(fillValue) <= ${L}.0`:`isFiniteValue(fillValue)`}function re(e,t){let n=e.map((e,t)=>`validModelBandParameters(${1+t*6}u, ${e===`float32`})`);return{declarations:f+Q,body:`
  let fillValue = readModelParameter(0u);
  complete[completeOffset] = u32((${$(t)}) && ${n.join(` && `)});
`}}function ie(e){if(e===`float32`)return`
  let scaledValue = rawValue * scale;
  // Cancel the dominant opposing terms before adding the smaller term.
  if (abs(scaledValue) <= min(abs(offset), abs(center)) && (offset < 0.0) == (center < 0.0)) {
    return (offset - center) + scaledValue;
  }
  if (abs(offset) <= min(abs(scaledValue), abs(center)) && (scaledValue < 0.0) == (center < 0.0)) {
    return (scaledValue - center) + offset;
  }
  return (scaledValue + offset) - center;
`;let t=e===`sint32`,n=t?`-2147483648.0`:`0.0`,r=t?`2147483648.0`:`4294967296.0`;return`
  let centerWhole = trunc(center);
  if (scale == 1.0 && offset == 0.0 && centerWhole >= ${n} && centerWhole <= ${r}) {
    // Compare and subtract native integers before converting the residual to float32.
    let sampleOrder = ${t?`bitcast<u32>(rawValue) ^ 0x80000000u`:`rawValue`};
    if (centerWhole == ${r}) {
      return -f32(0xffffffffu - sampleOrder) - 1.0;
    }
    let anchorOrder = ${t?`bitcast<u32>(i32(centerWhole)) ^ 0x80000000u`:`u32(centerWhole)`};
    if (sampleOrder >= anchorOrder) {
      return f32(sampleOrder - anchorOrder) - (center - centerWhole);
    }
    return -f32(anchorOrder - sampleOrder) - (center - centerWhole);
  }
  // Keep native low bits through calibration where float32 products and sums permit.
  let upperValue = f32(rawValue >> 16u) * 65536.0;
  let lowerValue = f32(${t?`bitcast<u32>(rawValue)`:`rawValue`} & 65535u);
  let scaledUpper = upperValue * scale;
  if (abs(center) > abs(offset)) {
    return ((scaledUpper - center) + offset) + lowerValue * scale;
  }
  return ((scaledUpper + offset) - center) + lowerValue * scale;
`}function ae(e){let{geometry:t,channel:n,channelCount:r,layout:i,dtype:a,padding:o,method:s,bandFormat:c,hasValidity:l}=e,{sourceGrid:u,tensorGrid:d,modelSize:p}=t,m=d.width*d.height,h=1+n*6,g=c===`uint32`?`u32`:c===`sint32`?`i32`:`f32`;return{declarations:`
${f}
${Y}
${s===`bilinear`?X():``}
fn getPaddedCoordinate(pixel: u32, size: u32) -> u32 {
  ${ne(o)}
}
${Q}
fn centerModelSample(rawValue: ${g}, center: f32, scale: f32, offset: f32) -> f32 {
  ${ie(c)}
}
fn loadModelSample(cell: u32, channel: u32) -> ModelSample {
  _ = channel;
  ${l?`if (bandValidity[bandValidityOffset + cell] == 0u) { return ModelSample(0.0, false); }`:``}
  let rawValue = rasterValues[rasterValuesOffset + cell];
  ${c===`float32`?`if (!isFiniteValue(rawValue)) { return ModelSample(0.0, false); }`:``}
  if (modelParameters[modelParametersOffset + ${h+4}u] != 0u &&
      rawValue == ${g===`u32`?``:`bitcast<${g}>`}(
        modelParameters[modelParametersOffset + ${h+5}u])) {
    return ModelSample(0.0, false);
  }
  let centered = centerModelSample(rawValue, readModelParameter(${h}u),
    readModelParameter(${h+2}u), readModelParameter(${h+3}u));
  return ModelSample(centered, isFiniteValue(centered));
}`,body:`
  let tensorIndex = tensorValuesOffset + ${Z(i,`index`,`${n}u`,m,r)};
  let column = index % ${d.width}u;
  let row = index / ${d.width}u;
  let inside = column < ${p[0]}u && row < ${p[1]}u;
  ${o===`zero`?`
  if (!inside) {
    tensorValues[tensorIndex] = 0.0;
    pixelValidity[pixelValidityOffset + index] = 0u;
    return;
  }`:``}
  let fillValue = readModelParameter(0u);
  let safeFill = select(0.0, fillValue, ${$(a)});
  if (!validModelBandParameters(${h}u, ${c===`float32`})) {
    tensorValues[tensorIndex] = safeFill;
    pixelValidity[pixelValidityOffset + index] = 0u;
    return;
  }
  let modelColumn = getPaddedCoordinate(column, ${p[0]}u);
  let modelRow = getPaddedCoordinate(row, ${p[1]}u);
  let horizontal = getModelAxis(mapModelCenter(modelColumn, ${u.width}u, ${p[0]}u), 0i, 1u, 0u, ${u.width-1}u);
  let vertical = getModelAxis(mapModelCenter(modelRow, ${u.height}u, ${p[1]}u), 0i, 1u, 0u, ${u.height-1}u);
  let bandSample = ${s===`bilinear`?`sampleModelBilinear(horizontal, vertical, ${u.width}u, ${n}u)`:`loadModelSample(nearestModelCell(horizontal, vertical, ${u.width}u), ${n}u)`};
  let normalized = bandSample.value / readModelParameter(${h+1}u);
  let valid = bandSample.valid && isFiniteValue(normalized)${a===`float16`?` && abs(normalized) <= ${L}.0`:``};
  tensorValues[tensorIndex] = select(safeFill, normalized, valid);
  pixelValidity[pixelValidityOffset + index] = u32(inside && valid${n===0?``:` && pixelValidity[pixelValidityOffset + index] != 0u`});
`}}function oe(e){return`
  let first = 2u * index;
  var second = 0.0;
  if (first + 1u < ${e}u) {
    second = floatValues[floatValuesOffset + first + 1u];
  }
  halfWords[halfWordsOffset + index] = pack2x16float(vec2<f32>(floatValues[floatValuesOffset + first], second));
`}function se(e){let{geometry:t,outputStride:n,channelCount:r,layout:i,dtype:a,method:o,probability:s,softmax:c,hasRasterValues:l,hasClassIds:u,hasSourceValidity:p,hasPredictionValidity:m,hasPredictionComplete:h}=e,{sourceGrid:g,modelSize:_,tensorGrid:v,predictionSize:y,predictionOrigin:b,predictionCropOrigin:x,croppedPredictionSize:S}=t,C=g.width*g.height,w=y[0]*y[1],T=b.map(e=>2*e),E=x[0]+S[0]-1,D=x[1]+S[1]-1,O=m?`predictionValidity[predictionValidityOffset + cell] != 0u`:`
    let column = cell % ${y[0]}u;
    let row = cell / ${y[0]}u;
    // Retained prediction cells overlap the model footprint, so these products fit i32.
    let modelColumn = u32(clamp(i32(column * ${n}u) + ${Math.floor(b[0]+.5)}i, 0i, ${_[0]-1}i));
    let modelRow = u32(clamp(i32(row * ${n}u) + ${Math.floor(b[1]+.5)}i, 0i, ${_[1]-1}i));
    return inputValidity[inputValidityOffset + modelRow * ${v.width}u + modelColumn] != 0u;
`,k=l?`
  if (!valid) {
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      rasterValues[rasterValuesOffset + channel * ${C}u + index] = getQuietNaN(index);
    }
  }`:``,A=a===`float16`?`unpack2x16float(predictions[predictionsOffset + element / 2u])[element % 2u]`:`predictions[predictionsOffset + element]`,j=`
  var classId = 0u;
  var highest = -3.402823466e+38;
  if (valid) {
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      let prediction = ${o===`bilinear`?`sampleModelBilinear(horizontal, vertical, ${y[0]}u, channel)`:`loadModelSample(nearestModelCell(horizontal, vertical, ${y[0]}u), channel)`};
      if (!prediction.valid) { valid = false; break; }
      if (prediction.value > highest) {
        highest = prediction.value;
        classId = channel;
      }
      ${l?`rasterValues[rasterValuesOffset + channel * ${C}u + index] = prediction.value;`:``}
    }
  }
  ${c?`
  if (valid) {
    var denominator = 0.0;
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      let address = rasterValuesOffset + channel * ${C}u + index;
      let score = rasterValues[address];
      var exponent = 0.0;
      // exp(-104) rounds to zero in float32. Avoid overflow before subtracting opposite signs.
      if (!(score < 0.0 && highest > 0.0 && (score <= -104.0 || highest >= 104.0))) {
        exponent = exp(score - highest);
      }
      rasterValues[address] = exponent;
      denominator += exponent;
    }
    for (var channel = 0u; channel < CHANNEL_COUNT; channel++) {
      let address = rasterValuesOffset + channel * ${C}u + index;
      rasterValues[address] /= denominator;
    }
  }`:``}
  ${k}`;return{declarations:`
const CHANNEL_COUNT: u32 = ${r}u;
${Y}
fn validPredictionCell(cell: u32) -> bool {
  ${m?`return ${O};`:O}
}
${a===`uint32`?``:`
${f}
${l?d:``}
${o===`bilinear`?X(s):``}
fn loadModelSample(cell: u32, channel: u32) -> ModelSample {
  if (!validPredictionCell(cell)) { return ModelSample(0.0, false); }
  let element = ${Z(i,`cell`,`channel`,w,r)};
  let value = ${A};
  return ModelSample(value, isFiniteValue(value)${s?` && value >= 0.0 && value <= 1.0`:``});
}`}
`,body:`
  let column = index % ${g.width}u;
  let row = index / ${g.width}u;
  let modelColumn = mapModelCenter(column, ${_[0]}u, ${g.width}u);
  let modelRow = mapModelCenter(row, ${_[1]}u, ${g.height}u);
  let modelCell = modelRow.whole * ${v.width}u + modelColumn.whole;
  let horizontal = getModelAxis(modelColumn, ${T[0]}i, ${n}u, ${x[0]}u, ${E}u);
  let vertical = getModelAxis(modelRow, ${T[1]}i, ${n}u, ${x[1]}u, ${D}u);
  var valid = inputValidity[inputValidityOffset + modelCell] != 0u
    ${p?`&& sourceValidity[sourceValidityOffset + index] != 0u`:``}
    ${h?`&& predictionComplete[predictionCompleteOffset] == 1u`:``};
  ${a===`uint32`?`
  let cell = nearestModelCell(horizontal, vertical, ${y[0]}u);
  let classId = predictions[predictionsOffset + cell];
  valid = valid && classId < CHANNEL_COUNT && validPredictionCell(cell);`:j}
  ${u?`classIds[classIdsOffset + index] = select(0xffffffffu, classId, valid);`:``}
  pixelValidity[pixelValidityOffset + index] = u32(valid);
`}}export{se as a,ee as c,H as d,G as f,re as i,q as l,W as m,oe as n,te as o,z as p,ae as r,J as s,K as t,R as u};