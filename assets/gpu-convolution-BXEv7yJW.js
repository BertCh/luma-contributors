import{o as e,p as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,n as r,t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as a}from"./graph-vector-view-utils-yrbf6rx_.js";import{i as o,n as s,t as c}from"./gpu-fft-utils-C1LfmzeI.js";import{d as l,f as u,g as d,h as f,m as p,p as m,y as h}from"./construction-snapshot-DoJVhTks.js";var g=class{id;input;kernel;output;width;height;kernelWidth;kernelHeight;strategy;boundary;stats;constructor(e){this.id=e.id??`gpu-convolution`,this.input=e.input,this.kernel=e.kernel,this.output=e.output,this.width=e.width,this.height=e.height,this.kernelWidth=e.kernelWidth,this.kernelHeight=e.kernelHeight,this.strategy=e.strategy??`auto`,this.boundary=e.boundary??`zero`,this.stats=_(e);for(let e of[this.input,this.kernel,this.output])for(let t of a(e))h(t,[`float32`],this.id);if(this.input.length<this.stats.elementCount)throw Error(`${this.id} input must contain at least width * height rows`);if(this.kernel.length<this.stats.kernelElementCount)throw Error(`${this.id} kernel must contain at least kernelWidth * kernelHeight rows`);if(this.output.length<this.stats.elementCount)throw Error(`${this.id} output must contain at least width * height rows`);let t=new Set(a(this.input).map(e=>e.buffer)),n=new Set(a(this.kernel).map(e=>e.buffer)),r=a(this.output);if(r.some(e=>t.has(e.buffer)||n.has(e.buffer)))throw Error(`${this.id} output must use a separate buffer from input and kernel`);if(a(this.input).some(e=>n.has(e.buffer)))throw Error(`${this.id} input and kernel must use separate buffers`);for(let[e,t]of r.entries())if(r.slice(0,e).some(e=>u(e,t)))throw Error(`${this.id} output chunks must not overlap`);if(![`auto`,`direct`,`fft`].includes(this.strategy))throw Error(`${this.id} strategy must be auto, direct, or fft`)}getCommandNodes(e){let t=[];I(e,this.input,`${this.id} input`),I(e,this.kernel,`${this.id} kernel`),I(e,this.output,`${this.id} output`);let n=v(e.device,{width:this.width,height:this.height,kernelWidth:this.kernelWidth,kernelHeight:this.kernelHeight,strategy:this.strategy,boundary:this.boundary,input:this.input,kernel:this.kernel,output:this.output});if(!n.supported||!n.strategy)throw Error(n.reason);return n.strategy===`direct`?t.push(...y(e,this)):t.push(...x(e,this)),t}};function _(e){j(e);let t=e.boundary??`zero`,n=e.width*e.height,r=e.kernelWidth*e.kernelHeight;if(!Number.isSafeInteger(n)||n>4294967295)throw Error(`GPUConvolution width * height must fit in a uint32 index range.`);if(!Number.isSafeInteger(r)||r>4294967295)throw Error(`GPUConvolution kernel dimensions must fit in a uint32 index range.`);let i=M(e.width,e.kernelWidth,t),a=M(e.height,e.kernelHeight,t),o=i*a,s=Math.log2(i)+Math.log2(a)+2,c=o*2*Float32Array.BYTES_PER_ELEMENT;return Object.freeze({width:e.width,height:e.height,kernelWidth:e.kernelWidth,kernelHeight:e.kernelHeight,boundary:t,elementCount:n,kernelElementCount:r,directMultiplyAddCount:n*r,fftWidth:i,fftHeight:a,fftElementCount:o,fftTransformPassCount:s,fftDispatchCount:3*s+3,fftComplexBufferByteLength:c,fftLogicalTransientByteLength:9*c})}function v(e,t){let n;try{n=_(t)}catch(e){return{supported:!1,reason:e.message}}if(e.type!==`webgpu`)return{supported:!1,reason:`GPUConvolution requires WebGPU.`,stats:n};if(e.limits.maxStorageBuffersPerShaderStage<3)return{supported:!1,reason:`GPUConvolution requires three compute storage buffers.`,stats:n};if(e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)return{supported:!1,reason:`GPUConvolution requires 256 compute invocations.`,stats:n};let r=Math.max(n.elementCount,n.kernelElementCount)*Float32Array.BYTES_PER_ELEMENT,o=t.input&&t.kernel&&t.output;if(!o&&(r>e.limits.maxStorageBufferBindingSize||r>e.limits.maxBufferSize))return{supported:!1,reason:`GPUConvolution scalar data exceeds device buffer limits.`,stats:n};if(o)for(let[r,i]of[[t.input,n.elementCount],[t.kernel,n.kernelElementCount],[t.output,n.elementCount]]){let t=i;for(let i of a(r)){let r=Math.min(t,i.length);if(r&&(f(i).size-(i.length-r)*4>e.limits.maxStorageBufferBindingSize||i.buffer.byteLength>e.limits.maxBufferSize))return{supported:!1,reason:`GPUConvolution chunk exceeds device buffer limits.`,stats:n};if(t-=r,!t)break}}let s=n.elementCount;if(t.output){let e=n.elementCount;s=0;for(let n of a(t.output)){let t=Math.min(e,n.length);if(s=Math.max(s,t),e-=t,!e)break}}try{i(`GPUConvolution`,s,256,e.limits.maxComputeWorkgroupsPerDimension)}catch(e){return{supported:!1,reason:e.message,stats:n}}let c=t.strategy??`auto`;if(![`auto`,`direct`,`fft`].includes(c))return{supported:!1,reason:`GPUConvolution strategy must be auto, direct, or fft.`,stats:n};let l=N(e,t,n),u=c===`auto`?n.kernelElementCount<=4096||l?`direct`:`fft`:c;return u===`fft`&&l?{supported:!1,reason:l,stats:n}:{supported:!0,stats:n,strategy:u}}function y(e,t){let n=[],r=b(e,t.input,t.stats.elementCount),a=b(e,t.kernel,t.stats.kernelElementCount),o=b(e,t.output,t.stats.elementCount);for(let s of o){let o=i(t.id,s.length,256,e.device.limits.maxComputeWorkgroupsPerDimension),c=!0;for(let i of a)for(let a of r){let r=O({...t,input:a.data,kernel:i.data,output:s.data,inputLogicalOffset:a.offset,kernelLogicalOffset:i.offset,outputLogicalOffset:s.offset,initializeOutput:c},o);n.push(...D(e,{id:`${t.id}-direct-${n.length}`,source:r,bindings:{inputValues:a.data,kernelValues:i.data},outputs:{outputValues:s.data},dispatchLayout:o,operation:`GPUConvolution.direct`,readOutputs:!c,readByteLength:s.length*i.length*8+(c?0:s.length*4),writeByteLength:s.length*4})),c=!1}}return n}function b(e,n,r){return t(a(m(e,n,r))).filter(e=>e.length)}function x(e,t){let n=[],{fftElementCount:r}=t.stats,i=l(e,`${t.id}-fft-packed-input`,`float32x2`,r),a=l(e,`${t.id}-fft-packed-kernel`,`float32x2`,r),o=l(e,`${t.id}-fft-input-spectrum`,`float32x2`,r),s=l(e,`${t.id}-fft-kernel-spectrum`,`float32x2`,r),c=l(e,`${t.id}-fft-product-spectrum`,`float32x2`,r),u=l(e,`${t.id}-fft-inverse-spatial`,`float32x2`,r),d=l(e,`${t.id}-fft-input-scratch`,`float32x2`,r),f=l(e,`${t.id}-fft-kernel-scratch`,`float32x2`,r),p=l(e,`${t.id}-fft-inverse-scratch`,`float32x2`,r);return n.push(...S(e,t,i,a)),n.push(...T(e,`${t.id}-fft-input`,i,o,d,t.stats.fftWidth,t.stats.fftHeight,`forward`)),n.push(...T(e,`${t.id}-fft-kernel`,a,s,f,t.stats.fftWidth,t.stats.fftHeight,`forward`)),n.push(...C(e,t,o,s,c)),n.push(...T(e,`${t.id}-fft-inverse`,c,u,p,t.stats.fftWidth,t.stats.fftHeight,`inverse`)),n.push(...w(e,t,u)),n}function S(e,t,n,a){let o=[],s=b(e,t.input,t.stats.elementCount),c=b(e,t.kernel,t.stats.kernelElementCount),l=i(`${t.id} FFT pack`,t.stats.fftElementCount,256,e.device.limits.maxComputeWorkgroupsPerDimension);if(s.length>1||c.length>1){for(let[i,u,f]of[[`input`,s,n],[`kernel`,c,a]])for(let[n,a]of u.entries()){let s=i===`input`?`let sourceX = i32(coordinateX);
  let sourceY = i32(coordinateY);`:`var signedX = i32(coordinateX);
  var signedY = i32(coordinateY);
  if (coordinateX > ${Math.floor(t.kernelWidth/2)}u) {
    signedX -= i32(FFT_WIDTH);
  }
  if (coordinateY > ${Math.floor(t.kernelHeight/2)}u) {
    signedY -= i32(FFT_HEIGHT);
  }
  let sourceX = signedX + ${Math.floor(t.kernelWidth/2)};
  let sourceY = signedY + ${Math.floor(t.kernelHeight/2)};`,c=i===`input`?t.width:t.kernelWidth,u=i===`input`?t.height:t.kernelHeight,p=`const FFT_ELEMENT_COUNT: u32 = ${t.stats.fftElementCount}u;
const FFT_WIDTH: u32 = ${t.stats.fftWidth}u;
const FFT_HEIGHT: u32 = ${t.stats.fftHeight}u;
@group(0) @binding(0) var<storage, read> sourceValues: array<f32>;
@group(0) @binding(1) var<storage, read_write> packedValues: array<vec2f>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${r(l,256)}
  if (index >= FFT_ELEMENT_COUNT) {
    return;
  }
  ${n===0?`packedValues[index] = vec2f(0.0);`:``}
  let coordinateY = index / FFT_WIDTH;
  let coordinateX = index % FFT_WIDTH;
  ${s}
  if (sourceX >= 0 && sourceX < ${c} && sourceY >= 0 && sourceY < ${u}) {
    let sourceIndex = u32(sourceY) * ${c}u + u32(sourceX);
    if (sourceIndex >= ${a.offset}u && sourceIndex - ${a.offset}u < ${a.length}u) {
      packedValues[index] = vec2f(sourceValues[${d(a.data)}u + sourceIndex - ${a.offset}u], 0.0);
    }
  }
}`;o.push(...D(e,{id:`${t.id}-fft-pack-${i}-${n}`,source:p,bindings:{sourceValues:a.data},outputs:{packedValues:f},dispatchLayout:l,operation:`GPUConvolution.fft.pack`,readByteLength:a.length*4,writeByteLength:n===0?t.stats.fftComplexBufferByteLength:a.length*8}))}return o}let u=k({...t,input:s[0].data,kernel:c[0].data},l);return o.push(...D(e,{id:`${t.id}-fft-pack`,source:u,bindings:{inputValues:s[0].data,kernelValues:c[0].data},outputs:{packedInput:n,packedKernel:a},dispatchLayout:l,operation:`GPUConvolution.fft.pack`,readByteLength:(t.stats.elementCount+t.stats.kernelElementCount)*Float32Array.BYTES_PER_ELEMENT,writeByteLength:2*t.stats.fftComplexBufferByteLength})),o}function C(e,t,n,a,o){let s=[],l=i(`${t.id} FFT multiply`,t.stats.fftElementCount,256,e.device.limits.maxComputeWorkgroupsPerDimension),u=`${c}
const ELEMENT_COUNT: u32 = ${t.stats.fftElementCount}u;
@group(0) @binding(0) var<storage, read> inputSpectrum: array<vec2f>;
@group(0) @binding(1) var<storage, read> kernelSpectrum: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> productSpectrum: array<vec2f>;
@compute @workgroup_size(256) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(l,256)}
  if (index >= ELEMENT_COUNT) { return; }
  productSpectrum[index] = multiplyComplex(inputSpectrum[index], kernelSpectrum[index]);
}`;return s.push(...D(e,{id:`${t.id}-fft-multiply`,source:u,bindings:{inputSpectrum:n,kernelSpectrum:a},outputs:{productSpectrum:o},dispatchLayout:l,operation:`GPUConvolution.fft.multiply`,readByteLength:2*t.stats.fftComplexBufferByteLength,writeByteLength:t.stats.fftComplexBufferByteLength})),s}function w(e,t,n){let a=[],o=b(e,t.output,t.stats.elementCount);for(let[s,c]of o.entries()){let o=i(`${t.id} FFT crop`,c.length,256,e.device.limits.maxComputeWorkgroupsPerDimension),l=`const ELEMENT_COUNT: u32 = ${c.length}u;
const WIDTH: u32 = ${t.width}u;
const FFT_WIDTH: u32 = ${t.stats.fftWidth}u;
@group(0) @binding(0) var<storage, read> inverseSpatial: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<f32>;
@compute @workgroup_size(256) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(o,256)}
  if (index >= ELEMENT_COUNT) {
    return;
  }
  let row = ${c.offset}u + index;
  let outputY = row / WIDTH;
  let outputX = row % WIDTH;
  outputValues[${d(c.data)}u + index] =
    inverseSpatial[outputY * FFT_WIDTH + outputX].x;
}`;a.push(...D(e,{id:`${t.id}-fft-crop-${s}`,source:l,bindings:{inverseSpatial:n},outputs:{outputValues:c.data},dispatchLayout:o,operation:`GPUConvolution.fft.crop`,readByteLength:c.length*2*Float32Array.BYTES_PER_ELEMENT,writeByteLength:c.length*Float32Array.BYTES_PER_ELEMENT}))}return a}function T(e,t,n,r,i,a,s,c){let l=[],u=[...o(a).map(e=>({axis:`horizontal`,...e})),...o(s).map(e=>({axis:`vertical`,...e}))],d=n;for(let[n,o]of u.entries()){let f=(u.length-n)%2==0?i:r;l.push(...E(e,{id:`${t}-${o.axis}-${o.kind}-${o.stage}`,input:d,output:f,width:a,height:s,direction:c,pass:o,finalPass:n===u.length-1})),d=f}return l}function E(e,t){let n=[],r=t.width*t.height,a=i(t.id,r,256,e.device.limits.maxComputeWorkgroupsPerDimension),o=A(t,a);return n.push(...D(e,{id:t.id,source:o,bindings:{inputValues:t.input},outputs:{outputValues:t.output},dispatchLayout:a,operation:`GPUConvolution.fft.transform`,readByteLength:r*2*Float32Array.BYTES_PER_ELEMENT,writeByteLength:r*2*Float32Array.BYTES_PER_ELEMENT})),n}function D(t,r){let i=[],a=[...Object.entries(r.bindings),...Object.entries(r.outputs)];return i.push(e({id:r.id,workload:{operation:r.operation,commandCount:1,maximumWorkgroupCount:r.dispatchLayout.x*r.dispatchLayout.y*r.dispatchLayout.z,maximumInvocationCount:r.dispatchLayout.x*r.dispatchLayout.y*r.dispatchLayout.z*256,readByteLength:r.readByteLength,writeByteLength:r.writeByteLength},resources:[...Object.values(r.bindings).map(e=>({buffer:e,usage:`storage-read`})),...Object.values(r.outputs).map(e=>({buffer:e,usage:r.readOutputs?`storage-read-write`:`storage-write`}))],compile:({device:e})=>{let t=new n(e,{id:r.id,source:r.source,shaderLayout:{bindings:a.map(([e],t)=>({name:e,type:t<Object.keys(r.bindings).length?`read-only-storage`:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:n})=>{let i={};for(let[e,t]of a)i[e]=p(t,n);t.dispatch(e,{bindings:i,x:r.dispatchLayout.x,y:r.dispatchLayout.y,z:r.dispatchLayout.z})},destroy:()=>t.destroy()}}})),i}function O(e,t){let n=e.boundary===`wrap`?`let wrappedX = ((sourceX % i32(WIDTH)) + i32(WIDTH)) % i32(WIDTH);
    let wrappedY = ((sourceY % i32(HEIGHT)) + i32(HEIGHT)) % i32(HEIGHT);
    let sourceIndex = u32(wrappedY) * WIDTH + u32(wrappedX);`:`if (sourceX < 0 || sourceX >= i32(WIDTH) || sourceY < 0 || sourceY >= i32(HEIGHT)) {
      continue;
    }
    let sourceIndex = u32(sourceY) * WIDTH + u32(sourceX);`;return`const ELEMENT_COUNT: u32 = ${Math.min(e.output.length,e.stats.elementCount)}u;
const WIDTH: u32 = ${e.width}u;
const HEIGHT: u32 = ${e.height}u;
const KERNEL_WIDTH: u32 = ${e.kernelWidth}u;
const KERNEL_HEIGHT: u32 = ${e.kernelHeight}u;
const KERNEL_CENTER_X: u32 = ${Math.floor(e.kernelWidth/2)}u;
const KERNEL_CENTER_Y: u32 = ${Math.floor(e.kernelHeight/2)}u;
const INPUT_OFFSET: u32 = ${d(e.input)}u;
const KERNEL_OFFSET: u32 = ${d(e.kernel)}u;
const OUTPUT_OFFSET: u32 = ${d(e.output)}u;
@group(0) @binding(0) var<storage, read> inputValues: array<f32>;
@group(0) @binding(1) var<storage, read> kernelValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<f32>;
@compute @workgroup_size(256) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(t,256)}
  if (index >= ELEMENT_COUNT) {
    return;
  }
  let outputIndex = ${e.outputLogicalOffset??0}u + index;
  let outputY = outputIndex / WIDTH;
  let outputX = outputIndex - outputY * WIDTH;
  var total = 0.0;
  for (var kernelLocalIndex = 0u; kernelLocalIndex < ${Math.min(e.kernel.length,e.stats.kernelElementCount)}u; kernelLocalIndex++) {
    let kernelIndex = ${e.kernelLogicalOffset??0}u + kernelLocalIndex;
    let kernelY = kernelIndex / KERNEL_WIDTH;
    let kernelX = kernelIndex % KERNEL_WIDTH;
    let sourceY = i32(outputY) - (i32(kernelY) - i32(KERNEL_CENTER_Y));
    let sourceX = i32(outputX) - (i32(kernelX) - i32(KERNEL_CENTER_X));
    let kernelValue = kernelValues[KERNEL_OFFSET + kernelLocalIndex];
    ${n}
    if (sourceIndex >= ${e.inputLogicalOffset??0}u &&
        sourceIndex - ${e.inputLogicalOffset??0}u < ${Math.min(e.input.length,e.stats.elementCount)}u) {
      total += inputValues[INPUT_OFFSET + sourceIndex - ${e.inputLogicalOffset??0}u] * kernelValue;
    }
  }
  outputValues[OUTPUT_OFFSET + index] ${e.initializeOutput===!1?`+=`:`=`} total;
}`}function k(e,t){return`const FFT_ELEMENT_COUNT: u32 = ${e.stats.fftElementCount}u;
const WIDTH: u32 = ${e.width}u;
const HEIGHT: u32 = ${e.height}u;
const FFT_WIDTH: u32 = ${e.stats.fftWidth}u;
const FFT_HEIGHT: u32 = ${e.stats.fftHeight}u;
const KERNEL_WIDTH: u32 = ${e.kernelWidth}u;
const KERNEL_HEIGHT: u32 = ${e.kernelHeight}u;
const KERNEL_CENTER_X: i32 = ${Math.floor(e.kernelWidth/2)};
const KERNEL_CENTER_Y: i32 = ${Math.floor(e.kernelHeight/2)};
const INPUT_OFFSET: u32 = ${d(e.input)}u;
const KERNEL_OFFSET: u32 = ${d(e.kernel)}u;
@group(0) @binding(0) var<storage, read> inputValues: array<f32>;
@group(0) @binding(1) var<storage, read> kernelValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> packedInput: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> packedKernel: array<vec2f>;
@compute @workgroup_size(256) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(t,256)}
  if (index >= FFT_ELEMENT_COUNT) { return; }
  let coordinateY = index / FFT_WIDTH;
  let coordinateX = index - coordinateY * FFT_WIDTH;
  var inputValue = 0.0;
  if (coordinateX < WIDTH && coordinateY < HEIGHT) {
    inputValue = inputValues[INPUT_OFFSET + coordinateY * WIDTH + coordinateX];
  }
  var signedX = i32(coordinateX);
  var signedY = i32(coordinateY);
  if (coordinateX > u32(KERNEL_CENTER_X)) { signedX -= i32(FFT_WIDTH); }
  if (coordinateY > u32(KERNEL_CENTER_Y)) { signedY -= i32(FFT_HEIGHT); }
  let kernelX = signedX + KERNEL_CENTER_X;
  let kernelY = signedY + KERNEL_CENTER_Y;
  var kernelValue = 0.0;
  if (kernelX >= 0 && kernelX < i32(KERNEL_WIDTH) &&
      kernelY >= 0 && kernelY < i32(KERNEL_HEIGHT)) {
    kernelValue = kernelValues[KERNEL_OFFSET + u32(kernelY) * KERNEL_WIDTH + u32(kernelX)];
  }
  packedInput[index] = vec2f(inputValue, 0.0);
  packedKernel[index] = vec2f(kernelValue, 0.0);
}`}function A(e,t){let n=e.width*e.height,i=e.pass.axis===`horizontal`,a=e.direction===`forward`?`-1.0`:`1.0`,o=e.direction===`inverse`&&e.finalPass?`${1/n}`:`1.0`,s=`const ELEMENT_COUNT: u32 = ${n}u;
const WIDTH: u32 = ${e.width}u;
const INPUT_OFFSET: u32 = ${F(e.input)}u;
const OUTPUT_OFFSET: u32 = ${F(e.output)}u;
@group(0) @binding(0) var<storage, read> inputValues: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<vec2f>;
${c}`,l=`let coordinateY = index / WIDTH;
  let coordinateX = index - coordinateY * WIDTH;`;if(e.pass.kind===`bit-reversal`){let n=i?`coordinateY * WIDTH + reverseLowBits(coordinateX, ${e.pass.stage}u)`:`reverseLowBits(coordinateY, ${e.pass.stage}u) * WIDTH + coordinateX`;return`${s}
@compute @workgroup_size(256) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(t,256)}
  if (index >= ELEMENT_COUNT) { return; }
  ${l}
  outputValues[OUTPUT_OFFSET + index] = inputValues[INPUT_OFFSET + ${n}];
}`}let u=1<<e.pass.stage,d=u>>1,f=i?`coordinateX`:`coordinateY`,p=i?`coordinateY * WIDTH + firstCoordinate`:`firstCoordinate * WIDTH + coordinateX`,m=i?`coordinateY * WIDTH + secondCoordinate`:`secondCoordinate * WIDTH + coordinateX`;return`${s}
@compute @workgroup_size(256) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(t,256)}
  if (index >= ELEMENT_COUNT) { return; }
  ${l}
  let butterflyOffset = ${f} & ${u-1}u;
  let twiddleIndex = butterflyOffset & ${d-1}u;
  let butterflyStart = ${f} - butterflyOffset;
  let firstCoordinate = butterflyStart + twiddleIndex;
  let secondCoordinate = firstCoordinate + ${d}u;
  let firstValue = inputValues[INPUT_OFFSET + ${p}];
  let secondValue = inputValues[INPUT_OFFSET + ${m}];
  let angle = ${a} * 2.0 * GPU_FFT_PI * f32(twiddleIndex) /
    f32(${u}u);
  let rotatedSecondValue = multiplyComplex(secondValue, vec2f(cos(angle), sin(angle)));
  let butterflyValue = select(
    firstValue + rotatedSecondValue,
    firstValue - rotatedSecondValue,
    butterflyOffset >= ${d}u
  );
  outputValues[OUTPUT_OFFSET + index] = butterflyValue * ${o};
}`}function j(e){for(let[t,n]of[[`width`,e.width],[`height`,e.height],[`kernelWidth`,e.kernelWidth],[`kernelHeight`,e.kernelHeight]])if(!Number.isSafeInteger(n)||n<=0)throw Error(`GPUConvolution ${t} must be a positive integer.`);if(e.kernelWidth%2==0||e.kernelHeight%2==0)throw Error(`GPUConvolution kernel dimensions must be odd.`);if(e.boundary!==void 0&&e.boundary!==`zero`&&e.boundary!==`wrap`)throw Error(`GPUConvolution boundary must be zero or wrap.`)}function M(e,t,n){let r=n===`zero`?e+t-1:e;return Math.max(2,2**Math.ceil(Math.log2(r)))}function N(e,t,n){if(t.boundary===`wrap`){if(!P(t.width)||!P(t.height))return`GPUConvolution FFT wrap boundary requires power-of-two input dimensions.`;if(t.kernelWidth>t.width||t.kernelHeight>t.height)return`GPUConvolution FFT wrap boundary requires the kernel to fit inside the input field.`}if(n.fftWidth>2048||n.fftHeight>2048)return`GPUConvolution FFT dimensions must not exceed ${s}.`;if(e.limits.maxStorageBuffersPerShaderStage<4)return`GPUConvolution FFT strategy requires four compute storage buffers.`;if(n.fftComplexBufferByteLength>e.limits.maxStorageBufferBindingSize||n.fftComplexBufferByteLength>e.limits.maxBufferSize)return`GPUConvolution FFT scratch exceeds device buffer limits.`;try{i(`GPUConvolution FFT`,n.fftElementCount,256,e.limits.maxComputeWorkgroupsPerDimension)}catch(e){return e.message}}function P(e){return!(e&e-1)}function F(e){return e.byteOffset%256/(2*Float32Array.BYTES_PER_ELEMENT)}function I(e,t,n){if(a(t).some(t=>t.buffer.graph!==e))throw Error(`${n} belongs to a different GPUCommandGraph`)}export{v as n,g as t};