import{rt as e}from"./dist-DkmyNt-b.js";import{i as t,n,t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{f as i,o as a}from"./analysis-validation-error-CvcPbFHS.js";import{n as o}from"./gpu-command-dispatch-metadata-DJKMHSaj.js";import{d as s,h as c,m as l,p as u}from"./construction-snapshot-DoJVhTks.js";import{n as d}from"./graph-vector-view-utils-yrbf6rx_.js";import{i as f,r as p,t as m}from"./gpu-chunk-utils-DgInFgjk.js";import{i as h,n as g,r as _,t as v}from"./gpu-fft-utils-C1LfmzeI.js";var y=`\
struct GPUFFT2DParameters {
  width: u32,
  height: u32,
  axis: u32,
  passKind: u32,
  transformSize: u32,
  stage: u32,
  directionSign: f32,
  normalizationScale: f32,
  inputOffset: u32,
  outputOffset: u32,
  padding: vec2u,
};

@group(0) @binding(0) var<storage, read> inputValues: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<vec2f>;
@group(0) @binding(2) var<uniform> parameters: GPUFFT2DParameters;

${v}

fn getLinearIndex(xCoordinate: u32, yCoordinate: u32, batchIndex: u32) -> u32 {
  return batchIndex * parameters.width * parameters.height +
    yCoordinate * parameters.width + xCoordinate;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) globalIdentifier: vec3u) {
  if (globalIdentifier.x >= parameters.width || globalIdentifier.y >= parameters.height) {
    return;
  }

  let horizontal = parameters.axis == 0u;
  let coordinate = select(globalIdentifier.y, globalIdentifier.x, horizontal);
  var sourceCoordinate = coordinate;

  if (parameters.passKind == 0u) {
    sourceCoordinate = reverseLowBits(coordinate, parameters.stage);
  } else {
    let butterflySpan = 1u << parameters.stage;
    let butterflyHalfSpan = butterflySpan >> 1u;
    let butterflyOffset = coordinate & (butterflySpan - 1u);
    let twiddleIndex = butterflyOffset & (butterflyHalfSpan - 1u);
    let butterflyStart = coordinate - butterflyOffset;
    let firstCoordinate = butterflyStart + twiddleIndex;
    let secondCoordinate = firstCoordinate + butterflyHalfSpan;

    let firstX = select(globalIdentifier.x, firstCoordinate, horizontal);
    let firstY = select(firstCoordinate, globalIdentifier.y, horizontal);
    let secondX = select(globalIdentifier.x, secondCoordinate, horizontal);
    let secondY = select(secondCoordinate, globalIdentifier.y, horizontal);
    let firstValue = inputValues[parameters.inputOffset + getLinearIndex(firstX, firstY, globalIdentifier.z)];
    let secondValue = inputValues[parameters.inputOffset + getLinearIndex(secondX, secondY, globalIdentifier.z)];
    let angle = parameters.directionSign * 2.0 * GPU_FFT_PI *
      f32(twiddleIndex) / f32(butterflySpan);
    let twiddle = vec2f(cos(angle), sin(angle));
    let rotatedSecondValue = multiplyComplex(secondValue, twiddle);
    let butterflyValue = select(
      firstValue + rotatedSecondValue,
      firstValue - rotatedSecondValue,
      butterflyOffset >= butterflyHalfSpan
    );
    outputValues[parameters.outputOffset + getLinearIndex(globalIdentifier.x, globalIdentifier.y, globalIdentifier.z)] =
      butterflyValue * parameters.normalizationScale;
    return;
  }

  let sourceX = select(globalIdentifier.x, sourceCoordinate, horizontal);
  let sourceY = select(sourceCoordinate, globalIdentifier.y, horizontal);
  outputValues[parameters.outputOffset + getLinearIndex(globalIdentifier.x, globalIdentifier.y, globalIdentifier.z)] =
    inputValues[parameters.inputOffset + getLinearIndex(sourceX, sourceY, globalIdentifier.z)] *
      parameters.normalizationScale;
}
`,b=2,x=g,S=class{id;stats;props;constructor(e){this.props=e,this.id=e.id??`gpu-fft2d`,this.stats=E(e.width,e.height,e.batchCount??1);let t=e.direction??`forward`;if(t!==`forward`&&t!==`inverse`)throw Error(`GPUFFT2D direction must be forward or inverse`);for(let t of[e.input,e.output]){if(t.length<this.stats.elementCount*(e.batchCount??1))throw Error(`GPUFFT2D views must contain width * height * batchCount complex values`);for(let e of d(t))if(e.format!==`float32x2`||e.byteStride!==8||e.rowByteLength!==8||e.byteOffset%8!=0)throw Error(`GPUFFT2D requires packed, vec2-aligned float32x2 views`)}}getCommandNodes(e){f(e,[this.props.input],[this.props.output]);let t=T(e.device,this.props);if(!t.supported)throw Error(t.reason);let n=this.stats.elementCount*(this.props.batchCount??1),r=u(e,this.props.input,n),a=u(e,this.props.output,n),o=[],l=!(r instanceof i)&&!(a instanceof i)&&[r,a].every(t=>c(t).size<=e.device.limits.maxStorageBufferBindingSize)&&this.stats.complexBufferByteLength<=e.device.limits.maxBufferSize&&(this.props.batchCount??1)<=e.device.limits.maxComputeWorkgroupsPerDimension,d=l?n:this.stats.elementCount,m=s(e,`${this.id}-scratch`,`float32x2`,d);if(l)return C(e,this,r,a,m,this.props.batchCount??1,this.id);let h=s(e,`${this.id}-field`,`float32x2`,d),g=this.stats.passCount%2==0?h:m;for(let t=0;t<(this.props.batchCount??1);t++){let n=t*d,i=`${this.id}-batch-${t}`;o.push(...w(e,`${i}-gather`,p(e,r,n,d),g,!0)),o.push(...C(e,this,g,h,m,1,i)),o.push(...w(e,`${i}-scatter`,p(e,a,n,d),h,!1))}return o}};function C(n,r,i,s,c,u,d){let f=[],p=D(r.props.width,r.props.height),m=i;for(let[n,i]of p.entries()){let h=(p.length-n)%2==0?c:s,g=m,_=`${d}-${n}`,v=r.props.direction??`forward`,b=k({width:r.props.width,height:r.props.height,...i,direction:v,normalizationScale:v===`inverse`&&n===p.length-1?1/r.stats.elementCount:1,inputOffset:g.byteOffset%256/8,outputOffset:h.byteOffset%256/8}),x=[r.stats.workgroupCount[0],r.stats.workgroupCount[1],u];f.push(o(a({id:_,resources:[{buffer:g,usage:`storage-read`},{buffer:h,usage:`storage-write`}],workload:{commandCount:1,maximumWorkgroupCount:x[0]*x[1]*u,maximumInvocationCount:x[0]*x[1]*u*64},compile:({device:n})=>{let r=n.createBuffer({id:`${_}-parameters`,data:b,usage:e.UNIFORM}),i;try{i=new t(n,{id:_,source:y,shaderLayout:{bindings:[{name:`inputValues`,type:`read-only-storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1},{name:`parameters`,type:`uniform`,group:0,location:2}]}})}catch(e){throw r.destroy(),e}return{encode:({computePass:e,getBuffer:t})=>i.dispatch(e,{bindings:{inputValues:l(g,t),outputValues:l(h,t),parameters:r},x:x[0],y:x[1],z:x[2]}),destroy:()=>{i.destroy(),r.destroy()}}}}),x)),m=h}return f}function w(e,t,i,a,o){let s=[],c=0;for(let l of i.data){for(let i=0;i<l.length;){let u=l.byteOffset+i*8,d=Math.min(l.length-i,Math.floor((e.device.limits.maxStorageBufferBindingSize-u%256)/8));if(d<1)throw Error(`GPUFFT2D chunk offset exceeds storage binding capacity`);let f=e.createDataView(l.buffer,{format:`float32x2`,byteOffset:u,length:d}),p=o?f:a,h=o?a:f,g=o?u%256/8:c+i,_=o?c+i:u%256/8,v=r(t,d,64,e.device.limits.maxComputeWorkgroupsPerDimension);s.push(m(e,{id:`${t}-${s.length}`,inputs:{inputValues:p},outputs:{outputValues:h},dispatch:v,workgroupSize:64,source:`@group(0) @binding(0) var<storage, read> inputValues: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<vec2f>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${n(v,64)}
  if (index < ${d}u) {
    outputValues[${_}u + index] = inputValues[${g}u + index];
  }
}`})),i+=d}c+=l.length}return s}function T(e,t){let n=A(t.width,t.height,t.batchCount??1);if(n)return{supported:!1,reason:n};let r=E(t.width,t.height,t.batchCount??1);if(e.type!==`webgpu`)return{supported:!1,reason:`GPUFFT2D requires WebGPU.`,stats:r};if(e.limits.maxStorageBuffersPerShaderStage<2)return{supported:!1,reason:`GPUFFT2D requires two compute storage buffers.`,stats:r};if(e.limits.maxUniformBuffersPerShaderStage<1)return{supported:!1,reason:`GPUFFT2D requires one compute uniform buffer.`,stats:r};if(e.limits.maxComputeInvocationsPerWorkgroup<64||e.limits.maxComputeWorkgroupSizeX<8||e.limits.maxComputeWorkgroupSizeY<8)return{supported:!1,reason:`GPUFFT2D requires 8 by 8 compute workgroups.`,stats:r};if(r.workgroupCount[0]>e.limits.maxComputeWorkgroupsPerDimension||r.workgroupCount[1]>e.limits.maxComputeWorkgroupsPerDimension||(t.input&&t.output?1:r.workgroupCount[2])>e.limits.maxComputeWorkgroupsPerDimension)return{supported:!1,reason:`GPUFFT2D workgroup count exceeds the device dispatch limit.`,stats:r};let i=t.input&&t.output?r.elementCount*8:r.complexBufferByteLength;return i>e.limits.maxStorageBufferBindingSize?{supported:!1,reason:`GPUFFT2D complex buffer exceeds maxStorageBufferBindingSize.`,stats:r}:i>e.limits.maxBufferSize?{supported:!1,reason:`GPUFFT2D complex buffer exceeds maxBufferSize.`,stats:r}:{supported:!0,stats:r}}function E(e,t,n=1){let r=A(e,t,n);if(r)throw Error(r);let i=Math.log2(e),a=Math.log2(t),o=i+a+2,s=e*t,c=s*n*2*Float32Array.BYTES_PER_ELEMENT;return Object.freeze({width:e,height:t,...n>1?{batchCount:n}:{},elementCount:s,complexBufferByteLength:c,horizontalStageCount:i,verticalStageCount:a,passCount:o,dispatchCountPerEncode:o,workgroupSize:Object.freeze([8,8,1]),workgroupCount:Object.freeze([Math.ceil(e/8),Math.ceil(t/8),n]),scratchBufferByteLength:c,parameterBufferCount:o,parameterBufferByteLength:o*48})}function D(e,t){let n=[];return O(n,`horizontal`,e),O(n,`vertical`,t),n}function O(e,t,n){for(let r of h(n))e.push({axis:t,transformSize:n,...r})}function k(e){let t=new ArrayBuffer(48),n=new Uint32Array(t),r=new Float32Array(t);return n[0]=e.width,n[1]=e.height,n[2]=e.axis===`horizontal`?0:1,n[3]=e.kind===`bit-reversal`?0:1,n[4]=e.transformSize,n[5]=e.stage,r[6]=e.direction===`forward`?-1:1,r[7]=e.normalizationScale,n[8]=e.inputOffset,n[9]=e.outputOffset,n}function A(e,t,n=1){let r=j(`width`,e);if(r)return r;let i=j(`height`,t);if(i)return i;if(!Number.isSafeInteger(n)||n<=0)return`GPUFFT2D batchCount must be a positive integer.`;if(e*t*n>4294967295)return`GPUFFT2D logical length must fit uint32 addressing.`}function j(e,t){return _(`GPUFFT2D`,e,t)}export{E as a,T as i,x as n,b as r,S as t};