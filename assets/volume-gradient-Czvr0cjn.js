import{d as e,s as t,x as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as d,n as f,t as p}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{n as m,o as h,p as g,r as _}from"./analysis-validation-error-CvcPbFHS.js";import{n as v}from"./graph-vector-view-utils-yrbf6rx_.js";import{d as y,f as b,g as x,h as S,m as C,n as w,p as T,r as ee,y as E}from"./construction-snapshot-DoJVhTks.js";import{b as D}from"./spatial-context-DmS4L1rK.js";import{t as te}from"./validate-writable-import-handles-G4nkyxoD.js";import{a as O,i as k,s as A}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as ne}from"./spectral-poisson-parameters-BJ8Vky-9.js";import{f as j,i as re,p as M,r as ie}from"./wgsl-common-BKrfDSni.js";import{n as ae}from"./define-run-CmSjKmXo.js";import{a as oe}from"./pointer-overlay-BrluZLp7.js";import{Ys as N}from"./entry-preview-BpX85BBF.js";function P(e,t){let n=x(e);if(n%t!==0)throw Error(`Finite-difference byteOffset must align with its WGSL array element type`);return n/t}function F(e,t,n){for(let[r,i]of[[e,n.inputComponentCount],[t,n.outputComponentCount]]){let e=i===1?`float32`:i===2?`float32x2`:`float32x4`;if(r.format!==e||r.length<n.elementCount)throw Error(`Finite-difference input and output must match the operator format and contain the field`);for(let t of v(r))E(t,[e],`Finite-difference view`),P(t,i)}let r=new Set(v(e).map(e=>e.buffer)),i=v(t);for(let[e,t]of i.entries()){if(r.has(t.buffer))throw Error(`Finite-difference output must use separate buffers`);if(i.slice(0,e).some(e=>b(e,t)))throw Error(`Finite-difference output chunks must not overlap`)}}function se(e,t,n,r){let i=e.limits.maxStorageBufferBindingSize,a=e.limits.maxBufferSize;if(!n||!r){let e=t.elementCount*Math.max(t.inputComponentCount,t.outputComponentCount)*4;return e>i||e>a?`Finite-difference field exceeds device limits.`:void 0}try{F(n,r,t);for(let e of[n,r]){let n=t.elementCount;for(let t of v(e)){let e=Math.min(n,t.length);if(e>0&&(S(t).size-(t.length-e)*t.byteStride>i||t.buffer.byteLength>a))return`Finite-difference chunk exceeds device buffer limits`;if(n-=e,!n)break}}}catch(e){return e.message}}function ce(e,t,n){let{id:r,stats:i}=t;for(let n of[t.input,t.output])if(v(n).some(t=>t.buffer.graph!==e))throw Error(`${r} views belong to a different GPUCommandGraph`);let a=g(v(T(e,t.input,i.elementCount))).filter(e=>e.length),o=g(v(T(e,t.output,i.elementCount))).filter(e=>e.length);for(let t of[...a,...o])if(S(t.data).size>e.device.limits.maxStorageBufferBindingSize||t.data.buffer.byteLength>e.device.limits.maxBufferSize)throw Error(`${r} chunk exceeds device buffer limits`);let s=a.length>1?i.depth===void 0?13:19:0,c=s?Math.min(4096,Math.floor(Math.min(e.device.limits.maxStorageBufferBindingSize,e.device.limits.maxBufferSize)/(s*i.inputComponentCount*4)),o.reduce((e,t)=>Math.max(e,t.length),0)):i.elementCount;if(c<1)throw Error(`${r} device cannot hold one stencil`);let l=s?y(e,`${r}-samples`,t.input.format,c*s):void 0,u=[],d=0;for(let t of o)for(let f=0;f<t.length;f+=c){let m=Math.min(c,t.length-f),h=e.createDataView(t.data.buffer,{format:t.data.format,byteOffset:t.data.byteOffset+f*t.data.byteStride,length:m}),g=t.offset+f;if(l)for(let t of a){let n=p(r,m*s,256,e.device.limits.maxComputeWorkgroupsPerDimension);u.push(I(`${r}-gather-${d++}`,`GPUFiniteDifference.gather`,t.data,l,le(t.data,t.offset,g,m,s,i,n),n,m*s*i.inputComponentCount*4,m*s*i.inputComponentCount*4))}let _={input:l??a[0].data,output:h,outputOffset:g,length:m,sampleCount:s},v=p(r,m,256,e.device.limits.maxComputeWorkgroupsPerDimension);u.push(I(!l&&o.length===1?r:`${r}-evaluate-${d++}`,`GPUFiniteDifference${i.depth===void 0?`2D`:`3D`}.${i.operator}`,_.input,h,n(_,v),v,m*i.inputComponentCount*4*(i.operator===`laplacian`?i.depth===void 0?9:13:i.depth===void 0?7:9),m*i.outputComponentCount*4))}return u}function I(e,t,n,r,i,a,o,s){return h({id:e,resources:[{buffer:n,usage:`storage-read`},{buffer:r,usage:`storage-write`}],workload:{operation:t,commandCount:1,maximumWorkgroupCount:a.x*a.y*a.z,maximumInvocationCount:a.x*a.y*a.z*256,readByteLength:o,writeByteLength:s},compile:({device:t})=>{let o=new d(t,{id:e,source:i,shaderLayout:{bindings:[{name:`inputValues`,type:`read-only-storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:t})=>{o.dispatch(e,{bindings:{inputValues:C(n,t),outputValues:C(r,t)},x:a.x,y:a.y,z:a.z})},destroy:()=>o.destroy()}}})}function le(e,t,n,r,i,a,o){let s=a.inputComponentCount===1?`f32`:`vec${a.inputComponentCount}f`,c=a.boundary===`periodic`?`coordinate = ((coordinate % extent) + extent) % extent;`:`coordinate = clamp(coordinate, vec3i(0), extent - vec3i(1));`;return`@group(0) @binding(0) var<storage, read> inputValues: array<${s}>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<${s}>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${f(o,256)}
  if (index >= ${r*i}u) {
    return;
  }
  let row = ${n}u + index / ${i}u;
  let slot = index % ${i}u;
  var coordinate = vec3i(i32(row % ${a.width}u), i32((row / ${a.width}u) % ${a.height}u), i32(row / ${a.width*a.height}u));
  if (slot != 0u) {
    let axis = (slot - 1u) / 6u;
    let distance = (slot - 1u) % 6u;
    coordinate[axis] += select(i32(distance) + 1, 2 - i32(distance), distance >= 3u);
  }
  let extent = vec3i(${a.width}, ${a.height}, ${a.depth??1});
  ${c}
  let source = (u32(coordinate.z) * ${a.height}u + u32(coordinate.y)) * ${a.width}u + u32(coordinate.x);
  if (source >= ${t}u && source - ${t}u < ${e.length}u) {
    outputValues[index] = inputValues[${P(e,a.inputComponentCount)}u + source - ${t}u];
  }
}`}function ue(e,t){return`let delta = coordinate - sampleOrigin;
  var slot = 0u;
  for (var axis = 0u; axis < ${e}u; axis++) {
    if (delta[axis] != 0) {
      let distance = u32(abs(delta[axis]));
      slot = 1u + axis * 6u + select(distance - 1u, distance + 2u, delta[axis] < 0);
    }
  }
  return inputValues[sampleRow * ${t}u + slot];`}var de=class{id;input;output;stats;constructor(e){this.id=e.id??`gpu-finite-difference-3d-${e.operator}`,this.input=e.input,this.output=e.output,this.stats=L(e),F(this.input,this.output,this.stats)}getCommandNodes(e){let t=R(e.device,{...this.stats,input:this.input,output:this.output});if(!t.supported)throw Error(t.reason);return ce(e,this,(e,t)=>fe({...e,stats:this.stats},t))}};function L(e){if(![e.width,e.height,e.depth].every(Number.isInteger))throw Error(`GPUFiniteDifference3D dimensions must be integers.`);if([e.width,e.height,e.depth].some(e=>e<4))throw Error(`GPUFiniteDifference3D dimensions must be at least 4 for second-order edges.`);let t=e.width*e.height*e.depth;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`GPUFiniteDifference3D volume must fit in a uint32 index range.`);if(e.spacing.length!==3||!e.spacing.every(e=>Number.isFinite(e)&&e>0))throw Error(`GPUFiniteDifference3D spacing must contain three positive finite values.`);if(![`gradient`,`divergence`,`curl`,`laplacian`].includes(e.operator))throw Error(`GPUFiniteDifference3D operator is invalid.`);let n=e.boundary??`one-sided`;if(![`one-sided`,`periodic`].includes(n))throw Error(`GPUFiniteDifference3D boundary must be one-sided or periodic.`);let r=e.operator===`gradient`||e.operator===`curl`;return Object.freeze({width:e.width,height:e.height,depth:e.depth,elementCount:t,spacing:Object.freeze([...e.spacing]),operator:e.operator,boundary:n,stencilOrder:2,inputComponentCount:e.operator===`gradient`||e.operator===`laplacian`?1:4,outputComponentCount:r?4:1})}function R(e,t){let n;try{n=L(t)}catch(e){return{supported:!1,reason:e.message}}if(e.type!==`webgpu`)return{supported:!1,reason:`GPUFiniteDifference3D requires WebGPU.`,stats:n};if(e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)return{supported:!1,reason:`GPUFiniteDifference3D requires 256 compute invocations.`,stats:n};let r=se(e,n,t.input,t.output);if(r)return{supported:!1,reason:r,stats:n};if(t.input&&t.output)return{supported:!0,stats:n};try{p(`GPUFiniteDifference3D`,n.elementCount,256,e.limits.maxComputeWorkgroupsPerDimension)}catch(e){return{supported:!1,reason:e.message,stats:n}}return{supported:!0,stats:n}}function fe(e,t){let{stats:n}=e,r=e.sampleCount??0,i=n.inputComponentCount===1?`f32`:`vec4f`,a=n.outputComponentCount===1?`f32`:`vec4f`,o=n.boundary===`periodic`,s=o?`return (sampleField(coordinate + axis) - sampleField(coordinate - axis)) / (2.0 * spacing);`:`let extent = axisExtent(axis);
  let position = axisPosition(coordinate, axis);
  if (position == 0) {
    return (-3.0 * sampleField(coordinate) + 4.0 * sampleField(coordinate + axis) -
      sampleField(coordinate + axis * 2)) / (2.0 * spacing);
  }
  if (position + 1 == extent) {
    return (3.0 * sampleField(coordinate) - 4.0 * sampleField(coordinate - axis) +
      sampleField(coordinate - axis * 2)) / (2.0 * spacing);
  }
  return (sampleField(coordinate + axis) - sampleField(coordinate - axis)) / (2.0 * spacing);`,c=o?`return (sampleField(coordinate + axis) - 2.0 * sampleField(coordinate) + sampleField(coordinate - axis)) / (spacing * spacing);`:`let extent = axisExtent(axis);
  let position = axisPosition(coordinate, axis);
  if (position == 0) {
    return (2.0 * sampleField(coordinate) - 5.0 * sampleField(coordinate + axis) +
      4.0 * sampleField(coordinate + axis * 2) - sampleField(coordinate + axis * 3)) / (spacing * spacing);
  }
  if (position + 1 == extent) {
    return (2.0 * sampleField(coordinate) - 5.0 * sampleField(coordinate - axis) +
      4.0 * sampleField(coordinate - axis * 2) - sampleField(coordinate - axis * 3)) / (spacing * spacing);
  }
  return (sampleField(coordinate + axis) - 2.0 * sampleField(coordinate) + sampleField(coordinate - axis)) / (spacing * spacing);`,l=o?`let wrapped = vec3i(
    ((coordinate.x % i32(WIDTH)) + i32(WIDTH)) % i32(WIDTH),
    ((coordinate.y % i32(HEIGHT)) + i32(HEIGHT)) % i32(HEIGHT),
    ((coordinate.z % i32(DEPTH)) + i32(DEPTH)) % i32(DEPTH));`:`let wrapped = clamp(coordinate, vec3i(0), vec3i(i32(WIDTH) - 1, i32(HEIGHT) - 1, i32(DEPTH) - 1));`,u=`let derivativeX = firstDerivative(coordinate, vec3i(1, 0, 0), DX);
  let derivativeY = firstDerivative(coordinate, vec3i(0, 1, 0), DY);
  let derivativeZ = firstDerivative(coordinate, vec3i(0, 0, 1), DZ);`,d={gradient:`${u}\n  outputValues[OUTPUT_OFFSET + index] = vec4f(derivativeX, derivativeY, derivativeZ, 0.0);`,divergence:`${u}\n  outputValues[OUTPUT_OFFSET + index] = derivativeX.x + derivativeY.y + derivativeZ.z;`,curl:`${u}\n  outputValues[OUTPUT_OFFSET + index] = vec4f(derivativeY.z - derivativeZ.y, derivativeZ.x - derivativeX.z, derivativeX.y - derivativeY.x, 0.0);`,laplacian:`outputValues[OUTPUT_OFFSET + index] = secondDerivative(coordinate, vec3i(1, 0, 0), DX) + secondDerivative(coordinate, vec3i(0, 1, 0), DY) + secondDerivative(coordinate, vec3i(0, 0, 1), DZ);`}[n.operator];return`const WIDTH: u32 = ${n.width}u;
const HEIGHT: u32 = ${n.height}u;
const DEPTH: u32 = ${n.depth}u;
const ELEMENT_COUNT: u32 = ${e.length??n.elementCount}u;
const OUTPUT_ROW_OFFSET: u32 = ${e.outputOffset??0}u;
const DX: f32 = ${n.spacing[0]};
const DY: f32 = ${n.spacing[1]};
const DZ: f32 = ${n.spacing[2]};
const INPUT_OFFSET: u32 = ${P(e.input,n.inputComponentCount)}u;
const OUTPUT_OFFSET: u32 = ${P(e.output,n.outputComponentCount)}u;
@group(0) @binding(0) var<storage, read> inputValues: array<${i}>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<${a}>;

fn axisExtent(axis: vec3i) -> i32 {
  if (axis.x != 0) {
    return i32(WIDTH);
  }
  if (axis.y != 0) {
    return i32(HEIGHT);
  }
  return i32(DEPTH);
}
fn axisPosition(coordinate: vec3i, axis: vec3i) -> i32 {
  if (axis.x != 0) {
    return coordinate.x;
  }
  if (axis.y != 0) {
    return coordinate.y;
  }
  return coordinate.z;
}
${r?`var<private> sampleOrigin: vec3i;
var<private> sampleRow: u32;`:``}

fn sampleField(coordinate: vec3i) -> ${i} {
  ${r?ue(3,r):`${l}
  return inputValues[INPUT_OFFSET + (u32(wrapped.z) * HEIGHT + u32(wrapped.y)) * WIDTH + u32(wrapped.x)];`}
}
fn firstDerivative(coordinate: vec3i, axis: vec3i, spacing: f32) -> ${i} {
  ${s}
}
fn secondDerivative(coordinate: vec3i, axis: vec3i, spacing: f32) -> ${i} {
  ${c}
}
@compute @workgroup_size(256) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${f(t,256)}
  if (index >= ELEMENT_COUNT) {
    return;
  }
  let row = OUTPUT_ROW_OFFSET + index;
  let coordinate = vec3i(i32(row % WIDTH), i32((row / WIDTH) % HEIGHT), i32(row / (WIDTH * HEIGHT)));
  ${r?`sampleOrigin = coordinate;
  sampleRow = index;`:``}
  ${d}
}`}var z=`gpu-volume-gradient`,B=2**23,pe=2**-126,me=(2-2**-23)*2**127;function V([e,t,n],[r,i,a]){return[Math.ceil(e/r),Math.ceil(t/i),Math.ceil(n/a)]}function H(e,t,n){_(e,(Array.isArray(n)||ArrayBuffer.isView(n))&&n.length===3,`${t} must contain exactly three axis spacings`);let r=[n[0],n[1],n[2]];for(let[n,i]of r.entries())u(e,`${t}[${n}]`,i,pe,me);return new Float32Array(r)}function he(e){return H(z,`spacing`,e)}var U=2,ge=64;function _e(n,{id:r,dimensions:i,values:a,validity:o,output:s}){let[c,l,u]=i,[d,f,p]=s.brickSize,[m,h,g]=V(i,s.brickSize),_=Math.min(c,d)*Math.min(l,f)*Math.min(u,p),v=Math.min(ge,Math.max(U,2**Math.ceil(Math.log2(_)))),y=m*h*g,b=o?` && sourceValidity[sourceValidityOffset + sourceRow] != 0u`:``;return t(n,{id:`${r}-brick-bounds`,operation:`GPUVolumeGradient`,variant:`brick-bounds`,invocationCount:y*v,workgroupSize:v,guardIndex:!1,bindings:[{name:`field`,view:a,type:`u32`,access:`read`},...o?[e(`sourceValidity`,o)]:[],{name:`minimum`,view:s.minimum,type:`u32`,access:`read_write`},{name:`maximum`,view:s.maximum,type:`u32`,access:`read_write`},e(`brickValidity`,s.validity,`read_write`)],constants:{WIDTH:c,HEIGHT:l,DEPTH:u,BRICK_WIDTH:d,BRICK_HEIGHT:f,BRICK_DEPTH:p,BRICK_COLUMNS:m,BRICK_ROWS:h,BRICK_COUNT:y},declarations:`
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;
override BRICK_WIDTH: u32;
override BRICK_HEIGHT: u32;
override BRICK_DEPTH: u32;
override BRICK_COLUMNS: u32;
override BRICK_ROWS: u32;
override BRICK_COUNT: u32;

const BRICK_WORKGROUP_SIZE: u32 = ${v}u;
const MISSING_MINIMUM_KEY: u32 = 0xffffffffu;
const MISSING_MAXIMUM_KEY: u32 = 0u;
const MISSING_VALUE_BITS: u32 = 0x7fc00000u;
var<workgroup> boundsByLane: array<vec2u, ${v}>;

${j}${re}
// Reverse the key mapping in integer storage words to preserve subnormals and signed zeros.
fn decodeBrickExtremumBits(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}`,body:`
  // Extra workgroups in a rectangular dispatch return together before the barriers.
  let brickRow = workgroupIndex;
  if (brickRow >= BRICK_COUNT) { return; }
  let brickCoordinate = vec3u(
    brickRow % BRICK_COLUMNS,
    (brickRow / BRICK_COLUMNS) % BRICK_ROWS,
    brickRow / (BRICK_COLUMNS * BRICK_ROWS)
  );
  let brickSize = vec3u(BRICK_WIDTH, BRICK_HEIGHT, BRICK_DEPTH);
  let brickOrigin = brickCoordinate * brickSize;
  let clippedSize = min(brickSize, vec3u(WIDTH, HEIGHT, DEPTH) - brickOrigin);
  let brickSampleCount = clippedSize.x * clippedSize.y * clippedSize.z;
  var minimumKey = MISSING_MINIMUM_KEY;
  var maximumKey = MISSING_MAXIMUM_KEY;
  for (var localRow = localInvocationIndex; localRow < brickSampleCount;
      localRow += BRICK_WORKGROUP_SIZE) {
    let coordinate = brickOrigin + vec3u(
      localRow % clippedSize.x,
      (localRow / clippedSize.x) % clippedSize.y,
      localRow / (clippedSize.x * clippedSize.y)
    );
    let sourceRow = coordinate.x + WIDTH * (coordinate.y + HEIGHT * coordinate.z);
    let valueBits = field[fieldOffset + sourceRow];
    if (isFiniteValueBits(valueBits)${b}) {
      let key = getOrderedKeyFromBits(valueBits);
      minimumKey = min(minimumKey, key);
      maximumKey = max(maximumKey, key);
    }
  }
  boundsByLane[localInvocationIndex] = vec2u(minimumKey, maximumKey);
  workgroupBarrier();
  for (var stride = BRICK_WORKGROUP_SIZE / 2u; stride > 0u; stride /= 2u) {
    if (localInvocationIndex < stride) {
      let lowerLane = boundsByLane[localInvocationIndex];
      let upperLane = boundsByLane[localInvocationIndex + stride];
      boundsByLane[localInvocationIndex] = vec2u(
        min(lowerLane.x, upperLane.x), max(lowerLane.y, upperLane.y)
      );
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let bounds = boundsByLane[0];
    var minimumBits = MISSING_VALUE_BITS;
    var maximumBits = MISSING_VALUE_BITS;
    let hasValues = bounds.x != MISSING_MINIMUM_KEY;
    if (hasValues) {
      minimumBits = decodeBrickExtremumBits(bounds.x);
      maximumBits = decodeBrickExtremumBits(bounds.y);
    }
    minimum[minimumOffset + brickRow] = minimumBits;
    maximum[maximumOffset + brickRow] = maximumBits;
    brickValidity[brickValidityOffset + brickRow] = select(0u, 1u, hasValues);
  }`})}var W=`GPUVolumeGradient`,G=`
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;

fn getVolumeDimensions() -> vec3u {
  return vec3u(WIDTH, HEIGHT, DEPTH);
}

fn getVolumeCoordinate(row: u32, dimensions: vec3u) -> vec3u {
  return vec3u(row % dimensions.x, (row / dimensions.x) % dimensions.y,
    row / (dimensions.x * dimensions.y));
}

fn getVolumeRow(coordinate: vec3u, dimensions: vec3u) -> u32 {
  return coordinate.x + dimensions.x * (coordinate.y + dimensions.y * coordinate.z);
}
`,K=`
override DIFFERENCE_WIDTH: u32;
override DIFFERENCE_HEIGHT: u32;
override DIFFERENCE_DEPTH: u32;

fn getDifferenceDimensions() -> vec3u {
  return vec3u(DIFFERENCE_WIDTH, DIFFERENCE_HEIGHT, DIFFERENCE_DEPTH);
}
`,ve=`
override PERIODIC: u32;

fn isValidSpacing(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  return bits >= 0x00800000u && bits < 0x7f800000u;
}

fn getAxisGradient(row: u32, position: u32, extent: u32, stride: u32,
  centerValue: f32, axisSpacing: f32, unitDifference: f32) -> f32 {
  if (extent == 1u) { return 0.0; }
  let lineStart = row - position * stride;
  var firstPosition: u32;
  var secondPosition: u32;
  // Edge stencils address the nearer and farther inward samples. The coefficient on their
  // difference is signed according to the increasing coordinate direction.
  var direction = 0.0;
  if (PERIODIC != 0u) {
    firstPosition = (position + extent - 1u) % extent;
    secondPosition = (position + 1u) % extent;
  } else if (extent == 2u) {
    firstPosition = 0u;
    secondPosition = 1u;
  } else if (position == 0u) {
    firstPosition = 1u;
    secondPosition = 2u;
    direction = 1.0;
  } else if (position + 1u == extent) {
    firstPosition = position - 1u;
    secondPosition = position - 2u;
    direction = -1.0;
  } else {
    firstPosition = position - 1u;
    secondPosition = position + 1u;
  }

  let firstRow = lineStart + firstPosition * stride;
  let secondRow = lineStart + secondPosition * stride;
  let firstValue = field[fieldOffset + firstRow];
  let secondValue = field[fieldOffset + secondRow];
  if (!isUsableVolumeValue(firstRow, firstValue) || !isUsableVolumeValue(secondRow, secondValue)) {
    return getNaN();
  }
  if (direction != 0.0) {
    // Center each sample before weighting so a constant field has zero derivative at the edge.
    let inwardDifference = 2.0 * (firstValue - centerValue) - 0.5 * (secondValue - centerValue);
    return (direction * inwardDifference) / axisSpacing;
  }
  if (extent >= 4u) {
    if (!isFiniteValue(unitDifference)) { return getNaN(); }
    return unitDifference / axisSpacing;
  }
  if (firstPosition == secondPosition) { return 0.0; }
  if (PERIODIC == 0u && extent == 2u) { return (secondValue - firstValue) / axisSpacing; }
  return (0.5 * (secondValue - firstValue)) / axisSpacing;
}
`;function q([e,t,n],r){return{width:e,height:t,depth:n,operator:`gradient`,boundary:r,spacing:[1,1,1]}}function ye(r,i){let{id:a,dimensions:o,differenceDimensions:s,sampleCount:c,boundary:l,spacing:u,values:d,validity:f,output:p}=i,{nodes:m,parameters:h}=n(`${a}-spacing`,e=>A(r,e,u)),[g,_,v]=o,b={WIDTH:g,HEIGHT:_,DEPTH:v},x,S={};if(s){let[i,o,c]=s;S={DIFFERENCE_WIDTH:i,DIFFERENCE_HEIGHT:o,DIFFERENCE_DEPTH:c};let u=i*o*c,f=n(`${a}-field`,e=>y(r,e,`float32`,u));x=n(`${a}-unit-gradient`,e=>y(r,e,`float32x4`,u)),m.push(t(r,{id:`${a}-prepare`,operation:W,invocationCount:u,bindings:[e(`field`,d),e(`differenceField`,f,`read_write`)],constants:{...b,...S},declarations:`${M}${G}${K}`,body:`
  let coordinate = getVolumeCoordinate(index, getDifferenceDimensions());
  var value = 0.0;
  if (all(coordinate < getVolumeDimensions())) {
    let sourceRow = getVolumeRow(coordinate, getVolumeDimensions());
    let sourceValue = field[fieldOffset + sourceRow];
    if (isFiniteValue(sourceValue)) { value = sourceValue; }
  }
  differenceField[differenceFieldOffset + index] = value;`}),...new de({...q(s,l),id:`${a}-differences`,input:f,output:x}).getCommandNodes(r))}let C=x?`
    let word = unitGradientOffset + 4u * getVolumeRow(coordinate, getDifferenceDimensions());
    let unitDifference = vec3f(unitGradient[word], unitGradient[word + 1u], unitGradient[word + 2u]);`:`let unitDifference = vec3f(0.0);`,w=t(r,{id:`${a}-publish`,operation:W,invocationCount:c,bindings:[e(`field`,d),...f?[e(`sourceValidity`,f)]:[],e(`spacing`,h),...x?[e(`unitGradient`,x)]:[],e(`gradient`,p.gradient,`read_write`),e(`validity`,p.validity,`read_write`),e(`complete`,p.status.complete,`read_write`)],constants:{...b,...S,PERIODIC:Number(l===`periodic`)},declarations:`
${ie}${M}${G}
${x?K:``}
fn isUsableVolumeValue(row: u32, value: f32) -> bool {
  return isFiniteValue(value)${f?` && sourceValidity[sourceValidityOffset + row] != 0u`:``};
}
${ve}`,body:`
  let spacingX = spacing[spacingOffset];
  let spacingY = spacing[spacingOffset + 1u];
  let spacingZ = spacing[spacingOffset + 2u];
  let settingsValid = isValidSpacing(spacingX) && isValidSpacing(spacingY) && isValidSpacing(spacingZ);
  if (index == 0u) { complete[completeOffset] = select(0u, 1u, settingsValid); }
  var gradientValue = vec3f(getNaN());
  var rowValid = false;
  let centerValue = field[fieldOffset + index];
  if (settingsValid && isUsableVolumeValue(index, centerValue)) {
    let coordinate = getVolumeCoordinate(index, getVolumeDimensions());
    ${C}
    let derivativeX = getAxisGradient(index, coordinate.x, WIDTH, 1u,
      centerValue, spacingX, unitDifference.x);
    let derivativeY = getAxisGradient(index, coordinate.y, HEIGHT, WIDTH,
      centerValue, spacingY, unitDifference.y);
    let derivativeZ = getAxisGradient(index, coordinate.z, DEPTH, WIDTH * HEIGHT,
      centerValue, spacingZ, unitDifference.z);
    rowValid = isFiniteValue(derivativeX) && isFiniteValue(derivativeY) && isFiniteValue(derivativeZ);
    if (rowValid) { gradientValue = vec3f(derivativeX, derivativeY, derivativeZ); }
  }
  let gradientWord = gradientOffset + 3u * index;
  gradient[gradientWord] = gradientValue.x;
  gradient[gradientWord + 1u] = gradientValue.y;
  gradient[gradientWord + 2u] = gradientValue.z;
  validity[validityOffset + index] = select(0u, 1u, rowValid);`});return m.push(w),m}var be=[`one-sided`,`periodic`],xe=[`complete`],Se=class{id;spatialContext;estimatedCommandNodeCount;dimensions;differenceDimensions;sampleCount;boundary;spacing;values;validity;output;views;constructor(e){let{id:t=z,grid:n,boundary:r,values:u,validity:d,parameters:f,spatialContext:p,output:h}=w(e,[`id`,`grid`,`boundary`,`values`,`validity`,`parameters`,`spatialContext`,`output`]);this.id=t,this.spatialContext=D(t,p,{coordinateSpaces:[`planar`],metrics:[`native`]});let{frame:g}=this.spatialContext;g?.kind===`crs`&&g.crs&&ne(`${t} spatialContext.frame.crs`,{authority:g.crs}),m(t,`boundary`,r,be),this.boundary=r,_(t,n!=null,`grid must be given`);let v=w(n,[`dimensions`,`spacing`]),y=v.dimensions;_(t,(Array.isArray(y)||ArrayBuffer.isView(y))&&y.length===3,`grid.dimensions must contain exactly three axis lengths`);let[b,x,S]=[y[0],y[1],y[2]];this.dimensions=[b,x,S];for(let[e,n]of this.dimensions.entries())o(t,`grid.dimensions[${e}]`,n,1,B,`GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES`);if(this.sampleCount=b*x*S,a(t,`grid sample count`,this.sampleCount,B,`GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES`),this.dimensions.some(e=>e>=4)){this.differenceDimensions=[Math.max(b,4),Math.max(x,4),Math.max(S,4)];let[e,n,r]=this.differenceDimensions;a(t,`grid padded sample count`,e*n*r,B,`GPU_VOLUME_GRADIENT_MAXIMUM_SAMPLES`)}let C=H(t,`grid.spacing`,v.spacing);s(u,[`float32`],`${t} values`,t),i(t,`values`,u,this.sampleCount),d!==void 0&&(s(d,[`uint32`],`${t} validity`,t),i(t,`validity`,d,this.sampleCount)),f!==void 0&&(s(f,[`float32`],`${t} parameters`,t),i(t,`parameters`,f,3)),this.values=u,this.validity=d,this.spacing=f??C,_(t,h!=null,`output must be given`);let T=w(h,[`gradient`,`validity`,`status`,`brickBounds`]);s(T.gradient,[`float32x3`],`${t} output.gradient`,t),i(t,`output.gradient`,T.gradient,this.sampleCount),s(T.validity,[`uint32`],`${t} output.validity`,t),i(t,`output.validity`,T.validity,this.sampleCount),_(t,T.status!==null&&typeof T.status==`object`,`output.status must provide complete in an object`);let E=ee(t,T.status,xe);s(E.complete,[`uint32`],`${t} output.status.complete`,t),i(t,`output.status.complete`,E.complete,1);let O=T.brickBounds===void 0?void 0:Ce(t,this.dimensions,T.brickBounds);this.output={...T,status:E,brickBounds:O};let A={values:u,validity:d,parameters:f},j={"output.gradient":T.gradient,"output.validity":T.validity,"output.status.complete":E.complete,"output.brickBounds.minimum":O?.minimum,"output.brickBounds.maximum":O?.maximum,"output.brickBounds.validity":O?.validity};l(t,j,A),k(t,j),te(t,j,A),this.views={...A,...j},this.estimatedCommandNodeCount=1+(this.differenceDimensions?2:0)+ +!f+Number(!!O),c(t,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,dimensions:n,differenceDimensions:i,sampleCount:s,boundary:c,spacing:l,values:u,validity:d,output:f}=this,{device:p}=e;_(t,p.type===`webgpu`,`device must support WebGPU`);let m=p.limits.maxTextureDimension3D;for(let[e,r]of n.entries())a(t,`grid.dimensions[${e}] (maximumVolumeAxis from device maxTextureDimension3D)`,r,m);a(t,`gradient publication storage binding count`,5+Number(!!d)+Number(!!i),p.limits.maxStorageBuffersPerShaderStage,`device maxStorageBuffersPerShaderStage`),O(e,t,this.views);for(let[e,n]of Object.entries(this.views))n&&o(t,`${e} buffer byteLength`,n.buffer.byteLength,1,p.limits.maxBufferSize,`device maxBufferSize`);if(l instanceof Float32Array&&(r(p,t,`grid.spacing upload`,l.byteLength,`use a device that can bind all three spacings`),o(t,`grid.spacing upload byteLength`,l.byteLength,1,p.limits.maxBufferSize,`device maxBufferSize`)),i){let e=R(p,q(i,c));_(t,e.supported,`grid padded gradient must meet GPUFiniteDifference3D device limits (${e.reason})`)}let h=f.brickBounds?_e(e,{id:t,dimensions:n,values:u,validity:d,output:f.brickBounds}):void 0,g=ye(e,{id:t,dimensions:n,differenceDimensions:i,sampleCount:s,boundary:c,spacing:l,values:u,validity:d,output:f});return h?[...g,h]:g}};function Ce(e,t,n){_(e,typeof n==`object`&&!!n,`output.brickBounds must provide brickSize, minimum, maximum and validity in an object`);let{brickSize:r,minimum:a,maximum:c,validity:l}=w(n,[`brickSize`,`minimum`,`maximum`,`validity`]);_(e,(Array.isArray(r)||ArrayBuffer.isView(r))&&r.length===3,`output.brickBounds.brickSize must contain exactly three axis lengths`);let u=[r[0],r[1],r[2]];for(let[t,n]of u.entries())o(e,`output.brickBounds.brickSize[${t}]`,n,1,8,`GPU_VOLUME_GRADIENT_MAXIMUM_BRICK_AXIS`);let[d,f,p]=V(t,u),m=d*f*p;return s(a,[`float32`],`${e} output.brickBounds.minimum`,e),i(e,`output.brickBounds.minimum`,a,m),s(c,[`float32`],`${e} output.brickBounds.maximum`,e),i(e,`output.brickBounds.maximum`,c,m),s(l,[`uint32`],`${e} output.brickBounds.validity`,e),i(e,`output.brickBounds.validity`,l,m),{brickSize:u,minimum:a,maximum:c,validity:l}}var J={dimensions:[33,25,7],spacing:[.06,.08,.3]},[Y,X,Z]=J.dimensions,Q=Y*X,$=Q*Math.floor(Z/2),we=ae({parameters:N,rebuildOn:[`boundary`],caption:`Gradient magnitude through the middle of a synthetic quadratic volume.`,createInputs(){let e=Float32Array.from({length:Q*Z},(e,t)=>{let n=(t%Y-Math.floor(Y/2))*J.spacing[0],r=(Math.floor(t/Y)%X-Math.floor(X/2))*J.spacing[1],i=(Math.floor(t/Q)-Math.floor(Z/2))*J.spacing[2];return 2*n**2+3*n*r-.5*r**2+.5*i**2-2*n*i+.5*i});return{samples:e,scalarSlice:e.slice($,$+Q)}},build(e,{samples:n,scalarSlice:r},i){let a=e.allocate(`spacing`,`float32`,3),o=e.allocate(`gradient`,`float32x3`,n.length);e.graph.add(new Se({grid:J,values:e.upload(`samples`,`float32`,n).view,boundary:i.boundary===0?`one-sided`:`periodic`,parameters:a.view,output:{gradient:o.view,validity:e.allocate(`validity`,`uint32`,n.length).view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}}));let s=e.allocate(`slice-magnitude`,`float32`,Q);return e.graph.add({getCommandNodes:e=>[t(e,{id:`volume-gradient-slice-magnitude`,operation:`VolumeGradientDisplay`,invocationCount:Q,bindings:[{name:`gradient`,view:o.view,type:`f32`,access:`read`},{name:`magnitude`,view:s.view,type:`f32`,access:`read_write`}],body:`
let gradientWord = gradientOffset + 3u * (${$}u + index);
let derivative = vec3f(gradient[gradientWord], gradient[gradientWord + 1u], gradient[gradientWord + 2u]);
magnitude[magnitudeOffset + index] = length(derivative);`})]}),{outputs:{magnitude:s,scalarSlice:e.upload(`scalar-slice`,`float32`,r)},update(e){a.write(he([e.spacingX,e.spacingY,J.spacing[2]]))}}},interaction:oe(N,{kind:`pad`,hint:`change axis spacing`,x:`spacingX`,y:`spacingY`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.scalarSlice,columns:Y,rows:X,range:[-2,4]},{layer:`raster`,values:e.magnitude,columns:Y,rows:X,range:[0,12],smoothing:!0}]});export{we as default};