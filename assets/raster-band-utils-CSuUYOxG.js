import{R as e,rt as t}from"./dist-DkmyNt-b.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{d as r,g as i,m as a,n as o,y as s}from"./construction-snapshot-DoJVhTks.js";import{t as c}from"./gpu-raster-DyQ7IG51.js";import{i as l}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{c as u,f as d,h as f,i as p,n as m,o as h,r as g,s as _,u as v}from"./raster-utils-D69jkzq-.js";import{D as y,i as b,x}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as S}from"./wgsl-common-BKrfDSni.js";import{t as C}from"./raster-view-validation-CV1Y_wvR.js";import{s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";var T=class{id;input;output;outputValidity;applyCalibration;width;height;constructor(e){if(this.id=e.id??`gpu-raster-texture-to-buffer`,this.input=e.input,this.output=e.output,this.outputValidity=e.outputValidity,this.applyCalibration=e.applyCalibration??!1,this.input.storage.kind!==`texture`)throw Error(`${this.id} requires a texture-backed input band`);this.width=this.input.storage.view.width,this.height=this.input.storage.view.height;let t=this.width*this.height,n=v(this.input,this,this.id),r=this.applyCalibration?`float32`:this.input.format;if(d(this.output,r,t,`${this.id} output`),f(this.outputValidity,t,`${this.id} output validity`),this.output.buffer.graph!==n||this.outputValidity.buffer.graph!==n)throw Error(`${this.id} resources must belong to the same graph`);if(this.output.buffer===this.outputValidity.buffer||this.input.validity?.buffer===this.output.buffer||this.input.validity?.buffer===this.outputValidity.buffer)throw Error(`${this.id} source validity and outputs must use separate buffers`);this.applyCalibration&&(p(this.input.scale??1),p(this.input.offset??0))}addToGraph(e){if(this.input.storage.view.texture.graph!==e||this.output.buffer.graph!==e||this.outputValidity.buffer.graph!==e||this.input.validity&&this.input.validity.buffer.graph!==e)throw Error(`${this.id} resources must belong to the target graph`);m(e.device,this.output,`${this.id} output`),m(e.device,this.outputValidity,`${this.id} output validity`),this.input.validity&&m(e.device,this.input.validity,`${this.id} input validity`);let[t,n]=g(e.device,this.width,this.height,this.id),r=[{texture:this.input.storage.view,usage:`sampled`},{buffer:this.output,usage:`storage-write`},{buffer:this.outputValidity,usage:`storage-write`}];this.input.validity&&r.push({buffer:this.input.validity,usage:`storage-read`}),e.addComputePass({id:this.id,resources:r,compile:({device:e})=>{let r=[{name:`sourceTexture`,type:`texture`,group:0,location:0,sampleType:u(this.input.format)},{name:`outputValues`,type:`storage`,group:0,location:1},{name:`outputValidity`,type:`storage`,group:0,location:2}];this.input.validity&&r.push({name:`sourceValidity`,type:`read-only-storage`,group:0,location:3});let i=new l(e,{id:this.id,source:this.getShaderSource(),shaderLayout:{bindings:r}});return{encode:({computePass:e,getBuffer:r,getTextureView:o})=>{let s={sourceTexture:o(this.input.storage.view),outputValues:a(this.output,r),outputValidity:a(this.outputValidity,r)};this.input.validity&&(s.sourceValidity=a(this.input.validity,r));let c=s;i.dispatch(e,{bindings:c,x:t,y:n})},destroy:()=>i.destroy()}}})}getShaderSource(){let e=_(this.input.format),t=_(this.output.format),n=[`x`,`y`,`z`,`w`][this.input.storage.channel??0],r=this.input.validity,a=r?`@group(0) @binding(3) var<storage, read> sourceValidity: array<u32>;\nconst SOURCE_VALIDITY_OFFSET: u32 = ${i(r)}u;`:``,o=[];r&&o.push(`sourceValidity[SOURCE_VALIDITY_OFFSET + pixelIndex] != 0u`),this.input.format===`float32`&&o.push(`rawSample == rawSample && abs(rawSample) <= 3.402823466e+38`),this.input.noDataValue!==void 0&&!Number.isNaN(this.input.noDataValue)&&o.push(`rawSample != ${h(this.input.noDataValue,this.input.format)}`);let s=this.applyCalibration?`f32(rawSample) * ${p(this.input.scale??1)} + ${p(this.input.offset??0)}`:`rawSample`;this.applyCalibration&&o.push(`outputSample == outputSample && abs(outputSample) <= 3.402823466e+38`);let c=o.join(` && `)||`true`,l=this.applyCalibration?`let outputSample = ${s};`:``,u=this.output.format===`float32`?`bitcast<f32>(0x7fc00000u | (pixelIndex & 0u))`:this.output.format===`uint32`?`0u`:`0i`;return`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const OUTPUT_OFFSET: u32 = ${i(this.output)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${i(this.outputValidity)}u;
@group(0) @binding(0) var sourceTexture: texture_2d<${e}>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<${t}>;
@group(0) @binding(2) var<storage, read_write> outputValidity: array<u32>;
${a}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let rawSample = textureLoad(sourceTexture, vec2<i32>(globalId.xy), 0).${n};
  ${l}
  let validSample = ${c};
  outputValidity[OUTPUT_VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, validSample);
  if (validSample) {
    outputValues[OUTPUT_OFFSET + pixelIndex] = ${this.applyCalibration?`outputSample`:`rawSample`};
  } else {
    outputValues[OUTPUT_OFFSET + pixelIndex] = ${u};
  }
}`}},E=8,D=class{id;width;height;input;output;outputValidity;radius;horizontalRadius;verticalRadius;requiredHalo;kernel;borderMode;borderValue;noDataPolicy;normalize;kernelSum;constructor(e){if(this.id=e.id??`gpu-raster-neighborhood`,this.width=e.width,this.height=e.height,this.input=e.input,this.output=e.output,this.outputValidity=e.outputValidity,this.radius=e.radius,this.borderMode=e.borderMode??`clamp`,this.borderValue=e.borderValue??0,this.noDataPolicy=e.noDataPolicy??`propagate`,this.normalize=e.normalize??!1,!Number.isSafeInteger(this.width)||this.width<=0||!Number.isSafeInteger(this.height)||this.height<=0)throw Error(`${this.id} dimensions must be positive integers`);let t=this.width*this.height;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`${this.id} pixel count must fit in uint32`);let n=typeof this.radius==`number`?[this.radius,this.radius]:this.radius;if(!Array.isArray(n)||n.length!==2||!n.every(e=>Number.isSafeInteger(e)&&e>=0&&e<=E))throw Error(`${this.id} neighborhood radii must be integers from zero through eight`);this.horizontalRadius=n[0],this.verticalRadius=n[1],this.requiredHalo=Math.max(this.horizontalRadius,this.verticalRadius);let r=(this.horizontalRadius*2+1)*(this.verticalRadius*2+1);if(!Array.isArray(e.kernel)||e.kernel.length!==r)throw Error(`${this.id} kernel must contain exactly one coefficient per neighborhood`);for(let t of e.kernel){if(!Number.isFinite(t))throw Error(`${this.id} kernel coefficients must be finite`);p(t)}if(this.kernel=Object.freeze(e.kernel.map(e=>Math.fround(e))),this.kernelSum=this.kernel.reduce((e,t)=>e+t,0),p(this.kernelSum),![`clamp`,`reflect`,`constant`,`nodata`].includes(this.borderMode))throw Error(`${this.id} border mode must be clamp, reflect, constant, or nodata`);if(!Number.isFinite(this.borderValue))throw Error(`${this.id} constant border value must be finite`);if(p(this.borderValue),![`propagate`,`ignore-renormalize`].includes(this.noDataPolicy))throw Error(`${this.id} nodata policy must be propagate or ignore-renormalize`);if(typeof this.normalize!=`boolean`)throw Error(`${this.id} normalize must be a boolean`);if(this.noDataPolicy===`ignore-renormalize`&&this.kernel.some(e=>e<0))throw Error(`${this.id} ignore-renormalize requires nonnegative kernel coefficients`);if((this.normalize||this.noDataPolicy===`ignore-renormalize`)&&this.kernelSum===0)throw Error(`${this.id} normalized kernels must have a nonzero coefficient sum`);if(this.input.storage.kind!==`buffer`)throw Error(`${this.id} requires a buffer-backed input band`);let i=v(this.input,this,`${this.id} input`);if(d(this.output,`float32`,t,`${this.id} output`),f(this.outputValidity,t,`${this.id} output validity`),this.output.buffer.graph!==i||this.outputValidity.buffer.graph!==i)throw Error(`${this.id} resources must belong to the same graph`);let a=[this.input.storage.values.buffer,...this.input.validity?[this.input.validity.buffer]:[]];if(this.output.buffer===this.outputValidity.buffer||a.includes(this.output.buffer)||a.includes(this.outputValidity.buffer))throw Error(`${this.id} neighborhood inputs and outputs must use separate buffers`);p(this.input.scale??1),p(this.input.offset??0)}addToGraph(e){let t=[this.input.storage.values,this.output,this.outputValidity,...this.input.validity?[this.input.validity]:[]];for(let n of t){if(n.buffer.graph!==e)throw Error(`${this.id} resources must belong to the target graph`);m(e.device,n,`${this.id} ${n.buffer.id}`)}let n=g(e.device,this.width,this.height,this.id);if((8+this.horizontalRadius*2)*(8+this.verticalRadius*2)*Float32Array.BYTES_PER_ELEMENT*2>e.device.limits.maxComputeWorkgroupStorageSize)throw Error(`${this.id} neighborhood exceeds the device workgroup storage limit`);if(t.length>e.device.limits.maxStorageBuffersPerShaderStage)throw Error(`${this.id} neighborhood exceeds the device storage binding count`);let r=[{buffer:this.input.storage.values,usage:`storage-read`},{buffer:this.output,usage:`storage-write`},{buffer:this.outputValidity,usage:`storage-write`}];this.input.validity&&r.push({buffer:this.input.validity,usage:`storage-read`}),e.addComputePass({id:this.id,resources:r,compile:({device:e})=>{let t=[{name:`sourceValues`,type:`read-only-storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1},{name:`outputValidity`,type:`storage`,group:0,location:2}];this.input.validity&&t.push({name:`sourceValidity`,type:`read-only-storage`,group:0,location:3});let r=new l(e,{id:this.id,source:this.getShaderSource(),shaderLayout:{bindings:t}});return{encode:({computePass:e,getBuffer:t})=>{let i={sourceValues:a(this.input.storage.values,t),outputValues:a(this.output,t),outputValidity:a(this.outputValidity,t)};this.input.validity&&(i.sourceValidity=a(this.input.validity,t));let o=i;r.dispatch(e,{bindings:o,x:n[0],y:n[1]})},destroy:()=>r.destroy()}}})}getShaderSource(){let e=8+this.horizontalRadius*2,t=e*(8+this.verticalRadius*2),n=this.input.validity?`@group(0) @binding(3) var<storage, read> sourceValidity: array<u32>;\nconst SOURCE_VALIDITY_OFFSET: u32 = ${i(this.input.validity)}u;`:``,r=[`isFiniteValue(sample)`];this.input.format===`float32`&&r.push(`isFiniteValue(rawSample)`),this.input.validity&&r.push(`sourceValidity[SOURCE_VALIDITY_OFFSET + sourceIndex] != 0u`),this.input.noDataValue!==void 0&&!Number.isNaN(this.input.noDataValue)&&r.push(`rawSample != ${h(this.input.noDataValue,this.input.format)}`);let a=this.kernel.map(p).join(`, `),o=O(this.borderMode,this.borderValue),s=this.noDataPolicy===`propagate`?`neighborhoodIsValid = false;`:``,c=this.normalize?`weightedSum / participatingWeight`:this.noDataPolicy===`ignore-renormalize`?`weightedSum * ${p(this.kernelSum)} / participatingWeight`:`weightedSum`;return`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const RADIUS_X: i32 = ${this.horizontalRadius}i;
const RADIUS_Y: i32 = ${this.verticalRadius}i;
const TILE_WIDTH: u32 = ${e}u;
const TILE_PIXEL_COUNT: u32 = ${t}u;
const SOURCE_OFFSET: u32 = ${i(this.input.storage.values)}u;
const OUTPUT_OFFSET: u32 = ${i(this.output)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${i(this.outputValidity)}u;
const KERNEL: array<f32, ${this.kernel.length}> = array<f32, ${this.kernel.length}>(${a});
@group(0) @binding(0) var<storage, read> sourceValues: array<${_(this.input.format)}>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputValidity: array<u32>;
${n}
var<workgroup> neighborhoodValues: array<f32, ${t}>;
var<workgroup> neighborhoodValidity: array<u32, ${t}>;

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

fn reflectCoordinate(value: i32, length: i32) -> i32 {
  if (length <= 1i) { return 0i; }
  let period = (length - 1i) * 2i;
  let reflected = ((value % period) + period) % period;
  return select(reflected, period - reflected, reflected >= length);
}

@compute @workgroup_size(8, 8)
fn main(
  @builtin(global_invocation_id) globalId: vec3<u32>,
  @builtin(local_invocation_id) localId: vec3<u32>,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let localIndex = localId.y * 8u + localId.x;
  let workgroupOrigin = vec2<i32>(
    i32(workgroupId.x * 8u),
    i32(workgroupId.y * 8u)
  );

  for (
    var tileIndex = localIndex;
    tileIndex < TILE_PIXEL_COUNT;
    tileIndex += 64u
  ) {
    var sourceColumn = workgroupOrigin.x + i32(tileIndex % TILE_WIDTH) - RADIUS_X;
    var sourceRow = workgroupOrigin.y + i32(tileIndex / TILE_WIDTH) - RADIUS_Y;
    var sample = ${p(this.borderValue)};
    var validSample = false;
    var sampleSource = true;
    if (
      sourceColumn < 0i || sourceColumn >= i32(WIDTH) ||
      sourceRow < 0i || sourceRow >= i32(HEIGHT)
    ) {
      ${o}
    }
    if (sampleSource) {
      let sourceIndex = u32(sourceRow) * WIDTH + u32(sourceColumn);
      let rawSample = sourceValues[SOURCE_OFFSET + sourceIndex];
      sample = f32(rawSample) * ${p(this.input.scale??1)} + ${p(this.input.offset??0)};
      validSample = ${r.join(` && `)};
    }
    neighborhoodValues[tileIndex] = sample;
    neighborhoodValidity[tileIndex] = select(0u, 1u, validSample);
  }
  workgroupBarrier();

  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let centerIndex = (localId.y + u32(RADIUS_Y)) * TILE_WIDTH + localId.x + u32(RADIUS_X);
  var neighborhoodIsValid = neighborhoodValidity[centerIndex] != 0u;
  var weightedSum = 0.0;
  var participatingWeight = 0.0;
  for (var kernelRow = 0u; kernelRow < ${this.verticalRadius*2+1}u; kernelRow++) {
    for (var kernelColumn = 0u; kernelColumn < ${this.horizontalRadius*2+1}u; kernelColumn++) {
      let kernelIndex = kernelRow * ${this.horizontalRadius*2+1}u + kernelColumn;
      let coefficient = KERNEL[kernelIndex];
      if (coefficient != 0.0) {
        let tileIndex = (localId.y + kernelRow) * TILE_WIDTH + localId.x + kernelColumn;
        if (neighborhoodValidity[tileIndex] != 0u) {
          weightedSum += neighborhoodValues[tileIndex] * coefficient;
          participatingWeight += coefficient;
        } else {
          ${s}
        }
      }
    }
  }
  ${this.normalize||this.noDataPolicy===`ignore-renormalize`?`neighborhoodIsValid = neighborhoodIsValid && participatingWeight != 0.0;`:``}
  let result = ${c};
  neighborhoodIsValid = neighborhoodIsValid && isFiniteValue(result);
  let invalidValue = bitcast<f32>(0x7fc00000u | (pixelIndex & 0u));
  outputValues[OUTPUT_OFFSET + pixelIndex] = select(invalidValue, result, neighborhoodIsValid);
  outputValidity[OUTPUT_VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, neighborhoodIsValid);
}`}};function O(e,t){switch(e){case`clamp`:return`sourceColumn = clamp(sourceColumn, 0i, i32(WIDTH) - 1i);
      sourceRow = clamp(sourceRow, 0i, i32(HEIGHT) - 1i);`;case`reflect`:return`sourceColumn = reflectCoordinate(sourceColumn, i32(WIDTH));
      sourceRow = reflectCoordinate(sourceRow, i32(HEIGHT));`;case`constant`:return`sample = ${p(t)};\n      validSample = true;\n      sampleSource = false;`;case`nodata`:return`sampleSource = false;`}}function k(e,t,r){n(e,t.format===`uint32`||t.format===`sint32`,`input.format must be uint32 or sint32 for output.labels (got ${t.format})`),n(e,(t.scale??1)===1&&(t.offset??0)===0,`input scale/offset must be identity (1/0) for output.labels (got ${t.scale??1}/${t.offset??0})`),t.noDataValue!==void 0&&n(e,Number.isInteger(t.noDataValue)&&t.noDataValue>=(t.format===`uint32`?0:-2147483648)&&t.noDataValue<=(t.format===`uint32`?4294967295:2147483647),`input.noDataValue must be an exact ${t.format} label (got ${t.noDataValue})`),new c({id:`${e} input`,metadata:r,bands:[t]})}function A(e,t,n,r,i){let a=n.format===`uint32`?`uint32`:`sint32`,o=a===`uint32`?`u32`:`i32`,s=r.width*r.height,c=n.noDataValue===-2147483648&&a===`sint32`?`bitcast<i32>(0x80000000u)`:`${n.noDataValue}${a===`uint32`?`u`:`i`}`,l=q(e,`${t}-label-values`,a,s,i),u=q(e,`${t}-label-validity`,`uint32`,s,i),d=n.storage.kind===`texture`?b(e,()=>new T({id:`${t}-labels`,input:n,output:l,outputValidity:u,applyCalibration:!1}).addToGraph(e)):[w(e,{id:`${t}-labels`,operation:`GPURasterReprojection`,invocationCount:s,bindings:[{name:`source`,view:n.storage.values,type:o,access:`read`},...n.validity?[{name:`sourceValidity`,view:n.validity,type:`u32`,access:`read`}]:[],{name:`values`,view:l,type:o,access:`read_write`},{name:`validity`,view:u,type:`u32`,access:`read_write`}],body:`let value=source[sourceOffset+index];values[valuesOffset+index]=value;
validity[validityOffset+index]=u32(${n.validity?`sourceValidity[sourceValidityOffset+index]!=0u`:`true`}${n.noDataValue===void 0?``:`&&value!=${c}`});`})];return{band:{id:t,format:a,storage:{kind:`buffer`,values:l},validity:u},nodes:d}}var j=S;function M(e,t,r,i){n(e,i.includes(r),`${t} must be ${i.join(`, `)} (got ${r})`)}function N(e,t){if(e===t)return!0;if(e===null||t===null||typeof e!=`object`||typeof t!=`object`)return!1;if(Array.isArray(e)||Array.isArray(t))return Array.isArray(e)&&Array.isArray(t)&&e.length===t.length&&e.every((e,n)=>N(e,t[n]));let n=e,r=t,i=Object.keys(n);return i.length===Object.keys(r).length&&i.every(e=>Object.hasOwn(r,e)&&N(n[e],r[e]))}function P(e,t,r,i){let a=t.coordinateReferenceSystem,o=r.coordinateReferenceSystem;n(e,i||a===void 0&&o===void 0||a!==void 0&&o!==void 0&&a.authority===o.authority&&a.wellKnownText===o.wellKnownText&&N(a.projectionJson,o.projectionJson),`sourceGrid and destinationGrid must share a coordinate reference system unless inverseProjection is given`)}function F(e,t,r,i){if(P(e,t,r,i!==void 0),n(e,!i||i.inputFormat===`float32x2`,`inverseProjection.inputFormat must be 'float32x2' (got ${i?.inputFormat})`),!i)return;i.precision===`double-single`&&(x(e,`sourceGrid.affine[2]`,t.affine[2]),x(e,`sourceGrid.affine[5]`,t.affine[5]));let a=i.getShader({namespace:`raster`}),o=`@group(0) @binding(auto) var<storage, read> ${a.bindingName}: array<u32>;`;return n(e,a.source.includes(o),`inverseProjection.getShader() must declare its uint32 parameter storage binding`),{...a,source:a.source.replace(o,``)}}function I(e,t,n){if((n??`uniform`)!==`uniform`&&(t.affine[1]!==0||t.affine[3]!==0))throw Error(`${e} ${n} cell sizes need an axis-aligned grid`)}var L=1e-6;function R(e,t){let[r,i,,a,o]=t.affine,s=Math.hypot(r,a),c=Math.hypot(i,o),l=Math.fround(s),u=Math.fround(c);n(e,l>0&&Number.isFinite(l)&&u>0&&Number.isFinite(u),`grid.affine pixel-axis lengths must be positive and finite after float32 conversion`);let d=r/s*(i/c)+a/s*(o/c);if(!(Math.abs(d)<=1e-6))throw Error(`${e} grid.affine must have orthogonal pixel axes (normalized axis dot product within ${L} of zero): a sheared grid has two different diagonal step lengths; resample it to a rotated or axis-aligned grid`)}function z(e,t,n,r=`parameters`){if(s(t,[`float32`],`${e} ${r}`),t.length<n)throw Error(`${e} ${r} must contain at least ${n} values`)}function B(e,t,n){if(t.length<n)throw Error(`${e} target must hold ${n} values`)}function V(e,t,n){C(e,n.filter(e=>e!==void 0),t.filter(e=>e!==void 0))}function H(e){return[...e.storage.kind===`buffer`?[e.storage.values]:[],...e.validity?[e.validity]:[]]}function U(t,r,i){r.storage.kind===`texture`&&(n(t,(r.storage.view.texture.usage&e.SAMPLE)!==0,`input.storage.view.texture.usage must include Texture.SAMPLE`),r.scale!==void 0&&x(t,`input.scale`,r.scale),r.offset!==void 0&&x(t,`input.offset`,r.offset),new c({id:`${t} input`,metadata:i,bands:[r]}))}function W(e){let t=o(e,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`,`verticalDatum`]),n=t.storage,r=n.kind,i=Object.freeze(r===`buffer`?{kind:r,...o(n,[`values`])}:{kind:r,...o(n,[`view`,`channel`])});return{...t,storage:i}}function G(e,t,n,r){y(e,t,H(n));let i=[...r,n.storage.kind===`texture`?n.storage.view:void 0];for(let n of i)if(n&&n.texture.graph!==t)throw Error(`${e} views must belong to the target graph`)}function K(e,t,n,r,i){if(n&&(!r.includes(n.format)||n.width!==i.width||n.height!==i.height))throw Error(`${e} ${t} must be ${r.join(` or `)} with the grid extent`)}function q(e,n,i,a,o){if(!o)return r(e,n,i,a);let s=o.get(n);return s||(s=e.createTransientBuffer({id:n,byteLength:Math.max(a,1)*Uint32Array.BYTES_PER_ELEMENT,usage:t.STORAGE}),o.set(n,s)),e.createDataView(s,{format:i,length:a})}function J(e,t,n,r,i,a){let{width:o,height:s}=r;if(n.storage.kind===`buffer`&&!i||n.storage.kind===`buffer`&&i===`reuse-canonical`&&n.format===`float32`&&n.validity&&n.scale===void 0&&n.offset===void 0&&n.noDataValue===void 0)return{band:n,nodes:[]};let c=o*s,l=q(e,`${t}-elevation-values`,`float32`,c,a),u=q(e,`${t}-elevation-validity`,`uint32`,c,a),d=n.storage.kind===`texture`?b(e,()=>new T({id:`${t}-elevation`,input:n,output:l,outputValidity:u,applyCalibration:!0}).addToGraph(e)):b(e,()=>new D({id:`${t}-elevation`,width:o,height:s,input:n,output:l,outputValidity:u,radius:0,kernel:[1],borderMode:`clamp`,noDataPolicy:`propagate`,normalize:!1}).addToGraph(e));return{band:{id:`${t}-elevation`,format:`float32`,storage:{kind:`buffer`,values:l},validity:u},nodes:d}}function Y(e,t){if(!t)return[0,0];if(!(Number.isFinite(t[0])&&Number.isFinite(t[1])))throw Error(`${e} localOrigin must be finite`);return t}function X(e,t,n){if(!e.id)throw Error(`${n} band requires an identifier`);if(![`float32`,`uint32`,`sint32`].includes(e.format))throw Error(`${n} format must be float32, uint32 or sint32`);if(e.scale!==void 0&&!Number.isFinite(e.scale)||e.offset!==void 0&&!Number.isFinite(e.offset))throw Error(`${n} scale and offset must be finite`);if(e.storage.kind===`buffer`){if(e.storage.values.length<t.width*t.height)throw Error(`${n} values must cover the raster grid`)}else if(e.storage.kind===`texture`){let{view:r}=e.storage;if(r.width!==t.width||r.height!==t.height)throw Error(`${n} texture extent must match the raster grid`)}else throw Error(`${n} storage must be a buffer or texture`)}export{T as S,K as _,A as a,U as b,W as c,G as d,V as f,M as g,k as h,J as i,B as l,R as m,j as n,F as o,I as p,H as r,Y as s,L as t,X as u,z as v,D as x,P as y};