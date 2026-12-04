import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,g as n,m as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{D as o,O as s,i as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as d}from"./wgsl-common-BKrfDSni.js";import{c as f,s as p,t as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as g}from"./float32-scale-down-wgsl-CdKr8KpA.js";import{f as _,l as v,v as y}from"./raster-band-utils-CSuUYOxG.js";import{n as b,u as x}from"./terrain-illumination-utils-l4UnRWaP.js";import{r as S}from"./terrain-binding-preflight-BtK0W7sy.js";import{i as C}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as w}from"./gpu-raster-histogram-BsEFL5FA.js";import{t as T}from"./gpu-raster-statistics-BpY61AAr.js";import{f as E,h as D,i as O,n as k,r as A,u as ee}from"./raster-utils-D69jkzq-.js";import{i as te}from"./graph-chunk-groups-Dy8Uitqd.js";import{a as ne,n as re}from"./raster-grid-metadata-DO6MhI3g.js";import{s as ie}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as ae}from"./column-quantiles-nodes-BuLNKdBI.js";import{t as oe}from"./gpu-column-quantiles-C8uuJOag.js";import{n as se,t as ce}from"./gpu-terrain-derivatives-BWPtO7Mh.js";import{n as le}from"./define-run-CmSjKmXo.js";import{p as j}from"./inputs-whB07slW.js";import{a as M}from"./pointer-overlay-BrluZLp7.js";import{t as N}from"./horizon-DF-infcr.js";import{t as P}from"./relief-CcqfaXl5.js";import{h as F,i as I}from"./terrain-CcCFv0Z5.js";import{K as L}from"./entry-preview-BpX85BBF.js";var R=class{id;accumulator;constructor(e){this.id=e.id??`gpu-raster-global-initialize`,this.accumulator=e.accumulator,H(this.accumulator,this.id)}addToGraph(e){let{extent:t,count:r,sum:i,histogram:a,overflow:o}=this.accumulator;K(e,this.id,a.length,1,[{name:`extentValues`,view:t,usage:`storage-write`},{name:`countValues`,view:r,usage:`storage-write`},{name:`sumValues`,view:i,usage:`storage-write`},{name:`histogramValues`,view:a,usage:`storage-write`},{name:`overflowValues`,view:o,usage:`storage-write`}],e=>`
const BIN_COUNT: u32 = ${a.length}u;
const EXTENT_OFFSET: u32 = ${n(t)}u;
const COUNT_OFFSET: u32 = ${n(r)}u;
const SUM_OFFSET: u32 = ${n(i)}u;
const HISTOGRAM_OFFSET: u32 = ${n(a)}u;
const OVERFLOW_OFFSET: u32 = ${n(o)}u;
@group(0) @binding(${e.get(`extentValues`)}) var<storage, read_write> extentValues: array<f32>;
@group(0) @binding(${e.get(`countValues`)}) var<storage, read_write> countValues: array<u32>;
@group(0) @binding(${e.get(`sumValues`)}) var<storage, read_write> sumValues: array<f32>;
@group(0) @binding(${e.get(`histogramValues`)}) var<storage, read_write> histogramValues: array<u32>;
@group(0) @binding(${e.get(`overflowValues`)}) var<storage, read_write> overflowValues: array<atomic<u32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.y != 0u || globalId.x >= BIN_COUNT) { return; }
  histogramValues[HISTOGRAM_OFFSET + globalId.x] = 0u;
  if (globalId.x == 0u) {
    extentValues[EXTENT_OFFSET] = 0.0;
    extentValues[EXTENT_OFFSET + 1u] = 0.0;
    countValues[COUNT_OFFSET] = 0u;
    sumValues[SUM_OFFSET] = 0.0;
    atomicStore(&overflowValues[OVERFLOW_OFFSET], 0u);
  }
}`)}},z=class{id;width;height;input;accumulator;constructor(e){this.id=e.id??`gpu-raster-global-statistics-merge`,this.width=e.width,this.height=e.height,this.input=e.input,this.accumulator=e.accumulator,U(this.width,this.height,this.input,this.accumulator,this.id)}addToGraph(e){W(e,this.accumulator,this.id);let r=t(e,`${this.id}-tile-count`,`uint32`,1),i=t(e,`${this.id}-tile-sum`,`float32`,1),a=t(e,`${this.id}-tile-mean`,`float32`,1),o=t(e,`${this.id}-tile-extent`,`float32`,2);new T({id:`${this.id}-tile-statistics`,width:this.width,height:this.height,input:this.input,count:r,sum:i,mean:a,extent:o}).addToGraph(e);let{extent:s,count:c,sum:l,overflow:u}=this.accumulator;K(e,`${this.id}-merge`,1,1,[{name:`tileCount`,view:r,usage:`storage-read`},{name:`tileSum`,view:i,usage:`storage-read`},{name:`tileExtent`,view:o,usage:`storage-read`},{name:`globalCount`,view:c,usage:`storage-read-write`},{name:`globalSum`,view:l,usage:`storage-read-write`},{name:`globalExtent`,view:s,usage:`storage-read-write`},{name:`globalOverflow`,view:u,usage:`storage-read-write`}],e=>`
const TILE_COUNT_OFFSET: u32 = ${n(r)}u;
const TILE_SUM_OFFSET: u32 = ${n(i)}u;
const TILE_EXTENT_OFFSET: u32 = ${n(o)}u;
const GLOBAL_COUNT_OFFSET: u32 = ${n(c)}u;
const GLOBAL_SUM_OFFSET: u32 = ${n(l)}u;
const GLOBAL_EXTENT_OFFSET: u32 = ${n(s)}u;
const GLOBAL_OVERFLOW_OFFSET: u32 = ${n(u)}u;
@group(0) @binding(${e.get(`tileCount`)}) var<storage, read> tileCount: array<u32>;
@group(0) @binding(${e.get(`tileSum`)}) var<storage, read> tileSum: array<f32>;
@group(0) @binding(${e.get(`tileExtent`)}) var<storage, read> tileExtent: array<f32>;
@group(0) @binding(${e.get(`globalCount`)}) var<storage, read_write> globalCount: array<u32>;
@group(0) @binding(${e.get(`globalSum`)}) var<storage, read_write> globalSum: array<f32>;
@group(0) @binding(${e.get(`globalExtent`)}) var<storage, read_write> globalExtent: array<f32>;
@group(0) @binding(${e.get(`globalOverflow`)}) var<storage, read_write> globalOverflow: array<atomic<u32>>;

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x != 0u || globalId.y != 0u) { return; }
  let additionalCount = tileCount[TILE_COUNT_OFFSET];
  if (additionalCount == 0u) { return; }
  let previousCount = globalCount[GLOBAL_COUNT_OFFSET];
  if (0xffffffffu - previousCount < additionalCount) {
    globalCount[GLOBAL_COUNT_OFFSET] = 0xffffffffu;
    atomicOr(&globalOverflow[GLOBAL_OVERFLOW_OFFSET], 1u);
  } else {
    globalCount[GLOBAL_COUNT_OFFSET] = previousCount + additionalCount;
  }

  let mergedSum = globalSum[GLOBAL_SUM_OFFSET] + tileSum[TILE_SUM_OFFSET];
  if (isFiniteValue(mergedSum)) {
    globalSum[GLOBAL_SUM_OFFSET] = mergedSum;
  } else {
    atomicOr(&globalOverflow[GLOBAL_OVERFLOW_OFFSET], 4u);
  }

  let tileMinimum = tileExtent[TILE_EXTENT_OFFSET];
  let tileMaximum = tileExtent[TILE_EXTENT_OFFSET + 1u];
  if (previousCount == 0u) {
    globalExtent[GLOBAL_EXTENT_OFFSET] = tileMinimum;
    globalExtent[GLOBAL_EXTENT_OFFSET + 1u] = tileMaximum;
  } else {
    globalExtent[GLOBAL_EXTENT_OFFSET] = min(globalExtent[GLOBAL_EXTENT_OFFSET], tileMinimum);
    globalExtent[GLOBAL_EXTENT_OFFSET + 1u] = max(
      globalExtent[GLOBAL_EXTENT_OFFSET + 1u],
      tileMaximum
    );
  }
}`)}},B=class{id;width;height;input;accumulator;constructor(e){this.id=e.id??`gpu-raster-global-histogram-merge`,this.width=e.width,this.height=e.height,this.input=e.input,this.accumulator=e.accumulator,U(this.width,this.height,this.input,this.accumulator,this.id)}addToGraph(e){W(e,this.accumulator,this.id);let n=this.width*this.height,r=t(e,`${this.id}-calibrated-values`,`float32`,n),i=t(e,`${this.id}-calibrated-validity`,`uint32`,n),a=t(e,`${this.id}-tile-histogram`,`uint32`,this.accumulator.histogram.length);this.addCalibrationPass(e,r,i),new w({id:`${this.id}-tile-bins`,input:{id:`${this.id}-calibrated-band`,format:`float32`,storage:{kind:`buffer`,values:r},validity:i},output:a,domain:this.accumulator.extent}).addToGraph(e),this.addHistogramMergePass(e,a)}addCalibrationPass(e,t,r){let i=[{name:`sourceValues`,view:this.input.storage.values,usage:`storage-read`},{name:`outputValues`,view:t,usage:`storage-write`},{name:`outputValidity`,view:r,usage:`storage-write`}];this.input.validity&&i.push({name:`sourceValidity`,view:this.input.validity,usage:`storage-read`});let a=this.input.validity,o=this.input.noDataValue,s=o!==void 0&&!Number.isNaN(o)?` && rawSample != ${O(o)}`:``;K(e,`${this.id}-calibrate`,this.width,this.height,i,e=>{let i=a?`@group(0) @binding(${e.get(`sourceValidity`)}) var<storage, read> sourceValidity: array<u32>;
const SOURCE_VALIDITY_OFFSET: u32 = ${n(a)}u;`:``,o=a?` && sourceValidity[SOURCE_VALIDITY_OFFSET + pixelIndex] != 0u`:``;return`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const SOURCE_OFFSET: u32 = ${n(this.input.storage.values)}u;
const OUTPUT_OFFSET: u32 = ${n(t)}u;
const OUTPUT_VALIDITY_OFFSET: u32 = ${n(r)}u;
@group(0) @binding(${e.get(`sourceValues`)}) var<storage, read> sourceValues: array<f32>;
@group(0) @binding(${e.get(`outputValues`)}) var<storage, read_write> outputValues: array<f32>;
@group(0) @binding(${e.get(`outputValidity`)}) var<storage, read_write> outputValidity: array<u32>;
${i}

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let rawSample = sourceValues[SOURCE_OFFSET + pixelIndex];
  let calibratedSample = rawSample * ${O(this.input.scale??1)} + ${O(this.input.offset??0)};
  let accepted = isFiniteValue(rawSample) && isFiniteValue(calibratedSample)${s}${o};
  outputValues[OUTPUT_OFFSET + pixelIndex] = select(0.0, calibratedSample, accepted);
  outputValidity[OUTPUT_VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, accepted);
}`})}addHistogramMergePass(e,t){let{histogram:r,overflow:i}=this.accumulator;K(e,`${this.id}-merge`,r.length,1,[{name:`tileHistogram`,view:t,usage:`storage-read`},{name:`globalHistogram`,view:r,usage:`storage-read-write`},{name:`globalOverflow`,view:i,usage:`storage-read-write`}],e=>`
const BIN_COUNT: u32 = ${r.length}u;
const TILE_OFFSET: u32 = ${n(t)}u;
const GLOBAL_OFFSET: u32 = ${n(r)}u;
const OVERFLOW_OFFSET: u32 = ${n(i)}u;
@group(0) @binding(${e.get(`tileHistogram`)}) var<storage, read> tileHistogram: array<u32>;
@group(0) @binding(${e.get(`globalHistogram`)}) var<storage, read_write> globalHistogram: array<u32>;
@group(0) @binding(${e.get(`globalOverflow`)}) var<storage, read_write> globalOverflow: array<atomic<u32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.y != 0u || globalId.x >= BIN_COUNT) { return; }
  let bin = globalId.x;
  let previous = globalHistogram[GLOBAL_OFFSET + bin];
  let additional = tileHistogram[TILE_OFFSET + bin];
  if (0xffffffffu - previous < additional) {
    globalHistogram[GLOBAL_OFFSET + bin] = 0xffffffffu;
    atomicOr(&globalOverflow[OVERFLOW_OFFSET], 2u);
  } else {
    globalHistogram[GLOBAL_OFFSET + bin] = previous + additional;
  }
}`)}},V=class{id;accumulator;percentile;output;outputValidity;constructor(e){this.id=e.id??`gpu-raster-global-percentile`,this.accumulator=e.accumulator,this.percentile=e.percentile,this.output=e.output,this.outputValidity=e.outputValidity;let t=H(this.accumulator,this.id);if(!Number.isFinite(this.percentile)||this.percentile<0||this.percentile>1)throw Error(`${this.id} percentile must belong to the closed unit interval`);if(O(this.percentile),E(this.output,`float32`,1,`${this.id} output`),this.output.buffer.graph!==t||G(this.accumulator).some(e=>e.buffer===this.output.buffer))throw Error(`${this.id} output must use a separate buffer in the same graph`);if(this.outputValidity&&(D(this.outputValidity,1,`${this.id} output validity`),this.outputValidity.buffer.graph!==t||this.outputValidity.buffer===this.output.buffer||G(this.accumulator).some(e=>e.buffer===this.outputValidity.buffer)))throw Error(`${this.id} output validity must use a separate buffer in the same graph`)}addToGraph(e){let{extent:t,count:r,histogram:i,overflow:a}=this.accumulator,o=[{name:`extentValues`,view:t,usage:`storage-read`},{name:`countValues`,view:r,usage:`storage-read`},{name:`histogramValues`,view:i,usage:`storage-read`},{name:`overflowValues`,view:a,usage:`storage-read`},{name:`outputValues`,view:this.output,usage:`storage-write`}];this.outputValidity&&o.push({name:`outputValidity`,view:this.outputValidity,usage:`storage-write`}),K(e,this.id,1,1,o,e=>{let o=this.outputValidity,s=o?`@group(0) @binding(${e.get(`outputValidity`)}) var<storage, read_write> outputValidity: array<u32>;
const OUTPUT_VALIDITY_OFFSET: u32 = ${n(o)}u;`:``,c=o?`outputValidity[OUTPUT_VALIDITY_OFFSET] = select(0u, 1u, accepted);`:``;return`
const BIN_COUNT: u32 = ${i.length}u;
const EXTENT_OFFSET: u32 = ${n(t)}u;
const COUNT_OFFSET: u32 = ${n(r)}u;
const HISTOGRAM_OFFSET: u32 = ${n(i)}u;
const OVERFLOW_OFFSET: u32 = ${n(a)}u;
const OUTPUT_OFFSET: u32 = ${n(this.output)}u;
const PERCENTILE: f32 = ${O(this.percentile)};
@group(0) @binding(${e.get(`extentValues`)}) var<storage, read> extentValues: array<f32>;
@group(0) @binding(${e.get(`countValues`)}) var<storage, read> countValues: array<u32>;
@group(0) @binding(${e.get(`histogramValues`)}) var<storage, read> histogramValues: array<u32>;
@group(0) @binding(${e.get(`overflowValues`)}) var<storage, read> overflowValues: array<u32>;
@group(0) @binding(${e.get(`outputValues`)}) var<storage, read_write> outputValues: array<f32>;
${s}

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x != 0u || globalId.y != 0u) { return; }
  let minimumValue = extentValues[EXTENT_OFFSET];
  let maximumValue = extentValues[EXTENT_OFFSET + 1u];
  let population = countValues[COUNT_OFFSET];
  var accepted =
    population != 0u && overflowValues[OVERFLOW_OFFSET] == 0u &&
    isFiniteValue(minimumValue) && isFiniteValue(maximumValue) && minimumValue <= maximumValue;
  var result = minimumValue;
  if (accepted && PERCENTILE == 1.0) {
    result = maximumValue;
  } else if (accepted && PERCENTILE != 0.0 && minimumValue < maximumValue) {
    let targetRank = min(u32(floor(f32(population - 1u) * PERCENTILE)), population - 1u);
    var accumulated = 0u;
    var found = false;
    for (var bin = 0u; bin < BIN_COUNT; bin++) {
      let frequency = histogramValues[HISTOGRAM_OFFSET + bin];
      if (0xffffffffu - accumulated < frequency) {
        accepted = false;
        break;
      }
      accumulated += frequency;
      if (!found && accumulated > targetRank) {
        result = minimumValue +
          (f32(bin) + 0.5) * (maximumValue - minimumValue) / f32(BIN_COUNT);
        found = true;
      }
    }
    accepted = accepted && found;
  }
  let invalidValue = bitcast<f32>(0x7fc00000u | (globalId.x & 0u));
  outputValues[OUTPUT_OFFSET] = select(invalidValue, result, accepted);
  ${c}
}`})}};function H(e,t){if(!e||typeof e!=`object`)throw Error(`${t} requires caller-owned persistent global accumulators`);if(E(e.extent,`float32`,2,`${t} global extent`),D(e.count,1,`${t} global count`),E(e.sum,`float32`,1,`${t} global sum`),e.histogram.length<1||e.histogram.length>256)throw Error(`${t} global histogram must contain one through 256 bins`);D(e.histogram,e.histogram.length,`${t} global histogram`),D(e.overflow,1,`${t} global overflow`);let n=G(e),r=n[0].buffer.graph;for(let[e,i]of n.entries()){if(i.buffer.graph!==r)throw Error(`${t} accumulator buffers must belong to the same graph`);if(n.slice(e+1).some(e=>e.buffer===i.buffer))throw Error(`${t} persistent accumulator outputs must use separate buffers`)}return r}function U(e,t,n,r,i){if(!Number.isSafeInteger(e)||e<=0||!Number.isSafeInteger(t)||t<=0)throw Error(`${i} tile dimensions must be positive safe integers`);let a=e*t;if(!Number.isSafeInteger(a)||a>4294967295)throw Error(`${i} tile pixel count must fit in uint32`);if(n.storage.kind!==`buffer`||n.format!==`float32`)throw Error(`${i} requires a packed float32 tile band`);let o=ee(n,{width:e,height:t},`${i} input`);if(H(r,i)!==o)throw Error(`${i} tile and global accumulators must belong to the same graph`);let s=[n.storage.values.buffer,...n.validity?[n.validity.buffer]:[]];if(G(r).some(e=>s.includes(e.buffer)))throw Error(`${i} tile input and persistent global outputs must use separate buffers`);O(n.scale??1),O(n.offset??0)}function W(e,t,n){if(G(t).some(t=>t.buffer.graph!==e))throw Error(`${n} persistent outputs must belong to the target graph`)}function G(e){return[e.extent,e.count,e.sum,e.histogram,e.overflow]}function K(e,t,n,i,a,o){if(a.length>e.device.limits.maxStorageBuffersPerShaderStage)throw Error(`${t} exceeds the device storage binding count`);let s=[],c=[],l=new Map;for(let[n,r]of a.entries()){if(r.view.buffer.graph!==e)throw Error(`${t} resources must belong to the target graph`);k(e.device,r.view,`${t} ${r.view.buffer.id}`),s.push({buffer:r.view,usage:r.usage}),c.push({name:r.name,type:r.usage===`storage-read`?`read-only-storage`:`storage`,group:0,location:n}),l.set(r.name,n)}let u=A(e.device,n,i,t);e.addComputePass({id:t,resources:s,compile:({device:e})=>{let n=new C(e,{id:t,source:o(l),shaderLayout:{bindings:c}});return{encode:({computePass:e,getBuffer:t})=>{let i={};for(let e of a)i[e.name]=r(e.view,t);let o=i;n.dispatch(e,{bindings:o,x:u[0],y:u[1]})},destroy:()=>n.destroy()}}})}var ue=2**24,q=256,J=8,Y=256,X=4,Z=2048*Uint32Array.BYTES_PER_ELEMENT,de=16*Y,fe=256;function Q(e){return e.method===`histogram`&&(e.lowerPercentile>0||e.upperPercentile<1)}function pe(t,n,r,i,a){let o=i.some(e=>e&&Q(e)),c=i.some(e=>e&&!Q(e)),{device:l}=t,u=l.limits,d=u.maxComputeWorkgroupsPerDimension,p=r.width*r.height;e(n,l.type===`webgpu`,`percentileStretch requires a WebGPU device`),s(n,`percentileStretch workgroupSize`,Y,Math.min(u.maxComputeInvocationsPerWorkgroup,u.maxComputeWorkgroupSizeX)),s(n,`percentileStretch blend workgroups`,Math.ceil(p/f(p)),d**3),o&&(s(n,`percentileStretch histogram grid.width`,r.width,J*d),s(n,`percentileStretch histogram grid.height`,r.height,J*d),s(n,`percentileStretch histogram grid pixel count`,p,Y*d),s(n,`percentileStretch histogram workgroup height`,J,u.maxComputeWorkgroupSizeY),s(n,`percentileStretch histogram bin dispatch width`,q,J*d)),c&&(te(t,n,4,Y),s(n,`percentileStretch exact quantile workgroups`,Math.max(Z/(4*Y),Math.min(Math.ceil(p/de),fe)),d**3)),s(n,`percentileStretch storage binding count`,o?7:4,u.maxStorageBuffersPerShaderStage),s(n,`percentileStretch workgroup scratch byteLength`,c?Z:3*Y*4,u.maxComputeWorkgroupStorageSize),S(t,n,{},{"percentileStretch resolved settings":a,"percentileStretch histogram scratch":o?q*4:0,"percentileStretch exact quantile scratch":c?Z:0})}function $(e,n,r,i,a){if(a.method===`histogram`&&Q(a))return he(e,n,r,i,a.lowerPercentile,a.upperPercentile);let o=ae({quantiles:[a.lowerPercentile??0,a.upperPercentile??1,0,1],interpolation:`linear`}),s=`${n}-quantile-parameters`,{parameters:c,nodes:l}=a.probabilities?me(e,s,o,a.probabilities):ie(e,s,o),u=t(e,`${n}-bounds`,`float32`,X),d=t(e,`${n}-valid-count`,`uint32`,1),f=new oe({id:`${n}-quantiles`,values:i,parameters:c,quantileCount:X,output:{quantiles:u,validCount:d}});return{nodes:[...l,...f.getCommandNodes(e)],bounds:u,hasExtrema:!0}}function me(e,n,r,i){let a=t(e,n,`float32`,r.length);return{parameters:a,nodes:[p(e,{id:`${n}-pack`,operation:`GPUReliefBlend`,variant:`pack-runtime-percentiles`,bindings:[{name:`probabilities`,view:i,type:`f32`,access:`read`},{name:`parameters`,view:a,type:`f32`,access:`read_write`}],invocationCount:r.length,declarations:`${d}
const TEMPLATE = array<f32, ${r.length}>(${Array.from(r,h).join(`, `)});`,body:`var value = TEMPLATE[index];
  if (index == 4u || index == 5u) {
    let lower = probabilities[probabilitiesOffset];
    let upper = probabilities[probabilitiesOffset + 1u];
    let valid = isFiniteValue(lower) && isFiniteValue(upper) &&
      lower >= 0.0 && upper <= 1.0 && lower < upper;
    let probabilityWord = select(bitcast<u32>(lower), bitcast<u32>(upper), index == 5u);
    // An out-of-range probability makes the shared quantile operator publish missing bounds.
    value = bitcast<f32>(select(bitcast<u32>(-1.0f), probabilityWord, valid));
  }
  parameters[parametersOffset + index] = value;`})]}}function he(e,n,r,i,a,o){let s={extent:t(e,`${n}-extent`,`float32`,2),count:t(e,`${n}-count`,`uint32`,1),sum:t(e,`${n}-sum`,`float32`,1),histogram:t(e,`${n}-histogram`,`uint32`,q),overflow:t(e,`${n}-overflow`,`uint32`,1)},l=t(e,`${n}-bounds`,`float32`,2),u=e.createDataView(l.buffer,{format:`float32`,length:1}),f=e.createDataView(l.buffer,{format:`float32`,length:1,byteOffset:Float32Array.BYTES_PER_ELEMENT}),m=t(e,`${n}-finite-values`,`float32`,i.length),h=t(e,`${n}-finite-validity`,`uint32`,i.length),g=p(e,{id:`${n}-prepare-finite`,operation:`GPUReliefBlend`,variant:`histogram-finite-population`,bindings:[{name:`sourceValues`,view:i,type:`f32`,access:`read`},{name:`finiteValues`,view:m,type:`f32`,access:`read_write`},{name:`validity`,view:h,type:`u32`,access:`read_write`}],invocationCount:i.length,declarations:d,body:`let sourceWord = bitcast<u32>(sourceValues[sourceValuesOffset + index]);
  let isValid = isFiniteValue(bitcast<f32>(sourceWord));
  finiteValues[finiteValuesOffset + index] = bitcast<f32>(select(0u, sourceWord, isValid));
  validity[validityOffset + index] = select(0u, 1u, isValid);`}),_={id:`${n}-band`,format:`float32`,storage:{kind:`buffer`,values:m},validity:h},{width:v,height:y}=r;return{nodes:[g,...c(e,()=>{new R({id:`${n}-initialize`,accumulator:s}).addToGraph(e),new z({id:`${n}-statistics`,width:v,height:y,input:_,accumulator:s}).addToGraph(e),new B({id:`${n}-histogram-merge`,width:v,height:y,input:_,accumulator:s}).addToGraph(e),new V({id:`${n}-lower`,accumulator:s,percentile:a,output:u}).addToGraph(e),new V({id:`${n}-upper`,accumulator:s,percentile:o,output:f}).addToGraph(e)})],bounds:l,hasExtrema:!1}}var ge=12,_e=24,ve={normal:0,multiply:1,screen:2,overlay:3,"soft-light":4,luminosity:5};function ye(t,n=new Float32Array(t.length*5)){let r=`getGPUReliefBlendParameterValues`,i=t.length;e(r,i>=1&&i<=5,`layers must contain 1 to 5 settings`),v(r,n,i*5);let a=[];for(let[n,i]of t.entries()){let{minimum:t,maximum:o,invert:s,blendMode:c}=i,l=i.opacity??1,d=`layers[${n}]`;u(r,`${d}.minimum`,t),u(r,`${d}.maximum`,o);let f=Math.fround(t),p=Math.fround(o);e(r,p>f,`${d}.maximum must be greater than ${d}.minimum after float32 rounding`),e(r,Number.isFinite(l)&&l>=0&&l<=1,`${d}.opacity must be a finite number in [0, 1]`);let m=ve[c??`normal`];e(r,typeof m==`number`,`${d}.blendMode must be a known mode`),a.push(f,p,+!!s,m,l)}return n.set(a),n}Object.freeze([{minimum:0,maximum:1,blendMode:`normal`,opacity:1},{minimum:0,maximum:50,invert:!0,blendMode:`luminosity`,opacity:.5},{minimum:68,maximum:93,blendMode:`overlay`,opacity:.5},{minimum:.7,maximum:1,blendMode:`multiply`,opacity:.25}]),Object.freeze([{minimum:0,maximum:1,blendMode:`normal`,opacity:1},{minimum:0,maximum:15,invert:!0,blendMode:`luminosity`,opacity:.5},{minimum:85,maximum:93,blendMode:`overlay`,opacity:.5},{minimum:.9,maximum:1,blendMode:`multiply`,opacity:.25}]);var be=class{id;props;requiresWholeGrid;requiredHalo;estimatedCommandNodeCount;constructor(t){let n=i(t,[`id`,`grid`,`layers`,`parameters`,`percentileStretch`,`output`]),r=n.id??`relief-blend`,o=re(n.grid),c=Object.freeze([...n.layers]),u=a(r,n.output,[`blend`,`color`,`validity`,`status`],`output`),d=u.status&&a(r,u.status,[`approximation`]),f=n.percentileStretch===void 0?void 0:xe(r,n.percentileStretch,c.length),p=Object.freeze({...n,grid:o,layers:c,...f&&{percentileStretch:f},output:Object.freeze({...u,...d&&{status:d}})});this.id=r,this.props=p,this.requiresWholeGrid=!!f?.some(e=>e!==void 0),this.requiredHalo=this.requiresWholeGrid?1/0:0;let m=ne(r,p.grid),h=p.layers.length;e(r,h>=1&&h<=5,`layers must contain 1 to 5 views`);for(let[e,t]of p.layers.entries())x(r,`layer ${e}`,t,`float32`,m);e(r,!!(u.blend||u.color||u.validity),`output must provide at least one output view`),x(r,`output.blend`,u.blend,`float32`,m),x(r,`output.color`,u.color,`uint32`,m),x(r,`output.validity`,u.validity,`uint32`,m),x(r,`output.status.approximation`,d?.approximation,`uint32`,1),y(r,p.parameters,h*5),_(r,[u.blend,u.color,u.validity,d?.approximation],[...p.layers,p.parameters,...f?.map(e=>e?.probabilities)??[]]);let g=0;if(this.requiresWholeGrid&&f){s(r,`percentileStretch grid pixel count`,m,ue);for(let e of f)e?g+=Q(e)?_e:ge:g++}this.estimatedCommandNodeCount=g+1+Number(!!(u.color||u.validity))+Number(!!d?.approximation),l(r,this.estimatedCommandNodeCount)}getCommandNodes(e){S(e,this.id,this.props,{"blend scratch":4*this.props.grid.width*this.props.grid.height});let{id:n,props:r}=this,{output:i,percentileStretch:a}=r,c=r.grid.width*r.grid.height;if(o(n,e,[...r.layers,r.parameters,...a?.map(e=>e?.probabilities)??[],i.blend,i.color,i.validity,i.status?.approximation]),this.requiresWholeGrid&&a){s(n,`percentileStretch blend storage binding count`,r.layers.length+2,e.device.limits.maxStorageBuffersPerShaderStage);let t=5+Number(!!i.status?.approximation);pe(e,n,r.grid,a,r.layers.length*t*Float32Array.BYTES_PER_ELEMENT)}let l=[],u=this.requiresWholeGrid&&a?this.getPercentileSettings(e,l,a):r.parameters;u===r.parameters&&i.status?.approximation&&l.push(m(e,{id:`${n}-approximation`,operation:`GPUReliefBlend`,view:i.status.approximation,type:`u32`,value:`0u`}));let d=i.blend??t(e,`${n}-blend`,`float32`,c),f=[...r.layers.map((e,t)=>({name:`layer${t}`,view:e,type:`f32`,access:`read`})),{name:`settings`,view:u,type:`f32`,access:`read`},{name:`blend`,view:d,type:`f32`,access:`read_write`}],h=r.layers.map((e,t)=>{let n=t*5,r=`normalizeLayer(layer${t}[layer${t}Offset + index], ${n}u)`;return t===0?`allFinite = allFinite && isFiniteValue(layer0[layer0Offset + index]);
  var background = ${r};`:`allFinite = allFinite && isFiniteValue(layer${t}[layer${t}Offset + index]);
  background = renderLayer(${r}, background, ${n}u);`});if(l.push(p(e,{id:`${n}-blend`,operation:`GPUReliefBlend`,variant:`blend`,bindings:f,invocationCount:c,declarations:`${b}
${g}
// A span above 2^126 can have a subnormal reciprocal, even if the span itself is finite.
const HALF_UNSCALED_SPAN_BITS: u32 = 0x7e000000u; // 2^125
const SCALED_SPAN_LIMIT: f32 = 1.0633823966279327e37; // 2^126 / 8
const STRETCH_EXPONENT_SHIFT: u32 = 3u;
fn scaleStretchOperand(value: f32) -> f32 {
  // The exponent shift keeps normal results exact; a multiply also handles zero and tiny values.
  let exponent = (bitcast<u32>(value) >> 23u) & 0xffu;
  if (exponent <= STRETCH_EXPONENT_SHIFT) { return value * 0.125; }
  return scaleDownFloat32(value, STRETCH_EXPONENT_SHIFT);
}
fn stretchFraction(value: f32, minimum: f32, maximum: f32) -> f32 {
  let maximumMagnitude = max(bitcast<u32>(minimum) & 0x7fffffffu, bitcast<u32>(maximum) & 0x7fffffffu);
  if (maximumMagnitude > HALF_UNSCALED_SPAN_BITS) {
    // Shift each operand's exponent so the compiler cannot cancel a common multiply.
    let scaledMinimum = scaleStretchOperand(minimum);
    let scaledSpan = scaleStretchOperand(maximum) - scaledMinimum;
    if (scaledSpan > SCALED_SPAN_LIMIT) {
      if (value <= minimum) { return 0.0; }
      if (value >= maximum) { return 1.0; }
      return (scaleStretchOperand(value) - scaledMinimum) / scaledSpan;
    }
  }
  return (value - minimum) / (maximum - minimum);
}
fn normalizeLayer(value: f32, base: u32) -> f32 {
  let minimum = settings[settingsOffset + base];
  let maximum = settings[settingsOffset + base + 1u];
  let normalized = clamp(stretchFraction(value, minimum, maximum), 0.0, 1.0);
  return select(normalized, 1.0 - normalized, settings[settingsOffset + base + 2u] > 0.5);
}
fn blendLayer(mode: u32, foreground: f32, background: f32) -> f32 {
  if (mode == 1u) {
    return foreground * background;
  }
  if (mode == 2u) {
    return 1.0 - (1.0 - foreground) * (1.0 - background);
  }
  if (mode == 3u) {
    return select(
      2.0 * background * foreground,
      1.0 - (1.0 - 2.0 * (background - 0.5)) * (1.0 - foreground),
      background > 0.5
    );
  }
  if (mode == 4u) {
    return select(
      2.0 * background * (1.0 - foreground) + sqrt(background) * (2.0 * foreground - 1.0),
      2.0 * background * foreground + background * background * (1.0 - 2.0 * foreground),
      foreground < 0.5
    );
  }
  return foreground;
}
fn renderLayer(foreground: f32, background: f32, base: u32) -> f32 {
  let mode = u32(settings[settingsOffset + base + 3u] + 0.5);
  let opacity = settings[settingsOffset + base + 4u];
  let top = blendLayer(mode, foreground, background);
  return top * opacity + background * (1.0 - opacity);
}`,body:`var allFinite = true;
  ${h.join(`
  `)}
  blend[blendOffset + index] = select(getQuietNaN(index), background, allFinite);`})),i.color||i.validity){let t=[{name:`blend`,view:d,type:`f32`,access:`read`}];i.color&&t.push({name:`color`,view:i.color,type:`u32`,access:`read_write`}),i.validity&&t.push({name:`validityValues`,view:i.validity,type:`u32`,access:`read_write`}),l.push(p(e,{id:`${n}-encode`,operation:`GPUReliefBlend`,variant:`encode`,bindings:t,invocationCount:c,declarations:b,body:`let value = blend[blendOffset + index];
  let isValid = isFiniteValue(value);
  let grey = clamp(value, 0.0, 1.0);
  ${i.color?`color[colorOffset + index] = select(0u, pack4x8unorm(vec4<f32>(grey, grey, grey, 1.0)), isValid);`:``}
  ${i.validity?`validityValues[validityValuesOffset + index] = select(0u, 1u, isValid);`:``}`}))}return l}getPercentileSettings(e,n,r){let{id:i,props:a}=this,o=a.output.status?.approximation,s=a.layers.length*5,c=t(e,`${i}-resolved-settings`,`float32`,s+(o?a.layers.length:0));for(let[t,l]of r.entries()){let r=`${i}-layer-${t}-percentile`,u=[{name:`style`,view:a.parameters,type:`f32`,access:`read`},{name:`resolved`,view:c,type:`f32`,access:`read_write`}],f=l?$(e,r,a.grid,a.layers[t],l):void 0;f&&(n.push(...f.nodes),u.push({name:`bounds`,view:f.bounds,type:`f32`,access:`read`}));let m=t*5,h=l&&Q(l),g=f?.hasExtrema?`if (isFiniteValue(lower) && isFiniteValue(upper) && lower == upper) {
    lower = bounds[boundsOffset + 2u];
    upper = bounds[boundsOffset + 3u];
  }`:``,_=f?`var lower = bounds[boundsOffset];
  var upper = bounds[boundsOffset + 1u];
  ${g}
  let accepted = isFiniteValue(lower) && isFiniteValue(upper) && upper > lower;
  if (accepted && index < 2u) {
    value = select(lower, upper, index == 1u);
  }`:``,v=o?`if (index == 0u) {
    resolved[resolvedOffset + ${s+t}u] = ${h?`select(0.0, 1.0, accepted)`:`0.0`};
  }`:``;n.push(p(e,{id:`${r}-settings`,operation:`GPUReliefBlend`,variant:`resolve-percentile-settings`,bindings:u,invocationCount:5,declarations:f?d:void 0,body:`let word = ${m}u + index;
  var value = style[styleOffset + word];
  ${_}
  resolved[resolvedOffset + word] = value;
  ${v}`}))}if(o){let t=a.layers.map((e,t)=>`resolved[resolvedOffset + ${s+t}u] != 0.0`);n.push(p(e,{id:`${i}-approximation`,operation:`GPUReliefBlend`,variant:`percentile-approximation`,bindings:[{name:`resolved`,view:c,type:`f32`,access:`read`},{name:`approximation`,view:o,type:`u32`,access:`read_write`}],invocationCount:1,body:`approximation[approximationOffset] = select(0u, 1u, ${t.join(` || `)});`}))}return c}};function xe(t,n,r){let a=Array.isArray(n)?Array.from(n):void 0;return e(t,a!==void 0&&a.length===r,`percentileStretch length must equal layers.length (${r})`),Object.freeze(a.map((n,r)=>{if(n===void 0)return;let a=`percentileStretch[${r}]`;e(t,typeof n==`object`&&!!n,`${a} must be an options object or undefined`);let{lowerPercentile:o,upperPercentile:s,method:c=`exact`,probabilities:l}=i(n,[`lowerPercentile`,`upperPercentile`,`method`,`probabilities`]);return e(t,c===`exact`||c===`histogram`,`${a}.method must be 'exact' or 'histogram'`),l===void 0?(e(t,o!==void 0&&Number.isFinite(o)&&o>=0&&o<=1,`${a}.lowerPercentile must be a finite number in [0, 1]`),e(t,s!==void 0&&Number.isFinite(s)&&s>=0&&s<=1,`${a}.upperPercentile must be a finite number in [0, 1]`),e(t,Math.fround(s)>Math.fround(o),`${a}.upperPercentile must exceed lowerPercentile after float32 rounding`),Object.freeze({lowerPercentile:Math.fround(o),upperPercentile:Math.fround(s),method:c})):(e(t,c===`exact`,`${a}.probabilities requires method 'exact'`),e(t,o===void 0&&s===void 0,`${a}.probabilities requires omitting lowerPercentile and upperPercentile`),e(t,l!==null,`${a}.probabilities must be a packed float32 view with 2 rows`),x(t,`${a}.probabilities`,l,`float32`,2),Object.freeze({probabilities:l,method:c}))}))}var Se=[`normal`,`multiply`,`luminosity`,`overlay`],Ce=le({parameters:L,caption:`Hillshade, slope, openness and sky view layers in; one blended relief image out.`,createInputs:e=>I(e.world,j(e,65536,180)),build(e,t){let n=F(e,t),{grid:r,band:i,cellCount:a}=n,o=e.allocate(`derivative-parameters`,`float32`,8);o.write(se({zFactor:2},r));let s=e.allocate(`slope`,`float32`,a),c=e.allocate(`hillshade`,`float32`,a);e.graph.add(new ce({grid:r,elevation:i,parameters:o.view,output:{slope:s.view,hillshade:c.view}}));let{skyViewFactor:l,positiveOpenness:u}=N(e,n,{directionCount:16,maximumRadius:30}),d=e.allocate(`parameters`,`float32`,20),f=e.allocate(`blend`,`float32`,a);return e.graph.add(new be({grid:r,layers:[c.view,s.view,u.view,l.view],parameters:d.view,output:{blend:f.view}})),{outputs:{blend:f},update:e=>d.write(ye([{minimum:0,maximum:1,blendMode:`normal`,opacity:1},{minimum:0,maximum:50,invert:!0,blendMode:Se[e.slopeBlendMode],opacity:e.slopeOpacity},{minimum:68,maximum:93,blendMode:`overlay`,opacity:e.opennessOpacity},{minimum:.7,maximum:1,blendMode:`multiply`,opacity:e.skyViewOpacity}]))}},interaction:M(L,{kind:`pad`,hint:`mix slope and openness`,x:`slopeOpacity`,y:`opennessOpacity`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`slope ${e.slopeOpacity.toFixed(2)} · openness ${e.opennessOpacity.toFixed(2)}`})}),draw:({inputs:e,outputs:t})=>[P(e,t.blend)]});export{Ce as default};