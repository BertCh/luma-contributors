import{i as e}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as t,m as n}from"./construction-snapshot-DoJVhTks.js";import{f as r,h as i,i as a,n as o,o as s,r as c,s as l,u}from"./raster-utils-D69jkzq-.js";var d=class{id;width;height;input;output;threshold;operation;inclusive;constructor(e){if(this.id=e.id??`gpu-raster-threshold`,this.width=e.width,this.height=e.height,this.input=e.input,this.output=e.output,this.threshold=e.threshold,this.operation=e.operation??`above`,this.inclusive=e.inclusive??!0,!Number.isSafeInteger(this.width)||this.width<=0||!Number.isSafeInteger(this.height)||this.height<=0)throw Error(`${this.id} dimensions must be positive integers`);let t=this.width*this.height;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`${this.id} pixel count must fit in uint32`);if(![`above`,`below`,`range`].includes(this.operation))throw Error(`${this.id} operation must be above, below, or range`);if(typeof this.inclusive!=`boolean`)throw Error(`${this.id} inclusive must be a boolean`);if(this.input.storage.kind!==`buffer`)throw Error(`${this.id} requires a buffer-backed raster band`);let n=u(this.input,this,`${this.id} input`);if(i(this.output,t,`${this.id} output`),this.output.buffer.graph!==n)throw Error(`${this.id} resources must belong to the same graph`);if(this.output.buffer===this.input.storage.values.buffer||this.output.buffer===this.input.validity?.buffer)throw Error(`${this.id} input and output must use separate buffers`);if(typeof this.threshold==`number`){if(this.operation===`range`||!Number.isFinite(this.threshold))throw Error(`${this.id} scalar threshold must be finite and use above or below`);a(this.threshold)}else if(Array.isArray(this.threshold)){if(this.operation!==`range`||this.threshold.length!==2||!Number.isFinite(this.threshold[0])||!Number.isFinite(this.threshold[1])||this.threshold[0]>this.threshold[1])throw Error(`${this.id} range threshold must contain two ordered finite values`);a(this.threshold[0]),a(this.threshold[1])}else{let e=this.threshold;if(r(e,`float32`,this.operation===`range`?2:1,`${this.id} threshold`),e.buffer.graph!==n)throw Error(`${this.id} threshold must belong to the same graph`);if(e.buffer===this.output.buffer)throw Error(`${this.id} threshold and output must use separate buffers`)}a(this.input.scale??1),a(this.input.offset??0)}addToGraph(t){let r=p(this.threshold),i=[this.input.storage.values,...this.input.validity?[this.input.validity]:[],...r?[r]:[]];for(let e of[...i,this.output]){if(e.buffer.graph!==t)throw Error(`${this.id} resources must belong to the target graph`);o(t.device,e,`${this.id} ${e.buffer.id}`)}let[a,s]=c(t.device,this.width,this.height,this.id),l=[{buffer:this.input.storage.values,usage:`storage-read`},{buffer:this.output,usage:`storage-write`}];this.input.validity&&l.push({buffer:this.input.validity,usage:`storage-read`}),r&&l.push({buffer:r,usage:`storage-read`}),t.addComputePass({id:this.id,resources:l,compile:({device:t})=>{let i=[{name:`sourceValues`,type:`read-only-storage`,group:0,location:0},{name:`outputValidity`,type:`storage`,group:0,location:1}];this.input.validity&&i.push({name:`sourceValidity`,type:`read-only-storage`,group:0,location:2}),r&&i.push({name:`thresholdValues`,type:`read-only-storage`,group:0,location:this.input.validity?3:2});let o=new e(t,{id:this.id,source:this.getShaderSource(r),shaderLayout:{bindings:i}});return{encode:({computePass:e,getBuffer:t})=>{let i={sourceValues:n(this.input.storage.values,t),outputValidity:n(this.output,t)};this.input.validity&&(i.sourceValidity=n(this.input.validity,t)),r&&(i.thresholdValues=n(r,t));let c=i;o.dispatch(e,{bindings:c,x:a,y:s})},destroy:()=>o.destroy()}}})}getShaderSource(e){let n=this.input.validity,r=n?`@group(0) @binding(2) var<storage, read> sourceValidity: array<u32>;\nconst SOURCE_VALIDITY_OFFSET: u32 = ${t(n)}u;`:``,i=e?`@group(0) @binding(${n?3:2}) var<storage, read> thresholdValues: array<f32>;\nconst THRESHOLD_OFFSET: u32 = ${t(e)}u;`:``,o=e?`thresholdValues[THRESHOLD_OFFSET]`:a(typeof this.threshold==`number`?this.threshold:this.threshold[0]),c=this.operation===`range`?e?`thresholdValues[THRESHOLD_OFFSET + 1u]`:a(this.threshold[1]):void 0,u=[`isFiniteValue(sample)`,`isFiniteValue(lowerThreshold)`];n&&u.push(`sourceValidity[SOURCE_VALIDITY_OFFSET + pixelIndex] != 0u`),this.input.format===`float32`&&u.push(`isFiniteValue(rawSample)`),this.input.noDataValue!==void 0&&!Number.isNaN(this.input.noDataValue)&&u.push(`rawSample != ${s(this.input.noDataValue,this.input.format)}`),c&&u.push(`isFiniteValue(upperThreshold)`,`lowerThreshold <= upperThreshold`);let d=this.inclusive?`>=`:`>`,f=this.inclusive?`<=`:`<`,p=this.operation===`above`?`sample ${d} lowerThreshold`:this.operation===`below`?`sample ${f} lowerThreshold`:`sample ${d} lowerThreshold && sample ${f} upperThreshold`;return`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const SOURCE_OFFSET: u32 = ${t(this.input.storage.values)}u;
const OUTPUT_OFFSET: u32 = ${t(this.output)}u;
@group(0) @binding(0) var<storage, read> sourceValues: array<${l(this.input.format)}>;
@group(0) @binding(1) var<storage, read_write> outputValidity: array<u32>;
${r}
${i}

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let rawSample = sourceValues[SOURCE_OFFSET + pixelIndex];
  let sample = f32(rawSample) * ${a(this.input.scale??1)} + ${a(this.input.offset??0)};
  let lowerThreshold = ${o};
  ${c?`let upperThreshold = ${c};`:``}
  let selected = ${u.join(` && `)} && (${p});
  outputValidity[OUTPUT_OFFSET + pixelIndex] = select(0u, 1u, selected);
}`}},f=class{id;histogram;domain;output;constructor(e){if(this.id=e.id??`gpu-raster-otsu-threshold`,this.histogram=e.histogram,this.domain=e.domain,this.output=e.output,this.histogram.length<1||this.histogram.length>256)throw Error(`${this.id} histogram must contain between one and 256 bins`);if(r(this.histogram,`uint32`,this.histogram.length,`${this.id} histogram`),r(this.output,`float32`,1,`${this.id} output`),this.output.buffer.graph!==this.histogram.buffer.graph)throw Error(`${this.id} resources must belong to the same graph`);if(this.output.buffer===this.histogram.buffer)throw Error(`${this.id} histogram and output must use separate buffers`);if(Array.isArray(this.domain)){if(this.domain.length!==2||!Number.isFinite(this.domain[0])||!Number.isFinite(this.domain[1])||this.domain[0]>this.domain[1])throw Error(`${this.id} domain must contain two ordered finite values`);a(this.domain[0]),a(this.domain[1])}else{let e=this.domain;if(r(e,`float32`,2,`${this.id} domain`),e.buffer.graph!==this.histogram.buffer.graph)throw Error(`${this.id} domain must belong to the same graph`);if(e.buffer===this.output.buffer)throw Error(`${this.id} domain and output must use separate buffers`)}}addToGraph(t){let r=m(this.domain),i=[this.histogram,this.output,...r?[r]:[]];for(let e of i){if(e.buffer.graph!==t)throw Error(`${this.id} resources must belong to the target graph`);o(t.device,e,`${this.id} ${e.buffer.id}`)}if(t.device.limits.maxComputeInvocationsPerWorkgroup<1||t.device.limits.maxComputeWorkgroupSizeX<1||t.device.limits.maxComputeWorkgroupsPerDimension<1)throw Error(`${this.id} exceeds device workgroup limits`);let a=[{buffer:this.histogram,usage:`storage-read`},{buffer:this.output,usage:`storage-write`}];r&&a.push({buffer:r,usage:`storage-read`}),t.addComputePass({id:this.id,resources:a,compile:({device:t})=>{let i=[{name:`histogramValues`,type:`read-only-storage`,group:0,location:0},{name:`outputThreshold`,type:`storage`,group:0,location:1}];r&&i.push({name:`domainValues`,type:`read-only-storage`,group:0,location:2});let a=new e(t,{id:this.id,source:this.getShaderSource(r),shaderLayout:{bindings:i}});return{encode:({computePass:e,getBuffer:t})=>{let i={histogramValues:n(this.histogram,t),outputThreshold:n(this.output,t)};r&&(i.domainValues=n(r,t));let o=i;a.dispatch(e,{bindings:o,x:1})},destroy:()=>a.destroy()}}})}getShaderSource(e){let n=e?`@group(0) @binding(2) var<storage, read> domainValues: array<f32>;\nconst DOMAIN_OFFSET: u32 = ${t(e)}u;`:``,r=e?`domainValues[DOMAIN_OFFSET]`:a(this.domain[0]),i=e?`domainValues[DOMAIN_OFFSET + 1u]`:a(this.domain[1]);return`
const HISTOGRAM_OFFSET: u32 = ${t(this.histogram)}u;
const OUTPUT_OFFSET: u32 = ${t(this.output)}u;
const BIN_COUNT: u32 = ${this.histogram.length}u;
@group(0) @binding(0) var<storage, read> histogramValues: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputThreshold: array<f32>;
${n}

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(1)
fn main() {
  let minimumValue = ${r};
  let maximumValue = ${i};
  if (!isFiniteValue(minimumValue) || !isFiniteValue(maximumValue) || minimumValue > maximumValue) {
    outputThreshold[OUTPUT_OFFSET] = 0.0;
    return;
  }

  var totalCount = 0u;
  var totalWeightedIndex = 0.0;
  for (var binIndex = 0u; binIndex < BIN_COUNT; binIndex++) {
    let count = histogramValues[HISTOGRAM_OFFSET + binIndex];
    totalCount += count;
    totalWeightedIndex += f32(binIndex) * f32(count);
  }
  if (totalCount == 0u) {
    outputThreshold[OUTPUT_OFFSET] = 0.0;
    return;
  }

  var lowerCount = 0u;
  var lowerWeightedIndex = 0.0;
  var bestScore = -1.0;
  var bestBoundary = 0u;
  for (var binIndex = 0u; binIndex + 1u < BIN_COUNT; binIndex++) {
    let count = histogramValues[HISTOGRAM_OFFSET + binIndex];
    lowerCount += count;
    lowerWeightedIndex += f32(binIndex) * f32(count);
    let upperCount = totalCount - lowerCount;
    if (lowerCount > 0u && upperCount > 0u) {
      let lowerMean = lowerWeightedIndex / f32(lowerCount);
      let upperMean = (totalWeightedIndex - lowerWeightedIndex) / f32(upperCount);
      let separation = lowerMean - upperMean;
      let score = f32(lowerCount) * f32(upperCount) * separation * separation;
      if (score > bestScore) {
        bestScore = score;
        bestBoundary = binIndex + 1u;
      }
    }
  }
  let fraction = f32(bestBoundary) / f32(BIN_COUNT);
  outputThreshold[OUTPUT_OFFSET] = minimumValue + (maximumValue - minimumValue) * fraction;
}`}};function p(e){return typeof e==`number`||Array.isArray(e)?void 0:e}function m(e){return Array.isArray(e)?void 0:e}export{d as n,f as t};