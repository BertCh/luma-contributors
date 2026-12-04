import{i as e}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as t,g as n,m as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-reduction-3lRYdrui.js";import{t as a}from"./raster-device-limits-BNCoMN3-.js";import{f as o,i as s,n as c,r as l,u}from"./raster-utils-D69jkzq-.js";var d=class{id;width;height;input;count;sum;mean;extent;constructor(e){if(this.id=e.id??`gpu-raster-statistics`,this.width=e.width,this.height=e.height,this.input=e.input,this.count=e.count,this.sum=e.sum,this.mean=e.mean,this.extent=e.extent,!Number.isSafeInteger(this.width)||this.width<=0||!Number.isSafeInteger(this.height)||this.height<=0)throw Error(`${this.id} dimensions must be positive integers`);let t=this.width*this.height;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`${this.id} pixel count must fit in uint32`);if(this.input.storage.kind!==`buffer`||this.input.format!==`float32`)throw Error(`${this.id} requires a float32 buffer-backed raster band`);let n=u(this.input,this,`${this.id} input`);o(this.count,`uint32`,1,`${this.id} count`),o(this.sum,`float32`,1,`${this.id} sum`),o(this.mean,`float32`,1,`${this.id} mean`),o(this.extent,`float32`,2,`${this.id} extent`);let r=[this.count,this.sum,this.mean,this.extent];if(r.some(e=>e.buffer.graph!==n))throw Error(`${this.id} resources must belong to the same graph`);let i=[this.input.storage.values.buffer,...this.input.validity?[this.input.validity.buffer]:[]];if(r.some((e,t)=>[...i,...r.slice(t+1).map(e=>e.buffer)].includes(e.buffer)))throw Error(`${this.id} inputs and outputs must use separate buffers`);s(this.input.scale??1),s(this.input.offset??0)}addToGraph(e){let n=[this.input.storage.values,...this.input.validity?[this.input.validity]:[]],r=[this.count,this.sum,this.mean,this.extent];for(let t of[...n,...r]){if(t.buffer.graph!==e)throw Error(`${this.id} resources must belong to the target graph`);c(e.device,t,`${this.id} ${t.buffer.id}`)}let o=a(e.device),s=this.width*this.height;if(s>o.maxDispatchElementCount)throw Error(`${this.id} input exceeds one bounded scalar-analysis dispatch`);let[u,d]=l(e.device,this.width,this.height,this.id),f=t(e,`${this.id}-calibrated-values`,`float32`,s),p=t(e,`${this.id}-resolved-validity`,`uint32`,s);c(e.device,f,`${this.id} calibrated values`),c(e.device,p,`${this.id} resolved validity`),this.addPreparationPass(e,f,p,[u,d]),e.add(new i({id:`${this.id}-count`,input:p,output:this.count,operation:`sum`})),e.add(new i({id:`${this.id}-sum`,input:f,mask:p,output:this.sum,operation:`sum`})),e.add(new i({id:`${this.id}-extent`,input:f,mask:p,output:this.extent,operation:`extent`})),this.addMeanPass(e)}addPreparationPass(t,n,i,a){let o=[{buffer:this.input.storage.values,usage:`storage-read`},{buffer:n,usage:`storage-write`},{buffer:i,usage:`storage-write`}];this.input.validity&&o.push({buffer:this.input.validity,usage:`storage-read`}),t.addComputePass({id:`${this.id}-prepare`,resources:o,compile:({device:t})=>{let o=[{name:`sourceValues`,type:`read-only-storage`,group:0,location:0},{name:`calibratedValues`,type:`storage`,group:0,location:1},{name:`resolvedValidity`,type:`storage`,group:0,location:2}];this.input.validity&&o.push({name:`sourceValidity`,type:`read-only-storage`,group:0,location:3});let s=new e(t,{id:`${this.id}-prepare`,source:this.getPreparationShader(n,i),shaderLayout:{bindings:o}});return{encode:({computePass:e,getBuffer:t})=>{let o={sourceValues:r(this.input.storage.values,t),calibratedValues:r(n,t),resolvedValidity:r(i,t)};this.input.validity&&(o.sourceValidity=r(this.input.validity,t));let c=o;s.dispatch(e,{bindings:c,x:a[0],y:a[1]})},destroy:()=>s.destroy()}}})}getPreparationShader(e,t){let r=this.input.validity,i=r?`@group(0) @binding(3) var<storage, read> sourceValidity: array<u32>;\nconst SOURCE_VALIDITY_OFFSET: u32 = ${n(r)}u;`:``,a=[`isFiniteValue(rawSample)`,`isFiniteValue(calibratedSample)`];return r&&a.push(`sourceValidity[SOURCE_VALIDITY_OFFSET + pixelIndex] != 0u`),this.input.noDataValue!==void 0&&!Number.isNaN(this.input.noDataValue)&&a.push(`rawSample != ${s(this.input.noDataValue)}`),`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const SOURCE_OFFSET: u32 = ${n(this.input.storage.values)}u;
const CALIBRATED_OFFSET: u32 = ${n(e)}u;
const VALIDITY_OFFSET: u32 = ${n(t)}u;
@group(0) @binding(0) var<storage, read> sourceValues: array<f32>;
@group(0) @binding(1) var<storage, read_write> calibratedValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> resolvedValidity: array<u32>;
${i}

fn isFiniteValue(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let rawSample = sourceValues[SOURCE_OFFSET + pixelIndex];
  let calibratedSample = rawSample * ${s(this.input.scale??1)} + ${s(this.input.offset??0)};
  let validSample = ${a.join(` && `)};
  calibratedValues[CALIBRATED_OFFSET + pixelIndex] = select(0.0, calibratedSample, validSample);
  resolvedValidity[VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, validSample);
}`}addMeanPass(t){t.addComputePass({id:`${this.id}-mean`,resources:[{buffer:this.count,usage:`storage-read`},{buffer:this.sum,usage:`storage-read`},{buffer:this.mean,usage:`storage-write`}],compile:({device:t})=>{let i=new e(t,{id:`${this.id}-mean`,source:`
@group(0) @binding(0) var<storage, read> countValues: array<u32>;
@group(0) @binding(1) var<storage, read> sumValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> meanValues: array<f32>;

@compute @workgroup_size(1)
fn main() {
  let count = countValues[${n(this.count)}u];
  let sum = sumValues[${n(this.sum)}u];
  meanValues[${n(this.mean)}u] = select(0.0, sum / f32(max(count, 1u)), count > 0u);
}`,shaderLayout:{bindings:[{name:`countValues`,type:`read-only-storage`,group:0,location:0},{name:`sumValues`,type:`read-only-storage`,group:0,location:1},{name:`meanValues`,type:`storage`,group:0,location:2}]}});return{encode:({computePass:e,getBuffer:t})=>{let n={countValues:r(this.count,t),sumValues:r(this.sum,t),meanValues:r(this.mean,t)};i.dispatch(e,{bindings:n,x:1})},destroy:()=>i.destroy()}}})}};export{d as t};