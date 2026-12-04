import{rt as e}from"./dist-DkmyNt-b.js";import{i as t}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as n,g as r,m as i}from"./construction-snapshot-DoJVhTks.js";import{f as a,h as o,n as s,o as c,r as l,u}from"./raster-utils-D69jkzq-.js";var d=64,f=32,p=class{id;width;height;input;output;outputValidity;converged;iterationCount;connectivity;maximumIterations;constructor(e){if(this.id=e.id??`gpu-raster-connected-components`,this.width=e.width,this.height=e.height,this.input=e.input,this.output=e.output,this.outputValidity=e.outputValidity,this.converged=e.converged,this.iterationCount=e.iterationCount,this.connectivity=e.connectivity??4,!Number.isSafeInteger(this.width)||this.width<=0||!Number.isSafeInteger(this.height)||this.height<=0)throw Error(`${this.id} dimensions must be positive safe integers`);let t=this.width*this.height;if(!Number.isSafeInteger(t)||t>4294967295)throw Error(`${this.id} pixel count and sparse component roots must fit in uint32`);if(this.maximumIterations=e.maximumIterations??Math.max(1,Math.ceil(Math.log2(t))+2),this.connectivity!==4&&this.connectivity!==8)throw Error(`${this.id} connectivity must be four or eight`);if(!Number.isSafeInteger(this.maximumIterations)||this.maximumIterations<1||this.maximumIterations>d)throw Error(`${this.id} maximum iterations must be an integer from one through 64`);if(this.input.storage.kind!==`buffer`||this.input.format!==`uint32`)throw Error(`${this.id} requires a buffer-backed uint32 foreground band`);if(this.input.scale!==void 0&&this.input.scale!==1||this.input.offset!==void 0&&this.input.offset!==0)throw Error(`${this.id} foreground masks require identity input calibration`);let n=u(this.input,this,`${this.id} input`);a(this.output,`uint32`,t,`${this.id} output labels`),o(this.outputValidity,t,`${this.id} output validity`),o(this.converged,1,`${this.id} convergence state`),this.iterationCount&&o(this.iterationCount,1,`${this.id} iteration count`);let r=this.getBorrowedViews();for(let[e,t]of r.entries()){if(t.buffer.graph!==n)throw Error(`${this.id} component inputs and outputs must belong to the same graph`);if(r.slice(e+1).some(e=>e.buffer===t.buffer))throw Error(`${this.id} component inputs and outputs must use separate buffers`)}}addToGraph(t){if(t.device.type!==`webgpu`)throw Error(`${this.id} connected-component labeling requires a WebGPU device`);for(let e of this.getBorrowedViews()){if(e.buffer.graph!==t)throw Error(`${this.id} resources must belong to the target graph`);s(t.device,e,`${this.id} ${e.buffer.id}`)}let r=l(t.device,this.width,this.height,this.id),i=this.width*this.height,a=n(t,`${this.id}-parents`,`uint32`,i),o=n(t,`${this.id}-changed`,`uint32`,1),c=n(t,`${this.id}-active-dispatch`,`uint32`,3,e.STORAGE|e.INDIRECT);s(t.device,a,`${this.id} atomic component parents`),s(t.device,o,`${this.id} change state`),s(t.device,c,`${this.id} indirect command`),this.addInitializationPass(t,a,o,c,r);for(let e=0;e<this.maximumIterations;e++)this.addHookPass(t,a,o,c,e),this.addCompressionPass(t,a,o,c,e),this.addConvergencePass(t,o,c,e);this.addPublicationPass(t,a,r)}addInitializationPass(e,t,n,i,a){let o=[{name:`sourceValues`,view:this.input.storage.values,usage:`storage-read`},{name:`parentValues`,view:t,usage:`storage-write`},{name:`outputValidity`,view:this.outputValidity,usage:`storage-write`},{name:`convergenceValues`,view:this.converged,usage:`storage-write`},{name:`changeValues`,view:n,usage:`storage-write`},{name:`dispatchValues`,view:i,usage:`storage-write`}];this.input.validity&&o.push({name:`sourceValidity`,view:this.input.validity,usage:`storage-read`}),this.iterationCount&&o.push({name:`iterationValues`,view:this.iterationCount,usage:`storage-write`}),m(e,`${this.id}-initialize`,o,e=>{let o=this.input.validity,s=this.iterationCount,l=o?`@group(0) @binding(${e.get(`sourceValidity`)}) var<storage, read> sourceValidity: array<u32>;
const SOURCE_VALIDITY_OFFSET: u32 = ${r(o)}u;`:``,u=o?` && sourceValidity[SOURCE_VALIDITY_OFFSET + pixelIndex] != 0u`:``,d=this.input.noDataValue===void 0?``:` && rawSample != ${c(this.input.noDataValue,`uint32`)}`,f=s?`@group(0) @binding(${e.get(`iterationValues`)}) var<storage, read_write> iterationValues: array<u32>;
const ITERATION_OFFSET: u32 = ${r(s)}u;`:``,p=s?`iterationValues[ITERATION_OFFSET] = 0u;`:``;return`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const SOURCE_OFFSET: u32 = ${r(this.input.storage.values)}u;
const PARENT_OFFSET: u32 = ${r(t)}u;
const VALIDITY_OFFSET: u32 = ${r(this.outputValidity)}u;
const CONVERGENCE_OFFSET: u32 = ${r(this.converged)}u;
const CHANGED_OFFSET: u32 = ${r(n)}u;
const DISPATCH_OFFSET: u32 = ${r(i)}u;
@group(0) @binding(${e.get(`sourceValues`)}) var<storage, read> sourceValues: array<u32>;
@group(0) @binding(${e.get(`parentValues`)}) var<storage, read_write> parentValues: array<atomic<u32>>;
@group(0) @binding(${e.get(`outputValidity`)}) var<storage, read_write> outputValidity: array<u32>;
@group(0) @binding(${e.get(`convergenceValues`)}) var<storage, read_write> convergenceValues: array<u32>;
@group(0) @binding(${e.get(`changeValues`)}) var<storage, read_write> changeValues: array<atomic<u32>>;
@group(0) @binding(${e.get(`dispatchValues`)}) var<storage, read_write> dispatchValues: array<u32>;
${l}
${f}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let rawSample = sourceValues[SOURCE_OFFSET + pixelIndex];
  let observed = true${u}${d};
  let foreground = observed && rawSample != 0u;
  atomicStore(&parentValues[PARENT_OFFSET + pixelIndex], select(0u, pixelIndex + 1u, foreground));
  outputValidity[VALIDITY_OFFSET + pixelIndex] = select(0u, 1u, observed);
  if (pixelIndex == 0u) {
    convergenceValues[CONVERGENCE_OFFSET] = 0u;
    atomicStore(&changeValues[CHANGED_OFFSET], 0u);
    dispatchValues[DISPATCH_OFFSET] = ${a[0]}u;
    dispatchValues[DISPATCH_OFFSET + 1u] = ${a[1]}u;
    dispatchValues[DISPATCH_OFFSET + 2u] = 1u;
    ${p}
  }
}`},a)}addHookPass(e,t,n,i,a){m(e,`${this.id}-hook-${a}`,[{name:`parentValues`,view:t,usage:`storage-read-write`},{name:`changeValues`,view:n,usage:`storage-read-write`}],e=>`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const PARENT_OFFSET: u32 = ${r(t)}u;
const CHANGED_OFFSET: u32 = ${r(n)}u;
@group(0) @binding(${e.get(`parentValues`)}) var<storage, read_write> parentValues: array<atomic<u32>>;
@group(0) @binding(${e.get(`changeValues`)}) var<storage, read_write> changeValues: array<atomic<u32>>;

fn followRoot(label: u32) -> u32 {
  var root = label;
  for (var depth = 0u; depth < ${f}u; depth++) {
    let parent = atomicLoad(&parentValues[PARENT_OFFSET + root - 1u]);
    if (parent == root) { break; }
    root = parent;
  }
  return root;
}

fn connectPixels(firstIndex: u32, secondIndex: u32) {
  let firstLabel = atomicLoad(&parentValues[PARENT_OFFSET + firstIndex]);
  let secondLabel = atomicLoad(&parentValues[PARENT_OFFSET + secondIndex]);
  if (firstLabel == 0u || secondLabel == 0u) { return; }
  let firstRoot = followRoot(firstLabel);
  let secondRoot = followRoot(secondLabel);
  if (firstRoot == secondRoot) { return; }
  let lowerRoot = min(firstRoot, secondRoot);
  let higherRoot = max(firstRoot, secondRoot);
  let previousRoot = atomicMin(&parentValues[PARENT_OFFSET + higherRoot - 1u], lowerRoot);
  if (previousRoot > lowerRoot) {
    atomicOr(&changeValues[CHANGED_OFFSET], 1u);
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  if (atomicLoad(&parentValues[PARENT_OFFSET + pixelIndex]) == 0u) { return; }
  if (globalId.x > 0u) { connectPixels(pixelIndex, pixelIndex - 1u); }
  if (globalId.y > 0u) {
    connectPixels(pixelIndex, pixelIndex - WIDTH);
    ${this.connectivity===8?`if (globalId.x > 0u) { connectPixels(pixelIndex, pixelIndex - WIDTH - 1u); }`:``}
    ${this.connectivity===8?`if (globalId.x + 1u < WIDTH) { connectPixels(pixelIndex, pixelIndex - WIDTH + 1u); }`:``}
  }
}`,void 0,i)}addCompressionPass(e,t,n,i,a){m(e,`${this.id}-compress-${a}`,[{name:`parentValues`,view:t,usage:`storage-read-write`},{name:`changeValues`,view:n,usage:`storage-read-write`}],e=>`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const PARENT_OFFSET: u32 = ${r(t)}u;
const CHANGED_OFFSET: u32 = ${r(n)}u;
@group(0) @binding(${e.get(`parentValues`)}) var<storage, read_write> parentValues: array<atomic<u32>>;
@group(0) @binding(${e.get(`changeValues`)}) var<storage, read_write> changeValues: array<atomic<u32>>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let initialParent = atomicLoad(&parentValues[PARENT_OFFSET + pixelIndex]);
  if (initialParent == 0u) { return; }
  var root = initialParent;
  for (var depth = 0u; depth < ${f}u; depth++) {
    let parent = atomicLoad(&parentValues[PARENT_OFFSET + root - 1u]);
    if (parent == root) { break; }
    root = parent;
  }
  if (root < initialParent) {
    let previousRoot = atomicMin(&parentValues[PARENT_OFFSET + pixelIndex], root);
    if (previousRoot > root) {
      atomicOr(&changeValues[CHANGED_OFFSET], 1u);
    }
  }
}`,void 0,i)}addConvergencePass(e,t,n,i){let a=[{name:`changeValues`,view:t,usage:`storage-read-write`},{name:`dispatchValues`,view:n,usage:`storage-read-write`},{name:`convergenceValues`,view:this.converged,usage:`storage-read-write`}];this.iterationCount&&a.push({name:`iterationValues`,view:this.iterationCount,usage:`storage-read-write`}),m(e,`${this.id}-convergence-${i}`,a,e=>{let i=this.iterationCount,a=i?`@group(0) @binding(${e.get(`iterationValues`)}) var<storage, read_write> iterationValues: array<u32>;
const ITERATION_OFFSET: u32 = ${r(i)}u;`:``,o=i?`iterationValues[ITERATION_OFFSET] += 1u;`:``;return`
const CHANGED_OFFSET: u32 = ${r(t)}u;
const DISPATCH_OFFSET: u32 = ${r(n)}u;
const CONVERGENCE_OFFSET: u32 = ${r(this.converged)}u;
@group(0) @binding(${e.get(`changeValues`)}) var<storage, read_write> changeValues: array<atomic<u32>>;
@group(0) @binding(${e.get(`dispatchValues`)}) var<storage, read_write> dispatchValues: array<u32>;
@group(0) @binding(${e.get(`convergenceValues`)}) var<storage, read_write> convergenceValues: array<u32>;
${a}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x != 0u || globalId.y != 0u || dispatchValues[DISPATCH_OFFSET] == 0u) {
    return;
  }
  ${o}
  if (atomicLoad(&changeValues[CHANGED_OFFSET]) == 0u) {
    convergenceValues[CONVERGENCE_OFFSET] = 1u;
    dispatchValues[DISPATCH_OFFSET] = 0u;
    dispatchValues[DISPATCH_OFFSET + 1u] = 0u;
    dispatchValues[DISPATCH_OFFSET + 2u] = 0u;
  } else {
    atomicStore(&changeValues[CHANGED_OFFSET], 0u);
  }
}`},[1,1])}addPublicationPass(e,t,n){m(e,`${this.id}-publish`,[{name:`parentValues`,view:t,usage:`storage-read`},{name:`convergenceValues`,view:this.converged,usage:`storage-read`},{name:`outputLabels`,view:this.output,usage:`storage-write`},{name:`outputValidity`,view:this.outputValidity,usage:`storage-read-write`}],e=>`
const WIDTH: u32 = ${this.width}u;
const HEIGHT: u32 = ${this.height}u;
const PARENT_OFFSET: u32 = ${r(t)}u;
const CONVERGENCE_OFFSET: u32 = ${r(this.converged)}u;
const OUTPUT_OFFSET: u32 = ${r(this.output)}u;
const VALIDITY_OFFSET: u32 = ${r(this.outputValidity)}u;
@group(0) @binding(${e.get(`parentValues`)}) var<storage, read> parentValues: array<u32>;
@group(0) @binding(${e.get(`convergenceValues`)}) var<storage, read> convergenceValues: array<u32>;
@group(0) @binding(${e.get(`outputLabels`)}) var<storage, read_write> outputLabels: array<u32>;
@group(0) @binding(${e.get(`outputValidity`)}) var<storage, read_write> outputValidity: array<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  if (globalId.x >= WIDTH || globalId.y >= HEIGHT) { return; }
  let pixelIndex = globalId.y * WIDTH + globalId.x;
  let accepted = convergenceValues[CONVERGENCE_OFFSET] != 0u;
  outputLabels[OUTPUT_OFFSET + pixelIndex] =
    select(0u, parentValues[PARENT_OFFSET + pixelIndex], accepted);
  outputValidity[VALIDITY_OFFSET + pixelIndex] =
    select(0u, outputValidity[VALIDITY_OFFSET + pixelIndex], accepted);
}`,n)}getBorrowedViews(){return[this.input.storage.values,...this.input.validity?[this.input.validity]:[],this.output,this.outputValidity,this.converged,...this.iterationCount?[this.iterationCount]:[]]}};function m(e,n,r,a,o,c){if(r.length>e.device.limits.maxStorageBuffersPerShaderStage)throw Error(`${n} exceeds the device storage binding count`);let l=[],u=[],d=new Map;for(let[t,i]of r.entries()){if(i.view.buffer.graph!==e)throw Error(`${n} resources must belong to the target graph`);s(e.device,i.view,`${n} ${i.view.buffer.id}`),l.push({buffer:i.view,usage:i.usage}),u.push({name:i.name,type:i.usage===`storage-read`?`read-only-storage`:`storage`,group:0,location:t}),d.set(i.name,t)}c&&l.push({buffer:c.buffer,usage:`indirect`}),e.addComputePass({id:n,resources:l,compile:({device:e})=>{let s=new t(e,{id:n,source:a(d),shaderLayout:{bindings:u}});return{encode:({computePass:e,getBuffer:t})=>{let n={};for(let e of r)n[e.name]=i(e.view,t);let a=n;c?s.dispatchIndirect(e,{bindings:a,indirectBuffer:t(c.buffer),indirectOffset:c.byteOffset}):o&&s.dispatch(e,{bindings:a,x:o[0],y:o[1]})},destroy:()=>s.destroy()}}})}export{p as t};