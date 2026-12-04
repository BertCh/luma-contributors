import{o as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,r as n}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as r,m as i,v as a,y as o}from"./construction-snapshot-DoJVhTks.js";var s=256,c=[`uint32`,`sint32`,`float32`],l=class{id;input;segmentOffsets;output;operation;constructor(e){if(this.id=e.id??`gpu-segmented-reduction`,this.input=e.input,this.segmentOffsets=e.segmentOffsets,this.output=e.output,this.operation=e.operation,o(this.input,c,`${this.id} input`),a(this.segmentOffsets,`${this.id} segmentOffsets`),o(this.output,c,`${this.id} output`),this.input.format!==this.output.format)throw Error(`${this.id} input and output formats must match`);if(this.segmentOffsets.length!==this.output.length+1)throw Error(`${this.id} segmentOffsets length must equal output.length + 1`);if(![`sum`,`min`,`max`].includes(this.operation))throw Error(`${this.id} operation must be sum, min, or max`);if(this.output.buffer===this.input.buffer||this.output.buffer===this.segmentOffsets.buffer)throw Error(`${this.id} output must use a separate buffer`)}getCommandNodes(r){let a=[];for(let e of[this.input,this.segmentOffsets,this.output])if(e.buffer.graph!==r)throw Error(`${this.id} views must belong to target graph`);if(this.output.length===0)return a;let o=n(this.id,this.output.length,r.device.limits.maxComputeWorkgroupsPerDimension),c=u(this,o);return a.push(e({id:this.id,workload:{operation:`GPUSegmentedReduction`,commandCount:1,maximumWorkgroupCount:o.x*o.y*o.z,maximumInvocationCount:o.x*o.y*o.z*s,readByteLength:this.input.length*4+this.segmentOffsets.length*4,writeByteLength:this.output.length*4},resources:[{buffer:this.input,usage:`storage-read`},{buffer:this.segmentOffsets,usage:`storage-read`},{buffer:this.output,usage:`storage-write`}],compile:({device:e})=>{let n=new t(e,{id:this.id,source:c,shaderLayout:{bindings:[{name:`inputValues`,type:`read-only-storage`,group:0,location:0},{name:`segmentOffsets`,type:`read-only-storage`,group:0,location:1},{name:`outputValues`,type:`storage`,group:0,location:2}]}});return{encode:({computePass:e,getBuffer:t})=>{let r={inputValues:i(this.input,t),segmentOffsets:i(this.segmentOffsets,t),outputValues:i(this.output,t)};n.dispatch(e,{bindings:r,...o})},destroy:()=>n.destroy()}}})),a}};function u(e,t){let n=e.input.format===`uint32`?`u32`:e.input.format===`sint32`?`i32`:`f32`,i=e.operation===`sum`?n===`f32`?`0.0`:`0`:e.operation===`min`?n===`f32`?`3.402823466e+38`:n===`u32`?`0xffffffffu`:`2147483647`:n===`f32`?`-3.402823466e+38`:n===`u32`?`0u`:`-2147483648`,a=e.operation===`sum`?`a + b`:e.operation===`min`?`min(a, b)`:`max(a, b)`;return`const INPUT_OFFSET: u32 = ${r(e.input)}u;
const SEGMENT_OFFSET: u32 = ${r(e.segmentOffsets)}u;
const OUTPUT_OFFSET: u32 = ${r(e.output)}u;
@group(0) @binding(0) var<storage, read> inputValues: array<${n}>;
@group(0) @binding(1) var<storage, read> segmentOffsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<${n}>;
var<workgroup> scratch: array<${n}, ${s}>;
fn combine(a: ${n}, b: ${n}) -> ${n} { return ${a}; }
@compute @workgroup_size(${s})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lane: u32) {
  let segment = (wg.z * ${t.y}u + wg.y) * ${t.x}u + wg.x;
  if (segment >= ${e.output.length}u) { return; }
  let begin = min(segmentOffsets[SEGMENT_OFFSET + segment], ${e.input.length}u);
  let end = min(segmentOffsets[SEGMENT_OFFSET + segment + 1u], ${e.input.length}u);
  var value: ${n} = ${i};
  var i = begin + lane;
  loop {
    if (i >= end) { break; }
    value = combine(value, inputValues[INPUT_OFFSET + i]);
    i += ${s}u;
  }
  scratch[lane] = value;
  workgroupBarrier();
  var stride = ${s/2}u;
  loop {
    if (stride == 0u) { break; }
    if (lane < stride) { scratch[lane] = combine(scratch[lane], scratch[lane + stride]); }
    workgroupBarrier();
    stride = stride / 2u;
  }
  if (lane == 0u) {
    outputValues[OUTPUT_OFFSET + segment] = select(scratch[0], ${n}(0), begin >= end);
  }
}`}export{l as t};