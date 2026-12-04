import{n as e}from"./gpu-command-dispatch-metadata-DJKMHSaj.js";import{f as t,o as n}from"./analysis-validation-error-CvcPbFHS.js";import{i as r,n as i,t as a}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as o,g as s,m as c,v as l,y as u}from"./construction-snapshot-DoJVhTks.js";import{t as d}from"./graph-vector-view-utils-yrbf6rx_.js";import{t as f}from"./gpu-subgroup-utils-QYBHgloD.js";var p=256,m=[`uint32`,`sint32`,`float32`];function h(e){return f(e,{requiresSubgroupId:!0})}var g=class{id;input;mask;output;operation;constructor(e){this.id=e.id??`gpu-reduction`,this.input=e.input,this.mask=e.mask,this.output=e.output,this.operation=e.operation;for(let[e,n]of y(this.input).entries()){let r=this.input instanceof t?` input chunk ${e}`:` input`;if(u(n,m,`${this.id}${r}`),n.format!==this.input.format)throw Error(`${this.id}${r} format must match the input format`)}if(u(this.output,m,`${this.id} output`),this.input.format!==this.output.format)throw Error(`${this.id} input and output formats must match`);if(![`sum`,`min`,`max`,`extent`].includes(this.operation))throw Error(`${this.id} operation must be sum, min, max, or extent`);let n=this.operation===`extent`?2:1;if(this.output.length!==n)throw Error(`${this.id} ${this.operation} output must contain ${n} row(s)`);if(y(this.input).some(e=>e.buffer===this.output.buffer))throw Error(`${this.id} inputs and output must use separate buffers`);if(this.mask){for(let[e,t]of b(this.mask).entries())if(l(t,`${this.id} mask chunk ${e}`),t.buffer===this.output.buffer)throw Error(`${this.id} mask and output must use separate buffers`);if(this.input.length!==this.mask.length)throw Error(`${this.id} input and mask lengths must match`)}}getCommandNodes(e){let t=[],n=y(this.input),r=this.mask?b(this.mask):void 0;if(n.some(t=>t.buffer.graph!==e)||r?.some(t=>t.buffer.graph!==e)||this.output.buffer.graph!==e)throw Error(`${this.id} views must belong to the target graph`);if(this.mask){let t=d(e,[this.input,this.mask]);n=t.map(([e])=>e),r=t.map(([,e])=>e)}let i=n.map((e,t)=>({input:e,mask:r?.[t]})).filter(({input:e})=>e.length>0);if(i.length===0)return t.push(...D(e,this.id,this.output)),t;let a=this.operation===`extent`?2:1,s=this.operation!==`sum`&&(this.input.format===`float32`||!!this.mask),c;if(i.length===1)c=_(e,{id:this.id,format:this.input.format,operation:this.operation,inputValues:i[0].input,inputValidity:i[0].mask,inputLength:i[0].input.length,valuesPerRow:a,firstLevel:!0,needsValidity:s}),t.push(...c.nodes);else{let n=o(e,`${this.id}-chunk-values`,this.input.format,i.length*a),r=s?o(e,`${this.id}-chunk-validity`,`uint32`,i.length):void 0;i.forEach(({input:i,mask:o},c)=>{t.push(..._(e,{id:`${this.id}-chunk-${c}`,format:this.input.format,operation:this.operation,inputValues:i,inputValidity:o,inputLength:i.length,valuesPerRow:a,firstLevel:!0,needsValidity:s,finalValues:v(e,n,c*a,a),finalValidity:r?v(e,r,c,1):void 0}).nodes)}),c=_(e,{id:`${this.id}-merge`,format:this.input.format,operation:this.operation,inputValues:n,inputValidity:r,inputLength:i.length,valuesPerRow:a,firstLevel:!1,needsValidity:s}),t.push(...c.nodes)}return t.push(...E(e,{id:`${this.id}-finalize`,format:this.input.format,inputValues:c.values,inputValidity:c.validity,output:this.output,valuesPerRow:a})),t}};function _(e,t){let n=[],r=t.inputValues,i=t.inputValidity,a=t.inputLength,s=0;for(;a>1||s===0;){let c=Math.ceil(a/p),l=c===1,u=l&&t.finalValues?t.finalValues:o(e,`${t.id}-level-${s}-values`,t.format,c*t.valuesPerRow),d=t.needsValidity?l&&t.finalValidity?t.finalValidity:o(e,`${t.id}-level-${s}-validity`,`uint32`,c):void 0;n.push(...x(e,{id:`${t.id}-level-${s}`,format:t.format,operation:t.operation,inputValues:r,inputValidity:i,outputValues:u,outputValidity:d,inputLength:a,valuesPerRow:t.valuesPerRow,firstLevel:t.firstLevel&&s===0})),r=u,i=d,a=c,s++}return{values:r,validity:i,nodes:n}}function v(e,t,n,r){return e.createDataView(t.buffer,{format:t.format,length:r,byteOffset:t.byteOffset+n*t.rowByteLength})}function y(e){return e instanceof t?e.data:[e]}function b(e){return e instanceof t?e.data:[e]}function x(e,t){let n=[],r=a(`GPUReduction`,t.inputLength,p,e.device.limits.maxComputeWorkgroupsPerDimension),o=k(t.format),c=A(t.format),l=t.operation===`sum`,u=t.operation===`extent`,d=t.inputValidity?`@group(0) @binding(1) var<storage, read> inputValidity: array<u32>;`:``,f=t.inputValidity?2:1,m=f+1,g=`value = inputValues[INPUT_OFFSET + index];
    secondValue = value;
    valid = select(0u, 1u, ${t.format===`float32`?`value == value && abs(value) <= 3.402823466e+38`:`true`});${t.firstLevel&&t.inputValidity&&t.format===`float32`&&l?`
    if (valid == 0u) { value = 0.0; secondValue = 0.0; }`:``}`,_=t.firstLevel?t.inputValidity?`if (inputValidity[VALIDITY_OFFSET + index] != 0u) {
      ${g}
    }`:g:`value = inputValues[INPUT_OFFSET + index * VALUES_PER_ROW];
    secondValue = inputValues[INPUT_OFFSET + index * VALUES_PER_ROW + ${u?`1u`:`0u`}];
    ${t.inputValidity?`valid = inputValidity[VALIDITY_OFFSET + index];`:`valid = 1u;`}`,v=l?`firstScratch[lane] = firstScratch[lane] + firstScratch[lane + stride];`:`let rightValid = validityScratch[lane + stride];
      if (rightValid != 0u) {
        if (validityScratch[lane] == 0u) {
          firstScratch[lane] = firstScratch[lane + stride];
          secondScratch[lane] = secondScratch[lane + stride];
        } else {
          firstScratch[lane] = ${t.operation===`max`?`max`:`min`}(firstScratch[lane], firstScratch[lane + stride]);
          secondScratch[lane] = ${u||t.operation===`max`?`max`:`min`}(secondScratch[lane], secondScratch[lane + stride]);
        }
        validityScratch[lane] = 1u;
      }`,y=h(e.device),b=y===`subgroups`?C({format:t.format,operation:t.operation,combine:v}):S(v),x=`
${y===`subgroups`?`enable subgroups;
requires subgroup_id;`:``}
const ELEMENT_COUNT: u32 = ${t.inputLength}u;
const VALUES_PER_ROW: u32 = ${t.valuesPerRow}u;
const INPUT_OFFSET: u32 = ${s(t.inputValues)}u;
${t.inputValidity?`const VALIDITY_OFFSET: u32 = ${s(t.inputValidity)}u;`:``}
const OUTPUT_OFFSET: u32 = ${s(t.outputValues)}u;
${t.outputValidity?`const OUTPUT_VALIDITY_OFFSET: u32 = ${s(t.outputValidity)}u;`:``}
@group(0) @binding(0) var<storage, read> inputValues: array<${o}>;
${d}
@group(0) @binding(${f}) var<storage, read_write> outputValues: array<${o}>;
${t.outputValidity?`@group(0) @binding(${m}) var<storage, read_write> outputValidity: array<u32>;`:``}
var<workgroup> firstScratch: array<${o}, ${p}>;
var<workgroup> secondScratch: array<${o}, ${p}>;
var<workgroup> validityScratch: array<u32, ${p}>;

@compute @workgroup_size(${p}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  ${y===`subgroups`?`@builtin(subgroup_invocation_id) subgroupInvocationId: u32,
  @builtin(subgroup_size) subgroupSize: u32,
  @builtin(subgroup_id) subgroupId: u32,`:``}
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${i(r,p)}
  if (workgroupIndex >= ${Math.ceil(t.inputLength/p)}u) {
    return;
  }
  let lane = localInvocationIndex;
  var value = ${c};
  var secondValue = ${c};
  var valid = 0u;
  if (index < ELEMENT_COUNT) {
    ${_}
  }
  ${b}
  if (lane == 0u) {
    outputValues[OUTPUT_OFFSET + workgroupIndex * VALUES_PER_ROW] = firstScratch[0];
    ${u?`outputValues[OUTPUT_OFFSET + workgroupIndex * VALUES_PER_ROW + 1u] = secondScratch[0];`:``}
    ${t.outputValidity?`outputValidity[OUTPUT_VALIDITY_OFFSET + workgroupIndex] = validityScratch[0];`:``}
  }
}`,w=[{buffer:t.inputValues,usage:`storage-read`},...t.inputValidity?[{buffer:t.inputValidity,usage:`storage-read`}]:[],{buffer:t.outputValues,usage:`storage-write`},...t.outputValidity?[{buffer:t.outputValidity,usage:`storage-write`}]:[]],T={inputValues:t.inputValues};return t.inputValidity&&(T.inputValidity=t.inputValidity),T.outputValues=t.outputValues,t.outputValidity&&(T.outputValidity=t.outputValidity),n.push(...O(e,{id:t.id,source:x,resources:w,bindings:T,dispatchLayout:r})),n}function S(e){return`firstScratch[lane] = value;
  secondScratch[lane] = secondValue;
  validityScratch[lane] = valid;
  workgroupBarrier();
  var stride = ${p/2}u;
  loop {
    if (lane < stride) {
      ${e}
    }
    workgroupBarrier();
    if (stride == 1u) { break; }
    stride = stride / 2u;
  }`}function C(e){return`let subgroupValid = subgroupMax(valid);
  let subgroupFirst = ${w(e.format,e.operation===`extent`?`min`:e.operation,`value`,`valid`)};
  let subgroupSecond = ${w(e.format,e.operation===`extent`?`max`:e.operation,`secondValue`,`valid`)};
  if (subgroupInvocationId == 0u) {
    firstScratch[subgroupId] = subgroupFirst;
    secondScratch[subgroupId] = subgroupSecond;
    validityScratch[subgroupId] = subgroupValid;
  }
  workgroupBarrier();
  let subgroupCount = ${p}u / subgroupSize;
  if (subgroupCount > 1u) {
    var stride = subgroupCount / 2u;
    loop {
      if (lane < stride) {
        ${e.combine}
      }
      workgroupBarrier();
      if (stride == 1u) { break; }
      stride = stride / 2u;
    }
  }`}function w(e,t,n,r){if(t===`sum`)return`subgroupAdd(${n})`;let i=T(e,t);return`${t===`min`?`subgroupMin`:`subgroupMax`}(select(${i}, ${n}, ${r} != 0u))`}function T(e,t){return e===`uint32`?t===`min`?`4294967295u`:`0u`:e===`sint32`?t===`min`?`2147483647`:`(-2147483647 - 1)`:t===`min`?`3.402823466e+38`:`-3.402823466e+38`}function E(e,t){let n=[],r=k(t.format),i=A(t.format),a=Array.from({length:t.valuesPerRow},(e,n)=>{let r=`inputValues[INPUT_OFFSET + ${n}u]`;return`outputValues[OUTPUT_OFFSET + ${n}u] = ${t.inputValidity?`select(${i}, ${r}, valid)`:r};`}).join(`
  `),o=`
const INPUT_OFFSET: u32 = ${s(t.inputValues)}u;
const OUTPUT_OFFSET: u32 = ${s(t.output)}u;
${t.inputValidity?`const VALIDITY_OFFSET: u32 = ${s(t.inputValidity)}u;`:``}
@group(0) @binding(0) var<storage, read> inputValues: array<${r}>;
${t.inputValidity?`@group(0) @binding(1) var<storage, read> inputValidity: array<u32>;`:``}
@group(0) @binding(${t.inputValidity?2:1}) var<storage, read_write> outputValues: array<${r}>;
@compute @workgroup_size(1) fn main() {
  ${t.inputValidity?`let valid = inputValidity[VALIDITY_OFFSET] != 0u;`:``}
  ${a}
}`;return n.push(...O(e,{id:t.id,source:o,resources:[{buffer:t.inputValues,usage:`storage-read`},...t.inputValidity?[{buffer:t.inputValidity,usage:`storage-read`}]:[],{buffer:t.output,usage:`storage-write`}],bindings:{inputValues:t.inputValues,...t.inputValidity?{inputValidity:t.inputValidity}:{},outputValues:t.output},dispatchCount:1})),n}function D(e,t,n){let r=[],i=`${t}-clear`,a=k(n.format),o=A(n.format);return r.push(...O(e,{id:i,source:`const OUTPUT_OFFSET: u32 = ${s(n)}u;
@group(0) @binding(0) var<storage, read_write> outputValues: array<${a}>;
@compute @workgroup_size(1) fn main() {
  for (var index = 0u; index < ${n.length}u; index++) { outputValues[OUTPUT_OFFSET + index] = ${o}; }
}`,resources:[{buffer:n,usage:`storage-write`}],bindings:{outputValues:n},dispatchCount:1})),r}function O(t,i){let{x:a,y:o,z:s}=i.dispatchLayout??{x:i.dispatchCount??1,y:1,z:1},l=n({id:i.id,resources:i.resources,compile:({device:e})=>{let t=Object.keys(i.bindings),n=new r(e,{id:i.id,source:i.source,shaderLayout:{bindings:t.map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:t})=>{let r={};for(let[e,n]of Object.entries(i.bindings))r[e]=c(n,t);n.dispatch(e,{bindings:r,x:a,y:o,z:s})},destroy:()=>n.destroy()}}});return[e(l,[a,o,s])]}function k(e){return e===`uint32`?`u32`:e===`sint32`?`i32`:`f32`}function A(e){return e===`uint32`?`0u`:e===`sint32`?`0`:`0.0`}export{g as t};