import{o as e,p as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{f as i,g as a,m as o,p as s,y as c}from"./construction-snapshot-DoJVhTks.js";import{n as l}from"./graph-vector-view-utils-yrbf6rx_.js";var u=class{id;input;output;rows;columns;stats;constructor(e){this.id=e.id??`gpu-transpose`,this.input=e.input,this.output=e.output,this.rows=e.rows,this.columns=e.columns,this.stats=d(e.rows,e.columns);for(let[e,t]of[[`input`,this.input],[`output`,this.output]])for(let n of l(t))c(n,[`uint32`,`sint32`,`float32`],`${this.id} ${e}`);if(this.output.format!==this.input.format)throw Error(`${this.id} input and output formats must match`);if(this.input.length<this.stats.elementCount)throw Error(`${this.id} input must contain at least rows * columns rows`);if(this.output.length<this.stats.elementCount)throw Error(`${this.id} output must contain at least rows * columns rows`);let t=new Set(l(this.input).map(e=>e.buffer)),n=l(this.output);if(n.some(e=>t.has(e.buffer)))throw Error(`${this.id} input and output must use separate buffers`);for(let[e,t]of n.entries())if(n.slice(0,e).some(e=>i(e,t)))throw Error(`${this.id} output chunks must not overlap`)}getCommandNodes(e){let n=[];if(g(e,this.input,`${this.id} input`),g(e,this.output,`${this.id} output`),this.stats.elementCount===0)return n;_(e.device,this.id);let r=s(e,this.input,this.stats.elementCount),i=s(e,this.output,this.stats.elementCount),a=t(l(r)).filter(e=>e.length),o=t(l(i)).filter(e=>e.length);for(let[t,r]of a.entries())for(let[i,s]of o.entries()){let c=y(r.offset,r.length,s.offset,s.length,this.rows,this.columns);if(!c)continue;let l=m(c.tileCount,e.device.limits.maxComputeWorkgroupsPerDimension);n.push(...p(e,{...this,id:a.length===1&&o.length===1?this.id:`${this.id}-input-${t}-output-${i}`,input:r.data,output:s.data},l,c))}return n}};function d(e,t){h(`rows`,e),h(`columns`,t);let n=e*t;if(!Number.isSafeInteger(n)||n>4294967295)throw Error(`GPUTranspose rows * columns must fit in a uint32 index range`);let r=Math.ceil(e/16),i=Math.ceil(t/16);return Object.freeze({rows:e,columns:t,elementCount:n,tileRowCount:r,tileColumnCount:i,tileCount:r*i,workgroupSize:Object.freeze([16,16,1])})}function f(e,t,n={inputOffset:0,outputOffset:0,tileRowOffset:0,tileColumnOffset:0,tileColumnCount:e.stats.tileColumnCount,tileCount:e.stats.tileCount,elementCount:e.stats.elementCount}){let r=n.inputOffset===0&&e.input.length>=e.stats.elementCount,i=n.outputOffset===0&&e.output.length>=e.stats.elementCount;return`const ROWS: u32 = ${e.rows}u;
const COLUMNS: u32 = ${e.columns}u;
const TILE_COLUMN_COUNT: u32 = ${n.tileColumnCount}u;
const INPUT_START: u32 = ${n.inputOffset}u;
const INPUT_LENGTH: u32 = ${e.input.length}u;
const OUTPUT_START: u32 = ${n.outputOffset}u;
const OUTPUT_LENGTH: u32 = ${e.output.length}u;
const INPUT_OFFSET: u32 = ${a(e.input)}u;
const OUTPUT_OFFSET: u32 = ${a(e.output)}u;

// Move raw words so signed zeros, NaN payloads, and integer bits survive unchanged.
@group(0) @binding(0) var<storage, read> inputValues: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<u32>;
var<workgroup> tile: array<array<u32, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_id) localIdentifier: vec3u
) {
  let tileIndex = (workgroupId.z * ${t.y}u + workgroupId.y) *
    ${t.x}u + workgroupId.x;
  if (tileIndex >= ${n.tileCount}u) { return; }
  let localTileRow = tileIndex / TILE_COLUMN_COUNT;
  let tileRow = localTileRow + ${n.tileRowOffset}u;
  let tileColumn = tileIndex - localTileRow * TILE_COLUMN_COUNT + ${n.tileColumnOffset}u;
  let inputRow = tileRow * 16u + localIdentifier.y;
  let inputColumn = tileColumn * 16u + localIdentifier.x;
  let inputIndex = inputRow * COLUMNS + inputColumn;
  let destinationIndex = inputColumn * ROWS + inputRow;
  if (inputRow < ROWS && inputColumn < COLUMNS
      ${r?``:`&& inputIndex >= INPUT_START && inputIndex - INPUT_START < INPUT_LENGTH`}
      ${i?``:`&& destinationIndex >= OUTPUT_START && destinationIndex - OUTPUT_START < OUTPUT_LENGTH`}) {
    tile[localIdentifier.y][localIdentifier.x] =
      inputValues[INPUT_OFFSET + inputIndex - INPUT_START];
  }
  workgroupBarrier();
  let outputRow = tileColumn * 16u + localIdentifier.y;
  let outputColumn = tileRow * 16u + localIdentifier.x;
  let outputIndex = outputRow * ROWS + outputColumn;
  let sourceIndex = outputColumn * COLUMNS + outputRow;
  if (outputRow < COLUMNS && outputColumn < ROWS
      ${i?``:`&& outputIndex >= OUTPUT_START && outputIndex - OUTPUT_START < OUTPUT_LENGTH`}
      ${r?``:`&& sourceIndex >= INPUT_START && sourceIndex - INPUT_START < INPUT_LENGTH`}) {
    outputValues[OUTPUT_OFFSET + outputIndex - OUTPUT_START] =
      tile[localIdentifier.x][localIdentifier.y];
  }
}`}function p(t,r,i,a){let s=[],c=f(r,i,a);return s.push(e({id:r.id,workload:{operation:`GPUTranspose`,commandCount:1,maximumWorkgroupCount:a.tileCount,maximumInvocationCount:a.tileCount*16*16,readByteLength:a.elementCount*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:a.elementCount*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:r.input,usage:`storage-read`},{buffer:r.output,usage:`storage-write`}],compile:({device:e})=>{let t=new n(e,{id:r.id,source:c,shaderLayout:{bindings:[{name:`inputValues`,type:`read-only-storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:n})=>{let a={inputValues:o(r.input,n),outputValues:o(r.output,n)};t.dispatch(e,{bindings:a,x:i.x,y:i.y,z:i.z})},destroy:()=>t.destroy()}}})),s}function m(e,t){return r(`GPUTranspose`,e*16*16,256,t)}function h(e,t){if(!Number.isSafeInteger(t)||t<0)throw Error(`GPUTranspose ${e} must be a non-negative safe integer`)}function g(e,t,n){if(l(t).some(t=>t.buffer.graph!==e))throw Error(`${n} belongs to a different GPUCommandGraph`)}function _(e,t){if(e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<16||e.limits.maxComputeWorkgroupSizeY<16)throw Error(`${t} requires 16 by 16 compute workgroups`)}function v(e,t,n){let r=Math.floor(e/n),i=Math.floor((e+t-1)/n),a=e%n,o=(e+t-1)%n+1;if(r===i)return[{rowStart:r,rowEnd:r+1,columnStart:a,columnEnd:o}];let s=[{rowStart:r,rowEnd:r+1,columnStart:a,columnEnd:n},{rowStart:i,rowEnd:i+1,columnStart:0,columnEnd:o}];return r+1<i&&s.push({rowStart:r+1,rowEnd:i,columnStart:0,columnEnd:n}),s}function y(e,t,n,r,i,a){let o=i,s=0,c=a,l=0,u=0;for(let d of v(e,t,a))for(let e of v(n,r,i)){let t=Math.max(d.rowStart,e.columnStart),n=Math.min(d.rowEnd,e.columnEnd),r=Math.max(d.columnStart,e.rowStart),i=Math.min(d.columnEnd,e.rowEnd);t>=n||r>=i||(u+=(n-t)*(i-r),o=Math.min(o,t),s=Math.max(s,n),c=Math.min(c,r),l=Math.max(l,i))}if(!u)return;let d=Math.floor(o/16),f=Math.floor(c/16),p=Math.ceil(l/16)-f;return{inputOffset:e,outputOffset:n,tileRowOffset:d,tileColumnOffset:f,tileColumnCount:p,tileCount:(Math.ceil(s/16)-d)*p,elementCount:u}}export{u as t};