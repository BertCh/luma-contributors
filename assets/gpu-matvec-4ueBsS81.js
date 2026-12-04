import{g as e}from"./construction-snapshot-DoJVhTks.js";import{a as t,c as n,i as r,n as i,o as a,r as o,s,t as c}from"./gpu-dense-utils-Ca3QJUZP.js";var l=class{id;matrix;vector;output;rows;columns;constructor(e){this.id=e.id??`gpu-matvec`,this.matrix=e.matrix,this.vector=e.vector,this.output=e.output,this.rows=e.rows,this.columns=e.columns,a([this.rows,this.columns],[this.rows*this.columns]),n(this.matrix,this.rows*this.columns,this.id),n(this.vector,this.columns,this.id),n(this.output,this.rows,this.id),s([this.matrix,this.vector],this.output)}getCommandNodes(e){let t=o(e,this.matrix,this.rows*this.columns),n=o(e,this.vector,this.columns),a=o(e,this.output,this.rows),s=[];for(let o of a){if(!this.columns){s.push(i(e,`${this.id}-zero-${s.length}`,`GPUMatVec`,o.data));continue}let a=r(e,o.length),l=!1;for(let r of t)for(let t of n)s.push(c(e,{id:`${this.id}-${s.length}`,operation:`GPUMatVec`,inputs:{matrixValues:r.data,vectorValues:t.data},output:o.data,dispatch:a,accumulate:l,source:u(this.columns,r,t,o,a,l)})),l=!0}return s}};function u(n,r,i,a,o,s){return`@group(0) @binding(0) var<storage, read> matrixValues: array<f32>;
@group(0) @binding(1) var<storage, read> vectorValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<f32>;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) lane: u32) {
  ${t(o)}
  if (workgroupIndex >= ${a.length}u) {
    return;
  }
  let row = ${a.offset}u + workgroupIndex;
  var sum = 0.0;
  for (var column = ${i.offset}u + lane; column < ${i.offset+i.length}u; column += 256u) {
    let matrixIndex = row * ${n}u + column;
    if (matrixIndex >= ${r.offset}u && matrixIndex - ${r.offset}u < ${r.length}u) {
      sum += matrixValues[${e(r.data)}u + matrixIndex - ${r.offset}u] *
        vectorValues[${e(i.data)}u + column - ${i.offset}u];
    }
  }
  partials[lane] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      partials[lane] += partials[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    outputValues[${e(a.data)}u + workgroupIndex] ${s?`+=`:`=`} partials[0];
  }
}`}export{l as t};