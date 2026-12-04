import{g as e}from"./construction-snapshot-DoJVhTks.js";import{a as t,c as n,i as r,n as i,o as a,r as o,s,t as c}from"./gpu-dense-utils-Ca3QJUZP.js";var l=class{id;left;right;output;m;k;n;constructor(e){this.id=e.id??`gpu-matmul`,this.left=e.left,this.right=e.right,this.output=e.output,this.m=e.m,this.k=e.k,this.n=e.n,a([this.m,this.k,this.n],[this.m*this.k,this.k*this.n,this.m*this.n]),n(this.left,this.m*this.k,this.id),n(this.right,this.k*this.n,this.id),n(this.output,this.m*this.n,this.id),s([this.left,this.right],this.output)}getCommandNodes(e){let t=o(e,this.left,this.m*this.k),n=o(e,this.right,this.k*this.n),a=o(e,this.output,this.m*this.n),s=[];for(let o of a){if(!this.k){s.push(i(e,`${this.id}-zero-${s.length}`,`GPUMatMul`,o.data));continue}let a=Math.floor(o.offset/this.n),l=Math.ceil((o.offset+o.length)/this.n)-a,d=Math.ceil(this.n/16),f=Math.ceil(l/16)*d,p=r(e,f),m=!1;for(let r of t)for(let t of n)s.push(c(e,{id:`${this.id}-${s.length}`,operation:`GPUMatMul`,inputs:{leftValues:r.data,rightValues:t.data},output:o.data,dispatch:p,accumulate:m,tiled:!0,source:u(this,r,t,o,a,l,d,f,p,m)})),m=!0}return s}};function u(n,r,i,a,o,s,c,l,u,d){return`@group(0) @binding(0) var<storage, read> leftValues: array<f32>;
@group(0) @binding(1) var<storage, read> rightValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<f32>;
var<workgroup> leftTile: array<array<f32, 16>, 16>;
var<workgroup> rightTile: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_id) localId: vec3u) {
  ${t(u)}
  if (workgroupIndex >= ${l}u) {
    return;
  }
  let relativeRow = (workgroupIndex / ${c}u) * 16u + localId.y;
  let row = ${o}u + relativeRow;
  let column = (workgroupIndex % ${c}u) * 16u + localId.x;
  var sum = 0.0;
  for (var tileStart = 0u; tileStart < ${n.k}u; tileStart += 16u) {
    let leftColumn = tileStart + localId.x;
    let rightRow = tileStart + localId.y;
    let leftIndex = row * ${n.k}u + leftColumn;
    let rightIndex = rightRow * ${n.n}u + column;
    leftTile[localId.y][localId.x] = 0.0;
    rightTile[localId.y][localId.x] = 0.0;
    if (relativeRow < ${s}u && leftColumn < ${n.k}u &&
        leftIndex >= ${r.offset}u && leftIndex - ${r.offset}u < ${r.length}u) {
      leftTile[localId.y][localId.x] = leftValues[${e(r.data)}u + leftIndex - ${r.offset}u];
    }
    if (rightRow < ${n.k}u && column < ${n.n}u &&
        rightIndex >= ${i.offset}u && rightIndex - ${i.offset}u < ${i.length}u) {
      rightTile[localId.y][localId.x] = rightValues[${e(i.data)}u + rightIndex - ${i.offset}u];
    }
    workgroupBarrier();
    for (var inner = 0u; inner < 16u; inner++) {
      let leftElement = row * ${n.k}u + tileStart + inner;
      let rightElement = (tileStart + inner) * ${n.n}u + column;
      // Missing chunk contributions are absent, not zero times a potentially non-finite value.
      if (relativeRow < ${s}u && column < ${n.n}u && tileStart + inner < ${n.k}u &&
          leftElement >= ${r.offset}u && leftElement - ${r.offset}u < ${r.length}u &&
          rightElement >= ${i.offset}u && rightElement - ${i.offset}u < ${i.length}u) {
        sum += leftTile[localId.y][inner] * rightTile[inner][localId.x];
      }
    }
    workgroupBarrier();
  }
  let outputIndex = row * ${n.n}u + column;
  if (relativeRow < ${s}u && column < ${n.n}u &&
      outputIndex >= ${a.offset}u && outputIndex - ${a.offset}u < ${a.length}u) {
    outputValues[${e(a.data)}u + outputIndex - ${a.offset}u] ${d?`+=`:`=`} sum;
  }
}`}export{l as t};