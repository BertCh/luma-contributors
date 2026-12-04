import{d as e,g as t,y as n}from"./construction-snapshot-DoJVhTks.js";import{n as r,t as i}from"./graph-vector-view-utils-yrbf6rx_.js";import{p as a}from"./analysis-validation-error-CvcPbFHS.js";import{t as o}from"./gpu-gather-B0Pk5qPs.js";import{i as s,n as c,r as l,t as u}from"./gpu-chunk-utils-DgInFgjk.js";import{n as d}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as f}from"./gpu-subgroup-utils-QYBHgloD.js";function p(e){if(e.candidates.length===0)throw Error(`GPU strategy candidate list must not be empty`);let t={device:e.device,workload:e.workload},n=e.candidates.filter(e=>e.isSupported?.(t)??!0);if(n.length===0)throw Error(`no supported GPU strategy candidate`);if(e.preferredId){let r=n.find(t=>t.id===e.preferredId);if(!r)throw Error(`preferred GPU strategy "${e.preferredId}" is not supported`);return m(r,t)}let r=n[0],i=r.score(t);for(let e=1;e<n.length;e++){let a=n[e],o=a.score(t);o>i&&(r=a,i=o)}return m(r,t,i)}function m(e,t,n=e.score(t)){return Object.freeze({id:e.id,score:n,reason:e.reason(t),details:Object.freeze(e.createDetails(t))})}function h(e,t,n){if(!Number.isSafeInteger(t.rows)||t.rows<0)throw Error(`SpMV rows must be non-negative`);if(!Number.isSafeInteger(t.nonZeros)||t.nonZeros<0)throw Error(`SpMV nonZeros must be non-negative`);let r=t.nonZeros/Math.max(1,t.rows),i=t.statistics?.maxNonZerosPerRow,a=t.statistics?.shortRowFraction,o=f(e,{requiresSubgroupId:!0})===`subgroups`;return p({device:e,workload:t,preferredId:n,candidates:[{id:`scalar-row`,score:()=>r<=8?100:r<=16?60:10,reason:()=>`average row length ${r.toFixed(1)} favors one invocation per row`,createDetails:()=>({rowsPerWorkgroup:64,workgroupSize:64,workgroupsPerLongRow:1})},{id:`subgroup-row`,isSupported:()=>o,score:()=>r<=64&&(a===void 0||a<.9)?110:35,reason:()=>`subgroups available; medium CSR rows can reduce within a subgroup`,createDetails:()=>({rowsPerWorkgroup:1,workgroupSize:128,workgroupsPerLongRow:1})},{id:`workgroup-row`,score:()=>r>32&&(i===void 0||i<=2048)?100:50,reason:()=>`average row length ${r.toFixed(1)} favors cooperative row reduction`,createDetails:()=>({rowsPerWorkgroup:1,workgroupSize:256,workgroupsPerLongRow:1})},{id:`long-row`,score:()=>i!==void 0&&i>2048||r>1024?140:0,reason:()=>`very long rows favor multi-workgroup partial reduction`,createDetails:()=>({rowsPerWorkgroup:1,workgroupSize:256,workgroupsPerLongRow:4})}]})}var g=class{id;props;constructor(e){this.id=e.id??`gpu-adaptive-spmv`,this.props=e;for(let[t,i]of Object.entries({rowOffsets:e.rowOffsets,columnIndices:e.columnIndices,values:e.values,vector:e.vector,output:e.output})){for(let e of r(i))n(e,[t===`rowOffsets`||t===`columnIndices`?`uint32`:`float32`],`${this.id} ${t}`);if(i.length>4294967295)throw Error(`SpMV logical lengths must fit in uint32`)}if(e.rowOffsets.length!==e.output.length+1)throw Error(`${this.id} rowOffsets length must equal output.length + 1`);if(e.columnIndices.length!==e.values.length)throw Error(`${this.id} columnIndices and values must have equal length`);if(!Number.isSafeInteger(e.columns)||e.columns<0)throw Error(`${this.id} columns must be a non-negative integer`);if(e.vector.length!==e.columns)throw Error(`${this.id} vector length must equal columns`)}getStrategy(e){return h(e.device,{rows:this.props.output.length,nonZeros:this.props.values.length,statistics:this.props.statistics},this.props.strategy)}explain(e){let t=this.getStrategy(e);return Object.freeze({operation:`GPUSpMV`,strategy:t.id,score:t.score,reason:t.reason,...t.details})}getCommandNodes(n){let{rowOffsets:f,columnIndices:p,values:m,vector:h,output:g}=this.props;if(s(n,[f,p,m,h],[g]),!g.length)return[];let v=[],y=this.getStrategy(n),b=y.id,x=y.details.workgroupSize,S=b===`long-row`?y.details.workgroupsPerLongRow:1,C=i(n,[l(n,f,0,g.length),l(n,f,1,g.length),g]),w=i(n,[p,m]),T=a(r(h)).filter(e=>e.length),E=n.device.limits.maxComputeWorkgroupsPerDimension,D=Math.min(4096,Math.floor(n.device.limits.maxStorageBufferBindingSize/(S*4)));if(D<1)throw Error(`SpMV count scratch must fit a storage binding`);let O=[];for(let e of C)for(let t=0;t<e[0].length;t+=D){let r=Math.min(D,e[0].length-t);O.push(e.map(e=>n.createDataView(e.buffer,{format:e.format,length:r,byteOffset:e.byteOffset+t*4})))}let k=O.map(([t],r)=>b===`long-row`?e(n,`${this.id}-rows-${r}-partials`,`float32`,t.length*S):void 0),A=T.length>1&&O.length*T.length>T.length+O.length,j=0,M=[];for(let[r,[i,a]]of w.entries()){let s;if(A){s=e(n,`${this.id}-gather-${r}`,`float32`,i.length);let t=new o({id:`${this.id}-gather-${r}`,source:h,indices:i,output:s}).getCommandNodes(n);for(let[e,n]of t.entries())v.push(e===0?{...n,dependsOn:[...n.dependsOn??[],...M]}:n)}let l=s?[{data:s,offset:0}]:T,f=[];for(let[e,[o,p,m]]of O.entries()){let h=o.length,g=k[e];for(let[f,y]of l.entries()){let l=r===0&&f===0,C=`${this.id}-rows-${e}-nonzeros-${r}-vector-${f}-${b}`,w=b===`scalar-row`?Math.ceil(h/x):h*S,T=c(w,E),D=g??m;if(v.push(u(n,{id:C,source:_({strategy:b,workgroupSize:x,parts:S,length:h,begins:o,ends:p,indices:i,matrixValues:a,vector:y.data,output:D,nonzeroStart:j,vectorStart:y.offset,initialize:l,dispatch:T,gathered:!!s,columns:this.props.columns}),inputs:{rowBegins:o,rowEnds:p,columnIndices:i,matrixValues:a,vectorValues:y.data},outputs:{[g?`rowPartials`:`outputValues`]:D},dispatch:T,workgroupSize:x})),g){let e=c(Math.ceil(h/64),E);v.push(u(n,{id:`${C}-finalize`,inputs:{rowPartials:g},outputs:{outputValues:m},dispatch:e,workgroupSize:64,source:`
@group(0) @binding(0) var<storage, read> rowPartials: array<f32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${d(e,64)}
  if (index >= ${h}u) { return; }
  var sum = 0.0;
  for (var part = 0u; part < ${S}u; part++) {
    sum += rowPartials[index * ${S}u + part];
  }
  outputValues[${t(m)}u + index] ${l?`=`:`+=`} sum;
}`}))}}l.length&&f.push(v[v.length-1].id)}M=f,j+=i.length}if(!w.length||!T.length)for(let[e,[r,,i]]of O.entries()){let a=c(Math.ceil(r.length/256),E);v.push(u(n,{id:`${this.id}-rows-${e}-clear`,outputs:{outputValues:i},dispatch:a,source:`
@group(0) @binding(0) var<storage, read_write> outputValues: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${d(a,256)}
  if (index < ${r.length}u) {
    outputValues[${t(i)}u + index] = 0.0;
  }
}`}))}return v}};function _(e){let{strategy:n,workgroupSize:r,parts:i,length:a,dispatch:o}=e,s=n===`subgroup-row`,c=n===`workgroup-row`||n===`long-row`,l=n===`long-row`,u=l?`rowPartials`:`outputValues`;return`
${s?`enable subgroups;
requires subgroup_id;`:``}
@group(0) @binding(0) var<storage, read> rowBegins: array<u32>;
@group(0) @binding(1) var<storage, read> rowEnds: array<u32>;
@group(0) @binding(2) var<storage, read> columnIndices: array<u32>;
@group(0) @binding(3) var<storage, read> matrixValues: array<f32>;
@group(0) @binding(4) var<storage, read> vectorValues: array<f32>;
@group(0) @binding(5) var<storage, read_write> ${u}: array<f32>;
${c?`var<workgroup> scratch: array<f32, ${r}>;`:``}
@compute @workgroup_size(${r}) fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32${s?`,
  @builtin(subgroup_id) subgroupId: u32,
  @builtin(subgroup_invocation_id) subgroupLane: u32,
  @builtin(subgroup_size) subgroupSize: u32`:``}
) {
  let workgroupIndex = (workgroupId.z * ${o.y}u + workgroupId.y) * ${o.x}u + workgroupId.x;
  ${n===`scalar-row`?`let row = workgroupIndex * ${r}u + localInvocationIndex;`:`let row = workgroupIndex / ${i}u;`}
  if (row >= ${a}u) { return; }
  ${s?`if (subgroupId != 0u) { return; }`:``}
  let begin = max(rowBegins[${t(e.begins)}u + row], ${e.nonzeroStart}u);
  let end = min(rowEnds[${t(e.ends)}u + row], ${e.nonzeroStart+e.indices.length}u);
  let part = workgroupIndex % ${i}u;
  let lane = ${s?`subgroupLane`:c?`localInvocationIndex`:`0u`};
  let stride = ${s?`subgroupSize`:`${c?r*i:1}u`};
  var sum = 0.0;
  // Test the lane offset before addition so an empty or final uint32 range cannot wrap.
  var localIndex = part * ${r}u + lane;
  loop {
    if (begin >= end || localIndex >= end - begin) { break; }
    let nonzero = begin - ${e.nonzeroStart}u + localIndex;
    let column = columnIndices[${t(e.indices)}u + nonzero];
    ${e.gathered?`if (column < ${e.columns}u) {
      sum += matrixValues[${t(e.matrixValues)}u + nonzero] * vectorValues[${t(e.vector)}u + nonzero];
    }`:`if (column >= ${e.vectorStart}u && column - ${e.vectorStart}u < ${e.vector.length}u) {
      sum += matrixValues[${t(e.matrixValues)}u + nonzero] * vectorValues[${t(e.vector)}u + column - ${e.vectorStart}u];
    }`}

    if (end - begin - localIndex <= stride) { break; }
    localIndex += stride;
  }
  ${s?`sum = subgroupAdd(sum);`:``}
  ${c?`scratch[lane] = sum;
  workgroupBarrier();
  for (var reductionStride = ${r/2}u; reductionStride > 0u; reductionStride /= 2u) {
    if (lane < reductionStride) { scratch[lane] += scratch[lane + reductionStride]; }
    workgroupBarrier();
  }
  sum = scratch[0];`:``}
  if (lane == 0u) {
    ${u}[${t(e.output)}u + row * ${i}u + ${l?`part`:`0u`}] ${l||e.initialize?`=`:`+=`} sum;
  }
}`}export{g as t};