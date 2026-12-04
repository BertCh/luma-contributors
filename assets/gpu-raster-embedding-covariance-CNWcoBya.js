import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./compensated-sum-wgsl-BN0GHFR_.js";import{a as r}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as a,_ as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as s,s as c,t as l}from"./raster-kernel-utils-DFXVd3el.js";import{t as u}from"./raster-embedding-usable-mask-D_UUaaxo.js";import{t as d}from"./embedding-centering-CKs_eMLA.js";import{c as f,l as p}from"./raster-embedding-common-D8pfdFa1.js";var m=class{props;id;rangeCount;constructor(t){this.props=t,t={...t,output:{...t.output}},this.props=t;let n=t.id??`raster-embedding-covariance`;this.id=n;let{pixelCount:r,dimensions:i,output:a}=t;f(n,r,i),this.rangeCount=t.rangeCount??Math.min(256,r),o(n,`rangeCount`,this.rangeCount,1,256),p(n,`vectors`,t.vectors,r,i,t.mask),e(n,a.mean.length===i&&a.covariance.length===i*i&&(!a.usableCount||a.usableCount.length===1),`output.mean must hold dimensions entries, output.covariance dimensions squared and output.usableCount one`),c(n,this.getInputs(),this.getOutputs(),[{inputs:[],outputs:[a.mean,...a.usableCount?[a.usableCount]:[]]},{inputs:[],outputs:[a.covariance,...a.usableCount?[a.usableCount]:[]]}])}getInputs(){let{vectors:e,mask:t}=this.props;return[e,...t?[t]:[]]}getOutputs(){let{mean:e,covariance:t,usableCount:n}=this.props.output;return[e,t,...n?[n]:[]]}getCommandNodes(e){let{id:c,props:f,rangeCount:p}=this,{pixelCount:m,dimensions:h,output:g}=f;r(e,c,{vectors:f.vectors,mask:f.mask,"output.mean":g.mean,"output.covariance":g.covariance,"output.usableCount":g.usableCount});for(let[t,n]of Object.entries({"usable scratch":m,"partialSums scratch":p*h*4,"firstUsable scratch":p,"anchor scratch":h,"meanOffset scratch":h,"partialCounts scratch":p,"partialCovariance scratch":p*h*h,...g.usableCount?{}:{"usableCount scratch":1}})){let r=n*Uint32Array.BYTES_PER_ELEMENT;a(e.device,c,t,r,`reduce pixelCount, dimensions or rangeCount`),o(c,`${t} byteLength`,r,1,e.device.limits.maxBufferSize)}let _=`GPURasterEmbeddingCovariance`,v=Math.ceil(m/p),{usable:y,node:b}=u(e,{id:c,operation:_,pixelCount:m,dimensions:h,vectors:f.vectors,mask:f.mask}),x=t(e,`${c}-first-usable`,`uint32`,p),S=t(e,`${c}-anchor`,`float32`,h),C=t(e,`${c}-mean-offset`,`float32`,h),w=t(e,`${c}-partial-sums`,`float32`,p*h*4),T=t(e,`${c}-partial-counts`,`uint32`,p),E=t(e,`${c}-partial-covariance`,`float32`,p*h*h),D=g.mean,O=g.usableCount??t(e,`${c}-usable-count`,`uint32`,1),k=`let rangeStart = range * ${v}u;
let rangeEnd = min(rangeStart + ${v}u, ${m}u);`;return[b,i(e,{id:`${c}-first-usable`,operation:_,variant:`first-usable`,invocationCount:p,workgroupSize:64,bindings:[s(`usable`,y),s(`firstUsable`,x,!0)],body:`let range = index;
${k}
var first = 0xffffffffu;
for (var pixel = rangeStart; pixel < rangeEnd; pixel++) {
  if (usable[usableOffset + pixel] != 0u) { first = pixel; break; }
}
firstUsable[firstUsableOffset + index] = first;`}),i(e,{id:`${c}-anchor`,operation:_,variant:`anchor`,invocationCount:h,workgroupSize:64,bindings:[s(`vectors`,f.vectors),s(`firstUsable`,x),s(`anchor`,S,!0)],body:`var first = 0xffffffffu;
for (var range = 0u; range < ${p}u; range++) {
  first = min(first, firstUsable[firstUsableOffset + range]);
}
var value = 0.0;
if (first != 0xffffffffu) { value = vectors[vectorsOffset + first * ${h}u + index]; }
anchor[anchorOffset + index] = value;`}),i(e,{id:`${c}-partial-sums`,operation:_,variant:`partial-sums`,declarations:n,invocationCount:p*h,workgroupSize:64,bindings:[s(`vectors`,f.vectors),s(`usable`,y),s(`anchor`,S),s(`partialSums`,w,!0),s(`partialCounts`,T,!0)],body:`let range = index / ${h}u;
let band = index % ${h}u;
${k}
var total = vec2<f32>(0.0);
var rawTotal = vec2<f32>(0.0);
var count = 0u;
for (var pixel = rangeStart; pixel < rangeEnd; pixel++) {
  if (usable[usableOffset + pixel] != 0u) {
    let value = vectors[vectorsOffset + pixel * ${h}u + band];
    total = addCompensatedValue(total, value - anchor[anchorOffset + band]);
    rawTotal = addCompensatedValue(rawTotal, value);
    count++;
  }
}
partialSums[partialSumsOffset + index * 4u] = total.x;
partialSums[partialSumsOffset + index * 4u + 1u] = total.y;
partialSums[partialSumsOffset + index * 4u + 2u] = rawTotal.x;
partialSums[partialSumsOffset + index * 4u + 3u] = rawTotal.y;
if (band == 0u) { partialCounts[partialCountsOffset + range] = count; }`}),i(e,{id:`${c}-mean`,operation:_,variant:`mean`,invocationCount:h,workgroupSize:64,declarations:`${l}\n${n}`,bindings:[s(`partialSums`,w),s(`partialCounts`,T),s(`meanOffsetValues`,C,!0),s(`mean`,D,!0),s(`usableCount`,O,!0)],body:`var total = vec2<f32>(0.0);
var rawTotal = vec2<f32>(0.0);
var count = 0u;
for (var range = 0u; range < ${p}u; range++) {
  let position = partialSumsOffset + (range * ${h}u + index) * 4u;
  total = addCompensatedValue(total, partialSums[position]);
  total = addCompensatedValue(total, partialSums[position + 1u]);
  rawTotal = addCompensatedValue(rawTotal, partialSums[position + 2u]);
  rawTotal = addCompensatedValue(rawTotal, partialSums[position + 3u]);
  count += partialCounts[partialCountsOffset + range];
}
let offset = select(missing(), getCompensated(total) / f32(count), count > 0u);
meanOffsetValues[meanOffsetValuesOffset + index] = offset;
mean[meanOffset + index] = select(missing(), getCompensated(rawTotal) / f32(count), count > 0u);
if (index == 0u) { usableCount[usableCountOffset] = count; }`}),i(e,{id:`${c}-partial-covariance`,operation:_,variant:`partial-covariance`,declarations:d,invocationCount:p*h*h,workgroupSize:64,bindings:[s(`vectors`,f.vectors),s(`usable`,y),s(`anchor`,S),s(`meanOffsetValues`,C),s(`partialCovariance`,E,!0)],body:`let range = index / ${h*h}u;
let pair = index % ${h*h}u;
let row = pair / ${h}u;
let column = pair % ${h}u;
${k}
var total = 0.0;
// Only the upper triangle is computed; the reduction mirrors it.
if (column >= row) {
  let rowMean = meanOffsetValues[meanOffsetValuesOffset + row];
  let columnMean = meanOffsetValues[meanOffsetValuesOffset + column];
  for (var pixel = rangeStart; pixel < rangeEnd; pixel++) {
    if (usable[usableOffset + pixel] != 0u) {
      total += (getEmbeddingAnchorDifference(vectors[vectorsOffset + pixel * ${h}u + row], anchor[anchorOffset + row]) - rowMean) *
        (getEmbeddingAnchorDifference(vectors[vectorsOffset + pixel * ${h}u + column], anchor[anchorOffset + column]) - columnMean);
    }
  }
}
partialCovariance[partialCovarianceOffset + index] = total;`}),i(e,{id:`${c}-covariance`,operation:_,variant:`covariance`,invocationCount:h*h,workgroupSize:64,declarations:l,bindings:[s(`partialCovariance`,E),s(`usableCount`,O,!0),s(`covariance`,g.covariance,!0)],body:`let row = min(index / ${h}u, index % ${h}u);
let column = max(index / ${h}u, index % ${h}u);
var total = 0.0;
for (var range = 0u; range < ${p}u; range++) {
  total += partialCovariance[partialCovarianceOffset + range * ${h*h}u + row * ${h}u + column];
}
let count = usableCount[usableCountOffset];
covariance[covarianceOffset + index] = select(missing(), total / f32(count - 1u), count > 1u);`})]}};export{m as t};