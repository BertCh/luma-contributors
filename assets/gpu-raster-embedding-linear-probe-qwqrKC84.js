import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,j as n}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as r,t as i}from"./raster-kernel-utils-DFXVd3el.js";import{c as a,i as o,l as s,t as c}from"./raster-embedding-common-D8pfdFa1.js";import{a as l,i as u,n as d,r as f,t as p}from"./raster-embedding-chunks-DfCQJA0E.js";var m=class{props;id;chunks;estimatedCommandNodeCount;constructor(r){this.props=r,r={...r,output:{...r.output}},this.props=r;let i=r.id??`raster-embedding-linear-probe`;this.id=i;let{pixelCount:o,dimensions:u,output:d}=r;a(i,o,u,c,!1),t(i,`classCount`,r.classCount,1,64),s(i,`vectors`,r.vectors,o,u,r.mask),e(i,r.weights.length===r.classCount*u&&r.bias.length===r.classCount,`weights must hold classCount times dimensions entries and bias classCount`),e(i,d.labels.length===o&&(!d.confidence||d.confidence.length===o)&&(!d.probabilities||d.probabilities.length===o*r.classCount),`outputs must hold pixelCount entries (probabilities pixelCount times classCount)`),r.weights&&n(r.weights,[`float32`],`${i} weights`),r.bias&&n(r.bias,[`float32`],`${i} bias`);let p=this.getInputs(),m=this.getOutputs();this.chunks=f(i,o,{vectors:{view:r.vectors,format:`float32`,components:u},mask:{view:r.mask,format:`uint32`,components:1},"output.labels":{view:r.output.labels,format:`uint32`,components:1},"output.confidence":{view:r.output.confidence,format:`float32`,components:1},"output.probabilities":{view:r.output.probabilities,format:`float32`,components:r.classCount}},`vectors`,1),l(i,p,m,[{inputs:p,outputs:m}]),this.estimatedCommandNodeCount=1+this.chunks.filter(e=>e.pixelCount>0).length*1}getInputs(){let{vectors:e,mask:t,weights:n,bias:r}=this.props;return[e,n,r,...t?[t]:[]]}getOutputs(){let{labels:e,confidence:t,probabilities:n}=this.props.output;return[e,...t?[t]:[],...n?[n]:[]]}getCommandNodes(e){u(e,this.id,this.getInputs(),this.getOutputs(),this.estimatedCommandNodeCount-1,this.props,4+Number(!!this.props.mask)+Number(!!this.props.output.confidence)+Number(!!this.props.output.probabilities),this.chunks);let t=this.chunks.flatMap((t,n)=>t.pixelCount===0?[]:this.getChunkKernels(e,d(this.props,t),n));return p(e,this.id,t)}getChunkKernels(e,t,n){let a=`${this.id}-chunk-${n}`,{pixelCount:s,dimensions:c,classCount:l,output:u}=t;return[{id:a,operation:`GPURasterEmbeddingLinearProbe`,invocationCount:s,pixelCount:s,bindings:[r(`vectors`,t.vectors),r(`weights`,t.weights),r(`bias`,t.bias),...t.mask?[r(`mask`,t.mask)]:[],r(`labels`,u.labels,!0),...u.confidence?[r(`confidence`,u.confidence,!0)]:[],...u.probabilities?[r(`probabilities`,u.probabilities,!0)]:[]],declarations:i,body:`var isValid = ${t.mask?`mask[maskOffset + index] != 0u`:`true`};
for (var band = 0u; band < ${c}u; band++) {
  let value = vectors[vectorsOffset + index * ${c}u + band];
  if (!finite(value)) { isValid = false; }
}
if (!isValid) {
  labels[labelsOffset + index] = ${o}u;
  ${u.confidence?`confidence[confidenceOffset + index] = missing();`:``}
  ${u.probabilities?`for (var classIndex = 0u; classIndex < ${l}u; classIndex++) { probabilities[probabilitiesOffset + index * ${l}u + classIndex] = missing(); }`:``}
  return;
}
var logits: array<f32, ${l}>;
var best = 0u;
for (var classIndex = 0u; classIndex < ${l}u; classIndex++) {
  var logit = bias[biasOffset + classIndex];
  for (var band = 0u; band < ${c}u; band++) {
    logit += weights[weightsOffset + classIndex * ${c}u + band] * vectors[vectorsOffset + index * ${c}u + band];
  }
  logits[classIndex] = logit;
  if (logit > logits[best]) { best = classIndex; }
}
let largest = logits[best];
var total = 0.0;
for (var classIndex = 0u; classIndex < ${l}u; classIndex++) {
  logits[classIndex] = exp(logits[classIndex] - largest);
  total += logits[classIndex];
}
labels[labelsOffset + index] = best;
${u.confidence?`confidence[confidenceOffset + index] = logits[best] / total;`:``}
${u.probabilities?`for (var classIndex = 0u; classIndex < ${l}u; classIndex++) { probabilities[probabilitiesOffset + index * ${l}u + classIndex] = logits[classIndex] / total; }`:``}`}]}};export{m as t};