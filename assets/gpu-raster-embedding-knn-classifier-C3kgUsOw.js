import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{C as n,_ as r,j as i,v as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as o}from"./scaled-quotient-wgsl-UDyhQag6.js";import{a as s,t as c}from"./raster-kernel-utils-DFXVd3el.js";import{c as l,i as u,l as d,n as f,t as p}from"./raster-embedding-common-D8pfdFa1.js";import{a as m,i as h,n as g,r as _,t as v}from"./raster-embedding-chunks-DfCQJA0E.js";var y=4096,b=f,x=class{props;id;chunks;estimatedCommandNodeCount;constructor(t){this.props=t;let n=t.id??`raster-embedding-knn-classifier`;this.id=n,e(n,t.metric===void 0||[`euclidean`,`cosine`].includes(t.metric),`metric must be one of euclidean, cosine`);let{pixelCount:o,dimensions:s,output:c}=t;l(n,o,s,p,!1),e(n,t.searchStructure===void 0||[`tiled`,`brute-force`].includes(t.searchStructure),`searchStructure must be tiled or brute-force`),e(n,t.trainingCount*s<=f,`trainingCount times dimensions must stay below 2^32`),r(n,`trainingCount`,t.trainingCount,1,t.searchStructure===`brute-force`?y:b),r(n,`classCount`,t.classCount,1,32),r(n,`neighborCount`,t.neighborCount,1,Math.min(16,t.trainingCount)),d(n,`vectors`,t.vectors,o,s,t.mask),e(n,t.trainingVectors.length===t.trainingCount*s&&t.trainingLabels.length===t.trainingCount,`trainingVectors must hold trainingCount times dimensions entries and trainingLabels trainingCount`),e(n,c.labels.length===o&&(!c.confidence||c.confidence.length===o)&&(!c.probabilities||c.probabilities.length===o*t.classCount),`outputs must hold pixelCount entries (probabilities pixelCount times classCount)`),t.trainingVectors&&i(t.trainingVectors,[`float32`],`${n} trainingVectors`),t.trainingLabels&&i(t.trainingLabels,[`uint32`],`${n} trainingLabels`),this.chunks=_(n,o,{vectors:{view:t.vectors,format:`float32`,components:s},mask:{view:t.mask,format:`uint32`,components:1},"output.labels":{view:t.output.labels,format:`uint32`,components:1},"output.confidence":{view:t.output.confidence,format:`float32`,components:1},"output.probabilities":{view:t.output.probabilities,format:`float32`,components:t.classCount}},`vectors`,1);let u=t.searchStructure===`brute-force`?1:Math.ceil(t.trainingCount/256)+1;m(n,this.getInputs(),this.getOutputs(),t.searchStructure===`brute-force`?void 0:[{inputs:[t.trainingLabels],outputs:this.getOutputs()}]),this.estimatedCommandNodeCount=1+this.chunks.filter(e=>e.pixelCount>0).length*u,a(n,this.estimatedCommandNodeCount)}getInputs(){let{vectors:e,mask:t,trainingVectors:n,trainingLabels:r}=this.props;return[e,n,r,...t?[t]:[]]}getOutputs(){let{labels:e,confidence:t,probabilities:n}=this.props.output;return[e,...t?[t]:[],...n?[n]:[]]}getCommandNodes(e){if(h(e,this.id,this.getInputs(),this.getOutputs(),this.estimatedCommandNodeCount-1,this.props,this.props.searchStructure===`brute-force`?4+Number(!!this.props.mask)+Number(!!this.props.output.confidence)+Number(!!this.props.output.probabilities):Math.max(4+Number(!!this.props.mask),3+Number(!!this.props.output.confidence)+Number(!!this.props.output.probabilities)),this.chunks),this.props.searchStructure!==`brute-force`)for(let t of this.chunks)n(e.device,this.id,`nearest-neighbor scratch`,Math.max(t.pixelCount*this.props.neighborCount,1)*4,`reduce the embedding chunk pixelCount or neighborCount`);let t=this.chunks.flatMap((t,n)=>t.pixelCount===0?[]:this.getChunkKernels(e,g(this.props,t),n));return v(e,this.id,t)}getChunkKernels(e,t,n){let r=`${this.id}-chunk-${n}`,{pixelCount:i,dimensions:a,trainingCount:l,classCount:d,neighborCount:f,output:p}=t,m=t.metric===`cosine`;return t.searchStructure===`brute-force`?[{id:r,operation:`GPURasterEmbeddingKNearestClassifier`,variant:m?`cosine`:`euclidean`,invocationCount:i,pixelCount:i,bindings:[s(`vectors`,t.vectors),s(`trainingVectors`,t.trainingVectors),s(`trainingLabels`,t.trainingLabels),...t.mask?[s(`mask`,t.mask)]:[],s(`labels`,p.labels,!0),...p.confidence?[s(`confidence`,p.confidence,!0)]:[],...p.probabilities?[s(`probabilities`,p.probabilities,!0)]:[]],declarations:`${c}\n${o}`,body:`var squaredLength = 0.0;
var pixelScale = 0.0;
var isValid = ${t.mask?`mask[maskOffset + index] != 0u`:`true`};
for (var band = 0u; band < ${a}u; band++) {
  let value = vectors[vectorsOffset + index * ${a}u + band];
  if (!finite(value)) { isValid = false; }
  ${m?`pixelScale = max(pixelScale, abs(value));`:`squaredLength += value * value;`}
}
${m?`for (var band = 0u; band < ${a}u; band++) {
  let value = getScaledQuotient(vectors[vectorsOffset + index * ${a}u + band], select(1.0, pixelScale, pixelScale > 0.0), 1.0, 0);
  squaredLength += value * value;
}`:``}
if (!isValid) {
  labels[labelsOffset + index] = ${u}u;
  ${p.confidence?`confidence[confidenceOffset + index] = missing();`:``}
  ${p.probabilities?`for (var classIndex = 0u; classIndex < ${d}u; classIndex++) { probabilities[probabilitiesOffset + index * ${d}u + classIndex] = missing(); }`:``}
  return;
}
var nearestDistance: array<f32, ${f}>;
var nearestSample: array<u32, ${f}>;
var filledNeighborCount = 0u;
for (var sampleIndex = 0u; sampleIndex < ${l}u; sampleIndex++) {
${S(a,f,m)}
}
if (filledNeighborCount == 0u) {
  labels[labelsOffset + index] = ${u}u;
  ${p.confidence?`confidence[confidenceOffset + index] = missing();`:``}
  ${p.probabilities?`for (var classIndex = 0u; classIndex < ${d}u; classIndex++) { probabilities[probabilitiesOffset + index * ${d}u + classIndex] = missing(); }`:``}
  return;
}
var votes: array<u32, ${d}>;
for (var slot = 0u; slot < filledNeighborCount; slot++) {
  let classIndex = min(trainingLabels[trainingLabelsOffset + nearestSample[slot]], ${d-1}u);
  votes[classIndex] += 1u;
}
var best = 0u;
for (var classIndex = 1u; classIndex < ${d}u; classIndex++) {
  if (votes[classIndex] > votes[best]) { best = classIndex; }
}
labels[labelsOffset + index] = best;
${p.confidence?`confidence[confidenceOffset + index] = f32(votes[best]) / f32(filledNeighborCount);`:``}
${p.probabilities?`for (var classIndex = 0u; classIndex < ${d}u; classIndex++) { probabilities[probabilitiesOffset + index * ${d}u + classIndex] = f32(votes[classIndex]) / f32(filledNeighborCount); }`:``}`}]:this.getTiledKernels(e,t,r)}getTiledKernels(e,n,r){let{pixelCount:i,dimensions:a,trainingCount:l,classCount:d,neighborCount:f,output:p}=n,m=n.metric===`cosine`,h=t(e,`${r}-nearest-samples`,`uint32`,i*f),g=t(e,`${r}-nearest-distances`,`float32`,i*f),_=[];for(let e=0;e<l;e+=256)_.push({id:`${r}-training-${e/256}`,operation:`GPURasterEmbeddingKNearestClassifier`,variant:`tiled-scan`,invocationCount:i,pixelCount:i,tileBase:e,tileCount:Math.min(256,l-e),bindings:[s(`vectors`,n.vectors),s(`trainingVectors`,n.trainingVectors),...n.mask?[s(`mask`,n.mask)]:[],s(`savedSamples`,h,!0),s(`savedDistances`,g,!0)],declarations:`${c}\n${o}`,body:`var squaredLength = 0.0;
var pixelScale = 0.0;
var isValid = ${n.mask?`mask[maskOffset + index] != 0u`:`true`};
for (var band = 0u; band < ${a}u; band++) {
  let value = vectors[vectorsOffset + index * ${a}u + band];
  if (!finite(value)) { isValid = false; }
  ${m?`pixelScale = max(pixelScale, abs(value));`:`squaredLength += value * value;`}
}
${m?`for (var band = 0u; band < ${a}u; band++) {
  let value = getScaledQuotient(vectors[vectorsOffset + index * ${a}u + band], select(1.0, pixelScale, pixelScale > 0.0), 1.0, 0);
  squaredLength += value * value;
}`:``}
var nearestDistance: array<f32, ${f}>;
var nearestSample: array<u32, ${f}>;
var filledNeighborCount = 0u;
for (var slot = 0u; slot < ${f}u; slot++) {
  nearestSample[slot] = 0xffffffffu;
  if (embeddingDispatch.words[0u][2u] != 0u) {
    nearestSample[slot] = savedSamples[savedSamplesOffset + index * ${f}u + slot];
    nearestDistance[slot] = savedDistances[savedDistancesOffset + index * ${f}u + slot];
    if (nearestSample[slot] != 0xffffffffu) { filledNeighborCount++; }
  }
}
for (var tileRow = 0u; tileRow < embeddingDispatch.words[0u][3u]; tileRow++) {
  if (!isValid) { break; }
  let sampleIndex = embeddingDispatch.words[0u][2u] + tileRow;
${S(a,f,m)}
}
for (var slot = 0u; slot < ${f}u; slot++) {
  savedSamples[savedSamplesOffset + index * ${f}u + slot] = nearestSample[slot];
  savedDistances[savedDistancesOffset + index * ${f}u + slot] = nearestDistance[slot];
}
`});return _.push({id:`${r}-vote`,operation:`GPURasterEmbeddingKNearestClassifier`,variant:`tiled-vote`,invocationCount:i,pixelCount:i,bindings:[s(`savedSamples`,h),s(`trainingLabels`,n.trainingLabels),s(`labels`,p.labels,!0),...p.confidence?[s(`confidence`,p.confidence,!0)]:[],...p.probabilities?[s(`probabilities`,p.probabilities,!0)]:[]],declarations:`${c}\n${o}`,body:`var filledNeighborCount = 0u;
for (var slot = 0u; slot < ${f}u; slot++) {
  if (savedSamples[savedSamplesOffset + index * ${f}u + slot] != 0xffffffffu) { filledNeighborCount++; }
}
if (filledNeighborCount == 0u) {
  labels[labelsOffset + index] = ${u}u;
  ${p.confidence?`confidence[confidenceOffset + index] = missing();`:``}
  ${p.probabilities?`for (var classIndex = 0u; classIndex < ${d}u; classIndex++) { probabilities[probabilitiesOffset + index * ${d}u + classIndex] = missing(); }`:``}
  return;
}
var votes: array<u32, ${d}>;
for (var slot = 0u; slot < filledNeighborCount; slot++) {
  let classIndex = min(trainingLabels[trainingLabelsOffset + savedSamples[savedSamplesOffset + index * ${f}u + slot]], ${d-1}u);
  votes[classIndex] += 1u;
}
var best = 0u;
for (var classIndex = 1u; classIndex < ${d}u; classIndex++) {
  if (votes[classIndex] > votes[best]) { best = classIndex; }
}
labels[labelsOffset + index] = best;
${p.confidence?`confidence[confidenceOffset + index] = f32(votes[best]) / f32(filledNeighborCount);`:``}
${p.probabilities?`for (var classIndex = 0u; classIndex < ${d}u; classIndex++) { probabilities[probabilitiesOffset + index * ${d}u + classIndex] = f32(votes[classIndex]) / f32(filledNeighborCount); }`:``}`}),_}};function S(e,t,n){return`  var dotProduct = 0.0;
  var sampleLength = 0.0;
  var isSampleValid = true;
  ${n?`var sampleScale = 0.0;
  for (var band = 0u; band < ${e}u; band++) {
    let component = trainingVectors[trainingVectorsOffset + sampleIndex * ${e}u + band];
    isSampleValid = isSampleValid && finite(component);
    sampleScale = max(sampleScale, abs(component));
  }`:``}
  for (var band = 0u; band < ${e}u; band++) {
    let pixelComponent = ${n?`getScaledQuotient(vectors[vectorsOffset + index * ${e}u + band], select(1.0, pixelScale, pixelScale > 0.0), 1.0, 0)`:`vectors[vectorsOffset + index * ${e}u + band]`};
    let component = ${n?`getScaledQuotient(trainingVectors[trainingVectorsOffset + sampleIndex * ${e}u + band], select(1.0, sampleScale, sampleScale > 0.0), 1.0, 0)`:`trainingVectors[trainingVectorsOffset + sampleIndex * ${e}u + band]`};
    if (!finite(component)) { isSampleValid = false; }
    ${n?`dotProduct += pixelComponent * component;
    sampleLength += component * component;`:`dotProduct += (pixelComponent - component) * (pixelComponent - component);`}
  }
  if (!isSampleValid) { continue; }
  ${n?`let denominator = sqrt(squaredLength * sampleLength);
  // Zero vectors as in the published GPUSimilaritySearch: two zero vectors have similarity 1,
  // exactly one zero vector gives 0.
  let neighborDistance = 1.0 - select(select(0.0, 1.0, squaredLength == 0.0 && sampleLength == 0.0), dotProduct / denominator, denominator > 0.0);`:`let neighborDistance = dotProduct;`}
  if (!finite(neighborDistance)) { continue; }
  // Strict comparison keeps the lower sample index on equal distances.
  if (filledNeighborCount < ${t}u || neighborDistance < nearestDistance[${t-1}u]) {
    var slot = min(filledNeighborCount, ${t-1}u);
    while (slot > 0u && neighborDistance < nearestDistance[slot - 1u]) {
      nearestDistance[slot] = nearestDistance[slot - 1u];
      nearestSample[slot] = nearestSample[slot - 1u];
      slot--;
    }
    nearestDistance[slot] = neighborDistance;
    nearestSample[slot] = sampleIndex;
    filledNeighborCount = min(filledNeighborCount + 1u, ${t}u);
  }`}export{x as t};