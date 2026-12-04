import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./validate-writable-import-handles-G4nkyxoD.js";import{n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as o,N as s,O as c,P as l,_ as u,j as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as p,f as m,i as h}from"./wgsl-common-BKrfDSni.js";import{s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{addSamplePositions as _,addTrainingSamples as v,createTrainingRaster as y,i as b,n as x,r as S,t as C,trainingBlockLayer as w}from"./raster-training-samples-BzGdP6DT.js";import{n as T}from"./define-run-CmSjKmXo.js";import{a as E}from"./pointer-overlay-BrluZLp7.js";import{No as D}from"./entry-preview-BpX85BBF.js";var O=`GPURasterTrainingFold`,k=32,A=32,j=2**26,M=class{id;props;blockCount;featureCount;ports;constructor(i){let o=r(i,[`id`,`samples`,`blockTraining`,`foldCount`,`heldOutFold`,`binning`,`output`]),p=o.id??`raster-training-fold`,m={id:p,contributor:O};t(p,!!o.samples,`samples must supply row-aligned table views`),t(p,!!o.output,`output must supply row-aligned table views`);let h=r(o.samples,[`blockIds`,`validity`,`labels`]),g=r(o.output,[`validity`,`labels`,`featureBins`]),_=o.binning?r(o.binning,[`features`,`boundaries`,`binCount`]):void 0;t(p,!!_==(g.featureBins!==void 0),`output.featureBins and binning must be supplied together`),d(h.validity,[`uint32`],m,`samples.validity`);let v=h.validity.length;u(p,`samples.validity.length`,v,1,x),u(p,`foldCount`,o.foldCount,2,64),d(o.blockTraining,[`uint32`],m,`blockTraining`);let y=o.blockTraining.length/o.foldCount;u(p,`blockTraining.length / foldCount`,y,1,C);let b={"samples.blockIds":h.blockIds,"samples.validity":h.validity,"samples.labels":h.labels,blockTraining:o.blockTraining,heldOutFold:o.heldOutFold},w={"output.validity":g.validity,"output.labels":g.labels,"output.featureBins":g.featureBins};for(let[e,t,n]of[[`samples.blockIds`,h.blockIds,v],[`samples.labels`,h.labels,v],[`heldOutFold`,o.heldOutFold,1],[`output.validity`,g.validity,v],[`output.labels`,g.labels,v]])d(t,[`uint32`],m,e),s(p,e,t,n);let T=0;if(_&&g.featureBins!==void 0){u(p,`binning.binCount`,_.binCount,2,k),d(_.features,[`float32`],m,`binning.features`),T=_.features.length/v,u(p,`binning.features.length / sample rows`,T,1,A);let e=v*T,t=_.binCount-1;c(p,`binning.features word count`,e,S),c(p,`binning feature and boundary comparisons`,e*t,j),d(_.boundaries,[`float32`],m,`binning.boundaries`),s(p,`binning.boundaries`,_.boundaries,T*t),d(g.featureBins,[`uint32`],m,`output.featureBins`),s(p,`output.featureBins`,g.featureBins,e),b[`binning.features`]=_.features,b[`binning.boundaries`]=_.boundaries}let E={...b,...w};for(let[n,r]of Object.entries(E))r&&t(p,(r.buffer.usage&e.STORAGE)!==0,`${n} buffer usage must include Buffer.STORAGE`);f(p,w,b),n(p,w,b),a(p,w,{separateDispatches:!0}),a(p,{"output.validity":g.validity,"output.labels":g.labels},{strictAlignedBindings:!0}),l(p,{"output.featureBins":g.featureBins},{"output.validity":g.validity}),this.id=p,this.props=Object.freeze({...o,samples:h,output:g,binning:_}),this.ports=Object.freeze(E),this.blockCount=y,this.featureCount=T}getCommandNodes(e){let{id:t,props:n,ports:r,blockCount:a,featureCount:s}=this,{samples:c,output:l,blockTraining:u,foldCount:d,heldOutFold:f,binning:_}=n,v=c.validity.length;o(t,e,Object.values(r)),i(e,t,r);let y=`${b}u`,x=[g(e,{id:`${t}-gather-training-mask`,operation:O,variant:`gather-training-mask`,invocationCount:v,bindings:[{name:`sampleBlocks`,view:c.blockIds,type:`u32`,access:`read`},{name:`sampleValidity`,view:c.validity,type:`u32`,access:`read`},{name:`sampleLabels`,view:c.labels,type:`u32`,access:`read`},{name:`blockTraining`,view:u,type:`u32`,access:`read`},{name:`heldOutFold`,view:f,type:`u32`,access:`read`},{name:`outputValidity`,view:l.validity,type:`u32`,access:`read_write`},{name:`outputLabels`,view:l.labels,type:`u32`,access:`read_write`}],body:`
let blockId = sampleBlocks[sampleBlocksOffset + index];
let label = sampleLabels[sampleLabelsOffset + index];
let fold = heldOutFold[heldOutFoldOffset];
var keep = false;
if (sampleValidity[sampleValidityOffset + index] != 0u && label != ${y} &&
    blockId < ${a}u && fold < ${d}u) {
  keep = blockTraining[blockTrainingOffset + fold * ${a}u + blockId] != 0u;
}
outputValidity[outputValidityOffset + index] = u32(keep);
outputLabels[outputLabelsOffset + index] = select(${y}, label, keep);`})];return _&&l.featureBins&&x.push(g(e,{id:`${t}-forest-feature-bins`,operation:O,variant:`forest-feature-bins`,invocationCount:v*s,bindings:[{name:`features`,view:_.features,type:`u32`,access:`read`},{name:`boundaries`,view:_.boundaries,type:`u32`,access:`read`},{name:`rowValidity`,view:l.validity,type:`u32`,access:`read`},{name:`featureBins`,view:l.featureBins,type:`u32`,access:`read_write`}],declarations:`
${m}
${h}
${p}
const BOUNDARY_COUNT: u32 = ${_.binCount-1}u;
const MISSING_BIN: u32 = ${_.binCount}u;`,body:`
let featureIndex = index / ${v}u;
let rowIndex = index % ${v}u;
featureBins[featureBinsOffset + index] = MISSING_BIN;
if (rowValidity[rowValidityOffset + rowIndex] == 0u) {
  return;
}
let value = features[featuresOffset + rowIndex * ${s}u + featureIndex];
if (!isFiniteValueBits(value)) {
  return;
}
let orderedValue = getZeroNormalizedOrderedKeyFromBits(value);
let boundaryStart = boundariesOffset + featureIndex * BOUNDARY_COUNT;
var bin = 0u;
// contract-allow: single-invocation Construction allows at most 31 boundaries per forest feature.
for (var boundaryIndex = 0u; boundaryIndex < BOUNDARY_COUNT; boundaryIndex++) {
  let boundary = boundaries[boundaryStart + boundaryIndex];
  if (!isFiniteValueBits(boundary)) {
    return;
  }
  bin += u32(orderedValue >= getZeroNormalizedOrderedKeyFromBits(boundary));
}
featureBins[featureBinsOffset + index] = bin;`})),x}},N=T({parameters:D,caption:`Bright dots mark admitted rows. The supplied training mask also excludes nearby blocks.`,createInputs:y,build(e,t){let n=v(e,t),r=e.allocate(`held-out-fold`,`uint32`,1),i=e.allocate(`fold-validity`,`uint32`,n.ids.length),a=e.allocate(`fold-labels`,`uint32`,n.ids.length),o=e.upload(`block-training`,`uint32`,Uint32Array.of(0,0,1,0,0,0,1,0,0));e.graph.add(new M({samples:n.output,blockTraining:o.view,foldCount:3,heldOutFold:r.view,output:{validity:i.view,labels:a.view}}));let s=_(e,`sample-positions`,n.ids,n.validity,t.aspect),c=_(e,`training-positions`,n.ids,i,t.aspect);return{outputs:{blocks:n.blocks,sampledPositions:s,trainingPositions:c,labels:a},update(e){n.update(e.samplesPerClass,17),r.write(Uint32Array.of(e.heldOutFold))}}},interaction:E(D,{kind:`pad`,hint:`change the holdout`,x:`heldOutFold`,y:`samplesPerClass`}),draw:({outputs:e})=>[w(e.blocks),{layer:`dots`,context:!0,positions:e.sampledPositions,radius:2.8},{layer:`dots`,positions:e.trainingPositions,values:e.labels,radius:7}]});export{N as default};