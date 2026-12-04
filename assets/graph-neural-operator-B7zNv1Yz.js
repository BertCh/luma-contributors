import{d as e,g as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{a as i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as a,D as o,M as s,N as c,O as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as m,t as h}from"./graph-signal-filter-parameters-Bg-0SNV9.js";import{t as g}from"./gpu-adaptive-spmv-CxIjffgn.js";import{n as _,r as v}from"./analysis-validation-error-CvcPbFHS.js";import{d as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{t as C}from"./gpu-neural-mat-mul-BDyfHU_6.js";import{n as w,t as T}from"./graph-signal-csr-wgsl-DuE5v3VR.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{ld as O}from"./entry-preview-BpX85BBF.js";var k=`graph-neural-operator`,A=2**32,j=[`identity`,`relu`],M=4096,N=16;function P(e,t,n){let{inputChannelCount:r,messageChannelCount:i,outputChannelCount:a,activation:o=`identity`}=t;u(e,`topology vertex count`,n,1,m,`GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_VERTEX_COUNT`);for(let[t,n]of[[`inputChannelCount`,r],[`messageChannelCount`,i],[`outputChannelCount`,a]])u(e,t,n,1,64,`GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_CHANNEL_COUNT`);_(e,`activation`,o,j);let s=r+i;return{activation:o,vertexCount:n,inputChannelCount:r,messageChannelCount:i,outputChannelCount:a,updateChannelCount:s,inputLength:n*r,messageLength:n*i,updateLength:n*s,outputLength:n*a,messageWeightLength:r*i,updateWeightLength:s*a}}function F(e,t){let{vertexCount:n,inputChannelCount:r}=e,i=t<=N*n?`scalar-row`:`workgroup-row`,a=Math.ceil(n/M);return{strategy:i,multiplyNodeCount:a,estimatedCommandNodeCount:14+(t?r*(2+a):0)}}var I=`
${x}
const MAXIMUM_OPERAND_MAGNITUDE: f32 = ${A}.0;

fn isAdmittedOperand(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= MAXIMUM_OPERAND_MAGNITUDE;
}
`,L=`
${x}
${w}
${T}
`;function R(e,t){return`
let first = offsets[offsetsOffset + index];
let last = offsets[offsetsOffset + index + 1u];
if (!isCSRRowAdmitted(index, first, last)) {
  atomicAnd(&usable[usableOffset], 0u);
  return;
}
${e?`
var degree = 0.0;
var previousNeighbor = 0u;
let retainReceiver = ${t?`vertexMask[vertexMaskOffset + index] != 0u`:`true`};
for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
  let edge = first + slot;
  let neighbor = neighbors[neighborsOffset + edge];
  let weight = edgeWeights[edgeWeightsOffset + edge];
  if (!isCSREdgeAdmitted(slot, neighbor, previousNeighbor, weight)) {
    atomicAnd(&usable[usableOffset], 0u);
    return;
  }
  previousNeighbor = neighbor;
  if (retainReceiver${t?` && vertexMask[vertexMaskOffset + neighbor] != 0u`:``}) {
    degree += weight;
  }
}
rowDegree[rowDegreeOffset + index] = degree;
`:``}`}var z=`
override VERTEX_COUNT: u32;
const MAXIMUM_ROW_LENGTH: u32 = 256u;
`;function B(e){return`
// Invalid global CSR can have overlapping spans. Publish only empty offsets on failure,
// and never write a normalized slot until validation has certified all spans.
let admitted = usable[usableOffset] == 1u;
safeOffsets[safeOffsetsOffset + index] = select(0u, offsets[offsetsOffset + index], admitted);
if (!admitted || index == VERTEX_COUNT) { return; }
let first = offsets[offsetsOffset + index];
let last = offsets[offsetsOffset + index + 1u];
let degree = rowDegree[rowDegreeOffset + index];
for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
  let edge = first + slot;
  ${e?`let neighbor = neighbors[neighborsOffset + edge];`:``}
  var normalizedWeight = 0.0;
  if (degree > 0.0${e?` && vertexMask[vertexMaskOffset + neighbor] != 0u`:``}) {
    normalizedWeight = edgeWeights[edgeWeightsOffset + edge] / degree;
  }
  normalizedWeights[normalizedWeightsOffset + edge] = normalizedWeight;
}
`}function V(e,t,n){return`
if ((index < ${e}u &&
     !isAdmittedOperand(messageWeights[messageWeightsOffset + index])) ||
    (index < ${t}u &&
     !isAdmittedOperand(updateWeights[updateWeightsOffset + index])) ||
    (index < ${n}u && !isAdmittedOperand(updateBias[updateBiasOffset + index]))) {
  atomicAnd(&usable[usableOffset], 0u);
}
`}function H(e,t,n){return`
let vertex = index / ${e}u;
let channel = index % ${e}u;
let retained = ${n?`vertexMask[vertexMaskOffset + vertex] != 0u`:`true`};
let value = features[featuresOffset + index];
let admitted = isAdmittedOperand(value);
if (retained && !admitted) { atomicAnd(&usable[usableOffset], 0u); }
updateInput[updateInputOffset + vertex * ${t}u + channel] =
  select(0.0, value, retained && admitted);
`}function U(e){return`
let value = channelMean[channelMeanOffset + index];
let finite = isFiniteValue(value);
if (!finite) { atomicAnd(&usable[usableOffset], 0u); }
neighborMean[neighborMeanOffset + index * ${e}u + CHANNEL] =
  select(0.0, value, finite);
`}function W(e,t,n){return`
if (index == 0u && denseComplete[denseCompleteOffset] != 1u) {
  atomicAnd(&usable[usableOffset], 0u);
}
let vertex = index / ${t}u;
let channel = index % ${t}u;
updateInput[updateInputOffset + vertex * ${n}u + ${e}u + channel] =
  messages[messagesOffset + index];
`}function G(e,t,n){return`
let vertex = index / ${e}u;
let valid = complete[completeOffset] == 1u${t?` && vertexMask[vertexMaskOffset + vertex] != 0u`:``};
var value = getNaN();
if (valid) {
  value = updateResult[updateResultOffset + index];
  ${n?`value = max(0.0, value);`:``}
}
values[valuesOffset + index] = value;
if (index % ${e}u == 0u) {
  validity[validityOffset + vertex] = u32(valid);
}
`}var K=`GPUGraphNeuralOperator`,q=64;function J(t,n,r,i){let{topology:a,input:o,mask:s,weights:c,output:l}=i,{status:u}=l,{offsets:d,neighbors:f,weights:p}=a,{vertexCount:m,inputChannelCount:h,messageChannelCount:g,outputChannelCount:_,updateChannelCount:v}=r,x=f.length,w=a.status?.complete,T=e(t,`${n}-usable`,`uint32`,1),E=e(t,`${n}-dense-complete`,`uint32`,1),D=e(t,`${n}-neighbor-mean`,`float32`,r.inputLength),O=e(t,`${n}-update-input`,`float32`,r.updateLength),k=e(t,`${n}-messages`,`float32`,r.messageLength),A=e(t,`${n}-update-result`,`float32`,r.outputLength),j=x?e(t,`${n}-row-degree`,`float32`,m):void 0,M=y(`usable`,T,`atomic`),N=s?[y(`vertexMask`,s)]:[],P=[b(t,{id:`${n}-initialize`,operation:K,invocationCount:1,bindings:[...w?[y(`certificate`,w)]:[],y(`inputIncomplete`,u.inputIncomplete,`read_write`),y(`usable`,T,`read_write`)],body:`
let inputIsComplete = ${w?`certificate[certificateOffset] == 1u`:`true`};
inputIncomplete[inputIncompleteOffset] = u32(!inputIsComplete);
usable[usableOffset] = u32(inputIsComplete);
`}),b(t,{id:`${n}-check-weights`,operation:K,invocationCount:Math.max(r.messageWeightLength,r.updateWeightLength),workgroupSize:q,declarations:I,bindings:[y(`messageWeights`,c.message),y(`updateWeights`,c.update),y(`updateBias`,c.updateBias),M],body:V(r.messageWeightLength,r.updateWeightLength,_)}),b(t,{id:`${n}-prepare-self`,operation:K,invocationCount:r.inputLength,workgroupSize:q,declarations:I,bindings:[y(`features`,o),...N,y(`updateInput`,O,`read_write`),M],body:H(h,v,!!s)}),b(t,{id:`${n}-validate-csr`,operation:K,invocationCount:m,workgroupSize:q,declarations:L,constants:{VERTEX_COUNT:m,EDGE_COUNT:x},bindings:[y(`offsets`,d),M,...j?[y(`neighbors`,f),y(`edgeWeights`,p),y(`rowDegree`,j,`read_write`),...N]:[]],body:R(!!j,!!s)})];return j?P.push(...Y(t,n,r,i,{usable:T,rowDegree:j,updateInput:O,neighborMean:D})):P.push(b(t,{id:`${n}-zero-neighbor-mean`,operation:K,invocationCount:r.inputLength,workgroupSize:q,bindings:[y(`neighborMean`,D,`read_write`)],body:`neighborMean[neighborMeanOffset + index] = 0.0;`})),P.push(...new C({id:`${n}-message`,device:t.device,rowCount:m,innerWidth:h,columnCount:g,left:D,right:{format:`float32`,values:c.message},output:{values:k,status:{complete:E}}}).getCommandNodes(t),b(t,{id:`${n}-pack-messages`,operation:K,invocationCount:r.messageLength,workgroupSize:q,bindings:[y(`messages`,k),y(`updateInput`,O,`read_write`),y(`denseComplete`,E),M],body:W(h,g,v)}),...new C({id:`${n}-update`,device:t.device,rowCount:m,innerWidth:v,columnCount:_,left:O,right:{format:`float32`,values:c.update},bias:c.updateBias,output:{values:A,status:{complete:E}}}).getCommandNodes(t),b(t,{id:`${n}-finalize-status`,operation:K,invocationCount:1,bindings:[y(`usable`,T),y(`denseComplete`,E),y(`complete`,u.complete,`read_write`)],body:`complete[completeOffset] = usable[usableOffset] & denseComplete[denseCompleteOffset];`}),b(t,{id:`${n}-publish`,operation:K,invocationCount:r.outputLength,workgroupSize:q,declarations:S,bindings:[y(`updateResult`,A),y(`complete`,u.complete),...N,y(`values`,l.values,`read_write`),y(`validity`,l.validity,`read_write`)],body:G(_,!!s,r.activation===`relu`)})),P}function Y(t,n,r,{topology:i,mask:a},o){let{offsets:s,neighbors:c,weights:l}=i,{usable:u,rowDegree:d,updateInput:f,neighborMean:p}=o,{vertexCount:m,inputChannelCount:h,updateChannelCount:_}=r,S=e(t,`${n}-safe-offsets`,`uint32`,m+1),C=e(t,`${n}-normalized-weights`,`float32`,c.length),w=e(t,`${n}-channel-input`,`float32`,m),T=e(t,`${n}-channel-mean`,`float32`,m),E=[b(t,{id:`${n}-normalize-csr`,operation:K,invocationCount:m+1,workgroupSize:q,declarations:z,constants:{VERTEX_COUNT:m},bindings:[y(`usable`,u),y(`offsets`,s),y(`edgeWeights`,l),y(`rowDegree`,d),y(`normalizedWeights`,C,`read_write`),y(`safeOffsets`,S,`read_write`),...a?[y(`neighbors`,c),y(`vertexMask`,a)]:[]],body:B(!!a)})],{strategy:D,multiplyNodeCount:O}=F(r,c.length);for(let e=0;e<h;e++){let r=`${n}-channel-${e}`,i=new g({id:`${r}-mean`,rowOffsets:S,columnIndices:c,values:C,vector:w,output:T,columns:m,strategy:D}).getCommandNodes(t);v(n,i.length===O,`packed CSR multiply must emit one command per 4096-vertex block`),E.push(b(t,{id:`${r}-pack`,operation:K,invocationCount:m,workgroupSize:q,declarations:`override CHANNEL: u32;`,constants:{CHANNEL:e},bindings:[y(`updateInput`,f),y(`channelInput`,w,`read_write`)],body:`
channelInput[channelInputOffset + index] =
  updateInput[updateInputOffset + index * ${_}u + CHANNEL];
`}),...i,b(t,{id:`${r}-scatter`,operation:K,invocationCount:m,workgroupSize:q,declarations:`${x}\noverride CHANNEL: u32;`,constants:{CHANNEL:e},bindings:[y(`channelMean`,T),y(`neighborMean`,p,`read_write`),y(`usable`,u,`atomic`)],body:U(h)}))}return E}var X=[`complete`,`inputIncomplete`],Z=class{id;vertexCount;estimatedCommandNodeCount;plan;bindings;views;constructor(e){v(k,typeof e==`object`&&!!e,`props must be an object`);let t=n(e,[`id`,`inputChannelCount`,`messageChannelCount`,`outputChannelCount`,`activation`,`topology`,`input`,`mask`,`weights`,`output`]),i=t.id??`graph-neural-operator`;v(i,t.topology!=null&&typeof t.topology==`object`,`topology must supply packed CSR views`);let a=n(t.topology,[`offsets`,`neighbors`,`weights`,`status`]),o=a.status;o!==void 0&&(v(i,typeof o==`object`&&!!o,`topology.status must supply complete`),s(i,o,[`complete`],e=>`topology.status.${String(e)} is unsupported; supply only complete`));let c={...a,status:o&&n(o,[`complete`])};Q(i,`topology.offsets`,c.offsets,`uint32`),Q(i,`topology.neighbors`,c.neighbors,`uint32`);let u=P(i,t,c.offsets.length-1),d=c.neighbors.length;l(i,`topology.neighbors length`,d,h,`GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_EDGE_COUNT`),Q(i,`topology.weights`,c.weights,`float32`,d),c.status&&Q(i,`topology.status.complete`,c.status.complete,`uint32`,1);let{input:m,mask:g}=t;Q(i,`input`,m,`float32`,u.inputLength),g!==void 0&&Q(i,`mask`,g,`uint32`,u.vertexCount),v(i,t.weights!=null&&typeof t.weights==`object`,`weights must supply message, update and updateBias`);let _=n(t.weights,[`message`,`update`,`updateBias`]);Q(i,`weights.message`,_.message,`float32`,u.messageWeightLength),Q(i,`weights.update`,_.update,`float32`,u.updateWeightLength),Q(i,`weights.updateBias`,_.updateBias,`float32`,u.outputChannelCount),v(i,t.output!=null&&typeof t.output==`object`,`output must supply values, validity and status`);let y=n(t.output,[`values`,`validity`,`status`]);v(i,y.status!=null&&typeof y.status==`object`,`output.status must supply complete and inputIncomplete`);let b=r(i,y.status,X),x={...y,status:b};Q(i,`output.values`,x.values,`float32`,u.outputLength),Q(i,`output.validity`,x.validity,`uint32`,u.vertexCount);for(let e of X)Q(i,`output.status.${e}`,b[e],`uint32`,1);let S={"topology.offsets":c.offsets,"topology.neighbors":c.neighbors,"topology.weights":c.weights,"topology.status.complete":c.status?.complete,input:m,mask:g,"weights.message":_.message,"weights.update":_.update,"weights.updateBias":_.updateBias},C={"output.values":x.values,"output.validity":x.validity,"output.status.complete":b.complete,"output.status.inputIncomplete":b.inputIncomplete};p(i,C,S);for(let[e,t]of Object.entries(C)){let n=Object.fromEntries(Object.entries(C).filter(([t])=>t!==e));p(i,{[e]:t},n)}let{estimatedCommandNodeCount:w}=F(u,d);f(i,w),this.id=i,this.vertexCount=u.vertexCount,this.estimatedCommandNodeCount=w,this.plan=u,this.bindings={topology:c,input:m,mask:g,weights:_,output:x},this.views={...S,"topology.neighbors":d?c.neighbors:void 0,"topology.weights":d?c.weights:void 0,...C}}getCommandNodes(e){let{id:n,plan:r,bindings:s}=this,{device:c}=e,{limits:u}=c,{topology:d,mask:f}=s,p=d.neighbors.length;v(n,c.type===`webgpu`,`graph.device must be a WebGPU device`),o(n,e,[d.neighbors,d.weights]),i(e,n,this.views);for(let[e,r]of Object.entries(this.views)){if(!r)continue;let i=r.byteOffset-t(r)*4;v(n,i%u.minStorageBufferOffsetAlignment===0,`${e} binding offset must be a multiple of ${u.minStorageBufferOffsetAlignment}`),l(n,`${e} buffer byteLength`,r.buffer.byteLength,u.maxBufferSize)}for(let[e,t]of[[`neighbor mean scratch`,r.inputLength],[`message scratch`,r.messageLength],[`update input scratch`,r.updateLength],[`update result scratch`,r.outputLength],[`admission status scratch`,1],[`dense status scratch`,1],...p?[[`safe offsets scratch`,r.vertexCount+1],[`normalized weights scratch`,p],[`degree and channel vector scratch`,r.vertexCount]]:[]]){let r=t*4;a(c,n,e,r,`reduce the graph or channel count`),l(n,`${e} byteLength`,r,u.maxBufferSize)}let{strategy:m}=F(r,p);l(n,`workgroupSize.x`,p&&m===`workgroup-row`?256:64,u.maxComputeWorkgroupSizeX),l(n,`workgroupSize.y`,16,u.maxComputeWorkgroupSizeY),l(n,`workgroupSize.z`,1,u.maxComputeWorkgroupSizeZ),l(n,`workgroup invocation count`,256,u.maxComputeInvocationsPerWorkgroup),l(n,`workgroup storage bytes`,2048,u.maxComputeWorkgroupStorageSize);let h=p?f?8:6:f?5:4;l(n,`storage buffer count`,h,u.maxStorageBuffersPerShaderStage),l(n,`bindings per bind group`,h,u.maxBindingsPerBindGroup),l(n,`bind group count`,1,u.maxBindGroups);let g=u.maxComputeWorkgroupsPerDimension**3,_=Math.max(r.outputLength,r.inputLength,r.messageLength,r.messageWeightLength,r.updateWeightLength,p?r.vertexCount+1:r.vertexCount);l(n,`linear dispatch workgroup count`,Math.ceil(_/64),g),l(n,`dense dispatch workgroup count`,Math.ceil(r.vertexCount/16)*Math.ceil(Math.max(r.messageChannelCount,r.outputChannelCount)/16),g),p&&m===`workgroup-row`&&l(n,`CSR dispatch workgroup count`,Math.min(r.vertexCount,M),g);let y=J(e,n,r,s);return v(n,y.length<=this.estimatedCommandNodeCount,`packed graph neural operator must fit its construction command node estimate`),y}};function Q(e,t,n,r,i){d(n,[r],{id:e,contributor:e},t),i!==void 0&&c(e,t,n,i)}var $=E({parameters:O,caption:`Node colors show one message-passing layer with illustrative weights. The isolated node receives its self update and bias.`,createInputs({world:e}){return{positions:Float32Array.of(.18*e.width,.39,.37*e.width,.74,.56*e.width,.33,.82*e.width,.6),edges:Uint32Array.of(0,1,0,2,1,2),offsets:Uint32Array.of(0,3,4,5,5),neighbors:Uint32Array.of(0,1,2,0,1),edgeWeights:Float32Array.of(1,3,4,2,4),features:Float32Array.of(.85,-.7,.35,-.6)}},build(e,t){let n=t.features.length,r=e.allocate(`message-weights`,`float32`,1),i=e.allocate(`update-bias`,`float32`,1),a=e.allocate(`prediction`,`float32`,n);return e.graph.add(new Z({topology:{offsets:e.upload(`offsets`,`uint32`,t.offsets).view,neighbors:e.upload(`neighbors`,`uint32`,t.neighbors).view,weights:e.upload(`edge-weights`,`float32`,t.edgeWeights).view},inputChannelCount:1,messageChannelCount:1,outputChannelCount:1,input:e.upload(`input-features`,`float32`,t.features).view,weights:{message:r.view,update:e.upload(`update-weights`,`float32`,Float32Array.of(.35,1)).view,updateBias:i.view},output:{values:a.view,validity:e.allocate(`validity`,`uint32`,n).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view}}})),{outputs:{prediction:a,positions:e.upload(`positions`,`float32x2`,t.positions),edges:e.upload(`edges`,`uint32x2`,t.edges)},update(e){r.write(Float32Array.of(e[`weights.message`])),i.write(Float32Array.of(e[`weights.updateBias`]))}}},interaction:D(O,{kind:`pad`,hint:`message and bias`,x:`weights.message`,y:`weights.updateBias`,decorate(e,t){return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`message ${e[`weights.message`].toFixed(2)} · updateBias ${e[`weights.updateBias`].toFixed(2)}`}}}),draw:({outputs:e})=>[{layer:`segments`,context:!0,nodes:e.positions,edges:e.edges,radius:2},{layer:`dots`,context:!0,positions:e.positions,radius:11},{layer:`dots`,positions:e.positions,values:e.prediction,radius:11,ramp:`diverging`,range:[-2.1,2.1]}]});export{$ as default};