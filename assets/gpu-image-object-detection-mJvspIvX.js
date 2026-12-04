import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{g as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{b as a}from"./spatial-context-DmS4L1rK.js";import{i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,D as c,N as l,O as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as h,t as g}from"./gpu-neural-flash-attention-BQWmPz17.js";import{a as _,i as v,o as y}from"./monocular-depth-kernels-Cm3NJTax.js";import{n as b}from"./raster-grid-metadata-DO6MhI3g.js";import{t as x}from"./gpu-matmul-BAxBjl_e.js";import{a as S,p as C}from"./wgsl-common-BKrfDSni.js";import{n as w,t as T}from"./gpu-neural-deformable-convolution-DY0uMxYg.js";import{t as E}from"./gpu-neural-convolution-DS14Q7wQ.js";import{n as D,r as O}from"./image-dense-features-plan-CqdufUxO.js";import{t as k}from"./gpu-sort-DJW-ayr2.js";import{a as A,c as j,l as M,n as ee,o as te,s as ne,t as re}from"./object-detection-parameters-DjXN5atB.js";import{b as N,d as P,s as F}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as ie}from"./gpu-neural-mat-mul-BDyfHU_6.js";import{t as I}from"./gpu-compaction-By9Qv3eQ.js";import{t as ae}from"./gpu-reduction-3lRYdrui.js";function L(e,t){let{topology:n,backboneModel:r,backboneLayout:i,inputs:a}=t,{inputSize:o,patchSize:s,backboneWidth:c,backboneHeads:l,featureStages:u,globalBlocks:d}=n,f=o/s,p=f/2,m=p**2+1,h=4*m,g=new Map,_=e.integers(`invalid-image`,1),y={...a},b=t=>{if(typeof t==`string`)return y[t];if(`buffer`in t)return e.weight(`backbone.${t.name}`);let n=g.get(t);return n||(n=t.format===`uint32`?_:e.floats(t.name,t.length),g.set(t,n)),n},S={width:o,height:o,layout:i,masks:[!!a.redMask,!!a.greenMask,!!a.blueMask],initialTokens:!1,pixelEmbeddings:!1,patchValidity:!1,pixelValidity:!1},C=O({...S,model:{...r,blockCount:0}}),w=O({...S,initialTokens:!0,model:{...r,registerCount:3}}),T=t=>{if(`matrix`in t){let{source:n,weights:r,destination:i,rows:a,inner:o,columns:s}=t.matrix;e.add(new x({id:e.name(t.name),left:b(n),right:b(r),output:b(i),m:a,k:o,n:s}));return}let{invocationCount:n,cooperative:r,body:i,declarations:a,bindings:o}=t.kernel;e.dispatch(t.name,n,o.map(({name:e,storage:t,access:n})=>[e,b(t),n]),i.replace(/\bsample\b/g,`pixelValue`),a,D,!r)};for(let e of C){if(e.name===`patch-features`)break;T(e)}let E=C.find(e=>e.name===`tokens`);if(!E||!(`kernel`in E)||!E.capture)throw Error(`${t.id} backbone plan must expose the DINOv2 token assembly`);y.initialTokens=e.write(`window-tokens`,h*c,[[`source`,b(E.capture)]],`
let item = index / ${c}u;
let channel = index % ${c}u;
let windowIndex = item / ${m}u;
let localToken = item % ${m}u;
var sourceRow = 0u;
if (localToken != 0u) {
  let patchIndex = localToken - 1u;
  let row = (windowIndex / 2u) * ${p}u + patchIndex / ${p}u;
  let column = (windowIndex % 2u) * ${p}u + patchIndex % ${p}u;
  sourceRow = 1u + row * ${f}u + column;
}
destination[destinationOffset + index] = source[sourceOffset + sourceRow * ${c}u + channel];
`);let k=[],A=u[u.length-1];for(let t of w){if(t.name===`clear-invalid`)continue;if(t.name===`patch-features`)break;let n=/^block-(\d+)-attention$/.exec(t.name);if(n&&!d.includes(Number(n[1]))&&`kernel`in t){let[n,r]=t.kernel.bindings.map(({storage:e})=>b(e)),{body:i,declarations:a}=v(m,c,l);for(let t=0;t<4;t++){let o=m*c,s=3*o;e.dispatch(`window-attention`,m*l*D,[[`projections`,e.slice(n,t*s,s)],[`destination`,e.slice(r,t*o,o),`read_write`]],i,a,D,!1)}}else T(t);if(`kernel`in t&&t.capture&&u.some(e=>t.name===`block-${e-1}`)&&(k.push(e.normalize(`backbone.norm`,b(t.capture),h,c,`1e-6`)),t.name===`block-${A-1}`))break}return{memory:V(e,t,R(e,n,k,_),_),invalid:_}}function R(e,t,n,r){let{inputSize:i,patchSize:a,backboneWidth:o}=t,s=i/a,c=s**2,l=s/2,u=l**2+1,d=n.length*o,f=e.floats(`projector-features`,c*d);for(let[t,i]of n.entries())e.dispatch(`unwindow-features`,c*o,[[`source`,i],[`destination`,f,`read_write`],[`invalid`,r,`atomic`]],`
let patchIndex = index / ${o}u;
let channel = index % ${o}u;
let row = patchIndex / ${s}u;
let column = patchIndex % ${s}u;
let windowIndex = (row / ${l}u) * 2u + column / ${l}u;
let localToken = 1u + (row % ${l}u) * ${l}u + column % ${l}u;
let sourceRow = windowIndex * ${u}u + localToken;
let value = source[sourceOffset + sourceRow * ${o}u + channel];
if (!isFiniteValue(value)) { atomicOr(&invalid[invalidOffset], 1u); }
destination[destinationOffset + patchIndex * ${d}u + ${t*o}u + channel] = value;
`,C);return f}function z(e,t,n,r){let i=e.floats(`projector-silu`,t.length),a=e.integers(`projector-silu-complete`,1);return e.add(new w({id:e.name(`projector-silu`),device:e.graph.device,rowCount:t.length/n,width:n,input:t,activation:`silu`,output:{values:i,status:{complete:a}}})),e.recordNeuralStatus(a,r),i}function B(e,t,n,r,i,a){let o=e.linear(`${t}.conv`,n,[r,n.length/r,i],a,`identity`,!1);return z(e,e.normalize(`${t}.bn`,o,r,i,`1e-6`),i,a)}function V(e,t,n,r){let{topology:i}=t,{hiddenWidth:a,inputSize:o,patchSize:s}=i,c=o/s,l=c**2,u=a/2,d=(t,n)=>{let i=e.write(`projector-to-chw`,l*u,[[`source`,n]],`destination[destinationOffset + index] = source[sourceOffset + (index % ${l}u) * ${u}u + index / ${l}u];`),a=e.floats(`projector-convolution`,l*u),o=e.integers(`projector-convolution-complete`,1);e.add(new E({id:e.name(`projector-convolution`),device:e.graph.device,shape:{batchSize:1,inputChannels:u,outputChannels:u,inputHeight:c,inputWidth:c,kernelHeight:3,kernelWidth:3,paddingX:1,paddingY:1},input:i,weights:{format:`float32`,values:e.weight(`${t}.conv.weight`)},output:{values:a,status:{complete:o}}})),e.recordNeuralStatus(o,r);let s=e.write(`projector-to-hwc`,a.length,[[`source`,a]],`destination[destinationOffset + index] = source[sourceOffset + (index % ${u}u) * ${l}u + index / ${u}u];`);return z(e,e.normalize(`${t}.bn`,s,l,u,`1e-6`),u,r)},f=B(e,`projector.cv1`,n,l,a,r),p=[0,1].map(t=>e.write(`projector-split`,l*u,[[`source`,f]],`destination[destinationOffset + index] = source[sourceOffset + (index / ${u}u) * ${a}u + ${t*u}u + index % ${u}u];`));for(let e=0;e<3;e++){let t=d(`projector.m.${e}.cv1`,p[p.length-1]);p.push(d(`projector.m.${e}.cv2`,t))}let m=p.length*u,h=e.write(`projector-merge`,l*m,p.map((e,t)=>[`part${t}`,e]),`
let channel = index % ${m}u;
let word = (index / ${m}u) * ${u}u + channel % ${u}u;
switch channel / ${u}u {
  ${p.map((e,t)=>`case ${t}u: { destination[destinationOffset + index] = part${t}[part${t}Offset + word]; }`).join(`
`)}
  default: {}
}
`);return e.normalize(`projector.norm`,B(e,`projector.cv2`,h,l,a,r),l,a,`1e-6`)}var H=`
fn refineBox(reference: vec4f, delta: vec4f) -> vec4f {
  return vec4f(reference.xy + delta.xy * reference.zw, reference.zw * exp(delta.zw));
}
`;function U(e,t,n,r){let{topology:i,classCount:a}=t,{hiddenWidth:o,queryCount:s,inputSize:c,patchSize:l,decoderLayers:u,feedForwardWidth:d}=i,f=c/l,p=f**2,m=`transformer.enc_output`,h=e.normalize(`${m}_norm.0`,e.linear(`${m}.0`,n,[p,o,o],r),p,o,`1e-5`),g=e.linear(`transformer.enc_out_class_embed.0`,h,[p,o,a],r),_=e.integers(`proposal-keys`,p),v=e.integers(`proposal-rows`,p);e.dispatch(`proposal-rank`,p,[[`logits`,g],[`keys`,_,`read_write`],[`rows`,v,`read_write`]],`
// contract-allow: single-invocation bounded class axis, at most 256 checkpoint classes.
var maximum = -3.4028234663852886e38;
for (var classIndex = 0u; classIndex < ${a}u; classIndex++) {
  maximum = max(maximum, logits[logitsOffset + index * ${a}u + classIndex]);
}
let canonicalScore = select(maximum, 0.0, maximum == 0.0);
keys[keysOffset + index] = getOrderedKey(canonicalScore);
rows[rowsOffset + index] = index;
`,S);let y=e.integers(`sorted-proposal-rows`,p);e.add(new k({id:e.name(`sort-proposals`),keys:_,values:v,outputKeys:e.integers(`sorted-proposal-keys`,p),outputValues:y,algorithm:`bitonic`,direction:`descending`}));let b=e.write(`selected-proposal-features`,s*o,[[`source`,h],[`rows`,y]],`let row = rows[rowsOffset + index / ${o}u];
destination[destinationOffset + index] = source[sourceOffset + row * ${o}u + index % ${o}u];`),x=e.boxHead(`transformer.enc_out_bbox_embed.0`,b,s,o,r),C=e.floats(`decoder-reference-boxes`,s*4);e.dispatch(`decoder-reference-boxes`,s,[[`rows`,y],[`deltas`,x],[`learned`,e.weight(`refpoint_embed.weight`)],[`destination`,C,`read_write`]],`
let row = rows[rowsOffset + index];
let center = (vec2f(f32(row % ${f}u), f32(row / ${f}u)) + 0.5) / ${f}.0;
let anchor = vec4f(center, vec2f(0.05));
let base = index * 4u;
let delta = vec4f(deltas[deltasOffset + base], deltas[deltasOffset + base + 1u],
  deltas[deltasOffset + base + 2u], deltas[deltasOffset + base + 3u]);
let learnedDelta = vec4f(learned[learnedOffset + base], learned[learnedOffset + base + 1u],
  learned[learnedOffset + base + 2u], learned[learnedOffset + base + 3u]);
let reference = refineBox(refineBox(anchor, delta), learnedDelta);
for (var component = 0u; component < 4u; component++) {
  destination[destinationOffset + base + component] = reference[component];
}
`,H);let w=W(e,i,C),T=`transformer.decoder.ref_point_head.layers`,E=e.linear(`${T}.0`,w,[s,2*o,o],r,`relu`),D=e.linear(`${T}.1`,E,[s,o,o],r),O=e.weight(`query_feat.weight`);for(let i=0;i<u;i++){let a=`transformer.decoder.layers.${i}`,c=G(e,t,`${a}.self_attn`,O,D,r);O=e.normalize(`${a}.norm1`,c,s,o,`1e-5`,O);let l=K(e,t,`${a}.cross_attn`,e.sum(O,D),n,C,r);O=e.normalize(`${a}.norm2`,l,s,o,`1e-5`,O);let u=e.linear(`${a}.linear1`,O,[s,o,d],r,`relu`),f=e.linear(`${a}.linear2`,u,[s,d,o],r);O=e.normalize(`${a}.norm3`,f,s,o,`1e-5`,O)}let A=e.normalize(`transformer.decoder.norm`,O,s,o,`1e-5`),j=e.linear(`class_embed`,A,[s,o,a],r),M=e.boxHead(`bbox_embed`,A,s,o,r);return{logits:j,boxes:e.write(`regressed-boxes`,s*4,[[`references`,C],[`deltas`,M]],`
let base = (index / 4u) * 4u;
let reference = vec4f(references[referencesOffset + base], references[referencesOffset + base + 1u],
  references[referencesOffset + base + 2u], references[referencesOffset + base + 3u]);
let delta = vec4f(deltas[deltasOffset + base], deltas[deltasOffset + base + 1u],
  deltas[deltasOffset + base + 2u], deltas[deltasOffset + base + 3u]);
destination[destinationOffset + index] = refineBox(reference, delta)[index % 4u];
`,H)}}function W(e,t,n){let{hiddenWidth:r,queryCount:i}=t,a=r/2;return e.write(`reference-sine`,i*2*r,[[`reference`,n]],`
let channel = index % ${2*r}u;
let axis = channel / ${a}u;
let lane = channel % ${a}u;
let component = select(axis, axis ^ 1u, axis < 2u);
let referenceIndex = (index / ${2*r}u) * 4u + component;
let angle = reference[referenceOffset + referenceIndex] * 6.283185307179586 /
  pow(10000.0, f32((lane / 2u) * 2u) / ${a}.0);
destination[destinationOffset + index] = select(sin(angle), cos(angle), lane % 2u != 0u);
`)}function G(e,t,n,r,i,a){let{queryCount:o,hiddenWidth:s}=t.topology,c=A(t.topology),l=c.queryWidth,u=o*s,d=e.sum(r,i),f=(t,r)=>{let i=e.linear(`${n}.${t}`,r,[o,s,s],a);return e.write(`self-attention-heads`,u,[[`source`,i]],`
let head = index / ${o*l}u;
let row = (index / ${l}u) % ${o}u;
let channel = head * ${l}u + index % ${l}u;
destination[destinationOffset + index] = source[sourceOffset + row * ${s}u + channel];
`)},p=f(`query`,d),m=f(`key`,d),h=f(`value`,r),_=e.floats(`self-attention-values`,u),v=e.integers(`self-attention-complete`,1);e.add(new g({id:e.name(`decoder-self-attention`),device:e.graph.device,...c,query:p,key:m,inputValues:h,output:{values:_,status:{complete:v}}})),e.recordNeuralStatus(v,a);let y=e.write(`merge-self-attention-heads`,u,[[`source`,_]],`
let row = index / ${s}u;
let channel = index % ${s}u;
let head = channel / ${l}u;
destination[destinationOffset + index] =
  source[sourceOffset + (head * ${o}u + row) * ${l}u + channel % ${l}u];
`);return e.linear(`${n}.out_proj`,y,[o,s,s],a)}function K(e,t,n,r,i,a,o){let{queryCount:s,hiddenWidth:c,crossAttentionHeads:l,inputSize:u,patchSize:d}=t.topology,f=u/d,p=f**2,m=e.linear(`${n}.value_proj`,i,[p,c,c],o),h=e.write(`deformable-values-chw`,p*c,[[`source`,m]],`destination[destinationOffset + index] = source[sourceOffset + (index % ${p}u) * ${c}u + index / ${p}u];`),g=e.linear(`${n}.sampling_offsets`,r,[s,c,l*4],o),_=e.linear(`${n}.attention_weights`,r,[s,c,l*2],o),v=l*3*p,y=e.floats(`deformable-offsets`,v*2),b=e.floats(`deformable-modulation`,v);e.dispatch(`deformable-sampling`,v,[[`learnedOffsets`,g],[`logits`,_],[`references`,a],[`convolutionOffsets`,y,`read_write`],[`modulation`,b,`read_write`]],`
let pixel = index % ${p}u;
let tap = (index / ${p}u) % 3u;
let head = index / ${p*3}u;
let offsetWord = (head * 3u + tap) * ${p*2}u + pixel;
var displacement = vec2f(33554432.0);
var probability = 0.0;
if (pixel < ${s}u && tap < 2u) {
  let referenceWord = referencesOffset + pixel * 4u;
  let center = vec2f(references[referenceWord], references[referenceWord + 1u]);
  let extent = vec2f(references[referenceWord + 2u], references[referenceWord + 3u]);
  let learnedWord = learnedOffsetsOffset + (pixel * ${l}u + head) * 4u + tap * 2u;
  let learned = vec2f(learnedOffsets[learnedWord], learnedOffsets[learnedWord + 1u]);
  // RF-DETR uses box-relative offsets divided by twice the sample count.
  let normalized = center + learned * extent * 0.25;
  let pixelCenter = normalized * ${f}.0 - vec2f(0.5);
  let convolutionCenter = vec2f(f32(pixel % ${f}u) + f32(tap) - 1.0, f32(pixel / ${f}u));
  displacement = pixelCenter - convolutionCenter;
  let logitWord = logitsOffset + (pixel * ${l}u + head) * 2u;
  let first = logits[logitWord];
  let second = logits[logitWord + 1u];
  let maximum = max(first, second);
  let firstWeight = exp(first - maximum);
  let secondWeight = exp(second - maximum);
  probability = select(firstWeight, secondWeight, tap == 1u) / (firstWeight + secondWeight);
}
convolutionOffsets[convolutionOffsetsOffset + offsetWord] = displacement.y;
convolutionOffsets[convolutionOffsetsOffset + offsetWord + ${p}u] = displacement.x;
modulation[modulationOffset + index] = probability;
`);let x=e.floats(`deformable-unit-weights`,c*3);e.dispatch(`deformable-unit-weights`,x.length,[[`weights`,x,`read_write`]],`weights[weightsOffset + index] = 1.0;`);let S=e.floats(`deformable-values`,p*c),C=e.integers(`deformable-complete`,1);e.add(new T({id:e.name(`decoder-deformable-attention`),device:e.graph.device,shape:{batchSize:1,inputHeight:f,inputWidth:f,inputChannels:c,outputChannels:c,kernelHeight:1,kernelWidth:3,paddingX:1},input:h,groups:c,offsetGroups:l,offsets:y,modulation:b,weights:{format:`float32`,values:x},output:{values:S,status:{complete:C}}})),e.recordNeuralStatus(C,o);let w=e.write(`deformable-values-hwc`,s*c,[[`source`,S]],`destination[destinationOffset + index] = source[sourceOffset + (index % ${c}u) * ${p}u + index / ${c}u];`);return e.linear(`${n}.output_proj`,w,[s,c,c],o)}var q=class{graph;id;layout;buffers;namespace;nodes=[];tensors=new Map;serial=0;constructor(e,t,n,r,i=t){this.graph=e,this.id=t,this.layout=n,this.buffers=r,this.namespace=i}name(e){return`${this.namespace}-${e}-${this.serial++}`}floats(e,t){return N(this.graph,this.name(e),`float32`,t)}integers(e,t){return N(this.graph,this.name(e),`uint32`,t)}weight(e){let t=this.tensors.get(e);if(t)return t;let{buffer:n,offset:r,shape:i}=this.layout.tensors[e],a=this.buffers[n],o=this.graph.createDataView(a.buffer,{format:`float32`,byteOffset:a.byteOffset+r*4,length:i.reduce((e,t)=>e*t,1)});return this.tensors.set(e,o),o}slice(e,t,n){return this.graph.createDataView(e.buffer,{format:`float32`,byteOffset:e.byteOffset+t*4,length:n})}dispatch(e,t,n,r,i,a=64,o=!0){this.nodes.push(F(this.graph,{id:this.name(e),operation:this.id,invocationCount:t,bindings:n.map(([e,t,n])=>P(e,t,n)),body:r,declarations:i,workgroupSize:a,guardIndex:o}))}write(e,t,n,r,i){let a=this.floats(e,t);return this.dispatch(e,t,[...n,[`destination`,a,`read_write`]],r,i),a}add(e){this.nodes.push(...e.getCommandNodes(this.graph))}recordNeuralStatus(e,t){this.dispatch(`check-neural-status`,1,[[`complete`,e],[`invalid`,t,`atomic`]],`if (complete[completeOffset] == 0u) { atomicOr(&invalid[invalidOffset], 1u); }`)}linear(e,t,n,r,i=`identity`,a=!0){let[o,s,c]=n,l=this.floats(`linear-values`,o*c),u=this.integers(`linear-complete`,1);return this.add(new ie({id:this.name(`linear`),device:this.graph.device,output:{values:l,status:{complete:u}},rowCount:o,innerWidth:s,columnCount:c,left:t,right:{format:`float32`,values:this.weight(`${e}.weight`)},bias:a?this.weight(`${e}.bias`):void 0,activation:i})),this.recordNeuralStatus(u,r),l}normalize(e,t,n,r,i,a){let o=a?this.sum(t,a):t,s=this.floats(`norm-values`,n*r);return this.dispatch(`layer-norm`,n,[[`source`,o],[`gain`,this.weight(`${e}.weight`)],[`shift`,this.weight(`${e}.bias`)],[`destination`,s,`read_write`]],y(r,0).replace(`sqrt(1e-6)`,`sqrt(${i})`)),s}sum(e,t){return this.write(`residual-sum`,e.length,[[`first`,e],[`second`,t]],`destination[destinationOffset + index] = first[firstOffset + index] + second[secondOffset + index];`)}boxHead(e,t,n,r,i){let a=this.linear(`${e}.layers.0`,t,[n,r,r],i,`relu`),o=this.linear(`${e}.layers.1`,a,[n,r,r],i,`relu`);return this.linear(`${e}.layers.2`,o,[n,r,4],i)}},J=`let center = vec2f(boxes[word], boxes[word + 1u]);
let extent = vec2f(boxes[word + 2u], boxes[word + 3u]);`,Y=`let first = clamp(center - 0.5 * extent, vec2f(0.0), vec2f(1.0));
let second = clamp(center + 0.5 * extent, vec2f(0.0), vec2f(1.0));`;function X(e,t,n,r,i){let{topology:a,classCount:o,pointPixels:s,parameters:c,output:l}=t,{queryCount:u,inputSize:d}=a,f=e.integers(`usable-frame`,1);e.dispatch(`check-frame`,1,[[`parameters`,c],[`invalid`,i],[`frame`,f,`read_write`]],`
let threshold = parameters[parametersOffset];
let determinant = parameters[parametersOffset + 1u] * parameters[parametersOffset + 5u] -
  parameters[parametersOffset + 2u] * parameters[parametersOffset + 4u];
var valid = invalid[invalidOffset] == 0u && threshold >= 0.0 && threshold <= 1.0 &&
  isFiniteValue(determinant) && determinant != 0.0;
for (var word = 0u; word < 7u; word++) {
  valid = valid && isFiniteValue(parameters[parametersOffset + word]);
}
frame[frameOffset] = u32(valid);
`,C);let p=e.floats(`affine-boxes`,u*4),m=e.integers(`usable-queries`,u),h=e.integers(`invalid-queries`,u),g=e.integers(`finite-logits`,u);e.dispatch(`prepare-affine-boxes`,u,[[`boxes`,n],[`logits`,r],[`parameters`,c],[`frame`,f],[`bounds`,p,`read_write`],[`usable`,m,`read_write`],[`invalidQueries`,h,`read_write`],[`finiteLogits`,g,`read_write`]],`
usable[usableOffset + index] = 0u;
invalidQueries[invalidQueriesOffset + index] = 0u;
finiteLogits[finiteLogitsOffset + index] = 0u;
if (frame[frameOffset] == 0u) { return; }
let word = boxesOffset + index * 4u;
${J}
var logitsUsable = true;
// contract-allow: single-invocation bounded class axis, at most 256 checkpoint classes.
for (var classIndex = 0u; classIndex < ${o}u; classIndex++) {
  logitsUsable = logitsUsable && isFiniteValue(logits[logitsOffset + index * ${o}u + classIndex]);
}
finiteLogits[finiteLogitsOffset + index] = u32(logitsUsable);
let boxUsable = isFiniteValue(center.x) && isFiniteValue(center.y) &&
  isFiniteValue(extent.x) && isFiniteValue(extent.y) && all(extent > vec2f(0.0));
if (!boxUsable || !logitsUsable) {
  invalidQueries[invalidQueriesOffset + index] = 1u;
  return;
}
${Y}
// A box entirely outside the image has no intersection to report.
if (any(first >= second)) { return; }
let lower = first * ${d}.0 - vec2f(${s?`0.5`:`0.0`});
let upper = second * ${d}.0 - vec2f(${s?`0.5`:`0.0`});
let column = vec2f(parameters[parametersOffset + 1u], parameters[parametersOffset + 4u]);
let row = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 5u]);
let origin = vec2f(parameters[parametersOffset + 3u], parameters[parametersOffset + 6u]);
let columnFirst = column * lower.x;
let columnLast = column * upper.x;
let rowFirst = row * lower.y;
let rowLast = row * upper.y;
let minimum = origin + min(columnFirst, columnLast) + min(rowFirst, rowLast);
let maximum = origin + max(columnFirst, columnLast) + max(rowFirst, rowLast);
if (!isFiniteValue(minimum.x) || !isFiniteValue(minimum.y) ||
    !isFiniteValue(maximum.x) || !isFiniteValue(maximum.y) || any(minimum >= maximum)) {
  invalidQueries[invalidQueriesOffset + index] = 1u;
  return;
}
let outputWord = boundsOffset + index * 4u;
bounds[outputWord] = minimum.x;
bounds[outputWord + 1u] = minimum.y;
bounds[outputWord + 2u] = maximum.x;
bounds[outputWord + 3u] = maximum.y;
usable[usableOffset + index] = 1u;
`,C);let _=u*o,v=e.integers(`candidate-keys`,_),y=e.integers(`candidate-ids`,_);e.dispatch(`score-query-class-pairs`,_,[[`logits`,r],[`finiteLogits`,g],[`keys`,v,`read_write`],[`ids`,y,`read_write`]],`
ids[idsOffset + index] = index;
var score = 0.0;
if (finiteLogits[finiteLogitsOffset + index / ${o}u] != 0u) {
  let logit = logits[logitsOffset + index];
  let tail = exp(-abs(logit));
  score = select(tail, 1.0, logit >= 0.0) / (1.0 + tail);
}
keys[keysOffset + index] = bitcast<u32>(score);
`);let b=e.integers(`sorted-candidate-keys`,_),x=e.integers(`sorted-candidate-ids`,_);e.add(new k({id:e.name(`sort-detections`),keys:v,values:y,outputKeys:b,outputValues:x,algorithm:`bitonic`,direction:`descending`}));let S=e.graph.createDataView(x.buffer,{format:`uint32`,byteOffset:x.byteOffset,length:u}),w=e.integers(`accepted-candidates`,u);e.dispatch(`filter-ranked-detections`,u,[[`sortedKeys`,b],[`topIds`,S],[`usable`,m],[`parameters`,c],[`accepted`,w,`read_write`]],`
let candidate = topIds[topIdsOffset + index];
let score = bitcast<f32>(sortedKeys[sortedKeysOffset + index]);
accepted[acceptedOffset + index] = u32(
  score > parameters[parametersOffset] && usable[usableOffset + candidate / ${o}u] != 0u
);
`);let T=e.integers(`compact-detection-ids`,u),E=e.integers(`required-count`,1),D=e.integers(`invalid-count`,1);e.add(new I({id:e.name(`compact-detections`),input:S,flags:w,output:T,count:E})),e.add(new ae({id:e.name(`reduce-invalid-count`),input:h,operation:`sum`,output:D}));let O=l.boxes.length;e.dispatch(`publish-detections`,O,[[`keys`,v],[`compactIds`,T],[`required`,E],[`bounds`,p],[`destination`,l.boxes,`read_write`],[`scores`,l.scores,`read_write`],[`classIds`,l.classIds,`read_write`],[`queryIds`,l.queryIds,`read_write`]],`
if (index >= required[requiredOffset]) { return; }
let candidate = compactIds[compactIdsOffset + index];
let query = candidate / ${o}u;
let sourceWord = boundsOffset + query * 4u;
let destinationWord = destinationOffset + index * 4u;
for (var component = 0u; component < 4u; component++) {
  destination[destinationWord + component] = bounds[sourceWord + component];
}
scores[scoresOffset + index] = bitcast<f32>(keys[keysOffset + candidate]);
classIds[classIdsOffset + index] = candidate % ${o}u;
queryIds[queryIdsOffset + index] = query;
`);let{pixelBoxes:A}=l;A!==void 0&&e.dispatch(`publish-pixel-boxes`,O,[[`compactIds`,T],[`required`,E],[`boxes`,n],[`pixelBoxes`,A,`read_write`]],`
if (index >= required[requiredOffset]) { return; }
let candidate = compactIds[compactIdsOffset + index];
let query = candidate / ${o}u;
let word = boxesOffset + query * 4u;
${J}
${Y}
let lower = first * ${d}.0;
let upper = second * ${d}.0;
let destinationWord = pixelBoxesOffset + index * 4u;
pixelBoxes[destinationWord] = lower.x;
pixelBoxes[destinationWord + 1u] = lower.y;
pixelBoxes[destinationWord + 2u] = upper.x;
pixelBoxes[destinationWord + 3u] = upper.y;
`),e.dispatch(`publish-status`,1,[[`frame`,f],[`required`,E],[`rejected`,D],[`count`,l.status.count,`read_write`],[`requiredCount`,l.status.requiredCount,`read_write`],[`overflow`,l.status.overflow,`read_write`],[`complete`,l.status.complete,`read_write`],[`invalidCount`,l.status.invalidCount,`read_write`]],`
let total = required[requiredOffset];
let invalidRows = rejected[rejectedOffset];
let dropped = total > ${O}u;
count[countOffset] = min(total, ${O}u);
requiredCount[requiredCountOffset] = total;
overflow[overflowOffset] = u32(dropped);
invalidCount[invalidCountOffset] = invalidRows;
complete[completeOffset] = u32(frame[frameOffset] != 0u && !dropped && invalidRows == 0u);
`)}var oe=[`red`,`green`,`blue`],se=[`count`,`requiredCount`,`overflow`,`complete`,`invalidCount`],ce=class{id;estimatedCommandNodeCount;plan;cache=new WeakMap;constructor(e){this.plan=Z(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){let t=this.cache.get(e);if(t)return t;let n=Object.freeze(Q(e,this.plan));return this.cache.set(e,n),n}};function le(e,n,i,a){t(e,!!n,`grid must supply width, height, affine and pixelInterpretation`);let o=r(n,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`]),{width:s,height:c,affine:l,pixelInterpretation:u}=o;d(e,`grid.width`,s,i.inputSize,i.inputSize),d(e,`grid.height`,c,i.inputSize,i.inputSize),t(e,u===`area`||u===`point`,`grid.pixelInterpretation must be 'area' or 'point'`);let f=j(e,l),p=b({...o,affine:f});return M(e,p.coordinateReferenceSystem,a.frame),p}function Z(c,g){let{id:v=ee,device:y,grid:b,spatialContext:x,model:S=`nano`,classCount:C=91,image:w,weights:T,parameters:E,output:D}=r(c,[`id`,`device`,`grid`,`spatialContext`,`model`,`classCount`,`image`,`weights`,`parameters`,`output`]);t(v,y?.type===`webgpu`,`device must support WebGPU compute`);let O=a(v,x),k=g??ne(v,S),{width:j,height:M,pixelInterpretation:N}=le(v,b,k,O),P=j*M;t(v,Array.isArray(w)&&w.length===3,`image must supply three RGB buffer bands`),t(v,!!T,`weights must supply packed float32 buffers`);let{buffers:F,maximumBufferBytes:ie=re}=r(T,[`buffers`,`maximumBufferBytes`]),{layout:I,backboneLayout:ae,backboneModel:L}=te(v,k,C,ie);t(v,Array.isArray(F),`weights.buffers must be an array of packed float32 shards`);let R=[...F];l(v,`weights.buffers`,R,I.bufferLengths.length);let{limits:z}=y,B=(r,i,a,o)=>{f(i,[a],{id:v,contributor:`GPUImageObjectDetection`},r),l(v,r,i,o),t(v,(i.buffer.usage&e.STORAGE)!==0,`${r} buffer usage must include Buffer.STORAGE`);let c=i.byteOffset-n(i)*4,d=i.byteOffset-c+o*i.rowByteLength;return t(v,c%z.minStorageBufferOffsetAlignment===0,`${r} binding offset must be a multiple of ${z.minStorageBufferOffsetAlignment}`),u(v,`${r} binding end`,c+d,i.buffer.byteLength),u(v,`${r} buffer bytes`,i.buffer.byteLength,z.maxBufferSize,`maxBufferSize`),s(y,v,r,d,`reduce the tensor or its shard size`),i},V={};for(let[e,n]of oe.entries()){let i=`image[${e}]`,a=w[e];t(v,!!a,`${i} must supply an RGB float32 buffer band`);let{format:o,storage:s,validity:c,scale:l,offset:u,noDataValue:d}=r(a,[`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);t(v,o===`float32`&&s?.kind===`buffer`,`${i} must be a float32 buffer band`),t(v,(l===void 0||l===1)&&(u===void 0||u===0)&&d===void 0,`${i} requires identity scale/offset and undefined noDataValue; supply validity to mark missing samples`),V[n]=B(`${i}.storage.values`,s.values,`float32`,P),c!==void 0&&(V[`${n}Mask`]=B(`${i}.validity`,c,`uint32`,P))}B(`parameters`,E,`float32`,7);for(let[e,n]of R.entries()){let r=`weights.buffers[${e}]`;B(r,n,`float32`,I.bufferLengths[e]),t(v,n.byteOffset%256==0,`${r}.byteOffset must be aligned to 256 bytes`)}t(v,!!D,`output must supply detection columns and status`);let{boxes:H,pixelBoxes:U,scores:W,classIds:G,queryIds:K,status:q}=r(D,[`boxes`,`pixelBoxes`,`scores`,`classIds`,`queryIds`,`status`]);t(v,!!H,`output.boxes must be a packed float32x4 view`);let J=H.length;d(v,`output.boxes capacity`,J,1,k.queryCount),t(v,!!q,`output.status must supply the named scalar views`);let Y=i(v,q,se),X={"output.boxes":B(`output.boxes`,H,`float32x4`,J),"output.scores":B(`output.scores`,W,`float32`,J),"output.classIds":B(`output.classIds`,G,`uint32`,J),"output.queryIds":B(`output.queryIds`,K,`uint32`,J)};for(let e of se)X[`output.status.${e}`]=B(`output.status.${e}`,Y[e],`uint32`,1);o(v,X,{strictAlignedBindings:!0}),U!==void 0&&(X[`output.pixelBoxes`]=B(`output.pixelBoxes`,U,`float32x4`,J),o(v,X,{separateDispatches:!0}));let ce={...V,parameters:E,...Object.fromEntries(R.map((e,t)=>[`weights.buffers[${t}]`,e]))};m(v,X,ce);let Z=(j/k.patchSize)**2,Q=Z+4,$=k.queryCount*C,ue=Math.max(3*P,4*Q*k.backboneWidth,Z*k.backboneWidth*k.featureStages.length,k.queryCount*k.feedForwardWidth,Z*k.hiddenWidth,k.crossAttentionHeads*Z*6,$,2**Math.ceil(Math.log2(Math.max(Z,$)))),de=h(`${v} decoder self-attention`,y,{...A(k),parameters:!1}),fe=Math.max(4*ue+256,de.leadingScratch*4);s(y,v,`largest planned scratch`,fe,`reduce the model or class count`),u(v,`largest planned scratch bytes`,fe,z.maxBufferSize,`maxBufferSize`),u(v,`kernel storage bindings`,8,z.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),u(v,`kernel bindings per group`,8,z.maxBindingsPerBindGroup,`maxBindingsPerBindGroup`),u(v,`kernel bind groups`,1,z.maxBindGroups,`maxBindGroups`),u(v,`sort workgroup width`,256,z.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),u(v,`matrix workgroup height`,16,z.maxComputeWorkgroupSizeY,`maxComputeWorkgroupSizeY`),u(v,`kernel workgroup invocations`,256,z.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`),u(v,`kernel workgroup memory bytes`,Math.max(8192,_(Q),de.tile.bytes),z.maxComputeWorkgroupStorageSize,`maxComputeWorkgroupStorageSize`);let pe=Math.max(Math.ceil(ue/64),Q*k.backboneHeads,Math.ceil(de.invocationCount/64));u(v,`planned dispatch workgroups`,pe,z.maxComputeWorkgroupsPerDimension**3,`maxComputeWorkgroupsPerDimension cubed`);let me=e=>{let t=Math.ceil(Math.log2(e));return 3+t*(t+1)/2},he=14*L.blockCount+80*k.decoderLayers+180+me(Z)+me($)+Number(U!==void 0);return p(v,he),{id:v,device:y,topology:k,classCount:C,inputs:V,layout:I,backboneLayout:ae,backboneModel:L,weightViews:R,borrowed:ce,outputs:X,parameters:E,pointPixels:N===`point`,output:{boxes:H,pixelBoxes:U,scores:W,classIds:G,queryIds:K,status:Y},largestScratchBytes:fe,estimatedCommandNodeCount:he}}function Q(e,n){let{id:r,device:i,borrowed:a,outputs:o,largestScratchBytes:l}=n;t(r,e.device===i,`graph.device must match device`),c(r,e,[...Object.values(a),...Object.values(o)]),s(e.device,r,`largest planned scratch`,l,`reduce the model or class count`);let u=new q(e,r,n.layout,n.weightViews),{memory:d,invalid:f}=L(u,n),{boxes:p,logits:m}=U(u,n,d,f);return X(u,n,p,m,f),u.nodes}export{q as a,X as i,se as n,le as r,ce as t};