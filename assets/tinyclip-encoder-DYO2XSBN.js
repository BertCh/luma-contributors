import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,_ as n,v as r,w as i,x as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{a as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as u}from"./gpu-neural-convolution-DS14Q7wQ.js";import{t as d}from"./gpu-neural-flash-attention-BQWmPz17.js";import{t as f}from"./gpu-neural-mat-mul-BDyfHU_6.js";import{t as p}from"./gpu-neural-residual-layer-norm-BeTu_mkH.js";import{d as m,s as ee,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as g,r as _}from"./wgsl-common-BKrfDSni.js";import{a as v,n as y,t as b}from"./tinyclip-parameters-W5VP7Z3a.js";import{n as x}from"./define-run-CmSjKmXo.js";import{a as S}from"./pointer-overlay-BrluZLp7.js";import{Do as C}from"./entry-preview-BpX85BBF.js";function w(e=1e-5){return a(`neural-residual-layer-norm`,`epsilon`,e,2**-126),new Float32Array([e])}function T(e,t){let{rowCount:n,vocabularySize:r,startTokenId:i,endTokenId:a}=e;return{embedding:`
let row = index / ${t}u;
let channel = index % ${t}u;
let endPosition = endTokenPosition[endTokenPositionOffset];
var component = 0.0;
if (row <= endPosition) {
  let tokenId = min(tokenIds[tokenIdsOffset + row], ${r-1}u);
  component = tokenEmbedding[tokenEmbeddingOffset + tokenId * ${t}u + channel]
    + positionEmbedding[positionEmbeddingOffset + index];
}
destination[destinationOffset + index] = component;
`,causalMask:`
let queryRow = index / ${n}u;
let keyRow = index % ${n}u;
attentionMask[attentionMaskOffset + index] =
  bitcast<f32>(select(0u, 0xff800000u, keyRow > queryRow));
`,pool:`
let lane = localInvocationIndex;
let endPosition = endTokenPosition[endTokenPositionOffset];
var invalid = u32(endPosition == 0u || endPosition >= ${n}u);
for (var row = lane; row < ${n}u; row += 64u) {
  if (row <= endPosition) {
    let tokenId = tokenIds[tokenIdsOffset + row];
    let expectedSpecial = select(${i}u, ${a}u, row == endPosition);
    let boundary = row == 0u || row == endPosition;
    let validToken = select(tokenId < ${r}u
      && tokenId != ${i}u && tokenId != ${a}u, tokenId == expectedSpecial, boundary);
    invalid |= u32(!validToken);
  }
}
invalidTokens[lane] = invalid;
workgroupBarrier();
for (var stride = 32u; stride > 0u; stride >>= 1u) {
  if (lane < stride) { invalidTokens[lane] |= invalidTokens[lane + stride]; }
  workgroupBarrier();
}
let valid = invalidTokens[0] == 0u;
if (lane == 0u && !valid) { modelComplete[modelCompleteOffset] = 0u; }
for (var channel = lane; channel < ${t}u; channel += 64u) {
  var component = 0.0;
  if (valid) {
    component = source[sourceOffset + endPosition * ${t}u + channel];
  }
  destination[destinationOffset + channel] = component;
}
`}}function E(e,t){return`
let row = index / ${e}u;
let channel = index % ${e}u;
var component = classEmbedding[classEmbeddingOffset + channel];
if (row > 0u) {
  component = patches[patchesOffset + channel * ${t}u + row - 1u];
}
destination[destinationOffset + index] = component + positionEmbedding[positionEmbeddingOffset + index];
`}function D(e,t,n){return`
let row = index / ${e}u;
let channel = index % ${e}u;
let head = channel / ${t}u;
let headChannel = channel % ${t}u;
let headIndex = (head * ${n}u + row) * ${t}u + headChannel;
`}var O=`
let value = source[sourceOffset + index];
var activated = getNaN();
if (isFiniteValue(value)) {
  let absolute = abs(value) * 0.7071067812;
  // Beyond |value| = 16, the negative GELU tail is smaller than the least
  // float32 subnormal. Avoid squaring arbitrarily large activations.
  if (abs(value) >= 16.0) {
    activated = max(value, 0.0);
  } else {
    let inverse = 1.0 / (1.0 + 0.3275911 * absolute);
    let polynomial = ((((1.061405429 * inverse - 1.453152027) * inverse
      + 1.421413741) * inverse - 0.284496736) * inverse + 0.254829592) * inverse;
    let tailCoefficient = 0.5 * polynomial;
    let exponent = -absolute * absolute;
    if (value < -1.0) {
      // Include value in the coefficient before exponentiation so the
      // intermediate probability cannot underflow before the activation.
      activated = -exp(exponent + log(-value * tailCoefficient));
    } else {
      let tailProbability = tailCoefficient * exp(exponent);
      activated = value * select(tailProbability, 1.0 - tailProbability, value >= 0.0);
    }
  }
}
destination[destinationOffset + index] = activated;
`;function k(e){return`
let lane = localInvocationIndex;
var magnitude = 0.0;
for (var channel = lane; channel < ${e}u; channel += 64u) {
  let value = pooledEmbedding[pooledEmbeddingOffset + channel];
  if (!isFiniteValue(value)) { magnitude = -1.0; }
  else if (magnitude >= 0.0) { magnitude = max(magnitude, abs(value)); }
}
parts[lane] = magnitude;
workgroupBarrier();
for (var stride = 32u; stride > 0u; stride >>= 1u) {
  if (lane < stride) {
    let left = parts[lane];
    let right = parts[lane + stride];
    parts[lane] = select(max(left, right), -1.0, min(left, right) < 0.0);
  }
  workgroupBarrier();
}
let maximum = parts[0];
workgroupBarrier();
let usable = maximum > 0.0 && modelComplete[modelCompleteOffset] == 1u;
var squareSum = 0.0;
if (usable) {
  for (var channel = lane; channel < ${e}u; channel += 64u) {
    let scaled = pooledEmbedding[pooledEmbeddingOffset + channel] / maximum;
    squareSum += scaled * scaled;
  }
}
parts[lane] = squareSum;
workgroupBarrier();
for (var stride = 32u; stride > 0u; stride >>= 1u) {
  if (lane < stride) { parts[lane] += parts[lane + stride]; }
  workgroupBarrier();
}
let sum = parts[0];
let valid = usable && isFiniteValue(sum) && sum > 0.0;
for (var channel = lane; channel < ${e}u; channel += 64u) {
  var value = 0.0;
  if (valid) { value = (pooledEmbedding[pooledEmbeddingOffset + channel] / maximum) * inverseSqrt(sum); }
  embedding[embeddingOffset + channel] = value;
}
if (lane == 0u) { complete[completeOffset] = u32(valid); }
`}function A(e,t){let{id:n,tower:r,width:i,headCount:a,hiddenWidth:s,embeddingWidth:c,positionEmbedding:l,parameters:v,output:y}=t,{device:x}=e,S=r.rowCount,C=S*i,w=i/a,A=(t,r)=>o(e,`${n}-${t}`,`float32`,r),j=o(e,`${n}-stage-complete`,`uint32`,1),M=o(e,`${n}-model-complete`,`uint32`,1),N=[h(e,{id:`${n}-initialize`,operation:b,view:M,type:`u32`,value:`1u`})];function P(t,r,i,a,o,s=!0){N.push(ee(e,{id:`${n}-${t}`,operation:b,invocationCount:r,workgroupSize:64,bindings:i,body:a,declarations:o,guardIndex:s}))}function F(t,n){N.push(...n.getCommandNodes(e)),P(`${t}-certificate`,1,[m(`stageComplete`,j),m(`modelComplete`,M,`read_write`)],`modelComplete[modelCompleteOffset] &= stageComplete[stageCompleteOffset];`)}function I(e,t,r,a,o,s,c){F(e,new p({id:`${n}-${e}`,device:x,rowCount:a,width:i,input:t,residual:s,scale:o.scale,shift:o.shift,parameters:v,output:{values:r,status:{complete:j},residualSum:c}}))}function L(e,t,r,i,a,o,s){F(e,new f({id:`${n}-${e}`,device:x,rowCount:S,innerWidth:i,columnCount:a,left:t,right:{format:`float32`,values:o.weights},transposeRight:!0,bias:o.bias,residual:s,output:{values:r,status:{complete:j}}}))}let R=A(`embedded`,C),z=R,B;if(r.kind===`image`){let e=S-1,t=A(`patches`,e*i);F(`patch-projection`,new u({id:`${n}-patch-projection`,device:x,input:r.image,weights:{format:`float32`,values:r.patchEmbedding},shape:{batchSize:1,inputChannels:3,outputChannels:i,inputHeight:r.imageSize,inputWidth:r.imageSize,kernelHeight:r.patchSize,kernelWidth:r.patchSize,strideY:r.patchSize,strideX:r.patchSize},output:{values:t,status:{complete:j}}})),P(`image-embedding`,C,[m(`classEmbedding`,r.classEmbedding),m(`patches`,t),m(`positionEmbedding`,l),m(`destination`,R,`read_write`)],E(i,e)),z=A(`image-input-norm`,C),I(`image-input-norm`,R,z,S,r.inputNorm)}else{let e=T(r,i);P(`text-embedding`,C,[m(`tokenIds`,r.tokenIds),m(`endTokenPosition`,r.endTokenPosition),m(`tokenEmbedding`,r.tokenEmbedding),m(`positionEmbedding`,l),m(`destination`,R,`read_write`)],e.embedding),B=A(`causal-mask`,S*S),P(`causal-mask`,S*S,[m(`attentionMask`,B,`read_write`)],e.causalMask)}let V=A(`normalized-attention`,C),H=A(`query-rows`,C),U=A(`key-rows`,C),W=A(`value-rows`,C),G=A(`query-heads`,C),K=A(`key-heads`,C),q=A(`value-heads`,C),J=A(`attended-heads`,C),Y=A(`attended-rows`,C),X=A(`projected-attention`,C),Z=A(`attention-residual`,C),Q=A(`normalized-feedforward`,C),te=A(`expanded`,S*s),ne=A(`activated`,S*s),re=A(`block-output`,C),ie=D(i,w,S);for(let[e,r]of t.blocks.entries()){let t=`block-${e}`;I(`${t}-attention-norm`,z,V,S,r.attentionNorm),L(`${t}-query`,V,H,i,i,r.query),L(`${t}-key`,V,U,i,i,r.key),L(`${t}-value`,V,W,i,i,r.value),P(`${t}-split-heads`,C,[m(`queryRows`,H),m(`keyRows`,U),m(`valueRows`,W),m(`queryHeads`,G,`read_write`),m(`keyHeads`,K,`read_write`),m(`valueHeads`,q,`read_write`)],ie+`
queryHeads[queryHeadsOffset + headIndex] = queryRows[queryRowsOffset + index];
keyHeads[keyHeadsOffset + headIndex] = keyRows[keyRowsOffset + index];
valueHeads[valueHeadsOffset + headIndex] = valueRows[valueRowsOffset + index];
`),F(`${t}-attention`,new d({id:`${n}-${t}-attention`,device:x,batchSize:1,headCount:a,queryCount:S,keyCount:S,queryWidth:w,valueWidth:w,query:G,key:K,inputValues:q,mask:B&&{values:B,shape:[1,1,S,S]},output:{values:J,status:{complete:j}}})),P(`${t}-join-heads`,C,[m(`attendedHeads`,J),m(`attendedRows`,Y,`read_write`)],ie+`attendedRows[attendedRowsOffset + index] = attendedHeads[attendedHeadsOffset + headIndex];`),L(`${t}-attention-output`,Y,X,i,i,r.attentionOutput),I(`${t}-feedforward-norm`,X,Q,S,r.feedForwardNorm,z,Z),L(`${t}-expand`,Q,te,i,s,r.feedForwardExpansion),P(`${t}-gelu`,S*s,[m(`source`,te),m(`destination`,ne,`read_write`)],O,_+g),L(`${t}-feedforward-output`,ne,re,s,i,r.feedForwardOutput,Z),z=re}let $=A(`pool`,i);r.kind===`text`?P(`pool-end-token`,64,[m(`tokenIds`,r.tokenIds),m(`endTokenPosition`,r.endTokenPosition),m(`source`,z),m(`destination`,$,`read_write`),m(`modelComplete`,M,`read_write`)],T(r,i).pool,`var<workgroup> invalidTokens: array<u32, 64>;`,!1):P(`pool-class-token`,i,[m(`source`,z),m(`destination`,$,`read_write`)],`destination[destinationOffset + index] = source[sourceOffset + index];`);let ae=A(`normalized-pool`,i);return I(`output-norm`,$,ae,1,t.outputNorm),F(`projection`,new f({id:`${n}-projection`,device:x,rowCount:1,innerWidth:i,columnCount:c,left:ae,right:{format:`float32`,values:t.projection},output:{values:y.pooledEmbedding,status:{complete:j}}})),P(`unit-embedding`,64,[m(`pooledEmbedding`,y.pooledEmbedding),m(`modelComplete`,M),m(`embedding`,y.embedding,`read_write`),m(`complete`,y.status.complete,`read_write`)],k(c),`${g}\nvar<workgroup> parts: array<f32, 64>;`,!1),N}function j(t){let{id:r=b,tower:a,modelWidth:o,headCount:l,hiddenWidth:u,embeddingWidth:d,parameters:f,positionEmbedding:p,blocks:m,outputNorm:ee,projection:h,output:g}=s(t,[`id`,`tower`,`modelWidth`,`headCount`,`hiddenWidth`,`embeddingWidth`,`parameters`,`positionEmbedding`,`blocks`,`outputNorm`,`projection`,`output`]),_=y;n(r,`modelWidth`,o,1,_.maximumWidth),n(r,`headCount`,l,1,_.maximumHeadCount),e(r,o%l===0,`headCount must divide modelWidth`),n(r,`hiddenWidth`,u,1,_.maximumHiddenWidth),n(r,`embeddingWidth`,d,1,_.maximumEmbeddingWidth),e(r,Array.isArray(m),`blocks must be an array of transformer block weights`),n(r,`blocks.length`,m.length,1,_.maximumLayerCount);let x={};function S(e,t,n,i){v(r,e,t,n,i),x[e]=t}function C(t,n){e(r,!!t,`${n} must supply scale and shift`);let i=s(t,[`scale`,`shift`]);return S(`${n}.scale`,i.scale,`float32`,o),S(`${n}.shift`,i.shift,`float32`,o),i}function w(t,n,i,a){e(r,!!t,`${n} must supply weights and bias`);let o=s(t,[`weights`,`bias`]);return S(`${n}.weights`,o.weights,`float32`,i*a),S(`${n}.bias`,o.bias,`float32`,a),o}function T(t){let i=t?.kind;if(e(r,i===`text`||i===`image`,`tower.kind must be text or image`),i===`text`){let{contextLength:a,vocabularySize:c,startTokenId:l,endTokenId:u,tokenIds:d,endTokenPosition:f,tokenEmbedding:p}=s(t,[`contextLength`,`vocabularySize`,`startTokenId`,`endTokenId`,`tokenIds`,`endTokenPosition`,`tokenEmbedding`]);return n(r,`tower.contextLength`,a,2,_.maximumContextLength),n(r,`tower.vocabularySize`,c,2,_.maximumVocabularySize),n(r,`tower.startTokenId`,l,0,c-1),n(r,`tower.endTokenId`,u,0,c-1),e(r,l!==u,`tower.endTokenId must differ from tower.startTokenId`),S(`tower.tokenIds`,d,`uint32`,a),S(`tower.endTokenPosition`,f,`uint32`,1),S(`tower.tokenEmbedding`,p,`float32`,c*o),{kind:i,rowCount:a,vocabularySize:c,startTokenId:l,endTokenId:u,tokenIds:d,endTokenPosition:f,tokenEmbedding:p}}let{imageSize:a,patchSize:c,image:l,patchEmbedding:u,classEmbedding:d,inputNorm:f}=s(t,[`imageSize`,`patchSize`,`image`,`patchEmbedding`,`classEmbedding`,`inputNorm`]);n(r,`tower.imageSize`,a,1,_.maximumImageSize),n(r,`tower.patchSize`,c,1,_.maximumPatchSize),e(r,a%c===0,`tower.patchSize must divide tower.imageSize`);let p=(a/c)**2;return n(r,`tower patch count`,p,1,_.maximumPatchCount),S(`tower.image`,l,`float32`,3*a**2),S(`tower.patchEmbedding`,u,`float32`,o*3*c**2),S(`tower.classEmbedding`,d,`float32`,o),{kind:i,rowCount:p+1,imageSize:a,patchSize:c,image:l,patchEmbedding:u,classEmbedding:d,inputNorm:C(f,`tower.inputNorm`)}}let E=T(a);S(`parameters`,f,`float32`,1),S(`positionEmbedding`,p,`float32`,E.rowCount*o),S(`projection`,h,`float32`,o*d);let D=C(ee,`outputNorm`),O=Array.from(m,(t,n)=>{let i=`blocks[${n}]`;e(r,!!t,`${i} must supply transformer block weights`);let a=s(t,[`attentionNorm`,`query`,`key`,`value`,`attentionOutput`,`feedForwardNorm`,`feedForwardExpansion`,`feedForwardOutput`]);return{attentionNorm:C(a.attentionNorm,`${i}.attentionNorm`),query:w(a.query,`${i}.query`,o,o),key:w(a.key,`${i}.key`,o,o),value:w(a.value,`${i}.value`,o,o),attentionOutput:w(a.attentionOutput,`${i}.attentionOutput`,o,o),feedForwardNorm:C(a.feedForwardNorm,`${i}.feedForwardNorm`),feedForwardExpansion:w(a.feedForwardExpansion,`${i}.feedForwardExpansion`,o,u),feedForwardOutput:w(a.feedForwardOutput,`${i}.feedForwardOutput`,u,o)}});e(r,!!g,`output must supply pooledEmbedding, embedding and status`);let{pooledEmbedding:k,embedding:A,status:j}=s(g,[`pooledEmbedding`,`embedding`,`status`]);e(r,!!(j&&typeof j==`object`),`output.status must supply the complete scalar view`);let{complete:M}=c(r,j,[`complete`]);v(r,`output.pooledEmbedding`,k,`float32`,d),v(r,`output.embedding`,A,`float32`,d),v(r,`output.status.complete`,M,`uint32`,1);let N={"output.pooledEmbedding":k,"output.embedding":A,"output.status.complete":M};return i(r,N,x),i(r,{"output.pooledEmbedding":k},{"output.embedding":A,"output.status.complete":M}),i(r,{"output.embedding":A},{"output.status.complete":M}),{id:r,tower:E,width:o,headCount:l,hiddenWidth:u,embeddingWidth:d,parameters:f,positionEmbedding:p,blocks:O,outputNorm:D,projection:h,output:{pooledEmbedding:k,embedding:A,status:{complete:M}},views:{...x,...N}}}var M=class{static limits=y;id;estimatedCommandNodeCount;plan;constructor(e){this.plan=j(e),this.id=this.plan.id;let t=4+Math.ceil(Math.log2(this.plan.tower.rowCount));this.estimatedCommandNodeCount=24+this.plan.blocks.length*(39+t),r(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{tower:n,width:r,hiddenWidth:i,views:a}=this.plan;l(e,this.id,a);let o=n.rowCount,s=Math.max(o*r,o*i,n.kind===`text`?o**2:0);return t(e.device,this.id,`activation scratch`,s*Float32Array.BYTES_PER_ELEMENT,`reduce modelWidth, hiddenWidth or tower sequence length`),A(e,this.plan)}},N=`tinyclip-tokenizer`,P=1024,F=`</w>`,I=/'(?:s|t|re|ve|m|ll|d)|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/gu,L=Array.from({length:256},(e,t)=>{if(t>=33&&t<=126||t>=161&&t<=172||t>=174)return String.fromCharCode(t);let n=t<=32?t:t<=160?t-94:t-106;return String.fromCharCode(256+n)}),R=class{contextLength;vocabularySize;startTokenId;endTokenId;paddingTokenId;vocabulary;ranks;encoder=new TextEncoder;constructor(t){let{contextLength:r,vocabularySize:i,startTokenId:a,endTokenId:o,paddingTokenId:s,vocabulary:c,merges:l}=t,u=N;n(u,`contextLength`,r,2,y.maximumContextLength),n(u,`vocabularySize`,i,3,y.maximumVocabularySize),n(u,`startTokenId`,a,0,i-1),n(u,`endTokenId`,o,0,i-1),n(u,`paddingTokenId`,s,0,i-1),e(u,new Set([a,o,s]).size===3,`startTokenId, endTokenId and paddingTokenId must be distinct`),e(u,c&&typeof c==`object`&&!Array.isArray(c),`vocabulary must be a record of byte pieces and token IDs`),e(u,Array.isArray(l),`merges must be an ordered array of byte-piece pairs`);let d=Object.entries(c);n(u,`vocabulary entry count`,d.length,0,i),n(u,`merges.length`,l.length,0,i);let f=new Set,p=new Map;for(let[t,r]of d)e(u,t.length>0&&!t.includes(`\0`),`vocabulary keys must be nonempty byte pieces without NUL`),n(u,`vocabulary[${t}]`,r,0,i-1),e(u,!f.has(r),`vocabulary[${t}] must use a unique token ID`),p.set(t,r),f.add(r);let m=new Map;for(let[t,n]of l.entries()){e(u,Array.isArray(n)&&n.length===2&&n.every(e=>typeof e==`string`&&e.length>0&&!e.includes(`\0`)),`merges[${t}] must contain two nonempty byte pieces without NUL`);let r=n.join(`\0`);e(u,!m.has(r),`merges[${t}] must be a unique pair`),m.set(r,t)}this.contextLength=r,this.vocabularySize=i,this.startTokenId=a,this.endTokenId=o,this.paddingTokenId=s,this.vocabulary=p,this.ranks=m}tokenize(t){e(N,typeof t==`string`,`text must be a Unicode string`),n(N,`text.length`,t.length,0,P);let r=new Uint32Array(this.contextLength).fill(this.paddingTokenId);r[0]=this.startTokenId;let i=1,a=!1;content:for(let[n]of t.normalize(`NFC`).toLowerCase().matchAll(I))for(let t of this.merge(n)){if(i===this.contextLength-1){a=!0;break content}let n=this.vocabulary.get(t);e(N,n!==void 0&&n!==this.startTokenId&&n!==this.endTokenId,`vocabulary must supply a content token ID for ${JSON.stringify(t)}`),r[i++]=n}return r[i]=this.endTokenId,{tokenIds:r,endTokenPosition:Uint32Array.of(i),truncated:a}}merge(e){let t=Array.from(this.encoder.encode(e),e=>L[e]);for(t[t.length-1]+=F;t.length>1;){let e=1/0,n=-1;for(let r=0;r+1<t.length;r++){let i=this.ranks.get(`${t[r]}\0${t[r+1]}`);i!==void 0&&i<e&&(e=i,n=r)}if(n<0)break;let r=t[n],i=t[n+1],a=[];for(let e=0;e<t.length;e++)t[e]===r&&t[e+1]===i?(a.push(r+i),e++):a.push(t[e]);t=a}return t}},z=[`red`,`red red`];function B(e,t){let n=(n,...r)=>e.upload(`tinyclip-${t}-${n}`,`float32`,Float32Array.of(...r)),r={pooledEmbedding:e.allocate(`tinyclip-${t}-pooled`,`float32`,2),embedding:e.allocate(`tinyclip-${t}-embedding`,`float32`,2),complete:e.allocate(`tinyclip-${t}-complete`,`uint32`,1)},i=n(`shift`,0,0).view,a={scale:n(`scale`,1,1).view,shift:i},o={weights:n(`zero-linear`,0,0,0,0).view,bias:i},s={weights:n(`identity`,1,0,0,1).view,bias:i},c=n(`epsilon`,.26);return{floats:n,props:{id:`tinyclip-demo-${t}`,modelWidth:2,headCount:1,hiddenWidth:1,embeddingWidth:2,parameters:c.view,blocks:[{attentionNorm:a,query:o,key:o,value:s,attentionOutput:t===`image`?s:o,feedForwardNorm:a,feedForwardExpansion:{weights:i,bias:n(`hidden-bias`,0).view},feedForwardOutput:{weights:i,bias:i}}],outputNorm:a,output:{pooledEmbedding:r.pooledEmbedding.view,embedding:r.embedding.view,status:{complete:r.complete.view}}},output:r,epsilon:c}}function V(e){let{floats:t,props:n,output:r,epsilon:i}=B(e,`text`),a=new R({contextLength:4,vocabularySize:6,startTokenId:1,endTokenId:2,paddingTokenId:0,vocabulary:{r:3,e:4,"red</w>":5},merges:[[`r`,`e`],[`re`,`d</w>`]]}),o=z.map(e=>a.tokenize(e)),s=e.upload(`tinyclip-token-ids`,`uint32`,o[0].tokenIds),c=e.upload(`tinyclip-end-position`,`uint32`,o[0].endTokenPosition);return e.graph.add(new M({...n,tower:{kind:`text`,contextLength:a.contextLength,vocabularySize:a.vocabularySize,startTokenId:a.startTokenId,endTokenId:a.endTokenId,tokenIds:s.view,endTokenPosition:c.view,tokenEmbedding:t(`tokens`,...new Float32Array(12)).view},positionEmbedding:t(`positions`,0,0,0,0,1,-1,-1,1).view,projection:t(`projection`,1,0,0,0).view})),{...r,text:{embedding:r.embedding.view,status:{complete:r.complete.view}},update(e,t){s.write(o[e].tokenIds),c.write(o[e].endTokenPosition),i.write(w(t))}}}var H=x({parameters:C,caption:`Projected text and RGB rows with deterministic illustrative TinyCLIP weights.`,createInputs:({world:e})=>({rgb:Float32Array.of(.8,.5,.7,.9,.1,.5,.3,.2,.2,.1,.2,.1),axis:Float32Array.of(.04*e.width,.525,.46*e.width,.525,.54*e.width,.525,.96*e.width,.525)}),build(e,{rgb:t,axis:n}){let r=V(e),i=B(e,`image`);return e.graph.add(new M({...i.props,tower:{kind:`image`,imageSize:2,patchSize:1,image:i.floats(`rgb`,...t).view,patchEmbedding:i.floats(`patch`,1,-1,0,-1,1,0).view,classEmbedding:i.floats(`class`,.1,0).view,inputNorm:i.props.outputNorm},positionEmbedding:i.floats(`positions`,0,0,.1,0,.1,0,.1,0,.1,0).view,projection:i.floats(`projection`,1,0,0,1).view})),{outputs:{text:r.pooledEmbedding,image:i.output.pooledEmbedding,axis:e.upload(`zero-guides`,`float32x4`,n)},update(e){r.update(e.tokenIds,e.epsilon),i.epsilon.write(w(e.epsilon))}}},interaction:S(C,{kind:`pad`,hint:`change prompt and epsilon`,x:`tokenIds`,y:`epsilon`,decorate:(e,t)=>({glyphs:[{shape:`dot`,at:[t.x,t.y]}],readout:`${z[e.tokenIds]} · epsilon ${e.epsilon.toFixed(2)}`})}),draw:({outputs:e,theme:t})=>[{layer:`chart`,kind:`bars`,values:e.text,range:[-1,1],rectangle:[.04,.15,.46,.9],color:[...t.categories[0],1]},{layer:`chart`,kind:`bars`,values:e.image,range:[-1,1],rectangle:[.54,.15,.96,.9],color:[...t.categories[1],1]},{layer:`lines`,context:!0,segments:e.axis,color:[...t.ink,.5]}]});export{z as TINYCLIP_DEMO_PROMPTS,V as addIllustrativeTinyCLIPText,H as default};