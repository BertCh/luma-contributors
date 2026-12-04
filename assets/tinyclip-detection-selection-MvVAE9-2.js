import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{a as i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as a,_ as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l}from"./recipe-builder-1vyvzFhJ.js";import{t as u}from"./gpu-compaction-By9Qv3eQ.js";import{t as d}from"./gpu-gather-B0Pk5qPs.js";import{t as f}from"./gpu-matvec-4ueBsS81.js";import{d as p,s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as h,r as g}from"./wgsl-common-BKrfDSni.js";import{a as _,i as v,n as y,r as b}from"./tinyclip-parameters-W5VP7Z3a.js";import{n as x}from"./define-run-CmSjKmXo.js";import{a as S}from"./pointer-overlay-BrluZLp7.js";import{o as C,s as w}from"./labels-DCti69jO.js";import{Oo as T}from"./entry-preview-BpX85BBF.js";function E(e,n){let{id:r,capacity:i,embeddingWidth:a,embedding:o,textComplete:s,imageEmbeddings:c,imageComplete:l,boxes:_,objectIds:v,parameters:y,detectorStatus:x,output:S}=n,{count:C,requiredCount:w,overflow:T,candidateOverflow:E,complete:D,invalidCount:O}=x??{},k=t(e,`${r}-raw-scores`,`float32`,i),A=t(e,`${r}-flags`,`uint32`,i),j=t(e,`${r}-detector-rows`,`uint32`,i),M=t(e,`${r}-quality`,`uint32`,1),N=C?`inputCount[inputCountOffset]`:`${i}u`,P=C?[p(`inputCount`,C)]:[];return[...new f({id:`${r}-cosine`,matrix:c,vector:o,output:k,rows:i,columns:a}).getCommandNodes(e),m(e,{id:`${r}-classify`,operation:b,workgroupSize:64,invocationCount:i,bindings:[p(`rawScores`,k),p(`textComplete`,s),p(`imageComplete`,l),p(`identities`,v),p(`parameters`,y),...P,p(`scores`,S.scores,`read_write`),p(`flags`,A,`read_write`)],declarations:g+h,body:`
let minimumSimilarity = parameters[parametersOffset];
let cutoffValid = isFiniteValue(minimumSimilarity) && minimumSimilarity >= -1.0 && minimumSimilarity <= 1.0;

let rawScore = rawScores[rawScoresOffset + index];
let valid = index < ${N} && textComplete[textCompleteOffset] == 1u &&
  imageComplete[imageCompleteOffset + index] == 1u && identities[identitiesOffset + index] != 0xffffffffu &&
  isFiniteValue(rawScore);
var score = getNaN();
var keep = 0u;
if (valid) {
  // Threshold the published float32 dot product, including at either endpoint.
  score = clamp(rawScore, -1.0, 1.0);
  keep = u32(cutoffValid && score >= minimumSimilarity);
}
scores[scoresOffset + index] = score;
flags[flagsOffset + index] = keep;
`}),m(e,{id:`${r}-index-detector-rows`,operation:b,workgroupSize:64,invocationCount:i,bindings:[p(`detectorRows`,j,`read_write`),p(`objectRows`,S.objectRows,`read_write`)],body:`
detectorRows[detectorRowsOffset + index] = index;
objectRows[objectRowsOffset + index] = 0xffffffffu;
`}),...new u({id:`${r}-selected-rows`,input:j,flags:A,output:S.objectRows,count:S.status.count}).getCommandNodes(e),...new d({id:`${r}-selected-boxes`,source:_,indices:S.objectRows,output:S.boxes}).getCommandNodes(e),...new d({id:`${r}-selected-identities`,source:v,indices:S.objectRows,output:S.objectIds}).getCommandNodes(e),m(e,{id:`${r}-publish-count`,operation:b,workgroupSize:64,invocationCount:1,bindings:[p(`count`,S.status.count),p(`requiredCount`,S.status.requiredCount,`read_write`),p(`overflow`,S.status.overflow,`read_write`)],body:`
requiredCount[requiredCountOffset] = count[countOffset];
overflow[overflowOffset] = 0u;
`}),m(e,{id:`${r}-quality`,operation:b,workgroupSize:64,invocationCount:64,guardIndex:!1,bindings:[p(`scores`,S.scores),p(`textComplete`,s),p(`parameters`,y),...P,p(`quality`,M,`read_write`)],declarations:`${h}
var<workgroup> rowChecks: array<u32, 64>;
`,body:`
let minimumSimilarity = parameters[parametersOffset];
let cutoffValid = isFiniteValue(minimumSimilarity) && minimumSimilarity >= -1.0 && minimumSimilarity <= 1.0;

let live = ${N};
let lane = localInvocationIndex;
var rowValid = 1u;
if (lane < min(live, ${i}u)) {
  rowValid = u32(isFiniteValue(scores[scoresOffset + lane]));
}
rowChecks[lane] = rowValid;
workgroupBarrier();
for (var stride = 32u; stride > 0u; stride >>= 1u) {
  if (lane < stride) { rowChecks[lane] &= rowChecks[lane + stride]; }
  workgroupBarrier();
}
if (lane == 0u) {
  let valid = cutoffValid && textComplete[textCompleteOffset] == 1u
    && live <= ${i}u && rowChecks[0] == 1u;
  quality[qualityOffset] = u32(valid);
}
`}),m(e,{id:`${r}-publish-complete`,operation:b,workgroupSize:64,invocationCount:1,bindings:[p(`quality`,M),...P,...w?[p(`inputRequiredCount`,w)]:[],...D?[p(`inputComplete`,D)]:[],...T?[p(`inputOverflow`,T)]:[],...E?[p(`inputCandidateOverflow`,E)]:[],...O?[p(`inputInvalidCount`,O)]:[],p(`complete`,S.status.complete,`read_write`)],body:`
let valid = quality[qualityOffset] == 1u
  ${w?`&& inputRequiredCount[inputRequiredCountOffset] == ${N}`:``}
  ${D?`&& inputComplete[inputCompleteOffset] == 1u`:``}
  ${T?`&& inputOverflow[inputOverflowOffset] == 0u`:``}
  ${E?`&& inputCandidateOverflow[inputCandidateOverflowOffset] == 0u`:``}
  ${O?`&& inputInvalidCount[inputInvalidCountOffset] == 0u`:``};
complete[completeOffset] = u32(valid);
`})]}var D=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`,`invalidCount`],O=[`count`,`requiredCount`,`overflow`,`complete`];function k(t){let{id:i=b,embeddingWidth:a,text:s,imageEmbeddings:u,imageComplete:d,detections:f,objectIds:p,parameters:m,output:h}=n(t,[`id`,`embeddingWidth`,`text`,`imageEmbeddings`,`imageComplete`,`detections`,`objectIds`,`parameters`,`output`]);o(i,`embeddingWidth`,a,1,y.maximumEmbeddingWidth),e(i,!!s,`text must supply embedding and status.complete`);let{embedding:g,status:v}=n(s,[`embedding`,`status`]);e(i,!!v,`text.status must supply complete`);let{complete:x}=n(v,[`complete`]);e(i,!!f,`detections must supply boxes`);let{boxes:S,pixelBoxes:C,queryIds:w,status:T}=n(f,[`boxes`,`pixelBoxes`,`queryIds`,`status`]),E=S?.length??0;o(i,`detections.boxes.length`,E,1,8),_(i,`detections.boxes`,S,`float32x4`,E),e(i,w===void 0||C!==void 0,`detections.pixelBoxes must supply original tile pixels when detections has queryIds`),C!==void 0&&_(i,`detections.pixelBoxes`,C,`float32x4`,E);let k=C??S;e(i,T===void 0||!!(T&&typeof T==`object`),`detections.status must supply named scalar views`);let A=T&&n(T,D),j={"text.embedding":g,"text.status.complete":x,"detections.boxes":S,imageEmbeddings:u,imageComplete:d,objectIds:p,parameters:m};if(C!==void 0&&(j[`detections.pixelBoxes`]=C),T&&A){for(let t of l(T))e(i,D.some(e=>e===t)||T[t]===void 0,`detections.status.${t} is unsupported. Accepted fields are ${D.join(`, `)}`);for(let e of D){let t=A[e];if(t===void 0)continue;let n=`detections.status.${e}`;_(i,n,t,`uint32`,1),j[n]=t}}_(i,`text.embedding`,g,`float32`,a),_(i,`text.status.complete`,x,`uint32`,1),_(i,`imageEmbeddings`,u,`float32`,a*E),_(i,`imageComplete`,d,`uint32`,E),_(i,`objectIds`,p,`uint32`,E),_(i,`parameters`,m,`float32`,1),e(i,!!h,`output must supply scores, boxes, objectRows, objectIds and status`);let M=n(h,[`scores`,`boxes`,`objectRows`,`objectIds`,`status`]);e(i,!!(M.status&&typeof M.status==`object`),`output.status must supply count, requiredCount, overflow and complete scalar views`);let N=r(i,M.status,O);_(i,`output.scores`,M.scores,`float32`,E),_(i,`output.boxes`,M.boxes,`float32x4`,E),_(i,`output.objectRows`,M.objectRows,`uint32`,E),_(i,`output.objectIds`,M.objectIds,`uint32`,E);for(let e of O)_(i,`output.status.${e}`,N[e],`uint32`,1);let P={"output.scores":M.scores,"output.boxes":M.boxes,"output.objectRows":M.objectRows,"output.objectIds":M.objectIds,"output.status.count":N.count,"output.status.requiredCount":N.requiredCount,"output.status.overflow":N.overflow,"output.status.complete":N.complete};c(i,P,j);let F={};for(let[e,t]of Object.entries(P))c(i,{[e]:t},F),F[e]=t;return{id:i,capacity:E,embeddingWidth:a,embedding:g,textComplete:x,imageEmbeddings:u,imageComplete:d,boxes:k,objectIds:p,parameters:m,detectorStatus:A,output:Object.freeze({...M,status:N}),inputs:j,outputs:P}}var A=class{static maximumObjectCount=8;id;estimatedCommandNodeCount=16;output;plan;constructor(e){this.plan=k(e),this.id=this.plan.id,this.output=this.plan.output,s(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,capacity:n,inputs:r,outputs:o}=this.plan;return i(e,t,{...r,...o}),a(e.device,t,`selection scratch`,n*Uint32Array.BYTES_PER_ELEMENT,`reduce detector box capacity`),E(e,this.plan)}},j=6;function M(e,t,n){let r=e.allocate(`${t}-scores`,`float32`,n),i=e.allocate(`${t}-boxes`,`float32x4`,n),a=e.allocate(`${t}-rows`,`uint32`,n),o=e.allocate(`${t}-ids`,`uint32`,n),s=e.allocate(`${t}-count`,`uint32`,1),c=e.allocate(`${t}-complete`,`uint32`,1);return{scores:r,boxes:i,count:s,objectIds:o,output:{scores:r.view,boxes:i.view,objectRows:a.view,objectIds:o.view,status:{count:s.view,requiredCount:e.allocate(`${t}-required`,`uint32`,1).view,overflow:e.allocate(`${t}-overflow`,`uint32`,1).view,complete:c.view}}}}function N(e,t){let n=new Float32Array(t*16);for(let r=0;r<t;r++){let[t,i,a,o]=e.subarray(4*r,4*r+4);n.set([t,i,a,i,a,i,a,o,a,o,t,o,t,o,t,i],r*16)}return n}var P=x({parameters:T,caption:`Supplied crop vectors and detector boxes. Outlines mark the matches retained by TinyCLIP.`,createInputs({world:e}){return{boxes:Float32Array.from({length:24},(t,n)=>{let r=Math.floor(n/4),i=(.1+r%3*.29)*e.width,a=r<3?.83:.43;return[i,a,i+.21*e.width,a-.24][n%4]})}},build(e,{boxes:t}){let n=t.map((e,t)=>t%2?1-e:e),r=e.allocate(`cutoff`,`float32`,1),i=e.allocate(`live-detector-count`,`uint32`,1),a=M(e,`selected`,j);return e.graph.add(new A({embeddingWidth:2,text:{embedding:e.upload(`text`,`float32`,Float32Array.of(1,0)).view,status:{complete:e.upload(`text-complete`,`uint32`,Uint32Array.of(1)).view}},imageEmbeddings:e.upload(`crops`,`float32`,Float32Array.from([.95,.25,-.45,.55,-.8,.75].flatMap(e=>[e,Math.sqrt(1-e*e)]))).view,imageComplete:e.upload(`crop-complete`,`uint32`,new Uint32Array(j).fill(1)).view,detections:{boxes:e.upload(`detector-boxes`,`float32x4`,n).view,status:{count:i.view}},objectIds:e.upload(`detector-ids`,`uint32`,Uint32Array.of(91,434,27,76,16,308)).view,parameters:r.view,output:a.output})),{outputs:{...a,backdrop:e.upload(`candidates`,`float32x4`,N(t,j))},update(e){r.write(v(e.minimumSimilarity)),i.write(Uint32Array.of(e.count))}}},async afterRun({outputs:e,upload:t}){let[[n],r]=await Promise.all([w(e.count),C(e.boxes)]),i=r.map((e,t)=>t%2?1-e:e);return n?t(`selected-outlines`,`float32x4`,N(i,n)):null},interaction:S(T,{kind:`pad`,hint:`filter detector boxes`,x:`minimumSimilarity`,y:`count`,decorate:(e,t)=>({glyphs:[{shape:`dot`,at:[t.x,t.y]}],readout:`Cutoff ${e.minimumSimilarity.toFixed(2)} · ${e.count} live`})}),draw:({outputs:e,extra:t,theme:n})=>[{layer:`lines`,context:!0,segments:e.backdrop,color:[...n.ink,.35]},...t?[{layer:`lines`,segments:t,color:[...n.ink,1]}]:[]]});export{M as allocateTinyCLIPSelection,P as default,D as n,A as t};