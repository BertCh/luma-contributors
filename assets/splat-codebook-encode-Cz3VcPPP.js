import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,o as r,r as i,t as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-similarity-search-PfFPTnbJ.js";import{C as s,D as c,M as l,N as u,O as d,_ as f,h as p,i as m,j as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as _}from"./wgsl-common-BKrfDSni.js";import{d as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as b,i as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as S,u as ee}from"./graph-k_NDdRny.js";import{n as C}from"./gpu-splat-feature-lifting-DzB-5EKV.js";import{n as w}from"./define-run-CmSjKmXo.js";import{i as te}from"./pointer-overlay-BrluZLp7.js";import{sr as T}from"./entry-preview-BpX85BBF.js";var ne=`gpu-splat-codebook-query`,E=65535,D=4294967232,O=[`complete`,`inputIncomplete`,`approximation`];function k(e,t){let{rowCount:n,featureCount:r,codebookCount:i,codebook:a}=t;f(e,`rowCount`,n,0,ee,`GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT`),f(e,`featureCount`,r,1,C,`GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT`),f(e,`codebookCount`,i,1,256,`GPU_SPLAT_CODEBOOK_MAXIMUM_CODEBOOK_COUNT`),F(e,`codebook`,a,`float32`,i*r)}function re(e,t,n){d(e,`features word count (rowCount * featureCount)`,t*n,D,`MAXIMUM_PACKED_FEATURE_WORD_COUNT`)}function A(e){return Math.ceil(e/2)}function j(t,n,r){e(t,typeof r==`object`&&!!r&&!Array.isArray(r),`${n} must be given as an object`)}function M(t,n,r){if(n===void 0)return;let i=N(t,`inputStatus`,n,r),{complete:a}=i;return e(t,a!==void 0,`inputStatus.complete must be one packed uint32 view`),{...i,complete:a}}function N(t,n,r,i){j(t,n,r);let o=e=>`${n}.${String(e)} is unsupported (accepted fields ${i.join(`, `)})`;l(t,r,i,o);let s=P(r,i),c=a(r,i);l(t,r,i,o);let u=P(r,i),d={};for(let r of i){let i=s.get(r),a=u.get(r),o=c[r],l=`${n}.${r}`;e(t,!i||a!==void 0,`${l} disappeared during capture`);let f=a?i!==void 0&&(`value`in a?`value`in i&&i.value===o&&a.value===o:!(`value`in i)&&i.get===a.get&&i.set===a.set&&Object.hasOwn(c,r)):!Object.hasOwn(c,r);e(t,f,`${l} changed during capture`),o!==void 0&&(e(t,p(o),`${l} must be one packed uint32 view`),F(t,l,o,`uint32`,1),d[r]=o)}return d}function P(e,t){let n=new Map;for(let i=e;i!==null&&!r(i);i=Object.getPrototypeOf(i))for(let e of t){if(n.has(e))continue;let t=Object.getOwnPropertyDescriptor(i,e);t&&n.set(e,t)}return n}function F(t,n,r,i,a){e(t,r!=null,`${n} must be one packed ${i} view`),h(r,[i],`${t} ${n}`,t),u(t,n,r,a)}function I(e,t,n=`output.status`){j(e,n,t);let r=i(e,t,O,n);for(let t of O)F(e,`${n}.${t}`,r[t],`uint32`,1);return r}function L(e,t,n,r){let i={"output.status.complete":r.complete,"output.status.inputIncomplete":r.inputIncomplete,"output.status.approximation":r.approximation},a={...n,...i};g(e,a,t),x(e,a,{separateDispatches:!0});let o=Object.fromEntries(Object.entries(n).filter(([,e])=>e&&e.length>0));return x(e,o,{strictAlignedBindings:!0}),x(e,i,{strictAlignedBindings:!0}),{...t,...a}}function R(e,t,n,r){c(t,e,Object.values(n)),b(e,t,Object.fromEntries(Object.entries(n).filter(([,e])=>e&&e.length>0))),s(e.device,t,`similarity search scratch binding`,r*Uint32Array.BYTES_PER_ELEMENT+255,`reduce rowCount or codebookCount`)}var z=`
const LOCAL_LOSS_BIT: u32 = 1u;
const INPUT_INCOMPLETE_BIT: u32 = 2u;
const APPROXIMATION_BIT: u32 = 4u;`,B=`
const MISSING_CODE: u32 = ${E}u;
override CODEBOOK_COUNT: u32;`,ie=`
override FEATURE_COUNT: u32;

fn isUsableEmbedding(vectorStart: u32) -> bool {
  var maximumMagnitude = 0u;
  // Bounded by GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT.
  for (var component = 0u; component < FEATURE_COUNT; component++) {
    maximumMagnitude = max(maximumMagnitude, vectors[vectorStart + component] & 0x7fffffffu);
  }
  // Unsigned magnitudes sort from zero through infinity and all NaNs. Require a normal
  // component so float32 denormal flushing cannot turn a nonzero norm into zero.
  return maximumMagnitude >= 0x00800000u && maximumMagnitude < 0x7f800000u;
}`;function ae(e,n){let{id:r,rowCount:i,featureCount:a,codebookCount:o,codebook:s,features:c,inputStatus:l,output:u}=n,d={id:r,operation:`GPUSplatCodebookEncode`,stageFlags:t(e,`${r}-internal-stage-flags`,`uint32`,1)},f=t(e,`${r}-internal-codebook-eligibility`,`uint32`,o),p=[G(e,d,l?.complete,[l?.candidateOverflow,l?.precisionCullCount,l?.inputIncomplete,l?.approximation]),W(e,d,`codebook`,s,a,f,{required:!0})];if(i>0){let l=t(e,`${r}-internal-feature-eligibility`,`uint32`,i);p.push(W(e,d,`feature`,c,a,l,{mask:n.mask,validity:n.validity,weightSum:n.weightSum}));let m=H(e,r,a,{vectors:s,rowCount:o,eligibility:f},{vectors:c,rowCount:i,eligibility:l});p.push(...m.nodes,y(e,{id:`${r}-pack-codes`,operation:d.operation,invocationCount:A(i),bindings:[v(`matchIds`,m.ids),v(`featureEligibility`,l),v(`packedCodes`,u.codes,`read_write`),v(`stageFlags`,d.stageFlags,`atomic`)],declarations:`
${B}
${z}
override ROW_COUNT: u32;

fn getSceneCode(sceneRow: u32) -> u32 {
  if (sceneRow >= ROW_COUNT) { return MISSING_CODE; }
  if (featureEligibility[featureEligibilityOffset + sceneRow] == 0u) { return MISSING_CODE; }
  let codeIndex = matchIds[matchIdsOffset + sceneRow];
  if (codeIndex < CODEBOOK_COUNT) { return codeIndex; }
  if ((atomicLoad(&stageFlags[stageFlagsOffset]) & LOCAL_LOSS_BIT) == 0u) {
    atomicOr(&stageFlags[stageFlagsOffset], LOCAL_LOSS_BIT);
  }
  return MISSING_CODE;
}`,constants:{ROW_COUNT:i,CODEBOOK_COUNT:o},body:`
let evenRow = 2u * index;
let lowCode = getSceneCode(evenRow);
let highCode = getSceneCode(evenRow + 1u);
packedCodes[packedCodesOffset + index] = lowCode | (highCode << 16u);`}))}return p.push(K(e,d,u.status)),p}function V(e,n){let{id:r,rowCount:i,featureCount:a,codebookCount:o,codebook:s,codes:c,query:l,sourceIds:u}=n,{inputStatus:d,output:f}=n,p={id:r,operation:`GPUSplatCodebookQuery`,stageFlags:t(e,`${r}-internal-stage-flags`,`uint32`,1)},m=t(e,`${r}-internal-codebook-eligibility`,`uint32`,o),h=t(e,`${r}-internal-query-eligibility`,`uint32`,1),g=[G(e,p,d?.complete,[d?.inputIncomplete],d?.approximation),W(e,p,`codebook`,s,a,m,{required:!0}),W(e,p,`query`,l,a,h,{required:!0})];if(i>0){let t=H(e,r,a,{vectors:l,rowCount:1,eligibility:h},{vectors:s,rowCount:o,eligibility:m});g.push(...t.nodes,y(e,{id:`${r}-gather-scores`,operation:p.operation,invocationCount:i,bindings:[v(`packedCodes`,c),v(`codebookScores`,t.scores),v(`sourceIds`,u),{...v(`scores`,f.scores,`read_write`),type:`u32`},v(`validity`,f.validity,`read_write`),v(`outputIds`,f.sourceIds,`read_write`),v(`stageFlags`,p.stageFlags,`atomic`)],declarations:`${B}\n${z}\n${_}`,constants:{CODEBOOK_COUNT:o},body:`
let packedWord = packedCodes[packedCodesOffset + (index >> 1u)];
let codeIndex = (packedWord >> ((index & 1u) * 16u)) & MISSING_CODE;
outputIds[outputIdsOffset + index] = sourceIds[sourceIdsOffset + index];
var scoreWord = 0x7fc00000u;
var scoreValid = 0u;
if (codeIndex != MISSING_CODE) {
  if (codeIndex < CODEBOOK_COUNT) {
    let score = codebookScores[codebookScoresOffset + codeIndex];
    if (isFiniteValue(score)) {
      scoreWord = bitcast<u32>(clamp(score, -1.0, 1.0));
      scoreValid = 1u;
    }
  }
  // A bad query or codeword has already recorded local loss. Avoid contending on the flag
  // for an entire scene in that case. This also covers an unexpected unusable search score.
  if (scoreValid == 0u && (atomicLoad(&stageFlags[stageFlagsOffset]) & LOCAL_LOSS_BIT) == 0u) {
    atomicOr(&stageFlags[stageFlagsOffset], LOCAL_LOSS_BIT);
  }
}
scores[scoresOffset + index] = scoreWord;
validity[validityOffset + index] = scoreValid;`}))}return g.push(K(e,p,f.status)),g}function H(e,n,r,i,a){let s=`${n}-internal`,c=t(e,`${s}-match-ids`,`uint32`,a.rowCount),l=t(e,`${s}-match-scores`,`float32`,a.rowCount),u=t(e,`${s}-match-counts`,`uint32`,a.rowCount),d=new o({id:`${s}-cosine`,dataset:U(i,r),queries:U(a,r),outputIds:c,outputScores:l,resultCounts:u,k:1,metric:`cosine`,tileSize:i.rowCount});return{ids:c,scores:l,nodes:m(e,()=>d.addToGraph(e))}}function U({vectors:e,rowCount:t,eligibility:n},r){return{dimensions:r,rowCount:t,chunks:[{values:e,rowCount:t,rowStride:r,byteOffset:e.byteOffset,sourceRowOffset:0,validity:n}]}}function W(e,t,n,r,i,a,o){let{required:s,mask:c,validity:l,weightSum:u}=o;return y(e,{id:`${t.id}-validate-${n}`,operation:t.operation,invocationCount:a.length,bindings:[{...v(`vectors`,r),type:`u32`},v(`eligibility`,a,`read_write`),...c?[v(`mask`,c)]:[],...l?[v(`validity`,l)]:[],...u?[{...v(`weightSum`,u),type:`u32`}]:[],...s?[v(`stageFlags`,t.stageFlags,`atomic`)]:[]],declarations:`${ie}\n${s?z:``}`,constants:{FEATURE_COUNT:i},body:`
let included = true
  ${c?`&& mask[maskOffset + index] != 0u`:``}
  ${l?`&& validity[validityOffset + index] != 0u`:``};
${u?`let weightBits = weightSum[weightSumOffset + index];`:``}
let visible = ${u?`weightBits > 0u && weightBits < 0x7f800000u`:`true`};
var usable = false;
if (included && visible) {
  usable = isUsableEmbedding(vectorsOffset + index * FEATURE_COUNT);
}
eligibility[eligibilityOffset + index] = u32(usable);
${s?`if (!usable) { atomicOr(&stageFlags[stageFlagsOffset], LOCAL_LOSS_BIT); }`:``}`})}function G(e,t,n,r,i){let a=r.flatMap((e,t)=>e?[v(`sourceLoss${t}`,e)]:[]);return y(e,{id:`${t.id}-initialize-status`,operation:t.operation,invocationCount:1,bindings:[v(`stageFlags`,t.stageFlags,`atomic`),...n?[v(`sourceComplete`,n)]:[],...a,...i?[v(`sourceApproximation`,i)]:[]],declarations:z,body:`
let inputIncomplete = false
  ${n?`|| sourceComplete[sourceCompleteOffset] != 1u`:``}
  ${a.map(({name:e})=>`|| ${e}[${e}Offset] != 0u`).join(` `)};
let approximate = ${i?`sourceApproximation[sourceApproximationOffset] != 0u`:`true`};
let flags = select(0u, INPUT_INCOMPLETE_BIT, inputIncomplete) |
  select(0u, APPROXIMATION_BIT, approximate);
atomicStore(&stageFlags[stageFlagsOffset], flags);`})}function K(e,t,n){return y(e,{id:`${t.id}-publish-status`,operation:t.operation,invocationCount:1,bindings:[v(`stageFlags`,t.stageFlags),v(`complete`,n.complete,`read_write`),v(`inputIncomplete`,n.inputIncomplete,`read_write`),v(`approximation`,n.approximation,`read_write`)],declarations:z,body:`
let flags = stageFlags[stageFlagsOffset];
complete[completeOffset] = u32((flags & (LOCAL_LOSS_BIT | INPUT_INCOMPLETE_BIT)) == 0u);
inputIncomplete[inputIncompleteOffset] = u32((flags & INPUT_INCOMPLETE_BIT) != 0u);
approximation[approximationOffset] = u32((flags & APPROXIMATION_BIT) != 0u);`})}var q=[`complete`,`candidateOverflow`,`precisionCullCount`,`inputIncomplete`,`approximation`],oe=class{id;estimatedCommandNodeCount=8;plan;graphViews;constructor(e){let t=n(e,[`id`,`rowCount`,`featureCount`,`codebookCount`,`codebook`,`features`,`mask`,`validity`,`weightSum`,`inputStatus`,`output`]),r=t.id??`gpu-splat-codebook-encode`;this.id=r;let{rowCount:i,featureCount:a,codebook:o,features:s,mask:c,validity:l,weightSum:u}=t;k(r,t),re(r,i,a),F(r,`features`,s,`float32`,i*a),c!==void 0&&F(r,`mask`,c,`uint32`,i),l!==void 0&&F(r,`validity`,l,`uint32`,i),u!==void 0&&F(r,`weightSum`,u,`float32`,i);let d={codebook:o,features:s,mask:c,validity:l,weightSum:u},f=M(r,t.inputStatus,q);for(let e of q)d[`inputStatus.${e}`]=f?.[e];j(r,`output`,t.output);let p=n(t.output,[`codes`,`status`]),m=I(r,p.status),{codes:h}=p;F(r,`output.codes`,h,`uint32`,A(i)),this.graphViews=L(r,d,{"output.codes":h},m),this.plan={...t,id:r,inputStatus:f,output:{codes:h,status:m}}}getCommandNodes(e){return R(e,this.id,this.graphViews,Math.max(this.plan.rowCount,this.plan.codebookCount)),ae(e,this.plan)}},J=8,Y=[`complete`,`inputIncomplete`,`approximation`];function X(e){let t=e*Math.PI/180,n=new Float32Array(J);return n[0]=Math.cos(t),n[7]=Math.sin(t),n}function Z({world:e}){let t=new Float32Array(374),n=new Float32Array(1496),r=new Uint32Array(187),i=new Float32Array(187);for(let a=0;a<187;a++){let o=a%17,s=Math.floor(a/17),c=(.08+.84*o/16)*e.width,l=(.12+.76*s/10)*e.height,u=Math.atan2(l-e.height/2,c-e.width/2);t.set([c,l],a*2),n.set(X(u*180/Math.PI),a*J),r[a]=1e3+3*a,i[a]=o>=11&&o<=13&&s>=6&&s<=8?0:1}return{rowCount:187,positions:t,features:n,sourceIds:r,weightSum:i}}function Q(e,t){let n=new Float32Array(e*J);for(let r=0;r<e;r++)n.set(X(t+360*r/e),r*J);return n}function $(e,t,n,r){let{rowCount:i}=t,a=e.upload(`positions`,`float32x2`,t.positions),o=e.upload(`features`,`float32`,t.features),s=e.upload(`weight-sum`,`float32`,t.weightSum),c=e.upload(`codebook`,`float32`,Q(n,r)),l={rowCount:i,featureCount:J,codebookCount:n,codebook:c.view},u=e.allocate(`codes`,`uint32`,Math.ceil(i/2)),d=S(e,`encode`,Y).views;return e.graph.add(new oe({...l,features:o.view,weightSum:s.view,output:{codes:u.view,status:d}})),{positions:a,codebook:c,shape:l,codes:u,status:d}}var se=w({parameters:T,rebuildOn:[`codebookCount`],createInputs:Z,build(e,t,{codebookCount:n,codebook:r}){let{positions:i,codebook:a,codes:o}=$(e,t,n,r);return{outputs:{positions:i,codes:o},update:e=>a.write(Q(n,e.codebook))}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.codes.buffer.readAsync(),i=new Uint32Array(r.buffer,r.byteOffset,t.codes.length);return n(`code-labels`,`uint32`,Uint32Array.from({length:e.rowCount},(e,t)=>{let n=i[t>>>1]>>>(t&1)*16&65535;return n===65535?4294967295:n}))},interaction:te(T,{hint:`rotate the codebook`,angle:`codebook`,convention:`math`}),draw:({outputs:e,extra:t})=>{let n={layer:`dots`,context:!0,positions:e.positions,radius:2};return t?[n,{layer:`dots`,positions:e.positions,values:t,radius:4,ramp:`categorical`}]:[n]}});export{Y as CODEBOOK_STATUS_FIELDS,M as a,$ as addCodebookEncoder,L as c,X as createCodebookDirection,Z as createCodebookInputs,F as d,se as default,R as i,j as l,ne as n,I as o,A as r,N as s,V as t,k as u};