import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,n}from"./raster-grid-metadata-DO6MhI3g.js";import{n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,D as c,N as l,O as u,P as d,_ as f,j as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./gpu-histogram-DnBGJTMB.js";import{t as _}from"./gpu-segmented-reduction-CKOHljCl.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{b as y,d as b,s as x,t as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as C}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as w}from"./sorted-segment-sums-CXGMYNg_.js";import{p as T,r as E}from"./wgsl-common-BKrfDSni.js";import{a as D,i as O,n as k,r as A,t as ee}from"./classification-agreement-parameters-DlFS0JRE.js";import{n as j}from"./define-run-CmSjKmXo.js";import{B as M,V as N}from"./pointer-overlay-BrluZLp7.js";import{i as te,o as P}from"./text-fVlFSh6m.js";import{og as ne}from"./entry-preview-BpX85BBF.js";var F=`GPUClassificationAgreement`;function I(e,t){let{id:n,output:r,classOrder:i,weights:a,reference:o}=t,s=i.length,c=s*s,l=o.values.length,u=(t,r,i)=>y(e,`${n}-internal-${t}`,r,i),d=[],f;if(l===0)d.push(S(e,{id:`${n}-empty-matrix`,operation:F,view:r.confusionMatrix,type:`f32`,value:`0.0`}));else{let i=u(`pair-keys`,`uint32`,l),o=a?u(`weight-words`,`uint32`,l):void 0;if(d.push(L(e,t,i,o)),o){let t=u(`sorted-keys`,`uint32`,l),a=u(`sorted-weight-words`,`uint32`,l),s=u(`offsets`,`uint32`,c+2);f=s,d.push(...new v({id:`${n}-internal-sort`,keys:i,values:o,outputKeys:t,outputValues:a,keyBits:w(c+1)}).getCommandNodes(e),C(e,{id:`${n}-pair-offsets`,operation:F,segmentCount:c+1,sortedKeys:t,segmentOffsets:s}),...new _({id:`${n}-sum-weights`,input:e.createDataView(a.buffer,{format:`float32`,length:l}),segmentOffsets:e.createDataView(s.buffer,{format:`uint32`,length:c+1}),output:r.confusionMatrix,operation:`sum`}).getCommandNodes(e))}else{let t=u(`counts`,`uint32`,c+2);f=t,d.push(...new g({id:`${n}-internal-histogram`,input:i,output:t,domain:[0,t.length]}).getCommandNodes(e),x(e,{id:`${n}-publish-matrix`,operation:F,invocationCount:c,bindings:[b(`counts`,t),b(`matrix`,r.confusionMatrix,`read_write`)],body:`matrix[matrixOffset + index] = f32(counts[countsOffset + index]);`}))}}let p=u(`class-moments`,`float32`,s*4);return d.push(V(e,t,p),H(e,t,p,f)),d}function L(e,t,n,r){let{id:i,classOrder:a,reference:o,prediction:s,mask:c,weights:l}=t,u=a.length,d=u*u,f=[[`referenceMask`,o.mask],[`predictionMask`,s.mask],[`rowMask`,c]];return x(e,{id:`${i}-pair-keys`,operation:F,invocationCount:n.length,bindings:[b(`referenceValues`,o.values),b(`predictionValues`,s.values),...f.flatMap(([e,t])=>t?[b(e,t)]:[]),...l&&r?[b(`weights`,l),b(`weightWords`,r,`read_write`)]:[],b(`pairKeys`,n,`read_write`)],declarations:`
const CLASS_COUNT: u32 = ${u}u;
const EXCLUDED_KEY: u32 = ${d}u;
const INVALID_KEY: u32 = ${d+1}u;
${l?`
const MINIMUM_WEIGHT_WORD: u32 = ${B(A,`float32`)}u;
const MAXIMUM_WEIGHT_WORD: u32 = ${B(k,`float32`)}u;
`:``}
${R(`Reference`,o.values.format,a)}
${R(`Prediction`,s.values.format,a)}
`,body:`
  pairKeys[pairKeysOffset + index] = EXCLUDED_KEY;
  ${l?`weightWords[weightWordsOffset + index] = 0u;`:``}
  ${f.map(([e,t])=>t?`if (${e}[${e}Offset + index] == 0u) { return; }`:``).join(`
  `)}
  let referenceWord = bitcast<u32>(referenceValues[referenceValuesOffset + index]);
  let predictionWord = bitcast<u32>(predictionValues[predictionValuesOffset + index]);
  if (${z(o,`referenceWord`)} ||
      ${z(s,`predictionWord`)}) { return; }

  ${l?`
  let weightWord = bitcast<u32>(weights[weightsOffset + index]);
  if ((weightWord & 0x7fffffffu) == 0u) { return; }
  // Positive float32 words sort by magnitude. This also rejects negatives, infinities and NaNs.
  if (weightWord < MINIMUM_WEIGHT_WORD || weightWord > MAXIMUM_WEIGHT_WORD) {
    pairKeys[pairKeysOffset + index] = INVALID_KEY;
    return;
  }
  `:``}
  let referenceClass = lookupReference(referenceWord);
  let predictionClass = lookupPrediction(predictionWord);
  if (referenceClass == CLASS_COUNT || predictionClass == CLASS_COUNT) {
    pairKeys[pairKeysOffset + index] = INVALID_KEY;
    return;
  }
  pairKeys[pairKeysOffset + index] = referenceClass * CLASS_COUNT + predictionClass;
  ${l?`weightWords[weightWordsOffset + index] = weightWord;`:``}
`})}function R(e,t,n){let r=n.flatMap((e,n)=>t===`uint32`&&e<0||t===`sint32`&&e>2147483647||t===`float32`&&Math.fround(e)!==e?[]:[`case ${B(e,t)}u: { return ${n}u; }`]);return`
fn lookup${e}(word: u32) -> u32 {
  switch ${t===`float32`?`select(word, 0u, (word & 0x7fffffffu) == 0u)`:`word`} {
    ${r.join(`
    `)}
    default: { return CLASS_COUNT; }
  }
}
`}function z(e,t){let n=e.values.format,r=[];n===`uint32`&&r.push(`${t} == 0xffffffffu`),n===`float32`&&r.push(`(${t} & 0x7fffffffu) > 0x7f800000u`);let i=e.noDataValue;return i!==void 0&&!Number.isNaN(i)&&r.push(n===`float32`&&Math.fround(i)===0?`(${t} & 0x7fffffffu) == 0u`:`${t} == ${B(i,n)}u`),r.length?r.join(` || `):`false`}function B(e,t){return t===`float32`?new Uint32Array(Float32Array.of(e).buffer)[0]:e>>>0}function V(e,t,n){let{id:r,classOrder:i,output:a}=t;return x(e,{id:`${r}-class-scores`,operation:F,invocationCount:i.length,bindings:[b(`matrix`,a.confusionMatrix),b(`classMoments`,n,`read_write`),b(`support`,a.support,`read_write`),b(`classPrecision`,a.precision,`read_write`),b(`recall`,a.recall,`read_write`),b(`f1`,a.f1,`read_write`),b(`intersectionOverUnion`,a.intersectionOverUnion,`read_write`),b(`validity`,a.validity,`read_write`)],declarations:`
const CLASS_COUNT: u32 = ${i.length}u;
${T}
fn ratioOrZero(numerator: f32, denominator: f32) -> f32 {
  if (denominator > 0.0 && isFiniteValue(denominator)) { return numerator / denominator; }
  return 0.0;
}
`,body:`
  let diagonal = matrix[matrixOffset + index * CLASS_COUNT + index];
  var falseNegative = 0.0;
  var falsePositive = 0.0;
  for (var otherClass = 0u; otherClass < CLASS_COUNT; otherClass += 1u) {
    if (otherClass != index) {
      falseNegative += matrix[matrixOffset + index * CLASS_COUNT + otherClass];
      falsePositive += matrix[matrixOffset + otherClass * CLASS_COUNT + index];
    }
  }
  let referenceMass = diagonal + falseNegative;
  let predictionMass = diagonal + falsePositive;
  let unionMass = referenceMass + falsePositive;
  let classBase = classMomentsOffset + index * 4u;
  classMoments[classBase] = referenceMass;
  classMoments[classBase + 1u] = predictionMass;
  classMoments[classBase + 2u] = diagonal;
  classMoments[classBase + 3u] = falseNegative;
  support[supportOffset + index] = referenceMass;
  classPrecision[classPrecisionOffset + index] = ratioOrZero(diagonal, predictionMass);
  recall[recallOffset + index] = ratioOrZero(diagonal, referenceMass);
  let overlap = ratioOrZero(diagonal, unionMass);
  f1[f1Offset + index] = (2.0 * overlap) / (1.0 + overlap);
  intersectionOverUnion[intersectionOverUnionOffset + index] = overlap;
  validity[validityOffset + index] =
      select(0u, ${D.precision}u, predictionMass > 0.0 && isFiniteValue(predictionMass)) |
      select(0u, ${D.recall}u, referenceMass > 0.0 && isFiniteValue(referenceMass)) |
      select(0u, ${D.f1|D.intersectionOverUnion}u, unionMass > 0.0 && isFiniteValue(unionMass));
`})}function H(e,t,n,r){let{id:i,classOrder:a,output:o,weights:s,reference:c}=t,l=c.values.length,u=a.length**2,{status:d}=o;return x(e,{id:`${i}-overall-scores`,operation:F,invocationCount:1,bindings:[b(`classMoments`,n),...r?[b(`evidence`,r)]:[],b(`overallAccuracy`,o.overallAccuracy,`read_write`),b(`kappa`,o.kappa,`read_write`),b(`validCount`,d.validCount,`read_write`),b(`invalidCount`,d.invalidCount,`read_write`),b(`complete`,d.complete,`read_write`),b(`statusCode`,d.code,`read_write`)],declarations:`
const CLASS_COUNT: u32 = ${a.length}u;
const ROW_COUNT: u32 = ${l}u;
${E}
${T}
`,body:`
  ${r?s?`
  let validRows = evidence[evidenceOffset + ${u}u];
  let invalidRows = ROW_COUNT - evidence[evidenceOffset + ${u+1}u];`:`
  let invalidRows = evidence[evidenceOffset + ${u+1}u];
  let validRows = ROW_COUNT - invalidRows - evidence[evidenceOffset + ${u}u];`:`
  let validRows = 0u;
  let invalidRows = 0u;`}
  validCount[validCountOffset] = validRows;
  invalidCount[invalidCountOffset] = invalidRows;

  var weightSum = 0.0;
  var predictedWeightSum = 0.0;
  var observedAgreement = 0.0;
  var observedDisagreement = 0.0;
  var largestPredictionClass = 0u;
  var largestPredictionMass = 0.0;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex += 1u) {
    let classBase = classMomentsOffset + classIndex * 4u;
    let predictionMass = classMoments[classBase + 1u];
    weightSum += classMoments[classBase];
    predictedWeightSum += predictionMass;
    observedAgreement += classMoments[classBase + 2u];
    observedDisagreement += classMoments[classBase + 3u];
    if (predictionMass > largestPredictionMass) {
      largestPredictionMass = predictionMass;
      largestPredictionClass = classIndex;
    }
  }
  var accuracyValue = 0.0;
  var kappaValue = 0.0;
  var codeValue = ${O.empty}u;
  let finiteTotals = isFiniteValue(weightSum) && isFiniteValue(predictedWeightSum) &&
    isFiniteValue(observedAgreement) && isFiniteValue(observedDisagreement);
  if (!finiteTotals) {
    accuracyValue = getNaN();
    kappaValue = getNaN();
    codeValue = ${O.nonFiniteWeightSum}u;
  } else if (weightSum > 0.0 && predictedWeightSum > 0.0) {
    accuracyValue = clamp(observedAgreement / weightSum, 0.0, 1.0);

    // Sum the complement of the largest column directly. Every other column is at most
    // half of the total, so subtraction cannot erase a small complement.
    var otherPredictionMass = 0.0;
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex += 1u) {
      if (classIndex != largestPredictionClass) {
        otherPredictionMass += classMoments[classMomentsOffset + classIndex * 4u + 1u];
      }
    }
    var expectedDisagreement = 0.0;
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex += 1u) {
      let classBase = classMomentsOffset + classIndex * 4u;
      let referenceMass = classMoments[classBase];
      let complement = select(predictedWeightSum - classMoments[classBase + 1u],
        otherPredictionMass, classIndex == largestPredictionClass);
      // Expected disagreement in units of sample weight: sum(reference * complement / total).
      // Divide the larger operand first so that a small nonzero complement is preserved.
      let fraction = min(max(referenceMass, complement) / predictedWeightSum, 1.0);
      expectedDisagreement += fraction * min(referenceMass, complement);
    }
    if (!isFiniteValue(expectedDisagreement)) {
      accuracyValue = getNaN();
      kappaValue = getNaN();
      codeValue = ${O.nonFiniteWeightSum}u;
    } else if (expectedDisagreement > 0.0) {
      kappaValue = clamp(1.0 - observedDisagreement / expectedDisagreement, -1.0, 1.0);
      codeValue = ${O.success}u;
    } else {
      codeValue = ${O.undefinedKappa}u;
    }
  }
  overallAccuracy[overallAccuracyOffset] = accuracyValue;
  kappa[kappaOffset] = kappaValue;
  statusCode[statusCodeOffset] = codeValue;
  complete[completeOffset] = u32(invalidRows == 0u && codeValue != ${O.nonFiniteWeightSum}u);
`})}var U=[`uint32`,`sint32`,`float32`],re=4294967295,W=-2147483648,ie=2147483647,ae=8,G=256,K=[`validCount`,`invalidCount`,`complete`,`code`],q=[`confusionMatrix`,`support`,`precision`,`recall`,`f1`,`intersectionOverUnion`,`validity`,`overallAccuracy`,`kappa`,`status`],oe=class{id;classOrder;output;estimatedCommandNodeCount;reference;prediction;mask;weights;inputViews;outputViews;constructor(a){let s=r(a,[`id`,`classOrder`,`columns`,`rasterPair`,`mask`,`weights`,`output`]),c=s.id??`classification-agreement`;this.id=c,e(c,Array.isArray(s.classOrder),`classOrder must be an array`);let u=s.classOrder.length;f(c,`classOrder.length`,u,1,64);let p=Array.from({length:u},(e,t)=>{let n=s.classOrder[t];return n===0?0:n}),g=new Set;for(let[t,n]of p.entries())f(c,`classOrder[${t}]`,n,W,4294967294),e(c,!g.has(n),`classOrder[${t}] must be a unique class label`),g.add(n);this.classOrder=Object.freeze(p);let{columns:_,rasterPair:v,mask:y,weights:b}=s,x=`exactly one of columns and rasterPair is required`,S,C,w;if(_){e(c,!v,x);let t=r(_,[`referenceLabels`,`predictedLabels`]);S=`columns.referenceLabels`,C=`columns.predictedLabels`,this.reference=Y(c,S,t.referenceLabels),this.prediction=Y(c,C,t.predictedLabels)}else{e(c,!!v&&v!==void 0,x);let i=r(v,[`referenceBand`,`predictedBand`,`grid`]);S=`rasterPair.referenceBand`,C=`rasterPair.predictedBand`,e(c,!!i.grid?.affine,`rasterPair.grid must include an affine`),w=t(c,n(i.grid)),this.reference=X(c,S,i.referenceBand),this.prediction=X(c,C,i.predictedBand)}let T=w??this.reference.values.length;f(c,`rowCount`,T,0,ee),l(c,`${S}.values`,this.reference.values,T),l(c,`${C}.values`,this.prediction.values,T);let E=`${S}.${_?`mask`:`validity`}`,D=`${C}.${_?`mask`:`validity`}`;for(let[e,t]of[[E,this.reference.mask],[D,this.prediction.mask],[`mask`,y]])t!==void 0&&J(c,e,t,`uint32`,T);b!==void 0&&J(c,`weights`,b,`float32`,T),this.mask=y,this.weights=b,this.inputViews={[`${S}.values`]:this.reference.values,[`${C}.values`]:this.prediction.values,[E]:this.reference.mask,[D]:this.prediction.mask,mask:y,weights:b},e(c,!!s.output,`output must supply the caller-owned result views`);let{status:O,...k}=r(s.output,q);e(c,!!O,`output.status must supply the caller-owned status views`);let A=i(c,O,K),j={},M={},N={};for(let e of q){if(e===`status`)continue;let t=e===`overallAccuracy`||e===`kappa`,n=e===`confusionMatrix`?p.length**2:t?1:p.length,r=`output.${e}`;J(c,r,k[e],e===`validity`?`uint32`:`float32`,n),j[r]=k[e],t?N[r]=k[e]:e!==`confusionMatrix`&&(M[r]=k[e])}for(let e of K){let t=`output.status.${e}`;J(c,t,A[e],`uint32`,1),j[t]=A[e],N[t]=A[e]}o(c,j,{separateDispatches:!0}),h(c,j,this.inputViews),o(c,M,{strictAlignedBindings:!0}),o(c,N,{strictAlignedBindings:!0}),d(c,M,{"output.confusionMatrix":k.confusionMatrix}),this.output=Object.freeze({...k,status:A}),this.outputViews=j,this.estimatedCommandNodeCount=T===0?3:b?133:6,m(c,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,classOrder:n,reference:r,prediction:i,mask:o,weights:l,output:d}=this,f=r.values.length,p=n.length**2;c(t,e,Object.values(this.inputViews)),a(e,t,f?{...this.inputViews,...this.outputViews}:this.outputViews);let{limits:m}=e.device;u(t,`kernel storage bindings`,ae,m.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),f>0&&(u(t,`primitive workgroup size`,G,m.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),u(t,`primitive workgroup size`,G,m.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`));for(let[r,i]of[[`class marginals`,n.length*16],[`encoded rows`,f*4],[`pair-bin evidence`,f?(p+2)*4:0]])i!==0&&(s(e.device,t,r,i,`reduce the input row count or class count`),u(t,`${r} byteLength`,i,m.maxBufferSize,`maxBufferSize`));return I(e,{id:t,classOrder:n,reference:r,prediction:i,mask:o,weights:l,output:d})}};function J(e,t,n,r,i){p(n,[r],`${e} ${t}`,e),l(e,t,n,i)}function Y(t,n,i){e(t,!!i,`${n} must supply a label column`);let{values:a,mask:o}=r(i,[`values`,`mask`]);return p(a,U,`${t} ${n}.values`,t),{values:a,mask:o}}function X(t,n,i){e(t,!!i,`${n} must supply a raster band`);let{id:a,format:o,scale:s,offset:c,noDataValue:l,storage:u,validity:d}=r(i,[`id`,`format`,`scale`,`offset`,`noDataValue`,`storage`,`validity`]);e(t,typeof a==`string`&&a.length>0,`${n}.id must be a nonempty band identifier`),e(t,u?.kind===`buffer`,`${n}.storage must be a packed buffer`),e(t,U.includes(o),`${n}.format must be uint32, sint32 or float32`),e(t,(s??1)===1&&(c??0)===0,`${n} scale and offset must be identity (1 and 0)`);let m=u.values;return p(m,[o],`${t} ${n}.values`,t),l===void 0?{values:m,mask:d}:(o===`float32`?e(t,typeof l==`number`&&(Number.isNaN(l)||Number.isFinite(Math.fround(l))),`${n}.noDataValue must round to finite float32 or be NaN`):f(t,`${n}.noDataValue`,l,o===`uint32`?0:W,o===`uint32`?re:ie),{values:m,mask:d,noDataValue:l})}var Z=[[17,4,92],[4,17,92]],Q=Z[0].length,$=[.24,.16,.94,.78],se=j({parameters:ne,rebuildOn:[`classOrder`],caption:`Synthetic pairs. The weights slider scales mismatches. Class 92 is absent.`,createInputs:()=>({reference:Uint32Array.of(17,17,17,17,4,4,4),prediction:Uint32Array.of(17,17,4,4,17,4,4),baseWeights:Float32Array.of(1,2,.5,1.5,1,1,4)}),build(e,{reference:t,prediction:n,baseWeights:r},i){let a=e.upload(`reference-labels`,`uint32`,t),o=e.upload(`predicted-labels`,`uint32`,n),s=e.allocate(`weights`,`float32`,r.length),c=e.allocate(`confusion-matrix`,`float32`,Q**2),l=Z[i.classOrder];return e.graph.add(new oe({classOrder:l,columns:{referenceLabels:{values:a.view},predictedLabels:{values:o.view}},weights:s.view,output:{confusionMatrix:c.view,support:e.allocate(`support`,`float32`,Q).view,precision:e.allocate(`precision`,`float32`,Q).view,recall:e.allocate(`recall`,`float32`,Q).view,f1:e.allocate(`f1`,`float32`,Q).view,intersectionOverUnion:e.allocate(`intersection-over-union`,`float32`,Q).view,validity:e.allocate(`validity`,`uint32`,Q).view,overallAccuracy:e.allocate(`overall-accuracy`,`float32`,1).view,kappa:e.allocate(`kappa`,`float32`,1).view,status:{validCount:e.allocate(`valid-count`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view,code:e.allocate(`code`,`uint32`,1).view}}})),{outputs:{confusionMatrix:c,classOrder:l},update:e=>{s.write(r.map((r,i)=>t[i]===n[i]?r:r*e.weights))}}},interaction:{kind:`probe`,hint:`inspect a class pair`,rest:[.59,.32],resolve(e,{outputs:t,world:n,peek:r}){let i=P(n,$),{column:a,row:o,index:s}=M(Q,Q,i,e.x,e.y),[c,l]=N(Q,Q,i,a,o),u=(i[2]-i[0])/(2*Q),d=(i[3]-i[1])/(2*Q),f=r(t.confusionMatrix)?.[s];return{glyphs:[{shape:`box`,minimum:[c-u,l-d],maximum:[c+u,l+d]}],spotlight:null,readout:`${t.classOrder[o]} → ${t.classOrder[a]} · weight ${f?.toFixed(2)??`…`}`}}},draw:({outputs:e,world:t})=>[{layer:`raster`,values:e.confusionMatrix,columns:Q,rows:Q,range:[0,8],panel:$},{layer:`text`,...te({rectangle:P(t,$),rows:e.classOrder.map(String),columns:e.classOrder.map(String),rowTitle:`Reference`,columnTitle:`Prediction`})}]});export{se as default};