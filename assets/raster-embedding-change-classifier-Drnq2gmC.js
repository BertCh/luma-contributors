import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,t as n}from"./gpu-dense-network-BZMaqTP6.js";import{i as r,l as i,r as a,s as o}from"./fixed-point-accumulator-UHrsJ1AF.js";import{C as s,O as c,_ as l,i as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as p,t as m}from"./raster-embedding-common-D8pfdFa1.js";import{d as h,n as g,r as _}from"./construction-snapshot-DoJVhTks.js";import{o as v}from"./fitting-utils-gmvZEPcI.js";import{a as y,i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as x}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as S}from"./gpu-histogram-DnBGJTMB.js";import{t as C}from"./gpu-raster-threshold-BdZCMDfw.js";import{s as w,t as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as E,t as D}from"./raster-kernel-utils-DFXVd3el.js";import{t as O}from"./gpu-raster-embedding-change-B7pxCc2i.js";import{n as ee}from"./define-run-CmSjKmXo.js";import{M as te,N as k}from"./pointer-overlay-BrluZLp7.js";import{a as A,i as j}from"./gestures-1xRYRQUE.js";import{ns as M}from"./entry-preview-BpX85BBF.js";var N=`raster-embedding-change-classifier`,P=1048576,F=65536,I=4096,L=134217728,R=65536,z=8388608,B=2**15;function V(e,t,n){return U(N,e,t,n)}function H(e,t,n,r){if(n===void 0)l(e,`dimensions`,t,1,m);else return U(e,t,n,r)}function U(e,n,r,i){return l(e,`dimensions`,n,1,256),l(e,`classCount`,r,2,16),i!==void 0&&l(e,`model.hiddenWidth`,i,1,32),t(e,4*n,[...i===void 0?[]:[{width:i,activation:`relu`}],{width:r}])}function W(e,t,n,r){let{inputWidth:i,outputWidth:a,parameterCount:o,layers:s}=n,l={"paired features":t*i,"usable pixels":t,"dense controls":2*s.length+1,"dense logits":t*a,"dense certificate":1,...r?{"fit class sums":a*(i+1)*3,"fit parameters":o}:{}};for(let[e,{width:n}]of s.entries())l[`dense layer ${e} product`]=t*n,e<s.length-1&&(l[`dense layer ${e} activation`]=t*n);let u=Object.values(l).reduce((e,t)=>e+t*4,0);return c(e,`pixelCount, dimensions, classCount, model.hiddenWidth and trainingRowCount scratchByteLength`,u,L),l}var G=`GPURasterEmbeddingChangeClassifier`,K=`${p}u`,q=[0,1];function J(e,t,r,i){let{pixelCount:a,dimensions:o,before:s,after:c,beforeMask:l,afterMask:u,model:d,output:f}=r,{inputWidth:p,outputWidth:m}=i,g=h(e,`${t}-features`,`float32`,a*p),_=h(e,`${t}-usable`,`uint32`,a),v=h(e,`${t}-logits`,`float32`,a*m),y=h(e,`${t}-dense-complete`,`uint32`,1),b=h(e,`${t}-dense-controls`,`float32`,2*i.layers.length+1),x=B,S=[w(e,{id:`${t}-features`,operation:G,variant:`paired-features`,invocationCount:a,bindings:[E(`before`,s),E(`after`,c),...l?[E(`beforeMask`,l)]:[],...u?[E(`afterMask`,u)]:[],E(`features`,g,!0),E(`usable`,_,!0)],declarations:D,body:`
  const DIMENSIONS = ${o}u;
  let sourceStart = index * DIMENSIONS;
  let featureStart = featuresOffset + index * (4u * DIMENSIONS);
  var valid = true ${l?`&& beforeMask[beforeMaskOffset + index] != 0u`:``}
    ${u?`&& afterMask[afterMaskOffset + index] != 0u`:``};
  // Each invocation owns one pixel; all loops stay within the embedding dimension cap.
  if (valid) {
    for (var band = 0u; band < DIMENSIONS; band++) {
      let first = before[beforeOffset + sourceStart + band];
      let second = after[afterOffset + sourceStart + band];
      if (!finite(first) || !finite(second)) {
        valid = false;
        break;
      }
      ${d.kind===`fit`?`if (abs(first) > ${x}.0 || abs(second) > ${x}.0) {
        valid = false;
        break;
      }`:``}
      let difference = abs(first - second);
      let product = first * second;
      if (!finite(difference) || !finite(product)) {
        valid = false;
        break;
      }
      features[featureStart + band] = first;
      features[featureStart + DIMENSIONS + band] = second;
      features[featureStart + 2u * DIMENSIONS + band] = difference;
      features[featureStart + 3u * DIMENSIONS + band] = product;
    }
  }
  if (!valid) {
    // Dense-network completeness is batch-wide. Invalid pixels must contribute finite rows.
    for (var component = 0u; component < 4u * DIMENSIONS; component++) {
      features[featureStart + component] = 0.0;
    }
  }
  usable[usableOffset + index] = select(0u, 1u, valid);`}),T(e,{id:`${t}-initialize-controls`,operation:G,view:b,type:`f32`,value:`0.0`})],C=d.kind===`fit`?h(e,`${t}-fit-parameters`,`float32`,i.parameterCount):d.parameters;return d.kind===`fit`&&(S.push(...Y(e,t,a,d,i,g,_,C)),f.fittedParameters&&S.push(w(e,{id:`${t}-publish-fit`,operation:G,variant:`publish-fit`,invocationCount:i.parameterCount,bindings:[E(`modelParameters`,C),E(`fittedParameters`,f.fittedParameters,!0)],body:`fittedParameters[fittedParametersOffset + index] = modelParameters[modelParametersOffset + index];`}))),S.push(...new n({id:`${t}-head`,rowCount:a,inputWidth:p,layers:i.layers,inputs:g,parameters:C,controls:b,output:{predictions:v,status:{complete:y}}}).getCommandNodes(e),w(e,{id:`${t}-classify`,operation:G,variant:`classify-learned`,invocationCount:a,bindings:[E(`logits`,v),E(`usable`,_),E(`headComplete`,y),E(`probability`,f.changeProbability,!0),E(`labels`,f.labels,!0),E(`validity`,f.validity,!0)],declarations:`${D}
fn softmaxWeight(value: f32, largest: f32) -> f32 {
  // Below this cutoff exp would round to zero even with float32 subnormals.
  // Skip the subtraction for logits of opposite sign near the float32 limits.
  if (value < largest - 104.0) { return 0.0; }
  return exp(value - largest);
}`,body:`
  if (headComplete[headCompleteOffset] != 1u || usable[usableOffset + index] == 0u) {
    probability[probabilityOffset + index] = missing();
    labels[labelsOffset + index] = ${K};
    validity[validityOffset + index] = 0u;
    return;
  }
  let first = logitsOffset + index * ${m}u;
  var winner = 0u;
  var largest = logits[first];
  for (var classIndex = 1u; classIndex < ${m}u; classIndex++) {
    let score = logits[first + classIndex];
    if (score > largest) {
      largest = score;
      winner = classIndex;
    }
  }
  var changedMass = 0.0;
  for (var classIndex = 1u; classIndex < ${m}u; classIndex++) {
    changedMass += softmaxWeight(logits[first + classIndex], largest);
  }
  let unchangedMass = softmaxWeight(logits[first], largest);
  probability[probabilityOffset + index] = changedMass / (changedMass + unchangedMass);
  labels[labelsOffset + index] = winner;
  validity[validityOffset + index] = 1u;`}),Z(e,t,f,y)),S}function Y(e,t,n,s,c,l,u,d){let{inputWidth:f,outputWidth:p}=c,m=s.pixelRows.length,g=f+1,_=h(e,`${t}-internal-fit-sums`,`uint32`,p*g*3),v=i(B**2,m);return[r(e,{id:`${t}-fit-clear`,operation:G,words:_}),w(e,{id:`${t}-fit-accumulate`,operation:G,variant:`accumulate-labelled-features`,invocationCount:m*g,bindings:[E(`pixelRows`,s.pixelRows),E(`exampleLabels`,s.labels),E(`usable`,u),E(`features`,l),{name:`classSums`,view:_,type:`atomic<u32>`,access:`read_write`}],declarations:`${a}${o(`classSums`)}`,body:`
  let example = index / ${g}u;
  let component = index % ${g}u;
  let pixel = pixelRows[pixelRowsOffset + example];
  let label = exampleLabels[exampleLabelsOffset + example];
  if (pixel >= ${n}u || label >= ${p}u) { return; }
  if (usable[usableOffset + pixel] == 0u) { return; }
  var value = 1.0;
  if (component < ${f}u) {
    value = features[featuresOffset + pixel * ${f}u + component];
  }
  addFixedPointToClassSums(label * ${g}u + component, quantizeFixedPoint(value, ${v}));`}),w(e,{id:`${t}-fit-linear-head`,operation:G,variant:`fit-centroid-parameters`,invocationCount:p,bindings:[E(`classSums`,_),E(`modelParameters`,d,!0)],declarations:`${D}${a}
fn readClassSum(cell: u32) -> f32 {
  let offset = classSumsOffset + cell * 3u;
  let words = vec3u(classSums[offset], classSums[offset + 1u], classSums[offset + 2u]);
  return getFixedPointFloat(words, ${v});
}`,body:`
  const CLASS_COUNT = ${p}u;
  const INPUT_WIDTH = ${f}u;
  const SUM_WIDTH = INPUT_WIDTH + 1u;
  var available = true;
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let count = readClassSum(classIndex * SUM_WIDTH + INPUT_WIDTH);
    available = available && count > 0.0;
  }
  let rowStart = index * SUM_WIDTH;
  let count = readClassSum(rowStart + INPUT_WIDTH);
  let referenceCount = readClassSum(INPUT_WIDTH);
  var bias = 0.0;
  for (var component = 0u; component < INPUT_WIDTH; component++) {
    var difference = missing();
    if (available) {
      let centroid = readClassSum(rowStart + component) / count;
      let referenceCentroid = readClassSum(component) / referenceCount;
      difference = centroid - referenceCentroid;
      // Subtract the reference logit before packing. Form the norm difference term by term.
      bias -= 0.5 * difference * (centroid + referenceCentroid);
    }
    modelParameters[modelParametersOffset + component * CLASS_COUNT + index] = difference;
  }
  modelParameters[modelParametersOffset + INPUT_WIDTH * CLASS_COUNT + index] =
    select(missing(), bias, available);`})]}function X(e,t,n){let{pixelCount:r,dimensions:i,before:a,after:o,beforeMask:s,afterMask:c,output:l}=n,d=h(e,`${t}-similarity`,`float32`,r),f=h(e,`${t}-cosine-scores`,`float32`,r),p=h(e,`${t}-cosine-usable`,`uint32`,r),m=h(e,`${t}-histogram`,`uint32`,256),g=h(e,`${t}-threshold`,`float32`,1);return[...new O({id:`${t}-cosine`,pixelCount:r,dimensions:i,before:a,after:o,beforeMask:s,afterMask:c,output:{similarity:d}}).getCommandNodes(e),w(e,{id:`${t}-cosine-score`,operation:G,variant:`cosine-score`,invocationCount:r,bindings:[E(`similarity`,d),E(`scores`,f,!0),E(`usable`,p,!0)],declarations:D,body:`
  let cosine = similarity[similarityOffset + index];
  let valid = finite(cosine);
  scores[scoresOffset + index] = select(0.0, 0.5 * (1.0 - cosine), valid);
  usable[usableOffset + index] = select(0u, 1u, valid);`}),...new S({id:`${t}-histogram`,input:f,mask:p,output:m,domain:q}).getCommandNodes(e),...u(e,()=>new C({id:`${t}-otsu`,histogram:m,domain:q,output:g}).addToGraph(e)),w(e,{id:`${t}-classify`,operation:G,variant:`classify-cosine`,invocationCount:r,bindings:[E(`scores`,f),E(`usable`,p),E(`thresholdValue`,g),E(`probability`,l.changeProbability,!0),E(`labels`,l.labels,!0),E(`validity`,l.validity,!0)],declarations:D,body:`
  let score = scores[scoresOffset + index];
  let boundary = thresholdValue[thresholdValueOffset];
  let valid = usable[usableOffset + index] != 0u;
  probability[probabilityOffset + index] = select(missing(), score, valid);
  labels[labelsOffset + index] = select(${K}, select(0u, 1u, boundary > 0.0 && score >= boundary), valid);
  validity[validityOffset + index] = select(0u, 1u, valid);`}),Z(e,t,l,void 0,g)]}function ne(e,t,n,r,i){let a={keys:n.zoneRaster,mask:r.validity};return[...new x({...a,id:`${t}-zone-mean`,values:r.changeProbability,output:i.mean,operation:`mean`,maxReductionScratchBytes:z}).getCommandNodes(e),...new x({...a,id:`${t}-zone-valid-count`,output:i.validCount,operation:`count`}).getCommandNodes(e)]}function Z(e,t,n,r,i){let a=i&&n.threshold;return w(e,{id:`${t}-publish-status`,operation:G,variant:`publish-status`,invocationCount:1,bindings:[...r?[E(`headComplete`,r)]:[],...i&&a?[E(`thresholdValue`,i)]:[],E(`resultComplete`,n.status.complete,!0),E(`approximation`,n.status.approximation,!0),...a?[E(`thresholdOutput`,a,!0)]:[]],body:`
  resultComplete[resultCompleteOffset] = ${r?`headComplete[headCompleteOffset]`:`1u`};
  approximation[approximationOffset] = ${i?`1u`:`0u`};
  ${a?`thresholdOutput[thresholdOutputOffset] = thresholdValue[thresholdValueOffset];`:``}`})}var re=class{id;estimatedCommandNodeCount;props;layout;scratch;views;constructor(t){let n=g(t,[`id`,`pixelCount`,`dimensions`,`before`,`after`,`beforeMask`,`afterMask`,`model`,`zones`,`output`]),r=n.id??`raster-embedding-change-classifier`;this.id=r;let{pixelCount:i,dimensions:a,before:o,after:s,beforeMask:c,afterMask:u}=n,p=ie(r,n.model),m=ae(r,n.output),h=n.zones&&g(n.zones,[`zoneRaster`,`zoneCount`]);this.props=Object.freeze({...n,model:p,output:m,zones:h}),l(r,`pixelCount`,i,1,p.kind===`cosine-otsu`?F:P);let _=H(r,a,p.kind===`cosine-otsu`?void 0:p.classNames.length,p.kind===`weights`?p.hiddenWidth:void 0);this.layout=_,v(r,`before`,o,`float32`,i*a),v(r,`after`,s,`float32`,i*a),c!==void 0&&v(r,`beforeMask`,c,`uint32`,i),u!==void 0&&v(r,`afterMask`,u,`uint32`,i),v(r,`output.changeProbability`,m.changeProbability,`float32`,i),v(r,`output.labels`,m.labels,`uint32`,i),v(r,`output.validity`,m.validity,`uint32`,i),v(r,`output.status.complete`,m.status.complete,`uint32`,1),v(r,`output.status.approximation`,m.status.approximation,`uint32`,1),e(r,m.threshold===void 0||p.kind===`cosine-otsu`,`output.threshold requires model.kind cosine-otsu`),e(r,m.fittedParameters===void 0||p.kind===`fit`,`output.fittedParameters requires model.kind fit`),m.threshold!==void 0&&v(r,`output.threshold`,m.threshold,`float32`,1);let y={before:o,after:s,beforeMask:c,afterMask:u},x={"output.changeProbability":m.changeProbability,"output.labels":m.labels,"output.validity":m.validity,"output.status.complete":m.status.complete,"output.status.approximation":m.status.approximation,"output.threshold":m.threshold,"output.fittedParameters":m.fittedParameters},S;if(!_||p.kind===`cosine-otsu`)this.scratch={"cosine similarity":i,"cosine score":i,"cosine usable pixels":i,"cosine histogram":256,"cosine threshold":1},S=8;else{let t=0;p.kind===`fit`?(e(r,!!p.pixelRows,`model.pixelRows must be a packed uint32 view`),t=p.pixelRows.length,l(r,`model.pixelRows.length`,t,1,I),v(r,`model.pixelRows`,p.pixelRows,`uint32`,t),v(r,`model.labels`,p.labels,`uint32`,t),y[`model.pixelRows`]=p.pixelRows,y[`model.labels`]=p.labels,m.fittedParameters!==void 0&&v(r,`output.fittedParameters`,m.fittedParameters,`float32`,_.parameterCount)):(v(r,`model.parameters`,p.parameters,`float32`,_.parameterCount),y[`model.parameters`]=p.parameters),this.scratch=W(r,i,_,t),S=4+(2+2*_.layers.length)+(p.kind===`fit`?3+Number(m.fittedParameters!==void 0):0)}e(r,!!h==!!m.zones,`zones and output.zones must be supplied together`),h&&m.zones&&(l(r,`zones.zoneCount`,h.zoneCount,1,R),v(r,`zones.zoneRaster`,h.zoneRaster,`uint32`,i),v(r,`output.zones.mean`,m.zones.mean,`float32`,h.zoneCount),v(r,`output.zones.validCount`,m.zones.validCount,`uint32`,h.zoneCount),y[`zones.zoneRaster`]=h.zoneRaster,x[`output.zones.mean`]=m.zones.mean,x[`output.zones.validCount`]=m.zones.validCount,f(r,{"output.zones.mean":m.zones.mean,"output.zones.validCount":m.zones.validCount},{"output.changeProbability":m.changeProbability,"output.validity":m.validity}),S+=4),b(r,x,{strictAlignedBindings:!0}),f(r,x,y),this.views={...y,...x},this.estimatedCommandNodeCount=S,d(r,S)}getCommandNodes(e){let{id:t,props:n,layout:r}=this,{limits:i}=e.device;y(e,t,this.views);for(let[n,r]of Object.entries(this.scratch))s(e.device,t,n,r*4,`reduce pixelCount, dimensions or model size`),c(t,`${n} byteLength`,r*4,i.maxBufferSize);if(n.zones){let n=z/2;s(e.device,t,`zone reduction scratch`,n,`requires the zone reduction scratch bound`),c(t,`zone reduction scratch byteLength`,n,i.maxBufferSize)}l(t,`maxComputeWorkgroupSizeX`,i.maxComputeWorkgroupSizeX,256),l(t,`maxComputeInvocationsPerWorkgroup`,i.maxComputeInvocationsPerWorkgroup,256),l(t,`maxComputeWorkgroupStorageSize`,i.maxComputeWorkgroupStorageSize,n.zones?12288:2048),l(t,`maxStorageBuffersPerShaderStage`,i.maxStorageBuffersPerShaderStage,6),r&&l(t,`maxComputeWorkgroupSizeY`,i.maxComputeWorkgroupSizeY,16);let a=r&&n.model.kind!==`cosine-otsu`?J(e,t,{...n,model:n.model},r):X(e,t,n);return n.zones&&n.output.zones&&a.push(...ne(e,t,n.zones,n.output,n.output.zones)),a}};function ie(t,n){e(t,!!n,`model.kind must be weights, fit or cosine-otsu`);let{kind:r}=n;if(e(t,r===`weights`||r===`fit`||r===`cosine-otsu`,`model.kind must be weights, fit or cosine-otsu`),r===`cosine-otsu`)return Object.freeze({kind:r});let{classNames:i}=g(n,[`classNames`]);e(t,Array.isArray(i),`model.classNames must be an array of 2 to 16 names`),l(t,`model.classNames.length`,i.length,2,16);let a=Object.freeze(Array.from(i));return e(t,a.every(e=>typeof e==`string`&&e.trim().length>0)&&new Set(a).size===a.length,`model.classNames must contain unique nonempty strings`),Object.freeze(r===`weights`?{kind:r,...g(n,[`parameters`,`hiddenWidth`]),classNames:a}:{kind:r,...g(n,[`pixelRows`,`labels`]),classNames:a})}function ae(t,n,r=`views`){e(t,!!n,`output must supply changeProbability, labels, validity and status`);let i=g(n,[`changeProbability`,`labels`,`validity`,`threshold`,`fittedParameters`,`zones`,`status`]),{status:a,zones:o}=i;return e(t,!!a&&typeof a==`object`,`output.status must supply complete and approximation scalars`),Object.freeze({...i,zones:o&&g(o,[`mean`,`validCount`]),status:_(t,a,[`complete`,`approximation`],`output.status`,r)})}var Q=2,$=[`unchanged`,`construction`,`flooding`],oe=[`unchanged`,`changed`];function se(){let{parameterCount:e,layers:t}=V(Q,$.length),n=new Float32Array(e);return n.set([0,-14,14],t[0].weightOffset+$.length),n.set([0,14,-14],t[0].weightOffset+3*$.length),n.set([0,-3.5,-3.5],t[0].biasOffset),n}var ce=ee({parameters:M,rebuildOn:[`model.kind`],buildCache:2,caption:`Synthetic date pair. The linear head uses deterministic illustrative weights.`,createInputs({aspect:e,world:t}){let n=Math.max(16,Math.min(96,Math.round(40*e))),r={columns:n,rows:40},i=n*40,a=new Float32Array(i*Q),o=new Float32Array(a.length),s=new Float32Array(i),c=new Uint32Array(i),l=new Uint32Array(i).fill(1),u=new Float32Array(2*i);for(let e=0;e<i;e++){let i=e%n,l=Math.floor(e/n),d=(i+.5)/n,f=(l+.5)/40,p=.45+.16*Math.sin(8*d+3*f)*Math.cos(7*f),m=Math.max(0,1-Math.max(Math.abs(d-.3)/.22,Math.abs(f-.37)/.25)),h=.69+.08*Math.sin(8*f),g=Math.max(0,1-Math.abs(d-h)/.16),_=p+1.3*m-1.55*g;a.set([Math.cos(p),Math.sin(p)],e*Q),o.set([Math.cos(_),Math.sin(_)],e*Q),s[e]=Math.sin(p),c[e]=Number(Math.hypot((d-.68)/1.3,f-.52)>.105),u.set(A(r,t,i,l),2*e)}return{...r,pixelCount:i,before:a,after:o,referenceBand:s,afterMask:c,allValid:l,centers:k(u),probeCell:-1}},build(e,t,n){let{pixelCount:r}=t,i=e.allocate(`after-mask`,`uint32`,r),a=e.allocate(`change-probability`,`float32`,r),o=e.allocate(`labels`,`uint32`,r),s=n[`model.kind`]===1?{kind:`cosine-otsu`}:{kind:`weights`,classNames:$,parameters:e.upload(`illustrative-weights`,`float32`,se()).view};return e.graph.add(new re({pixelCount:r,dimensions:Q,before:e.upload(`before`,`float32`,t.before).view,after:e.upload(`after`,`float32`,t.after).view,afterMask:i.view,model:s,output:{changeProbability:a.view,labels:o.view,validity:e.allocate(`validity`,`uint32`,r).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{probability:a,labels:o,reference:e.upload(`before-band`,`float32`,t.referenceBand)},update:e=>i.write(e.afterMask?t.afterMask:t.allValid)}},interaction:{kind:`probe`,hint:`inspect a pixel`,rest:[.3,.37],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=te(t.centers,e.x,e.y,t.probeCell);t.probeCell=o;let s=a(n.probability)?.[o],c=a(n.labels)?.[o],l=r[`model.kind`]===1,u=l?oe:$;return{glyphs:[j(t,i,o%t.columns,Math.floor(o/t.columns))],readout:s===void 0||c===void 0?`Reading change`:Number.isFinite(s)?`${u[c]} · ${s.toFixed(2)} ${l?`score`:`prob.`}`:`Masked pixel`}}},draw:({inputs:{columns:e,rows:t},outputs:n,values:r})=>[{layer:`raster`,context:!0,values:n.reference,columns:e,rows:t,ramp:`grey`,range:[0,1]},{layer:`raster`,values:n.probability,columns:e,rows:t,range:[0,r[`model.kind`]===1?.5:1]}]});export{ce as default};