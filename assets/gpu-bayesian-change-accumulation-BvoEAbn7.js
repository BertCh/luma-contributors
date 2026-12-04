import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./validate-writable-import-handles-G4nkyxoD.js";import{n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,D as o,N as s,O as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{t as g}from"./gpu-scan-DYqXBYCv.js";import{b as _,s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as y}from"./wgsl-common-BKrfDSni.js";var b=65536,x=1048576,S=511,C=`
// Read the original float32 words, including denormals, before any float arithmetic.
fn isZeroProbability(word: u32) -> bool {
  return (word & 0x7fffffffu) == 0u;
}

fn isProbability(word: u32) -> bool {
  return isZeroProbability(word) || word <= 0x3f800000u;
}

fn negativeLogProbability(word: u32) -> f32 {
  if (isZeroProbability(word)) { return 0.0; }
  if (word < 0x00800000u) {
    // A positive subnormal is the unsigned mantissa multiplied by 2^-149.
    return 149.0 - log2(f32(word));
  }
  return max(0.0, -log2(bitcast<f32>(word)));
}
`,w=`
${C}

fn encodeLikelihood(word: u32) -> u32 {
  return u32(round(negativeLogProbability(word) * ${b}.0));
}
`,T=`
${C}
${y}

const ZERO_COUNT_BITS: u32 = 9u;
const ZERO_COUNT_MASK: u32 = ${S}u;
const EXCLUDED_COST: u32 = 0xffffffffu;

fn liveEvidenceCost(prior: u32, zeroCounts: u32, cost: u32) -> u32 {
  return select(cost, EXCLUDED_COST, isZeroProbability(prior) || (zeroCounts & ZERO_COUNT_MASK) != 0u);
}

fn relativeCost(prior: u32, cost: u32, minimumCost: u32) -> f32 {
  if (cost == EXCLUDED_COST) { return 65536.0; }
  // Subtract the common evidence in uint32 before rounding two long prefixes to float32.
  return f32(cost - minimumCost) / ${b}.0 + negativeLogProbability(prior);
}

fn writePosterior(row: u32, probabilities: vec4f, valid: u32) {
  let destination = posteriorOffset + 4u * row;
  posterior[destination] = probabilities.x;
  posterior[destination + 1u] = probabilities.y;
  posterior[destination + 2u] = probabilities.z;
  posterior[destination + 3u] = probabilities.w;
  validity[validityOffset + row] = valid;
}
`,E=`GPUBayesianChangeAccumulation`,D=[`unchanged`,`disappearance`,`modification`,`zeroCounts`];function O(e,t,{epochCount:n,priors:r,likelihoods:i,mask:a,output:o}){let s=i.length,c=[{name:`invalidCount`,view:o.status.invalidCount,type:`u32`,access:`read_write`},{name:`complete`,view:o.status.complete,type:`u32`,access:`read_write`},{name:`approximation`,view:o.status.approximation,type:`u32`,access:`read_write`}];if(s===0)return[v(e,{id:`${t}-empty-status`,operation:E,variant:`empty-status`,invocationCount:1,bindings:c,body:`
  invalidCount[invalidCountOffset] = 0u;
  complete[completeOffset] = 1u;
  approximation[approximationOffset] = 0u;`})];let l=D.map(n=>({name:n,input:_(e,`${t}-${n}-evidence`,`uint32`,s),prefix:_(e,`${t}-${n}-prefix`,`uint32`,s)})),u=_(e,`${t}-segment-starts`,`uint32`,s),d=_(e,`${t}-observation-validity`,`uint32`,s),f=_(e,`${t}-valid-count`,`uint32`,1),p=[v(e,{id:`${t}-encode-evidence`,operation:E,variant:a?`masked-evidence`:`evidence`,invocationCount:s,bindings:[{name:`likelihoods`,view:i,type:`u32`,access:`read`},...a?[{name:`observationMask`,view:a,type:`u32`,access:`read`}]:[],...l.map(({name:e,input:t})=>({name:e,view:t,type:`u32`,access:`read_write`})),{name:`segmentStarts`,view:u,type:`u32`,access:`read_write`},{name:`observationValidity`,view:d,type:`u32`,access:`read_write`}],declarations:w,body:`
  segmentStarts[segmentStartsOffset + index] = select(0u, 1u, index % ${n}u == 0u);
  var words = vec3u(0x3f800000u);
  ${a?`if (observationMask[observationMaskOffset + index] != 0u) {`:`{`}
    let source = likelihoodsOffset + 3u * index;
    words = vec3u(likelihoods[source], likelihoods[source + 1u], likelihoods[source + 2u]);
  }
  let valid = isProbability(words.x) && isProbability(words.y) && isProbability(words.z);
  observationValidity[observationValidityOffset + index] = select(0u, 1u, valid);
  if (!valid) { words = vec3u(0x3f800000u); }
  unchanged[unchangedOffset + index] = encodeLikelihood(words.x);
  disappearance[disappearanceOffset + index] = encodeLikelihood(words.y);
  modification[modificationOffset + index] = encodeLikelihood(words.z);
  // Each 9-bit field sums at most 256 ones, so the packed addition cannot carry between classes.
  zeroCounts[zeroCountsOffset + index] = select(0u, 1u, isZeroProbability(words.x)) |
    (select(0u, 1u, isZeroProbability(words.y)) << 9u) |
    (select(0u, 1u, isZeroProbability(words.z)) << 18u);`})];for(let{name:n,input:r,prefix:i}of l)p.push(...new g({id:`${t}-scan-${n}`,input:r,output:i,mode:`inclusive`,segmentFlags:u}).getCommandNodes(e));return p.push(v(e,{id:`${t}-publish-posterior`,operation:E,variant:`posterior`,invocationCount:s,bindings:[{name:`priors`,view:r,type:`u32`,access:`read`},...l.map(({name:e,prefix:t})=>({name:e,view:t,type:`u32`,access:`read`})),{name:`observationValidity`,view:d,type:`u32`,access:`read`},{name:`posterior`,view:o.posterior,type:`f32`,access:`read_write`},{name:`validity`,view:o.validity,type:`u32`,access:`read_write`}],declarations:T,body:`
  let priorSource = priorsOffset + 3u * (index / ${n}u);
  let prior = vec3u(priors[priorSource], priors[priorSource + 1u], priors[priorSource + 2u]);
  if (observationValidity[observationValidityOffset + index] == 0u ||
      !isProbability(prior.x) || !isProbability(prior.y) || !isProbability(prior.z)) {
    writePosterior(index, vec4f(getNaN()), 0u);
    return;
  }
  let counts = zeroCounts[zeroCountsOffset + index];
  let unchangedCost = liveEvidenceCost(prior.x, counts, unchanged[unchangedOffset + index]);
  let disappearanceCost = liveEvidenceCost(prior.y, counts >> ZERO_COUNT_BITS,
    disappearance[disappearanceOffset + index]);
  let modificationCost = liveEvidenceCost(prior.z, counts >> (2u * ZERO_COUNT_BITS),
    modification[modificationOffset + index]);
  let minimumCost = min(unchangedCost, min(disappearanceCost, modificationCost));
  if (minimumCost == EXCLUDED_COST) {
    writePosterior(index, vec4f(getNaN()), 0u);
    return;
  }
  let costs = vec3f(relativeCost(prior.x, unchangedCost, minimumCost),
    relativeCost(prior.y, disappearanceCost, minimumCost),
    relativeCost(prior.z, modificationCost, minimumCost));
  let minimumRelativeCost = min(costs.x, min(costs.y, costs.z));
  let live = vec3u(unchangedCost, disappearanceCost, modificationCost) != vec3u(EXCLUDED_COST);
  let weights = select(vec3f(0.0), exp2(vec3f(minimumRelativeCost) - costs), live);
  let changeWeight = weights.y + weights.z;
  let totalWeight = weights.x + changeWeight;
  writePosterior(index, vec4f(weights / totalWeight, changeWeight / totalWeight), 1u);`}),...new h({id:`${t}-sum-validity`,input:o.validity,output:f,operation:`sum`}).getCommandNodes(e),v(e,{id:`${t}-publish-status`,operation:E,variant:`status`,invocationCount:1,bindings:[{name:`validCount`,view:f,type:`u32`,access:`read`},...c],body:`
  let invalidRows = ${s}u - validCount[validCountOffset];
  invalidCount[invalidCountOffset] = invalidRows;
  complete[completeOffset] = select(0u, 1u, invalidRows == 0u);
  approximation[approximationOffset] = 1u;`})),p}var k=[`invalidCount`,`complete`,`approximation`],A=8,j=class{id;estimatedCommandNodeCount;props;inputs;outputs;constructor(a){let o=r(a,[`id`,`epochCount`,`priors`,`likelihoods`,`mask`,`output`]),p=o.id??`bayesian-change-accumulation`,h={id:p,contributor:`GPUBayesianChangeAccumulation`};l(p,`epochCount`,o.epochCount,0,256),t(p,o.output!=null&&typeof o.output==`object`,`output must provide posterior, validity and status`);let g=r(o.output,[`posterior`,`validity`,`status`]);t(p,g.status!=null&&typeof g.status==`object`,`output.status must provide invalidCount, complete and approximation views`);let _=i(h,g.status,k),v=Object.freeze({...g,status:_});u(o.priors,[`float32x3`],h,`priors`),u(o.likelihoods,[`float32x3`],h,`likelihoods`);let y=o.priors.length*o.epochCount;c(p,`priors.length × epochCount`,y,x),s(p,`likelihoods`,o.likelihoods,y),o.mask!==void 0&&(u(o.mask,[`uint32`],h,`mask`),s(p,`mask`,o.mask,y)),u(v.posterior,[`float32x4`],h,`output.posterior`),s(p,`output.posterior`,v.posterior,y),u(v.validity,[`uint32`],h,`output.validity`),s(p,`output.validity`,v.validity,y);let b={priors:o.priors,likelihoods:o.likelihoods,mask:o.mask},S={"output.posterior":v.posterior,"output.validity":v.validity},C={};for(let e of k){let t=`output.status.${e}`,n=_[e];u(n,[`uint32`],h,t),s(p,t,n,1),C[t]=n}let w={...S,...C};f(p,w,b),m(p,w,{separateDispatches:!0}),y>0&&m(p,S,{strictAlignedBindings:!0}),m(p,C,{strictAlignedBindings:!0}),n(p,w,b);for(let[n,r]of Object.entries({...b,...w}))r&&t(p,(r.buffer.usage&e.STORAGE)!==0,`${n} buffer usage must include Buffer.STORAGE`);this.estimatedCommandNodeCount=y===0?1:27,d(p,this.estimatedCommandNodeCount),this.id=p,this.props=Object.freeze({...o,output:v}),this.inputs=Object.freeze(b),this.outputs=Object.freeze(w)}getCommandNodes(e){let{id:t,props:n}=this,r=n.likelihoods.length;c(t,`storage bindings required per shader stage`,r===0?k.length:A,e.device.limits.maxStorageBuffersPerShaderStage,`device.limits.maxStorageBuffersPerShaderStage`),o(t,e,[...Object.values(this.inputs),...Object.values(this.outputs)]);let{status:i}=n.output;if(p(e,t,r===0?{"output.status.invalidCount":i.invalidCount,"output.status.complete":i.complete,"output.status.approximation":i.approximation}:{...this.inputs,...this.outputs}),r>0){let n=r*Uint32Array.BYTES_PER_ELEMENT;a(e.device,t,`log evidence scratch`,n,`reduce priors.length or epochCount`),c(t,`log evidence scratch byte length`,n,e.device.limits.maxBufferSize)}return O(e,t,n)}};export{x as n,j as t};