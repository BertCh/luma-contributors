import{t as e}from"./spatial-output-validation-j0DABPkV.js";import{a as t}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as a,D as o,_ as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./compensated-sum-wgsl-BN0GHFR_.js";import{a as d,d as f}from"./wgsl-common-BKrfDSni.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{t as m}from"./gpu-sort-DJW-ayr2.js";import{r as h}from"./analysis-validation-error-CvcPbFHS.js";import{n as g}from"./point-process-utils-BGEM_7jZ.js";import{n as _}from"./define-run-CmSjKmXo.js";import{R as v,j as y,z as b}from"./pointer-overlay-BrluZLp7.js";import{n as x}from"./inputs-whB07slW.js";import{c as S,n as C,o as w}from"./text-fVlFSh6m.js";import{tm as T}from"./entry-preview-BpX85BBF.js";var E=`
fn addEnvelopeProduct(accumulator: ptr<function, array<u32, 28>>, firstBits: u32, secondBits: u32, weightBits: u32, negative: bool, extraExponent: i32) {
  let magnitudes = vec3u(firstBits, secondBits, weightBits) & vec3u(0x7fffffffu);
  if (any(magnitudes == vec3u(0u)) || any(magnitudes >= vec3u(0x7f800000u))) { return; }
  let biased = magnitudes >> vec3u(23u);
  let significands = (magnitudes & vec3u(0x7fffffu)) | select(vec3u(0u), vec3u(0x800000u), biased != vec3u(0u));
  let exponents = select(vec3i(-149), vec3i(biased) - vec3i(150), biased != vec3u(0u));
  // Base-256 convolution: at most seven products of three bytes occupy a digit,
  // so each unnormalized digit is below 7*255^3 < 2^27, safely within u32.
  var digits = array<u32, 9>();
  for (var first = 0u; first < 3u; first++) {
    for (var second = 0u; second < 3u; second++) {
      for (var third = 0u; third < 3u; third++) {
        digits[first + second + third] += ((significands.x >> (8u * first)) & 255u) * ((significands.y >> (8u * second)) & 255u) * ((significands.z >> (8u * third)) & 255u);
      }
    }
  }
  for (var digit = 0u; digit < 8u; digit++) { digits[digit + 1u] += digits[digit] >> 8u; digits[digit] &= 255u; }
  let product = array<u32, 3>(digits[0] | (digits[1] << 8u) | (digits[2] << 16u) | (digits[3] << 24u), digits[4] | (digits[5] << 8u) | (digits[6] << 16u) | (digits[7] << 24u), digits[8]);
  let shift = u32(exponents.x + exponents.y + exponents.z + extraExponent + 447);
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var carry = 0u;
  for (var word = firstWord; word < 28u; word++) {
    let part = word - firstWord;
    var term = 0u;
    if (part < 3u) { term = product[part] << bit; }
    if (bit > 0u && part > 0u && part <= 3u) { term |= product[part - 1u] >> (32u - bit); }
    let previous = (*accumulator)[word];
    if (negative) {
      let partial = previous - term;
      (*accumulator)[word] = partial - carry;
      carry = select(0u, 1u, previous < term || partial < carry);
    } else {
      let partial = previous + term;
      let next = partial + carry;
      (*accumulator)[word] = next;
      carry = select(0u, 1u, partial < previous || next < partial);
    }
    if (part >= 3u && carry == 0u) { break; }
  }
}
fn getEnvelopeExactStatistic(curve: u32) -> array<u32, 28> {
  var accumulator = array<u32, 28>();
  for (var row = 0u; row < CURVE_ROWS; row++) {
    var value = observed[observedOffset + row];
    if (curve < SIMULATION_COUNT) { value = simulations[simulationsOffset + curve * CURVE_ROWS + row]; }
    let valueBits = bitcast<u32>(value);
    let centerBits = bitcast<u32>(reference[referenceOffset + row]);
    let weightBits = bitcast<u32>(weights[weightsOffset + row]);
    addEnvelopeProduct(&accumulator, valueBits, valueBits, weightBits, false, 0);
    addEnvelopeProduct(&accumulator, centerBits, centerBits, weightBits, false, 0);
    addEnvelopeProduct(&accumulator, valueBits, centerBits, weightBits, ((valueBits ^ centerBits) >> 31u) == 0u, 1);
  }
  return accumulator;
}
fn envelopeExactAtLeast(first: array<u32, 28>, second: array<u32, 28>) -> bool {
  for (var remaining = 28u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (first[word] != second[word]) { return first[word] > second[word]; }
  }
  return true;
}
`,D=E.replace(/fn getEnvelopeExactStatistic\(curve: u32\) -> array<u32, 28> \{[\s\S]*?(?=fn envelopeExactAtLeast)/,`fn getEnvelopeExactMaximum(curve: u32) -> array<u32, 28> {
  var maximum = array<u32, 28>();
  for (var row = 0u; row < CURVE_ROWS; row++) {
    var value = observed[observedOffset + row];
    if (curve < SIMULATION_COUNT) { value = simulations[simulationsOffset + curve * CURVE_ROWS + row]; }
    let valueBits = bitcast<u32>(value);
    let centerBits = bitcast<u32>(reference[referenceOffset + row]);
    var squared = array<u32, 28>();
    addEnvelopeProduct(&squared, valueBits, valueBits, 0x3f800000u, false, 0);
    addEnvelopeProduct(&squared, centerBits, centerBits, 0x3f800000u, false, 0);
    addEnvelopeProduct(&squared, valueBits, centerBits, 0x3f800000u, ((valueBits ^ centerBits) >> 31u) == 0u, 1);
    if (envelopeExactAtLeast(squared, maximum)) { maximum = squared; }
  }
  return maximum;
}
`);function O(e,t,r,a){let o=t.observed.length,s=t.simulationCount+1,c=o*s,l=s+2,u=Math.ceil(Math.log2(s*l)),p=n(e,`${r}-rank-length-keys`,`uint32`,c),h=n(e,`${r}-rank-length-payloads`,`uint32`,c),g=n(e,`${r}-rank-length-ordered-keys`,`uint32`,c),_=n(e,`${r}-rank-length-ordered-payloads`,`uint32`,c);return{nodes:[i(e,{id:`${r}-rank-length-pointwise`,operation:`GPUPointPatternEnvelope`,variant:`rank-length-pointwise`,invocationCount:c,bindings:[{name:`observed`,view:t.observed,type:`f32`,access:`read`},{name:`simulations`,view:t.simulations,type:`f32`,access:`read`},{name:`keys`,view:p,type:`u32`,access:`read_write`},{name:`payloads`,view:h,type:`u32`,access:`read_write`}],declarations:`${f}
${d}
fn getOrdinate(curve: u32, ordinate: u32) -> f32 {
  if (curve == ${t.simulationCount}u) { return observed[observedOffset + ordinate]; }
  return simulations[simulationsOffset + curve * ${o}u + ordinate];
}
fn getRankOrdinateKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  // Signed zeros are one tie. Integer comparisons also distinguish stored subnormal ordinates.
  let canonicalBits = select(bits, 0u, (bits & 0x7fffffffu) == 0u);
  return getOrderedKey(bitcast<f32>(canonicalBits));
}`,body:`let curve = index / ${o}u;
  let ordinate = index % ${o}u;
  let current = getOrdinate(curve, ordinate);
  let currentKey = getRankOrdinateKey(current);
  var less = 0u;
  var greater = 0u;
  var equal = 0u;
  var valid = isFiniteFloat(current);
  for (var other = 0u; other < ${s}u; other++) {
    let otherValue = getOrdinate(other, ordinate);
    valid = valid && isFiniteFloat(otherValue);
    let otherKey = getRankOrdinateKey(otherValue);
    less += select(0u, 1u, otherKey < currentKey);
    greater += select(0u, 1u, otherKey > currentKey);
    equal += select(0u, 1u, otherKey == currentKey);
  }
  let doubledRank = 2u * min(less, greater) + equal + 1u;
  keys[keysOffset + index] = curve * ${l}u + select(0u, doubledRank, valid);
  payloads[payloadsOffset + index] = index;`}),...new m({id:`${r}-rank-length-sort`,keys:p,values:h,outputKeys:g,outputValues:_,algorithm:`radix`,keyBits:u}).getCommandNodes(e),i(e,{id:`${r}-rank-length-order`,operation:`GPUPointPatternEnvelope`,variant:`rank-length-order`,invocationCount:s,bindings:[{name:`orderedKeys`,view:g,type:`u32`,access:`read`},{name:`ordering`,view:a,type:`f32`,access:`read_write`}],declarations:`fn isEarlier(first: u32, second: u32) -> bool {
  let firstStart = orderedKeysOffset + first * ${o}u;
  let secondStart = orderedKeysOffset + second * ${o}u;
  let firstPrefix = first * ${l}u;
  let secondPrefix = second * ${l}u;
  // Compare sorted ranks, not the ordinate order or merely the number of minimum ranks.
  for (var ordinate = 0u; ordinate < ${o}u; ordinate++) {
    let firstRank = orderedKeys[firstStart + ordinate] - firstPrefix;
    let secondRank = orderedKeys[secondStart + ordinate] - secondPrefix;
    if (firstRank != secondRank) { return firstRank < secondRank; }
  }
  return false;
}`,body:`// A nonfinite ordinate in any curve makes the corresponding rank zero for every curve.
  if (orderedKeys[orderedKeysOffset + index * ${o}u] == index * ${l}u) {
    ordering[orderingOffset + index] = bitcast<f32>(0x7fc00000u | (index & 0u));
    return;
  }
  var earlier = 0u;
  for (var other = 0u; other < ${s}u; other++) {
    if (other != index && isEarlier(other, index)) { earlier++; }
  }
  // One-based scores leave zero available as the rejected-candidate sentinel.
  ordering[orderingOffset + index] = f32(earlier + 1u);`})],orderedKeys:g,rankStride:l}}function k(e,t){let n=Math.floor(t*e);for(;n<e&&(n+1)/e<=t;)n++;for(;n>0&&n/e>t;)n--;return n}function A(e,t,r){let a=t.observed.length,o=t.simulationCount+1,s=n(e,`${r}-extreme-ranks`,`float32`,o),c=n(e,`${r}-critical-rank`,`float32`,1),l=n(e,`${r}-rank-candidates`,`float32`,o),u=n(e,`${r}-rank-strict-flags`,`uint32`,o),d=n(e,`${r}-rank-inclusive-flags`,`uint32`,o),m=n(e,`${r}-rank-invalid-flags`,`uint32`,o),h=n(e,`${r}-rank-strict-count`,`uint32`,1),g=n(e,`${r}-rank-inclusive-count`,`uint32`,1),_=n(e,`${r}-rank-invalid-count`,`uint32`,1),v=t.output.pValueInterval??n(e,`${r}-p-interval`,`float32`,2),y=t.rankTieBreaker===`extreme-rank-length`?O(e,t,r,s):void 0;return[...y?.nodes??[i(e,{id:`${r}-extreme-ranks`,operation:`GPUPointPatternEnvelope`,variant:`extreme-rank`,invocationCount:o,bindings:[{name:`observed`,view:t.observed,type:`f32`,access:`read`},{name:`simulations`,view:t.simulations,type:`f32`,access:`read`},{name:`ranks`,view:s,type:`f32`,access:`read_write`}],declarations:`
fn isFiniteFloat(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }

fn value(curve: u32, radius: u32) -> f32 {
  if (curve == ${t.simulationCount}u) { return observed[observedOffset + radius]; }
  return simulations[simulationsOffset + curve * ${a}u + radius];
}`,body:`var extreme = ${o}.0; var valid = true;
for (var radius = 0u; radius < ${a}u; radius++) {
  let current = value(index, radius); valid = valid && isFiniteFloat(current);
  var less = 0u; var greater = 0u; var equal = 0u;
  for (var curve = 0u; curve < ${o}u; curve++) {
    let other = value(curve,radius); valid = valid && isFiniteFloat(other);
    less += select(0u,1u,other < current); greater += select(0u,1u,other > current); equal += select(0u,1u,other == current);
  }
  extreme = min(extreme, f32(min(less,greater)) + 0.5 * f32(equal + 1u));
}
ranks[ranksOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), extreme, valid);`})],i(e,{id:`${r}-rank-decisions`,operation:`GPUPointPatternEnvelope`,variant:`extreme-rank-decisions`,invocationCount:o,bindings:[{name:`ranks`,view:s,type:`f32`,access:`read`},{name:`candidates`,view:l,type:`f32`,access:`read_write`},{name:`strictFlags`,view:u,type:`u32`,access:`read_write`},{name:`inclusiveFlags`,view:d,type:`u32`,access:`read_write`},{name:`invalidFlags`,view:m,type:`u32`,access:`read_write`}],declarations:f,body:`let rank=ranks[ranksOffset+index];
let observedRank=ranks[ranksOffset+${t.simulationCount}u];
var rejected=0u;
${y?`if (isFiniteFloat(rank)) { rejected = u32(rank) - 1u; }`:`for(var curve=0u;curve<${o}u;curve++) {
 rejected+=select(0u,1u,ranks[ranksOffset+curve]<rank);
}`}
strictFlags[strictFlagsOffset+index]=select(0u,1u,rank<observedRank);
inclusiveFlags[inclusiveFlagsOffset+index]=select(0u,1u,rank<=observedRank);
invalidFlags[invalidFlagsOffset+index]=select(1u,0u,isFiniteFloat(rank));
candidates[candidatesOffset+index]=select(0.0,rank,isFiniteFloat(rank) && rejected<=${k(o,t.significanceLevel??.05)}u);`}),...new p({id:`${r}-rank-strict-reduction`,input:u,output:h,operation:`sum`}).getCommandNodes(e),...new p({id:`${r}-rank-inclusive-reduction`,input:d,output:g,operation:`sum`}).getCommandNodes(e),...new p({id:`${r}-rank-invalid-reduction`,input:m,output:_,operation:`sum`}).getCommandNodes(e),...new p({id:`${r}-rank-critical-reduction`,input:l,output:c,operation:`max`}).getCommandNodes(e),i(e,{id:`${r}-rank-test`,operation:`GPUPointPatternEnvelope`,variant:`extreme-rank-global-test`,invocationCount:1,bindings:[y?{name:`orderedKeys`,view:y.orderedKeys,type:`u32`,access:`read`}:{name:`ranks`,view:s,type:`f32`,access:`read`},{name:`strictCount`,view:h,type:`u32`,access:`read`},{name:`inclusiveCount`,view:g,type:`u32`,access:`read`},{name:`invalidCount`,view:_,type:`u32`,access:`read`},{name:`statistics`,view:t.output.statistics,type:`f32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`},{name:`interval`,view:v,type:`f32`,access:`read_write`}],body:`let observedRank = ${y?`0.5 * f32(orderedKeys[orderedKeysOffset + ${t.simulationCount*a}u] - ${t.simulationCount*y.rankStride}u)`:`ranks[ranksOffset + ${t.simulationCount}u]`};
let less=strictCount[strictCountOffset];
let inclusive=inclusiveCount[inclusiveCountOffset];
let valid=invalidCount[invalidCountOffset]==0u;
let invalid=bitcast<f32>(0x7fc00000u | (index & 0u));
statistics[statisticsOffset]=select(invalid,observedRank,valid);
statistics[statisticsOffset+1u]=select(invalid,f32(inclusive)/${o}.0,valid);
statistics[statisticsOffset+2u]=1.0/${o}.0; statistics[statisticsOffset+3u]=${t.simulationCount}.0;
interval[intervalOffset]=select(invalid,f32(less)/${o}.0,valid);
interval[intervalOffset+1u]=select(invalid,f32(inclusive)/${o}.0,valid);
status[statusOffset]=select(1u,0u,valid);`}),i(e,{id:`${r}-rank-envelope`,operation:`GPUPointPatternEnvelope`,variant:`global-rank-envelope`,invocationCount:a,bindings:[{name:`observed`,view:t.observed,type:`f32`,access:`read`},{name:`simulations`,view:t.simulations,type:`f32`,access:`read`},{name:`ranks`,view:s,type:`f32`,access:`read`},{name:`critical`,view:c,type:`f32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read`},{name:`lower`,view:t.output.lower,type:`f32`,access:`read_write`},{name:`upper`,view:t.output.upper,type:`f32`,access:`read_write`}],declarations:`fn value(curve:u32,radius:u32)->f32 {if(curve==${t.simulationCount}u){return observed[observedOffset+radius];}return simulations[simulationsOffset+curve*${a}u+radius];}`,body:`var low=bitcast<f32>(0x7fc00000u | (index & 0u)); var high=low; var hasRetained=false;
if(status[statusOffset]==0u) {
 for(var curve=0u;curve<${o}u;curve++) {
  if(ranks[ranksOffset+curve] >= critical[criticalOffset]) {
   let current=value(curve,index);
   if(!hasRetained) {low=current; high=current; hasRetained=true;}
   else {low=min(low,current); high=max(high,current);}
  }
 }
}
lower[lowerOffset+index]=low; upper[upperOffset+index]=high;`})]}function j(e){let t=r(e,[`id`,`observed`,`simulations`,`reference`,`integrationWeights`,`curveRowCount`,`simulationCount`,`rank`,`statistic`,`rankTieBreaker`,`significanceLevel`,`nullModel`,`fittedParameters`,`output`]),n=t.output;return Object.freeze({...t,output:r(n,[`lower`,`upper`,`statistics`,`status`,`pValueInterval`])})}function M(e,t,n,r){let i=n/t;return h(e,t>0&&Number.isInteger(i)&&i>=2,`simulations.length ${n} must be an exact nonempty multiple (at least 2) of observed.length ${t}`),h(e,r===void 0||r===i,`simulationCount ${r} must equal simulations.length / observed.length (${i})`),r??i}function N(e,t=`maximum-deviation`){return h(e,[`maximum-deviation`,`integrated-squared-deviation`,`extreme-rank`].includes(t),`statistic must be maximum-deviation, integrated-squared-deviation or extreme-rank; received ${t}`),t}function P(e,t,n){n!==void 0&&(h(e,n===`extreme-rank-length`,`rankTieBreaker must be 'extreme-rank-length' when provided`),h(e,t===`extreme-rank`,`rankTieBreaker needs statistic 'extreme-rank'`))}function F(e,t,n){if(t!==`extreme-rank`)return;let r=n??.05;h(e,r>0&&r<1,`significanceLevel must lie in (0, 1)`)}var I=4096,L=4096,R=16777216,z=(e,t)=>`
fn getOrderedFloatKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn selectOrderedValue(column: u32, order: u32) -> f32 {
  var answer = 0u;
  for (var bit = 32u; bit > 0u; bit--) {
    let trial = answer | (1u << (bit - 1u));
    var below = 0u;
    for (var other = 0u; other < ${t}u; other++) {
      below += select(0u, 1u, getOrderedFloatKey(simulations[simulationsOffset + other * ${e}u + column]) < trial);
    }
    if (below <= order) { answer = trial; }
  }
  return bitcast<f32>(select(~answer, answer ^ 0x80000000u, (answer & 0x80000000u) != 0u));
}
`,B=class{id;props;estimatedCommandNodeCount;constructor(t){let n=j(t),r=j({...n,statistic:N(n.id??`point-pattern-envelope`,n.statistic),simulationCount:M(n.id??`point-pattern-envelope`,n.observed.length,n.simulations.length,n.simulationCount)});this.id=r.id??`point-pattern-envelope`,this.props=r;let i=r.observed.length,a=r.rank??1,o=this.id;P(o,r.statistic,r.rankTieBreaker),s(o,`observed rows`,i,1,I),s(o,`simulationCount`,r.simulationCount,2,L),h(o,Number.isInteger(a)&&a>=1&&2*a<=r.simulationCount,`rank must be an integer with 1 <= rank and 2 * rank <= simulationCount`),h(o,r.nullModel.trim().length>0,`nullModel must be non-empty`),h(o,[`none`,`fixed-external`,`refit-each-replicate`].includes(r.fittedParameters),`fittedParameters must be 'none', 'fixed-external' or 'refit-each-replicate'`),h(o,r.statistic===void 0||[`maximum-deviation`,`integrated-squared-deviation`,`extreme-rank`].includes(r.statistic),`statistic must be 'maximum-deviation', 'integrated-squared-deviation' or 'extreme-rank'`),h(o,r.statistic===`extreme-rank`||r.reference!==void 0,`reference is required for maximum-deviation and integrated-squared-deviation`),h(o,r.statistic!==`integrated-squared-deviation`||r.integrationWeights!==void 0,`integrationWeights is required for integrated-squared-deviation`);for(let[e,t]of Object.entries({observed:r.observed,"output.lower":r.output.lower,"output.upper":r.output.upper,...r.statistic===`extreme-rank`?{}:{reference:r.reference},...r.statistic===`integrated-squared-deviation`?{integrationWeights:r.integrationWeights}:{}}))g(o,e,t,[`float32`],i);g(o,`simulations`,r.simulations,[`float32`],i*r.simulationCount),g(o,`output.statistics`,r.output.statistics,[`float32`],4),g(o,`output.status`,r.output.status,[`uint32`],1),r.statistic===`extreme-rank`&&(h(o,(r.simulationCount+1)**2*i<=R,`(simulationCount + 1)^2 * observed rows must not exceed ${R}`),F(o,r.statistic,r.significanceLevel)),r.output.pValueInterval&&(h(o,r.statistic===`extreme-rank`,`output.pValueInterval needs statistic 'extreme-rank'`),g(o,`output.pValueInterval`,r.output.pValueInterval,[`float32`],2)),this.estimatedCommandNodeCount=r.statistic===`extreme-rank`?16+(r.rankTieBreaker===`extreme-rank-length`?65:0):5,c(o,this.estimatedCommandNodeCount),e(this.id,r.output,[[r.output.statistics,r.output.status,r.output.pValueInterval],{read:[r.output.status],write:[r.output.lower,r.output.upper]}]),l(this.id,Object.values(r.output),[r.observed,r.simulations,...r.statistic===`extreme-rank`?[]:[r.reference],...r.statistic===`integrated-squared-deviation`?[r.integrationWeights]:[]])}getCommandNodes(e){let{id:r,props:s}=this,c=s.observed.length,l=s.simulationCount,d=s.rank??1;if(o(r,e,[s.observed,s.simulations,...s.statistic===`extreme-rank`?[]:[s.reference],...s.statistic===`integrated-squared-deviation`?[s.integrationWeights]:[],...Object.values(s.output)]),t(e,r,{observed:s.observed,simulations:s.simulations,...s.statistic===`extreme-rank`?{}:{reference:s.reference},...s.statistic===`integrated-squared-deviation`?{integrationWeights:s.integrationWeights}:{},...Object.fromEntries(Object.entries(s.output).map(([e,t])=>[`output.${e}`,t]))}),a(e.device,r,`curve deviations/ranks`,(l+1)*4,`reduce simulationCount`),s.rankTieBreaker===`extreme-rank-length`&&a(e.device,r,`rank-length sort columns`,(l+1)*c*4,`reduce simulationCount or observed rows`),s.statistic===`extreme-rank`)return A(e,s,r);let p=n(e,`${r}-residuals`,`float32`,l+1),m=n(e,`${r}-comparison-flags`,`float32`,l+1),h=n(e,`${r}-deviations`,`float32`,l+1);return[i(e,{id:`${r}-deviations`,operation:`GPUPointPatternEnvelope`,variant:s.statistic??`maximum-deviation`,invocationCount:l+1,bindings:[{name:`observed`,view:s.observed,type:`f32`,access:`read`},{name:`simulations`,view:s.simulations,type:`f32`,access:`read`},{name:`reference`,view:s.reference,type:`f32`,access:`read`},...s.statistic===`integrated-squared-deviation`?[{name:`weights`,view:s.integrationWeights,type:`f32`,access:`read`}]:[],{name:`residuals`,view:p,type:`f32`,access:`read_write`},{name:`deviations`,view:h,type:`f32`,access:`read_write`}],declarations:`${f}\n${u}`,body:`var statistic = 0.0;
  var accumulator = vec2f(0.0);
  var valid = true;
  for (var radius = 0u; radius < ${c}u; radius++) {
    var value = observed[observedOffset + radius];
    if (index < ${l}u) { value = simulations[simulationsOffset + index * ${c}u + radius]; }
    let center = reference[referenceOffset + radius];
    valid = valid && isFiniteFloat(value) && isFiniteFloat(center);
    ${s.statistic===`integrated-squared-deviation`?`let weight = weights[weightsOffset + radius];
    valid = valid && (bitcast<u32>(weight) > 0u && bitcast<u32>(weight) < 0x7f800000u);`:``}
    let deviation = abs(value - center);
    ${s.statistic===`integrated-squared-deviation`?`accumulator = addCompensatedValue(accumulator, weight * deviation * deviation); statistic = accumulator.x;`:`statistic = max(statistic, deviation);`}
  }
  residuals[residualsOffset + index] = accumulator.y;
  deviations[deviationsOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), statistic, valid && isFiniteFloat(statistic));`}),i(e,{id:`${r}-compare`,operation:`GPUPointPatternEnvelope`,variant:`residual-comparison`,invocationCount:l+1,bindings:s.statistic===`integrated-squared-deviation`?[{name:`observed`,view:s.observed,type:`f32`,access:`read`},{name:`simulations`,view:s.simulations,type:`f32`,access:`read`},{name:`reference`,view:s.reference,type:`f32`,access:`read`},{name:`weights`,view:s.integrationWeights,type:`f32`,access:`read`},{name:`deviations`,view:h,type:`f32`,access:`read`},{name:`flags`,view:m,type:`f32`,access:`read_write`}]:[{name:`observed`,view:s.observed,type:`f32`,access:`read`},{name:`simulations`,view:s.simulations,type:`f32`,access:`read`},{name:`reference`,view:s.reference,type:`f32`,access:`read`},{name:`deviations`,view:h,type:`f32`,access:`read`},{name:`flags`,view:m,type:`f32`,access:`read_write`}],declarations:`${f}\nconst CURVE_ROWS: u32 = ${c}u;\nconst SIMULATION_COUNT: u32 = ${l}u;\n${s.statistic===`integrated-squared-deviation`?E:D}`,body:`let observed = deviations[deviationsOffset + ${l}u];
  let value = deviations[deviationsOffset + index];
  let exceeds = ${s.statistic===`integrated-squared-deviation`?`envelopeExactAtLeast(getEnvelopeExactStatistic(index), getEnvelopeExactStatistic(SIMULATION_COUNT))`:`envelopeExactAtLeast(getEnvelopeExactMaximum(index), getEnvelopeExactMaximum(SIMULATION_COUNT))`};
  flags[flagsOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), select(0.0, 1.0, exceeds), isFiniteFloat(value) && isFiniteFloat(observed));`}),i(e,{id:`${r}-test`,operation:`GPUPointPatternEnvelope`,variant:`global-test`,invocationCount:1,bindings:[{name:`deviations`,view:m,type:`f32`,access:`read`},{name:`statistics`,view:s.output.statistics,type:`f32`,access:`read_write`},{name:`status`,view:s.output.status,type:`u32`,access:`read_write`}],declarations:f,body:`let observed = deviations[deviationsOffset + ${l}u];
  var valid = isFiniteFloat(observed);
  var exceedances = 0u;
  for (var replicate = 0u; replicate < ${l}u; replicate++) {
    let value = deviations[deviationsOffset + replicate];
    valid = valid && isFiniteFloat(value);
    exceedances += select(0u, 1u, value >= observed);
  }
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  statistics[statisticsOffset] = select(invalid, observed, valid);
  statistics[statisticsOffset + 1u] = select(invalid, f32(exceedances + 1u) / ${l+1}.0, valid);
  statistics[statisticsOffset + 2u] = 1.0 / ${l+1}.0;
  statistics[statisticsOffset + 3u] = ${l}.0;
  status[statusOffset] = select(1u, 0u, valid);`}),i(e,{id:`${r}-observed-statistic`,operation:`GPUPointPatternEnvelope`,variant:`display-statistic`,invocationCount:1,bindings:[{name:`deviations`,view:h,type:`f32`,access:`read`},{name:`residuals`,view:p,type:`f32`,access:`read`},{name:`status`,view:s.output.status,type:`u32`,access:`read`},{name:`statistics`,view:s.output.statistics,type:`f32`,access:`read_write`}],body:`if (status[statusOffset] == 0u) { statistics[statisticsOffset] = deviations[deviationsOffset + ${l}u] + residuals[residualsOffset + ${l}u]; }`}),i(e,{id:`${r}-pointwise`,operation:`GPUPointPatternEnvelope`,variant:`pointwise`,invocationCount:c,bindings:[{name:`simulations`,view:s.simulations,type:`f32`,access:`read`},{name:`status`,view:s.output.status,type:`u32`,access:`read`},{name:`lower`,view:s.output.lower,type:`f32`,access:`read_write`},{name:`upper`,view:s.output.upper,type:`f32`,access:`read_write`}],declarations:z(c,l),body:`var lowerValue = bitcast<f32>(0x7fc00000u | (index & 0u));
  var upperValue = lowerValue;
  if (status[statusOffset] == 0u) {
    lowerValue = selectOrderedValue(index, ${d-1}u);
    upperValue = selectOrderedValue(index, ${l-d}u);
  }
  lower[lowerOffset + index] = lowerValue;
  upper[upperOffset + index] = upperValue;`})]}};function V(e,t,n){let r=e.length/2,i=new Float32Array(t.length);for(let n=0;n<r;n++)for(let a=n+1;a<r;a++){let r=Math.hypot(e[n*2]-e[a*2],e[n*2+1]-e[a*2+1]);t.forEach((e,t)=>{r<=e&&(i[t]+=2)})}return Float32Array.from(i,(e,i)=>n*e/(r*(r-1))-Math.PI*t[i]**2)}var H=Float32Array.from({length:20},(e,t)=>.01+t*.01),U=.01,W=99,G=60,K=[1,3,5,7,10],q=[.07,.44,.95,.92],J=.3,Y=[.07,.05],X=300,Z=[-.04,.4],Q=[`maximum-deviation`,`integrated-squared-deviation`,`extreme-rank`],$=_({parameters:T,caption:`Japanese earthquake epicenters against 99 simulated patterns of complete spatial randomness.`,createInputs:({world:e})=>{let t=y(5),n=new Float32Array(W*H.length);for(let r=0;r<W;r++){let i=Float32Array.from({length:120},(n,r)=>r%2==0?t()*e.width:t());n.set(V(i,H,e.width),r*H.length)}return{world:e,simulations:n}},build(e,{world:t,simulations:n},r){let i=y(6),a=t.width,o=()=>[i()*t.width,i()],s=x(i,t,G,1,0).positions;for(let e=0;e<G;e++)i()>r.clustering&&s.set(o(),e*2);let c=e.upload(`observed`,`float32`,V(s,H,a)),l=e.allocate(`lower`,`float32`,H.length),u=e.allocate(`upper`,`float32`,H.length);e.graph.add(new B({observed:c.view,simulations:e.upload(`simulations`,`float32`,n).view,reference:e.upload(`reference`,`float32`,new Float32Array(H.length)).view,integrationWeights:e.upload(`weights`,`float32`,new Float32Array(H.length).fill(.01)).view,simulationCount:W,rank:r.rank,statistic:Q[r.statistic],nullModel:`complete spatial randomness`,fittedParameters:`none`,output:{lower:l.view,upper:u.view,statistics:e.allocate(`statistics`,`float32`,4).view,status:e.allocate(`status`,`uint32`,1).view,pValueInterval:r.statistic===2?e.allocate(`p-interval`,`float32`,2).view:void 0}}));let d=Float32Array.from(s,(e,n)=>n%2==0?Y[0]*t.width+e*J:Y[1]+e*J);return{outputs:{observed:c,lower:l,upper:u,pattern:e.upload(`pattern`,`float32x2`,d),band:e.allocate(`band`,`float32x4`,X),outside:e.allocate(`outside`,`float32x2`,H.length),zero:e.upload(`zero`,`float32`,new Float32Array(H.length))}}},buildCache:5,rebuildOn:[`rank`,`statistic`,`clustering`],interaction:{kind:`level`,hint:`read r, pick the rank`,rest:[.5,1-1.5/K.length],resolve(e,{outputs:t,values:n,world:r,peek:i}){let a=Math.min(H.length-1,Math.max(0,Math.floor(v(q,r,e.x,e.y).u*H.length))),o=K[Math.min(K.length-1,Math.floor((1-e.unitY)*K.length))],s=i(t.observed)?.[a],c=i(t.lower)?.[a],l=i(t.upper)?.[a],u=s===void 0||c===void 0||l===void 0?``:s>l?` above envelope`:s<c?` below envelope`:` inside envelope`,d=i(t.lower),f=i(t.upper),p=i(t.observed),m=0,h=0;if(d&&f&&p){let e=e=>(q[1]+(Math.min(Z[1],Math.max(Z[0],e))-Z[0])/(Z[1]-Z[0])*(q[3]-q[1]))*r.height,n=new Float32Array(X*4);for(let t=0;t<X;t++){let i=t/299*(H.length-1),a=Math.floor(i),o=Math.min(H.length-1,a+1),s=i-a,c=b(q,r,(i+.5)/H.length);n.set([c,e(d[a]*(1-s)+d[o]*s),c,e(f[a]*(1-s)+f[o]*s)],t*4)}m=X;let i=new Float32Array(H.length*2);for(let t=0;t<H.length;t++)p[t]<=f[t]&&p[t]>=d[t]||i.set([b(q,r,(t+.5)/H.length),e(p[t])],h++*2);t.band.write(n),t.outside.write(i)}return{settle:{rank:o},focus:[m,h],glyphs:[{shape:`curtain`,x:b(q,r,(a+.5)/H.length)}],readout:`r ${H[a].toFixed(2)} · observed ${s?.toFixed(3)??`...`}${u} · rank ${o===n.rank?o:`${n.rank} → ${o}`}`}}},draw:({outputs:e,interaction:t,theme:n,world:r})=>{let[i,a]=Array.isArray(t.focus)?t.focus:[0,0],o=C({rectangle:w(r,q),x:{range:[H[0]-U/2,H[H.length-1]+U/2],ticks:[.05,.1,.15,.2],title:`r`},y:{range:Z,ticks:[0,.1,.2,.3,.4],title:`K(r) − CSR`}}),s=.62*r.width;return[{layer:`text`,context:!0,...o.grid},{layer:`dots`,context:!0,positions:e.pattern,color:[...n.ink,.8],radius:4.5},...i>0?[{layer:`lines`,segments:e.band,count:i,radius:2.2,color:[.6,.75,.9,.4]}]:[],{layer:`chart`,kind:`line`,context:!0,values:e.zero,range:Z,rectangle:q,color:[.5,.5,.5,.5]},{layer:`chart`,kind:`line`,values:e.lower,range:Z,rectangle:q,radius:3.4,color:[.6,.75,.9,1]},{layer:`chart`,kind:`line`,values:e.upper,range:Z,rectangle:q,radius:3.4,color:[.6,.75,.9,1]},{layer:`chart`,kind:`line`,values:e.observed,range:Z,rectangle:q,radius:3.4,color:[1,.85,.3,1]},...a>0?[{layer:`dots`,positions:e.outside,count:a,color:[...n.categories[1],1],radius:5}]:[],{layer:`text`,...S(o,{labels:[{text:`observed pattern`,at:[Y[0]*r.width,Y[1]+J],anchor:`bottom-left`,offset:[0,3],role:`label`},{text:`observed K`,at:[s,.26],anchor:`left`,swatch:[1,.85,.3]},{text:`envelope of 99 random patterns`,at:[s,.18],anchor:`left`,swatch:[.6,.75,.9]},{text:`observed outside it`,at:[s,.1],anchor:`left`,swatch:1}]})}]}});export{$ as default};