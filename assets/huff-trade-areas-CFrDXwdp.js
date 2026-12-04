import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./gpu-network-cost-weights-DVHC0tni.js";import{n,t as r}from"./spatial-analysis-packed-kernel-DJjak8tZ.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{i as o,t as s}from"./weights-construction-snapshot-BSTQgOz3.js";import{a as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as l,r as u,t as d}from"./catchment-accessibility-validation-FD69kLlW.js";import{p as f,r as p}from"./wgsl-common-BKrfDSni.js";import{t as m}from"./spatial-analysis-quotient-CbSG4rNM.js";import{D as h,j as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as _}from"./spatial-weights-PUAK1p6Y.js";import{l as v}from"./spatial-context-DmS4L1rK.js";import{n as y}from"./define-run-CmSjKmXo.js";import{a as b,c as x,i as S,l as C,n as w,o as T,r as E,s as D}from"./access-D1nF2LEq.js";import{p as O,v as k}from"./roads-B18-dw0U.js";import{sd as A}from"./entry-preview-BpX85BBF.js";var j=`GPUHuffTradeAreas`,M=4294967295;function N(e={}){let t=e.exponent??1;if(!Number.isFinite(Math.fround(t))||!(Math.fround(t)>0))throw Error(`GPUHuffTradeAreas exponent must be positive and finite`);return Float32Array.of(t)}var P=class{id;props;facilityCount;demandCount;constructor(t){let n=a(t,[`id`,`attractiveness`,`demandWeights`,`facilityWeights`,`demand`,`parameters`,`output`]),r=s(),i=n.id??`huff-trade-areas`;t={...n,demandWeights:o(n.demandWeights,r),facilityWeights:n.facilityWeights?o(n.facilityWeights,r):void 0,output:a(n.output,[`tradeArea`,`probabilities`,`tradeAreaProbability`,`expectedDemand`,`demandValidity`])},this.id=i,this.props=t,this.demandCount=_(i,t.demandWeights,`demandWeights`),this.facilityCount=t.attractiveness.length,t.demandWeights?.spatialContext&&t.facilityWeights?.spatialContext&&v(i,t.demandWeights.spatialContext,t.facilityWeights.spatialContext);let{output:c}=t;g(t.attractiveness,[`float32`],`${i} attractiveness`),g(c.tradeArea,[`uint32`],`${i} output.tradeArea`);for(let[e,n]of[[`demand`,t.demand],[`parameters`,t.parameters],[`output.probabilities`,c.probabilities],[`output.tradeAreaProbability`,c.tradeAreaProbability],[`output.expectedDemand`,c.expectedDemand]])n&&g(n,[`float32`],`${i} ${e}`);if(c.tradeArea.length!==this.demandCount)throw Error(`${i} output.tradeArea length must equal the demand count`);if(c.tradeAreaProbability&&c.tradeAreaProbability.length!==this.demandCount)throw Error(`${i} output.tradeAreaProbability length must equal the demand count`);if(c.probabilities&&c.probabilities.length!==t.demandWeights.neighbors.length)throw Error(`${i} output.probabilities length must equal demandWeights.neighbors length`);if(t.parameters&&t.parameters.length<1)throw Error(`${i} parameters must hold 1 word`);if(c.demandValidity&&(g(c.demandValidity,[`uint32`],`${i} output.demandValidity`),e(i,t.demand!==void 0,`output.demandValidity needs demand`),e(i,t.demand?.length===this.demandCount&&c.demandValidity.length===this.demandCount,`demand and output.demandValidity must have one row per demand location`)),c.expectedDemand){if(!t.facilityWeights||!t.demand)throw Error(`${i} output.expectedDemand needs facilityWeights and demand`);if(c.expectedDemand.length!==this.facilityCount)throw Error(`${i} output.expectedDemand length must equal the facility count`);if(t.demand.length!==this.demandCount)throw Error(`${i} demand length must equal the demandWeights row count`);if(_(i,t.facilityWeights,`facilityWeights`)!==this.facilityCount)throw Error(`${i} facilityWeights row count must equal the facility count`)}let l=Object.fromEntries(I(t).map((e,t)=>[`input.${t}`,e])),d={offsets:t.demandWeights.offsets,neighbors:t.demandWeights.neighbors,weights:t.demandWeights.weights},f=t.output.expectedDemand?{offsets:t.facilityWeights?.offsets,neighbors:t.facilityWeights?.neighbors,weights:t.facilityWeights?.weights,demand:t.demand}:{};u(i,l,c,[{reads:d,writes:{tradeArea:c.tradeArea,tradeAreaProbability:c.tradeAreaProbability}},{reads:d,writes:{probabilities:c.probabilities}},{reads:f,writes:{expectedDemand:c.expectedDemand}},{reads:{demand:t.demand},writes:{demandValidity:c.demandValidity}}])}getCommandNodes(e){let{id:t,props:a,facilityCount:o,demandCount:s}=this,{attractiveness:u,demandWeights:g,parameters:_}=a,{output:v}=a;n(e,t,v),h(t,e,[...I(a),...F(v)]),c(e,t,{...Object.fromEntries(I(a).map((e,t)=>[`input.${t}`,e])),...v}),l(e.device,t,`normalization scratch`,s*4*4),l(e.device,t,`attraction scratch`,o*4);let y=i(e,`${t}-normalization`,`float32`,s*4),b=_?[{name:`parameters`,view:_,type:`f32`,access:`read`}]:[],x=i(e,`${t}-attraction`,`float32`,o),S=`const FACILITIES: u32 = ${o}u;
const DEMANDS: u32 = ${s}u;
${f}
${m}
// Mantissas are in [0.5, 1); their difference is exact. The atanh series computes the log
// ratio without rounding away near-equal values or depending on their common power-of-two scale.
fn getHuffLogRatio(value: f32, reference: f32) -> f32 {
  let first = frexp(value);
  let second = frexp(reference);
  var firstFraction = first.fract;
  var differencePower = first.exp - second.exp;
  // Put near-equal values on the same binary scale, including across a power-of-two boundary.
  // The remaining mantissa ratio stays in [0.5, 2], so |difference| <= 1/3.
  if (differencePower < 0 && firstFraction > second.fract) {
    firstFraction *= 0.5;
    differencePower += 1;
  } else if (differencePower > 0 && firstFraction < second.fract) {
    firstFraction *= 2.0;
    differencePower -= 1;
  }
  let difference = (firstFraction - second.fract) / (firstFraction + second.fract);
  let square = difference * difference;
  let series = 1.0 + square * (1.0 / 3.0 + square * (1.0 / 5.0 + square * (1.0 / 7.0 +
    square * (1.0 / 9.0 + square * (1.0 / 11.0 + square * (1.0 / 13.0 + square / 15.0))))));
  return 2.0 * difference * series + f32(differencePower) * 0.6931471805599453;
}
fn getHuffScore(value: f32, weight: f32, reference: f32, referenceWeight: f32, exponent: f32) -> f32 {
  if (exponent == 1.0) {
    // Bounded products preserve exact weighted ties at the default exponent, even if A*w
    // itself would overflow. Multiplying both attractiveness values by 2^k leaves this unchanged.
    let first = frexp(value);
    let second = frexp(weight);
    let firstReference = frexp(reference);
    let secondReference = frexp(referenceWeight);
    return getHuffLogRatio(first.fract * second.fract, firstReference.fract * secondReference.fract) +
      f32(first.exp + second.exp - firstReference.exp - secondReference.exp) * 0.6931471805599453;
  }
  return exponent * getHuffLogRatio(value, reference) + getHuffLogRatio(weight, referenceWeight);
}
// A facility slot counts only with positive finite attractiveness and weight. Infinity would pass a
// positive test and reach frexp, whose result is undefined for it; NaN fails the comparison.
fn isHuffCandidate(value: f32, weight: f32) -> bool {
  return value > 0.0 && weight > 0.0 && isFiniteValue(value) && isFiniteValue(weight);
}
fn getHuffShare(value: f32, weight: f32, reference: f32, referenceWeight: f32, maximum: f32, exponent: f32) -> f32 {
  if (!isHuffCandidate(value, weight)) { return 0.0; }
  return exp(min(getHuffScore(value, weight, reference, referenceWeight, exponent) - maximum, 0.0));
}
fn getHuffContribution(value: f32, weight: f32, reference: f32, referenceWeight: f32, maximum: f32, total: f32, exponent: f32, demand: f32) -> f32 {
  if (!isHuffCandidate(value, weight) || demand == 0.0) { return 0.0; }
  let score = min(getHuffScore(value, weight, reference, referenceWeight, exponent) - maximum, 0.0);
  // Below exp(-256), even the largest finite demand cannot produce a float32 subnormal.
  // This also keeps conversion to an integer exponent finite and in range.
  if (score < -256.0) { return 0.0; }
  let power = i32(floor(score * 1.4426950408889634));
  let fraction = exp(score - f32(power) * 0.6931471805599453);
  let demandParts = frexp(demand);
  return getScaledQuotient(demandParts.fract * fraction, total, 1.0, demandParts.exp + power);
}`,C=e=>`for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let partner = neighbors[neighborsOffset + slot];
    if (partner < FACILITIES) {
      let value = attraction[attractionOffset + partner];
      let weight = weights[weightsOffset + slot];
      if (isHuffCandidate(value, weight)) {
      ${e}
      }
    }
  }`,w=[{name:`offsets`,view:g.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:g.neighbors,type:`u32`,access:`read`},{name:`weights`,view:g.weights,type:`f32`,access:`read`},{name:`attraction`,view:x,type:`f32`,access:`read`},...b],T=[r(e,{id:`${t}-attraction`,operation:j,variant:`attraction`,bindings:[{name:`attractiveness`,view:u,type:`f32`,access:`read`},{name:`attraction`,view:x,type:`f32`,access:`read_write`}],invocationCount:o,body:`attraction[attractionOffset + index] = attractiveness[attractivenessOffset + index];`}),r(e,{id:`${t}-trade-area`,operation:j,variant:`trade-area`,bindings:[...w,{name:`normalization`,view:y,type:`f32`,access:`read_write`},{name:`tradeArea`,view:v.tradeArea,type:`u32`,access:`read_write`},...v.tradeAreaProbability?[{name:`tradeProbability`,view:v.tradeAreaProbability,type:`f32`,access:`read_write`}]:[]],invocationCount:s,declarations:S,body:`let exponent = ${_?`parameters[parametersOffset]`:`1.0`};
  var reference = 0.0;
  var referenceWeight = 0.0;
  ${C(`reference = max(reference, value); referenceWeight = max(referenceWeight, weight);`)}
  var maximum = -3.4e38;
  ${C(`maximum = max(maximum, getHuffScore(value, weight, reference, referenceWeight, exponent));`)}
  var total = 0.0;
  var best = 0.0;
  var bestFacility = ${M}u;
  ${C(`let share = getHuffShare(value, weight, reference, referenceWeight, maximum, exponent);
      total += share;
      if (share > best || (share == best && share > 0.0 && partner < bestFacility)) {
        best = share;
        bestFacility = partner;
      }`)}
  normalization[normalizationOffset + 4u * index] = reference;
  normalization[normalizationOffset + 4u * index + 1u] = referenceWeight;
  normalization[normalizationOffset + 4u * index + 2u] = maximum;
  normalization[normalizationOffset + 4u * index + 3u] = total;
  tradeArea[tradeAreaOffset + index] = select(${M}u, bestFacility, total > 0.0);
  ${v.tradeAreaProbability?`tradeProbability[tradeProbabilityOffset + index] = select(0.0, getSpatialAnalysisQuotient(best,total), total > 0.0);`:``}`})];if(v.probabilities&&T.push(r(e,{id:`${t}-clear-probabilities`,operation:j,variant:`clear-probabilities`,bindings:[{name:`probabilities`,view:v.probabilities,type:`f32`,access:`read_write`}],invocationCount:v.probabilities.length,body:`probabilities[probabilitiesOffset + index] = 0.0;`}),r(e,{id:`${t}-probabilities`,operation:j,variant:`probabilities`,bindings:[...w,{name:`normalization`,view:y,type:`f32`,access:`read`},{name:`probabilities`,view:v.probabilities,type:`f32`,access:`read_write`}],invocationCount:s,declarations:S,body:`let reference = normalization[normalizationOffset + 4u * index];
  let referenceWeight = normalization[normalizationOffset + 4u * index + 1u];
  let maximum = normalization[normalizationOffset + 4u * index + 2u];
  let total = normalization[normalizationOffset + 4u * index + 3u];
  let exponent = ${_?`parameters[parametersOffset]`:`1.0`};
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let partner = neighbors[neighborsOffset + slot];
    var probability = 0.0;
    if (partner < FACILITIES && total > 0.0) {
      probability = getSpatialAnalysisQuotient(getHuffShare(attraction[attractionOffset + partner], weights[weightsOffset + slot], reference, referenceWeight, maximum, exponent),total);
    }
    probabilities[probabilitiesOffset + slot] = probability;
  }`})),v.expectedDemand&&a.facilityWeights&&a.demand){let n=a.facilityWeights;T.push(r(e,{id:`${t}-expected-demand`,operation:j,variant:`expected-demand`,bindings:[{name:`offsets`,view:n.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.weights,type:`f32`,access:`read`},{name:`attraction`,view:x,type:`f32`,access:`read`},{name:`demand`,view:a.demand,type:`f32`,access:`read`},{name:`normalization`,view:y,type:`f32`,access:`read`},...b,{name:`expectedDemand`,view:v.expectedDemand,type:`f32`,access:`read_write`}],invocationCount:o,declarations:S,body:`let exponent = ${_?`parameters[parametersOffset]`:`1.0`};
  var captured = 0.0;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let partner = neighbors[neighborsOffset + slot];
    if (partner < DEMANDS) {
      let reference = normalization[normalizationOffset + 4u * partner];
      let referenceWeight = normalization[normalizationOffset + 4u * partner + 1u];
      let maximum = normalization[normalizationOffset + 4u * partner + 2u];
      let total = normalization[normalizationOffset + 4u * partner + 3u];
      let partnerDemand = demand[demandOffset + partner];
      // A non-finite demand is missing and adds nothing, as in GPUCatchmentAccessibility.
      if (total > 0.0 && isFiniteValue(partnerDemand)) {
        captured += getHuffContribution(attraction[attractionOffset + index], weights[weightsOffset + slot], reference, referenceWeight, maximum, total, exponent, partnerDemand);
      }
    }
  }
  expectedDemand[expectedDemandOffset + index] = captured;`}))}v.demandValidity&&a.demand&&T.push(r(e,{id:`${t}-validity`,operation:j,variant:`validity`,bindings:[{name:`demand`,view:a.demand,type:`f32`,access:`read`},{name:`validity`,view:v.demandValidity,type:`u32`,access:`read_write`}],invocationCount:s,declarations:f,body:`validity[validityOffset + index] = u32(isFiniteValue(demand[demandOffset + index]));`}));let E=d(t,g),D=v.expectedDemand&&a.facilityWeights?d(t,a.facilityWeights):[];for(let[n,i,a,o,s]of[[`tradeArea`,v.tradeArea,E,`u32`,`${M}u`],[`probabilities`,v.probabilities,E,`f32`,`getNaN()`],[`tradeAreaProbability`,v.tradeAreaProbability,E,`f32`,`getNaN()`],[`expectedDemand`,v.expectedDemand,[...E,...D],`f32`,`getNaN()`]])i&&a.length!==0&&T.push(r(e,{id:`${t}-suppress-${n}`,operation:j,variant:`incomplete-input`,bindings:[...a.map(({flag:e},t)=>({name:`loss${t}`,view:e,type:`u32`,access:`read`})),{name:`result`,view:i,type:o,access:`read_write`}],invocationCount:i.length,declarations:o===`f32`?p:void 0,body:`if (${a.map(({test:e},t)=>`loss${t}[loss${t}Offset] ${e}`).join(` || `)}) {
  result[resultOffset + index] = ${s};
}`}));return T.flat()}};function F(e){return[e.probabilities,e.tradeArea,e.tradeAreaProbability,e.expectedDemand,e.demandValidity]}function I(e){return[e.attractiveness,e.output.expectedDemand||e.output.demandValidity?e.demand:void 0,e.parameters,e.demandWeights.offsets,e.demandWeights.neighbors,e.demandWeights.weights,...d(e.id??`huff-trade-areas`,e.demandWeights).map(e=>e.flag),...e.output.expectedDemand?[e.facilityWeights?.offsets,e.facilityWeights?.neighbors,e.facilityWeights?.weights,...e.facilityWeights?d(e.id??`huff-trade-areas`,e.facilityWeights).map(e=>e.flag):[]]:[]]}var L=y({parameters:A,caption:`Each demand location is colored by the facility with the highest Huff probability.`,createInputs:({random:e,world:t})=>{let n=S(e,t,6,360);return{...n,drag:b(n)}},build(e,n){let{network:r}=n,i=C(e,r),a=e.upload(`facility-nodes`,`uint32`,n.facilityNodes),o=e.upload(`facilities`,`float32x2`,n.facilityPositions),s=w(e,i,a,r.nodeCount),c=e.allocate(`decay-parameters`,`float32`,4),l=e.allocate(`exponent`,`float32`,1),u=n.facilityNodes.length,d=E(e,s,u,n.demandNodes,`columns`,c),f=e.allocate(`trade-area`,`uint32`,n.demandNodes.length);return e.graph.add(new P({attractiveness:e.upload(`attractiveness`,`float32`,n.supply).view,demandWeights:d.spatialWeights,parameters:l.view,output:{tradeArea:f.view}})),{outputs:{...k(e,r),tradeArea:f,demands:e.upload(`demands`,`float32x2`,n.demandPositions),facilities:o,facilityIds:e.upload(`facility-ids`,`uint32`,T(u))},update:e=>{a.write(n.facilityNodes),o.write(n.facilityPositions),i.costLimit.write(Float32Array.of(2.5)),c.write(t({costLimit:e.costLimit,decay:`exponential`,beta:e.beta})),l.write(N({exponent:e.exponent}))}}},interaction:{kind:`drag`,hint:`drag a facility`,rest:({inputs:e,toUnit:t})=>t([e.drag.defaultPositions[0],e.drag.defaultPositions[1]]),resolve(e,{inputs:t,values:n,peek:r,outputs:i}){let a=x(t,t.drag,e.x,e.y),o=[t.network.nodes[a.node*2],t.network.nodes[a.node*2+1]];return{rerun:a.changed,glyphs:[{shape:`crosshair`,at:o,size:14}],readout:`facility ${a.facility+1} · exponent ${n.exponent} · beta ${n.beta}`}}},draw:({outputs:e,theme:t})=>[O(e),{layer:`dots`,positions:e.demands,values:e.tradeArea,radius:8},...D(e.facilities,t,{ids:e.facilityIds,radius:9})]});export{L as default};