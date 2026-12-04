import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-reduction-3lRYdrui.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as r,t as i}from"./ensemble-score-crps-_dYRsNOT.js";import{h as a,r as o,u as s}from"./wgsl-common-BKrfDSni.js";import{C as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./regression-output-dispatches-BS2cuspK.js";import{r as g}from"./analysis-validation-error-CvcPbFHS.js";import{n as _}from"./define-run-CmSjKmXo.js";import{M as v,N as y,c as b}from"./pointer-overlay-BrluZLp7.js";import{n as x,t as S}from"./forecast-nPuSjw5g.js";import{a as C}from"./surface-DkZ_rHAp.js";import{oi as w}from"./entry-preview-BpX85BBF.js";function T(e,t){let{estimator:n}=t;return g(e,n===void 0||n===`fair`||n===`empirical`,`estimator must be fair or empirical; received ${String(n)}`),n??`empirical`}function E(e,t){let n=[];for(let n of Object.keys(t))g(e,n===`crps`||n===`energyScore`||n===`variogramScore`,`output.${n} is unknown; accepted outputs are crps, energyScore and variogramScore`);for(let e of[`crps`,`energyScore`,`variogramScore`]){let r=t[e];r!==void 0&&n.push([e,r])}return g(e,n.length>0,`output needs crps, energyScore or variogramScore`),n}var D=`GPUEnsembleScores`,O=65535,k=67108863,A=4294967294,j=2147483647,M=32,N=class{id;props;estimator;estimatedCommandNodeCount=M;constructor(e){this.id=e.id??`ensemble-scores`;let{estimator:t}=e;this.estimator=T(this.id,`fair`in e?e:{estimator:t});let n=E(this.id,e.output);e={id:e.id,ensemble:e.ensemble,observations:e.observations,memberCount:e.memberCount,dimension:e.dimension,estimator:t,variogramOrder:e.variogramOrder,variogramPairs:e.variogramPairs,variogramWeights:e.variogramWeights,output:Object.fromEntries(n)};let r=this.estimator===`fair`;this.props=e;let{id:i}=this;d(i,this.estimatedCommandNodeCount);let{output:a,memberCount:o,dimension:s}=e;if(E(i,a),l(i,`memberCount`,o,r?2:1,O),l(i,`dimension`,s,1,k),l(i,`memberCount * dimension`,o*s,1,A),u(e.ensemble,[`float32`],`${i} ensemble`),u(e.observations,[`float32`],`${i} observations`),e.ensemble.length<o*s)throw Error(`${i} ensemble needs memberCount * dimension rows`);if(e.observations.length<s)throw Error(`${i} observations needs dimension rows`);if(!a.crps&&!a.energyScore&&!a.variogramScore)throw Error(`${i} needs crps, energyScore or variogramScore output`);if(a.crps&&(u(a.crps,[`float32`],`${i} output.crps`),a.crps.length<s))throw Error(`${i} output.crps needs dimension rows`);if(a.energyScore&&(u(a.energyScore,[`float32`],`${i} output.energyScore`),a.energyScore.length!==1))throw Error(`${i} output.energyScore must have one row`);if(!!a.variogramScore!=!!e.variogramPairs)throw Error(`${i} output.variogramScore and variogramPairs go together`);if(a.variogramScore&&e.variogramPairs){if(u(a.variogramScore,[`float32`],`${i} output.variogramScore`),u(e.variogramPairs,[`uint32x2`],`${i} variogramPairs`),l(i,`variogramPairs.length`,e.variogramPairs.length,1,j),a.variogramScore.length!==1||e.variogramPairs.length<1)throw Error(`${i} output.variogramScore must have one row and variogramPairs one pair`);if(e.variogramWeights&&(u(e.variogramWeights,[`float32`],`${i} variogramWeights`),e.variogramWeights.length<e.variogramPairs.length))throw Error(`${i} variogramWeights needs one row per pair`)}else if(e.variogramWeights)throw Error(`${i} variogramWeights needs variogramPairs`);let c=Math.fround(e.variogramOrder??.5);p(i,`variogramOrder`,e.variogramOrder??.5,0),g(i,Math.fround(c)>0,`variogramOrder must be positive when represented as float32`),h(i,a,[]),f(i,[a.crps,a.energyScore,a.variogramScore],[e.ensemble,e.observations,e.variogramPairs,e.variogramWeights])}getCommandNodes(l){let{id:u,props:d}=this,f=this.estimator===`fair`,{output:p,memberCount:h,dimension:g}=d;m(l,u,{ensemble:d.ensemble,observations:d.observations,variogramPairs:d.variogramPairs,variogramWeights:d.variogramWeights,...p});for(let[e,t]of[[`energy terms`,p.energyScore?h:0],[`variogram terms`,p.variogramScore?d.variogramPairs.length:0]]){if(!t)continue;c(l.device,u,e,t*4,`reduce members or variogram pairs`);let n=t;for(;n>256;)n=Math.ceil(n/256),c(l.device,u,`${e} reduction partials`,n*4,`reduce members or variogram pairs`)}let _=[],v=`${h}u`,y=`${g}u`,b=1/(2*h*(f?h-1:h)),x=(e,n,r)=>{_.push(...new t({id:`${u}-${e}-sum`,input:n,output:r,operation:`sum`}).getCommandNodes(l))},S=f&&g===1?p.energyScore:void 0;for(let[e,t]of[[`crps`,p.crps],[`scalar-energy`,S]])t&&_.push(r(l,{id:`${u}-${e}`,ensemble:d.ensemble,observations:d.observations,output:t,memberCount:h,dimension:g,fair:f}));if(p.energyScore&&!S){let t=e(l,`${u}-energy-terms`,`float32`,h);_.push(n(l,{id:`${u}-energy-terms`,operation:D,variant:f?`energy-terms-fair`:`energy-terms`,bindings:[{name:`ensemble`,view:d.ensemble,type:`f32`,access:`read`},{name:`observations`,view:d.observations,type:`f32`,access:`read`},{name:`terms`,view:t,type:`f32`,access:`read_write`}],invocationCount:h,declarations:`${i}\n${a}\n${o}
// A raw ratio of near-maximum magnitudes can become multiply-by-zero when Metal
// lowers division to a flushed subnormal reciprocal. Divide bounded mantissas instead.
fn accumulateEnsembleMagnitude(state: vec2<f32>, magnitude: f32) -> vec2<f32> {
  if (isNanValue(magnitude)) { return vec2<f32>(getNaN()); }
  if (!isFiniteBits(state.x)) { return state; }
  if (!isFiniteBits(magnitude)) { return vec2<f32>(magnitude, 1.0); }
  if (magnitude == 0.0) { return state; }
  if (state.x < magnitude) { let ratio = getScaledQuotient(state.x, magnitude, 1.0, 0); return vec2<f32>(magnitude, 1.0 + state.y * ratio * ratio); }
  let ratio = getScaledQuotient(magnitude, state.x, 1.0, 0); return vec2<f32>(state.x, state.y + ratio * ratio);
}`,body:`var observedNorm = vec2<f32>(0.0);
  for (var site = 0u; site < ${y}; site++) {
    let memberValue = ensemble[ensembleOffset + index * ${y} + site];
    if (!isFiniteBits(memberValue)) { terms[termsOffset + index] = getNaN(); return; }
    let magnitude = getEnsembleWeightedDifference(memberValue, observations[observationsOffset + site], 1.0 / f32(${h}));
    observedNorm = accumulateEnsembleMagnitude(observedNorm, magnitude);
  }
  var pairSum = 0.0;
  for (var other = 0u; other < ${v}; other++) {
    var pairNorm = vec2<f32>(0.0);
    for (var site = 0u; site < ${y}; site++) {
      let otherValue = ensemble[ensembleOffset + other * ${y} + site];
      if (!isFiniteBits(otherValue)) { terms[termsOffset + index] = getNaN(); return; }
      let magnitude = getEnsembleWeightedDifference(ensemble[ensembleOffset + index * ${y} + site], otherValue, f32(${b}));
      pairNorm = accumulateEnsembleMagnitude(pairNorm, magnitude);
    }
    pairSum += pairNorm.x * sqrt(pairNorm.y);
  }
  terms[termsOffset + index] = observedNorm.x * sqrt(observedNorm.y) - pairSum;`})),x(`energy`,t,p.energyScore)}if(p.variogramScore&&d.variogramPairs){let t=d.variogramPairs.length,r=Math.fround(d.variogramOrder??.5),i=e(l,`${u}-variogram-terms`,`float32`,t);_.push(n(l,{id:`${u}-variogram-terms`,operation:D,variant:`variogram-terms`,bindings:[{name:`ensemble`,view:d.ensemble,type:`f32`,access:`read`},{name:`observations`,view:d.observations,type:`f32`,access:`read`},{name:`pairs`,view:d.variogramPairs,type:`u32`,access:`read`},...d.variogramWeights?[{name:`weights`,view:d.variogramWeights,type:`f32`,access:`read`}]:[],{name:`terms`,view:i,type:`f32`,access:`read_write`}],invocationCount:t,declarations:`${s}
${o}
struct VariogramGap { fraction: f32, exponent: i32 }
// Decode before arithmetic so a subnormal endpoint can be normalized without being flushed.
fn getVariogramParts(value: f32) -> VariogramGap {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return VariogramGap(0.0, 0); }
  var fractionBits = magnitude;
  var exponent = i32((magnitude >> 23u) & 255u) - 126;
  if ((magnitude & 0x7f800000u) == 0u) {
    let shift = countLeadingZeros(magnitude) - 8u;
    fractionBits = magnitude << shift;
    exponent = -125 - i32(shift);
  }
  return VariogramGap(bitcast<f32>((bits & 0x80000000u) | 0x3f000000u |
    (fractionBits & 0x7fffffu)), exponent);
}
fn getVariogramGap(firstValue: f32, secondValue: f32) -> VariogramGap {
  let firstParts = getVariogramParts(firstValue);
  let secondParts = getVariogramParts(secondValue);
  if (firstParts.fraction == 0.0) { return VariogramGap(abs(secondParts.fraction), secondParts.exponent); }
  if (secondParts.fraction == 0.0) { return VariogramGap(abs(firstParts.fraction), firstParts.exponent); }
  let frame = max(firstParts.exponent, secondParts.exponent);
  let magnitude = abs(ldexp(firstParts.fraction, firstParts.exponent - frame)
    - ldexp(secondParts.fraction, secondParts.exponent - frame));
  if (magnitude == 0.0) { return VariogramGap(0.0, 0); }
  let parts = frexp(magnitude);
  return VariogramGap(parts.fract, frame + parts.exp);
}
fn getLargerVariogramGap(firstGap: VariogramGap, secondGap: VariogramGap) -> VariogramGap {
  if (firstGap.fraction == 0.0) { return secondGap; }
  if (secondGap.fraction == 0.0) { return firstGap; }
  if (secondGap.exponent > firstGap.exponent ||
      (secondGap.exponent == firstGap.exponent && secondGap.fraction > firstGap.fraction)) { return secondGap; }
  return firstGap;
}
fn getVariogramMagnitude(gap: VariogramGap, maximumGap: VariogramGap) -> f32 {
  if (gap.fraction == 0.0) { return 0.0; }
  ${r===1?`return ldexp(gap.fraction, gap.exponent - maximumGap.exponent);`:`
  let relativeLogarithm = log2(gap.fraction / maximumGap.fraction)
    + f32(gap.exponent - maximumGap.exponent);
  return exp2(f32(${r}) * relativeLogarithm);`}
}
fn getVariogramDiscrepancy(observed: VariogramGap, forecast: VariogramGap, maximumGap: VariogramGap) -> f32 {
  ${r===.5?`
  // Rationalize close square roots before dividing by the common scale. This preserves a
  // small gap difference instead of subtracting independently rounded nonlinear ratios.
  if (observed.fraction != 0.0 && forecast.fraction != 0.0) {
    let firstScaled = ldexp(observed.fraction, observed.exponent - maximumGap.exponent);
    let secondScaled = ldexp(forecast.fraction, forecast.exponent - maximumGap.exponent);
    let denominator = sqrt(firstScaled) + sqrt(secondScaled);
    if (denominator != 0.0) {
      return ((firstScaled - secondScaled) / denominator) / sqrt(maximumGap.fraction);
    }
  }`:``}
  return getVariogramMagnitude(observed, maximumGap) - getVariogramMagnitude(forecast, maximumGap);
}
fn restoreVariogramSquare(difference: f32, scalePower: f32, weight: f32) -> f32 {
  if (difference == 0.0 || (bitcast<u32>(weight) & 0x7fffffffu) == 0u) { return 0.0; }
  let differenceParts = frexp(difference);
  let weightParts = getVariogramParts(weight);
  let productParts = frexp(differenceParts.fract * differenceParts.fract * weightParts.fraction);
  let power = 2.0 * (f32(differenceParts.exp) + scalePower)
    + f32(weightParts.exponent + productParts.exp);
  let wholePower = floor(power);
  if (wholePower > 128.0) { var overflowBits = 0x7f800000u; return bitcast<f32>(overflowBits); }
  if (wholePower < -150.0) { return 0.0; }
  return ldexp(productParts.fract * exp2(power - wholePower), i32(wholePower));
}`,body:`let first = pairs[pairsOffset + index * 2u];
  let second = pairs[pairsOffset + index * 2u + 1u];
  if (first >= ${y} || second >= ${y}) {
    terms[termsOffset + index] = getNaN();
    return;
  }
  let weight = ${d.variogramWeights?`weights[weightsOffset + index]`:`1.0`};
  let weightBits = bitcast<u32>(weight);
  if (!isFiniteBits(weight) || ((weightBits & 0x80000000u) != 0u && (weightBits & 0x7fffffffu) != 0u)) {
    terms[termsOffset + index] = getNaN(); return;
  }
  let observedFirst = observations[observationsOffset + first];
  let observedSecond = observations[observationsOffset + second];
  let observedGap = getVariogramGap(observedFirst, observedSecond);
  var maximumGap = observedGap;
  var valid = isFiniteBits(observedFirst) && isFiniteBits(observedSecond);
  for (var member = 0u; member < ${v}; member++) {
    let firstValue = ensemble[ensembleOffset + member * ${y} + first];
    let secondValue = ensemble[ensembleOffset + member * ${y} + second];
    valid = valid && isFiniteBits(firstValue) && isFiniteBits(secondValue);
    maximumGap = getLargerVariogramGap(maximumGap, getVariogramGap(firstValue, secondValue));
  }
  if (!valid) { terms[termsOffset + index] = getNaN(); return; }
  if (maximumGap.fraction == 0.0) { terms[termsOffset + index] = 0.0; return; }
  let scalePower = ${r===1?`f32(maximumGap.exponent)`:`(f32(maximumGap.exponent) + log2(maximumGap.fraction)) * f32(${r})`};
  var difference = 0.0;
  for (var member = 0u; member < ${v}; member++) {
    let forecastGap = getVariogramGap(ensemble[ensembleOffset + member * ${y} + first],
      ensemble[ensembleOffset + member * ${y} + second]);
    difference += getVariogramDiscrepancy(observedGap, forecastGap, maximumGap);
  }
  terms[termsOffset + index] = restoreVariogramSquare(difference / f32(${h}), scalePower,
    weight);`})),x(`variogram`,i,p.variogramScore)}return _}},P=360,F=32,I=5,L=[-4,-3,-2,-1,0,1,2,3,4];function R({random:e,world:t}){let n=x(e,t,P),r=(n.panel.y0+n.panel.y1)/2,i=e=>n.panel.x0+(Math.max(-5,Math.min(I,e))+I)/10*(n.panel.x1-n.panel.x0),a=new Float32Array((L.length+1)*4);return a.set([i(-5),r,i(I),r]),L.forEach((e,t)=>a.set([i(e),r-.012,i(e),r+.012],(t+1)*4)),{...n,lineY:r,toX:i,axis:a,fields:S(e,n.positions,F,.22),index:y(n.positions),order:Uint32Array.from({length:n.count},(e,t)=>t).sort((e,t)=>n.positions[e*2+1]-n.positions[t*2+1]),probe:n.defaultStation}}function z(e,t,n,r){return e.baseline[r]+t*e.fields[n*e.count+r]}var B=_({parameters:w,caption:`Sample CRPS of Helene day-two rain at Carolina stations; ensemble = day-one rain plus correlated perturbations (scenario).`,createInputs:R,rebuildOn:[`memberCount`,`fair`],build(e,t,n){let r=n.memberCount,i=e.allocate(`ensemble`,`float32`,r*t.count),a=e.allocate(`crps`,`float32`,t.count);return e.graph.add(new N({ensemble:i.view,observations:e.upload(`observations`,`float32`,t.residuals).view,memberCount:r,dimension:t.count,estimator:n.fair===1?`fair`:`empirical`,output:{crps:a.view}})),{outputs:{crps:a,positions:e.upload(`positions`,`float32x2`,t.positions),axis:e.upload(`axis`,`float32x4`,t.axis)},update:e=>{let n=new Float32Array(r*t.count);for(let i=0;i<r;i++)for(let r=0;r<t.count;r++)n[i*t.count+r]=z(t,e.spread,i,r);i.write(n)}}},interaction:{kind:`probe`,hint:`probe a station`,rest:({inputs:e,toUnit:t})=>t([e.positions[e.defaultStation*2],e.positions[e.defaultStation*2+1]]),resolve(e,{inputs:t,outputs:n,values:r,pixelSize:i,peek:a}){if(e.x<t.mapWidth)t.probe=v(t.index,e.x,e.y,t.probe);else{let n=(e.y-t.panel.y0)/(t.panel.y1-t.panel.y0),r=Math.round(Math.min(1,Math.max(0,n))*(t.order.length-1));t.probe=t.order[r]}let o=t.probe,s=[t.positions[o*2],t.positions[o*2+1]],c=[C(t.panel,!0),{shape:`ring`,at:s,radius:8*i}],l=t.lineY,u=Array.from({length:r.memberCount},(e,n)=>z(t,r.spread,n,o)).sort((e,t)=>e-t),d=l+.1,f=.28,p=d+f,m=[t.toX(-5),d];u.forEach((e,n)=>{let r=t.toX(e);c.push({shape:`line`,from:[r,l],to:[r,l+.07]}),m.push(r,d+n/u.length*f,r,d+(n+1)/u.length*f)}),m.push(t.toX(I),p);let h=t.toX(t.residuals[o]);c.push({shape:`polyline`,points:m},{shape:`polyline`,points:[t.toX(-5),d,h,d,h,p,t.toX(I),p],dashed:!0},{shape:`line`,from:[h,l-.06],to:[h,d]},{shape:`ring`,at:[h,l],radius:6*i});let g=a(n.crps),_=0;if(g){for(let e=0;e<t.count;e++)_+=g[e];_/=t.count}return{glyphs:c,spotlight:null,readout:g?`CRPS ${b(g[o],2)} here · mean ${b(_,2)}${r.fair===1?` · fair`:``}`:`station ${o}`}}},draw:({inputs:e,outputs:t})=>[{layer:`lines`,context:!0,segments:t.axis,alpha:.8},{layer:`dots`,positions:t.positions,values:t.crps,ramp:`sequential`,range:[0,2.5],radius:5}]});export{B as default};