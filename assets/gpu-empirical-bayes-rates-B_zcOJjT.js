import{d as e,n as t,r as n,v as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-reduction-3lRYdrui.js";import{t as a}from"./statistics-kernel-node-DbH0yRV-.js";import{D as o,_ as s,j as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as f}from"./status-MPS6789t.js";import{n as p,t as m}from"./float32-values-tgmhwQkW.js";import{t as h}from"./spatial-autocorrelation-kernels-Ugacgch5.js";var g=`GPUEmpiricalBayesRates`,_=256,v=4294967039,y={count:0,eventSum:1,populationSum:2,pooledRate:3,weightedRateVariance:4,priorVariance:5,clampedPriorVariance:6,length:8},b=class{id;props;constructor(e){let i=t(e,[`id`,`events`,`populations`,`mask`,`clampPriorVariance`,`output`]),a=t(i.output,[`includedCount`,`status`,`standardizedRates`,`smoothedRates`,`rawRates`,`summary`,`excessRisk`]),o=a.status?Object.freeze({...a,status:n(i.id??`empirical-bayes-rates`,a.status,[`invalidCount`])}):a,u=Object.freeze({...i,output:o}),m=u.id??`empirical-bayes-rates`;this.id=m,this.props=u;let h=p(u.events,`${m} events`);if(s(m,`events rows`,h,1,v),h<1)throw Error(`${m} events must hold at least one row`);if(p(u.populations,`${m} populations`)!==h)throw Error(`${m} populations length must equal the events length`);if(u.mask&&(r(u.mask,`${m} mask`),u.mask.length!==h))throw Error(`${m} mask length must equal the events length`);for(let[e,t]of[[`standardizedRates`,o.standardizedRates],[`smoothedRates`,o.smoothedRates],[`rawRates`,o.rawRates],[`excessRisk`,o.excessRisk]])if(t&&(c(t,[`float32`],`${m} output.${e}`),t.length!==h))throw Error(`${m} output.${e} length must equal the events length`);if(o.summary&&(c(o.summary,[`float32`],`${m} output.summary`),o.summary.length<y.length))throw Error(`${m} output.summary is too short`);if(!o.standardizedRates&&!o.smoothedRates&&!o.rawRates&&!o.summary&&!o.excessRisk&&!o.includedCount&&!o.status?.invalidCount)throw Error(`${m} requests no output`);f(m,o.status??{});for(let[e,t]of[[`includedCount`,o.includedCount],[`status.invalidCount`,o.status?.invalidCount]])t&&(c(t,[`uint32`],`${m} output.${e}`),s(m,`output.${e} length`,t.length,1,1));d(m,{...o,status:void 0,...o.status}),l(m,[o.standardizedRates,o.smoothedRates,o.rawRates,o.summary,o.excessRisk,o.includedCount,o.status?.invalidCount],[u.events,u.populations,u.mask])}getCommandNodes(t){let{id:n,props:r}=this;u(t,n,r,{"summary moments":y.length*4,"row conversion and invalid flags":r.events.length*4,"three-column partials":Math.ceil(r.events.length/_)*3*4});let{mask:s,output:c}=r;o(n,t,[r.events,r.populations,s,c.standardizedRates,c.smoothedRates,c.rawRates,c.excessRisk,c.summary]);let l=m(t,`${n}-events`,r.events),d=m(t,`${n}-populations`,r.populations),f=l.view,p=d.view,v=f.length,b=Math.ceil(v/_),x=e(t,`${n}-partials-a`,`float32`,3*b),S=e(t,`${n}-partials-b`,`float32`,b),C=e(t,`${n}-totals-a`,`float32`,3),w=c.summary??e(t,`${n}-summary`,`float32`,y.length),T=e(t,`${n}-count-partials`,`uint32`,b),E=c.includedCount??e(t,`${n}-count`,`uint32`,1),D=y,O=r.clampPriorVariance??!0,k=`const ROWS: u32 = ${v}u;
const LANES: u32 = ${_}u;
const GROUPS: u32 = ${b}u;
${h}
var<workgroup> scratch: array<f32, ${_}>;
// Fixed-order tree sum of one value per lane. Every lane of the workgroup must call it together.
fn reduceSum(value: f32, lane: u32) -> f32 {
  workgroupBarrier();
  scratch[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      scratch[lane] += scratch[lane + stride];
    }
    workgroupBarrier();
  }
  return scratch[0];
}`,A=s?[{name:`mask`,view:s,type:`u32`,access:`read`}]:[],j=`${s?`mask[maskOffset + index] != 0u && `:``}isFiniteFloat(e) && e >= 0.0 && isFiniteFloat(b) && b > 0.0`,M=`var e = 0.0;
  var b = 0.0;
  var included = false;
  if (index < ROWS) {
    e = events[eventsOffset + index];
    b = populations[populationsOffset + index];
    included = ${j};
  }`,N=[...l.nodes,...d.nodes,a(t,{id:`${n}-partials-a`,operation:g,variant:`partials-a`,bindings:[{name:`events`,view:f,type:`f32`,access:`read`},{name:`populations`,view:p,type:`f32`,access:`read`},...A,{name:`partialsA`,view:x,type:`f32`,access:`read_write`},{name:`countPartials`,view:T,type:`u32`,access:`read_write`}],invocationCount:b*_,workgroupSize:_,guardIndex:!1,declarations:k,body:`let lane = localInvocationIndex;
  let group = (index - lane) / LANES;
  ${M}
  let count = reduceSum(select(0.0, 1.0, included), lane);
  let eventSum = reduceSum(select(0.0, e, included), lane);
  let populationSum = reduceSum(select(0.0, b, included), lane);
  if (lane == 0u) {
    countPartials[countPartialsOffset + group] = u32(count);
    partialsA[partialsAOffset + group] = count;
    partialsA[partialsAOffset + GROUPS + group] = eventSum;
    partialsA[partialsAOffset + 2u * GROUPS + group] = populationSum;
  }`}),...new i({id:`${n}-exact-count`,input:T,output:E,operation:`sum`}).getCommandNodes(t),a(t,{id:`${n}-totals-a`,operation:g,variant:`totals-a`,bindings:[{name:`partialsA`,view:x,type:`f32`,access:`read`},{name:`totalsA`,view:C,type:`f32`,access:`read_write`}],invocationCount:3*_,workgroupSize:_,guardIndex:!1,declarations:k,body:`let lane = localInvocationIndex;
  let column = index / LANES;
  var sum = 0.0;
  for (var group = lane; group < GROUPS; group += LANES) {
    sum += partialsA[partialsAOffset + column * GROUPS + group];
  }
  let total = reduceSum(sum, lane);
  if (lane == 0u) {
    totalsA[totalsAOffset + column] = total;
  }`}),a(t,{id:`${n}-partials-b`,operation:g,variant:`partials-b`,bindings:[{name:`events`,view:f,type:`f32`,access:`read`},{name:`populations`,view:p,type:`f32`,access:`read`},...A,{name:`totalsA`,view:C,type:`f32`,access:`read`},{name:`partialsB`,view:S,type:`f32`,access:`read_write`}],invocationCount:b*_,workgroupSize:_,guardIndex:!1,declarations:k,body:`let lane = localInvocationIndex;
  let group = (index - lane) / LANES;
  ${M}
  let pooledRate = totalsA[totalsAOffset + 1u] / totalsA[totalsAOffset + 2u];
  let deviation = e / b - pooledRate;
  let total = reduceSum(select(0.0, b * deviation * deviation, included), lane);
  if (lane == 0u) {
    partialsB[partialsBOffset + group] = total;
  }`}),a(t,{id:`${n}-summary`,operation:g,variant:`summary`,bindings:[{name:`totalsA`,view:C,type:`f32`,access:`read`},{name:`exactCount`,view:E,type:`u32`,access:`read`},{name:`partialsB`,view:S,type:`f32`,access:`read`},{name:`summary`,view:w,type:`f32`,access:`read_write`}],invocationCount:_,workgroupSize:_,guardIndex:!1,declarations:k,body:`let lane = localInvocationIndex;
  var sum = 0.0;
  for (var group = lane; group < GROUPS; group += LANES) {
    sum += partialsB[partialsBOffset + group];
  }
  let deviationSum = reduceSum(sum, lane);
  if (lane == 0u) {
    let count = exactCount[exactCountOffset];
    let eventSum = totalsA[totalsAOffset + 1u];
    let populationSum = totalsA[totalsAOffset + 2u];
    let pooledRate = eventSum / populationSum;
    let weightedVariance = deviationSum / populationSum;
    summary[summaryOffset + ${D.count}u] = f32(count);
    summary[summaryOffset + ${D.eventSum}u] = eventSum;
    summary[summaryOffset + ${D.populationSum}u] = populationSum;
    summary[summaryOffset + ${D.pooledRate}u] = pooledRate;
    summary[summaryOffset + ${D.weightedRateVariance}u] = weightedVariance;
    let priorVariance = weightedVariance - pooledRate / (divideBySpatialCount(populationSum, count));
    summary[summaryOffset + ${D.priorVariance}u] = priorVariance;
    summary[summaryOffset + ${D.clampedPriorVariance}u] = max(priorVariance, 0.0);
    for (var field = ${D.clampedPriorVariance+1}u; field < ${D.length}u; field++) {
      summary[summaryOffset + field] = 0.0;
    }
  }`})];if(c.status?.invalidCount){let r=e(t,`${n}-invalid-flags`,`uint32`,v);N.push(a(t,{id:`${n}-invalid-flags`,operation:g,invocationCount:v,bindings:[{name:`events`,view:f,type:`f32`,access:`read`},{name:`populations`,view:p,type:`f32`,access:`read`},...A,{name:`invalidFlags`,view:r,type:`u32`,access:`read_write`}],declarations:k,body:`let e = events[eventsOffset + index]; let b = populations[populationsOffset + index];
  invalidFlags[invalidFlagsOffset + index] = u32(${s?`mask[maskOffset + index] != 0u && `:``}!(isFiniteFloat(e) && e >= 0.0 && isFiniteFloat(b) && b > 0.0));`}),...new i({id:`${n}-invalid-count`,input:r,output:c.status.invalidCount,operation:`sum`}).getCommandNodes(t))}let P=[],F=[],I=[];for(let[e,t,n]of[[`standardizedRates`,c.standardizedRates,`standardized`],[`smoothedRates`,c.smoothedRates,`smoothed`],[`rawRates`,c.rawRates,`rate`],[`excessRisk`,c.excessRisk,`select(nan, e / (b * pooledRate), b * pooledRate > 0.0)`]])t&&(P.push({name:e,view:t,type:`f32`,access:`read_write`}),F.push(`${e}[${e}Offset + index] = ${n};`),I.push(`${e}[${e}Offset + index] = nan;`));return P.length===0||N.push(a(t,{id:`${n}-rates`,operation:g,variant:`rates`,bindings:[{name:`events`,view:f,type:`f32`,access:`read`},{name:`populations`,view:p,type:`f32`,access:`read`},...A,{name:`summary`,view:w,type:`f32`,access:`read`},...P],invocationCount:v,declarations:k,body:`let e = events[eventsOffset + index];
  let b = populations[populationsOffset + index];
  let nan = getQuietNaN(index);
  if (!(${j})) {
    ${I.join(`
    `)}
    return;
  }
  let pooledRate = summary[summaryOffset + ${D.pooledRate}u];
  let priorVariance = summary[summaryOffset + ${D.priorVariance}u];
  let rate = e / b;
  let noise = pooledRate / b;
  let rawVariance = priorVariance + noise;
  let variance = select(rawVariance, noise, rawVariance < 0.0);
  let standardized = (rate - pooledRate) / sqrt(variance);
  ${O?`let clampedVariance = summary[summaryOffset + ${D.clampedPriorVariance}u];
  let clampedDenominator = clampedVariance + noise;
  let weight = select(0.0, clampedVariance / clampedDenominator, clampedDenominator > 0.0);`:`let weight = priorVariance / rawVariance;`}
  let smoothed = weight * rate + (1.0 - weight) * pooledRate;
  ${F.join(`
  `)}`})),N}};export{b as t};