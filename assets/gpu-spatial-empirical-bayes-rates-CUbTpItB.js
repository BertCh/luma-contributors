import{n as e,v as t}from"./construction-snapshot-DoJVhTks.js";import{o as n}from"./weights-construction-snapshot-BSTQgOz3.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,j as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as s,t as c}from"./float32-values-tgmhwQkW.js";import{t as l}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as d}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{t as f}from"./spatial-autocorrelation-kernels-Ugacgch5.js";import{r as p}from"./spatial-weights-PUAK1p6Y.js";import{a as m,c as h,i as g,t as _}from"./gpu-chunked-spatial-weights-CffV9fvY.js";var v=`GPUSpatialEmpiricalBayesRates`,y=class{id;props;constructor(r){let i=e(r,[`id`,`events`,`populations`,`weights`,`mask`,`output`]),c=Object.freeze({...i,weights:n(i.weights),output:e(i.output,[`spatialRates`,`smoothedRates`,`priorMeans`,`priorVariances`])}),l=c.id??`spatial-empirical-bayes-rates`;this.id=l,this.props=c;let d=s(c.events,`${l} events`);if(d<1)throw Error(`${l} events must hold at least one row`);if(s(c.populations,`${l} populations`)!==d)throw Error(`${l} populations length must equal the events length`);if(h(l,c.weights)!==d)throw Error(`${l} weights row count must equal the events length`);if(c.mask&&(t(c.mask,`${l} mask`),c.mask.length!==d))throw Error(`${l} mask length must equal the events length`);u(l,c.output);let f=this._getOutputs();for(let[e,t]of f)if(a(t,[`float32`],`${l} output.${e}`),t.length!==d)throw Error(`${l} output.${e} length must equal the events length`);if(f.length===0)throw Error(`${l} requests no output`);o(l,f.map(([,e])=>e),[c.events,c.populations,c.mask,...m(c.weights)])}getCommandNodes(e){let{id:t,props:n}=this;l(e,t,n,{"row conversions":n.events.length*4});let{weights:a,mask:o}=n,s=this._getOutputs();i(t,e,[n.events,n.populations,o,...m(a),...s.map(([,e])=>e)]);let u=c(e,`${t}-events`,n.events),h=c(e,`${t}-populations`,n.populations),y=u.view,b=h.view,x=y.length,S=o?[{name:`mask`,view:o,type:`u32`,access:`read`}]:[],C=e=>`(${o?`mask[maskOffset + ${e}] != 0u && `:``}isFiniteFloat(events[eventsOffset + ${e}]) && events[eventsOffset + ${e}] >= 0.0 && isFiniteFloat(populations[populationsOffset + ${e}]) && populations[populationsOffset + ${e}] > 0.0)`,w=s.map(([e,t])=>({name:e,view:t,type:`f32`,access:`read_write`})),T={spatialRates:`spatialRate`,smoothedRates:`smoothed`,priorMeans:`priorMean`,priorVariances:`priorVariance`},E=(e,t)=>e.map(({name:e})=>`${e}[${e}Offset + index] = ${t(e)};`).join(`
  `),D=3-S.length,O=[];for(let e=0;e<w.length;e+=D)O.push(w.slice(e,e+D));O.length===0&&O.push([]);let k=_(a).flatMap(n=>{let r=e=>p(C(`neighbor`),e,`index`,`WEIGHTS_ROW_START`);return O.map((i,a)=>d(e,{rowBase:n.rowStart,id:`${O.length>1?`${t}-smooth-${a}`:`${t}-smooth`}${n.idSuffix}`,operation:v,variant:`smooth`,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.weights.weights,type:`f32`,access:`read`},{name:`events`,view:y,type:`f32`,access:`read`},{name:`populations`,view:b,type:`f32`,access:`read`},...S,...i],invocationCount:n.rowCount,declarations:`const ROWS: u32 = ${x}u;
${f}`,body:`let nan = getQuietNaN(index);
  if (!${C(`index`)}) {
    ${E(i,()=>`nan`)}
    return;
  }
  var eventSum = events[eventsOffset + index];
  var populationSum = populations[populationsOffset + index];
  var count = 1u;
  ${r(`eventSum += events[eventsOffset + neighbor];
      populationSum += populations[populationsOffset + neighbor];
      count++;`)}
  let priorMean = eventSum / populationSum;
  let ownDeviation = events[eventsOffset + index] / populations[populationsOffset + index] - priorMean;
  var deviationSum = populations[populationsOffset + index] * ownDeviation * ownDeviation;
  ${r(`let b = populations[populationsOffset + neighbor];
      let deviation = events[eventsOffset + neighbor] / b - priorMean;
      deviationSum += b * deviation * deviation;`)}
  let spatialRate = priorMean;
  let priorVariance = max(deviationSum / populationSum - priorMean / (divideBySpatialCount(populationSum, count)), 0.0);
  let ownPopulation = populations[populationsOffset + index];
  let ownRate = events[eventsOffset + index] / ownPopulation;
  let denominator = priorVariance + priorMean / ownPopulation;
  let weight = select(0.0, priorVariance / denominator, denominator > 0.0);
  let smoothed = weight * ownRate + (1.0 - weight) * priorMean;
  ${E(i,e=>T[e])}`}))}),A=g(a).map((n,i)=>r(e,{id:`${t}-incomplete-${i}`,operation:v,variant:`incomplete-input`,bindings:[{name:`loss`,view:n,type:`u32`,access:`read`},...w],invocationCount:x,declarations:f,body:`if (loss[lossOffset] != 0u) {
  ${E(w,()=>`getQuietNaN(index)`)}
}`}));return[...u.nodes,...h.nodes,...k,...A]}_getOutputs(){let{output:e}=this.props;return[[`spatialRates`,e.spatialRates],[`smoothedRates`,e.smoothedRates],[`priorMeans`,e.priorMeans],[`priorVariances`,e.priorVariances]].filter(e=>e[1]!==void 0)}};export{y as t};