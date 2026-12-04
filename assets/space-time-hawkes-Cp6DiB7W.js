import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,h as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./space-time-construction-BJSuwavF.js";import{o,s,u as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as l,p as u}from"./wgsl-common-BKrfDSni.js";import{c as d,i as f,s as p,t as m}from"./regression-row-tiles-DVPh92kO.js";import{t as h}from"./gpu-sort-DJW-ayr2.js";import{b as g,s as _}from"./spatial-context-DmS4L1rK.js";import{C as v,D as y,O as b,_ as x,f as S,j as C,v as w,w as T}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as E,n as ee}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as te}from"./scaled-quotient-wgsl-UDyhQag6.js";import{i as D}from"./space-time-bands-Ceg6uaWs.js";import{n as O}from"./define-run-CmSjKmXo.js";import{i as k,o as A}from"./events-DmGgYvpl.js";import{n as j,t as M}from"./panel-BovyVgLI.js";import{pi as N}from"./entry-preview-BpX85BBF.js";var P=[`id`,`positions`,`times`,`parameters`,`spatialContext`,`temporalContext`,`maximumIterations`,`maximumParents`,`output`],F=[`estimates`,`logLikelihood`,`fittedLogLikelihood`,`backgroundProbability`,`status`],I=[`converged`,`iterationLimitReached`,`iterationCount`,`candidateOverflow`,`invalidCount`,`approximation`];function L(e){let n=i(e,P),r=i(n.output,F),o=r.status;return Object.freeze({...n,...`rowCount`in e?{rowCount:e.rowCount}:{},spatialContext:n.spatialContext&&t(n.spatialContext),temporalContext:n.temporalContext&&a(n.temporalContext),output:Object.freeze({...r,status:o&&i(o,I)})})}var R=[...I,`maximumIterations`];function z(e){let t=i(e,P),n=i(t.output,F),r=n.status&&i(n.status,R),a=L({...t,...`rowCount`in e?{rowCount:e.rowCount}:{},output:{...n,status:r}});return Object.freeze({...a,output:Object.freeze({...a.output,status:r&&Object.freeze({...a.output.status,maximumIterations:r.maximumIterations})})})}var B=1e-6,ne=2**-16,V=`
fn hawkesWindowIntegrals(rate: f32, remaining: f32) -> vec3f {
  let exponent = rate * remaining;
  if (exponent < 0.5) {
    var integrals = vec3f(0.0);
    var coefficient = 1.0;
    for (var term=0u; term<12u; term++) {
      integrals += coefficient / vec3f(f32(term+1u), f32(term+2u), f32(term+3u));
      coefficient *= -exponent / f32(term+1u);
    }
    return vec3f(remaining, remaining*remaining, remaining*remaining*remaining)*integrals;
  }
  let exponential = exp(-exponent);
  let zeroth = (1.0-exponential)/rate;
  let first = (zeroth-remaining*exponential)/rate;
  return vec3f(zeroth, first, (2.0*first-remaining*remaining*exponential)/rate);
}
`;function re(e,t){let{id:n,state:r,events:i,params:a,profile:o,partial:c,stateConstants:l,rowCount:p}=t,m=[{name:`state`,view:r,type:`f32`,access:`read`},{name:`events`,view:i,type:`f32`,access:`read`},{name:`params`,view:a,type:`f32`,access:`read`},{name:`profile`,view:o,type:`f32`,access:`read`}],h=`${B}`,g=[s(e,{id:`${n}-profile-initialize`,operation:`GPUSpaceTimeHawkes`,variant:`profile-initialize`,invocationCount:1,bindings:[m[0],m[2],{...m[3],access:`read_write`}],declarations:l,body:`let runs = state[stateOffset + S_DONE] == 0.0;
  profile[profileOffset + 9u] = select(0.0, 1.0, runs);
  if (!runs) { return; }
  let duration = params[paramsOffset + 1u];
  let triggered = state[stateOffset + S_SUMS + 1u];
  let lag = state[stateOffset + S_SUMS + 2u];
  let rate = state[stateOffset + S_DECAY_RATE] * duration;
  let branching = state[stateOffset + S_BRANCHING_RATIO];
  // S*T/L bounds the root: the window-weighted mean lag never exceeds 1/rate. Start Newton at
  // the entering decay, which is close to the root after the first updates.
  let upper = max(${h}, triggered * duration / max(lag, 1.1754944e-38));
  profile[profileOffset] = clamp(rate, ${h}, upper);
  profile[profileOffset + 1u] = ${h};
  profile[profileOffset + 2u] = upper;
  profile[profileOffset + 3u] = rate;
  profile[profileOffset + 4u] = branching;
  profile[profileOffset + 5u] = triggered * (log(branching) + log(rate)) - rate * (lag / duration) - branching * state[stateOffset + S_SUMS + 7u];
  profile[profileOffset + 10u] = state[stateOffset + S_BACKGROUND];
  profile[profileOffset + 11u] = branching;
  profile[profileOffset + 12u] = state[stateOffset + S_DECAY_RATE];
  profile[profileOffset + 13u] = state[stateOffset + S_SPATIAL_VARIANCE];
  profile[profileOffset + 15u] = select(1.0, 0.0, triggered > 1e-6 && lag > 0.0 && state[stateOffset + S_SUMS + 3u] > 0.0);`})];for(let t=0;t<8;t++)g.push(...d(e,{id:`${n}-profile-${t}`,operation:`GPUSpaceTimeHawkes`,variant:`profile-window`,rowCount:p,layout:f(p),sumCount:3,bindings:m.slice(1),partial:c,output:o,outputSlot:6,declarations:`${l}\n${u}\n${V}
fn accumulateRow(row:u32, terms:ptr<function,array<f32,TERM_COUNT>>) {
  if (profile[profileOffset + 9u] == 0.0 || profile[profileOffset + 15u] != 0.0) { return; }
  let time = events[eventsOffset + 4u*row + 2u];
  if (!isFiniteValue(time)) { return; }
  let remaining = (params[paramsOffset + 1u] - time) / params[paramsOffset + 1u];
  let integrals = hawkesWindowIntegrals(profile[profileOffset], remaining);
  (*terms)[0] += integrals.x;
  (*terms)[1] += integrals.y;
  (*terms)[2] += integrals.z;
}`}),s(e,{id:`${n}-profile-${t}-refine`,operation:`GPUSpaceTimeHawkes`,variant:`profile-refine`,invocationCount:1,bindings:[m[0],m[2],{...m[3],access:`read_write`}],declarations:l,body:`if (profile[profileOffset + 9u] == 0.0 || profile[profileOffset + 15u] != 0.0) { return; }
  let rate = profile[profileOffset];
  let zeroth = profile[profileOffset + 6u];
  let first = profile[profileOffset + 7u];
  let second = profile[profileOffset + 8u];
  if (!(zeroth > 0.0)) { return; }
  let triggered = state[stateOffset + S_SUMS + 1u];
  let lag = state[stateOffset + S_SUMS + 2u] / params[paramsOffset + 1u];
  let branching = max(triggered / (rate * zeroth), 1e-30);
  // The last evaluated iterate is the fit: the profile score decreases strictly, so the
  // bracketed root is the maximizer, and Q is flat to below float32 rounding near it.
  profile[profileOffset + 3u] = rate;
  profile[profileOffset + 4u] = branching;
  profile[profileOffset + 5u] = triggered * (log(branching) + log(rate)) - rate * lag - branching * rate * zeroth;
  var score = triggered * (first/zeroth) - lag;
  var curvature = -triggered * max(0.0, second/zeroth - (first/zeroth)*(first/zeroth));
  if (branching <= 1e-30) {
    score = triggered/rate - lag - branching * (zeroth-rate*first);
    curvature = -triggered/(rate*rate) + branching*(2.0*first-rate*second);
  }
  if ((rate == ${h} && score <= 0.0) || abs(score) <= 1e-7 * lag) {
    profile[profileOffset + 15u] = 1.0;
    return;
  }
  var lower = profile[profileOffset + 1u];
  var upper = profile[profileOffset + 2u];
  if (score > 0.0) { lower = rate; } else { upper = rate; }
  let candidate = rate - score/curvature;
  var next = (lower+upper)*0.5;
  // A Newton step below an untested zero-decay boundary evaluates the boundary itself: a
  // profile that decreases from beta=0 is then recognized in one refinement, not by bisection.
  if (candidate > lower && candidate < upper) { next = candidate; }
  else if (score < 0.0 && lower == ${h} && rate != ${h}) { next = lower; }
  profile[profileOffset] = next;
  profile[profileOffset + 1u] = lower;
  profile[profileOffset + 2u] = upper;`}));return g}function H(e){return e??100}function U(e,t=new Float32Array(9)){let n=`getGPUSpaceTimeHawkesParameterValues`;if(t.length<9)throw Error(`${n} target must hold 9 elements`);let r=e.tolerance??1e-4,i=[[`windowArea`,e.windowArea],[`windowDuration`,e.windowDuration],[`maximumLag`,e.maximumLag],[`maximumDistance`,e.maximumDistance],[`tolerance`,r],[`initialBackground`,e.initialBackground],[`initialBranchingRatio`,e.initialBranchingRatio],[`initialDecayRate`,e.initialDecayRate],[`initialSpatialStandardDeviation`,e.initialSpatialStandardDeviation]];for(let[e,t]of i)if(!(Math.fround(t)>0)||!Number.isFinite(Math.fround(t)))throw Error(`${n} ${e} must be positive and finite`);return t.set(i.map(([,e])=>e)),t}var W=`
fn getHawkesBackgroundCompensator(background: f32, area: f32, duration: f32) -> f32 {
  let rate = frexp(background);
  let windowArea = frexp(area);
  let windowDuration = frexp(duration);
  let product = frexp(rate.fract * windowArea.fract * windowDuration.fract);
  return ldexp(product.fract, rate.exp + windowArea.exp + windowDuration.exp + product.exp);
}
`,G=11754944e-45,K=1e-30,ie=2**-126,q={background:0,branchingRatio:1,decayRate:2,spatialVariance:3,sums:4,done:12,iterationCount:13,converged:14,iterationLimitReached:15,logLikelihood:16};function ae(e){let t=q;return`${te}
const MAXIMUM_PARENTS: u32 = ${e}u;
const INTENSITY_FLOOR: f32 = ${c(G)};
const BRANCHING_RATIO_FLOOR: f32 = ${c(K)};
struct EventStatistics {
  background: f32,
  triggered: f32,
  lag: f32,
  distanceSquared: f32,
  logIntensity: f32,
  cut: f32
}
fn evaluateEvent(row: u32) -> EventStatistics {
  var result = EventStatistics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  let time = events[eventsOffset + 4u * row + 2u];
  let position = vec2f(events[eventsOffset + 4u * row], events[eventsOffset + 4u * row + 1u]);
  let background = state[stateOffset + ${t.background}u];
  let branchingRatio = state[stateOffset + ${t.branchingRatio}u];
  let decayRate = state[stateOffset + ${t.decayRate}u];
  let variance = state[stateOffset + ${t.spatialVariance}u];
  let logBackground = log(max(background, INTENSITY_FLOOR));
  let logProductivity = log(max(branchingRatio, BRANCHING_RATIO_FLOOR)) + log(decayRate) - log(6.2831853) - log(variance);
  let maximumDistance = params[paramsOffset + 3u];
  let maximumDistanceSquared = maximumDistance * maximumDistance;
  // First sorted row whose time is within the maximum lag of this event.
  let earliest = time - params[paramsOffset + 2u];
  var low = 0u;
  var high = row;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (events[eventsOffset + 4u * middle + 2u] < earliest) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let firstCandidate = low;
  // Simultaneous events cannot trigger each other. Locate the strict upper end before
  // applying the capacity so a timestamp tie never displaces genuinely earlier parents.
  high = row;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (events[eventsOffset + 4u * middle + 2u] < time) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let parentEnd = low;
  low = firstCandidate;
  if (parentEnd - low > MAXIMUM_PARENTS) {
    low = parentEnd - MAXIMUM_PARENTS;
    result.cut = 1.0;
  }
  var maximumLog = logBackground;
  var backgroundWeight = 1.0;
  var parentSum = 0.0;
  var lagSum = 0.0;
  var distanceSum = 0.0;
  for (var parent = low; parent < parentEnd; parent++) {
    let lag = time - events[eventsOffset + 4u * parent + 2u];
    let delta = position - vec2f(events[eventsOffset + 4u * parent], events[eventsOffset + 4u * parent + 1u]);
    let distanceSquared = dot(delta, delta);
    if (!(lag > 0.0) || distanceSquared > maximumDistanceSquared) {
      continue;
    }
    let term = logProductivity - decayRate * lag - getScaledQuotient(distanceSquared, variance, 1.0, -1);
    if (term > maximumLog) {
      let scale = exp(maximumLog - term);
      backgroundWeight = backgroundWeight * scale;
      parentSum = parentSum * scale + 1.0;
      lagSum = lagSum * scale + lag;
      distanceSum = distanceSum * scale + distanceSquared;
      maximumLog = term;
    } else {
      let weight = exp(term - maximumLog);
      parentSum += weight;
      lagSum += weight * lag;
      distanceSum += weight * distanceSquared;
    }
  }
  let sum = backgroundWeight + parentSum;
  result.background = backgroundWeight / sum;
  result.triggered = parentSum / sum;
  result.lag = lagSum / sum;
  result.distanceSquared = distanceSum / sum;
  result.logIntensity = maximumLog + log(sum);
  return result;
}`}var J=`GPUSpaceTimeHawkes`,oe=4294967295,se=1e3,ce=4096,le=class{id;props;spatialContext;temporalContext;maximumIterations;maximumParents;estimatedCommandNodeCount;constructor(t){t=z(t),this.id=t.id??`space-time-hawkes`,this.props=t;let{id:n}=this;this.spatialContext=g(n,t.spatialContext,{..._,measure:`area`}),this.temporalContext=D(n,t.temporalContext),this.maximumIterations=H(t.maximumIterations),this.maximumParents=t.maximumParents??256,x(n,`maximumIterations`,this.maximumIterations,1,se),x(n,`maximumParents`,this.maximumParents,1,ce),C(t.positions,[`float32x2`],`${n} positions`),C(t.times,[`float32`],`${n} times`),C(t.parameters,[`float32`],`${n} parameters`),e(n,t.positions.length>=2,`needs at least two events`),b(n,`positions length`,t.positions.length,m),e(n,t.times.length===t.positions.length,`times length must equal positions length`),e(n,t.parameters.length>=9,`parameters must hold 9 float32 values`);let{output:r}=t;C(r.estimates,[`float32`],`${n} output.estimates`),e(n,r.estimates.length>=4,`output.estimates must hold 4 rows`),r.logLikelihood&&(C(r.logLikelihood,[`float32`],`${n} output.logLikelihood`),e(n,r.logLikelihood.length===1,`output.logLikelihood must contain exactly one row`)),r.fittedLogLikelihood&&(C(r.fittedLogLikelihood,[`float32`],`${n} output.fittedLogLikelihood`),e(n,r.fittedLogLikelihood.length===1,`output.fittedLogLikelihood must contain exactly one row`)),r.backgroundProbability&&(C(r.backgroundProbability,[`float32`],`${n} output.backgroundProbability`),e(n,r.backgroundProbability.length>=t.positions.length,`output.backgroundProbability must hold one row per event`));for(let[t,i]of Object.entries(r.status??{}))i&&(C(i,[`uint32`],`${n} output.status.${t}`),e(n,i.length===1,`output.status.${t} must contain exactly one row`));let i=this.getOutputViews();E(n,[{estimates:r.estimates,logLikelihood:r.logLikelihood,fittedLogLikelihood:r.fittedLogLikelihood},{backgroundProbability:r.backgroundProbability},{...r.status}]),T(n,i,[t.positions,t.times,t.parameters]),this.estimatedCommandNodeCount=70+32*this.maximumIterations+(r.fittedLogLikelihood?2:0)+ +!!r.status?.maximumIterations,w(n,this.estimatedCommandNodeCount)}getOutputViews(){let{output:e}=this.props;return[e.estimates,e.logLikelihood,e.fittedLogLikelihood,e.backgroundProbability,...Object.values(e.status??{})].filter(e=>e!==void 0)}getCommandNodes(e){let{id:t,props:i,maximumIterations:a,maximumParents:m}=this,{output:g}=i,_=i.positions.length;y(t,e,[i.positions,i.times,i.parameters,...this.getOutputViews()]),b(t,`positions length`,_,S(e.device,16));let x=f(_);v(e.device,t,`state`,68,`use a device with storage bindings`);for(let[n,a]of Object.entries({positions:i.positions,times:i.times,parameters:i.parameters,"output.estimates":g.estimates,"output.logLikelihood":g.logLikelihood,"output.backgroundProbability":g.backgroundProbability,...Object.fromEntries(Object.entries(g.status??{}).map(([e,t])=>[`output.status.${e}`,t]))}))a&&v(e.device,t,n,r(a).size,`reduce the view binding range`);ee(e,t,i);for(let[n,r]of[[`event table`,_*16],[`sort rows`,_*4],[`sort histograms`,16*Math.ceil(_/256)*4],[`event partials`,x.tileCount*8*4],[`iteration dispatch`,24]])v(e.device,t,n,r,`reduce positions length`);let C=q,w=n(e,`${t}-state`,`float32`,17),T=[],E=n(e,`${t}-keys`,`uint32`,_),D=n(e,`${t}-row-ids`,`uint32`,_);T.push(s(e,{id:`${t}-row-keys`,operation:J,variant:`row-keys`,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`times`,view:i.times,type:`f32`,access:`read`},{name:`params`,view:i.parameters,type:`f32`,access:`read`},{name:`keys`,view:E,type:`u32`,access:`read_write`},{name:`rowIds`,view:D,type:`u32`,access:`read_write`}],invocationCount:_,declarations:`${u}\n${l}`,body:`let position = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let time = times[timesOffset + index];
  let included = isFiniteValue(position.x) && isFiniteValue(position.y) &&
    isFiniteValue(time) && time >= 0.0 && time <= params[paramsOffset + 1u];
  keys[keysOffset + index] = select(${oe}u, getOrderedKey(time), included);
  rowIds[rowIdsOffset + index] = index;`}));let O=n(e,`${t}-sorted-keys`,`uint32`,_),k=n(e,`${t}-time-order`,`uint32`,_);T.push(...new h({id:`${t}-time-sort`,keys:E,values:D,outputKeys:O,outputValues:k,keyBits:32}).getCommandNodes(e));let A=n(e,`${t}-events`,`float32`,4*_);T.push(s(e,{id:`${t}-sorted-events`,operation:J,variant:`sorted-events`,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`times`,view:i.times,type:`f32`,access:`read`},{name:`timeOrder`,view:k,type:`u32`,access:`read`},{name:`sortedKeys`,view:O,type:`u32`,access:`read`},{name:`events`,view:A,type:`f32`,access:`read_write`}],invocationCount:_,declarations:`fn getNaNBits() -> f32 { var bits = 0x7fc00000u; return bitcast<f32>(bits); }`,body:`let row = timeOrder[timeOrderOffset + index];
  let kept = sortedKeys[sortedKeysOffset + index] != ${oe}u;
  let nan = getNaNBits();
  events[eventsOffset + 4u * index] = select(nan, positions[positionsOffset + 2u * row], kept);
  events[eventsOffset + 4u * index + 1u] = select(nan, positions[positionsOffset + 2u * row + 1u], kept);
  events[eventsOffset + 4u * index + 2u] = select(nan, times[timesOffset + row], kept);
  events[eventsOffset + 4u * index + 3u] = 0.0;`}));let j=n(e,`${t}-partials`,`float32`,x.tileCount*8),[M,N]=p(x,8),P=o(e,{id:`${t}-iteration-dispatch`,operation:J,shapes:[M,N]}),F=Object.entries(C).map(([e,t])=>`const S_${e.replace(/[A-Z]/g,e=>`_${e}`).toUpperCase()}: u32 = ${t}u;`).join(`
`);T.push(s(e,{id:`${t}-initialize`,operation:J,variant:`initialize`,invocationCount:1,bindings:[{name:`params`,view:i.parameters,type:`f32`,access:`read`},{name:`state`,view:w,type:`f32`,access:`read_write`},P.binding],declarations:`${F}\n${u}\n${Y()}
const MINIMUM_SPATIAL_VARIANCE: f32 = ${c(ie)};`,body:`let area = params[paramsOffset];
  let duration = params[paramsOffset + 1u];
  let lag = params[paramsOffset + 2u];
  let distance = params[paramsOffset + 3u];
  let tolerance = params[paramsOffset + 4u];
  let background = params[paramsOffset + 5u];
  let branchingRatio = params[paramsOffset + 6u];
  let decayRate = params[paramsOffset + 7u];
  let deviation = params[paramsOffset + 8u];
  let variance = deviation * deviation;
  let valid = area > 0.0 && duration > 0.0 && lag > 0.0 && distance > 0.0 && tolerance > 0.0 &&
    background > 0.0 && branchingRatio > 0.0 && decayRate > 0.0 && deviation > 0.0 &&
    isFiniteValue(area) && isFiniteValue(duration) && isFiniteValue(lag) && isFiniteValue(distance) &&
    isFiniteValue(tolerance) && isFiniteValue(background) && isFiniteValue(branchingRatio) && isFiniteValue(decayRate) && isFiniteValue(deviation) &&
    isFiniteValue(variance) && variance >= MINIMUM_SPATIAL_VARIANCE;
  let nan = getNaN();
  state[stateOffset + S_BACKGROUND] = select(nan, background, valid);
  state[stateOffset + S_BRANCHING_RATIO] = select(nan, branchingRatio, valid);
  state[stateOffset + S_DECAY_RATE] = select(nan, decayRate, valid);
  state[stateOffset + S_SPATIAL_VARIANCE] = select(nan, variance, valid);
  state[stateOffset + S_DONE] = select(1.0, 0.0, valid);
  state[stateOffset + S_ITERATION_COUNT] = 0.0;
  state[stateOffset + S_CONVERGED] = 0.0;
  state[stateOffset + S_ITERATION_LIMIT_REACHED] = 0.0;
  state[stateOffset + S_LOG_LIKELIHOOD] = nan;
  // Reused compiled graphs must not publish statistics from a previous valid fit.
  ${Array.from({length:8},(e,t)=>`state[stateOffset + S_SUMS + ${t}u] = 0.0;`).join(`
  `)}
  ${P.disarmWGSL}
  if (valid) {
    ${P.armWGSL}
  }`}));let I=ae(m),L=[{name:`events`,view:A,type:`f32`,access:`read`},{name:`state`,view:w,type:`f32`,access:`read`},{name:`params`,view:i.parameters,type:`f32`,access:`read`}],R=C.sums,z=n(e,`${t}-decay-profile`,`float32`,16),B=n(e,`${t}-checked-likelihood`,`float32`,3);for(let n=0;n<a;n++)T.push(...d(e,{id:`${t}-iteration-${n}-sums`,operation:J,variant:`event-sums`,rowCount:_,layout:x,sumCount:8,bindings:L,declarations:`${F}\n${u}\n${I}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let time = events[eventsOffset + 4u * row + 2u];
  if (!isFiniteValue(time)) {
    return;
  }
  let statistics = evaluateEvent(row);
  let decayRate = state[stateOffset + S_DECAY_RATE];
  let exponent = decayRate * (params[paramsOffset + 1u] - time);
  // 1 - exp(-x), by its series for small x where the difference would cancel.
  let windowMass = select(1.0 - exp(-exponent), exponent - 0.5 * exponent * exponent, exponent < 1e-3);
  (*terms)[0] += statistics.background;
  (*terms)[1] += statistics.triggered;
  (*terms)[2] += statistics.lag;
  (*terms)[3] += statistics.distanceSquared;
  (*terms)[4] += statistics.logIntensity;
  (*terms)[5] += statistics.cut;
  (*terms)[6] += 1.0;
  (*terms)[7] += windowMass;
}`,partial:j,output:w,outputSlot:R,tileGate:P.getGate(0),mergeGate:P.getGate(1)})),T.push(...re(e,{id:`${t}-iteration-${n}`,rowCount:_,stateConstants:F,state:w,events:A,params:i.parameters,profile:z,partial:j})),T.push(s(e,{id:`${t}-iteration-${n}-update`,operation:J,variant:`update`,invocationCount:1,bindings:[{name:`params`,view:i.parameters,type:`f32`,access:`read`},{name:`state`,view:w,type:`f32`,access:`read_write`},{name:`profile`,view:z,type:`f32`,access:`read_write`},P.binding],declarations:`${F}\n${Y()}
const INTENSITY_FLOOR: f32 = ${c(G)};
const BRANCHING_RATIO_FLOOR: f32 = ${c(K)};
const MAXIMUM_ITERATIONS: f32 = ${a}.0;
${te}
${W}
fn sumAt(index: u32) -> f32 { return state[stateOffset + S_SUMS + index]; }
fn relativeChange(next: f32, previous: f32) -> f32 {
  return getScaledQuotient(abs(next - previous), max(abs(previous), INTENSITY_FLOOR), 1.0, 0);
}`,body:`if (state[stateOffset + S_DONE] != 0.0) {
    return;
  }
  let iterations = state[stateOffset + S_ITERATION_COUNT] + 1.0;
  state[stateOffset + S_ITERATION_COUNT] = iterations;
  let area = params[paramsOffset];
  let duration = params[paramsOffset + 1u];
  let tolerance = params[paramsOffset + 4u];
  let background = state[stateOffset + S_BACKGROUND];
  let branchingRatio = state[stateOffset + S_BRANCHING_RATIO];
  let decayRate = state[stateOffset + S_DECAY_RATE];
  let variance = state[stateOffset + S_SPATIAL_VARIANCE];
  let backgroundSum = sumAt(0u);
  let triggeredSum = sumAt(1u);
  let lagSum = sumAt(2u);
  let distanceSum = sumAt(3u);
  let eventCount = sumAt(6u);
  let windowMass = sumAt(7u);
  state[stateOffset + S_LOG_LIKELIHOOD] = sumAt(4u) - (getHawkesBackgroundCompensator(background, area, duration) + branchingRatio * windowMass);
  if (!(eventCount > 0.0) || !(windowMass > 0.0)) {
    let nan = getNaN();
    state[stateOffset + S_BACKGROUND] = nan;
    state[stateOffset + S_BRANCHING_RATIO] = nan;
    state[stateOffset + S_DECAY_RATE] = nan;
    state[stateOffset + S_SPATIAL_VARIANCE] = nan;
    state[stateOffset + S_DONE] = 1.0;
    ${P.disarmWGSL}
    return;
  }
  let nextBackground = getScaledQuotient(backgroundSum, area, duration, 0);
  var nextBranchingRatio = max(getScaledQuotient(triggeredSum, windowMass, 1.0, 0), BRANCHING_RATIO_FLOOR);
  var nextDecayRate = decayRate;
  var nextVariance = variance;
  if (triggeredSum > 1e-6 && lagSum > 0.0 && distanceSum > 0.0) {
    nextDecayRate = getScaledQuotient(profile[profileOffset + 3u], duration, 1.0, 0);
    nextBranchingRatio = profile[profileOffset + 4u];
    nextVariance = getScaledQuotient(distanceSum, triggeredSum, 1.0, -1);
  }
  let change = max(
    max(relativeChange(nextBackground, background), relativeChange(nextBranchingRatio, branchingRatio)),
    max(relativeChange(nextDecayRate, decayRate), relativeChange(nextVariance, variance))
  );
  profile[profileOffset + 14u] = change;
  state[stateOffset + S_BACKGROUND] = nextBackground;
  state[stateOffset + S_BRANCHING_RATIO] = nextBranchingRatio;
  state[stateOffset + S_DECAY_RATE] = nextDecayRate;
  state[stateOffset + S_SPATIAL_VARIANCE] = nextVariance;
  let converged = change <= tolerance;
  if (converged || iterations >= MAXIMUM_ITERATIONS) {
    state[stateOffset + S_DONE] = 1.0;
    state[stateOffset + S_CONVERGED] = select(0.0, 1.0, converged);
    state[stateOffset + S_ITERATION_LIMIT_REACHED] = select(1.0, 0.0, converged);
    ${P.disarmWGSL}
  }`})),T.push(...d(e,{id:`${t}-iteration-${n}-check`,operation:J,variant:`check-likelihood`,rowCount:_,layout:x,sumCount:3,bindings:[...L,{name:`profile`,view:z,type:`f32`,access:`read`}],partial:j,output:B,declarations:`${F}\n${u}\n${I}
fn accumulateRow(row:u32, terms:ptr<function,array<f32,TERM_COUNT>>) {
  if (profile[profileOffset + 9u] == 0.0) { return; }
  let time = events[eventsOffset + 4u*row + 2u];
  if (!isFiniteValue(time)) { return; }
  let statistics = evaluateEvent(row);
  let exponent = state[stateOffset + S_DECAY_RATE] * (params[paramsOffset + 1u]-time);
  (*terms)[0] += statistics.logIntensity;
  (*terms)[1] += select(1.0-exp(-exponent), exponent-0.5*exponent*exponent, exponent < 1e-3);
  (*terms)[2] += abs(statistics.logIntensity);
}`}),s(e,{id:`${t}-iteration-${n}-safeguard`,operation:J,variant:`safeguard`,invocationCount:1,bindings:[{name:`params`,view:i.parameters,type:`f32`,access:`read`},{name:`state`,view:w,type:`f32`,access:`read_write`},{name:`profile`,view:z,type:`f32`,access:`read`},{name:`checked`,view:B,type:`f32`,access:`read`},P.binding],declarations:`${F}\n${W}\n${u}`,body:`if (profile[profileOffset + 9u] == 0.0) { return; }
  let compensator = getHawkesBackgroundCompensator(state[stateOffset + S_BACKGROUND], params[paramsOffset], params[paramsOffset + 1u]) + state[stateOffset + S_BRANCHING_RATIO]*checked[checkedOffset + 1u];
  let candidate = checked[checkedOffset] - compensator;
  let entering = state[stateOffset + S_LOG_LIKELIHOOD];
  // A decrease within the float32 rounding of the two sums is not evidence against the
  // update; rejecting it would repeat the same step until the budget ran out.
  let slack = ${c(ne)} * (checked[checkedOffset + 2u] + abs(compensator) + abs(entering));
  if (isFiniteValue(candidate) && candidate < entering - slack) {
    state[stateOffset + S_BACKGROUND] = profile[profileOffset + 10u];
    state[stateOffset + S_BRANCHING_RATIO] = profile[profileOffset + 11u];
    state[stateOffset + S_DECAY_RATE] = profile[profileOffset + 12u];
    state[stateOffset + S_SPATIAL_VARIANCE] = profile[profileOffset + 13u];
    let converged = profile[profileOffset + 14u] <= params[paramsOffset + 4u];
    let atLimit = state[stateOffset + S_ITERATION_COUNT] >= ${a}.0;
    state[stateOffset + S_CONVERGED] = select(0.0,1.0,converged);
    state[stateOffset + S_ITERATION_LIMIT_REACHED] = select(0.0,1.0,atLimit && !converged);
    state[stateOffset + S_DONE] = select(0.0,1.0,converged || atLimit);
    if (converged || atLimit) { ${P.disarmWGSL} } else { ${P.armWGSL} }
  }`}));let V;g.fittedLogLikelihood?(V=n(e,`${t}-fitted-sums`,`float32`,2),T.push(...d(e,{id:`${t}-fitted-sums`,operation:J,variant:`fitted-sums`,rowCount:_,layout:x,sumCount:2,partial:j,output:V,bindings:[...L,...g.backgroundProbability?[{name:`timeOrder`,view:k,type:`u32`,access:`read`},{name:`backgroundProbability`,view:g.backgroundProbability,type:`f32`,access:`read_write`}]:[]],declarations:`${F}\n${u}\n${Y()}\n${I}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let time = events[eventsOffset + 4u * row + 2u];
  let hasEstimates = isFiniteValue(state[stateOffset + S_BACKGROUND]) &&
    isFiniteValue(state[stateOffset + S_BRANCHING_RATIO]) &&
    isFiniteValue(state[stateOffset + S_DECAY_RATE]) &&
    isFiniteValue(state[stateOffset + S_SPATIAL_VARIANCE]);
  var probability = getNaN();
  if (hasEstimates && isFiniteValue(time)) {
    let statistics = evaluateEvent(row);
    probability = statistics.background;
    let exponent = state[stateOffset + S_DECAY_RATE] * (params[paramsOffset + 1u] - time);
    let windowMass = select(1.0 - exp(-exponent), exponent - 0.5 * exponent * exponent, exponent < 1e-3);
    (*terms)[0] += statistics.logIntensity;
    (*terms)[1] += windowMass;
  }
  ${g.backgroundProbability?`backgroundProbability[backgroundProbabilityOffset + timeOrder[timeOrderOffset + row]] = probability;`:``}
}`}))):g.backgroundProbability&&T.push(s(e,{id:`${t}-responsibilities`,operation:J,variant:`responsibilities`,bindings:[{name:`events`,view:A,type:`f32`,access:`read`},{name:`state`,view:w,type:`f32`,access:`read`},{name:`params`,view:i.parameters,type:`f32`,access:`read`},{name:`timeOrder`,view:k,type:`u32`,access:`read`},{name:`backgroundProbability`,view:g.backgroundProbability,type:`f32`,access:`read_write`}],invocationCount:_,declarations:`${F}\n${u}\n${Y()}\n${I}`,body:`var probability = getNaN();
  // A parentless event returns backgroundWeight / sum = 1 even for NaN estimates.
  // Check the stored bit patterns before evaluating; NaN arithmetic cannot mark invalid fits.
  let hasEstimates = isFiniteValue(state[stateOffset + S_BACKGROUND]) &&
    isFiniteValue(state[stateOffset + S_BRANCHING_RATIO]) &&
    isFiniteValue(state[stateOffset + S_DECAY_RATE]) &&
    isFiniteValue(state[stateOffset + S_SPATIAL_VARIANCE]);
  if (hasEstimates && isFiniteValue(events[eventsOffset + 4u * index + 2u])) {
    probability = evaluateEvent(index).background;
  }
  backgroundProbability[backgroundProbabilityOffset + timeOrder[timeOrderOffset + index]] = probability;`})),T.push(s(e,{id:`${t}-publish-estimates`,operation:J,variant:`publish-estimates`,invocationCount:1,bindings:[{name:`state`,view:w,type:`f32`,access:`read`},{name:`estimates`,view:g.estimates,type:`f32`,access:`read_write`},...g.logLikelihood?[{name:`logLikelihood`,view:g.logLikelihood,type:`f32`,access:`read_write`}]:[],...g.fittedLogLikelihood&&V?[{name:`fittedSums`,view:V,type:`f32`,access:`read`},{name:`params`,view:i.parameters,type:`f32`,access:`read`},{name:`fittedLogLikelihood`,view:g.fittedLogLikelihood,type:`f32`,access:`read_write`}]:[]],declarations:`${F}\n${u}\n${Y()}\n${W}`,body:`estimates[estimatesOffset] = state[stateOffset + S_BACKGROUND];
  estimates[estimatesOffset + 1u] = state[stateOffset + S_BRANCHING_RATIO];
  estimates[estimatesOffset + 2u] = state[stateOffset + S_DECAY_RATE];
  estimates[estimatesOffset + 3u] = sqrt(state[stateOffset + S_SPATIAL_VARIANCE]);
  ${g.logLikelihood?`logLikelihood[logLikelihoodOffset] = state[stateOffset + S_LOG_LIKELIHOOD];`:``}
  ${g.fittedLogLikelihood?`
  let valid = isFiniteValue(state[stateOffset + S_BACKGROUND]) &&
    isFiniteValue(state[stateOffset + S_BRANCHING_RATIO]) &&
    isFiniteValue(state[stateOffset + S_DECAY_RATE]) &&
    isFiniteValue(state[stateOffset + S_SPATIAL_VARIANCE]);
  fittedLogLikelihood[fittedLogLikelihoodOffset] = select(getNaN(),
    fittedSums[fittedSumsOffset] - (getHawkesBackgroundCompensator(state[stateOffset + S_BACKGROUND], params[paramsOffset], params[paramsOffset + 1u]) +
    state[stateOffset + S_BRANCHING_RATIO] * fittedSums[fittedSumsOffset + 1u]), valid);`:``}`}));let H=g.status??{};H.maximumIterations&&T.push(s(e,{id:`${t}-publish-budget`,operation:J,variant:`publish-budget`,invocationCount:1,bindings:[{name:`budget`,view:H.maximumIterations,type:`u32`,access:`read_write`}],body:`budget[budgetOffset] = ${a}u;`}));let U=[[`converged`,H.converged],[`iterationLimitReached`,H.iterationLimitReached],[`iterationCount`,H.iterationCount],[`candidateOverflow`,H.candidateOverflow],[`invalidCount`,H.invalidCount],[`approximation`,H.approximation]].filter(([,e])=>e!==void 0);return U.length>0&&T.push(s(e,{id:`${t}-publish-status`,operation:J,variant:`publish-status`,invocationCount:1,bindings:[{name:`state`,view:w,type:`f32`,access:`read`},...U.map(([e,t])=>({name:e,view:t,type:`u32`,access:`read_write`}))],declarations:F,body:`${H.converged?`converged[convergedOffset] = u32(state[stateOffset + S_CONVERGED]);`:``}
  ${H.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = u32(state[stateOffset + S_ITERATION_LIMIT_REACHED]);`:``}
  ${H.iterationCount?`iterationCount[iterationCountOffset] = u32(state[stateOffset + S_ITERATION_COUNT]);`:``}
  ${H.candidateOverflow?`candidateOverflow[candidateOverflowOffset] = u32(state[stateOffset + S_SUMS + 5u]);`:``}
  ${H.invalidCount?`invalidCount[invalidCountOffset] = ${_}u - min(u32(max(state[stateOffset + S_SUMS + 6u], 0.0)), ${_}u);`:``}
  ${H.approximation?`approximation[approximationOffset] = 1u;`:``}`})),T}};function Y(){return`fn getNaN() -> f32 { var bits = 0x7fc00000u; return bitcast<f32>(bits); }`}var X=352,Z=4,Q=X/Z,$=[.06,.04,.94,.18],ue=.22,de=.08;function fe(e,t,n,r,i,a){let o=e.days[n]-e.days[t];if(!(o>0)||o>i)return 0;let s=(e.positions[n*2]-e.positions[t*2])**2+(e.positions[n*2+1]-e.positions[t*2+1])**2;if(s>a**2)return 0;let c=r[1],l=r[2],u=r[3];return c*l*Math.exp(-l*o)/(2*Math.PI*u*u)*Math.exp(-s/(2*u*u))}var pe=O({parameters:N,caption:`USGS M4+ earthquakes, Türkiye 2023: color is P(background) (blue triggered, red background); strip is events per 4 days with the fitted rate. One constant background, no magnitude term (not ETAS).`,createInputs:({world:e})=>{let t=k([0,ue,e.width,e.height]),n=new Float32Array(Q);for(let e of t.days)n[Math.min(87,Math.floor(e/Z))]++;return{...t,worldWidth:e.width,binCounts:n,maximumBinCount:Math.max(...n),intensityCache:{key:``,values:new Float64Array}}},build(e,t,n){let r=e.upload(`positions`,`float32x2`,t.positions),i=e.allocate(`parameters`,`float32`,9),a=e.allocate(`estimates`,`float32`,4),o=e.allocate(`background`,`float32`,t.count);return e.graph.add(new le({positions:r.view,times:e.upload(`times`,`float32`,t.days).view,parameters:i.view,maximumIterations:n.maximumIterations,maximumParents:256,output:{estimates:a.view,backgroundProbability:o.view}})),{outputs:{positions:r,background:o,estimates:a,panel:j(e,$,{width:t.worldWidth,height:1}),bins:e.upload(`bins`,`float32`,t.binCounts)},update:e=>{i.write(U({windowArea:t.windowArea,windowDuration:X,maximumLag:e.maximumLag,maximumDistance:e.maximumDistance/t.kilometersPerUnit,initialBackground:.5*t.count/(t.windowArea*X),initialBranchingRatio:.5,initialDecayRate:.5,initialSpatialStandardDeviation:20/t.kilometersPerUnit}))}}},rebuildOn:[`maximumIterations`],buildCache:5,interaction:{kind:`probe`,hint:`hover an event`,rest:[.3,.45],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=a(n.estimates),s=o?`branchingRatio ${A(o[1])} · 1/decayRate ${A(1/o[2],1)} d · σ ${A(o[3]*t.kilometersPerUnit)} km`:`…`,c=o&&o.every(Number.isFinite)?me(t,o,i.width):[],l=t.index.nearest(e.x,e.y);if(t.focus.row=l,l<0||!o||!o.every(Number.isFinite))return{glyphs:c,readout:s};let u=r.maximumDistance/t.kilometersPerUnit,d=(e,n)=>fe(t,e,n,o,r.maximumLag,u),f=`${Array.from(o).join()},${r.maximumLag},${u}`;t.intensityCache.key!==f&&(t.intensityCache.key=f,t.intensityCache.values=Float64Array.from({length:t.count},(e,n)=>{let r=o[0];for(let e=0;e<t.count;e++)r+=d(e,n);return r}));let p=t.intensityCache.values,m=e=>p[e],h=[t.positions[l*2],t.positions[l*2+1]],g=[...c,{shape:`crosshair`,at:h,size:12},{shape:`ring`,at:h,radius:2*o[3],dashed:!0}],_=0;for(let e=0;e<t.count;e++){let n=d(l,e);if(n===0)continue;let r=n/m(e);_+=r,r>=de&&g.push({shape:`arrow`,from:h,to:[t.positions[e*2],t.positions[e*2+1]]})}let v=m(l),y=-1,b=o[0]/v;for(let e=0;e<t.count;e++){let t=d(e,l)/v;t>b&&(b=t,y=e)}let x=a(n.background)?.[l],S=`no parent`;return y>=0&&(S=`parent ${(t.days[l]-t.days[y]).toFixed(1)} d earlier, ${(Math.hypot(t.positions[l*2]-t.positions[y*2],t.positions[l*2+1]-t.positions[y*2+1])*t.kilometersPerUnit).toFixed(0)} km`,g.push({shape:`line`,from:[t.positions[y*2],t.positions[y*2+1]],to:h,dashed:!0})),{focus:l,spotlight:{at:h,radius:.14},glyphs:g,readout:`P(background) ${A(x)} · ${S} · M${t.magnitudes[l].toFixed(1)} · offspring ${_.toFixed(1)} · ${s}`}}},draw:({inputs:e,outputs:t,theme:n})=>[{layer:`dots`,positions:t.positions,values:t.background,ramp:`diverging`,range:[0,1],radius:4},M(t.panel,n),{layer:`chart`,kind:`bars`,values:t.bins,range:[0,e.maximumBinCount],rectangle:$,color:[...n.categories[0],.9]}]});function me(e,t,n){let[r,i,a,o]=$,s=[];for(let c=0;c<Q;c++){let l=c*Z,u=l+Z,d=t[0]*e.windowArea*Z;for(let n of e.days){if(n>=u)continue;let e=Math.max(l,n);d+=t[1]*(Math.exp(-t[2]*(e-n))-Math.exp(-t[2]*(u-n)))}let f=(r+(c+.5)/Q*(a-r))*n,p=i+Math.min(1,d/e.maximumBinCount)*(o-i);s.push(f,p)}return[{shape:`polyline`,points:s}]}export{pe as default};