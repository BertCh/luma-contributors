import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{m as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as r}from"./wgsl-common-BKrfDSni.js";import{n as i,t as a}from"./network-optimization-bindings-BSRseo5d.js";import{d as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{n as l,r as u,t as d}from"./network-optimization-status-CyhA5_V_.js";import{C as f,_ as p,j as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as h}from"./temporal-context-xddVhAJD.js";var g=`
fn scheduleClosingTime(edge: u32) -> f32 {
  return costs[costsOffset + 4u * edge + 2u];
}

fn scheduledArrival(edge: u32, time: f32) -> f32 {
  let offset = costsOffset + 4u * edge;
  let opening = costs[offset];
  let openingArrival = costs[offset + 1u];
  let closing = costs[offset + 2u];
  let closingArrival = costs[offset + 3u];
  // The feasible boarding interval is [max(time, opening), closing]. An affine
  // arrival takes its minimum at a boundary; a decreasing one favors waiting.
  if (closingArrival < openingArrival || time >= closing) { return closingArrival; }
  if (time <= opening) { return openingArrival; }
  let openingDuration = openingArrival - opening;
  let closingDuration = closingArrival - closing;
  // Preserve exact transfers through a constant-duration window.
  if (openingDuration == closingDuration) {
    return clamp(time + openingDuration, max(time, openingArrival), closingArrival);
  }
  let fraction = clamp((time - opening) / (closing - opening), 0.0, 1.0);
  let arrivalTime = openingArrival + fraction * (closingArrival - openingArrival);
  return clamp(arrivalTime, max(time, openingArrival), closingArrival);
}

fn isScheduledCostValid(edge: u32) -> bool {
  let offset = costsOffset + 4u * edge;
  let opening = costs[offset];
  let openingArrival = costs[offset + 1u];
  let closing = costs[offset + 2u];
  let closingArrival = costs[offset + 3u];
  return isFiniteValue(opening) && isFiniteValue(openingArrival) &&
    isFiniteValue(closing) && isFiniteValue(closingArrival) &&
    opening >= 0.0 && opening <= closing && openingArrival >= opening &&
    closingArrival >= closing && (opening != closing || openingArrival == closingArrival);
}`,_=`
fn scheduleClosingTime(edge: u32) -> f32 {
  return costs[costsOffset + 2u * edge];
}

fn scheduledArrival(edge: u32, time: f32) -> f32 {
  return costs[costsOffset + 2u * edge + 1u];
}

fn isScheduledCostValid(edge: u32) -> bool {
  let departureTime = scheduleClosingTime(edge);
  let arrivalTime = scheduledArrival(edge, departureTime);
  return isFiniteValue(departureTime) && isFiniteValue(arrivalTime) &&
    departureTime >= 0.0 && arrivalTime >= departureTime;
}`;function v(e){return e===`time-windows`?g:_}var y=64;function b(e,n,r){let{output:i,schedule:a}=r;t(e,{id:n,operation:`GPUNetworkTimeRouting`,invocationCount:y,workgroupSize:y,guardIndex:!1,bindings:x(r,i.predecessorTransitions,a?`arrivals`:`elapsed`,a?i.arrivals:i.elapsedTimes??i.arrivals,i.summary)})}function x(e,t,n,r,i){return[{name:`vertices`,view:e.stateVertices,type:`u32`,access:`read`},{name:`transitions`,view:e.transitions,type:`u32`,access:`read`},{name:`costs`,view:e.costs,type:`f32`,access:`read`},{name:`endpoints`,view:e.endpoints,type:`u32`,access:`read`},{name:`departure`,view:e.departure,type:`f32`,access:`read`},{name:n,view:r,type:`f32`,access:`read_write`},{name:`predecessors`,view:t,type:`u32`,access:`read_write`},{name:`summary`,view:i,type:`u32`,access:`read_write`}]}function S(e,t,i,a,o,s,c){let l=i.stateVertices.length,u=i.transitions.length,d=i.samplesPerTransition??1,f=y,{schedule:p}=i,m=p?`arrivals`:`elapsed`,h=p?.maximumIterations??i.maximumRelaxations??l,g=e.device.limits.maxStorageBuffersPerShaderStage<8?t:`${t}-${p?`scheduled`:`elapsed`}`;return n(e,{id:g,operation:`GPUNetworkTimeRouting`,variant:p?.kind??`cooperative-elapsed`,invocationCount:f,workgroupSize:f,guardIndex:!1,bindings:x(i,a,m,o,s),declarations:`${r}
var<workgroup> labels: array<f32, ${l}>;
var<workgroup> parents: array<u32, ${l}>;
var<workgroup> invalid: atomic<u32>;
var<workgroup> changed: atomic<u32>;
var<workgroup> running: u32;
var<workgroup> valid: u32;
var<workgroup> converged: u32;
var<workgroup> iterations: u32;
${p?v(p.kind):`fn elapsedArrival(edge: u32, time: f32, origin: f32) -> f32 {
${i.costModel===`piecewise-arrival`?`
  let base = costsOffset + 2u * edge * ${d}u;
  let firstTime = costs[base] - origin;
  if (time <= firstTime) { return costs[base + 1u] - origin; }
  for (var sample = 1u; sample < ${d}u; sample++) {
    let right = base + 2u * sample;
    if (time <= costs[right] - origin) {
      let fraction = (time - (costs[right - 2u] - origin)) / (costs[right] - costs[right - 2u]);
      let leftDuration = max(0.0, costs[right - 1u] - costs[right - 2u]);
      let rightDuration = max(0.0, costs[right + 1u] - costs[right]);
      return time + max(0.0, mix(leftDuration, rightDuration, fraction));
    }
  }
  let last = base + 2u * (${d}u - 1u);
  return time + max(0.0, costs[last + 1u] - costs[last]);
`:`
  let base = costs[costsOffset + 2u * edge];
  let slope = costs[costsOffset + 2u * edge + 1u];
  let durationAtOrigin = base + slope * origin;
  return time + durationAtOrigin + slope * time;
`}
}`}`,body:`var infinityBits = 0x7f800000u; let infinity = bitcast<f32>(infinityBits);
let origin = departure[departureOffset];
let initial = endpoints[endpointsOffset];
if (index == 0u) {
  atomicStore(&invalid, select(1u, 0u, initial < ${l}u && isFiniteValue(origin) && origin >= 0.0));
  valid = 0u; converged = 0u; iterations = 0u; running = 0u;
}
for (var state = index; state < ${l}u; state += ${f}u) { labels[state] = select(infinity, ${p?`origin`:`0.0`}, state == initial); parents[state] = 0xffffffffu; }
workgroupBarrier();
for (var edge = index; edge < ${u}u; edge += ${f}u) {
  if (transitions[transitionsOffset + 2u * edge] >= ${l}u || transitions[transitionsOffset + 2u * edge + 1u] >= ${l}u) { atomicStore(&invalid, 1u); }
  ${p?`if (!isScheduledCostValid(edge)) { atomicStore(&invalid, 1u); }`:i.costModel===`piecewise-arrival`?`
  var previousDeparture = -1.0; var previousArrival = -1.0;
  for (var sample = 0u; sample < ${d}u; sample++) {
    let offset = costsOffset + 2u * (edge * ${d}u + sample);
    let sampleDeparture = costs[offset]; let sampleArrival = costs[offset + 1u];
    if (!isFiniteValue(sampleDeparture) || !isFiniteValue(sampleArrival) || sampleDeparture < 0.0 || sampleDeparture <= previousDeparture || sampleArrival < sampleDeparture || sampleArrival < previousArrival) { atomicStore(&invalid, 1u); }
    previousDeparture = sampleDeparture; previousArrival = sampleArrival;
  }`:`
  let base = costs[costsOffset + 2u * edge]; let slope = costs[costsOffset + 2u * edge + 1u];
  if (!isFiniteValue(base) || !isFiniteValue(slope) || base < 0.0 || slope < 0.0) { atomicStore(&invalid, 1u); }`}
}
workgroupBarrier();
if (index == 0u) { valid = 1u - atomicLoad(&invalid); running = valid; }
for (var round = 0u; round < ${h}u; round++) {
  if (workgroupUniformLoad(&running) == 0u) { break; }
  if (index == 0u) { atomicStore(&changed, 0u); iterations++; }
  workgroupBarrier();
  for (var edge = 0u; edge < ${u}u; edge++) {
    let source = transitions[transitionsOffset + 2u * edge];
    let targetState = transitions[transitionsOffset + 2u * edge + 1u];
    if (index == targetState % ${f}u && isFiniteValue(labels[source]) && atomicLoad(&invalid) == 0u${p?` && labels[source] <= scheduleClosingTime(edge)`:``}) {
      let candidate = ${p?`scheduledArrival(edge, labels[source])`:`elapsedArrival(edge, labels[source], origin)`};
      if (!isFiniteValue(candidate)) { atomicStore(&invalid, 1u); }
      else if (candidate < labels[targetState]) { labels[targetState] = candidate; parents[targetState] = edge; atomicStore(&changed, 1u); }
    }
    workgroupBarrier();
  }
  if (index == 0u) {
    if (atomicLoad(&invalid) != 0u) { valid = 0u; running = 0u; }
    else if (atomicLoad(&changed) == 0u) { converged = 1u; running = 0u; }
  }
}
workgroupBarrier();
for (var state = index; state < ${l}u; state += ${f}u) {
  ${m}[${m}Offset + state] = select(infinity, labels[state], valid != 0u);
  predecessors[predecessorsOffset + state] = select(0xffffffffu, parents[state], valid != 0u);
}
if (index == 0u) {
  var best = infinity; var bestState = 0xffffffffu;
  for (var state = 0u; state < ${l}u; state++) {
    if (valid != 0u && vertices[verticesOffset + state] == endpoints[endpointsOffset + 1u] && labels[state] < best) { best = labels[state]; bestState = state; }
  }
  summary[summaryOffset] = valid; summary[summaryOffset + 1u] = converged;
  summary[summaryOffset + 2u] = bestState; summary[summaryOffset + 3u] = bitcast<u32>(select(infinity, ${p?`best`:`origin + best`}, bestState != 0xffffffffu));
  ${c?`summary[summaryOffset + 4u] = iterations;`:``}
}`})}var C=4096,w=65536,T={encodings:[`float32-relative`],axisKinds:[`irregular`]};function E(t,n){e(t,!!n&&typeof n==`object`,`schedule must declare a kind and temporalContext`);let r=s(n,[`kind`,`temporalContext`,`maximumIterations`]);e(t,!!r.temporalContext&&typeof r.temporalContext==`object`,`schedule.temporalContext must declare a float32-relative clock`);let i=s(r.temporalContext,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`]),{axis:a}=i;return Object.freeze({...r,temporalContext:Object.freeze({...i,axis:a?.kind===`irregular`?s(a,[`kind`]):a})})}function D(t,n){n.schedule===void 0?(e(t,n.costModel===void 0||n.costModel===`affine-duration`||n.costModel===`piecewise-arrival`,`costModel must be affine-duration or piecewise-arrival`),e(t,n.waitingPolicy===void 0||n.waitingPolicy===`wait-until-first-sample`,`waitingPolicy must be wait-until-first-sample`),n.costModel!==`piecewise-arrival`&&e(t,n.samplesPerTransition===void 0&&n.waitingPolicy===void 0,`samplesPerTransition and waitingPolicy require costModel piecewise-arrival`)):(e(t,!!n.schedule&&typeof n.schedule==`object`,`schedule must declare a kind and temporalContext`),e(t,n.schedule.kind===`time-windows`||n.schedule.kind===`transit-timetable`,`schedule.kind must be time-windows or transit-timetable`),e(t,n.costModel===void 0&&n.samplesPerTransition===void 0&&n.waitingPolicy===void 0&&n.maximumRelaxations===void 0,`schedule requires costModel, samplesPerTransition, waitingPolicy and maximumRelaxations to be omitted; use schedule.maximumIterations for the budget`),e(t,!!n.schedule.temporalContext&&typeof n.schedule.temporalContext==`object`,`schedule.temporalContext must declare a float32-relative clock`),h(`${t} schedule.temporalContext`,n.schedule.temporalContext,T))}function O(e){return e.schedule?.kind===`time-windows`?2:e.costModel===`piecewise-arrival`?e.samplesPerTransition:1}function k(e){return e===`time-windows`?`costs must hold 2 rows per transition for schedule.kind time-windows`:`costs must hold 1 row per transition for schedule.kind transit-timetable`}function A(e,t,n,r){let i=t.schedule?.maximumIterations;p(e,t.schedule?`schedule.maximumIterations`:`maximumRelaxations`,t.schedule?i===void 0?n:i:t.maximumRelaxations??n,0,r)}var j=2,M=4,N=[`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`];function P(t,n){D(t,n),m(n.stateVertices,[`uint32`],`${t} stateVertices`,t),m(n.transitions,[`uint32x2`],`${t} transitions`,t),m(n.costs,[`float32x2`],`${t} costs`,t),p(t,`stateVertices rows`,n.stateVertices.length,1,256),p(t,`transitions rows`,n.transitions.length,0,C),n.costModel===`piecewise-arrival`&&p(t,`samplesPerTransition`,n.samplesPerTransition,2,256),A(t,n,n.stateVertices.length,w);let r=O(n);e(t,n.costs.length===n.transitions.length*r,n.schedule?k(n.schedule.kind):`costs must hold samplesPerTransition rows per transition (one for the affine model)`)}var F=class{id;props;constructor(t){let n=s(t,[`id`,`stateVertices`,`transitions`,`costModel`,`samplesPerTransition`,`waitingPolicy`,`schedule`,`costs`,`endpoints`,`departure`,`maximumRelaxations`,`output`]);this.id=n.id??`network-time-routing`;let{id:r}=this;e(r,!!n.output&&typeof n.output==`object`,`output must provide arrivals, predecessorTransitions and summary`);let a=s(n.output,[`arrivals`,`elapsedTimes`,`predecessorTransitions`,`summary`,`status`]);if(a.status)for(let t of Object.keys(a.status))e(r,N.some(e=>e===t),`output.status.${t} must be a supported field (${N.join(`, `)})`);let o=Object.freeze({...n,schedule:n.schedule===void 0?void 0:E(r,n.schedule),output:Object.freeze({...a,status:a.status&&c(r,a.status,N)})});this.props=o,P(r,o),m(o.endpoints,[`uint32`],`${r} endpoints`,r),m(o.output.predecessorTransitions,[`uint32`],`${r} output.predecessorTransitions`,r),m(o.output.summary,[`uint32`],`${r} output.summary`,r),m(o.departure,[`float32`],`${r} departure`,r),m(o.output.arrivals,[`float32`],`${r} output.arrivals`,r),e(r,o.endpoints.length===j,`endpoints must hold ${j} rows: initial state and destination vertex`),e(r,o.departure.length===1,`departure must hold one row`),e(r,o.output.arrivals.length===o.stateVertices.length,`output.arrivals must hold one row per state`),e(r,o.output.predecessorTransitions.length===o.stateVertices.length,`output.predecessorTransitions must hold one row per state`),e(r,o.output.summary.length===M,`output.summary must hold ${M} rows`),o.output.elapsedTimes&&(m(o.output.elapsedTimes,[`float32`],`${r} output.elapsedTimes`,r),e(r,o.output.elapsedTimes.length===o.stateVertices.length,`output.elapsedTimes must have one row per state`)),u(r,[o.output.arrivals,...o.output.elapsedTimes?[o.output.elapsedTimes]:[],o.output.predecessorTransitions,o.output.summary],o.output.status),i(this.id,I(o.output),[o.stateVertices,o.transitions,o.costs,o.endpoints,o.departure])}getCommandNodes(e){let{id:t,props:r}=this;a(e,t,Object.fromEntries([r.stateVertices,r.transitions,r.costs,r.endpoints,r.departure,...I(r.output)].map((e,t)=>[`view ${t}`,e])));let i=!!r.output.status?.iterationCount;i&&f(e.device,t,`summary with iteration count`,20,`omit output.status.iterationCount or request a larger binding limit`),b(e,t,r);let s=i?o(e,`${t}-summary-with-iterations`,`uint32`,5):r.output.summary,c=r.schedule?r.output.arrivals:r.output.elapsedTimes??o(e,`${t}-elapsed-times`,`float32`,r.stateVertices.length),l=[S(e,t,r,r.output.predecessorTransitions,c,s,i)];i&&l.push(n(e,{id:`${t}-publish-summary`,operation:`GPUNetworkTimeRouting`,variant:`publish-summary`,invocationCount:M,bindings:[{name:`source`,view:s,type:`u32`,access:`read`},{name:`destination`,view:r.output.summary,type:`u32`,access:`read_write`}],body:`destination[destinationOffset + index] = source[sourceOffset + index];`})),l.push(...d(e,t,`GPUNetworkTimeRouting`,s,r.output.status,{invalidCount:`1u - summary[summaryOffset]`,iterationCount:`summary[summaryOffset + 4u]`,converged:`summary[summaryOffset] * summary[summaryOffset + 1u]`,iterationLimitReached:`summary[summaryOffset] * (1u - summary[summaryOffset + 1u])`}));let u=r.schedule?`arrivals`:`elapsed`,p=r.schedule?`elapsed`:`arrivals`,m=r.schedule?r.output.elapsedTimes:r.output.arrivals;return m&&l.push(n(e,{id:`${t}-publish-${p}`,operation:`GPUNetworkTimeRouting`,variant:r.schedule?`scheduled-elapsed`:`absolute-arrivals`,invocationCount:r.stateVertices.length,bindings:[{name:u,view:c,type:`f32`,access:`read`},{name:`departure`,view:r.departure,type:`f32`,access:`read`},{name:p,view:m,type:`f32`,access:`read_write`}],body:r.schedule?`let arrivalTime = arrivals[arrivalsOffset + index];
if ((bitcast<u32>(arrivalTime) & 0x7f800000u) == 0x7f800000u) {
  elapsed[elapsedOffset + index] = arrivalTime;
} else {
  elapsed[elapsedOffset + index] = max(0.0, arrivalTime - departure[departureOffset]);
}`:`let duration = elapsed[elapsedOffset + index];
var missingBits = 0x7f800000u;
arrivals[arrivalsOffset + index] = select(bitcast<f32>(missingBits), departure[departureOffset] + duration, (bitcast<u32>(duration) & 0x7f800000u) != 0x7f800000u);`})),l}};function I(e){return[e.arrivals,...e.elapsedTimes?[e.elapsedTimes]:[],e.predecessorTransitions,e.summary,...l(e.status)]}export{S as i,P as n,E as r,F as t};