import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./terrain-binding-preflight-BtK0W7sy.js";import{d as n,f as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-compaction-By9Qv3eQ.js";import{r as a,s as o,t as s,u as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as l,n as u,s as d}from"./iteration-gate-nodes-BSiTEyn-.js";import{r as f}from"./wgsl-common-BKrfDSni.js";import{D as p,_ as m,j as h,w as g,y as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as v,n as y}from"./raster-band-utils-CSuUYOxG.js";import{n as b}from"./define-run-CmSjKmXo.js";import{l as x,s as S,u as C}from"./pointer-overlay-BrluZLp7.js";import{r as w}from"./elevation-C-LlUnhk.js";import{q as T}from"./entry-preview-BpX85BBF.js";var E=`GPUProfilePeaks`,D=4096,O=1024,k=4294967295;function A(e,t=new Float32Array(1)){if(v(`getGPUProfilePeaksParameterValues`,t,1),Number.isNaN(e.minimumProminence))throw Error(`getGPUProfilePeaksParameterValues minimumProminence must not be NaN`);return t[0]=e.minimumProminence,t}var j=0,M=1,N=2,P=3,F=class{id;props;minimumSide;suppressionRadius;wrap;maximumSuppressionIterations;constructor(t){this.id=t.id??`profile-peaks`,this.props=t,this.minimumSide=t.minimumSide??4,this.suppressionRadius=t.suppressionRadius??Math.max(2,Math.round(t.window/4)),this.wrap=t.wrap??!1,this.maximumSuppressionIterations=t.maximumSuppressionIterations??16;let{id:n}=this,{output:i}=t,a=i.status?.converged,o=i.status?.iterationLimitReached;if(h(t.values,[`float32`],`${n} values`),t.values.length<1)throw Error(`${n} values must contain at least one sample`);let s=t.values.length;if(t.validity&&(h(t.validity,[`uint32`],`${n} validity`),t.validity.length!==s))throw Error(`${n} validity must contain one word per sample`);if(h(t.offsets,[`uint32`],`${n} offsets`),t.offsets.length<1)throw Error(`${n} offsets must contain profileCount + 1 rows`);if(h(t.parameters,[`float32`],`${n} parameters`),t.parameters.length<1)throw Error(`${n} parameters must contain at least 1 value`);if(!Number.isInteger(t.window)||t.window<1||t.window>4096)throw Error(`${n} window must be an integer in [1, ${D}]`);if(m(n,`minimumSide`,this.minimumSide,0,2**53-1),!Number.isFinite(this.suppressionRadius)||this.suppressionRadius<0||this.suppressionRadius>4096)throw Error(`${n} suppressionRadius must be in [0, ${D}]`);if(m(n,`maximumSuppressionIterations`,this.maximumSuppressionIterations,0,O),!i.prominence&&!i.refinedIndex&&!i.refinedValue&&!i.peakMask&&!i.peaks&&!a&&!o)throw Error(`${n} requires at least one output`);for(let[e,t,r]of[[`prominence`,i.prominence,`float32`],[`refinedIndex`,i.refinedIndex,`float32`],[`refinedValue`,i.refinedValue,`float32`],[`peakMask`,i.peakMask,`uint32`]])if(t&&(h(t,[r],`${n} output.${e}`),t.length!==s))throw Error(`${n} output.${e} must contain one value per sample`);if(i.peaks){_(n,i.peaks);let t=i.peaks.status.candidateOverflow;e(n,!t||![i.peaks.ids,i.peaks.status.count,i.peaks.status.overflow,i.peaks.status.requiredCount,i.prominence,i.refinedIndex,i.refinedValue,i.peakMask,a,o].some(e=>e&&r(e,t)),`output.peaks.status.candidateOverflow must not overlap other outputs`)}if(a&&(h(a,[`uint32`],`${n} output.status.converged`),a.length<1))throw Error(`${n} output.status.converged must contain one row`);if(o&&(h(o,[`uint32`],`${n} output.status.iterationLimitReached`),o.length<1))throw Error(`${n} output.status.iterationLimitReached must contain one row`);g(n,[i.prominence,i.refinedIndex,i.refinedValue,i.peakMask,a,o,i.peaks?.ids,i.peaks?.status.count,i.peaks?.status.overflow,i.peaks?.status.candidateOverflow,i.peaks?.status.requiredCount],[t.values,t.validity,t.offsets,t.parameters])}getCommandNodes(e){t(e,this.id,this.props,{"candidate scratch":4*this.props.values.length});let{id:r,props:m,minimumSide:h,suppressionRadius:g,wrap:_,maximumSuppressionIterations:v}=this,{output:b}=m,x=b.status?.converged,S=b.status?.iterationLimitReached;p(r,e,[m.values,m.validity,m.offsets,m.parameters,b.prominence,b.refinedIndex,b.refinedValue,b.peakMask,x,S,b.peaks?.ids,b.peaks?.status.count,b.peaks?.status.overflow,b.peaks?.status.candidateOverflow,b.peaks?.status.requiredCount]);let C=m.values.length,w=m.offsets.length-1,T=n(e,`${r}-candidate-prominence`,`float32`,C),D=n(e,`${r}-candidate-delta`,`float32`,C),O=n(e,`${r}-candidate-value`,`float32`,C),A=n(e,`${r}-candidate-state`,`uint32`,C),F=L(C,w,_),R=[],z=[{name:`sampleValues`,view:m.values,type:`f32`,access:`read`}];m.validity&&z.push({name:`sampleValidity`,view:m.validity,type:`u32`,access:`read`}),z.push({name:`profileOffsets`,view:m.offsets,type:`u32`,access:`read`},{name:`settings`,view:m.parameters,type:`f32`,access:`read`},{name:`candidateProminence`,view:T,type:`f32`,access:`read_write`},{name:`candidateDelta`,view:D,type:`f32`,access:`read_write`},{name:`candidateValue`,view:O,type:`f32`,access:`read_write`},{name:`candidateState`,view:A,type:`u32`,access:`read_write`}),R.push(o(e,{id:`${r}-candidates`,operation:E,variant:`candidates`,bindings:z,invocationCount:C,declarations:`${F}
${y}
const WINDOW: u32 = ${m.window}u;
const MIN_SIDE: u32 = ${h}u;
const STATE_INERT: u32 = ${j}u;
const STATE_UNDECIDED: u32 = ${M}u;
${f}
fn isGap(sample: u32) -> bool {
  ${m.validity?`if (sampleValidity[sampleValidityOffset + sample] == 0u) { return true; }`:``}
  return !isFiniteValue(sampleValues[sampleValuesOffset + sample]);
}
fn writeInert(sample: u32) {
  candidateProminence[candidateProminenceOffset + sample] = getNaN();
  candidateDelta[candidateDeltaOffset + sample] = 0.0;
  candidateValue[candidateValueOffset + sample] = getNaN();
  candidateState[candidateStateOffset + sample] = STATE_INERT;
}
struct Side {
  lowest: f32,
  valid: u32,
}
// Walks away from a candidate; the first higher sample is counted as valid but not as lowest.
fn walkSide(start: u32, count: u32, local: u32, peak: f32, direction: i32) -> Side {
  var side = Side(peak, 0u);
  var limit = WINDOW;
  if (WRAP) { limit = min(WINDOW, count - 1u); }
  for (var step = 1u; step <= limit; step++) {
    let neighbor = neighborLocal(local, direction * i32(step), count);
    if (neighbor < 0) { break; }
    let sample = start + u32(neighbor);
    if (isGap(sample)) { break; }
    side.valid = side.valid + 1u;
    let other = sampleValues[sampleValuesOffset + sample];
    if (other > peak) { break; }
    if (other < side.lowest) { side.lowest = other; }
  }
  return side;
}`,body:`let range = findProfile(index);
  let count = range.y - range.x;
  if (count == 0u) { writeInert(index); return; }
  let start = range.x;
  let local = index - start;
  if (!WRAP && (local < 1u || local + 1u >= count)) { writeInert(index); return; }
  if (isGap(index)) { writeInert(index); return; }
  let peak = sampleValues[sampleValuesOffset + index];
  for (var offset = -2; offset <= 2; offset++) {
    if (offset == 0) { continue; }
    let neighbor = neighborLocal(local, offset, count);
    if (neighbor < 0) { continue; }
    let sample = start + u32(neighbor);
    if (sample == index || isGap(sample)) { continue; }
    let other = sampleValues[sampleValuesOffset + sample];
    if (other > peak || (offset < 0 && other == peak)) { writeInert(index); return; }
  }
  let left = walkSide(start, count, local, peak, -1);
  let right = walkSide(start, count, local, peak, 1);
  if (left.valid < MIN_SIDE || right.valid < MIN_SIDE) { writeInert(index); return; }
  let prominence = peak - max(left.lowest, right.lowest);
  if (prominence < settings[settingsOffset]) { writeInert(index); return; }
  var delta = 0.0;
  var refined = peak;
  let previous = start + u32(neighborLocal(local, -1, count));
  let next = start + u32(neighborLocal(local, 1, count));
  if (!isGap(previous) && !isGap(next)) {
    let a = sampleValues[sampleValuesOffset + previous];
    let c = sampleValues[sampleValuesOffset + next];
    let denominator = a - 2.0 * peak + c;
    if (denominator < 0.0) {
      delta = clamp(0.5 * (a - c) / denominator, -0.5, 0.5);
      refined = peak - 0.25 * (a - c) * delta;
    }
  }
  candidateProminence[candidateProminenceOffset + index] = prominence;
  candidateDelta[candidateDeltaOffset + index] = delta;
  candidateValue[candidateValueOffset + index] = refined;
  candidateState[candidateStateOffset + index] = STATE_UNDECIDED;`}));let B=Math.floor(g)+1;if(v>0){let t=l(e,`${r}-nms`,E,C);R.push(d(e,{id:`${r}-nms-reset`,operation:E,state:t}),...u(e,{id:`${r}-nms`,gateId:`${r}-nms-gate`,operation:E,state:t,maximumIterations:v,createRound:({nodeId:n,slotBinding:r,markChangedWGSL:i,condition:a,extraResources:s})=>o(e,{id:n,operation:E,variant:`suppression`,bindings:[{name:`profileOffsets`,view:m.offsets,type:`u32`,access:`read`},{name:`candidateProminence`,view:T,type:`f32`,access:`read`},{name:`candidateDelta`,view:D,type:`f32`,access:`read`},{name:`candidateState`,view:A,type:`atomic<u32>`,access:`read_write`},{name:`status`,view:t.status,type:`atomic<u32>`,access:`read_write`},r],invocationCount:C,condition:a,extraResources:s,declarations:`${F}
const NMS_RADIUS: f32 = ${c(g)};
const SCAN_RADIUS: u32 = ${B}u;
const STATE_UNDECIDED: u32 = ${M}u;
const STATE_KEPT: u32 = ${N}u;
const STATE_SUPPRESSED: u32 = ${P}u;`,body:`if (atomicLoad(&candidateState[candidateStateOffset + index]) != STATE_UNDECIDED) { return; }
  let range = findProfile(index);
  let start = range.x;
  let count = range.y - range.x;
  let local = index - start;
  let prominenceSelf = candidateProminence[candidateProminenceOffset + index];
  let deltaSelf = candidateDelta[candidateDeltaOffset + index];
  var undecided = false;
  for (var step = 1u; step <= SCAN_RADIUS; step++) {
    for (var side = 0; side < 2; side++) {
      let direction = select(-1, 1, side == 1);
      let neighbor = neighborLocal(local, direction * i32(step), count);
      if (neighbor < 0 || u32(neighbor) == local) { continue; }
      let sample = start + u32(neighbor);
      let state = atomicLoad(&candidateState[candidateStateOffset + sample]);
      if (state != STATE_UNDECIDED && state != STATE_KEPT) { continue; }
      let prominenceOther = candidateProminence[candidateProminenceOffset + sample];
      let higher = prominenceOther > prominenceSelf ||
        (prominenceOther == prominenceSelf && u32(neighbor) < local);
      if (!higher) { continue; }
      var distance = abs(f32(neighbor - i32(local)) +
        (candidateDelta[candidateDeltaOffset + sample] - deltaSelf));
      if (WRAP) { distance = min(distance, f32(count) - distance); }
      if (distance > NMS_RADIUS) { continue; }
      if (state == STATE_KEPT) {
        atomicStore(&candidateState[candidateStateOffset + index], STATE_SUPPRESSED);
        ${i}
        return;
      }
      undecided = true;
    }
  }
  if (!undecided) {
    atomicStore(&candidateState[candidateStateOffset + index], STATE_KEPT);
    ${i}
  }`})}))}x&&R.push(s(e,{id:`${r}-converged-reset`,operation:E,view:x,type:`u32`,value:`1u`,componentCount:1}),o(e,{id:`${r}-converged`,operation:E,variant:`converged`,bindings:[{name:`candidateState`,view:A,type:`u32`,access:`read`},{name:`convergedOut`,view:x,type:`atomic<u32>`,access:`read_write`}],invocationCount:C,body:`if (candidateState[candidateStateOffset + index] == ${M}u) {
    atomicStore(&convergedOut[convergedOutOffset], 0u);
  }`})),S&&R.push(s(e,{id:`${r}-iteration-limit-reset`,operation:E,view:S,type:`u32`,value:`0u`,componentCount:1}),o(e,{id:`${r}-iteration-limit`,operation:E,variant:`iteration-limit`,bindings:[{name:`candidateState`,view:A,type:`u32`,access:`read`},{name:`limitOut`,view:S,type:`atomic<u32>`,access:`read_write`}],invocationCount:C,body:`if (candidateState[candidateStateOffset + index] == ${M}u) {
    atomicStore(&limitOut[limitOutOffset], 1u);
  }`}));let V=b.peakMask??(b.peaks?n(e,`${r}-peak-mask`,`uint32`,C):void 0),H=b.peaks&&b.peakMask?n(e,`${r}-peak-flags`,`uint32`,C):V,U=b.peaks?n(e,`${r}-row-ids`,`uint32`,C):void 0;if(b.prominence||b.refinedValue||V){let t=[{name:`candidateState`,view:A,type:`u32`,access:`read`}];b.prominence&&t.push({name:`candidateProminence`,view:T,type:`f32`,access:`read`},{name:`prominenceOut`,view:b.prominence,type:`f32`,access:`read_write`}),b.refinedValue&&t.push({name:`candidateValue`,view:O,type:`f32`,access:`read`},{name:`refinedValueOut`,view:b.refinedValue,type:`f32`,access:`read_write`}),V&&t.push({name:`peakMaskOut`,view:V,type:`u32`,access:`read_write`}),H&&H!==V&&t.push({name:`flagsOut`,view:H,type:`u32`,access:`read_write`}),U&&t.push({name:`rowIdsOut`,view:U,type:`u32`,access:`read_write`});let n=!!b.peakMask;R.push(o(e,{id:`${r}-outputs`,operation:E,variant:`outputs`,bindings:t,invocationCount:C,declarations:`${f}
${I()}`,body:`let state = candidateState[candidateStateOffset + index];
  let kept = state == ${N}u;
  let unresolved = state == ${M}u;
  ${b.prominence?`prominenceOut[prominenceOutOffset + index] = select(select(getNaN(), candidateProminence[candidateProminenceOffset + index], kept), getInfinity(), unresolved);`:``}
  ${b.refinedValue?`refinedValueOut[refinedValueOutOffset + index] = select(select(getNaN(), candidateValue[candidateValueOffset + index], kept), getInfinity(), unresolved);`:``}
  ${V?n?`peakMaskOut[peakMaskOutOffset + index] = select(select(0u, 1u, kept), ${k}u, unresolved);`:`peakMaskOut[peakMaskOutOffset + index] = select(0u, 1u, kept);`:``}
  ${H&&H!==V?`flagsOut[flagsOutOffset + index] = select(0u, 1u, kept);`:``}
  ${U?`rowIdsOut[rowIdsOutOffset + index] = index;`:``}`}))}if(b.refinedIndex&&R.push(o(e,{id:`${r}-refined-index`,operation:E,variant:`refined-index`,bindings:[{name:`profileOffsets`,view:m.offsets,type:`u32`,access:`read`},{name:`candidateDelta`,view:D,type:`f32`,access:`read`},{name:`candidateState`,view:A,type:`u32`,access:`read`},{name:`refinedIndexOut`,view:b.refinedIndex,type:`f32`,access:`read_write`}],invocationCount:C,declarations:`${F}
${f}
${I()}`,body:`let state = candidateState[candidateStateOffset + index];
  if (state != ${N}u) {
    refinedIndexOut[refinedIndexOutOffset + index] =
      select(getNaN(), getInfinity(), state == ${M}u);
    return;
  }
  let range = findProfile(index);
  let count = f32(range.y - range.x);
  var refined = f32(index - range.x) + candidateDelta[candidateDeltaOffset + index];
  if (WRAP) {
    if (refined < 0.0) { refined = refined + count; }
    if (refined >= count) { refined = refined - count; }
  }
  refinedIndexOut[refinedIndexOutOffset + index] = refined;`})),b.peaks&&H&&U){let t=n(e,`${r}-compact-rows`,`uint32`,C),c=n(e,`${r}-peak-total`,`uint32`,1),l=n(e,`${r}-incomplete`,`uint32`,1);R.push(...new i({id:`${r}-compaction`,input:U,flags:H,output:t,count:c}).getCommandNodes(e),a(e,{id:`${r}-publish`,operation:E,requiredCount:c,compactIds:t,output:{ids:b.peaks.ids,status:{count:b.peaks.status.count,overflow:b.peaks.status.overflow,requiredCount:b.peaks.status.requiredCount}}}),s(e,{id:`${r}-incomplete-clear`,operation:E,view:l,type:`u32`,value:`0u`,componentCount:1}),o(e,{id:`${r}-incomplete`,operation:E,variant:`incomplete`,bindings:[{name:`candidateState`,view:A,type:`u32`,access:`read`},{name:`incomplete`,view:l,type:`atomic<u32>`,access:`read_write`}],invocationCount:C,body:`if (candidateState[candidateStateOffset + index] == ${M}u) {
    atomicStore(&incomplete[incompleteOffset], 1u);
  }`}),...b.peaks.status.candidateOverflow?[o(e,{id:`${r}-publish-unconverged`,operation:E,variant:`publish-unconverged`,bindings:[{name:`incomplete`,view:l,type:`u32`,access:`read`},{name:`candidateOverflowOut`,view:b.peaks.status.candidateOverflow,type:`u32`,access:`read_write`}],invocationCount:1,body:`candidateOverflowOut[candidateOverflowOutOffset] =
    select(0u, 1u, incomplete[incompleteOffset] != 0u);`})]:[])}return R}};function I(){return`fn getInfinity() -> f32 {
  var bits = 0x7f800000u;
  return bitcast<f32>(bits);
}`}function L(e,t,n){return`const SAMPLE_COUNT: u32 = ${e}u;
const PROFILE_COUNT: u32 = ${t}u;
const WRAP: bool = ${n};
// Returns [start, end) of the profile owning \`sample\`, or [0, 0) when it belongs to none.
fn findProfile(sample: u32) -> vec2<u32> {
  var low = 0u;
  var high = PROFILE_COUNT;
  for (var step = 0u; step < 32u && low < high; step++) {
    let middle = low + (high - low) / 2u;
    if (profileOffsets[profileOffsetsOffset + middle + 1u] > sample) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  if (low >= PROFILE_COUNT) { return vec2<u32>(0u, 0u); }
  let start = profileOffsets[profileOffsetsOffset + low];
  let end = min(profileOffsets[profileOffsetsOffset + low + 1u], SAMPLE_COUNT);
  if (start > sample || sample >= end) { return vec2<u32>(0u, 0u); }
  return vec2<u32>(start, end);
}
// Local index of the neighbour \`delta\` samples away, or -1 when it is outside a non-wrapped profile.
fn neighborLocal(local: u32, delta: i32, count: u32) -> i32 {
  let position = i32(local) + delta;
  let signedCount = i32(count);
  if (WRAP) { return ((position % signedCount) + signedCount) % signedCount; }
  if (position < 0 || position >= signedCount) { return -1; }
  return position;
}`}var R=4,z=96,B=.2,V=.04,H=.04;function U(e,t,n,r,i){let a=V+(3-t)*.24000000000000002,o=(r-i[0])/(i[1]-i[0]);return[H*e+n/95*(1-2*H)*e,a+Math.min(Math.max(o,0),1)*B]}var W=b({parameters:T,rebuildOn:[`window`,`suppressionRadius`],caption:`Four east–west Grand Canyon transects in; their prominent peaks out.`,createInputs:async({random:e,world:t})=>{let{elevation:n}=await w(z,60),r=Float32Array.from({length:384},(e,t)=>{let r=Math.floor((Math.floor(t/z)+.5)*60/R);return n[r*z+t%z]});return{ranges:Array.from({length:R},(e,t)=>{let n=r.subarray(t*z,(t+1)*z);return[Math.min(...n)-60,Math.max(...n)+60]}),profiles:r,noise:Float32Array.from(r,()=>e()-.5),width:t.width}},build(e,t,n){let r=e.allocate(`values`,`float32`,384),i=e.upload(`offsets`,`uint32`,Uint32Array.from({length:5},(e,t)=>t*z)),a=e.allocate(`parameters`,`float32`,1),o=e.allocate(`peak-mask`,`uint32`,384),s=e.allocate(`refined-index`,`float32`,384);e.graph.add(new F({values:r.view,offsets:i.view,window:n.window,suppressionRadius:n.suppressionRadius,wrap:!1,parameters:a.view,output:{peakMask:o.view,refinedIndex:s.view}}));let c=e.allocate(`profile-lines`,`float32x4`,384);return{outputs:{series:r,peakMask:o,lines:c,peakDots:e.allocate(`peak-dots`,`float32x2`,384)},update:e=>{let n=t.profiles.map((n,r)=>n+e.noise*t.noise[r]);r.write(n);let i=new Float32Array(1536);for(let e=0;e<R;e++)for(let r=0;r<95;r++){let a=e*z+r;i.set([...U(t.width,e,r,n[a],t.ranges[e]),...U(t.width,e,r+1,n[a+1],t.ranges[e])],a*4)}c.write(i),a.write(A({minimumProminence:e.minimumProminence}))}}},interaction:{kind:`level`,hint:`raise the prominence bar`,rest:[.5,1-x(S(T,`minimumProminence`),30)],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=C(S(T,`minimumProminence`),1-e.unitY),s=a(n.peakMask),c=a(n.series),l=[{shape:`line`,from:[0,e.y],to:[i.width,e.y],dashed:!0}],u=0,d=s?.some(e=>e===4294967295)??!1;if(s&&c){let e=new Float32Array(s.length*2).fill(-10);for(let n=0;n<s.length;n++){if(s[n]!==1)continue;u++;let r=Math.floor(n/z),i=t.ranges[r],[a,d]=U(t.width,r,n%z,c[n],i),f=o/(i[1]-i[0])*B;e.set([a,d],n*2),l.push({shape:`line`,from:[a,d],to:[a,d-f]})}n.peakDots.write(e)}return{values:{minimumProminence:o},glyphs:l,readout:`minimumProminence ${o} m${s&&c?` · ${u} peaks${d?` · incomplete suppression`:``}`:` · peaks unavailable`}${r.noise>0?` · noise ${r.noise} m`:``}`}}},draw:({outputs:e})=>[{layer:`lines`,segments:e.lines,radius:2},{layer:`dots`,positions:e.peakDots,radius:9,color:[.95,.45,.1,1]}]});export{W as default};