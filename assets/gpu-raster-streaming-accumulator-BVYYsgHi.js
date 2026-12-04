import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{l as o,n as s,r as c,u as l}from"./fixed-point-accumulator-UHrsJ1AF.js";import{C as u,T as d,_ as f,j as p,v as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as g}from"./raster-band-utils-CSuUYOxG.js";import{n as _}from"./packed-readback-DQonB8Q8.js";import{a as v,t as y}from"./raster-kernel-utils-DFXVd3el.js";import{d as b,n as x}from"./construction-snapshot-DoJVhTks.js";import{a as S,c as C,n as w,r as T,s as E}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{s as D}from"./wgsl-kernel-nodes-fscJqtt3.js";function O(e,t=!0){let n=`${e[0].toUpperCase()}${e.slice(1)}`;return`
fn load${n}(entry: u32) -> vec3<u32> {
  return vec3<u32>(${e}[${e}Offset + 3u * entry], ${e}[${e}Offset + 3u * entry + 1u], ${e}[${e}Offset + 3u * entry + 2u]);
}
${t?`fn store${n}(entry: u32, words: vec3<u32>) {
  ${e}[${e}Offset + 3u * entry] = words.x;
  ${e}[${e}Offset + 3u * entry + 1u] = words.y;
  ${e}[${e}Offset + 3u * entry + 2u] = words.z;
}`:``}`}var k=`
fn getRasterCalibrationObservation(sampleValue: f32, modelLocation: f32, encodingExponent: i32) -> vec3<u32> {
  let sampleBits = bitcast<u32>(sampleValue);
  let locationBits = bitcast<u32>(modelLocation);
  let sampleMagnitude = sampleBits & 0x7fffffffu;
  let locationMagnitude = locationBits & 0x7fffffffu;
  let sameSign = ((sampleBits ^ locationBits) & 0x80000000u) == 0u;
  if (sameSign && max(sampleMagnitude, locationMagnitude) - min(sampleMagnitude, locationMagnitude) <= 0x00800000u) {
    return quantizeFixedPoint(sampleValue - modelLocation, encodingExponent);
  }
  return addFixedPoint(quantizeFixedPoint(sampleValue, encodingExponent),
    negateFixedPoint(quantizeFixedPoint(modelLocation, encodingExponent)));
}
fn getRasterCalibrationMomentIncrement(previousSum: vec3<u32>, sampleCount: u32,
  observationWords: vec3<u32>, encodingExponent: i32, squaredExponent: i32) -> vec3<u32> {
  if (sampleCount == 0u) { return vec3<u32>(0u); }
  var multiplied = vec3<u32>(0u);
  var shiftedWords = observationWords;
  var remaining = sampleCount;
  // A uint32 observation count has at most 32 bits; partial products are bounded by n*x.
  for (var position = 0u; position < 32u; position++) {
    if ((remaining & 1u) != 0u) { multiplied = addFixedPoint(multiplied, shiftedWords); }
    remaining = remaining >> 1u;
    if (remaining == 0u) { break; }
    shiftedWords = vec3<u32>(shiftedWords.x << 1u,
      (shiftedWords.y << 1u) | (shiftedWords.x >> 31u),
      (shiftedWords.z << 1u) | (shiftedWords.y >> 31u));
  }
  let centeredSum = addFixedPoint(previousSum, negateFixedPoint(multiplied));
  return getFixedPointMomentIncrement(centeredSum, sampleCount, 0.0, encodingExponent, squaredExponent);
}`;function A(e,t,n,r,i){f({id:e,contributor:e,messagePrefix:`${e} received ${n} for ${t};`},t,n,r,i)}function j(t,n,r,i,a,o){A(t,`chunkSliceCount`,n,1,i),A(t,`activeSliceCount`,r,0,n),a!==void 0&&(e(t,r<=a,`activeSliceCount must not exceed maximumStreamSliceCount (${a}); received ${r}`,{code:`INTEGER_RANGE`,path:`activeSliceCount`,received:r,expected:{minimum:0,maximum:a,source:`maximumStreamSliceCount`}}),e(t,a>0||o===!0&&r===0,`maximumStreamSliceCount must be positive except for an empty reset; received ${a}`,{code:`INTEGER_RANGE`,path:`maximumStreamSliceCount`,received:a,expected:{minimum:1,exception:`reset with activeSliceCount 0`}}))}function M(e,t){A(e,`maximumStreamSliceCount`,t,0,4294967295),l(e,`maximumStreamSliceCount`,t)}function N(e,t,n){return h({id:e,contributor:e,messagePrefix:`${e} received ${n} for ${t}; positive finite float32 required;`},t,n,Number.MIN_VALUE),n}function P(t,n,r){e(t,n.length>=r,`target must hold at least ${r} values; received ${n.length}`,{code:`VIEW_LENGTH`,path:`target`,received:n.length,expected:{minimumWords:r}}),g(t,n,r)}function F(t,n,r,i){let a=n;e(t,a.kind===r,`kind must be ${r}; received ${String(a.kind)}`,{code:`INVALID_OPTION`,path:`kind`,received:a.kind,expected:{values:[r]}});for(let[n,r]of Object.entries(i()))e(t,Object.is(a[n],r),`${n} must match the encoding plan derivation (${String(r)}); received ${String(a[n])}`,{code:`REQUIREMENT`,path:n,received:a[n],expected:r})}function I(t,n,r){let i=r,a=n;for(let n of Object.keys(i))e(t,n===`reset`||n===`activeSliceCount`||Object.is(i[n],a[n]),`${n} received ${String(i[n])} differs from encoding plan; create a new plan and reset state instead`,{code:`REQUIREMENT`,path:n,received:i[n],expected:a[n]})}var L=2**20;function R(t,n){e(t,typeof n==`object`&&!!n,`dateSlots must be a map`);let r=x(n,[`boundaries`,`slotIndices`]),i={id:t,contributor:t};return p(r.boundaries,[`uint32x2`],i,`dateSlots.boundaries`),p(r.slotIndices,[`uint32`],i,`dateSlots.slotIndices`),f(t,`dateSlots.boundaries length`,r.boundaries.length,2,L+1),e(t,r.slotIndices.length===r.boundaries.length-1,`dateSlots.slotIndices must hold exactly one entry per interval (boundaries.length - 1)`),r}function z(e,t,n,r,i,a){let o=a.boundaries.length-1;u(e.device,t,`date slot scratch`,r*Uint32Array.BYTES_PER_ELEMENT,`reduce chunkSliceCount`);let s=b(e,`${t}-slice-slots`,`uint32`,r);return{node:D(e,{id:`${t}-date-slots`,operation:n,variant:`date-slots`,invocationCount:r,bindings:[S(i),v(`boundaries`,a.boundaries),v(`intervalSlots`,a.slotIndices),v(`sliceSlots`,s,!0)],declarations:`${w}
fn boundaryWords(boundary: u32) -> vec2<u32> {
  let word = boundariesOffset + 2u * boundary;
  return vec2<u32>(boundaries[word], boundaries[word + 1u]);
}
${E(`upperBoundRasterDateSlot`,`boundaryWords`,o+1,`upper`)}`,body:`let date = rasterAxisWords(index);
let upper = upperBoundRasterDateSlot(date);
var slot = 0xffffffffu;
if (upper > 0u && upper <= ${o}u) {
  slot = intervalSlots[intervalSlotsOffset + upper - 1u];
}
sliceSlots[sliceSlotsOffset + index] = slot;`}),sliceSlots:s}}var B=2**24,V=4294967295;function H(e,t){let n=`createGPURasterStreamingAccumulatorEncodingPlan`;j(n,t,0,256);let r=N(n,`maximumValueMagnitude`,e.maximumValueMagnitude),i=e.maximumStreamSliceCount??B;return M(n,i),Object.freeze({kind:`raster-streaming-accumulator`,chunkSliceCount:t,maximumValueMagnitude:r,maximumStreamSliceCount:i,sumUnitExponent:W(r,i),momentUnitExponent:W(4*r**2,i)})}function U(t,n,r=new Float32Array(5)){let i=`getGPURasterStreamingAccumulatorParameterValues`;P(i,r,5);let a=typeof n==`number`,o=a?H(t,n):t;a||F(i,o,`raster-streaming-accumulator`,()=>H(o,o.chunkSliceCount));let s=typeof n==`number`?t:n;e(i,typeof s.reset==`boolean`,`reset must be boolean; received ${String(s.reset)}`),typeof n!=`number`&&I(i,o,s);let c=s.activeSliceCount??o.chunkSliceCount;return j(i,o.chunkSliceCount,c,256,o.maximumStreamSliceCount,s.reset),r.set([+!!s.reset,c,o.sumUnitExponent,o.momentUnitExponent,o.maximumValueMagnitude]),r}function W(e,t){return o(e,t)}function G(t,n){let r=_(t);e(`getGPURasterFixedPointValues`,r.length%3==0,`words must contain a whole number of three-word values (expected a multiple of 3 words); received ${r.length}`);let i=new Float64Array(r.length/3);for(let e=0;e<i.length;e++){let t=BigInt(r[e*3]>>>0)|BigInt(r[e*3+1]>>>0)<<32n|BigInt(r[e*3+2]>>>0)<<64n,a=BigInt.asIntN(96,t);i[e]=Number(a)*2**n}return i}var K=class{id;props;chunkPlan;estimatedCommandNodeCount;slotCount;constructor(n){let i=x(n,[`id`,`cellCount`,`chunkSliceCount`,`slotCount`,`values`,`mask`,`slotIndices`,`dateAxis`,`dateSlots`,`parameters`,`state`]),a=i.id??`raster-streaming-accumulator`;this.id=a;let o=i.dateAxis===void 0?void 0:T(a,i.dateAxis),s=i.dateSlots===void 0?void 0:R(a,i.dateSlots);n=Object.freeze({...i,dateAxis:o,dateSlots:s,state:i.state&&x(i.state,[`counts`,`sums`,`moments`,`extrema`,`status`])}),this.props=n,d(a,n,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},slotIndices:{required:!1,viewType:`data`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"state.counts":{required:!0,viewType:`either`,formats:[`uint32`]},"state.sums":{required:!0,viewType:`either`,formats:[`uint32`]},"state.moments":{required:!1,viewType:`either`,formats:[`uint32`]},"state.extrema":{required:!1,viewType:`either`,formats:[`float32`]},"state.status":{required:!1,viewType:`either`,formats:[`uint32`]}});let c=n.slotCount??1;this.slotCount=c,f(a,`cellCount`,n.cellCount),f(a,`chunkSliceCount`,n.chunkSliceCount,1,256),f(a,`slotCount`,c,1,366),f(a,`cellCount times chunkSliceCount`,n.cellCount*n.chunkSliceCount),f(a,`cellCount times slotCount`,n.cellCount*c),e(a,!!o==!!s&&(!o||n.slotIndices===void 0),`dateAxis and dateSlots must be supplied together and exclude slotIndices`),o&&C(a,o,n.chunkSliceCount);let l=n.cellCount*c;e(a,n.values.length>=n.cellCount*n.chunkSliceCount&&(!n.mask||n.mask.length>=n.cellCount*n.chunkSliceCount),`values and mask must hold cellCount times chunkSliceCount entries`),e(a,c===1||!!s||!!n.slotIndices&&n.slotIndices.length>=n.chunkSliceCount,`slotIndices must hold one entry per chunk slice when slotCount exceeds 1`),e(a,n.parameters.length>=5,`parameters must hold 5 entries`),e(a,n.state.counts.length>=l&&n.state.sums.length>=l*3,`state.counts must hold cellCount times slotCount entries and state.sums three times that`),e(a,(!n.state.moments||n.state.moments.length>=l*3)&&(!n.state.extrema||n.state.extrema.length>=l*2)&&(!n.state.status||n.state.status.length>=l),`state.moments must hold three entries per slot and state.extrema two; state.status needs one entry per slot`),this.chunkPlan=r(this.id,n.cellCount,{values:{view:n.values,entriesPerCell:n.chunkSliceCount},mask:{view:n.mask,entriesPerCell:n.chunkSliceCount},"state.counts":{view:n.state.counts,entriesPerCell:n.slotCount??1},"state.sums":{view:n.state.sums,entriesPerCell:(n.slotCount??1)*3},"state.moments":{view:n.state.moments,entriesPerCell:(n.slotCount??1)*3},"state.extrema":{view:n.state.extrema,entriesPerCell:(n.slotCount??1)*2},"state.status":{view:n.state.status,entriesPerCell:n.slotCount??1}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount*(n.state.status?2:1)+Number(!!s),m(a,this.estimatedCommandNodeCount);let u=this.getAccumulationInputs(),p=this.getDateInputs(),h=[n.state.counts,n.state.sums,...n.state.moments?[n.state.moments]:[],...n.state.extrema?[n.state.extrema]:[]];t(this.id,[...u,...p],this.getOutputs(),this.chunkPlan,[...p.length?[{inputs:p,outputs:[]}]:[],...n.state.status?[{inputs:[...u,n.state.counts],outputs:[n.state.status]}]:[],{inputs:u,outputs:h}])}getAccumulationInputs(){let{values:e,mask:t,slotIndices:n,parameters:r}=this.props;return[e,r,...t?[t]:[],...this.slotCount>1&&n?[n]:[]]}getDateInputs(){let{dateAxis:e,dateSlots:t}=this.props;return e&&t?[e.acquisitionTimes,t.boundaries,t.slotIndices]:[]}getOutputs(){let{counts:e,sums:t,moments:n,extrema:r,status:i}=this.props.state;return[e,t,...n?[n]:[],...r?[r]:[],...i?[i]:[]]}getCommandNodes(e){let{props:t,id:r,slotCount:o}=this,{values:l,mask:u,parameters:d,state:f,cellCount:p,chunkSliceCount:m,dateAxis:h,dateSlots:g}=t;n(r,e,[...this.getAccumulationInputs(),...this.getDateInputs()],this.getOutputs());let _=h&&g?z(e,r,`GPURasterStreamingAccumulator`,m,h,g):void 0,v=_?.sliceSlots??(o>1?t.slotIndices:void 0),b=v?`slotIndices[slotIndicesOffset + slice]`:`0u`,x=f.status?a(e,this.chunkPlan,{id:`${r}-status`,operation:`GPURasterStreamingAccumulatorStatus`,invocationCount:p*o,workgroupSize:64,bindings:[i(`values`,l),i(`parameters`,d),...u?[i(`mask`,u)]:[],...v?[i(`slotIndices`,v)]:[],i(`counts`,f.counts),i(`status`,f.status,!0)],declarations:y,body:`let cell = index / ${o}u;
let outputSlot = index % ${o}u;
var count = 0u;
var overflow = 0u;
if (parameters[parametersOffset] == 0.0) {
  count = counts[countsOffset + index];
  overflow = status[statusOffset + index];
}
let activeSliceCount = u32(clamp(parameters[parametersOffset + 1u], 0.0, ${m}.0));
for (var slice = 0u; slice < activeSliceCount; slice++) {
  let source = cell * ${m}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${u?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
  if (abs(value) > parameters[parametersOffset + 4u]) { continue; }
  let slot = ${b};
  if (slot != outputSlot) { continue; }
  if (count == ${V}u) { overflow = 1u; }
  else { count += 1u; }
}
status[statusOffset + index] = overflow;`}):[],S=a(e,this.chunkPlan,{id:r,operation:`GPURasterStreamingAccumulator`,invocationCount:p,workgroupSize:64,bindings:[i(`values`,l),i(`parameters`,d),...u?[i(`mask`,u)]:[],...v?[i(`slotIndices`,v)]:[],i(`counts`,f.counts,!0),i(`sums`,f.sums,!0),...f.moments?[i(`moments`,f.moments,!0)]:[],...f.extrema?[i(`extrema`,f.extrema,!0)]:[]],declarations:`${y}
${c}
${f.moments?s:``}
${O(`sums`)}
${f.moments?O(`moments`):``}`,body:`let unitExponent = i32(parameters[parametersOffset + 2u]);
let momentUnitExponent = i32(parameters[parametersOffset + 3u]);
if (parameters[parametersOffset] != 0.0) {
  for (var slot = 0u; slot < ${o}u; slot++) {
    let entry = index * ${o}u + slot;
    counts[countsOffset + entry] = 0u;
    storeSums(entry, vec3<u32>(0u));
    ${f.moments?`storeMoments(entry, vec3<u32>(0u));`:``}
    ${f.extrema?`extrema[extremaOffset + 2u * entry] = 3.402823466e38; extrema[extremaOffset + 2u * entry + 1u] = -3.402823466e38;`:``}
  }
}
let activeSliceCount = u32(clamp(parameters[parametersOffset + 1u], 0.0, ${m}.0));
for (var slice = 0u; slice < activeSliceCount; slice++) {
  let source = index * ${m}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${u?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
  if (abs(value) > parameters[parametersOffset + 4u]) { continue; }
  let slot = ${b};
  if (slot >= ${o}u) { continue; }
  let entry = index * ${o}u + slot;
  let priorCount = counts[countsOffset + entry];
  if (priorCount == ${V}u) { continue; }
  counts[countsOffset + entry] = priorCount + 1u;
  let priorSum = loadSums(entry);
  let sum = addFixedPoint(priorSum, quantizeFixedPoint(value, unitExponent));
  storeSums(entry, sum);
  ${f.moments?`let momentIncrement = getFixedPointMomentIncrement(priorSum, priorCount, value, unitExponent, momentUnitExponent);
  storeMoments(entry, addFixedPoint(loadMoments(entry), momentIncrement));`:``}
  ${f.extrema?`extrema[extremaOffset + 2u * entry] = min(extrema[extremaOffset + 2u * entry], value);
  extrema[extremaOffset + 2u * entry + 1u] = max(extrema[extremaOffset + 2u * entry + 1u], value);`:``}
}`});return[..._?[_.node]:[],...x,...S]}};export{U as a,N as c,M as d,P as f,O as h,G as i,F as l,k as m,K as n,R as o,I as p,W as r,z as s,B as t,j as u};