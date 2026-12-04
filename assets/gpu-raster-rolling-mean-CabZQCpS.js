import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{T as o,_ as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as c}from"./raster-kernel-utils-DFXVd3el.js";import{n as l}from"./construction-snapshot-DoJVhTks.js";import{c as u,r as d}from"./fixed-point-accumulator-UHrsJ1AF.js";import{r as f}from"./wgsl-common-BKrfDSni.js";import{t as p}from"./finite-mean-wgsl-BLGvSKXq.js";import{a as m,c as h,n as g,r as _}from"./raster-irregular-date-axis-Bqk9QQVS.js";var v=63,y=class{id;props;chunkPlan;estimatedCommandNodeCount;constructor(n){let i=l(n,[`id`,`cellCount`,`chunkSliceCount`,`windowLength`,`regularAccumulation`,`dateAxis`,`timeRing`,`values`,`mask`,`parameters`,`ring`,`seenCount`,`output`]),a=i.id??`raster-rolling-mean`;this.id=a;let{regularAccumulation:c}=i;e(a,c===void 0||c===`float32`||c===`fixed-point`,`regularAccumulation must be 'float32' or 'fixed-point'`),e(a,c===void 0||i.dateAxis===void 0,`regularAccumulation must be omitted with dateAxis`);let u=i.dateAxis===void 0?void 0:_(a,i.dateAxis);if(n=Object.freeze({...i,dateAxis:u}),this.props=n,o(a,n,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[u?`uint32`:`float32`]},ring:{required:!0,viewType:`either`,formats:[`float32`]},timeRing:{required:!1,viewType:`either`,formats:[`uint32`]},seenCount:{required:!0,viewType:`either`,formats:[`uint32`]},output:{required:!0,viewType:`either`,formats:[`float32`]}}),s(a,`cellCount`,n.cellCount),s(a,`chunkSliceCount`,n.chunkSliceCount,1,256),s(a,`windowLength`,n.windowLength,1,128),e(a,u!==void 0||n.timeRing===void 0,`timeRing requires dateAxis`),u){h(a,u,n.chunkSliceCount);let{timeRing:t}=n,r=2*n.cellCount*n.windowLength;s(a,`timeRing required word count`,r),e(a,t!==void 0&&t.length>=r,`timeRing must hold two uint32 words per cell and ring entry`)}let d=n.cellCount*n.chunkSliceCount;s(a,`cellCount times chunkSliceCount`,d),e(a,n.values.length>=d&&(!n.mask||n.mask.length>=d)&&n.output.length>=d,`values, mask and output must hold cellCount times chunkSliceCount entries`),e(a,n.ring.length>=n.cellCount*n.windowLength&&n.seenCount.length>=n.cellCount,`ring must hold cellCount times windowLength entries and seenCount one entry per cell`);let f=u?4:5;e(a,n.parameters.length>=f,`parameters must hold ${f} entries`),this.chunkPlan=r(this.id,n.cellCount,{values:{view:n.values,entriesPerCell:n.chunkSliceCount},mask:{view:n.mask,entriesPerCell:n.chunkSliceCount},ring:{view:n.ring,entriesPerCell:n.windowLength},timeRing:{view:n.timeRing,entriesPerCell:2*n.windowLength},seenCount:{view:n.seenCount,entriesPerCell:1},output:{view:n.output,entriesPerCell:n.chunkSliceCount}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount,t(this.id,this.getInputs(),this.getOutputs(),this.chunkPlan)}getInputs(){let{values:e,mask:t,parameters:n,dateAxis:r}=this.props;return[e,n,...t?[t]:[],...r?[r.acquisitionTimes]:[]]}getOutputs(){let{ring:e,seenCount:t,output:n,timeRing:r}=this.props;return[e,t,n,...r?[r]:[]]}getCommandNodes(e){let{props:t,id:r}=this,{chunkSliceCount:o,windowLength:s,values:l,mask:h,parameters:_,dateAxis:y,timeRing:b}=t;n(r,e,this.getInputs(),this.getOutputs());let x=t.regularAccumulation===`fixed-point`,S=Math.ceil(Math.log2(s));return a(e,this.chunkPlan,{id:r,operation:`GPURasterRollingMean`,invocationCount:t.cellCount,workgroupSize:64,bindings:[i(`values`,l),i(`parameters`,_),...h?[i(`mask`,h)]:[],...y?[m(y)]:[],...b?[i(`timeRing`,b,!0)]:[],i(`ring`,t.ring,!0),i(`seenCount`,t.seenCount,!0),i(`rolling`,t.output,!0)],declarations:y?`${c}
${d}
${g}
fn inTrailingWindow(date: vec2<u32>, ringEntry: u32, duration: vec2<u32>) -> bool {
  let word = timeRingOffset + 2u * ringEntry;
  let elapsed = timeWordsSubtract(date, vec2<u32>(timeRing[word], timeRing[word + 1u]));
  return elapsed.y < duration.y || (elapsed.y == duration.y && elapsed.x < duration.x);
}`:x?`${c}
${f}
${d}
${p}`:c,body:`var seen = seenCount[seenCountOffset + index];
${y?`if (parameters[parametersOffset] != 0u) { seen = 0u; }
let activeSliceCount = min(parameters[parametersOffset + 1u], ${o}u);
let duration = vec2<u32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
let validDuration = any(duration != vec2<u32>(0u)) && !timeWordsIsNegative(duration);`:`if (parameters[parametersOffset] != 0.0) { seen = 0u; }
let activeSliceCount = u32(clamp(parameters[parametersOffset + 1u], 0.0, ${o}.0));`}
for (var slice = 0u; slice < ${o}u; slice++) {
  if (slice >= activeSliceCount) { rolling[rollingOffset + index * ${o}u + slice] = missing(); continue; }
  let source = index * ${o}u + slice;
  var value = values[valuesOffset + source];
  if (!finite(value) ${h?`|| mask[maskOffset + source] == 0u`:``}) { value = missing(); }
  ${y?`
  if (seen == 0xffffffffu) { rolling[rollingOffset + source] = missing(); continue; }
  let date = rasterAxisWords(slice);
  let ringBase = index * ${s}u;
  let writeSlot = seen % ${s}u;
  let writeEntry = ringBase + writeSlot;
  var reachedBoundary = false;
  if (seen >= ${s}u) {
    // The displaced timestamp is the latest one outside the retained history.
    reachedBoundary = !inTrailingWindow(date, writeEntry, duration);
  }
  let word = timeRingOffset + 2u * writeEntry;
  timeRing[word] = date.x;
  timeRing[word + 1u] = date.y;
  ring[ringOffset + writeEntry] = value;
  seen++;
  var maximumBits = 0u;
  var minimumNonzeroBits = 0x7f7fffffu;
  var validCount = 0u;
  var complete = true;
  for (var age = 0u; age < ${s}u; age++) {
    if (age == seen) { break; }
    let entry = ringBase + (writeSlot + ${s}u - age) % ${s}u;
    if (!inTrailingWindow(date, entry, duration)) { reachedBoundary = true; break; }
    let observation = ring[ringOffset + entry];
    if (!finite(observation)) { complete = false; break; }
    let magnitudeBits = bitcast<u32>(observation) & 0x7fffffffu;
    maximumBits = max(maximumBits, magnitudeBits);
    if (magnitudeBits > 0u) { minimumNonzeroBits = min(minimumNonzeroBits, magnitudeBits); }
    validCount++;
  }
  var mean = missing();
  let magnitude = bitcast<f32>(maximumBits);
  let maximumExponent = getFixedPointExponentBits(magnitude);
  let minimumExponent = getFixedPointExponentBits(bitcast<f32>(minimumNonzeroBits));
  let supportedRange = maximumBits == 0u || maximumExponent <= minimumExponent + ${v}u;
  if (validDuration && reachedBoundary && complete && validCount > 0u && supportedRange) {
    let unitExponent = getFixedPointUnitExponent(maximumExponent, ${u(s)}u);
    var total = vec3<u32>(0u);
    for (var age = 0u; age < ${s}u; age++) {
      if (age == validCount) { break; }
      let entry = ringBase + (writeSlot + ${s}u - age) % ${s}u;
      total = addFixedPoint(total, quantizeFixedPoint(ring[ringOffset + entry], unitExponent));
    }
    // Rescale before float conversion, so a finite mean can survive a sum above float32 range.
    let scaled = getFixedPointFloat(total, unitExponent - ${S}i);
    mean = clamp(scaled * (${2**S}.0 / f32(validCount)), -magnitude, magnitude);
  }
  `:x?`let ringBase = ringOffset + index * ${s}u;
  ring[ringBase + seen % ${s}u] = value;
  seen++;
  var mean = missing();
  if (seen >= ${s}u) {
    var maximumExponent = 0u;
    var complete = true;
    for (var entry = 0u; entry < ${s}u; entry++) {
      let observation = ring[ringBase + entry];
      if (!finite(observation)) { complete = false; break; }
      maximumExponent = max(maximumExponent, getFixedPointExponentBits(observation));
    }
    if (complete) {
      let unitExponent = getFixedPointUnitExponent(maximumExponent, ${u(s)}u);
      var total = vec3<u32>(0u);
      for (var entry = 0u; entry < ${s}u; entry++) {
        total = addFixedPoint(total, quantizeFixedPoint(ring[ringBase + entry], unitExponent));
      }
      mean = getFiniteFixedPointMean(total, unitExponent, ${s}u);
    }
  }`:`ring[ringOffset + index * ${s}u + seen % ${s}u] = value;
  seen++;
  var mean = missing();
  if (seen >= ${s}u) {
    var total = 0.0;
    var complete = true;
    for (var entry = 0u; entry < ${s}u; entry++) {
      let observation = ring[ringOffset + index * ${s}u + entry];
      if (!finite(observation)) { complete = false; break; }
      total += observation;
    }
    if (complete) { mean = total / ${s}.0; }
  }`}
  rolling[rollingOffset + index * ${o}u + slice] = mean;
}
seenCount[seenCountOffset + index] = seen;`})}};export{y as t};