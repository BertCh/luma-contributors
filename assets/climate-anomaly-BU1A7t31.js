import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,t as i}from"./raster-time-series-chunks-iSY6cphH.js";import{T as a,_ as o,v as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as c,t as l}from"./raster-kernel-utils-DFXVd3el.js";import{a as u,h as d,n as f,o as p,s as m}from"./gpu-raster-streaming-accumulator-BVYYsgHi.js";import{r as h}from"./fixed-point-accumulator-UHrsJ1AF.js";import{n as g}from"./construction-snapshot-DoJVhTks.js";import{n as _}from"./uint64-wgsl-j3I60ZlC.js";import{c as v,r as y}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{n as b}from"./define-run-CmSjKmXo.js";import{p as x}from"./inputs-whB07slW.js";import{a as S,c as C}from"./pointer-overlay-BrluZLp7.js";import{zs as w}from"./entry-preview-BpX85BBF.js";import{r as T,t as E}from"./acquisitions-DNu4xV9j.js";import{a as D,i as O,n as k,t as A}from"./panel-lHgDcAzn.js";var j=`
${_}

fn climateScale(fraction: f32, power: i32) -> f32 {
  let originalBits = bitcast<u32>(fraction);
  let magnitudeBits = originalBits & 0x7fffffffu;
  if (magnitudeBits == 0u || magnitudeBits >= 0x7f800000u) { return fraction; }
  var normalFraction = fraction;
  var adjustment = 0;
  if (magnitudeBits < 0x00800000u) {
    normalFraction = ldexp(fraction, 24);
    adjustment = -24;
  }
  let basePower = i32((bitcast<u32>(normalFraction) >> 23u) & 255u) - 127;
  let finalPower = basePower + adjustment + power;
  if (finalPower > 127) { return bitcast<f32>((originalBits & 0x80000000u) | 0x7f800000u); }
  if (finalPower < -150) { return bitcast<f32>(originalBits & 0x80000000u); }
  let normalizedFraction = ldexp(normalFraction, -basePower);
  // Each ldexp exponent stays in WGSL's defined range, including large finite queries.
  if (finalPower < -126) { return ldexp(ldexp(normalizedFraction, finalPower + 126), -126); }
  return ldexp(normalizedFraction, finalPower);
}

fn climateLeadingBit(magnitude: vec3<u32>) -> i32 {
  if (magnitude.z != 0u) { return 64i + i32(firstLeadingBit(magnitude.z)); }
  if (magnitude.y != 0u) { return 32i + i32(firstLeadingBit(magnitude.y)); }
  if (magnitude.x != 0u) { return i32(firstLeadingBit(magnitude.x)); }
  return -1i;
}

fn climateMean(sum: vec3<u32>, divisor: u32, unit: i32) -> f32 {
  let sign = sum.z & 0x80000000u;
  let magnitude = select(sum, negateFixedPoint(sum), sign != 0u);
  let numeratorLeading = climateLeadingBit(magnitude);
  if (numeratorLeading < 0) { return 0.0; }

  let divisorLeading = i32(firstLeadingBit(divisor));
  let quotientStart = i32(numeratorLeading - divisorLeading);
  // Load the numerator prefix above the first possible quotient bit. It is always < divisor.
  var remainder = 0u;
  if (quotientStart < 0) {
    remainder = magnitude.x << u32(-quotientStart - 1);
  } else if (divisorLeading != 0) {
    remainder = shiftFixedPointRight(magnitude, u32(quotientStart + 1));
  }

  // The first bit may be zero. 26 steps keep all 24 significant bits plus a rounding bit.
  const quotientDigits = 26i;
  var quotient = 0u;
  for (var digit = 0i; digit < quotientDigits; digit++) {
    let position = i32(quotientStart - digit);
    var incoming = 0u;
    if (position >= 0) { incoming = getFixedPointBit(magnitude, u32(position)); }
    let overflow = remainder >> 31u;
    remainder = (remainder << 1u) | incoming;
    quotient = quotient << 1u;
    if (overflow != 0u || remainder >= divisor) {
      remainder = remainder - divisor;
      quotient = quotient | 1u;
    }
  }
  let lastPosition = i32(quotientStart - (quotientDigits - 1i));
  var sticky = remainder != 0u;
  if (lastPosition > 0) {
    sticky = sticky || hasFixedPointBitsBelow(magnitude, u32(lastPosition));
  }

  // Round once, directly to the normal significand or the subnormal quantum (2^-149).
  let digitPower = i32(unit + lastPosition);
  let significandShift = select(1i, 2i, quotient >= 0x2000000u);
  let subnormalShift = i32(-149i - digitPower);
  let roundingShift = max(significandShift, i32(subnormalShift));
  if (roundingShift > quotientDigits) { return bitcast<f32>(sign); }
  let roundBit = 1u << (u32(roundingShift) - 1u);
  let discarded = quotient & ((roundBit << 1u) - 1u);
  var rounded = quotient >> u32(roundingShift);
  if (discarded > roundBit || (discarded == roundBit && (sticky || (rounded & 1u) != 0u))) {
    rounded = rounded + 1u;
  }
  if (i32(subnormalShift) >= significandShift && rounded <= 0x800000u) {
    return bitcast<f32>(sign | rounded);
  }
  // Add the 23 significand bits and the 127 exponent bias, plus any rounding carry.
  let biasedExponent = u32(digitPower + roundingShift + 150i) +
    select(0u, 1u, rounded == 0x1000000u);
  if (biasedExponent >= 255u) { return bitcast<f32>(sign | 0x7f800000u); }
  return bitcast<f32>(sign | (biasedExponent << 23u) | (rounded & 0x7fffffu));
}

fn climateResidual(retainedSum: vec3<u32>, observationCount: u32, query: f32,
  encodingUnit: i32) -> vec2<f32> {
  let queryBits = bitcast<u32>(query);
  let exponentBits = (queryBits >> 23u) & 255u;
  let queryExponent = i32(exponentBits) - 126;
  let queryNegative = (queryBits >> 31u) != 0u;
  let unitShift = select(-149, i32(exponentBits) - 150, exponentBits != 0u) - encodingUnit;
  var querySignificand = (queryBits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
  if (unitShift < 0) {
    // Only sub-unit bits need rounding. The rounded significand still fits one word.
    let roundedQuery = quantizeFixedPoint(bitcast<f32>(queryBits & 0x7fffffffu), encodingUnit);
    querySignificand = roundedQuery.x;
  }
  let product = multiplyUint32Wide(querySignificand, observationCount);
  let shift = max(unitShift, 0);
  let leadingProduct = climateLeadingBit(vec3<u32>(product.y, product.x, 0u));
  let leadingEncoded = leadingProduct + shift;
  let isSignedMinimum = queryNegative && leadingEncoded == 95 &&
    countOneBits(product.x) + countOneBits(product.y) == 1u;
  if (leadingProduct >= 0 && leadingEncoded >= 95 && !isSignedMinimum) {
    // A query need not obey the producer's bound. Scale when the actual product cannot fit.
    let commonExponent = max(queryExponent, encodingUnit + 95);
    let scaledMean = climateMean(retainedSum, observationCount, i32(encodingUnit - commonExponent));
    let centered = climateScale(query, -commonExponent) - scaledMean;
    return vec2<f32>(centered, f32(commonExponent));
  }
  let retainedNegative = (retainedSum.z >> 31u) != 0u;
  var multipliedQuery = vec3<u32>(0u);
  if (product.y != 0u) {
    multipliedQuery = shiftFixedPointLeft(product.y, u32(shift));
  }
  if (product.x != 0u) {
    multipliedQuery = multipliedQuery | shiftFixedPointLeft(product.x, u32(shift) + 32u);
  }
  let retainedMagnitude = select(retainedSum, negateFixedPoint(retainedSum), retainedNegative);
  var residualMagnitude = addFixedPoint(multipliedQuery, retainedMagnitude);
  var residualNegative = queryNegative;
  if (queryNegative == retainedNegative) {
    let signedDifference = addFixedPoint(multipliedQuery, negateFixedPoint(retainedMagnitude));
    let differenceNegative = (signedDifference.z >> 31u) != 0u;
    residualMagnitude = select(signedDifference, negateFixedPoint(signedDifference), differenceNegative);
    residualNegative = queryNegative != differenceNegative;
  }
  let leading = climateLeadingBit(residualMagnitude);
  if (leading < 0) { return vec2<f32>(0.0); }
  var normalized = 0.0;
  if (leading == 95) {
    // Preserve unsigned bit 95 and a sticky low bit before signed conversion.
    let halfMagnitude = vec3<u32>((residualMagnitude.x >> 1u) | (residualMagnitude.y << 31u) | (residualMagnitude.x & 1u),
      (residualMagnitude.y >> 1u) | (residualMagnitude.z << 31u), residualMagnitude.z >> 1u);
    normalized = getFixedPointFloat(halfMagnitude, 1 - leading);
  } else { normalized = getFixedPointFloat(residualMagnitude, -leading); }
  return vec2<f32>(select(normalized, -normalized, residualNegative) / f32(observationCount),
    f32(encodingUnit + leading));
}
`,M=class{props;id;estimatedCommandNodeCount;chunkProps;constructor(n){this.props=n;let i=g(n,[`id`,`cellCount`,`slotCount`,`state`,`accumulatorParameters`,`chunkSliceCount`,`values`,`slotIndices`,`dateAxis`,`dateSlots`,`standardized`,`output`]),c=i.id??`raster-climate-anomaly`,l=i.dateAxis===void 0?void 0:y(c,i.dateAxis),u=i.dateSlots===void 0?void 0:p(c,i.dateSlots),d=Object.freeze({...i,dateAxis:l,dateSlots:u,state:g(i.state,[`counts`,`sums`,`moments`,`status`]),output:i.output&&g(i.output,[`climatologyMean`,`standardDeviation`,`anomaly`])});this.props=d,e(d.id??`raster-climate-anomaly`,d.output!==null&&typeof d.output==`object`,`output must be a required map; received ${d.output}`),a(d.id??`raster-climate-anomaly`,d,{"state.counts":{required:!0,viewType:`either`,formats:[`uint32`]},"state.sums":{required:!0,viewType:`either`,formats:[`uint32`]},"state.moments":{required:!1,viewType:`either`,formats:[`uint32`]},"state.status":{required:!1,viewType:`either`,formats:[`uint32`]},accumulatorParameters:{required:!0,viewType:`data`,formats:[`float32`]},values:{required:!1,viewType:`either`,formats:[`float32`]},slotIndices:{required:!1,viewType:`data`,formats:[`uint32`]},"output.climatologyMean":{required:!1,viewType:`either`,formats:[`float32`]},"output.standardDeviation":{required:!1,viewType:`either`,formats:[`float32`]},"output.anomaly":{required:!1,viewType:`either`,formats:[`float32`]}}),this.id=c;let{cellCount:f,slotCount:m,state:h,output:_,standardized:b}=d;o(c,`cellCount`,f),o(c,`slotCount`,m,1,366),o(c,`cellCount times slotCount`,f*m),e(c,d.accumulatorParameters.length>=5,`accumulatorParameters must hold 5 entries`),e(c,!!(_.climatologyMean||_.standardDeviation||_.anomaly),`output needs at least one of climatologyMean, standardDeviation or anomaly`),e(c,!!l==!!u&&(!l||d.slotIndices===void 0),`dateAxis and dateSlots must be supplied together and exclude slotIndices`),e(c,!l||!!_.anomaly,`dateAxis requires output.anomaly`);let x=f*m;if(e(c,!h.status||h.status.length>=x,`state.status must hold at least cellCount times slotCount (${x}) entries; received ${h.status?.length}`),e(c,h.counts.length>=x&&h.sums.length>=x*3,`state.counts and state.sums must hold cellCount times slotCount entries (sums three times that)`),e(c,!(_.standardDeviation||b)||!!h.moments&&h.moments.length>=x*3,`state.moments with three entries per slot is required for standardDeviation or standardized anomalies`),e(c,(!_.climatologyMean||_.climatologyMean.length>=x)&&(!_.standardDeviation||_.standardDeviation.length>=x),`output.climatologyMean and output.standardDeviation must hold cellCount times slotCount entries`),_.anomaly){let t=d.chunkSliceCount??0;o(c,`chunkSliceCount`,t,1,256),l&&v(c,l,t),e(c,!!d.values&&d.values.length>=f*t&&(!!u||!!d.slotIndices&&d.slotIndices.length>=t)&&_.anomaly.length>=f*t,`output.anomaly requires values per cell and slice, and slotIndices or dateAxis per slice`)}if(this.chunkProps=r(c,d,{"state.counts":d.slotCount,"state.sums":d.slotCount*3,"state.moments":d.slotCount*3,"state.status":d.slotCount,values:d.chunkSliceCount??1,"output.climatologyMean":d.slotCount,"output.standardDeviation":d.slotCount,"output.anomaly":d.chunkSliceCount??1}),this.estimatedCommandNodeCount=this.chunkProps.length*((d.output.climatologyMean||d.output.standardDeviation?1:0)+ +!!d.output.anomaly)+Number(!!u),s(c,this.estimatedCommandNodeCount),l&&u){let e=[l.acquisitionTimes,u.boundaries,u.slotIndices],n=this.getStateInputs(),r=d.values?[...n,d.values]:n;t(c,[...e,...r],this.getOutputs(),[{inputs:e,outputs:[]},{inputs:n,outputs:[..._.climatologyMean?[_.climatologyMean]:[],..._.standardDeviation?[_.standardDeviation]:[]]},{inputs:r,outputs:_.anomaly?[_.anomaly]:[]}])}else t(c,this.getInputs(),this.getOutputs())}getStateInputs(){let{state:e,accumulatorParameters:t}=this.props;return[t,e.counts,e.sums,...e.moments?[e.moments]:[],...e.status?[e.status]:[]]}getInputs(){let{values:e,slotIndices:t,dateAxis:n,dateSlots:r}=this.props;return[...this.getStateInputs(),...e?[e]:[],...t?[t]:[],...n&&r?[n.acquisitionTimes,r.boundaries,r.slotIndices]:[]]}getOutputs(){let{climatologyMean:e,standardDeviation:t,anomaly:n}=this.props.output;return[...e?[e]:[],...t?[t]:[],...n?[n]:[]]}getCommandNodes(e){n(e,this.id,[...this.getInputs(),...this.getOutputs()]);let{dateAxis:t,dateSlots:r,chunkSliceCount:i}=this.props,a=t&&r&&i!==void 0?m(e,this.id,`GPURasterClimateAnomaly`,i,t,r):void 0,o=this.chunkProps.flatMap((t,n)=>this.getChunkCommandNodes(e,{...t,slotIndices:a?.sliceSlots??t.slotIndices,id:`${this.id}-chunk-${n}`}));return a?[a.node,...o]:o}getChunkCommandNodes(e,t){let n=t.id,{cellCount:r,slotCount:a,state:o,output:s,values:u,slotIndices:f}=t,p=[],m=[c(`accumulatorParameters`,t.accumulatorParameters),c(`counts`,o.counts),c(`sums`,o.sums),...o.moments?[c(`moments`,o.moments)]:[],...o.status?[c(`stateStatus`,o.status)]:[]],g=`${l}
${h}
${j}
${d(`sums`,!1)}
${o.moments?d(`moments`,!1):``}
fn slotMean(entry: u32) -> f32 {
  ${o.status?`if (stateStatus[stateStatusOffset + entry] != 0u) { return missing(); }`:``}
  let count = counts[countsOffset + entry];
  if (count == 0u) { return missing(); }
  let sumUnit = i32(accumulatorParameters[accumulatorParametersOffset + 2u]);
  return climateMean(loadSums(entry), count, sumUnit);
}
${o.moments?`fn slotDeviationScale(entry: u32) -> vec2<f32> {
  ${o.status?`if (stateStatus[stateStatusOffset + entry] != 0u) { return vec2<f32>(missing(), 0.0); }`:``}
  let count = counts[countsOffset + entry];
  if (count < 2u) { return vec2<f32>(missing(), 0.0); }
  let momentUnit = i32(accumulatorParameters[accumulatorParametersOffset + 3u]);
  let halfExponent = momentUnit / 2;
  let scaledMoment = getFixedPointFloat(loadMoments(entry), momentUnit - 2 * halfExponent);
  return vec2<f32>(sqrt(max(scaledMoment / f32(count - 1u), 0.0)), f32(halfExponent));
}
fn slotStandardDeviation(entry: u32) -> f32 {
  let deviationScale = slotDeviationScale(entry);
  return climateScale(deviationScale.x, i32(deviationScale.y));
}`:``}
${s.anomaly?`fn slotDifference(entry: u32, queryValue: f32) -> vec2<f32> {
  ${o.status?`if (stateStatus[stateStatusOffset + entry] != 0u) { return vec2<f32>(missing(), 0.0); }`:``}
  let count = counts[countsOffset + entry];
  if (count == 0u) { return vec2<f32>(missing(), 0.0); }
  return climateResidual(loadSums(entry), count, queryValue,
    i32(accumulatorParameters[accumulatorParametersOffset + 2u]));
}`:``}`;if((s.climatologyMean||s.standardDeviation)&&p.push(i(e,{id:`${n}-climatology`,operation:`GPURasterClimateAnomaly`,variant:`climatology`,invocationCount:r*a,workgroupSize:64,bindings:[...m,...s.climatologyMean?[c(`climatologyMean`,s.climatologyMean,!0)]:[],...s.standardDeviation?[c(`standardDeviation`,s.standardDeviation,!0)]:[]],declarations:g,body:`${s.climatologyMean?`climatologyMean[climatologyMeanOffset + index] = slotMean(index);`:``}
${s.standardDeviation?`standardDeviation[standardDeviationOffset + index] = slotStandardDeviation(index);`:``}`})),s.anomaly){let o=t.chunkSliceCount;p.push(i(e,{id:`${n}-anomaly`,operation:`GPURasterClimateAnomaly`,variant:`anomaly`,invocationCount:r*o,workgroupSize:64,bindings:[...m,c(`values`,u),c(`slotIndices`,f),c(`anomalyOut`,s.anomaly,!0)],declarations:g,body:`let cell = index / ${o}u;
let slice = index % ${o}u;
let value = values[valuesOffset + index];
let slot = slotIndices[slotIndicesOffset + slice];
var result = missing();
if (finite(value) && slot < ${a}u) {
  let entry = cell * ${a}u + slot;
  let difference = slotDifference(entry, value);
  ${t.standardized?`let deviation = slotDeviationScale(entry);
  if (deviation.x > 0.0) { result = climateScale(difference.x / deviation.x, i32(difference.y - deviation.y)); }`:`result = climateScale(difference.x, i32(difference.y));`}
}
anomalyOut[anomalyOutOffset + index] = result;`}))}return p}},N=[.03,.03,.97,.22],P=[.06,.06,.94,.2],F=[-.5,.1];async function I(e){return{...await T(e.aspect,x(e,65536,180),e.reportInputProgress),panel:A(e.world,[N]),meansByBaseline:new Map}}function L(e,t){let{cellCount:n,sliceCount:r,observations:i,meansByBaseline:a}=e,o=a.get(t);if(o)return o;let s=new Float64Array(r),c=new Float64Array(r);for(let e=0;e<n;e++){let n=0,a=0;for(let o=0;o<t;o++){let t=i[e*r+o];Number.isFinite(t)&&(n+=t,a++)}if(a!==0)for(let t=0;t<r;t++){let o=i[e*r+t];Number.isFinite(o)&&(s[t]+=o-n/a,c[t]++)}}let l=Float32Array.from(s,(e,t)=>c[t]?e/c[t]:0);return a.set(t,l),l}var R=b({parameters:w,rebuildOn:[`standardized`],buildCache:2,caption:`Real Dixie NDVI scenes in; one scene against the pre-fire baseline out.`,createInputs:I,build(e,t,n){let{cellCount:r,sliceCount:i}=t,a={counts:e.allocate(`state-counts`,`uint32`,r),sums:e.allocate(`state-sums`,`uint32`,r*3),moments:e.allocate(`state-moments`,`uint32`,r*3)},o=e.allocate(`accumulator-parameters`,`float32`,5);e.graph.add(new f({id:`baseline`,cellCount:r,chunkSliceCount:i,slotCount:1,values:e.upload(`baseline-values`,`float32`,t.observations).view,slotIndices:e.upload(`baseline-slots`,`uint32`,new Uint32Array(i)).view,parameters:o.view,state:{counts:a.counts.view,sums:a.sums.view,moments:a.moments.view}}));let s=e.allocate(`evaluated`,`float32`,r),c=e.upload(`evaluated-slot`,`uint32`,Uint32Array.of(0)),l=e.allocate(`anomaly`,`float32`,r),d=e.allocate(`climatology-mean`,`float32`,r);e.graph.add(new M({cellCount:r,slotCount:1,state:{counts:a.counts.view,sums:a.sums.view,moments:a.moments.view},accumulatorParameters:o.view,chunkSliceCount:1,values:s.view,slotIndices:c.view,standardized:n.standardized===1,output:{anomaly:l.view,climatologyMean:d.view}}));let p=e.allocate(`strip`,`float32`,i);return{outputs:{anomaly:l,strip:p,panel:D(e,t.panel)},update:e=>{o.write(u({reset:!0,activeSliceCount:Math.round(e.activeSliceCount),maximumValueMagnitude:1},i));let n=Math.round(e.scene);s.write(Float32Array.from({length:r},(e,r)=>t.observations[r*i+n])),p.write(L(t,Math.round(e.activeSliceCount)))}}},interaction:S(w,{kind:`time`,hint:`scrub the scene`,x:`scene`,decorate:(e,t,{inputs:n,world:r})=>{let i=Math.round(e.scene),a=Math.round(e.activeSliceCount),o=L(n,a)[i],s=r.width*(P[0]+(i+.5)/n.sliceCount*(P[2]-P[0]));return{glyphs:[{shape:`line`,from:[s,r.height*P[1]],to:[s,r.height*P[3]],dashed:!1}],readout:`${E[i]} vs first ${a} scenes · mean NDVI anomaly ${C(o,2)}${e.standardized===1?` · map in z-scores`:``}`}}}),draw:({inputs:e,outputs:t,values:n,theme:r})=>[{layer:`raster`,values:t.anomaly,columns:e.columns,rows:e.rows,ramp:`diverging`,range:n.standardized===1?[-6,6]:[-.6,.6]},...k(t.panel,r),{layer:`chart`,kind:`bars`,values:t.strip,range:F,rectangle:P,color:O(r.categories[0])}]});export{R as default};