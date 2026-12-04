import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{a as n,i as r}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as i,M as a,N as o,O as s,P as c,_ as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as m}from"./binary-search-wgsl-KqEjkes6.js";import{r as h}from"./fixed-point-accumulator-UHrsJ1AF.js";import{n as g}from"./uint64-wgsl-j3I60ZlC.js";import{r as _}from"./wgsl-common-BKrfDSni.js";import{m as v,n as y,o as b,s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";var S=`GPUEnsembleFold`,C=65535,w=32767,T=64,E=16,D=4294967294,O=-62,k=48,ee=2**-18,te=2**-126,A=2**24,j={histogramMaximumKey:0,normalizedMinimum:1,normalizedBinWidth:2,histogramScaleExponent:3,momentMinimumKey:4,momentMaximumKey:5,momentOrigin:6,momentUnit:7,histogramEdges:8};function M(e){return P(`ensemble-fold`,e).lengths}function N(n,r){let i=`ensemble-fold`,{binCount:a,thresholdCount:o,lengths:s}=P(i,n);e(i,!!r,`settings must supply the numeric ensemble parameters`);let{histogramRange:c,momentUnitExponent:u,momentOrigin:d=0,thresholds:f}=t(r,[`histogramRange`,`momentUnitExponent`,`momentOrigin`,`thresholds`]);l(i,`settings.momentUnitExponent`,u,O,k),p(i,`settings.momentOrigin`,d),e(i,Array.isArray(c)&&c.length===2,`settings.histogramRange must contain two endpoints`);let m=c[0],h=c[1];p(i,`settings.histogramRange[0]`,m),p(i,`settings.histogramRange[1]`,h);let g=Math.fround(m)||0,_=Math.fround(h)||0;e(i,g<_,`settings.histogramRange must be strictly increasing in float32`);let v=(_-g)/a,y=Math.max(Math.abs(g),Math.abs(_)),b=Math.max(te,y*ee);e(i,v>=b,`settings.histogramRange needs bin width >= ${b} for float32 percentile precision`);let x=Math.floor(Math.log2(y)),S=2**x,C=Math.fround(d)||0,T=2**u,E=w*T;e(i,(f?.length??0)===o,`settings.thresholds must have ${o} entries, matching configuration.thresholdCount`);let D=Array.from({length:o},(e,t)=>f?.[t]),A=new Set,M=D.map((n,r)=>{let a=`settings.thresholds[${r}]`;e(i,!!n&&typeof n==`object`,`${a} must supply a named threshold`);let{name:o,value:s}=t(n,[`name`,`value`]);return e(i,typeof o==`string`&&o.trim().length>0&&!A.has(o),`${a}.name must be nonempty and unique`),A.add(o),e(i,Number.isFinite(s),`${a}.value must be a finite number`),R(z(s))}),N=new Uint32Array(s.parameters);N[j.histogramMaximumKey]=R(_),N[j.normalizedMinimum]=L(g/S),N[j.normalizedBinWidth]=L(v/S),N[j.histogramScaleExponent]=x,N[j.momentMinimumKey]=R(-z(E-C)),N[j.momentMaximumKey]=R(z(C+E)),N[j.momentOrigin]=L(C),N[j.momentUnit]=L(T);for(let e=0;e<a;e++)N[j.histogramEdges+e]=R(g+e*v);return N.set(M,j.histogramEdges+a),N}function ne(t){let n=`ensemble-fold`,r=t.length;return l(n,`percentiles.length`,r,1,16),Uint32Array.from({length:r},(r,i)=>{let a=t[i];return e(n,Number.isFinite(a)&&a>=0&&a<=1,`percentiles[${i}] must be a finite fraction in [0, 1]`),Math.round(a*A)})}function P(n,r){e(n,!!r,`configuration must supply the ensemble schema`);let{cellCount:i,maximumIterations:a,binCount:o,thresholdCount:c}=t(r,[`cellCount`,`maximumIterations`,`binCount`,`thresholdCount`]);l(n,`configuration.cellCount`,i,1,D),l(n,`configuration.maximumIterations`,a,0,C),l(n,`configuration.binCount`,o,1,T),l(n,`configuration.thresholdCount`,c,0,E);let u={moments:i*7,histogram:i*o,exceedanceCounts:i*c,control:3,parameters:j.histogramEdges+o+c};return s(n,`state.moments.length`,u.moments,D),s(n,`state.histogram.length`,u.histogram,D),s(n,`state.exceedanceCounts.length`,u.exceedanceCounts,D),{cellCount:i,maximumIterations:a,binCount:o,thresholdCount:c,lengths:u}}var F=new Float32Array(1),I=new Uint32Array(F.buffer);function L(e){return F[0]=e,I[0]}function R(e){let t=L(e);return t&2147483647?(t^(t>>>31?4294967295:2147483648))>>>0:2147483648}function z(e){let t=Math.fround(e);if(t<=e)return t;let n=L(t);return I[0]=n>>>31?n+1:n-1,F[0]}var B=0,V=1,H=2,U=`
const MOMENT_WORD_COUNT = 7u;
const VALID_COUNT_WORD = 0u;
const SUM_WORD = 1u;
const SQUARED_SUM_LOW_WORD = 2u;
const SQUARED_SUM_HIGH_WORD = 3u;
const MINIMUM_WORD = 4u;
const MAXIMUM_WORD = 5u;
const COVERAGE_WORD = 6u;
const HISTOGRAM_LOSS = 1u;
const MOMENT_LOSS = 2u;
`,W=`
const MISSING_VALUE_BITS = 0x7fc00000u;
fn getEnsembleValueKey(bits: u32) -> u32 {
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn getEnsembleValueBits(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}
`,G=`
fn restoreHistogramKey(normalized: f32, scaleExponent: i32) -> u32 {
  let bits = bitcast<u32>(normalized);
  let normalizedExponent = i32((bits >> 23u) & 255u);
  if (normalizedExponent == 0) { return 0x80000000u; }

  let scaledExponent = normalizedExponent + scaleExponent;
  let fractionBits = bits & 0x7fffffu;
  var magnitudeBits = 0u;
  if (scaledExponent >= 255) {
    // The caller clamps this key back to finite observed extrema without float arithmetic.
    magnitudeBits = 0x7f800000u;
  } else if (scaledExponent > 0) {
    magnitudeBits = (u32(scaledExponent) << 23u) | fractionBits;
  } else if (scaledExponent >= -22) {
    // Restore subnormal output by bits. Truncation costs less than one subnormal ulp.
    magnitudeBits = (0x800000u | fractionBits) >> u32(1 - scaledExponent);
  }
  return getEnsembleValueKey((bits & 0x80000000u) | magnitudeBits);
}
`;function K(e,t,n,r,i){switch(i.phase){case`reset`:return[q(e,t,n,r,i.parameters)];case`fold`:return J(e,t,n,r,i);case`finalize`:{let a=[Y(e,t,n,r,i.output),X(e,t,n,r,i.output)];return r.exceedanceCounts&&i.output.exceedanceProbability&&a.push(re(e,t,n,r,r.exceedanceCounts,i.output.exceedanceProbability)),i.percentileParameters&&i.output.percentiles&&a.push(ie(e,t,n,r,i.percentileParameters,i.output.percentiles)),a.push(ae(e,t,r,i)),a}}}function q(e,t,{lengths:n},r,i){let a=[{name:`moments`,view:r.moments,type:`u32`,access:`read_write`},{name:`histogram`,view:r.histogram,type:`u32`,access:`read_write`},{name:`control`,view:r.control,type:`u32`,access:`read_write`},{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`ensembleParameters`,view:r.parameters,type:`u32`,access:`read_write`}];return r.exceedanceCounts&&a.push({name:`exceedanceCounts`,view:r.exceedanceCounts,type:`u32`,access:`read_write`}),x(e,{id:`${t}-reset`,operation:S,variant:`reset`,bindings:a,invocationCount:Math.max(n.moments,n.histogram,n.exceedanceCounts,n.parameters),declarations:`
override MOMENT_COUNT: u32;
override HISTOGRAM_COUNT: u32;
override PARAMETER_WORD_COUNT: u32;
${r.exceedanceCounts?`override EXCEEDANCE_COUNT: u32;`:``}`,constants:{MOMENT_COUNT:n.moments,HISTOGRAM_COUNT:n.histogram,PARAMETER_WORD_COUNT:n.parameters,...r.exceedanceCounts&&{EXCEEDANCE_COUNT:n.exceedanceCounts}},body:`
  if (index < PARAMETER_WORD_COUNT) {
    ensembleParameters[ensembleParametersOffset + index] = parameters[parametersOffset + index];
  }
  if (index < MOMENT_COUNT) { moments[momentsOffset + index] = 0u; }
  if (index < HISTOGRAM_COUNT) { histogram[histogramOffset + index] = 0u; }
  ${r.exceedanceCounts?`if (index < EXCEEDANCE_COUNT) { exceedanceCounts[exceedanceCountsOffset + index] = 0u; }`:``}
  if (index < 3u) { control[controlOffset + index] = 0u; }
`})}function J(e,t,n,r,{values:i,mask:a}){let{cellCount:o,binCount:s,thresholdCount:c}=n,l=[{name:`values`,view:i,type:`u32`,access:`read`},{name:`ensembleParameters`,view:r.parameters,type:`u32`,access:`read`},{name:`moments`,view:r.moments,type:`u32`,access:`read_write`},{name:`histogram`,view:r.histogram,type:`u32`,access:`read_write`},{name:`control`,view:r.control,type:`atomic<u32>`,access:`read_write`}];a&&l.push({name:`mask`,view:a,type:`u32`,access:`read`}),r.exceedanceCounts&&l.push({name:`exceedanceCounts`,view:r.exceedanceCounts,type:`u32`,access:`read_write`});let u={id:`${t}-fold`,operation:S,bindings:l,invocationCount:o},d=v(e,u),f=b(e,{id:`${t}-accepted-scenario`,operation:S,shapes:[[o,d.workgroupSize]]});return[x(e,{id:`${t}-reserve`,operation:S,variant:`reserve-scenario`,bindings:[{name:`control`,view:r.control,type:`u32`,access:`read_write`},f.binding],invocationCount:1,declarations:`override MAXIMUM_ITERATIONS: u32;`,constants:{MAXIMUM_ITERATIONS:n.maximumIterations},body:`
  let countAddress = controlOffset + ${B}u;
  let scenarioCount = control[countAddress];
  if (scenarioCount >= MAXIMUM_ITERATIONS) {
    control[controlOffset + ${V}u] = 1u;
    ${f.disarmWGSL}
    return;
  }
  control[countAddress] = scenarioCount + 1u;
  ${f.armWGSL}
`}),y(e,{...u,variant:`fold-scenario`,...f.getGate(0),declarations:`
${U}
${g}
${h}
${W}
${m(`ensembleParameters`,`u32`,`HistogramEdge`)}
const BIN_COUNT = ${s}u;
const THRESHOLD_COUNT = ${c}u;
const HISTOGRAM_EDGE_WORD = ${j.histogramEdges}u;
const MAXIMUM_QUANTIZED_VALUE = ${w}i;
`,body:`
  ${a?`if (mask[maskOffset + index] == 0u) { return; }`:``}
  let valueBits = values[valuesOffset + index];
  if ((valueBits & 0x7f800000u) == 0x7f800000u) { return; }
  let key = getEnsembleValueKey(valueBits);

  let base = momentsOffset + index * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  moments[base + VALID_COUNT_WORD] = count + 1u;
  moments[base + MINIMUM_WORD] = select(min(moments[base + MINIMUM_WORD], key), key, count == 0u);
  moments[base + MAXIMUM_WORD] = max(moments[base + MAXIMUM_WORD], key);
  let priorLoss = moments[base + COVERAGE_WORD];
  var coverageLoss = priorLoss;

  let minimumMomentKey = ensembleParameters[ensembleParametersOffset + ${j.momentMinimumKey}u];
  let maximumMomentKey = ensembleParameters[ensembleParametersOffset + ${j.momentMaximumKey}u];
  if (key >= minimumMomentKey && key <= maximumMomentKey) {
    let origin = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${j.momentOrigin}u]);
    let unitBits = ensembleParameters[ensembleParametersOffset + ${j.momentUnit}u];
    let unitExponent = i32(unitBits >> 23u) - 127;
    // Decode the centered difference before scaling. The origin and input can each be too large
    // to scale separately, even when the centered difference fits the moment coverage.
    let centered = bitcast<f32>(valueBits) - origin;
    let quantized = clamp(bitcast<i32>(quantizeFixedPoint(centered, unitExponent).x),
      -MAXIMUM_QUANTIZED_VALUE, MAXIMUM_QUANTIZED_VALUE);
    let runningSum = bitcast<i32>(moments[base + SUM_WORD]) + quantized;
    let runningSquares = addUint64(
      vec2<u32>(moments[base + SQUARED_SUM_HIGH_WORD], moments[base + SQUARED_SUM_LOW_WORD]),
      vec2<u32>(0u, u32(quantized * quantized))
    );
    moments[base + SUM_WORD] = bitcast<u32>(runningSum);
    moments[base + SQUARED_SUM_LOW_WORD] = runningSquares.y;
    moments[base + SQUARED_SUM_HIGH_WORD] = runningSquares.x;
  } else {
    coverageLoss |= MOMENT_LOSS;
  }

  let histogramMinimumKey = ensembleParameters[ensembleParametersOffset + HISTOGRAM_EDGE_WORD];
  let histogramMaximumKey = ensembleParameters[ensembleParametersOffset + ${j.histogramMaximumKey}u];
  if (key >= histogramMinimumKey && key <= histogramMaximumKey) {
    let upperEdge = upperBoundHistogramEdge(HISTOGRAM_EDGE_WORD, HISTOGRAM_EDGE_WORD + BIN_COUNT, key);
    let bin = upperEdge - HISTOGRAM_EDGE_WORD - 1u;
    histogram[histogramOffset + index * BIN_COUNT + bin] += 1u;
  } else {
    coverageLoss |= HISTOGRAM_LOSS;
  }

  if (coverageLoss != priorLoss) {
    moments[base + COVERAGE_WORD] = coverageLoss;
    atomicOr(&control[controlOffset + ${H}u], coverageLoss);
  }
  ${r.exceedanceCounts?`
  for (var threshold = 0u; threshold < THRESHOLD_COUNT; threshold += 1u) {
    let thresholdKey = ensembleParameters[ensembleParametersOffset + HISTOGRAM_EDGE_WORD + BIN_COUNT + threshold];
    if (key > thresholdKey) {
      let thresholdAddress = exceedanceCountsOffset + index * THRESHOLD_COUNT + threshold;
      exceedanceCounts[thresholdAddress] += 1u;
    }
  }`:``}
`},d)]}function Y(e,t,n,r,i){return x(e,{id:`${t}-extrema`,operation:S,variant:`publish-extrema`,bindings:[{name:`moments`,view:r.moments,type:`u32`,access:`read`},{name:`validCount`,view:i.validCount,type:`u32`,access:`read_write`},{name:`validity`,view:i.validity,type:`u32`,access:`read_write`},{name:`minimum`,view:i.minimum,type:`u32`,access:`read_write`},{name:`maximum`,view:i.maximum,type:`u32`,access:`read_write`}],invocationCount:n.cellCount,declarations:`${U}${W}`,body:`
  let base = momentsOffset + index * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  validCount[validCountOffset + index] = count;
  validity[validityOffset + index] = select(0u, 1u, count != 0u);
  minimum[minimumOffset + index] = select(MISSING_VALUE_BITS, getEnsembleValueBits(moments[base + MINIMUM_WORD]), count != 0u);
  maximum[maximumOffset + index] = select(MISSING_VALUE_BITS, getEnsembleValueBits(moments[base + MAXIMUM_WORD]), count != 0u);
`})}function X(e,t,n,r,i){return x(e,{id:`${t}-moments`,operation:S,variant:`publish-moments`,bindings:[{name:`moments`,view:r.moments,type:`u32`,access:`read`},{name:`ensembleParameters`,view:r.parameters,type:`u32`,access:`read`},{name:`mean`,view:i.mean,type:`f32`,access:`read_write`},{name:`variance`,view:i.variance,type:`f32`,access:`read_write`},{name:`standardDeviation`,view:i.standardDeviation,type:`f32`,access:`read_write`}],invocationCount:n.cellCount,declarations:`${U}${g}${_}`,body:`
  let base = momentsOffset + index * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  if (count == 0u || (moments[base + COVERAGE_WORD] & MOMENT_LOSS) != 0u) {
    let missing = getNaN();
    mean[meanOffset + index] = missing;
    variance[varianceOffset + index] = missing;
    standardDeviation[standardDeviationOffset + index] = missing;
    return;
  }
  let runningSum = bitcast<i32>(moments[base + SUM_WORD]);
  let runningSquares = vec2<u32>(moments[base + SQUARED_SUM_HIGH_WORD], moments[base + SQUARED_SUM_LOW_WORD]);
  let sumMagnitude = u32(abs(runningSum));
  // Subtract in integer space to preserve small variance on a large baseline.
  let numerator = subtractUint64(
    multiplyUint64ByUint32(runningSquares, count),
    multiplyUint32Wide(sumMagnitude, sumMagnitude)
  );
  let floatCount = f32(count);
  let varianceInUnits = uint64ToFloat(numerator) / (floatCount * floatCount);
  let origin = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${j.momentOrigin}u]);
  let unit = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${j.momentUnit}u]);
  mean[meanOffset + index] = origin + (f32(runningSum) / floatCount) * unit;
  variance[varianceOffset + index] = varianceInUnits * (unit * unit);
  standardDeviation[standardDeviationOffset + index] = sqrt(varianceInUnits) * unit;
`})}function re(e,t,n,r,i,a){let{cellCount:o,thresholdCount:s,lengths:c}=n;return x(e,{id:`${t}-probabilities`,operation:S,variant:`publish-probabilities`,bindings:[{name:`moments`,view:r.moments,type:`u32`,access:`read`},{name:`control`,view:r.control,type:`u32`,access:`read`},{name:`exceedanceCounts`,view:i,type:`u32`,access:`read`},{name:`probability`,view:a,type:`f32`,access:`read_write`}],invocationCount:c.exceedanceCounts,declarations:`${U}${_}
override CELL_COUNT: u32;
override THRESHOLD_COUNT: u32;`,constants:{CELL_COUNT:o,THRESHOLD_COUNT:s},body:`
  let cell = index % CELL_COUNT;
  let threshold = index / CELL_COUNT;
  if (moments[momentsOffset + cell * MOMENT_WORD_COUNT + VALID_COUNT_WORD] == 0u) {
    probability[probabilityOffset + index] = getNaN();
    return;
  }
  let count = exceedanceCounts[exceedanceCountsOffset + cell * THRESHOLD_COUNT + threshold];
  probability[probabilityOffset + index] = f32(count) / f32(control[controlOffset + ${B}u]);
`})}function ie(e,t,n,r,i,a){let{cellCount:o,binCount:s}=n;return x(e,{id:`${t}-percentiles`,operation:S,variant:`publish-percentiles`,bindings:[{name:`moments`,view:r.moments,type:`u32`,access:`read`},{name:`histogram`,view:r.histogram,type:`u32`,access:`read`},{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`ensembleParameters`,view:r.parameters,type:`u32`,access:`read`},{name:`percentiles`,view:a,type:`u32`,access:`read_write`}],invocationCount:o*i.length,declarations:`
${U}
${g}
${W}
${G}
override CELL_COUNT: u32;
override BIN_COUNT: u32;
const PERCENTILE_DENOMINATOR = ${A}u;
`,constants:{CELL_COUNT:o,BIN_COUNT:s},body:`
  let query = parameters[parametersOffset + index / CELL_COUNT];
  let cell = index % CELL_COUNT;
  let base = momentsOffset + cell * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  let destination = percentilesOffset + index;
  if (count == 0u || query > PERCENTILE_DENOMINATOR || (moments[base + COVERAGE_WORD] & HISTOGRAM_LOSS) != 0u) {
    percentiles[destination] = MISSING_VALUE_BITS;
    return;
  }
  let lowKey = moments[base + MINIMUM_WORD];
  let highKey = moments[base + MAXIMUM_WORD];
  if (query == 0u || lowKey == highKey) {
    percentiles[destination] = getEnsembleValueBits(lowKey);
    return;
  }
  if (query == PERCENTILE_DENOMINATOR) {
    percentiles[destination] = getEnsembleValueBits(highKey);
    return;
  }

  // NumPy's linear percentile interpolates adjacent zero-based order statistics.
  let rank = multiplyUint32Wide(query, count - 1u);
  let lowerRank = (rank.x << 8u) | (rank.y >> 24u);
  let fractionWord = rank.y & (PERCENTILE_DENOMINATOR - 1u);
  let upperRank = lowerRank + select(0u, 1u, fractionWord != 0u);
  var cumulative = 0u;
  var lowerBin = 0u;
  for (var bin = 0u; bin < BIN_COUNT; bin += 1u) {
    cumulative += histogram[histogramOffset + cell * BIN_COUNT + bin];
    if (cumulative <= lowerRank) { lowerBin = bin + 1u; }
    if (cumulative > upperRank) {
      let fraction = f32(fractionWord) * (1.0 / f32(PERCENTILE_DENOMINATOR));
      let binCoordinate = f32(lowerBin) + 0.5 + fraction * f32(bin - lowerBin);
      let normalizedMinimum = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${j.normalizedMinimum}u]);
      let normalizedBinWidth = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${j.normalizedBinWidth}u]);
      let scaleExponent = bitcast<i32>(ensembleParameters[ensembleParametersOffset + ${j.histogramScaleExponent}u]);
      // The bin coordinate and normalized reconstruction avoid underflow in the interpolation.
      let estimate = normalizedMinimum + binCoordinate * normalizedBinWidth;
      let key = clamp(restoreHistogramKey(estimate, scaleExponent), lowKey, highKey);
      percentiles[destination] = getEnsembleValueBits(key);
      return;
    }
  }
  percentiles[destination] = MISSING_VALUE_BITS;
`})}function ae(e,t,n,{output:r,percentileParameters:i}){let{iterationCount:a,iterationLimitReached:o,complete:s,approximation:c}=r.status,l=[{name:`control`,view:n.control,type:`u32`,access:`read`},{name:`iterationCount`,view:a,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:o,type:`u32`,access:`read_write`},{name:`complete`,view:s,type:`u32`,access:`read_write`},{name:`approximation`,view:c,type:`u32`,access:`read_write`}];i&&l.push({name:`parameters`,view:i,type:`u32`,access:`read`});let u=i?Array.from({length:i.length},(e,t)=>`parameters[parametersOffset + ${t}u] <= ${A}u`).join(`
    && `):`true`;return x(e,{id:`${t}-status`,operation:S,variant:`publish-status`,bindings:l,invocationCount:1,body:`
  let limitReached = control[controlOffset + ${V}u];
  let isComplete = limitReached == 0u
    && control[controlOffset + ${H}u] == 0u
    && ${u};
  iterationCount[iterationCountOffset] = control[controlOffset + ${B}u];
  iterationLimitReached[iterationLimitReachedOffset] = limitReached;
  complete[completeOffset] = select(0u, 1u, isComplete);
  approximation[approximationOffset] = 1u;
`})}var Z=[`iterationCount`,`iterationLimitReached`,`complete`,`approximation`],Q=[`moments`,`histogram`,`exceedanceCounts`,`control`,`parameters`],$=[`validCount`,`validity`,`minimum`,`maximum`,`mean`,`variance`,`standardDeviation`,`exceedanceProbability`,`percentiles`,`status`],oe=class{id;estimatedCommandNodeCount;configuration;state;phase;views;constructor(n){let{id:i,configuration:o,state:p}=t(n,[`id`,`configuration`,`state`]);this.id=i??`ensemble-fold`,this.configuration=P(this.id,o),e(this.id,!!p,`state must supply the imported state views`),this.state=t(p,Q);let{lengths:m,cellCount:h,thresholdCount:g}=this.configuration,_=g>0,v={"state.moments":this.state.moments,"state.histogram":this.state.histogram,"state.exceedanceCounts":this.state.exceedanceCounts,"state.control":this.state.control,"state.parameters":this.state.parameters};e(this.id,!!this.state.exceedanceCounts===_,`state.exceedanceCounts must be present exactly when configuration.thresholdCount is positive`);for(let t of Q){let n=this.state[t];(t!==`exceedanceCounts`||n)&&(this.validateView(`state.${t}`,n,`uint32`,m[t]),e(this.id,!n.buffer.transient,`state.${t} must be an imported view`))}r(this.id,v,{strictAlignedBindings:!0});let y=v;switch(n.phase){case`fold`:{let e=t(n,[`values`,`mask`]);this.validateView(`values`,e.values,`float32`,h),e.mask&&this.validateView(`mask`,e.mask,`uint32`,h);let r={values:e.values,mask:e.mask};f(this.id,v,r);let{"state.parameters":i,...a}=v;c(this.id,a,{"state.parameters":i}),y={...y,...r},this.phase={phase:`fold`,...e},this.estimatedCommandNodeCount=2;break}case`finalize`:{let{percentileParameters:i,output:o}=t(n,[`percentileParameters`,`output`]);e(this.id,!!o,`output must supply the finalize destinations`);let c=t(o,$);e(this.id,!!c.status,`output.status must supply all four status views`),a(this.id,c.status,Z,e=>`output.status.${String(e)} has no writer; expected one of ${Z.join(`, `)}`);let d=t(c.status,Z);e(this.id,!!c.exceedanceProbability===_,`output.exceedanceProbability must be present exactly when configuration.thresholdCount is positive`),e(this.id,!!c.percentiles==!!i,`output.percentiles and percentileParameters must be supplied together`),i&&(u(i,[`uint32`],`${this.id} percentileParameters`),l(this.id,`percentileParameters.length`,i.length,1,16),s(this.id,`output.percentiles.length`,h*i.length,D));let p={};for(let e of $){if(e===`status`)continue;let t=c[e];if(e===`exceedanceProbability`&&!t||e===`percentiles`&&!t)continue;let n=e===`validCount`||e===`validity`?`uint32`:`float32`,r=e===`exceedanceProbability`?m.exceedanceCounts:e===`percentiles`?h*(i?.length??0):h;this.validateView(`output.${e}`,t,n,r),p[`output.${e}`]=t}for(let e of Z)this.validateView(`output.status.${e}`,d[e],`uint32`,1),p[`output.status.${e}`]=d[e];r(this.id,p,{strictAlignedBindings:!0}),f(this.id,p,{...v,percentileParameters:i}),y={...y,...p,percentileParameters:i},this.phase={phase:`finalize`,percentileParameters:i,output:Object.freeze({...c,status:d})},this.estimatedCommandNodeCount=3+Number(!!c.exceedanceProbability)+Number(!!c.percentiles);break}case`reset`:{let{parameters:e}=t(n,[`parameters`]);this.validateView(`parameters`,e,`uint32`,m.parameters),f(this.id,v,{parameters:e}),y={...y,parameters:e},this.phase={phase:`reset`,parameters:e},this.estimatedCommandNodeCount=1;break}default:e(this.id,!1,`phase must be one of reset, fold, finalize`)}this.views=y,d(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){return i(this.id,e,Object.values(this.views)),n(e,this.id,this.views),K(e,this.id,this.configuration,this.state,this.phase)}validateView(t,n,r,i){e(this.id,n!==void 0,`${t} must be one packed ${r} view`),u(n,[r],`${this.id} ${t}`),o(this.id,t,n,i)}};export{M as a,ne as i,D as n,P as o,N as r,oe as t};