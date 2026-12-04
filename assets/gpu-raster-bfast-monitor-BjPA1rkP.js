import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./raster-band-utils-CSuUYOxG.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{n as i}from"./uint64-wgsl-j3I60ZlC.js";import{u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as o,i as s,n as c,t as l}from"./raster-time-series-chunks-iSY6cphH.js";import{T as u,_ as d,j as f,v as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,i as g,t as _}from"./raster-kernel-utils-DFXVd3el.js";import{n as v}from"./raster-binding-validation-DX5ukTOn.js";import{a as y,c as b,o as x,r as S}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{t as C}from"./raster-harmonic-trend-design-wgsl-DiyAnFyi.js";var w=4294967295;function T(e,t,n,r,i,a,o,s=`breakpoints`){let c=t+1,l=i+1,u=c*l,d=t-r+1,f=d*(d+1)/2,p=s===`historyStart`,m=n>(o?2:1);return{declarations:`
// Half-open intervals have at least the minimum segment length, even in the cost table.
fn segmentCostIndex(first: u32, end: u32) -> u32 {
  let row = end - ${r}u;
  return row * (row + 1u) / 2u + first;
}`,body:`
${p?`let historyStartIndex = historyStartOffset + index;
let summaryIndex = cellSummaryOffset + index * 3u;
historyStart[historyStartIndex] = ${w}u;
// The monitor consumes this word and then overwrites it with the first monitoring event.
cellSummary[summaryIndex] = ${w}u;`:`let breakOffset = breakSlicesOffset + index * ${i}u;
validity[validityOffset + index] = 0u;
breakCount[breakCountOffset + index] = 0u;
for (var slot = 0u; slot < ${i}u; slot++) {
  breakSlices[breakOffset + slot] = ${w}u;
}`}
let period = parameters[parametersOffset];
if (!(finite(period) && period > 0.0)) { return; }

var slicesUsed: array<u32, ${t}>;
var series: array<f32, ${t}>;
var observationCount = 0u;
var responseScale = 0.0;
for (var slice = 0u; slice < ${t}u; slice++) {
  let source = index * ${e}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${a?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
  slicesUsed[observationCount] = slice;
  series[observationCount] = value;
  observationCount++;
  responseScale = max(responseScale, abs(value));
}
if (observationCount < ${r}u) { return; }

${p?``:`fillRasterSliceYears();`}
var seriesDesign: array<f32, ${t*n}>;
// The intercept absorbs per-interval centring. A common response scale preserves BIC differences.
let divisor = select(1.0, responseScale, responseScale > 0.0);
for (var position = 0u; position < observationCount; position++) {
  ${p&&m?`let turns = bfastSeasonalTurns(rasterAxisWords(slicesUsed[position]), rasterAxisWords(slicesUsed[0]), period);`:``}
  for (var column = 0u; column < ${n}u; column++) {
    seriesDesign[column * ${t}u + position] = ${p?`bfastStableDesignColumn(column, 0.0, ${m?`turns`:`0.0`})`:`getHarmonicTrendColumn(slicesUsed[position], column, period)`};
  }
}

var segmentCosts: array<f32, ${f}>;
for (var end = ${r}u; end <= observationCount; end++) {
  for (var first = 0u; first <= end - ${r}u; first++) {
    var design: array<f32, ${t*n}>;
    var response: array<f32, ${t}>;
    let origin = series[first];
    ${o?`let firstSlice = slicesUsed[first];
    let span = ${p?`bfastElapsedTicks`:`rasterYearsBetween`}(slicesUsed[end - 1u], firstSlice);
    if (!(span > 0.0)) {
      segmentCosts[segmentCostIndex(first, end)] = -1.0;
      continue;
    }`:``}
    // Empty rows contribute zero to QR and RSS. Rows remain in chronological order.
    for (var position = first; position < end; position++) {
      let difference = series[position] - origin;
      // Subtract before scaling to keep small residuals around a nonzero level.
      response[position] = select(series[position] / divisor - origin / divisor,
        difference / divisor, finite(difference));
      for (var column = 0u; column < ${n}u; column++) {
        let designIndex = column * ${t}u + position;
        design[designIndex] = seriesDesign[designIndex];
      }
      ${o?`design[${t}u + position] =
        ${p?`bfastElapsedTicks`:`rasterYearsBetween`}(slicesUsed[position], firstSlice) / span${p?``:` - 0.5`};`:``}
    }
    let fit = leastSquares(design, response);
    segmentCosts[segmentCostIndex(first, end)] = select(-1.0, fit.residual, fit.valid);
  }
}

var partitionCosts: array<f32, ${u}>;
var previousEnds: array<u32, ${u}>;
for (var end = ${r}u; end <= observationCount; end++) {
  partitionCosts[end] = segmentCosts[segmentCostIndex(0u, end)];
}
var bestSegmentCount = 0u;
var bestScore = 0.0;
let sampleSize = f32(observationCount);
let penaltyUnit = log(sampleSize);
for (var segmentCount = 1u; segmentCount <= ${l}u; segmentCount++) {
  let minimumEnd = segmentCount * ${r}u;
  if (minimumEnd > observationCount) { break; }
  let row = (segmentCount - 1u) * ${c}u;
  if (segmentCount > 1u) {
    for (var end = minimumEnd; end <= observationCount; end++) {
      var lowestCost = -1.0;
      var bestSplit = 0u;
      for (var split = minimumEnd - ${r}u; split <= end - ${r}u; split++) {
        let prefix = partitionCosts[row - ${c}u + split];
        let suffix = segmentCosts[segmentCostIndex(split, end)];
        if (prefix < 0.0 || suffix < 0.0) { continue; }
        let cost = prefix + suffix;
        if (lowestCost < 0.0 || cost < lowestCost) { lowestCost = cost; bestSplit = split; }
      }
      partitionCosts[row + end] = lowestCost;
      previousEnds[row + end] = bestSplit;
    }
  }
  let residual = partitionCosts[row + observationCount];
  if (residual < 0.0) { continue; }
  // An exact fit is the zero-variance limit; ascending order prefers the fewest such segments.
  if (residual == 0.0) { bestSegmentCount = segmentCount; break; }
  // Segment coefficients, one parameter per break, and one shared residual variance.
  let score = sampleSize * (log(residual) - penaltyUnit) +
    f32(segmentCount * ${n+1}u) * penaltyUnit;
  if (bestSegmentCount == 0u || score < bestScore) {
    bestSegmentCount = segmentCount;
    bestScore = score;
  }
}
if (bestSegmentCount == 0u) { return; }

${p?`var first = 0u;
if (bestSegmentCount > 1u) {
  first = previousEnds[(bestSegmentCount - 1u) * ${c}u + observationCount];
}
let selectedStart = slicesUsed[first];
historyStart[historyStartIndex] = selectedStart;
cellSummary[summaryIndex] = selectedStart;`:`var end = observationCount;
for (var segmentCount = bestSegmentCount; segmentCount > 1u; segmentCount--) {
  let split = previousEnds[(segmentCount - 1u) * ${c}u + end];
  breakSlices[breakOffset + segmentCount - 2u] = slicesUsed[split];
  end = split;
}
breakCount[breakCountOffset + index] = bestSegmentCount - 1u;
validity[validityOffset + index] = 1u;`}`}}function E(e,t,n,r){let i=e-t;return`
pValue[pValueOffset + index] = missing();
if (cellSummary[cellSummaryOffset + index * 3u + 1u] != 0u) { return; }
let historyCount = cellSummary[cellSummaryOffset + index * 3u + 2u];
let bandwidth = parameters[parametersOffset + 1u];
let calibrationBandwidth = mosumCalibration[mosumCalibrationOffset];
let horizon = mosumCalibration[mosumCalibrationOffset + 1u];
if (!(bandwidth > 0.0 && bandwidth <= 1.0 && bandwidth == calibrationBandwidth &&
      finite(horizon) && horizon > 1.0 && floor(bandwidth * f32(historyCount)) >= 1.0)) { return; }

var observationCount = historyCount;
var maximumStatistic = 0.0;
for (var monitoringSlice = 0u; monitoringSlice < ${i}u; monitoringSlice++) {
  let source = index * ${e}u + ${t}u + monitoringSlice;
  if (!finite(values[valuesOffset + source]) ${r?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
  let processValue = process[processOffset + index * ${i}u + monitoringSlice];
  if (!finite(processValue)) { return; }
  observationCount++;
  let relativeTime = f32(observationCount) / f32(historyCount);
  maximumStatistic = max(maximumStatistic, abs(processValue) / sqrt(2.0 * max(1.0, log(relativeTime))));
}
if (observationCount == historyCount || f32(observationCount) / f32(historyCount) > horizon) { return; }

// Validate the whole GPU-resident row even when the statistic falls in an early interval.
var previousCriticalValue = 0.0;
var previousPValue = 1.0;
var probability = 1.0;
for (var quantile = 0u; quantile < ${n}u; quantile++) {
  let entry = mosumCalibrationOffset + 2u + 2u * quantile;
  let criticalValue = mosumCalibration[entry];
  let tailProbability = mosumCalibration[entry + 1u];
  if (!(finite(criticalValue) && criticalValue > previousCriticalValue &&
        tailProbability > 0.0 && tailProbability < previousPValue)) { return; }
  if (maximumStatistic >= criticalValue) {
    probability = tailProbability;
  } else if (quantile > 0u && maximumStatistic > previousCriticalValue) {
    let fraction = (maximumStatistic - previousCriticalValue) / (criticalValue - previousCriticalValue);
    probability = mix(previousPValue, tailProbability, fraction);
  }
  previousCriticalValue = criticalValue;
  previousPValue = tailProbability;
}
pValue[pValueOffset + index] = probability;`}function D(e,t,n){return`${t?`fn bfastElapsedTicks(slice: u32, firstSlice: u32) -> f32 {
  return timeWordsDifferenceToF32(rasterAxisWords(slice), rasterAxisWords(firstSlice));
}`:``}
${n?`${i}
fn bfastSeasonalTurns(date: vec2<u32>, origin: vec2<u32>, period: f32) -> f32 {
  let periodTicks = period * ${a(Math.fround(e))};
  let periodBits = bitcast<u32>(periodTicks);
  let exponent = i32((periodBits >> 23u) & 255u);
  let significand = (periodBits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0i);
  let exponentShift = max(-149i, exponent - 150i);
  // Above this power of two the unsigned Int64 distance is less than one period. Use years
  // directly, including when the period in ticks overflows f32.
  if (exponentShift >= 64i) {
    return (timeWordsDifferenceToF32(date, origin) * RASTER_AXIS_YEARS_PER_TICK) / period;
  }
  if (significand == 0u) { return missing(); }

  let forward = timeWordsCompare(date, origin) >= 0i;
  let magnitude = select(timeWordsSubtract(origin, date), timeWordsSubtract(date, origin), forward).yx;
  // periodTicks = significand * 2^exponentShift. For positive shifts, split off the low
  // bits first. For negative shifts, extend the remainder by zero bits modulo the significand.
  let integerShift = u32(max(0i, exponentShift));
  let whole = shiftRightUint64(magnitude, integerShift);
  var remainder = whole.y % significand;
  if (whole.x != 0u) { remainder = divideUint64ByUint32(whole, significand).remainder; }
  for (var remaining = -exponentShift; remaining > 0i; remaining -= 8i) {
    // The remainder is at most 24 bits, so appending up to eight bits stays in u32.
    remainder = (remainder << u32(min(8i, remaining))) % significand;
  }
  let lowBits = subtractUint64(magnitude, shiftLeftUint64(whole, integerShift));
  let fraction = ldexp(uint64ToFloat(lowBits), -i32(integerShift));
  let turns = (f32(remainder) + fraction) / f32(significand);
  return select(-turns, turns, forward);
}
fn bfastSeasonalBasis(turns: f32, harmonic: u32) -> vec2<f32> {
  let angle = 6.283185307179586 * f32(harmonic) * turns;
  return vec2<f32>(cos(angle), sin(angle));
}`:``}
fn bfastStableDesignColumn(column: u32, trend: f32, turns: f32) -> f32 {
  if (column == 0u) { return 1.0; }
  ${t?`if (column == 1u) { return trend; }`:``}
  ${n?`let harmonicColumn = column + ${+!t}u;
  let basis = bfastSeasonalBasis(turns, harmonicColumn / 2u);
  return basis[harmonicColumn % 2u];`:`return 0.0;`}
}`}var O=2048,k=0x2386f26fc10000,A=w;function j(n,r=new Float32Array(3)){t(`getGPURasterBFASTMonitorParameterValues`,r,3);let i=`getGPURasterBFASTMonitorParameterValues`,a=Math.fround(n.bandwidth??.25);return e(i,a>0&&a<=1,`bandwidth must encode float32 in (0, 1]`),m(i,`criticalValue`,n.criticalValue,0),r[0]=n.period??1,r[1]=a,r[2]=n.criticalValue,r}var M=class{id;estimatedCommandNodeCount;chunkProps;harmonicCount;includeTrend;columnCount;props;capturedProps;ticksPerYear;quantileCount;supportsMOSUMCalibration;constructor(t){let n=r(t,[`id`,`cellCount`,`sliceCount`,`values`,`mask`,`parameters`,`mosumCalibration`,`dateAxis`,`historySliceCount`,`stableHistory`,`harmonicCount`,`includeTrend`,`strictMonitoring`,`output`]),i=n.id??`raster-bfast-monitor`,{stableHistory:a}=n;e(i,n.strictMonitoring===void 0||typeof n.strictMonitoring==`boolean`,`strictMonitoring must be a boolean when supplied`),e(i,a===void 0||typeof a==`object`&&!!a&&!Array.isArray(a),`stableHistory must be a map with minimumSegmentLength and maximumBreakCount`);let s=Object.freeze({...n,stableHistory:a&&r(a,[`minimumSegmentLength`,`maximumBreakCount`]),dateAxis:n.dateAxis&&S(i,n.dateAxis),output:n.output&&r(n.output,[`coefficients`,`scores`,`cellSummary`,`historyStart`,`process`,`pValue`])});u(i,s,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},mosumCalibration:{required:!1,viewType:`data`,formats:[`float32`]},"dateAxis.acquisitionTimes":{required:!0,viewType:`data`,formats:[`uint32x2`]},"output.coefficients":{required:!0,viewType:`either`,formats:[`float32`]},"output.scores":{required:!0,viewType:`either`,formats:[`float32`]},"output.cellSummary":{required:!0,viewType:`either`,formats:[`uint32`]},"output.historyStart":{required:!1,viewType:`either`,formats:[`uint32`]},"output.process":{required:!1,viewType:`either`,formats:[`float32`]},"output.pValue":{required:!1,viewType:`either`,formats:[`float32`]}}),this.id=i,this.props=t,this.capturedProps=s,this.harmonicCount=s.harmonicCount??3,this.includeTrend=s.includeTrend??!0,this.supportsMOSUMCalibration=!s.stableHistory&&this.harmonicCount===0&&!this.includeTrend,this.columnCount=(this.includeTrend?2:1)+2*this.harmonicCount;let{sliceCount:l,historySliceCount:m}=s;d(i,`cellCount`,s.cellCount),d(i,`sliceCount`,l,2,256),d(i,`harmonicCount`,this.harmonicCount,0),d(i,`historySliceCount`,m,1,l-1);let h=this.columnCount;e(i,!!s.stableHistory==!!s.output.historyStart,`stableHistory and output.historyStart must be supplied together`),s.stableHistory&&(d(i,`harmonicCount`,this.harmonicCount,0,3),e(i,typeof this.includeTrend==`boolean`,`includeTrend must be boolean`),d(i,`historySliceCount with stableHistory`,m,h+1,Math.min(l-1,32)),d(i,`stableHistory.minimumSegmentLength`,s.stableHistory.minimumSegmentLength,h+1,m),d(i,`stableHistory.maximumBreakCount`,s.stableHistory.maximumBreakCount,1,4),d(i,`output.historyStart.length`,s.output.historyStart.length,s.cellCount)),e(i,Math.max(m*h+h*h+2*h+8,m*h+3*l+h+64)<=O,`per-thread QR working memory (historySliceCount ${m}, ${h} coefficients) must fit ${O} floats`);let g=s.cellCount*l;d(i,`cellCount times sliceCount`,g),e(i,[s.values,s.mask].every(e=>!e||e.length>=g),`values and mask must hold cellCount times sliceCount entries`),e(i,s.output.coefficients.length>=s.cellCount*h,`output.coefficients must hold ${h} entries per cell`),e(i,s.output.scores.length>=s.cellCount*2,`output.scores must hold two entries per cell`),e(i,s.output.cellSummary.length>=s.cellCount*3,`output.cellSummary must hold three entries per cell`),e(i,!s.output.process||s.output.process.length>=s.cellCount*(l-m),`output.process must hold one entry per cell and monitoring slice`),e(i,s.parameters.length>=3,`parameters must hold 3 entries`),e(i,!!s.mosumCalibration==!!s.output.pValue,`mosumCalibration and output.pValue must be supplied together`),this.quantileCount=s.mosumCalibration?(s.mosumCalibration.length-2)/2:0,s.mosumCalibration&&(f(s.mosumCalibration,[`float32`],`${i} mosumCalibration`,i),d(i,`mosumCalibration quantile count (two header floats and two floats per quantile)`,this.quantileCount,2,32)),s.output.pValue&&d(i,`output.pValue.length`,s.output.pValue.length,s.cellCount),this.ticksPerYear=b(i,s.dateAxis,l),this.chunkProps=c(i,s,{values:s.sliceCount,mask:s.sliceCount,"output.coefficients":this.columnCount,"output.scores":2,"output.cellSummary":3,"output.historyStart":1,"output.process":s.sliceCount-s.historySliceCount,"output.pValue":1}),this.estimatedCommandNodeCount=this.chunkProps.length*(1+Number(!!s.stableHistory)+Number(this.quantileCount>0)),p(i,this.estimatedCommandNodeCount),o(i,this.getInputs(),this.getOutputs())}getInputs(){let{values:e,mask:t,parameters:n,mosumCalibration:r,dateAxis:i}=this.capturedProps;return[e,n,...r?[r]:[],...t?[t]:[],i.acquisitionTimes]}getOutputs(){let{coefficients:e,scores:t,cellSummary:n,historyStart:r,process:i,pValue:a}=this.capturedProps.output;return[e,t,n,...r?[r]:[],...i?[i]:[],...a?[a]:[]]}getCommandNodes(e){s(e,this.id,[...this.getInputs(),...this.getOutputs()]);let{output:t,sliceCount:n,historySliceCount:r}=this.capturedProps;if(this.quantileCount&&this.supportsMOSUMCalibration&&!t.process){let t=this.chunkProps.reduce((e,t)=>Math.max(e,t.cellCount),0),i=n-r;v(e,this.id,[],{"MOSUM calibration process scratch":t*i*Float32Array.BYTES_PER_ELEMENT})}return this.chunkProps.flatMap((t,n)=>this.getChunkCommandNodes(e,{...t,id:`${this.id}-chunk-${n}`}))}getChunkCommandNodes(e,t){let{columnCount:r,includeTrend:i}=this,a=t.id,{sliceCount:o,historySliceCount:s,values:c,mask:u,parameters:d,mosumCalibration:f,stableHistory:p,strictMonitoring:m}=t,v=o-s,b=t.output.process??(f&&this.supportsMOSUMCalibration?n(e,`${a}-calibration-process`,`float32`,t.cellCount*v):void 0),S={...t.output,process:b},O=[h(`values`,c),h(`parameters`,d),...u?[h(`mask`,u)]:[],y(t.dateAxis)],j=[],M=!!(p&&i),N=!!(p&&this.harmonicCount),P=m&&!p&&r===1,F=p?D(this.ticksPerYear,M,N):``;if(p&&S.historyStart){let n=T(o,s,r,p.minimumSegmentLength,p.maximumBreakCount,!!u,i,`historyStart`);j.push(l(e,{id:`${a}-stable-history`,operation:`GPURasterBFASTMonitor`,variant:`stable-history`,invocationCount:t.cellCount,workgroupSize:8,bindings:[...O,h(`historyStart`,S.historyStart,!0),h(`cellSummary`,S.cellSummary,!0)],declarations:`${_}
${x(this.ticksPerYear,s)}
${F}
${g(s,r)}
${n.declarations}`,body:n.body}))}let I=`values[valuesOffset + index * ${o}u + slice]`,L=N?`turns`:`0.0`,R=`largestRatio = max(largestRatio, abs(processValue) / boundary);
    if (breakAt == ${A}u && abs(processValue) > boundary) { breakAt = slicesUsed[position]; }`,z=l(e,{id:a,operation:`GPURasterBFASTMonitor`,invocationCount:t.cellCount,workgroupSize:8,bindings:[...O,h(`coefficients`,S.coefficients,!0),h(`scores`,S.scores,!0),h(`cellSummary`,S.cellSummary,!0),...S.process?[h(`process`,S.process,!0)]:[]],declarations:`${_}
${x(this.ticksPerYear,o)}
${p?F:C(o,i)}
${g(s,r)}
fn getLogPlus(value: f32) -> f32 { return select(1.0, log(value), value > 2.718281828459045); }
fn getSortedMedian(observations: ptr<function, array<f32, ${v}>>, count: u32) -> f32 {
  for (var outer = 1u; outer < count; outer++) {
    let item = (*observations)[outer];
    var inner = outer;
    while (inner > 0u && (*observations)[inner - 1u] > item) { (*observations)[inner] = (*observations)[inner - 1u]; inner--; }
    (*observations)[inner] = item;
  }
  if (count % 2u == 1u) { return (*observations)[count / 2u]; }
  return 0.5 * ((*observations)[count / 2u - 1u] + (*observations)[count / 2u]);
}`,body:`${p?``:`fillRasterSliceYears();
`}let period = parameters[parametersOffset];
let bandwidth = parameters[parametersOffset + 1u];
let bandwidthBits = bitcast<u32>(bandwidth);
let validBandwidth = bandwidthBits > 0u && bandwidthBits <= 0x3f800000u;
let criticalValue = parameters[parametersOffset + 2u];
var slicesUsed: array<u32, ${o}>;
var total = 0u;
var historyTotal = 0u;
var design: array<f32, ${s*r}>;
var response: array<f32, ${s}>;
${P?`var historyReference = 0.0;
var constantHistory = true;
`:``}${p?`let selectedHistoryStart = cellSummary[cellSummaryOffset + index * 3u];
var historyOrigin = 0.0;
var responseLimitExceeded = false;
`:``}for (var slice = ${p?`selectedHistoryStart`:`0u`}; slice < ${o}u; slice++) {
  let source = index * ${o}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${u?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
  slicesUsed[total] = slice;
  total++;
  ${p?`responseLimitExceeded = responseLimitExceeded || abs(value) > ${k}.0;
  `:``}if (slice < ${s}u) {
    ${P?`if (historyTotal == 0u) { historyReference = value; }
    constantHistory = constantHistory && value == historyReference;
    `:``}historyTotal++;
    ${p?`if (historyTotal == 1u) { historyOrigin = value; }
    response[slice] = value - historyOrigin;`:`response[slice] = value;
    for (var column = 0u; column < ${r}u; column++) { design[column * ${s}u + slice] = getHarmonicTrendColumn(slice, column, period); }`}
  }
}
var code = ${p?`select(1u, 3u, selectedHistoryStart == ${w}u)`:`1u`};
var fit: LeastSquaresResult;
var scale = 0.0;
${M?`var historyTrendSpan = 1.0;
`:``}${N?`var phaseOrigin = vec2<u32>(0u);
`:``}if (validBandwidth && historyTotal > ${r}u${p?` && !responseLimitExceeded`:``}) {
  ${p?`${N?`phaseOrigin = rasterAxisWords(selectedHistoryStart);
  `:``}${M?`// Normalize elapsed ticks without translating small positive coordinates toward -0.5.
  let lastHistorySlice = slicesUsed[historyTotal - 1u];
  historyTrendSpan = bfastElapsedTicks(lastHistorySlice, selectedHistoryStart);
  var exactlyLinear = true;
  `:``}for (var position = 0u; position < historyTotal; position++) {
    let slice = slicesUsed[position];
    ${N?`let turns = bfastSeasonalTurns(rasterAxisWords(slice), phaseOrigin, period);
    `:``}${M?`let trend = bfastElapsedTicks(slice, selectedHistoryStart) / historyTrendSpan;
    // The endpoint secant certifies a zero-scale line to the precision of the design.
    exactlyLinear = exactlyLinear && response[slice] == trend * response[lastHistorySlice];
    `:``}for (var column = 0u; column < ${r}u; column++) {
      design[column * ${s}u + slice] = bfastStableDesignColumn(column, ${M?`trend`:`0.0`}, ${L});
    }
  }
  `:``}${M?`if (!exactlyLinear) { fit = leastSquares(design, response); }`:P?`if (!constantHistory) { fit = leastSquares(design, response); }`:`fit = leastSquares(design, response);`}
  scale = sqrt(fit.residual / f32(historyTotal - ${r}u));
  code = select(2u, 0u, fit.valid && finite(scale) && scale > 0.0);
}
${p?`if (responseLimitExceeded) { code = 5u; }
`:``}if (!validBandwidth) { code = 4u; }
${p?`var publishedIntercept = 0.0;
${M?`var publishedSlope = 0.0;
`:``}${N?`var midpointTurns = 0.0;
`:``}if (code == 0u) {
  publishedIntercept = fit.coefficients[0] + historyOrigin;
  ${M?`publishedSlope = fit.coefficients[1] / (historyTrendSpan * RASTER_AXIS_YEARS_PER_TICK);
  let midpointTrend = timeWordsDifferenceToF32(rasterAxisMidpoint(), rasterAxisWords(selectedHistoryStart)) / historyTrendSpan;
  publishedIntercept += midpointTrend * fit.coefficients[1];
  if (!finite(publishedSlope)) { code = 2u; }
  `:``}${N?`midpointTurns = bfastSeasonalTurns(rasterAxisMidpoint(), phaseOrigin, period);
  `:``}if (!finite(publishedIntercept)) { code = 2u; }
}
`:``}for (var column = 0u; column < ${r}u; column++) {
  ${p?`var coefficient = select(fit.coefficients[column], publishedIntercept, column == 0u);
  ${M?`if (column == 1u) { coefficient = publishedSlope; }
  `:``}${N?`if (column >= ${i?2:1}u) {
    let harmonicColumn = column + ${+!i}u;
    let first = column - harmonicColumn % 2u;
    let basis = bfastSeasonalBasis(midpointTurns, harmonicColumn / 2u);
    let cosine = fit.coefficients[first];
    let sine = fit.coefficients[first + 1u];
    coefficient = select(sine * basis.x - cosine * basis.y, cosine * basis.x + sine * basis.y, harmonicColumn % 2u == 0u);
  }
  `:``}`:``}coefficients[coefficientsOffset + index * ${r}u + column] = select(missing(), ${p?`coefficient`:`fit.coefficients[column]`}, code == 0u);
}
${S.process?`for (var monitoringSlice = 0u; monitoringSlice < ${v}u; monitoringSlice++) { process[processOffset + index * ${v}u + monitoringSlice] = missing(); }`:``}
var breakAt = ${A}u;
var largestRatio = 0.0;
var monitoredMedian = missing();
if (code == 0u) {
  var residuals: array<f32, ${o}>;
  var monitored: array<f32, ${v}>;
  var monitoredTotal = 0u;
  for (var position = 0u; position < total; position++) {
    let slice = slicesUsed[position];
    var prediction = 0.0;
    ${p?`${N?`let turns = bfastSeasonalTurns(rasterAxisWords(slice), phaseOrigin, period);
    `:``}${M?`let trend = bfastElapsedTicks(slice, selectedHistoryStart) / historyTrendSpan;
    `:``}for (var column = 0u; column < ${r}u; column++) {
      prediction += fit.coefficients[column] * bfastStableDesignColumn(column, ${M?`trend`:`0.0`}, ${L});
    }`:`for (var column = 0u; column < ${r}u; column++) { prediction += fit.coefficients[column] * getHarmonicTrendColumn(slice, column, period); }`}
    residuals[position] = ${p?`(${I} - historyOrigin)`:I} - prediction;
    if (position >= historyTotal) { monitored[monitoredTotal] = residuals[position]; monitoredTotal++; }
  }
  let bandwidthCount = max(1u, u32(floor(bandwidth * f32(historyTotal))));
  let processScale = scale * sqrt(f32(historyTotal));
  for (var position = historyTotal; position < total; position++) {
    var windowTotal = 0.0;
    let windowStart = position + 1u - min(bandwidthCount, position + 1u);
    for (var entry = windowStart; entry <= position; entry++) { windowTotal += residuals[entry]; }
    let processValue = windowTotal / processScale;
    let boundary = criticalValue * sqrt(2.0 * getLogPlus(f32(position + 1u) / f32(historyTotal)));
    ${m?`if (finite(processValue)) {
      ${R}
    }`:R}
    ${S.process?`process[processOffset + index * ${v}u + slicesUsed[position] - ${s}u] = processValue;`:``}
  }
  if (monitoredTotal > 0u) { monitoredMedian = getSortedMedian(&monitored, monitoredTotal); }
}
scores[scoresOffset + index * 2u] = select(missing(), monitoredMedian, code == 0u);
scores[scoresOffset + index * 2u + 1u] = select(missing(), largestRatio, code == 0u);
cellSummary[cellSummaryOffset + index * 3u] = breakAt;
cellSummary[cellSummaryOffset + index * 3u + 1u] = code;
cellSummary[cellSummaryOffset + index * 3u + 2u] = historyTotal;`});if(j.push(z),!f||!S.pValue)return j;let B=h(`pValue`,S.pValue,!0),V=this.supportsMOSUMCalibration?b:void 0;return j.push(l(e,{id:`${a}-mosum-p-value`,operation:`GPURasterBFASTMonitor`,variant:`mosum-p-value`,invocationCount:t.cellCount,workgroupSize:8,bindings:V?[h(`values`,c),...u?[h(`mask`,u)]:[],h(`parameters`,d),h(`cellSummary`,S.cellSummary),h(`process`,V),h(`mosumCalibration`,f),B]:[B],declarations:_,body:V?E(o,s,this.quantileCount,!!u):`pValue[pValueOffset + index] = missing();`})),j}};export{T as i,A as n,j as r,M as t};