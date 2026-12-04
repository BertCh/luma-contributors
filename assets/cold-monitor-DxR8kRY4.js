import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,t as i}from"./raster-time-series-chunks-iSY6cphH.js";import{n as a}from"./construction-snapshot-DoJVhTks.js";import{T as o,_ as s,v as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,i as d,t as f}from"./raster-kernel-utils-DFXVd3el.js";import{a as p,c as m,o as h}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{t as g}from"./raster-harmonic-trend-design-wgsl-DiyAnFyi.js";import{n as _}from"./define-run-CmSjKmXo.js";import{c as v}from"./pointer-overlay-BrluZLp7.js";import{T as y,a as b,c as x,d as S,g as C,m as w,n as T,o as E,p as D,r as O,t as k,u as A,w as j,x as M}from"./charts-De9ppc3a.js";import{n as N,r as P,t as F}from"./probe-CbbFW0Eg.js";import{r as I,t as L}from"./readback-C6WbEPkA.js";import{_o as R}from"./entry-preview-BpX85BBF.js";var z=2048,B=16777216,V=4294967295;function H(e,t=new Float32Array(6+e.minimumRMSE.length)){let n=`getGPURasterCOLDMonitorParameterValues`;return l(n,`changeThreshold`,e.changeThreshold,0),l(n,`outlierThreshold`,e.outlierThreshold,0),t[0]=e.period??1,t[1]=e.changeThreshold,t[2]=e.outlierThreshold,t[3]=e.minimumMeanCosine??Math.SQRT1_2,t[4]=e.minimumSpanYears??1,t[5]=e.maximumInitializationGapYears??1,t.set(e.minimumRMSE,6),t}var U=class{id;props;estimatedCommandNodeCount;chunkProps;minimumObservations;consecutiveCount;maximumCoefficientCount;maximumSegmentCount;maximumFitCount;ticksPerYear;constructor(n){let i=a(n,[`id`,`cellCount`,`sliceCount`,`bandCount`,`values`,`mask`,`parameters`,`dateAxis`,`minimumObservations`,`consecutiveCount`,`maximumCoefficientCount`,`maximumSegmentCount`,`maximumFitCount`,`output`]),l=i.dateAxis&&a(i.dateAxis,[`acquisitionTimes`,`temporalContext`]),u=Object.freeze({...i,dateAxis:l&&Object.freeze({...l,temporalContext:l.temporalContext&&a(l.temporalContext,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`])}),output:i.output&&a(i.output,[`segments`,`coefficients`,`segmentStatistics`,`cellSummary`])});this.props=u,o(u.id??`raster-cold-monitor`,u,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"dateAxis.acquisitionTimes":{required:!0,viewType:`data`,formats:[`uint32x2`]},"output.segments":{required:!0,viewType:`either`,formats:[`uint32`]},"output.coefficients":{required:!0,viewType:`either`,formats:[`float32`]},"output.segmentStatistics":{required:!0,viewType:`either`,formats:[`float32`]},"output.cellSummary":{required:!0,viewType:`either`,formats:[`uint32`]}});let d=u.id??`raster-cold-monitor`;this.id=d,this.minimumObservations=u.minimumObservations??12,this.consecutiveCount=u.consecutiveCount??6,this.maximumCoefficientCount=u.maximumCoefficientCount??8,this.maximumSegmentCount=u.maximumSegmentCount??8,this.maximumFitCount=u.maximumFitCount??96;let{sliceCount:f,bandCount:p}=u;s(d,`cellCount`,u.cellCount),s(d,`sliceCount`,f,1,256),s(d,`bandCount`,p,1,8),s(d,`minimumObservations`,this.minimumObservations,5,f),s(d,`consecutiveCount`,this.consecutiveCount,2,16),e(d,[4,6,8].includes(this.maximumCoefficientCount),`maximumCoefficientCount must be 4, 6 or 8`),s(d,`maximumSegmentCount`,this.maximumSegmentCount,1,32);let h=this.maximumCoefficientCount;s(d,`maximumFitCount`,this.maximumFitCount,1,Math.floor(B/(f*h*h*2*p)));let g=Math.max(f*h+h*h+2*h+8,f*h+3*f+Math.ceil(f/32)+2*p*8+2*p*this.consecutiveCount+64);e(d,g<=z,`per-thread working memory (sliceCount ${f}, ${h} coefficients, ${p} bands) must fit ${z} floats`);let _=u.cellCount*f,v=u.cellCount*this.maximumSegmentCount;s(d,`cellCount times sliceCount`,_),e(d,u.values.length>=_*p,`values must hold cellCount times sliceCount times bandCount entries`),e(d,!u.mask||u.mask.length>=_,`mask must hold cellCount times sliceCount entries`),e(d,u.parameters.length>=6+p,`parameters must hold ${6+p} entries`),e(d,u.output.segments.length>=v*4,`output.segments must hold 4 entries per segment`),e(d,u.output.coefficients.length>=v*p*8,`output.coefficients must hold 8 entries per segment and band`),e(d,u.output.segmentStatistics.length>=v*p*2,`output.segmentStatistics must hold two entries per segment and band`),e(d,u.output.cellSummary.length>=u.cellCount*3,`output.cellSummary must hold three entries per cell`),this.ticksPerYear=m(d,u.dateAxis,f),this.chunkProps=r(d,u,{values:u.sliceCount*u.bandCount,mask:u.sliceCount,"output.segments":this.maximumSegmentCount*4,"output.coefficients":this.maximumSegmentCount*u.bandCount*8,"output.segmentStatistics":this.maximumSegmentCount*u.bandCount*2,"output.cellSummary":3}),this.estimatedCommandNodeCount=this.chunkProps.length*1,c(d,this.estimatedCommandNodeCount),t(d,this.getInputs(),this.getOutputs())}getInputs(){let{values:e,mask:t,parameters:n}=this.props;return[e,n,...t?[t]:[],...this.props.dateAxis?[this.props.dateAxis.acquisitionTimes]:[]]}getOutputs(){let{segments:e,coefficients:t,segmentStatistics:n,cellSummary:r}=this.props.output;return[e,t,n,r]}getCommandNodes(e){return n(e,this.id,[...this.getInputs(),...this.getOutputs()]),this.chunkProps.flatMap((t,n)=>this.getChunkCommandNodes(e,{...t,id:`${this.id}-chunk-${n}`}))}getChunkCommandNodes(e,t){let n=t.id,{minimumObservations:r,consecutiveCount:a,maximumCoefficientCount:o,maximumSegmentCount:s,maximumFitCount:c}=this,{sliceCount:l,bandCount:m,values:_,mask:v,parameters:y,dateAxis:b,output:x}=t,S=Math.ceil(l/32),C=`${f}
${h(this.ticksPerYear,l)}
${g(l)}
${d(l,o,!0)}
var<private> cellIndex: u32;
var<private> observationSlices: array<u32, ${l}>;
var<private> observationTotal: u32;
var<private> includedMask: array<u32, ${S}>;
var<private> includedTotal: u32;
var<private> fitCoefficients: array<f32, ${m*8}>;
var<private> fitRMSE: array<f32, ${m}>;
var<private> fitsUsed: u32;
var<private> statusBits: u32;
fn observationValue(slice: u32, band: u32) -> f32 {
  return values[valuesOffset + (cellIndex * ${l}u + slice) * ${m}u + band];
}
fn harmonicPeriod() -> f32 { return parameters[parametersOffset]; }
fn minimumRMSEOf(band: u32) -> f32 { return parameters[parametersOffset + 6u + band]; }
fn clearIncluded() {
  for (var word = 0u; word < ${S}u; word++) { includedMask[word] = 0u; }
  includedTotal = 0u;
}
fn addIncluded(position: u32) {
  includedMask[position / 32u] |= 1u << (position % 32u);
  includedTotal++;
}
fn isIncluded(position: u32) -> bool {
  return (includedMask[position / 32u] & (1u << (position % 32u))) != 0u;
}
fn getCoefficientCountFor(count: u32) -> u32 {
  // Four coefficients below 18 observations, six below 24, eight above (Zhu et al. 2020).
  return min(${o}u, select(select(4u, 6u, count >= 18u), 8u, count >= 24u));
}
fn predictBand(slice: u32, band: u32) -> f32 {
  var prediction = 0.0;
  for (var column = 0u; column < 8u; column++) { prediction += fitCoefficients[band * 8u + column] * getHarmonicTrendColumn(slice, column, harmonicPeriod()); }
  return prediction;
}
// Refits every band on the included observations; false stops the cell (budget or rank).
fn fitIncluded(columnCount: u32) -> bool {
  if (fitsUsed >= ${c}u) { statusBits |= 8u; return false; }
  fitsUsed++;
  var refreshed: array<f32, ${m*8}>;
  var refreshedRMSE: array<f32, ${m}>;
  for (var band = 0u; band < ${m}u; band++) {
    var design: array<f32, ${l*o}>;
    var response: array<f32, ${l}>;
    for (var position = 0u; position < observationTotal; position++) {
      if (!isIncluded(position)) { continue; }
      let slice = observationSlices[position];
      response[slice] = observationValue(slice, band);
      for (var column = 0u; column < columnCount; column++) { design[column * ${l}u + slice] = getHarmonicTrendColumn(slice, column, harmonicPeriod()); }
    }
    let fit = leastSquares(design, response, columnCount);
    if (!fit.valid) { statusBits |= 2u; return false; }
    for (var column = 0u; column < columnCount; column++) { refreshed[band * 8u + column] = fit.coefficients[column]; }
    refreshedRMSE[band] = sqrt(fit.residual / f32(includedTotal - min(includedTotal, columnCount)));
  }
  fitCoefficients = refreshed;
  fitRMSE = refreshedRMSE;
  return true;
}
fn fillOutputRecord(segment: u32, startSlice: u32, endSlice: u32, breakSlice: u32, columnCount: u32, breakFound: bool, magnitudes: array<f32, ${m}>) {
  let base = (cellIndex * ${s}u + segment);
  segments[segmentsOffset + base * 4u] = startSlice;
  segments[segmentsOffset + base * 4u + 1u] = endSlice;
  segments[segmentsOffset + base * 4u + 2u] = breakSlice;
  segments[segmentsOffset + base * 4u + 3u] = columnCount;
  for (var band = 0u; band < ${m}u; band++) {
    let entry = base * ${m}u + band;
    segmentStatistics[segmentStatisticsOffset + entry * 2u] = fitRMSE[band];
    segmentStatistics[segmentStatisticsOffset + entry * 2u + 1u] = select(missing(), magnitudes[band], breakFound);
    for (var column = 0u; column < 8u; column++) { coefficients[coefficientsOffset + entry * 8u + column] = fitCoefficients[band * 8u + column]; }
  }
}
fn getMedian(sample: array<f32, ${a}>) -> f32 {
  var ordered = sample;
  for (var outer = 1u; outer < ${a}u; outer++) {
    let item = ordered[outer];
    var inner = outer;
    while (inner > 0u && ordered[inner - 1u] > item) { ordered[inner] = ordered[inner - 1u]; inner--; }
    ordered[inner] = item;
  }
  return ${a%2==1?`ordered[${(a-1)/2}u]`:`0.5 * (ordered[${a/2-1}u] + ordered[${a/2}u])`};
}`,w=`fillRasterSliceYears();
cellIndex = index;
let changeThreshold = parameters[parametersOffset + 1u];
let outlierThreshold = parameters[parametersOffset + 2u];
let minimumMeanCosine = parameters[parametersOffset + 3u];
let minimumSpanYears = parameters[parametersOffset + 4u];
let maximumInitializationGapYears = parameters[parametersOffset + 5u];
fitsUsed = 0u;
statusBits = 0u;
observationTotal = 0u;
for (var slice = 0u; slice < ${l}u; slice++) {
  var usable = ${v?`mask[maskOffset + index * ${l}u + slice] != 0u`:`true`};
  for (var band = 0u; band < ${m}u; band++) { usable = usable && finite(observationValue(slice, band)); }
  if (usable) { observationSlices[observationTotal] = slice; observationTotal++; }
}
var segment = 0u;
var cursor = 0u;
for (var unused = 0u; unused < ${s}u; unused++) {
  let base = (index * ${s}u + unused);
  for (var word = 0u; word < 4u; word++) { segments[segmentsOffset + base * 4u + word] = ${V}u; }
  for (var band = 0u; band < ${m}u; band++) {
    segmentStatistics[segmentStatisticsOffset + (base * ${m}u + band) * 2u] = missing();
    segmentStatistics[segmentStatisticsOffset + (base * ${m}u + band) * 2u + 1u] = missing();
    for (var column = 0u; column < 8u; column++) { coefficients[coefficientsOffset + (base * ${m}u + band) * 8u + column] = missing(); }
  }
}
loop {
  if (cursor >= observationTotal) { break; }
  if (segment == ${s}u) { statusBits |= 16u; break; }
  var start = cursor;
  var windowEnd = 0u;
  var initialized = false;
  loop {
    if (start + ${r}u > observationTotal || (statusBits & 8u) != 0u) { break; }
    var end = start + ${r}u;
    loop {
      if (end > observationTotal) { break; }
      if (sliceYears[observationSlices[end - 1u]] - sliceYears[observationSlices[start]] >= minimumSpanYears) { break; }
      end++;
    }
    if (end > observationTotal) { break; }
    var largestGap = 0.0;
    for (var position = start + 1u; position < end; position++) {
      largestGap = max(largestGap, sliceYears[observationSlices[position]] - sliceYears[observationSlices[position - 1u]]);
    }
    if (largestGap >= maximumInitializationGapYears) { start++; continue; }
    clearIncluded();
    for (var position = start; position < end; position++) { addIncluded(position); }
    if (!fitIncluded(4u)) { break; }
    let firstSlice = observationSlices[start];
    let lastSlice = observationSlices[end - 1u];
    let spanYears = sliceYears[lastSlice] - sliceYears[firstSlice];
    var score = 0.0;
    for (var band = 0u; band < ${m}u; band++) {
      let floorRMSE = max(fitRMSE[band], minimumRMSEOf(band));
      let firstResidual = abs(observationValue(firstSlice, band) - predictBand(firstSlice, band));
      let lastResidual = abs(observationValue(lastSlice, band) - predictBand(lastSlice, band));
      // The larger end residual, as pyxccd; the sum of the two rejects windows pyxccd accepts.
      let term = (abs(fitCoefficients[band * 8u + 1u]) * spanYears + max(firstResidual, lastResidual)) / floorRMSE;
      score += term * term;
    }
    if (score <= changeThreshold) { windowEnd = end; initialized = true; break; }
    start++;
  }
  if (!initialized) { break; }
  var columnCount = getCoefficientCountFor(includedTotal);
  if (!fitIncluded(columnCount)) { break; }
  var fittedCount = includedTotal;
  var position = windowEnd;
  var breakFound = false;
  var breakPosition = 0u;
  var breakMagnitudes: array<f32, ${m}>;
  loop {
    if (position + ${a}u > observationTotal) { break; }
    var normalized: array<f32, ${a*m}>;
    var residualSamples: array<f32, ${a*m}>;
    var allExceed = true;
    var firstScore = 0.0;
    for (var offset = 0u; offset < ${a}u; offset++) {
      let peekSlice = observationSlices[position + offset];
      var peekScore = 0.0;
      for (var band = 0u; band < ${m}u; band++) {
        let residual = observationValue(peekSlice, band) - predictBand(peekSlice, band);
        residualSamples[offset * ${m}u + band] = residual;
        let value = residual / max(fitRMSE[band], minimumRMSEOf(band));
        normalized[offset * ${m}u + band] = value;
        peekScore += value * value;
      }
      if (offset == 0u) { firstScore = peekScore; }
      allExceed = allExceed && peekScore > changeThreshold;
    }
    var cosineTotal = 0.0;
    for (var offset = 0u; offset + 1u < ${a}u; offset++) {
      var dotProduct = 0.0; var leftNorm = 0.0; var rightNorm = 0.0;
      for (var band = 0u; band < ${m}u; band++) {
        let left = normalized[offset * ${m}u + band];
        let right = normalized[(offset + 1u) * ${m}u + band];
        dotProduct += left * right; leftNorm += left * left; rightNorm += right * right;
      }
      cosineTotal += dotProduct / max(sqrt(leftNorm * rightNorm), 1e-12);
    }
    if (allExceed && cosineTotal / f32(${a-1}u) >= minimumMeanCosine) {
      breakFound = true;
      breakPosition = position;
      for (var band = 0u; band < ${m}u; band++) {
        var sample: array<f32, ${a}>;
        for (var offset = 0u; offset < ${a}u; offset++) { sample[offset] = residualSamples[offset * ${m}u + band]; }
        breakMagnitudes[band] = getMedian(sample);
      }
      break;
    }
    if (firstScore > outlierThreshold) { position++; continue; }
    addIncluded(position);
    position++;
    if (includedTotal * 100u >= fittedCount * 133u && includedTotal != fittedCount) {
      let refitColumnCount = getCoefficientCountFor(includedTotal);
      if (!fitIncluded(refitColumnCount)) { break; }
      columnCount = refitColumnCount;
      fittedCount = includedTotal;
    }
  }
  if (!breakFound) {
    for (var remaining = position; remaining < observationTotal; remaining++) { addIncluded(remaining); }
  }
  if (includedTotal != fittedCount) {
    let finalColumnCount = getCoefficientCountFor(includedTotal);
    if (fitIncluded(finalColumnCount)) { columnCount = finalColumnCount; }
    else if ((statusBits & 2u) != 0u) { break; }
  }
  var firstIncluded = 0u;
  var lastIncluded = 0u;
  var foundFirst = false;
  for (var scan = 0u; scan < observationTotal; scan++) {
    if (!isIncluded(scan)) { continue; }
    if (!foundFirst) { firstIncluded = scan; foundFirst = true; }
    lastIncluded = scan;
  }
  fillOutputRecord(segment, observationSlices[firstIncluded], observationSlices[lastIncluded], select(${V}u, observationSlices[breakPosition], breakFound), columnCount, breakFound, breakMagnitudes);
  segment++;
  if ((statusBits & 8u) != 0u || !breakFound) { break; }
  cursor = breakPosition;
}
if (segment == 0u) { statusBits |= 1u; }
cellSummary[cellSummaryOffset + index * 3u] = segment;
cellSummary[cellSummaryOffset + index * 3u + 1u] = statusBits;
cellSummary[cellSummaryOffset + index * 3u + 2u] = fitsUsed;`;return[i(e,{id:n,operation:`GPURasterCOLDMonitor`,invocationCount:t.cellCount,workgroupSize:8,bindings:[u(`values`,_),u(`parameters`,y),...v?[u(`mask`,v)]:[],p(b),u(`segments`,x.segments,!0),u(`coefficients`,x.coefficients,!0),u(`segmentStatistics`,x.segmentStatistics,!0),u(`cellSummary`,x.cellSummary,!0)],declarations:C,body:w})]}},W=96,G=62,K=4,q=6,J=8,Y=120,[X]=O(1),Z=[-.2,1],Q=_({parameters:R,rebuildOn:[`consecutiveCount`],buildCache:4,caption:`Synthetic series on measured Dixie NDVI levels and fire ratio, 96 irregular dates; one band.`,createInputs:async({aspect:e,random:t,reportInputProgress:n})=>{let r=await M(e,t,{sliceCount:W,yearCount:6,breakSlice:G},n);return{...r,observed:r.observe(.03,.05)}},build(e,t,n){let{grid:r,sliceCount:i}=t,a=e.upload(`series`,`float32`,t.observed),o=e.allocate(`parameters`,`float32`,7),s={segments:e.allocate(`segments`,`uint32`,r.cellCount*K*4),coefficients:e.allocate(`coefficients`,`float32`,r.cellCount*K*J),segmentStatistics:e.allocate(`segment-statistics`,`float32`,r.cellCount*K*2),cellSummary:e.allocate(`cell-summary`,`uint32`,r.cellCount*3)};return e.graph.add(new U({cellCount:r.cellCount,sliceCount:i,bandCount:1,values:a.view,parameters:o.view,dateAxis:y(e,t.times),consecutiveCount:Math.round(n.consecutiveCount),maximumCoefficientCount:q,maximumSegmentCount:K,output:{segments:s.segments.view,coefficients:s.coefficients.view,segmentStatistics:s.segmentStatistics.view,cellSummary:s.cellSummary.view}})),{outputs:{...s,blank:L(e,`blank`,r.cellCount),level:e.upload(`level`,`float32`,t.level),observations:k(e,`observations`,i),firstModel:k(e,`first-model`,240),laterModel:k(e,`later-model`,240)},update:e=>{t.observed=t.observe(e.cloudFraction,.05),a.write(t.observed),o.write(H({changeThreshold:e.changeThreshold,outlierThreshold:24,minimumRMSE:[.03]}))}}},async afterRun({outputs:e,inputs:t,upload:n}){let r=await I(e.cellSummary);return{map:n(`segment-class-map`,`float32`,Float32Array.from({length:t.grid.cellCount},(e,n)=>{if(!(t.level[n]>0)||r[n*3+1]&3)return NaN;let i=r[n*3];return i<=1?NaN:i===2?1:2}))}},interaction:{kind:`probe`,hint:`probe a pixel`,rest:[.72,.5],resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{grid:o,sliceCount:s}=t,c=P(o,i,e),l=t.observed.subarray(c.index*s,(c.index+1)*s),u=Array.from(t.years);C(n.observations,u,l);let d=a(n.segments),f=a(n.coefficients),p=a(n.cellSummary),m=[t.years[0],t.years[s-1]],h=[[[],[]],[[],[]]],g=[N(o,i,c),E(i,X),...w(i,X,m,S(t.times))],_=V,y=p?p[c.index*3]:0;if(d&&f)for(let e=0;e<Math.min(y,K);e++){let n=(c.index*K+e)*4,r=d[n],i=d[n+1],a=d[n+2];e===0&&(_=a);let o=(c.index*K+e)*J,l=h[e%2];for(let e=0;e<Y;e++){let n=t.years[r]+(t.years[Math.min(i,s-1)]-t.years[r])*e/119,a=f[o]+f[o+1]*n;for(let e=1;e<=2;e++){let t=2*Math.PI*e*n;a+=f[o+2*e]*Math.cos(t)+f[o+2*e+1]*Math.sin(t)}l[0].push(n),l[1].push(a)}}C(n.firstModel,h[0][0],h[0][1]),C(n.laterModel,h[1][0],h[1][1]);let b=_!==4294967295&&_<s;return b&&g.push(D(i,X,m,t.years[_])),{spotlight:null,glyphs:g,readout:p?b?`break ${j(t.times[_])} · changeThreshold ${v(r.changeThreshold,1)} · ${F(o,c)}`:`no break · ${y} segment${y===1?``:`s`} · ${F(o,c)}`:`reading the segments`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>{let i=[e.years[0],e.years[e.sliceCount-1]];return[A(t.level,e.grid,e.grid.mapLeft,{context:!0,ramp:`sequential`,range:[0,1]}),A(n?.map??t.blank,e.grid,e.grid.mapLeft,{ramp:`categorical`,range:[0,7]}),b(t.observations,X,Z,i,x(r),3.5),b(t.firstModel,X,Z,i,T(r,0),1.8),b(t.laterModel,X,Z,i,T(r,1),1.8)]}});export{Q as default};