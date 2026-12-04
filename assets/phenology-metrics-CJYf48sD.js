import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{T as o,_ as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as l}from"./raster-kernel-utils-DFXVd3el.js";import{a as u,c as d,l as f,o as p,t as m}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{n as h,t as g}from"./gpu-raster-whittaker-smoother-BvmSTTCR.js";import{n as _}from"./define-run-CmSjKmXo.js";import{c as v}from"./pointer-overlay-BrluZLp7.js";import{T as y,a as b,c as x,d as S,g as C,n as w,o as T,p as E,r as D,s as O,t as k,u as A,w as j,x as M}from"./charts-De9ppc3a.js";import{n as N,r as P,t as F}from"./probe-CbbFW0Eg.js";import{n as I,r as L,t as R}from"./readback-C6WbEPkA.js";import{po as z}from"./entry-preview-BpX85BBF.js";var B=Object.freeze({startTime:0,endTime:1,peakTime:2,length:3,peakValue:4,baseValue:5,amplitude:6,leftSlope:7,rightSlope:8,integral:9});Object.freeze({startAtSeriesStart:1,endAtSeriesEnd:2,startAtOtherSeason:4,endAtOtherSeason:8});function V(t,n=new Float32Array(4)){let r=`getGPURasterPhenologyMetricsParameterValues`;c(r,`startFraction`,t.startFraction,Number.MIN_VALUE,1),c(r,`endFraction`,t.endFraction,Number.MIN_VALUE,1),c(r,`minimumAmplitude`,t.minimumAmplitude,0);let i=Math.max(t.startFraction,t.endFraction),a=t.secondSeasonMinimumFraction??i;e(r,Number.isFinite(a)&&a>=i&&a<=1,`secondSeasonMinimumFraction must be at least max(startFraction, endFraction) ${i} and at most 1; received ${a}`);let o=Math.fround(t.startFraction),s=Math.fround(t.endFraction),l=t.secondSeasonMinimumFraction===void 0?Math.max(o,s):Math.fround(a);return e(r,l>=Math.max(o,s)&&l<=1,`encoded secondSeasonMinimumFraction must be at least encoded startFraction/endFraction ${Math.max(o,s)} and at most 1; received ${l}`),n.set([o,s,t.minimumAmplitude,l]),n}var H=class{id;props;chunkPlan;estimatedCommandNodeCount;ticksPerYear;constructor(n){this.props=n;let i=n.id??`raster-phenology-metrics`;this.id=i,o(i,n,{"dateAxis.acquisitionTimes":{required:n.dateAxis!==void 0,viewType:`data`,formats:[`uint32x2`]},smoothed:{required:!0,viewType:`either`,formats:[`float32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"output.metrics":{required:!0,viewType:`either`,formats:[`float32`]},"output.flags":{required:!0,viewType:`either`,formats:[`uint32`]},"output.seasonCount":{required:!0,viewType:`either`,formats:[`uint32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]}}),n={...n,output:{...n.output},...n.dateAxis?{dateAxis:{...n.dateAxis}}:{}},this.props=n,s(i,`cellCount`,n.cellCount),s(i,`sliceCount`,n.sliceCount,2,256),s(i,`maximumSeasonCount`,n.maximumSeasonCount,1,2);let a=n.cellCount*n.sliceCount;s(i,`cellCount times sliceCount`,a);let c=n.cellCount*n.maximumSeasonCount;e(i,n.smoothed.length>=a,`smoothed must hold cellCount times sliceCount entries`),e(i,n.output.metrics.length>=c*10&&n.output.flags.length>=c,`output.metrics must hold 10 entries and output.flags one per cell and season`),e(i,n.output.seasonCount.length>=n.cellCount&&n.output.status.length>=n.cellCount,`output.seasonCount and output.status must hold one entry per cell`),e(i,n.parameters.length>=4,`parameters must hold 4 entries`),this.ticksPerYear=n.dateAxis?d(i,n.dateAxis,n.sliceCount):0,this.chunkPlan=r(this.id,n.cellCount,{smoothed:{view:n.smoothed,entriesPerCell:n.sliceCount},"output.metrics":{view:n.output.metrics,entriesPerCell:n.maximumSeasonCount*10},"output.flags":{view:n.output.flags,entriesPerCell:n.maximumSeasonCount},"output.seasonCount":{view:n.output.seasonCount,entriesPerCell:1},"output.status":{view:n.output.status,entriesPerCell:1}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount,t(this.id,this.getInputs(),this.getOutputs(),this.chunkPlan)}getInputs(){return[...this.props.dateAxis?[this.props.dateAxis.acquisitionTimes]:[],this.props.smoothed,this.props.parameters]}getOutputs(){let{metrics:e,flags:t,seasonCount:n,status:r}=this.props.output;return[e,t,n,r]}getCommandNodes(e){let{props:t,id:r}=this,{sliceCount:o,maximumSeasonCount:s,smoothed:c,parameters:d,output:m}=t,h=t.dateAxis;n(r,e,this.getInputs(),this.getOutputs()),h&&f(r,e,h);let g=e=>h?`times[${e}]`:`f32(${e})`;return a(e,this.chunkPlan,{id:r,operation:`GPURasterPhenologyMetrics`,invocationCount:t.cellCount,workgroupSize:64,bindings:[i(`smoothed`,c),i(`parameters`,d),...h?[u(h)]:[],i(`metrics`,m.metrics,!0),i(`flags`,m.flags,!0),i(`seasonCount`,m.seasonCount,!0),i(`status`,m.status,!0)],declarations:`${l}
${h?p(this.ticksPerYear,o):``}
fn curve(cell: u32, slice: u32) -> f32 { return smoothed[smoothedOffset + cell * ${o}u + slice]; }`,body:`let startFraction = parameters[parametersOffset];
let endFraction = parameters[parametersOffset + 1u];
let minimumAmplitude = parameters[parametersOffset + 2u];
let secondFraction = parameters[parametersOffset + 3u];
${h?`var times: array<f32, ${o}>;`:``}
var lowest = curve(index, 0u);
var highest = lowest;
var allFinite = true;
for (var slice = 0u; slice < ${o}u; slice++) {
  ${h?`times[slice] = rasterSliceYears(slice);`:``}
  let value = curve(index, slice);
  if (!finite(value)) { allFinite = false; }
  lowest = min(lowest, value);
  highest = max(highest, value);
}
let amplitude = highest - lowest;
var code = 0u;
if (!allFinite) { code = 1u; }
else if (!(amplitude > 0.0) || amplitude < minimumAmplitude) { code = 2u; }
var found = 0u;
var season: array<array<f32, 10>, ${s}>;
var seasonFlags: array<u32, ${s}>;
if (code == 0u) {
  let startLevel = lowest + startFraction * amplitude;
  let endLevel = lowest + endFraction * amplitude;
  var excludedLow = 1u;
  var excludedHigh = 0u;
  var hasExcluded = false;
  for (var candidateSeason = 0u; candidateSeason < ${s}u; candidateSeason++) {
    var peak = 0xffffffffu;
    var peakValue = 0.0;
    for (var slice = 0u; slice < ${o}u; slice++) {
      if (hasExcluded && slice >= excludedLow && slice <= excludedHigh) { continue; }
      let value = curve(index, slice);
      if (peak == 0xffffffffu || value > peakValue) { peak = slice; peakValue = value; }
    }
    if (peak == 0xffffffffu) { break; }
    if (candidateSeason > 0u && peakValue < lowest + secondFraction * amplitude) { break; }
    var lower = 0u;
    var upper = ${o-1}u;
    if (hasExcluded) {
      if (peak < excludedLow) { upper = excludedLow - 1u; } else { lower = excludedHigh + 1u; }
    }
    var boundaryFlags = 0u;
    var startTime = ${g(`lower`)};
    var startValue = curve(index, lower);
    var leftIndex = lower;
    var crossing = peak;
    var crossed = false;
    while (crossing > lower) {
      crossing--;
      if (curve(index, crossing) < startLevel) { crossed = true; break; }
    }
    if (crossed) {
      let below = curve(index, crossing);
      let above = curve(index, crossing + 1u);
      startValue = startLevel;
      startTime = ${g(`crossing`)} + (startLevel - below) / (above - below) * (${g(`crossing + 1u`)} - ${g(`crossing`)});
      leftIndex = crossing + 1u;
    } else {
      boundaryFlags |= select(4u, 1u, lower == 0u);
    }
    var endTime = ${g(`upper`)};
    var endValue = curve(index, upper);
    var rightIndex = upper;
    crossing = peak;
    crossed = false;
    while (crossing < upper) {
      crossing++;
      if (curve(index, crossing) < endLevel) { crossed = true; break; }
    }
    if (crossed) {
      let above = curve(index, crossing - 1u);
      let below = curve(index, crossing);
      endValue = endLevel;
      endTime = ${g(`crossing - 1u`)} + (above - endLevel) / (above - below) * (${g(`crossing`)} - ${g(`crossing - 1u`)});
      rightIndex = crossing - 1u;
    } else {
      boundaryFlags |= select(8u, 2u, upper == ${o-1}u);
    }
    var integral = 0.0;
    var previousTime = startTime;
    var previousHeight = startValue - lowest;
    for (var slice = leftIndex; slice <= rightIndex; slice++) {
      let height = curve(index, slice) - lowest;
      integral += 0.5 * (height + previousHeight) * (${g(`slice`)} - previousTime);
      previousTime = ${g(`slice`)};
      previousHeight = height;
    }
    integral += 0.5 * ((endValue - lowest) + previousHeight) * (endTime - previousTime);
    let peakTime = ${g(`peak`)};
    var entry: array<f32, 10>;
    entry[0] = startTime;
    entry[1] = endTime;
    entry[2] = peakTime;
    entry[3] = endTime - startTime;
    entry[4] = peakValue;
    entry[5] = lowest;
    entry[6] = peakValue - lowest;
    entry[7] = select(missing(), (peakValue - startValue) / (peakTime - startTime), peakTime > startTime);
    entry[8] = select(missing(), (endValue - peakValue) / (endTime - peakTime), endTime > peakTime);
    entry[9] = integral;
    season[candidateSeason] = entry;
    seasonFlags[candidateSeason] = boundaryFlags;
    hasExcluded = true;
    excludedLow = leftIndex;
    excludedHigh = rightIndex;
    found++;
  }
  ${s===2?`  if (found == 2u && season[1][2] < season[0][2]) {
    let swapped = season[0];
    season[0] = season[1];
    season[1] = swapped;
    let swappedFlags = seasonFlags[0];
    seasonFlags[0] = seasonFlags[1];
    seasonFlags[1] = swappedFlags;
  }`:``}
}
status[statusOffset + index] = code;
seasonCount[seasonCountOffset + index] = found;
for (var slot = 0u; slot < ${s}u; slot++) {
  flags[flagsOffset + index * ${s}u + slot] = select(0u, seasonFlags[slot], slot < found);
  for (var field = 0u; field < 10u; field++) {
    metrics[metricsOffset + (index * ${s}u + slot) * 10u + field] = select(missing(), season[slot][field], slot < found);
  }
}`})}},U=52,W=2,G=10,[K]=D(1),q=[-.2,1],J=_({parameters:z,caption:`Synthetic one-year cycle on measured Dixie NDVI levels, two seasons in the east; Whittaker-smoothed first.`,createInputs:async({aspect:e,random:t,reportInputProgress:n})=>{let r=await M(e,t,{sliceCount:U,yearCount:1,phaseDrift:.1,doubleSeasonFrom:.62},n);return{...r,observed:r.observe(.1,.05)}},build(e,t){let{grid:n,sliceCount:r}=t,i=e.upload(`series`,`float32`,t.observed),a=e.allocate(`whittaker-parameters`,`float32`,2);a.write(h({smoothingParameter:3}));let o=e.allocate(`phenology-parameters`,`float32`,4),s=y(e,t.times),c=e.allocate(`smoothed`,`float32`,n.cellCount*r),l={metrics:e.allocate(`metrics`,`float32`,n.cellCount*W*G),flags:e.allocate(`flags`,`uint32`,n.cellCount*W),seasonCount:e.allocate(`season-count`,`uint32`,n.cellCount),status:e.allocate(`status`,`uint32`,n.cellCount)};return e.graph.add(new g({cellCount:n.cellCount,sliceCount:r,values:i.view,parameters:a.view,reweightFunction:`upper-envelope`,dateAxis:s,output:{smoothed:c.view,status:e.allocate(`whittaker-status`,`uint32`,n.cellCount).view}})),e.graph.add(new H({cellCount:n.cellCount,sliceCount:r,maximumSeasonCount:W,smoothed:c.view,parameters:o.view,dateAxis:s,output:{metrics:l.metrics.view,flags:l.flags.view,seasonCount:l.seasonCount.view,status:l.status.view}})),{outputs:{...l,smoothed:c,blank:R(e,`blank`,n.cellCount),level:e.upload(`level`,`float32`,t.level),observations:k(e,`observations`,r),curve:k(e,`curve`,r),peaks:k(e,`peaks`,W)},update:e=>o.write(V({startFraction:e.startFraction,endFraction:e.endFraction,minimumAmplitude:e.minimumAmplitude,secondSeasonMinimumFraction:Math.max(e.secondSeasonMinimumFraction,e.startFraction,e.endFraction)}))}},async afterRun({outputs:e,inputs:t,upload:n}){let[r,i]=await Promise.all([I(e.metrics),L(e.seasonCount)]);return{map:n(`start-map`,`float32`,Float32Array.from({length:t.grid.cellCount},(e,t)=>i[t]>0?r[t*W*G+B.startTime]:NaN))}},interaction:{kind:`probe`,hint:`probe a pixel`,rest:[.72,.5],resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{grid:o,sliceCount:s}=t,c=P(o,i,e),l=t.observed.subarray(c.index*s,(c.index+1)*s),u=a(n.smoothed),d=a(n.metrics),f=a(n.seasonCount),p=u?u.subarray(c.index*s,(c.index+1)*s):[],h=Array.from(t.years);C(n.observations,h,l),C(n.curve,h,p);let g=[t.years[0],t.years[s-1]],_=S(t.times),y=f?f[c.index]:0,b=(e,t)=>d?d[(c.index*W+e)*G+B[t]]:NaN,x=[],w=[],D=[N(o,i,c),T(i,K)];for(let e=0;e<y;e++)x.push(b(e,`peakTime`)),w.push(b(e,`peakValue`)),D.push(E(i,K,g,b(e,`startTime`),!0),E(i,K,g,b(e,`endTime`),!0));if(y>0){let e=b(0,`baseValue`),t=b(0,`amplitude`);D.push(O(i,K,q,e+r.startFraction*t),O(i,K,q,e+r.endFraction*t))}C(n.peaks,x,w);let k=e=>j(BigInt(Math.round(_+e*m))).slice(5);return{spotlight:null,glyphs:D,readout:f?y===0?`no season · amplitude under ${v(r.minimumAmplitude)} · ${F(o,c)}`:`${y} season${y>1?`s`:``} · ${k(b(0,`startTime`))} to ${k(b(0,`endTime`))} · ${F(o,c)}`:`reading the curve`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>{let i=[e.years[0],e.years[e.sliceCount-1]];return[A(t.level,e.grid,e.grid.mapLeft,{context:!0,ramp:`sequential`,range:[0,1]}),A(n?.map??t.blank,e.grid,e.grid.mapLeft,{ramp:`sequential`,range:[-.8,.3]}),b(t.observations,K,q,i,x(r),4),b(t.curve,K,q,i,w(r,0),3),b(t.peaks,K,q,i,w(r,1),7)]}});export{J as default};