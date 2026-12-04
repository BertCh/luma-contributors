import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./raster-band-utils-CSuUYOxG.js";import{a as n,i as r,n as i,t as a}from"./raster-time-series-chunks-iSY6cphH.js";import{n as o}from"./construction-snapshot-DoJVhTks.js";import{T as s,_ as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d,i as f,t as p}from"./raster-kernel-utils-DFXVd3el.js";import{a as m,c as h,o as g}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{n as _}from"./define-run-CmSjKmXo.js";import{c as v}from"./pointer-overlay-BrluZLp7.js";import{T as y,a as b,c as x,d as S,f as C,g as w,m as T,n as E,o as D,r as O,t as k,u as A,x as j}from"./charts-De9ppc3a.js";import{n as M,r as N,t as P}from"./probe-CbbFW0Eg.js";import{r as F,t as I}from"./readback-C6WbEPkA.js";import{go as L}from"./entry-preview-BpX85BBF.js";var R=2048;function z(e,n=new Float32Array(3)){return t(`getGPURasterHANTSParameterValues`,n,3),u(`getGPURasterHANTSParameterValues`,`period`,e.period,0),n[0]=e.period,n[1]=e.fitErrorTolerance,n[2]=e.degreeOfOverdetermination??1,n}function B(e){let t=o(e,[`id`,`cellCount`,`sliceCount`,`values`,`mask`,`parameters`,`harmonicCount`,`rejectionSide`,`rejectionPassCount`,`dateAxis`,`output`]),{dateAxis:n,output:r,...i}=t,a=n&&o(n,[`acquisitionTimes`,`temporalContext`]);return Object.freeze({...i,...Object.hasOwn(t,`dateAxis`)?{dateAxis:a&&Object.freeze({...a,temporalContext:a.temporalContext&&o(a.temporalContext,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`])})}:{},output:r&&o(r,[`smoothed`,`coefficients`,`status`,`diagnostics`])})}var V=class{id;props;estimatedCommandNodeCount;chunkProps;rejectionPassCount;rejectionSide;ticksPerYear;constructor(t){let r=B(t);this.props=r,s(r.id??`raster-hants`,r,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"dateAxis.acquisitionTimes":{required:!!r.dateAxis,viewType:`data`,formats:[`uint32x2`]},"output.smoothed":{required:!0,viewType:`either`,formats:[`float32`]},"output.coefficients":{required:!0,viewType:`either`,formats:[`float32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]},"output.diagnostics":{required:!1,viewType:`either`,formats:[`uint32`]}});let a=r.id??`raster-hants`;this.id=a;let o=r.rejectionPassCount??8;this.rejectionPassCount=o;let u=r.rejectionSide??`low`;this.rejectionSide=u,c(a,`cellCount`,r.cellCount),c(a,`sliceCount`,r.sliceCount,1,256),c(a,`harmonicCount`,r.harmonicCount,1);let d=2*r.harmonicCount+1;e(a,Number.isInteger(o)&&o>=0&&o<=16,`rejectionPassCount must be an integer in [0, 16]`),e(a,u===`low`||u===`high`||u===`both`,`rejectionSide must be 'low', 'high' or 'both'`),e(a,Math.max(r.sliceCount*d+d*d+2*d+8,r.sliceCount*d+r.sliceCount+Math.ceil(r.sliceCount/32)+d+64)<=R,`per-thread QR working memory (sliceCount ${r.sliceCount}, ${d} coefficients) must fit ${R} floats`);let f=r.cellCount*r.sliceCount;c(a,`cellCount times sliceCount`,f),e(a,[r.values,r.mask,r.output.smoothed].every(e=>!e||e.length>=f),`values, mask and output.smoothed must hold cellCount times sliceCount entries`),e(a,r.output.coefficients.length>=r.cellCount*d,`output.coefficients must hold ${d} entries per cell`),e(a,r.output.status.length>=r.cellCount,`output.status must hold one entry per cell`),e(a,!r.output.diagnostics||r.output.diagnostics.length>=r.cellCount*2,`output.diagnostics must hold two entries per cell`),e(a,r.parameters.length>=3,`parameters must hold 3 entries`),this.ticksPerYear=r.dateAxis?h(a,r.dateAxis,r.sliceCount):0,this.chunkProps=i(a,r,{values:r.sliceCount,mask:r.sliceCount,"output.smoothed":r.sliceCount,"output.coefficients":d,"output.status":1,"output.diagnostics":2}),this.estimatedCommandNodeCount=this.chunkProps.length*1,l(a,this.estimatedCommandNodeCount);let p=this.getInputs(),m=this.getOutputs();n(a,p,m,[{inputs:p,outputs:m}])}getInputs(){let{values:e,mask:t,parameters:n}=this.props;return[e,n,...t?[t]:[],...this.props.dateAxis?[this.props.dateAxis.acquisitionTimes]:[]]}getOutputs(){let{smoothed:e,coefficients:t,status:n,diagnostics:r}=this.props.output;return[e,t,n,...r?[r]:[]]}getCommandNodes(e){return r(e,this.id,[...this.getInputs(),...this.getOutputs()]),this.chunkProps.flatMap((t,n)=>this.getChunkCommandNodes(e,{...t,id:`${this.id}-chunk-${n}`}))}getChunkCommandNodes(e,t){let{rejectionPassCount:n,rejectionSide:r}=this,i=t.id,{sliceCount:o,harmonicCount:s,values:c,mask:l,parameters:u,dateAxis:h,output:_}=t,v=2*s+1,y=h?`rasterSliceYears(slice)`:`f32(slice) - ${(o-1)*.5}`,b=r===`both`?`abs(residual)`:r===`low`?`-residual`:`residual`;return[a(e,{id:i,operation:`GPURasterHANTS`,invocationCount:t.cellCount,workgroupSize:8,bindings:[d(`values`,c),d(`parameters`,u),...l?[d(`mask`,l)]:[],...h?[m(h)]:[],d(`smoothed`,_.smoothed,!0),d(`coefficients`,_.coefficients,!0),d(`status`,_.status,!0),..._.diagnostics?[d(`diagnostics`,_.diagnostics,!0)]:[]],declarations:`${p}
${h?g(this.ticksPerYear,o):``}
${f(o,v)}
fn getHarmonicColumn(slice: u32, column: u32, period: f32) -> f32 {
  if (column == 0u) { return 1.0; }
  let harmonic = (column + 1u) / 2u;
  let angle = 6.283185307179586 * f32(harmonic) * (${y}) / period;
  return select(sin(angle), cos(angle), column % 2u == 1u);
}`,body:`let period = parameters[parametersOffset];
let tolerance = parameters[parametersOffset + 1u];
let overdetermination = u32(max(parameters[parametersOffset + 2u], 0.0));
let minimumSupport = ${v}u + overdetermination;
var keptMask: array<u32, ${Math.ceil(o/32)}>;
var keptCount = 0u;
for (var slice = 0u; slice < ${o}u; slice++) {
  let source = index * ${o}u + slice;
  if (finite(values[valuesOffset + source]) ${l?`&& mask[maskOffset + source] != 0u`:``}) { keptMask[slice / 32u] |= 1u << (slice % 32u); keptCount++; }
}
var code = 0u;
var fitted: LeastSquaresResult;
var rejected = 0u;
var passesUsed = 0u;
if (keptCount < minimumSupport) {
  code = 1u;
} else {
  var finished = false;
  for (var iteration = 0u; iteration <= ${n}u; iteration++) {
    var design: array<f32, ${o*v}>;
    var response: array<f32, ${o}>;
    for (var slice = 0u; slice < ${o}u; slice++) {
      if ((keptMask[slice / 32u] & (1u << (slice % 32u))) == 0u) { continue; }
      response[slice] = values[valuesOffset + index * ${o}u + slice];
      for (var column = 0u; column < ${v}u; column++) { design[column * ${o}u + slice] = getHarmonicColumn(slice, column, period); }
    }
    fitted = leastSquares(design, response);
    passesUsed = iteration + 1u;
    if (!fitted.valid) { code = 2u; finished = true; break; }
    var worst = 0xffffffffu;
    var worstMagnitude = tolerance;
    for (var slice = 0u; slice < ${o}u; slice++) {
      if ((keptMask[slice / 32u] & (1u << (slice % 32u))) == 0u) { continue; }
      var prediction = 0.0;
      for (var column = 0u; column < ${v}u; column++) { prediction += fitted.coefficients[column] * getHarmonicColumn(slice, column, period); }
      let residual = values[valuesOffset + index * ${o}u + slice] - prediction;
      if (${b} > worstMagnitude) { worstMagnitude = ${b}; worst = slice; }
    }
    if (worst == 0xffffffffu || keptCount <= minimumSupport) { finished = true; break; }
    if (iteration == ${n}u) { break; }
    keptMask[worst / 32u] &= ~(1u << (worst % 32u));
    keptCount--;
    rejected++;
  }
  if (!finished) { code = 8u; }
}
let published = code == 0u || code == 8u;
for (var column = 0u; column < ${v}u; column++) {
  coefficients[coefficientsOffset + index * ${v}u + column] = select(missing(), fitted.coefficients[column], published);
}
for (var slice = 0u; slice < ${o}u; slice++) {
  var prediction = 0.0;
  if (published) {
    for (var column = 0u; column < ${v}u; column++) { prediction += fitted.coefficients[column] * getHarmonicColumn(slice, column, period); }
  }
  smoothed[smoothedOffset + index * ${o}u + slice] = select(missing(), prediction, published);
}
status[statusOffset + index] = code;
${_.diagnostics?`diagnostics[diagnosticsOffset + index * 2u] = rejected; diagnostics[diagnosticsOffset + index * 2u + 1u] = passesUsed;`:``}`})]}},H=64,U=.06,[W]=O(1),G=[-.2,1],K=_({parameters:L,rebuildOn:[`harmonicCount`,`rejectionPassCount`],buildCache:6,caption:`Synthetic seasonal cycle on measured Dixie NDVI levels with cloud dips and gaps; 64 irregular dates.`,createInputs:async({aspect:e,random:t,reportInputProgress:n})=>{let r=await j(e,t,{sliceCount:H,yearCount:3},n);return{...r,observed:r.observe(.12,U)}},build(e,t,n){let{grid:r,sliceCount:i}=t,a=Math.round(n.harmonicCount),o=e.upload(`series`,`float32`,t.observed),s=e.allocate(`parameters`,`float32`,3),c={smoothed:e.allocate(`smoothed`,`float32`,r.cellCount*i),coefficients:e.allocate(`coefficients`,`float32`,r.cellCount*(2*a+1)),status:e.allocate(`status`,`uint32`,r.cellCount),diagnostics:e.allocate(`diagnostics`,`uint32`,r.cellCount*2)};return e.graph.add(new V({cellCount:r.cellCount,sliceCount:i,values:o.view,parameters:s.view,harmonicCount:a,rejectionSide:`low`,rejectionPassCount:Math.round(n.rejectionPassCount),dateAxis:y(e,t.times),output:{smoothed:c.smoothed.view,coefficients:c.coefficients.view,status:c.status.view,diagnostics:c.diagnostics.view}})),{outputs:{...c,blank:I(e,`blank`,r.cellCount),level:e.upload(`level`,`float32`,t.level),kept:k(e,`kept`,i),rejected:k(e,`rejected`,i),curve:k(e,`curve`,i),lowerBand:k(e,`lower-band`,i),upperBand:k(e,`upper-band`,i)},update:e=>{t.observed=t.observe(e.cloudFraction,U),o.write(t.observed),s.write(z({period:1,fitErrorTolerance:e.fitErrorTolerance}))}}},async afterRun({outputs:e,inputs:t,upload:n}){let r=await F(e.diagnostics);return{map:n(`rejected-map`,`float32`,Float32Array.from({length:t.grid.cellCount},(e,n)=>t.level[n]>0?r[n*2]:NaN))}},interaction:{kind:`probe`,hint:`probe a pixel`,rest:[.72,.5],resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{grid:o,sliceCount:s}=t,c=N(o,i,e),l=t.observed.subarray(c.index*s,(c.index+1)*s),u=a(n.smoothed),d=a(n.status),f=a(n.diagnostics),p=u?Array.from(u.subarray(c.index*s,(c.index+1)*s)):[],m=Array.from(t.years),h=r.fitErrorTolerance,g=f?f[c.index*2]:0,_=new Set(m.map((e,t)=>t).filter(e=>Number.isFinite(l[e]-p[e])).sort((e,t)=>l[e]-p[e]-(l[t]-p[t])).slice(0,g)),y=m.map((e,t)=>!_.has(t));w(n.kept,m,l.map((e,t)=>y[t]?e:NaN)),w(n.rejected,m,l.map((e,t)=>y[t]?NaN:e)),w(n.curve,m,p),w(n.lowerBand,m,p.map(e=>e-h)),w(n.upperBand,m,p.map(e=>e+h));let b=[t.years[0],t.years[s-1]];return{spotlight:null,glyphs:[M(o,i,c),D(i,W),...T(i,W,b,S(t.times))],readout:d&&f?d[c.index]===0||d[c.index]===8?`rejected ${f[c.index*2]} · passes ${f[c.index*2+1]} · tolerance ${v(h)} · ${P(o,c)}`:`too few valid observations`:`reading the fit`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>{let i=[e.years[0],e.years[e.sliceCount-1]];return[A(t.level,e.grid,e.grid.mapLeft,{context:!0,ramp:`sequential`,range:[0,1]}),A(n?.map??t.blank,e.grid,e.grid.mapLeft,{ramp:`sequential`,range:[0,14]}),b(t.lowerBand,W,G,i,C(r,.8),1.8),b(t.upperBand,W,G,i,C(r,.8),1.8),b(t.kept,W,G,i,x(r),4.5),b(t.rejected,W,G,i,E(r,1),4.5),b(t.curve,W,G,i,E(r,0),3)]}});export{K as default};