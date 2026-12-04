import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{l as r}from"./raster-band-utils-CSuUYOxG.js";import{a as i,i as a,n as o,r as s,t as c}from"./raster-time-series-chunks-iSY6cphH.js";import{C as l,T as u,_ as d,n as f,v as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,i as g,t as _}from"./raster-kernel-utils-DFXVd3el.js";import{a as v,c as y,o as b}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{t as x}from"./raster-harmonic-trend-design-wgsl-DiyAnFyi.js";import{n as S}from"./define-run-CmSjKmXo.js";import{p as C}from"./inputs-whB07slW.js";import{c as w}from"./pointer-overlay-BrluZLp7.js";import{T,a as E,c as D,d as O,g as k,m as A,n as j,o as M,r as N,s as P,t as F,u as I,y as L}from"./charts-De9ppc3a.js";import{n as R,r as z,t as B}from"./probe-CbbFW0Eg.js";import{ho as V}from"./entry-preview-BpX85BBF.js";var H=4096,U=f,W=2048;function G(e,t=new Float32Array(1)){return r(`getGPURasterHarmonicRegressionParameterValues`,t,1),m(`getGPURasterHarmonicRegressionParameterValues`,`period`,e.period,0),t[0]=e.period,t}var K=class{props;id;estimatedCommandNodeCount;mode;chunkProps;ticksPerYear;constructor(e){this.props=e,u(e.id??`raster-harmonic-regression`,e,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"dateAxis.acquisitionTimes":{required:!0,viewType:`data`,formats:[`uint32x2`]},"output.coefficients":{required:!0,viewType:`either`,formats:[`float32`]},"output.summary":{required:!0,viewType:`either`,formats:[`uint32`]},"output.fitted":{required:!1,viewType:`either`,formats:[`float32`]},"output.rmse":{required:!1,viewType:`either`,formats:[`float32`]}});let n=e.id??`raster-harmonic-regression`;this.id=n,this.mode=e.mode??`storage`,t(n,this.mode===`storage`||this.mode===`reference`,`mode must be 'storage' or 'reference'`),d(n,`cellCount`,e.cellCount),d(n,`sliceCount`,e.sliceCount,1,this.mode===`reference`?256:H),d(n,`harmonicCount`,e.harmonicCount,1);let r=2+2*e.harmonicCount;t(n,(this.mode===`reference`?Math.max(e.sliceCount*r+r*r+2*r+8,e.sliceCount*r+2*e.sliceCount+r+64):r*r+2*r+8)<=W,`per-thread QR working memory (sliceCount ${e.sliceCount}, ${r} coefficients) must fit ${W} floats`);let a=e.cellCount*e.sliceCount;d(n,`cellCount times sliceCount`,a),t(n,[e.values,e.mask,e.output.fitted].every(e=>!e||e.length>=a),`values, mask and output.fitted must hold cellCount times sliceCount entries`),t(n,e.output.coefficients.length>=e.cellCount*r,`output.coefficients must hold ${r} entries per cell`),t(n,!e.output.rmse||e.output.rmse.length>=e.cellCount,`output.rmse must hold one entry per cell`),t(n,e.output.summary.length>=e.cellCount*2,`output.summary must hold two entries per cell`),t(n,e.parameters.length>=1,`parameters must hold 1 entries`),this.ticksPerYear=y(n,e.dateAxis,e.sliceCount);let c={values:e.sliceCount,mask:e.sliceCount,"output.coefficients":r,"output.summary":2,"output.fitted":e.sliceCount,"output.rmse":1},l=o(n,e,c);if(this.chunkProps=this.mode===`storage`?s(l,c,Math.floor(U/(e.sliceCount*r*Float32Array.BYTES_PER_ELEMENT))):l,this.mode===`storage`)for(let t of this.chunkProps)d(n,`QR basis scratch entries`,t.cellCount*e.sliceCount*r);this.estimatedCommandNodeCount=this.chunkProps.length*(this.mode===`storage`&&e.output.fitted?2:1),p(n,this.estimatedCommandNodeCount);let f=this.getInputs(),m=this.getOutputs();i(n,f,m,[{inputs:f,outputs:this.mode===`reference`?m:m.filter(t=>t!==e.output.fitted)},...this.mode===`storage`?this.chunkProps.flatMap(e=>e.output.fitted?[{inputs:[e.parameters,e.dateAxis.acquisitionTimes,e.output.coefficients,e.output.summary],outputs:[e.output.fitted]}]:[]):[]])}getInputs(){let{values:e,mask:t,parameters:n}=this.props;return[e,n,...t?[t]:[],...this.props.dateAxis?[this.props.dateAxis.acquisitionTimes]:[]]}getOutputs(){let{coefficients:e,summary:t,fitted:n,rmse:r}=this.props.output;return[e,t,...n?[n]:[],...r?[r]:[]]}getCommandNodes(e){if(a(e,this.id,[...this.getInputs(),...this.getOutputs()]),this.mode===`storage`){d(this.id,`storage binding count`,6+ +!!this.props.mask+ +!!this.props.output.rmse,1,e.device.limits.maxStorageBuffersPerShaderStage);for(let t of this.chunkProps)l(e.device,this.id,`QR basis scratch`,t.cellCount*this.props.sliceCount*(2+2*this.props.harmonicCount)*Float32Array.BYTES_PER_ELEMENT,`reduce the cell count per chunk or sliceCount`)}return this.chunkProps.flatMap((t,n)=>this.getChunkCommandNodes(e,{...t,id:`${this.id}-chunk-${n}`}))}getChunkCommandNodes(e,t){if(this.mode===`storage`)return this.getStorageCommandNodes(e,t);let n=t.id,{sliceCount:r,harmonicCount:i,values:a,mask:o,parameters:s,dateAxis:l,output:u}=t,d=2+2*i;return[c(e,{id:n,operation:`GPURasterHarmonicRegression`,invocationCount:t.cellCount,workgroupSize:8,bindings:[h(`values`,a),h(`parameters`,s),...o?[h(`mask`,o)]:[],v(l),h(`coefficients`,u.coefficients,!0),h(`summary`,u.summary,!0),...u.fitted?[h(`fitted`,u.fitted,!0)]:[],...u.rmse?[h(`rmse`,u.rmse,!0)]:[]],declarations:`${_}
${b(this.ticksPerYear,r)}
${x(r)}
${g(r,d)}`,body:`fillRasterSliceYears();
let period = parameters[parametersOffset];
var design: array<f32, ${r*d}>;
var response: array<f32, ${r}>;
var count = 0u;
for (var slice = 0u; slice < ${r}u; slice++) {
  let source = index * ${r}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${o?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
  response[slice] = value;
  count++;
  for (var column = 0u; column < ${d}u; column++) { design[column * ${r}u + slice] = getHarmonicTrendColumn(slice, column, period); }
}
var code = 1u;
var fit: LeastSquaresResult;
if (count > ${d}u) {
  fit = leastSquares(design, response);
  code = select(2u, 0u, fit.valid);
}
for (var column = 0u; column < ${d}u; column++) {
  coefficients[coefficientsOffset + index * ${d}u + column] = select(missing(), fit.coefficients[column], code == 0u);
}
summary[summaryOffset + index * 2u] = code;
summary[summaryOffset + index * 2u + 1u] = count;
${u.fitted?`for (var slice = 0u; slice < ${r}u; slice++) {
  var prediction = 0.0;
  for (var column = 0u; column < ${d}u; column++) { prediction += fit.coefficients[column] * getHarmonicTrendColumn(slice, column, period); }
  fitted[fittedOffset + index * ${r}u + slice] = select(missing(), prediction, code == 0u);
}`:``}
${u.rmse?`rmse[rmseOffset + index] = select(missing(), sqrt(fit.residual / f32(count - min(count, ${d}u))), code == 0u);`:``}`})]}getStorageCommandNodes(t,r){let{sliceCount:i,harmonicCount:a,values:o,mask:s,parameters:l,dateAxis:u,output:d}=r,f=r.id,p=2+2*a,m=n(t,`${f}-qr-basis`,`float32`,r.cellCount*i*p,e.STORAGE),g=`${_}
${b(this.ticksPerYear,i)}
${x(i).replace(/var<private> sliceYears:[\s\S]*?fn getHarmonicTrendColumn/,`fn getHarmonicTrendColumn`).replaceAll(`sliceYears[slice]`,`rasterSliceYears(slice)`)}`,y=[c(t,{id:f,operation:`GPURasterHarmonicRegression`,variant:`storage-qr`,invocationCount:r.cellCount,workgroupSize:8,bindings:[h(`values`,o),h(`parameters`,l),...s?[h(`mask`,s)]:[],v(u),h(`qrBasis`,m,!0),h(`coefficients`,d.coefficients,!0),h(`summary`,d.summary,!0),...d.rmse?[h(`rmse`,d.rmse,!0)]:[]],declarations:`${g}
fn isHarmonicObservationPresent(cell: u32, slice: u32) -> bool {
  let source = cell * ${i}u + slice;
  return finite(values[valuesOffset + source]) ${s?`&& mask[maskOffset + source] != 0u`:``};
}
fn getHarmonicResponse(cell: u32, slice: u32) -> f32 {
  if (!isHarmonicObservationPresent(cell, slice)) { return 0.0; }
  return values[valuesOffset + cell * ${i}u + slice];
}
fn getMaskedHarmonicColumn(cell: u32, slice: u32, column: u32, period: f32) -> f32 {
  if (!isHarmonicObservationPresent(cell, slice)) { return 0.0; }
  return getHarmonicTrendColumn(slice, column, period);
}
${q(i,p)}`,body:`let period = parameters[parametersOffset];
let basisBase = qrBasisOffset + index * ${i*p}u;
var count = 0u;
for (var slice = 0u; slice < ${i}u; slice++) {
  if (isHarmonicObservationPresent(index, slice)) { count++; }
  for (var column = 0u; column < ${p}u; column++) {
    qrBasis[basisBase + column * ${i}u + slice] = getMaskedHarmonicColumn(index, slice, column, period);
  }
}
var code = 1u;
var fit: LeastSquaresResult;
if (count > ${p}u) {
  fit = leastSquares(index, period);
  code = select(2u, 0u, fit.valid);
}
for (var column = 0u; column < ${p}u; column++) {
  coefficients[coefficientsOffset + index * ${p}u + column] = select(missing(), fit.coefficients[column], code == 0u);
}
summary[summaryOffset + index * 2u] = code;
summary[summaryOffset + index * 2u + 1u] = count;
${d.rmse?`rmse[rmseOffset + index] = select(missing(), sqrt(fit.residual / f32(count - min(count, ${p}u))), code == 0u);`:``}`})];return d.fitted&&y.push(c(t,{id:`${f}-fitted`,operation:`GPURasterHarmonicRegression`,variant:`fitted`,invocationCount:r.cellCount,workgroupSize:8,bindings:[h(`parameters`,l),v(u),h(`coefficients`,d.coefficients),h(`summary`,d.summary),h(`fitted`,d.fitted,!0)],declarations:g,body:`let period = parameters[parametersOffset];
let code = summary[summaryOffset + index * 2u];
for (var slice = 0u; slice < ${i}u; slice++) {
  var prediction = 0.0;
  for (var column = 0u; column < ${p}u; column++) {
    prediction += coefficients[coefficientsOffset + index * ${p}u + column] * getHarmonicTrendColumn(slice, column, period);
  }
  fitted[fittedOffset + index * ${i}u + slice] = select(missing(), prediction, code == 0u);
}`})),y}};function q(e,t){return g(e,t).replace(`fn leastSquares(design: array<f32, ${e*t}>, response: array<f32, ${e}>)`,`fn leastSquares(cell: u32, period: f32)`).replace(`var basis = design;`,`let basisBase = qrBasisOffset + cell * ${e*t}u;`).replace(/basis\[([^\]]+)\]/g,`qrBasis[basisBase + $1]`).replaceAll(`response[row]`,`getHarmonicResponse(cell, row)`).replaceAll(`design[column * ${e}u + row]`,`getMaskedHarmonicColumn(cell, row, column, period)`)}var J=64,Y=.08,[X,Z]=N(2),Q=[-.2,1],$=[-.3,.3],ee=S({parameters:V,rebuildOn:[`harmonicCount`],buildCache:3,caption:`Synthetic seasonal cycle on measured Dixie NDVI levels, 64 irregular dates with cloud dips and gaps.`,createInputs:async e=>{let t=await L(e.aspect,C(e,65536,180),e.random,{sliceCount:J,yearCount:3},e.reportInputProgress);return{...t,observed:t.observe(.14,Y)}},build(e,t,n){let{grid:r,sliceCount:i}=t,a=Math.round(n.harmonicCount),o=e.upload(`series`,`float32`,t.observed),s=e.allocate(`parameters`,`float32`,1),c={coefficients:e.allocate(`coefficients`,`float32`,r.cellCount*(2+2*a)),summary:e.allocate(`summary`,`uint32`,r.cellCount*2),fitted:e.allocate(`fitted`,`float32`,r.cellCount*i),rmse:e.allocate(`rmse`,`float32`,r.cellCount)};return e.graph.add(new K({cellCount:r.cellCount,sliceCount:i,values:o.view,parameters:s.view,harmonicCount:a,dateAxis:T(e,t.times),output:{coefficients:c.coefficients.view,summary:c.summary.view,fitted:c.fitted.view,rmse:c.rmse.view}})),{outputs:{...c,level:e.upload(`level`,`float32`,t.level),observations:F(e,`observations`,i),curve:F(e,`curve`,i),residuals:F(e,`residuals`,i)},update:e=>{t.observed=t.observe(e.cloudFraction,Y),o.write(t.observed),s.write(G({period:e.period}))}}},interaction:{kind:`probe`,hint:`probe a pixel`,rest:[.72,.5],resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{grid:o,sliceCount:s}=t,c=z(o,i,e),l=t.observed.subarray(c.index*s,(c.index+1)*s),u=a(n.fitted),d=a(n.rmse),f=a(n.summary),p=u?u.subarray(c.index*s,(c.index+1)*s):[],m=Array.from(t.years);k(n.observations,m,l),k(n.curve,m,p),k(n.residuals,m,m.map((e,t)=>l[t]-(p[t]??NaN)));let h=[t.years[0],t.years[s-1]],g=O(t.times),_=f&&f[c.index*2]===0;return{spotlight:null,glyphs:[R(o,i,c),M(i,X),M(i,Z),P(i,Z,$,0),...A(i,X,h,g),...A(i,Z,h,g)],readout:f?_?`rmse ${w(d?.[c.index]??NaN,3)} · ${f[c.index*2+1]} valid · period ${w(r.period)} · ${B(o,c)}`:`too few valid observations`:`reading the fit`}}},draw:({inputs:e,outputs:t,theme:n})=>{let r=[e.years[0],e.years[e.sliceCount-1]];return[I(t.level,e.grid,e.grid.mapLeft,{context:!0,ramp:`sequential`,range:[0,1]}),I(t.rmse,e.grid,e.grid.mapLeft,{ramp:`sequential`,range:[0,.12]}),E(t.observations,X,Q,r,D(n),4),E(t.curve,X,Q,r,j(n,0),3),E(t.residuals,Z,$,r,j(n,1),4)]}});export{ee as default};