import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,i as n,n as r,r as i,t as a}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{T as o,_ as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as u}from"./raster-kernel-utils-DFXVd3el.js";import{r as d}from"./fixed-point-accumulator-UHrsJ1AF.js";import{a as f,c as p,l as m,o as h,t as g}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{n as _}from"./define-run-CmSjKmXo.js";import{p as v}from"./inputs-whB07slW.js";import{a as y,c as b}from"./pointer-overlay-BrluZLp7.js";import{S as x,T as S,a as C,c as w,d as T,g as E,m as D,o as O,p as k,r as A,t as j,u as M,v as N,w as P}from"./charts-De9ppc3a.js";import{uo as F}from"./entry-preview-BpX85BBF.js";var I=4096;function L(t,n=new Float32Array(3)){return e(`getGPURasterTemporalResampleParameterValues`,n.length>=3,`target must hold at least 3 float32 words; received ${n.length}`),c(`getGPURasterTemporalResampleParameterValues`,`gridStep`,t.gridStep,0),n[0]=t.gridStart,n[1]=t.gridStep,n[2]=t.maximumGap??1e30,n}var R=class{id;props;chunkPlan;estimatedCommandNodeCount;ticksPerYear;gridEnd;constructor(n){this.props=n;let i=n.id??`raster-temporal-resample`;this.id=i,o(i,n,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},targetTimes:{required:!1,viewType:`data`,formats:[`uint32x2`]},"dateAxis.acquisitionTimes":{required:!0,viewType:`data`,formats:[`uint32x2`]},"output.values":{required:!0,viewType:`either`,formats:[`float32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]}}),n={...n,output:{...n.output},...n.dateAxis?{dateAxis:{...n.dateAxis}}:{}},this.props=n,this.gridEnd=n.gridEnd===void 0?void 0:Math.fround(n.gridEnd),e(i,this.gridEnd===void 0||Number.isFinite(this.gridEnd),`gridEnd must be finite float32 centred fractional years`),s(i,`cellCount`,n.cellCount),s(i,`sliceCount`,n.sliceCount,2,256),s(i,`gridCount`,n.gridCount,1,I),s(i,`cellCount times gridCount`,n.cellCount*n.gridCount);let a=n.cellCount*n.sliceCount;s(i,`cellCount times sliceCount`,a),e(i,n.values.length>=a&&(!n.mask||n.mask.length>=a),`values and mask must hold cellCount times sliceCount entries`),e(i,n.output.values.length>=n.cellCount*n.gridCount&&n.output.status.length>=n.cellCount*n.gridCount,`output.values and output.status must hold cellCount times gridCount entries`),e(i,n.parameters.length>=3,`parameters must hold 3 entries`),e(i,!n.targetTimes||n.gridEnd===void 0,`gridEnd cannot be used with targetTimes; write exact targetTimes only`),e(i,!n.targetTimes||n.targetTimes.length>=n.gridCount,`targetTimes must hold gridCount Int64 rows`),this.ticksPerYear=p(i,n.dateAxis,n.sliceCount),this.chunkPlan=r(this.id,n.cellCount,{values:{view:n.values,entriesPerCell:n.sliceCount},mask:{view:n.mask,entriesPerCell:n.sliceCount},"output.values":{view:n.output.values,entriesPerCell:n.gridCount},"output.status":{view:n.output.status,entriesPerCell:n.gridCount}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount;let c=this.getInputs(),l=this.getOutputs();t(this.id,c,l,this.chunkPlan,[{inputs:c,outputs:l}])}getInputs(){let{values:e,mask:t,parameters:n}=this.props;return[...this.props.dateAxis?[this.props.dateAxis.acquisitionTimes]:[],e,n,...this.props.targetTimes?[this.props.targetTimes]:[],...t?[t]:[]]}getOutputs(){return[this.props.output.values,this.props.output.status]}getCommandNodes(e){let{props:t,id:r}=this,{sliceCount:o,gridCount:s,values:c,mask:p,parameters:g,dateAxis:_,output:v}=t;return n(r,e,this.getInputs(),this.getOutputs()),m(r,e,_),a(e,this.chunkPlan,{id:r,operation:`GPURasterTemporalResample`,invocationCount:t.cellCount,workgroupSize:16,bindings:[i(`values`,c),i(`parameters`,g),...p?[i(`mask`,p)]:[],f(_),...t.targetTimes?[{name:`targetTimes`,view:t.targetTimes,type:`u32`,access:`read`}]:[],i(`resampled`,v.values,!0),i(`resampleStatus`,v.status,!0)],declarations:`${u}
${h(this.ticksPerYear,o)}
${t.targetTimes?``:`${d}
// Integer subtraction forces each year coordinate to round BEFORE differencing. Without this
// boundary Metal can fuse a year conversion with subtraction, changing a close bracket's span.
fn rasterRoundedYearFraction(targetYear: f32, leftYear: f32, rightYear: f32) -> f32 {
  let exponentBits = max(getFixedPointExponentBits(targetYear),
    max(getFixedPointExponentBits(leftYear), getFixedPointExponentBits(rightYear)));
  let coordinateUnit = getFixedPointUnitExponent(exponentBits, 2u);
  let leftWords = quantizeFixedPoint(leftYear, coordinateUnit);
  let spanWords = addFixedPoint(quantizeFixedPoint(rightYear, coordinateUnit), negateFixedPoint(leftWords));
  let numeratorWords = addFixedPoint(quantizeFixedPoint(targetYear, coordinateUnit), negateFixedPoint(leftWords));
  let roundedSpan = getFixedPointFloat(spanWords, coordinateUnit);
  if (!(roundedSpan > 0.0)) { return 0.0; }
  return clamp(getFixedPointFloat(numeratorWords, coordinateUnit) / roundedSpan, 0.0, 1.0);
}`}
fn isObserved(cell: u32, slice: u32) -> bool {
  let source = cell * ${o}u + slice;
  return finite(values[valuesOffset + source]) ${p?`&& mask[maskOffset + source] != 0u`:``};
}
fn advanceObserved(cell: u32, start: u32) -> u32 {
  var slice = start;
  while (slice < ${o}u && !isObserved(cell, slice)) { slice++; }
  return slice;
}`,body:`let gridStart = parameters[parametersOffset];
let gridStep = parameters[parametersOffset + 1u];
let maximumGap = parameters[parametersOffset + 2u];
var left = ${o}u;
var right = advanceObserved(index, 0u);
for (var point = 0u; point < ${s}u; point++) {
  ${t.targetTimes?`let targetWords = vec2<u32>(targetTimes[targetTimesOffset + 2u * point], targetTimes[targetTimesOffset + 2u * point + 1u]);`:``}
  let gridYears = ${this.gridEnd===void 0?`gridStart + f32(point) * gridStep`:`select(gridStart + f32(point) * gridStep, ${l(this.gridEnd)}, point == ${s-1}u)`};
  while (right < ${o}u && ${t.targetTimes?`timeWordsCompare(rasterAxisWords(right), targetWords) <= 0i`:`rasterSliceYears(right) <= gridYears`}) {
    left = right;
    right = advanceObserved(index, right + 1u);
  }
  var value = missing();
  var code = 1u;
  if (left < ${o}u && ${t.targetTimes?`timeWordsCompare(rasterAxisWords(left), targetWords) == 0i`:`rasterSliceYears(left) == gridYears`}) {
    // An exact observation is usable even when the next observation is beyond maximumGap.
    value = values[valuesOffset + index * ${o}u + left];
    code = 0u;
  } else if (left < ${o}u && right < ${o}u) {
    let span = rasterYearsBetween(right, left);
    if (span > maximumGap) {
      code = 2u;
    } else {
      ${t.targetTimes?`let localSpan = timeWordsDifferenceToF32(rasterAxisWords(right), rasterAxisWords(left));
      let numerator = timeWordsDifferenceToF32(targetWords, rasterAxisWords(left));`:``}
      ${t.targetTimes?`var fraction = 0.0;
      if (localSpan > 0.0) { fraction = clamp(numerator / localSpan, 0.0, 1.0); }`:`let fraction = rasterRoundedYearFraction(gridYears, rasterSliceYears(left), rasterSliceYears(right));`}
      value = mix(values[valuesOffset + index * ${o}u + left], values[valuesOffset + index * ${o}u + right], fraction);
      code = 0u;
    }
  }
  resampled[resampledOffset + index * ${s}u + point] = value;
  resampleStatus[resampleStatusOffset + index * ${s}u + point] = code;
}`})}},[z]=A(1),B=[-.2,1];function V(e,t,n){return Array.from({length:n},(r,i)=>{let a=0,o=0;for(let r=0;r<t;r++){let t=e[r*n+i];Number.isFinite(t)&&(a+=t,o++)}return o>0?a/o:NaN})}async function H(e){let t=await N(e.aspect,v(e,65536,180),e.reportInputProgress);return{...t,means:V(t.observed,t.grid.cellCount,t.sliceCount)}}function U(e,t){let{grid:n,sliceCount:r}=t,i=e.upload(`series`,`float32`,t.observed),a=e.allocate(`parameters`,`float32`,3),o={values:e.allocate(`resampled`,`float32`,n.cellCount),status:e.allocate(`status`,`uint32`,n.cellCount)};e.graph.add(new R({cellCount:n.cellCount,sliceCount:r,gridCount:1,values:i.view,parameters:a.view,dateAxis:S(e,t.times),output:{values:o.values.view,status:o.status.view}}));let s=j(e,`scene-means`,r);return E(s,Array.from(t.years),t.means),{outputs:{...o,means:s,preFire:e.upload(`pre-fire`,`float32`,x(t,6))},update:e=>a.write(L({gridStart:e.gridStart,gridStep:.05,maximumGap:e.maximumGap}))}}var W=_({parameters:F,caption:`Measured Dixie NDVI, 16 irregular Sentinel-2 scenes, resampled linearly between scenes onto a one-point grid.`,createInputs:H,build:(e,t)=>U(e,t),interaction:y(F,{kind:`time`,hint:`scrub gridStart`,x:`gridStart`,y:`maximumGap`,decorate:(e,t,{inputs:n,world:r})=>{let i=e.gridStart,a=[n.years[0],n.years[n.sliceCount-1]],o=Array.from(n.years).findIndex(e=>e>i),s=P(BigInt(Math.round(T(n.times)+i*g))),c=o>0,l=c?n.years[o]-n.years[o-1]:0;return{glyphs:[O(r,z),...D(r,z,a,T(n.times)),k(r,z,a,i)],readout:c?l>e.maximumGap?`gridStart ${s} · gap ${b(l)} years over maximumGap`:`gridStart ${s} · between ${P(n.times[o-1])} and ${P(n.times[o])}`:`gridStart ${s} · outside the scenes`}}}),draw:({inputs:e,outputs:t,theme:n})=>{let r=[e.years[0],e.years[e.sliceCount-1]];return[M(t.preFire,e.grid,e.grid.mapLeft,{context:!0,ramp:`sequential`,range:[0,1]}),M(t.values,e.grid,e.grid.mapLeft,{ramp:`sequential`,range:[-.5,.9]}),C(t.means,z,B,r,w(n),5)]}});export{W as default};