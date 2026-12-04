import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./raster-band-utils-CSuUYOxG.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a,n as o,r as s,t as c}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{C as l,T as u,_ as d,v as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as m,t as h}from"./raster-kernel-utils-DFXVd3el.js";import{a as g,c as _,n as v,r as y,s as b}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{n as x}from"./define-run-CmSjKmXo.js";import{V as S,c as C}from"./pointer-overlay-BrluZLp7.js";import{a as w,c as T,g as E,n as D,o as O,p as k,r as A,s as j,t as M,u as N,x as P}from"./charts-De9ppc3a.js";import{n as F,r as I,t as L}from"./probe-CbbFW0Eg.js";import{n as R,t as z}from"./readback-C6WbEPkA.js";import{mo as B}from"./entry-preview-BpX85BBF.js";function V(e={},n=new Float32Array(1)){return t(`getGPURasterLaggedCorrelationParameterValues`,n,1),n[0]=e.minimumPairCount??3,n}var H=class{id;props;chunkPlan;estimatedCommandNodeCount;lagCount;constructor(t){let n=r(t,[`id`,`cellCount`,`sliceCount`,`values`,`mask`,`referenceIndex`,`parameters`,`dateAxis`,`lags`,`lagTicks`,`output`]),a=n.id??`raster-lagged-correlation`;this.id=a;let s=n.dateAxis===void 0?void 0:y(a,n.dateAxis),c={...n,output:n.output&&r(n.output,[`correlations`,`status`,`pairCount`])},{lags:l,lagTicks:p}=n;s?(e(a,p!==void 0&&l===void 0,`dateAxis requires lagTicks and excludes lags`),t=Object.freeze({...c,dateAxis:s,lags:void 0,lagTicks:p})):(e(a,p===void 0&&Array.isArray(l),`lags must be an array of slice offsets without lagTicks`),t=Object.freeze({...c,dateAxis:void 0,lags:Object.freeze(Array.from(l)),lagTicks:void 0})),this.props=t,u(a,t,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},referenceIndex:{required:!0,viewType:`data`,formats:[`float32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},lagTicks:{required:!!s,viewType:`data`,formats:[`uint32x2`]},"output.correlations":{required:!0,viewType:`either`,formats:[`float32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]},"output.pairCount":{required:!1,viewType:`either`,formats:[`uint32`]}});let{cellCount:m,sliceCount:h}=t;d(a,`cellCount`,m),d(a,`sliceCount`,h,2,256);let g=t.dateAxis===void 0?t.lags.length:t.lagTicks.length;this.lagCount=g,d(a,t.dateAxis?`lagTicks length`:`lags length`,g,1,64),t.dateAxis===void 0?e(a,t.lags.every(e=>typeof e==`number`&&Number.isInteger(e)&&Math.abs(e)<h),`lags must be integers in (-sliceCount, sliceCount)`):_(a,t.dateAxis,h);let v=m*h;d(a,`cellCount times sliceCount`,v),e(a,[t.values,t.mask].every(e=>!e||e.length>=v),`values and mask must hold cellCount times sliceCount entries`),e(a,t.referenceIndex.length>=h,`referenceIndex must hold one entry per slice`);let b=m*g;e(a,[t.output.correlations,t.output.status,t.output.pairCount].every(e=>!e||e.length>=b),`output views must hold one entry per cell and lag`),e(a,t.parameters.length>=1,`parameters must hold 1 entries`),this.chunkPlan=o(this.id,t.cellCount,{values:{view:t.values,entriesPerCell:t.sliceCount},mask:{view:t.mask,entriesPerCell:t.sliceCount},"output.correlations":{view:t.output.correlations,entriesPerCell:g},"output.status":{view:t.output.status,entriesPerCell:g},"output.pairCount":{view:t.output.pairCount,entriesPerCell:g}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount+Number(!!s),f(a,this.estimatedCommandNodeCount);let x=this.getCorrelationInputs(),S=this.getOutputs(),C=this.getDateInputs();i(a,[...x,...C],S,this.chunkPlan,C.length?[{inputs:C,outputs:[]},{inputs:x,outputs:S}]:void 0)}getCorrelationInputs(){let{values:e,mask:t,referenceIndex:n,parameters:r}=this.props;return[e,n,r,...t?[t]:[]]}getDateInputs(){let{props:e}=this;return e.dateAxis===void 0?[]:[e.dateAxis.acquisitionTimes,e.lagTicks]}getOutputs(){let{correlations:e,status:t,pairCount:n}=this.props.output;return[e,t,...n?[n]:[]]}getCommandNodes(e){let{props:t,id:n}=this,{sliceCount:r,values:i,mask:o,referenceIndex:l,parameters:u,lags:d,output:f}=t;a(n,e,[...this.getCorrelationInputs(),...this.getDateInputs()],this.getOutputs());let{lagCount:p}=this,m=t.dateAxis===void 0?void 0:this.createDatePairNode(e,t.dateAxis,t.lagTicks),g=m?`datePairs[datePairsOffset + lagIndex * ${r}u + u32(slice)]`:`slice + lag`,_=c(e,this.chunkPlan,{id:n,operation:`GPURasterLaggedCorrelation`,invocationCount:t.cellCount,workgroupSize:16,bindings:[s(`values`,i),s(`referenceIndex`,l),s(`parameters`,u),...o?[s(`mask`,o)]:[],...m?[s(`datePairs`,m.view)]:[],s(`correlations`,f.correlations,!0),s(`status`,f.status,!0),...f.pairCount?[s(`pairCount`,f.pairCount,!0)]:[]],declarations:`${h}
${d?`const LAGS = array<i32, ${p}>(${d.join(`, `)});`:``}
// Exact 2^exponent for exponent in [-126, 127], built from its bits.
fn laggedCorrelationPowerOfTwo(exponent: i32) -> f32 {
  return bitcast<f32>(u32(exponent + 127i) << 23u);
}
// Two exact powers of two whose product scales a series of largest magnitude 'magnitude' into
// [0.5, 1); the exponent comes from the bits, and a subnormal maximum counts as 2^-126.
fn laggedCorrelationScaleFactors(magnitude: f32) -> vec2<f32> {
  let exponent = max(i32((bitcast<u32>(magnitude) >> 23u) & 0xffu) - 126i, -125i);
  let half = -exponent / 2i;
  return vec2<f32>(laggedCorrelationPowerOfTwo(half), laggedCorrelationPowerOfTwo(-exponent - half));
}`,body:`let minimumPairs = parameters[parametersOffset];
for (var lagIndex = 0u; lagIndex < ${p}u; lagIndex++) {
  ${m?``:`let lag = LAGS[lagIndex];`}
  // Pass 1: pair count and the range of each series.
  var count = 0u;
  var indexMinimum = 0.0;
  var indexMaximum = 0.0;
  var cellMinimum = 0.0;
  var cellMaximum = 0.0;
  for (var slice = 0i; slice < ${r}i; slice++) {
    let targetSlice = ${g};
    if (targetSlice < 0i || targetSlice >= ${r}i) { continue; }
    let indexValue = referenceIndex[referenceIndexOffset + u32(slice)];
    let source = index * ${r}u + u32(targetSlice);
    let cellValue = values[valuesOffset + source];
    if (!finite(indexValue) || !finite(cellValue) ${o?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
    if (count == 0u) {
      indexMinimum = indexValue;
      indexMaximum = indexValue;
      cellMinimum = cellValue;
      cellMaximum = cellValue;
    } else {
      indexMinimum = min(indexMinimum, indexValue);
      indexMaximum = max(indexMaximum, indexValue);
      cellMinimum = min(cellMinimum, cellValue);
      cellMaximum = max(cellMaximum, cellValue);
    }
    count++;
  }
  var code = 1u;
  var correlation = missing();
  if (f32(count) >= minimumPairs) {
    // Zero variance means zero spread: every paired value equal. Any other series is correlated,
    // whatever its offset. Each series is scaled by powers of two (exact) to magnitude below 1 and
    // shifted by its first paired value, so centred sums neither overflow, underflow nor lose the
    // differences of a translated series to the rounding of a large mean.
    let indexFactors = laggedCorrelationScaleFactors(max(abs(indexMinimum), abs(indexMaximum)));
    let cellFactors = laggedCorrelationScaleFactors(max(abs(cellMinimum), abs(cellMaximum)));
    var indexShift = 0.0;
    var cellShift = 0.0;
    var hasShift = false;
    var indexTotal = 0.0;
    var cellTotal = 0.0;
    for (var slice = 0i; slice < ${r}i; slice++) {
      let targetSlice = ${g};
      if (targetSlice < 0i || targetSlice >= ${r}i) { continue; }
      let indexValue = referenceIndex[referenceIndexOffset + u32(slice)];
      let source = index * ${r}u + u32(targetSlice);
      let cellValue = values[valuesOffset + source];
      if (!finite(indexValue) || !finite(cellValue) ${o?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
      let indexScaled = indexValue * indexFactors.x * indexFactors.y;
      let cellScaled = cellValue * cellFactors.x * cellFactors.y;
      if (!hasShift) {
        indexShift = indexScaled;
        cellShift = cellScaled;
        hasShift = true;
      }
      indexTotal += indexScaled - indexShift;
      cellTotal += cellScaled - cellShift;
    }
    let indexMean = indexTotal / f32(count);
    let cellMean = cellTotal / f32(count);
    var crossTotal = 0.0;
    var indexSquares = 0.0;
    var cellSquares = 0.0;
    for (var slice = 0i; slice < ${r}i; slice++) {
      let targetSlice = ${g};
      if (targetSlice < 0i || targetSlice >= ${r}i) { continue; }
      let indexValue = referenceIndex[referenceIndexOffset + u32(slice)];
      let source = index * ${r}u + u32(targetSlice);
      let cellValue = values[valuesOffset + source];
      if (!finite(indexValue) || !finite(cellValue) ${o?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
      let indexAnomaly = (indexValue * indexFactors.x * indexFactors.y - indexShift) - indexMean;
      let cellAnomaly = (cellValue * cellFactors.x * cellFactors.y - cellShift) - cellMean;
      crossTotal += indexAnomaly * cellAnomaly;
      indexSquares += indexAnomaly * indexAnomaly;
      cellSquares += cellAnomaly * cellAnomaly;
    }
    if (indexMinimum < indexMaximum && cellMinimum < cellMaximum && indexSquares > 0.0 && cellSquares > 0.0) {
      code = 0u;
      // Square roots taken separately, so the denominator cannot overflow.
      correlation = clamp(crossTotal / (sqrt(indexSquares) * sqrt(cellSquares)), -1.0, 1.0);
    } else {
      code = 2u;
    }
  }
  correlations[correlationsOffset + index * ${p}u + lagIndex] = correlation;
  status[statusOffset + index * ${p}u + lagIndex] = code;
  ${f.pairCount?`pairCount[pairCountOffset + index * ${p}u + lagIndex] = count;`:``}
}`});return m?[m.node,..._]:_}createDatePairNode(e,t,r){let{id:i,lagCount:a}=this,{sliceCount:o}=this.props,s=o*a;l(e.device,i,`date pair scratch`,s*Int32Array.BYTES_PER_ELEMENT,`reduce sliceCount or lags length`);let c=n(e,`${i}-date-pair-view`,`sint32`,s);return{node:p(e,{id:`${i}-date-pairs`,operation:`GPURasterLaggedCorrelation`,variant:`date-pairs`,invocationCount:s,bindings:[g(t),m(`lagTicks`,r),m(`datePairs`,c,!0)],declarations:`${v}
${b(`lowerBoundRasterLagDate`,`rasterAxisWords`,o,`lower`)}`,body:`let date = rasterAxisWords(index % ${o}u);
let lagWord = lagTicksOffset + 2u * (index / ${o}u);
let lag = vec2<u32>(lagTicks[lagWord], lagTicks[lagWord + 1u]);
let shifted = timeWordsSubtract(date, timeWordsSubtract(vec2<u32>(0u), lag));
var matchedSlice = -1i;
// A wrapped addition moves in the direction opposite to the lag.
if (timeWordsIsNegative(lag) == (timeWordsCompare(shifted, date) < 0i)) {
  let pairedSlice = lowerBoundRasterLagDate(shifted);
  if (pairedSlice < ${o}u && timeWordsCompare(rasterAxisWords(pairedSlice), shifted) == 0i) {
    matchedSlice = i32(pairedSlice);
  }
}
datePairs[datePairsOffset + index] = matchedSlice;`}),view:c}}},U=64,W=[-4,-2,0,2,4,6,8],G=[.55,.5],[K,q]=A(2),J=[-.2,1],Y=[-1,1],X=[0,63],Z=[W[0]-1,W[W.length-1]+1];function Q(e){return e.observed.slice(e.referenceCell*U,(e.referenceCell+1)*U)}var $=x({parameters:B,caption:`Synthetic green-up wave moving east on measured Dixie NDVI levels; reference is the picked pixel. Regular slots.`,createInputs:async({aspect:e,random:t,reportInputProgress:n})=>{let r=await P(e,t,{sliceCount:U,yearCount:4,jitter:0,phaseDrift:.35},n),i=r.observe(.05,.1),a=Math.floor(G[0]*r.grid.columns),o=Math.floor(G[1]*r.grid.rows);return{...r,observed:i,referenceCell:o*r.grid.columns+a}},build(e,t){let{grid:n,sliceCount:r}=t,i=e.upload(`series`,`float32`,t.observed),a=e.upload(`reference`,`float32`,Q(t)),o=e.allocate(`parameters`,`float32`,1),s={correlations:e.allocate(`correlations`,`float32`,n.cellCount*W.length),status:e.allocate(`status`,`uint32`,n.cellCount*W.length),pairCount:e.allocate(`pair-count`,`uint32`,n.cellCount*W.length)};return e.graph.add(new H({cellCount:n.cellCount,sliceCount:r,values:i.view,referenceIndex:a.view,parameters:o.view,lags:W,output:{correlations:s.correlations.view,status:s.status.view,pairCount:s.pairCount.view}})),{outputs:{...s,blank:z(e,`blank`,n.cellCount),level:e.upload(`level`,`float32`,t.level),cellSeries:M(e,`cell-series`,r),referenceSeries:M(e,`reference-series`,r),lagDots:M(e,`lag-dots`,W.length)},update:e=>{t.observed=t.observe(.05,e.gapFraction),i.write(t.observed),a.write(Q(t)),o.write(V({minimumPairCount:e.minimumPairCount}))}}},async afterRun({outputs:e,inputs:t,values:n,upload:r}){let i=await R(e.correlations),a=Math.max(0,W.indexOf(n.lag));return{map:r(`correlation-map`,`float32`,Float32Array.from({length:t.grid.cellCount},(e,n)=>t.level[n]>0?i[n*W.length+a]:NaN))}},interaction:{kind:`place`,hint:`pick the reference pixel`,rest:G,resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{grid:o}=t,s=I(o,i,e);t.referenceCell=s.index;let c=a(n.correlations),l=Math.max(0,W.indexOf(r.lag)),u=-1,d=-2;if(c)for(let e=0;e<o.cellCount;e++){let t=c[e*W.length+l];e!==s.index&&Number.isFinite(t)&&t>d&&(d=t,u=e)}let f=Array.from({length:U},(e,t)=>t);E(n.referenceSeries,f,Q(t)),E(n.cellSeries,f,u>=0?t.observed.subarray(u*U,(u+1)*U):[]);let p=c&&u>=0?Array.from(c.subarray(u*W.length,(u+1)*W.length)):[];E(n.lagDots,W,p);let[m,h]=S(o.columns,o.rows,[0,0,i.width,i.height],s.column,s.row),g=u%o.columns,_=Math.floor(u/o.columns),[v,y]=u>=0?S(o.columns,o.rows,[0,0,i.width,i.height],g,_):[m,h];return{rerun:!0,spotlight:null,glyphs:[F(o,i,s),O(i,K),O(i,q),j(i,q,Y,0),k(i,q,Z,r.lag,!0),...u>=0?[{shape:`arrow`,from:[m,h],to:[v,y]}]:[]],readout:u>=0?`lag ${r.lag} · best r ${C(d)} · ${g-s.column} columns east · ${L(o,s)}`:`reading the correlations`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>[N(t.level,e.grid,e.grid.mapLeft,{context:!0,ramp:`sequential`,range:[0,1]}),N(n?.map??t.blank,e.grid,e.grid.mapLeft,{ramp:`diverging`,range:[-1,1]}),w(t.referenceSeries,K,J,X,D(r,1),3.5),w(t.cellSeries,K,J,X,T(r),4),w(t.lagDots,q,Y,Z,D(r,0),6)]});export{$ as default};