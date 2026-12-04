import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{a as n,i as r,n as i,r as a,t as o}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{u as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as c,t as l}from"./raster-kernel-utils-DFXVd3el.js";import{a as u,c as d,l as f,o as p}from"./raster-irregular-date-axis-Bqk9QQVS.js";import{T as m,_ as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as g}from"./define-run-CmSjKmXo.js";import{uc as _}from"./entry-preview-BpX85BBF.js";import{i as v,r as y}from"./gestures-1xRYRQUE.js";import{n as b}from"./ndvi-DIf_Zj5G.js";function x(e,t,n,r,i=``){let d=n.sliceCount,f=n.monitoring?.historyLength??d,p=n.seasonality===`dummy`?n.period+2:5,m=p-1,h=n.seasonality===`dummy`?`return select(0.0, 1.0, slice % ${n.period}u == column - 1u);`:`let angle = 6.283185307179586 * ${n.dateAxis?`rasterSliceYears(slice)`:`f32(slice)`} / ${s(n.period)}; return select(sin(angle), cos(angle), column == 2u);`,g=n.dateAxis?`rasterSliceYears(slice)`:`f32(slice) / ${d}.0`;return o(e,r,{id:t,operation:`GPURasterSeasonalBreak`,variant:`extended-seasonal-decomposition-monitoring`,invocationCount:n.cellCount,workgroupSize:2,bindings:[a(`values`,n.values),...n.mask?[a(`mask`,n.mask)]:[],...n.dateAxis?[u(n.dateAxis)]:[],...Object.entries(n.output).filter(([,e])=>e!==void 0).map(([e,t])=>a(e,t,!0))],declarations:`${l}${c(f,p,!0)}${i}
fn isObserved(cell: u32, slice: u32) -> bool {
  let source = cell * ${d}u + slice;
  return finite(values[valuesOffset + source]) ${n.mask?`&& mask[maskOffset + source] != 0u`:``};
}
fn seasonalBasis(slice: u32, column: u32) -> f32 { ${h} }
struct ModelFit { coefficients: array<f32, ${p}>, residual: f32, valid: bool, converged: bool, iterations: u32 }
fn fitModel(design: array<f32, ${f*p}>, response: array<f32, ${f}>, columnCount: u32) -> ModelFit {
  var result: ModelFit;
  // Rank certification is independent of the bounded iterative trajectory.
  let certified = leastSquares(design, response, columnCount);
  if (!certified.valid) { return result; }
  ${n.fitMethod===`iterative`?`
  var residual = response;
  var norms: array<f32, ${p}>;
  for (var column = 0u; column < columnCount; column++) {
    for (var row = 0u; row < ${f}u; row++) { let value = design[column * ${f}u + row]; norms[column] += value * value; }
  }
  for (var iteration = 0u; iteration < ${n.maximumIterations??128}u; iteration++) {
    var maximumChange = 0.0; var maximumCoefficient = 0.0;
    for (var column = 0u; column < columnCount; column++) {
      var projection = 0.0;
      for (var row = 0u; row < ${f}u; row++) { projection += design[column * ${f}u + row] * residual[row]; }
      let change = projection / norms[column];
      result.coefficients[column] += change;
      if (!finite(result.coefficients[column])) { return result; }
      maximumChange = max(maximumChange, abs(change)); maximumCoefficient = max(maximumCoefficient, abs(result.coefficients[column]));
      for (var row = 0u; row < ${f}u; row++) { residual[row] -= design[column * ${f}u + row] * change; }
    }
    // Recompute each sweep to avoid accumulating incremental residual roundoff.
    for (var row = 0u; row < ${f}u; row++) {
      var prediction = 0.0;
      for (var column = 0u; column < columnCount; column++) { prediction += design[column * ${f}u + row] * result.coefficients[column]; }
      residual[row] = response[row] - prediction;
    }
    result.iterations = iteration + 1u;
    if (maximumChange <= ${s(n.tolerance??1e-5)} * (1.0 + maximumCoefficient)) { result.converged = true; break; }
  }
  for (var row = 0u; row < ${f}u; row++) { result.residual += residual[row] * residual[row]; }
  result.valid = finite(result.residual);
  `:`result.coefficients = certified.coefficients; result.residual = certified.residual; result.valid = true; result.converged = true; result.iterations = 1u;`}
  return result;
}`,body:`var training: array<u32, ${Math.ceil(f/32)}>;
var response: array<f32, ${f}>; var design: array<f32, ${f*p}>;
var rejected = false;
for (var slice = 0u; slice < ${d}u; slice++) {
  let source = index * ${d}u + slice; let value = values[valuesOffset + source];
  let observed = isObserved(index, slice);
  if (slice < ${f}u) {
    if (observed) { training[slice / 32u] |= 1u << (slice % 32u); } rejected = rejected || !observed;
    if (observed) { response[slice] = value; }
  }
}
${n.missingPolicy===`interpolate`?`
for (var slice = 0u; slice < ${f}u; slice++) {
  if (isObserved(index, slice)) { continue; }
  var left = slice; var right = slice;
  while (left > 0u && !isObserved(index, left)) { left--; }
  while (right + 1u < ${f}u && !isObserved(index, right)) { right++; }
  if (isObserved(index, left) && isObserved(index, right) && right > left) {
    response[slice] = mix(values[valuesOffset + index * ${d}u + left], values[valuesOffset + index * ${d}u + right], ${n.dateAxis?`rasterYearsBetween(slice, left) / rasterYearsBetween(right, left)`:`f32(slice - left) / f32(right - left)`}); training[slice / 32u] |= 1u << (slice % 32u);
  }
}`:``}
var count = 0u; var energy = 0.0;
for (var slice = 0u; slice < ${f}u; slice++) {
  if ((training[slice / 32u] & (1u << (slice % 32u))) == 0u) { continue; } count++; energy += response[slice] * response[slice];
  design[slice] = 1.0; design[${f}u + slice] = ${g};
  for (var column = 2u; column < ${m}u; column++) { design[column * ${f}u + slice] = seasonalBasis(slice, column); }
}
var chosen: array<f32, ${p}>; var boundary = 0xffffffffu; var gain = 0.0;
var code = 1u; var iterations = 0u; var converged = true; var selectedResidual = 0.0; var selectedColumns = ${m}u;
if (${n.missingPolicy===`reject`?`rejected`:`false`}) { code = 4u; }
else if (!finite(energy)) { code = 2u; }
else if (count >= ${Math.max(m+1,n.minimumSegmentLength*2)}u) {
  let baseline = fitModel(design, response, ${m}u); code = 2u;
  iterations = baseline.iterations; converged = baseline.converged;
  if (baseline.valid) {
    code = 0u; chosen = baseline.coefficients; selectedResidual = baseline.residual;
    let residualFloor = max(1e-20, energy * 1e-12);
    let baselineScore = f32(count) * log(max(baseline.residual, residualFloor) / f32(count)) + ${m}.0 * log(f32(count));
    for (var split = ${n.minimumSegmentLength}u; split <= ${f-n.minimumSegmentLength}u; split++) {
      var before = 0u; var after = 0u;
      for (var slice = 0u; slice < ${f}u; slice++) {
        design[${m*f}u + slice] = 0.0;
        if ((training[slice / 32u] & (1u << (slice % 32u))) != 0u) { if (slice < split) { before++; } else { after++; design[${m*f}u + slice] = 1.0; } }
      }
      if (before < ${n.minimumSegmentLength}u || after < ${n.minimumSegmentLength}u) { continue; }
      let candidate = fitModel(design, response, ${p}u);
      iterations = max(iterations, candidate.iterations);
      if (!candidate.valid) { continue; }
      converged = converged && candidate.converged;
      let candidateGain = baselineScore - (f32(count) * log(max(candidate.residual, residualFloor) / f32(count)) + ${m+2}.0 * log(f32(count)));
      if (candidateGain > max(gain, ${s(n.minimumBICGain??0)})) {
        chosen = candidate.coefficients; gain = candidateGain; boundary = split; selectedResidual = candidate.residual; selectedColumns = ${p}u;
      }
    }
    if (!converged) { code = 8u; }
  }
}
let fitted = code == 0u || code == 8u;
var residualScale = missing(); var alarm = -1.0; var maximumScore = 0.0; var consecutive = 0u; var previousSign = 0.0;
if (fitted) { residualScale = sqrt(max(selectedResidual, max(1e-20, energy * 1e-12)) / f32(max(1u, count - selectedColumns))); }
for (var column = 0u; column < ${p}u; column++) { coefficients[coefficientsOffset + index * ${p}u + column] = select(missing(), chosen[column], fitted); }
for (var slice = 0u; slice < ${d}u; slice++) {
  let destination = (index * ${d}u + slice) * 3u;
  var trend = missing(); var seasonal = missing(); var error = missing();
  if (fitted) {
    trend = chosen[0] + chosen[1] * ${g} + select(0.0, chosen[${m}], slice >= boundary);
    seasonal = 0.0; for (var column = 2u; column < ${m}u; column++) { seasonal += chosen[column] * seasonalBasis(slice, column); }
    if (isObserved(index, slice)) { error = values[valuesOffset + index * ${d}u + slice] - trend - seasonal; }
    ${n.monitoring?`
    if (slice >= ${f}u) {
      if (!isObserved(index, slice)) { consecutive = 0u; previousSign = 0.0; }
      else {
        let score = error / residualScale;
        if (!finite(score)) { code = 2u; }
        else {
          maximumScore = max(maximumScore, abs(score));
          if (abs(score) >= ${s(n.monitoring.threshold)}) {
            let direction = sign(score); consecutive = select(1u, consecutive + 1u, direction == previousSign); previousSign = direction;
            if (alarm < 0.0 && consecutive >= ${n.monitoring.minimumConsecutive}u) { alarm = f32(slice + 1u - ${n.monitoring.minimumConsecutive}u); }
          } else { consecutive = 0u; previousSign = 0.0; }
        }
      }
    }`:``}
  }
  components[componentsOffset + destination] = trend; components[componentsOffset + destination + 1u] = seasonal; components[componentsOffset + destination + 2u] = error;
}
breakIndex[breakIndexOffset + index] = boundary; improvement[improvementOffset + index] = select(missing(), gain, fitted); status[statusOffset + index] = code;
${n.output.diagnostics?`
let diagnosticOffset = diagnosticsOffset + index * 6u;
diagnostics[diagnosticOffset] = f32(iterations); diagnostics[diagnosticOffset + 1u] = select(0.0, 1.0, fitted && converged && code != 2u); diagnostics[diagnosticOffset + 2u] = f32(count);
diagnostics[diagnosticOffset + 3u] = residualScale; diagnostics[diagnosticOffset + 4u] = alarm; diagnostics[diagnosticOffset + 5u] = maximumScore;`:``}`})}var S=2048,C=12,w=256,T=16777216,E=class{id;props;chunkPlan;estimatedCommandNodeCount;ticksPerYear;constructor(r){m(r.id??`raster-seasonal-break`,r,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},"dateAxis.acquisitionTimes":{required:!!r.dateAxis,viewType:`data`,formats:[`uint32x2`]},"output.coefficients":{required:!0,viewType:`either`,formats:[`float32`]},"output.components":{required:!0,viewType:`either`,formats:[`float32`]},"output.breakIndex":{required:!0,viewType:`either`,formats:[`uint32`]},"output.improvement":{required:!0,viewType:`either`,formats:[`float32`]},"output.status":{required:!0,viewType:`either`,formats:[`uint32`]},"output.diagnostics":{required:!1,viewType:`either`,formats:[`float32`]}}),this.props=r,this.id=r.id??`raster-seasonal-break`,e(this.id,`seasonality`,r.seasonality??`harmonic`,[`harmonic`,`dummy`]),e(this.id,`fitMethod`,r.fitMethod??`joint`,[`joint`,`iterative`]),e(this.id,`missingPolicy`,r.missingPolicy??`omit`,[`omit`,`reject`,`interpolate`]),this.ticksPerYear=r.dateAxis?d(this.id,r.dateAxis,r.sliceCount):0,t(this.id,!(r.dateAxis&&r.seasonality===`dummy`),`dateAxis requires harmonic seasonality; dummy seasons are defined on regular slots`);let a=r.monitoring?.historyLength??r.sliceCount,o=r.seasonality===`dummy`?r.period+2:5;t(this.id,a*o+o**2+2*o+8<=S,`per-thread QR working memory (history ${a}, ${o} coefficients) must fit ${S} floats; reduce sliceCount, monitoring.historyLength or period`),t(this.id,a*o+a+Math.ceil(a/32)+o+64<=S,`per-thread design and mask working memory (history ${a}, ${o} coefficients) must fit ${S} floats`),r.seasonality===`dummy`&&t(this.id,Number.isInteger(r.period)&&r.period<=C,`period must be an integer of at most ${C} for dummy seasonality`),r.monitoring&&(t(this.id,Number.isInteger(a)&&a>=6&&a<r.sliceCount,`monitoring.historyLength must be an integer in [6, sliceCount)`),t(this.id,Number.isFinite(Math.fround(r.monitoring.threshold))&&Math.fround(r.monitoring.threshold)>0,`monitoring.threshold must be a positive finite float32 value`),h(this.id,`monitoring.minimumConsecutive`,r.monitoring.minimumConsecutive,1,r.sliceCount-a)),h(this.id,`maximumIterations`,r.maximumIterations??128,1,w),t(this.id,Number.isFinite(Math.fround(r.tolerance??1e-5))&&Math.fround(r.tolerance??1e-5)>0,`tolerance must be a positive finite float32 value`),t(this.id,r.fitMethod!==`iterative`||a*o*(a-2*r.minimumSegmentLength+2)*(r.maximumIterations??128)<=T,`iterative fitting work (history times coefficients times candidate breaks times maximumIterations) must be at most ${T} per cell`),t(this.id,!(r.fitMethod===`iterative`||r.monitoring)||!!r.output.diagnostics,`output.diagnostics is required for iterative fitting and monitoring`),t(this.id,!r.output.diagnostics||r.output.diagnostics.length>=r.cellCount*6,`output.diagnostics must hold six entries per cell`),h(this.id,`cellCount`,r.cellCount),h(this.id,`sliceCount`,r.sliceCount,1,256),h(this.id,`cellCount times sliceCount times three`,r.cellCount*r.sliceCount*3),t(this.id,Number.isFinite(Math.fround(r.period))&&Math.fround(r.period)>(r.dateAxis?0:2),r.dateAxis?`period must be a positive finite number of fractional years with dateAxis`:`period must be a finite float32 value above 2`),h(this.id,`minimumSegmentLength`,r.minimumSegmentLength,3,Math.floor(a/2)),t(this.id,Number.isFinite(Math.fround(r.minimumBICGain??0))&&(r.minimumBICGain??0)>=0,`minimumBICGain must be a nonnegative finite float32 value`),t(this.id,r.values.length>=r.cellCount*r.sliceCount&&(!r.mask||r.mask.length>=r.cellCount*r.sliceCount),`values and mask must hold cellCount times sliceCount entries`),t(this.id,r.output.coefficients.length>=r.cellCount*o&&r.output.components.length>=r.cellCount*r.sliceCount*3,`output.coefficients must hold coefficientCount entries per cell and output.components three entries per observation`),t(this.id,[r.output.breakIndex,r.output.improvement,r.output.status].every(e=>e.length>=r.cellCount),`output.breakIndex, output.improvement and output.status must hold cellCount entries`),this.chunkPlan=i(this.id,r.cellCount,{values:{view:r.values,entriesPerCell:r.sliceCount},mask:{view:r.mask,entriesPerCell:r.sliceCount},coefficients:{view:r.output.coefficients,entriesPerCell:o},components:{view:r.output.components,entriesPerCell:r.sliceCount*3},breakIndex:{view:r.output.breakIndex,entriesPerCell:1},improvement:{view:r.output.improvement,entriesPerCell:1},status:{view:r.output.status,entriesPerCell:1},diagnostics:{view:r.output.diagnostics,entriesPerCell:6}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount,n(this.id,this.getInputs(),this.getOutputs(),this.chunkPlan)}getInputs(){return[this.props.values,...this.props.mask?[this.props.mask]:[],...this.props.dateAxis?[this.props.dateAxis.acquisitionTimes]:[]]}getOutputs(){return Object.values(this.props.output).filter(e=>e!==void 0)}getCommandNodes(e){let{props:t,id:n}=this,i=t.sliceCount;r(n,e,this.getInputs(),this.getOutputs()),t.dateAxis&&f(n,e,t.dateAxis);let d=t.dateAxis?`\n${p(this.ticksPerYear,i)}`:``;if(t.seasonality||t.fitMethod||t.missingPolicy||t.monitoring||t.output.diagnostics)return x(e,n,t,this.chunkPlan,d);let m=t.dateAxis?`rasterSliceYears(slice)`:`f32(slice) / ${i}.0`,h=t.dateAxis?`6.283185307179586 * rasterSliceYears(slice) / ${s(t.period)}`:`6.283185307179586 * f32(slice) / ${s(t.period)}`;return o(e,this.chunkPlan,{id:n,operation:`GPURasterSeasonalBreak`,invocationCount:t.cellCount,workgroupSize:32,bindings:[a(`values`,t.values),...t.mask?[a(`mask`,t.mask)]:[],...t.dateAxis?[u(t.dateAxis)]:[],...Object.entries(t.output).filter(([,e])=>e!==void 0).map(([e,t])=>a(e,t,!0))],declarations:l+c(i,5,!0)+d,body:`var design: array<f32, ${i*5}>; var response: array<f32, ${i}>; var valid: array<bool, ${i}>; var count = 0u; var energy = 0.0;
for (var slice = 0u; slice < ${i}u; slice++) {
  let source = index * ${i}u + slice; let value = values[valuesOffset + source];
  valid[slice] = finite(value) ${t.mask?`&& mask[maskOffset + source] != 0u`:``};
  if (!valid[slice]) { continue; }
  count++; response[slice] = value; energy += value * value;
  let angle = ${h};
  let row = array<f32, 4>(1.0, ${m}, cos(angle), sin(angle));
  for (var column = 0u; column < 4u; column++) { design[column * ${i}u + slice] = row[column]; }
}
var chosen: array<f32, 5>; var boundary = 0xffffffffu; var gain = 0.0; var code = 1u;
if (!finite(energy)) { code = 2u; }
else if (count >= ${Math.max(5,t.minimumSegmentLength*2)}u) {
  let baseline = leastSquares(design, response, 4u); code = 2u;
  if (baseline.valid) {
    code = 0u; for (var column = 0u; column < 4u; column++) { chosen[column] = baseline.coefficients[column]; }
    let residualFloor = max(1e-20, energy * 1e-12);
    let baselineScore = f32(count) * log(max(baseline.residual, residualFloor) / f32(count)) + 4.0 * log(f32(count));
    for (var split = ${t.minimumSegmentLength}u; split <= ${i-t.minimumSegmentLength}u; split++) {
      var before = 0u; var after = 0u;
      for (var slice = 0u; slice < ${i}u; slice++) { design[4u * ${i}u + slice] = 0.0; if (valid[slice]) { if (slice < split) { before++; } else { after++; design[4u * ${i}u + slice] = 1.0; } } }
      if (before < ${t.minimumSegmentLength}u || after < ${t.minimumSegmentLength}u) { continue; }
      let fit = leastSquares(design, response, 5u); if (!fit.valid) { continue; }
      let candidateGain = baselineScore - (f32(count) * log(max(fit.residual, residualFloor) / f32(count)) + 6.0 * log(f32(count)));
      if (candidateGain > max(gain, ${s(t.minimumBICGain??0)})) { gain = candidateGain; boundary = split; chosen = fit.coefficients; }
    }
  }
}
for (var column = 0u; column < 5u; column++) { coefficients[coefficientsOffset + index * 5u + column] = select(missing(), chosen[column], code == 0u); }
for (var slice = 0u; slice < ${i}u; slice++) {
  let destination = (index * ${i}u + slice) * 3u;
  var trend = missing(); var seasonal = missing(); var error = missing();
  if (code == 0u) { trend = chosen[0] + chosen[1] * ${m} + select(0.0, chosen[4], slice >= boundary); let angle = ${h}; seasonal = chosen[2] * cos(angle) + chosen[3] * sin(angle); if (valid[slice]) { error = response[slice] - trend - seasonal; } }
  components[componentsOffset + destination] = trend; components[componentsOffset + destination + 1u] = seasonal; components[componentsOffset + destination + 2u] = error;
}
breakIndex[breakIndexOffset + index] = boundary; improvement[improvementOffset + index] = select(missing(), gain, code == 0u); status[statusOffset + index] = code;`})}},D=36,O=[.04,.05,.42,.3],k=[-.4,1.3],A=20,j=g({parameters:_,rebuildOn:[`minimumBICGain`],caption:`A seasonal series per cell in; the strength of its level shift out.`,createInputs:async({random:e,aspect:t,reportInputProgress:n})=>{let r=Math.round(24*t),i=await b(r,24,[7,9],n),a=r*24;return{columns:r,rows:24,cellCount:a,sliceCount:D,observed:i,noise:Float32Array.from({length:a*D},()=>e()-.5)}},build(e,t,n){let{cellCount:r,sliceCount:i}=t,a=e.allocate(`series`,`float32`,r*i),o={coefficients:e.allocate(`coefficients`,`float32`,r*5),components:e.allocate(`components`,`float32`,r*i*3),breakIndex:e.allocate(`break-index`,`uint32`,r),improvement:e.allocate(`improvement`,`float32`,r),status:e.allocate(`status`,`uint32`,r)};return e.graph.add(new E({cellCount:r,sliceCount:i,values:a.view,period:12,minimumSegmentLength:8,minimumBICGain:n.minimumBICGain,output:{coefficients:o.coefficients.view,components:o.components.view,breakIndex:o.breakIndex.view,improvement:o.improvement.view,status:o.status.view}})),{outputs:{improvement:o.improvement,breakIndex:o.breakIndex,inset:e.allocate(`inset`,`float32`,i)},update:e=>{let n=new Float32Array(r*i);for(let a=0;a<r;a++){let r=t.observed[a*2],o=t.observed[a*2+1],s=Number.isFinite(o)?o-r:0;for(let o=0;o<i;o++)n[a*i+o]=r+.2*Math.sin(o/12*Math.PI*2)+(o>=A?s*e.shift:0)+e.noise*t.noise[a*i+o]}a.write(n)}}},interaction:{kind:`probe`,hint:`probe a cell series`,rest:[.5,.5],resolve:(e,{inputs:t,outputs:n,values:r,world:i,peek:a})=>{let{column:o,row:s,index:c}=y(t,i,e),l=t.observed[c*2],u=t.observed[c*2+1],d=Number.isFinite(u)?u-l:0;n.inset.write(Float32Array.from({length:D},(e,n)=>l+.2*Math.sin(n/12*Math.PI*2)+(n>=A?d*r.shift:0)+r.noise*t.noise[c*D+n]));let f=a(n.breakIndex),p=a(n.improvement),m=p?p[c]:0,h=f&&m>0?f[c]:-1,g=e=>i.width*(O[0]+e/35*(O[2]-O[0]));return{glyphs:[v(t,i,o,s),{shape:`box`,minimum:[g(0),i.height*O[1]],maximum:[g(35),i.height*O[3]]},...h>=0?[{shape:`line`,from:[g(h),i.height*O[1]],to:[g(h),i.height*O[3]]}]:[]],readout:h>=0?`break at month ${h} | BIC gain ${m.toFixed(0)}`:`no break found`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.improvement,columns:e.columns,rows:e.rows,ramp:`sequential`,range:[0,200],smoothing:!1},{layer:`chart`,kind:`line`,values:t.inset,range:k,rectangle:O,color:[1,1,1,.95]}]});export{j as default};