import{t as e}from"./local-variability-centering-8ayXowrJ.js";import{t}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as n}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as r}from"./rounded-difference-wgsl-DgXXQtNj.js";import{d as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-reduction-3lRYdrui.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as s}from"./spatial-statistics-bindings-Du05cp3H.js";import{a as c,o as l}from"./weights-construction-snapshot-BSTQgOz3.js";import{i as u,u as d}from"./spatial-weights-loss-CW3ZOBX8.js";import{t as f}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{t as p}from"./spatial-statistics-writable-dispatches-sx6Zbbgy.js";import{i as m,s as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as g}from"./spatial-statistics-counts-wgsl-Dz-SZIk5.js";import{r as _,u as v}from"./wgsl-common-BKrfDSni.js";import{t as y}from"./scaled-quotient-wgsl-UDyhQag6.js";import{C as b,D as x,N as S,_ as C,j as w,w as T}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as E,c as D,o as O,t as k}from"./gpu-chunked-spatial-weights-CffV9fvY.js";var A=4096,j=4294963199,M=2**24-1;function N(e,n){let r=Math.ceil(n.rows/A),a=i(e,`${n.id}-partials`,`float32`,r*n.columns*3);return[o(e,{id:`${n.id}-blocks`,operation:`GPUMultivariateLocalGeary`,variant:`moment-blocks`,invocationCount:r*n.columns,bindings:[...n.bindings,{name:`centered`,view:n.centered,type:`f32`,access:`read`},{name:`partials`,view:a,type:`f32`,access:`read_write`}],declarations:n.declarations,body:`let column = index / ${r}u; let blockIndex = index % ${r}u;
var count = 0u; var mean = 0.0; var squares = 0.0;
let begin = blockIndex * ${A}u;
for (var row = begin; row < min(begin + ${A}u, ${n.rows}u); row++) {
 if (!included(row)) { continue; }
 let value = centered[centeredOffset + row * ${n.columns}u + column]; count++;
 let delta = value - mean; mean += delta / f32(count); squares += delta * (value - mean);
}
let destination = partialsOffset + index * 3u; partials[destination] = f32(count); partials[destination + 1u] = mean; partials[destination + 2u] = squares;`}),o(e,{id:`${n.id}-merge`,operation:`GPUMultivariateLocalGeary`,variant:`moment-merge`,invocationCount:n.columns,bindings:[{name:`partials`,view:a,type:`f32`,access:`read`},{name:`variance`,view:n.variance,type:`f32`,access:`read_write`},...n.count?[{name:`populationCount`,view:n.count,type:`u32`,access:`read_write`}]:[]],declarations:`${n.declarations.split(`fn included`)[0]}\n${g}\n${t}`,body:`var count = 0u; var mean = 0.0; var squares = 0.0; var correction = 0.0;
for (var blockIndex = 0u; blockIndex < ${r}u; blockIndex++) {
 let source = partialsOffset + (index * ${r}u + blockIndex) * 3u;
 let blockCount = u32(partials[source]); if (blockCount == 0u) { continue; }
 // The empty aggregate has no mean: avoid squaring a large first block mean.
 if (count == 0u) { count = blockCount; mean = partials[source + 1u]; squares = partials[source + 2u]; continue; }
 let combined = count + blockCount; let delta = partials[source + 1u] - mean;
 let ratio = divideSpatialCounts(blockCount, combined);
 let term = partials[source + 2u] + multiplyBySpatialCount(delta * delta * ratio, count);
 let next = squares + term; correction += getAdditionRoundingError(squares, term, next); squares = next;
 mean += delta * ratio; count = combined;
}
variance[varianceOffset + index] = select(getNaN(), divideBySpatialCount(squares + correction, count), count > 0u);
${n.count?`if (index == 0u) { populationCount[populationCountOffset] = count; }`:``}`})]}function P(e={},t=new Float32Array(1)){let n=`getGPULocalSpatialHeteroscedasticityParameterValues`;return C(n,`target.length`,t.length,1),C(n,`residualPower`,e.residualPower??2,1,2),t[0]=e.residualPower??2,t}var F=[`statistic`,`status`,`normalizedResiduals`,`residualCount`,`includedCount`];function I(e){let t=c(e,[`id`,`weights`,`values`,`mask`,`output`,`residualPower`,`variableCount`,`mode`]);return Object.freeze({...t,weights:l(t.weights),output:c(t.output,F)})}var L=class{props;id;residualPowerValues;constructor(e){let t=I(e);this.props=t,this.id=t.id??`local-spatial-heteroscedasticity`,z(this.id,t,1);let n=[t.output.statistic,t.output.status,t.output.normalizedResiduals,t.output.residualCount];p(this.id,{statistic:t.output.statistic,status:t.output.status,normalizedResiduals:t.output.normalizedResiduals,residualCount:t.output.residualCount},[[`statistic`,`status`]]),t.output.residualCount&&(w(t.output.residualCount,[`uint32`],`${this.id} output.residualCount`),C(this.id,`output.residualCount.length`,t.output.residualCount.length,1,1),T(this.id,[t.output.residualCount],V(t)));let r=t.residualPower??2;typeof r==`number`?(C(this.id,`residualPower`,r,1,2),this.residualPowerValues=P({residualPower:r})):(w(r,[`float32`],`${this.id} residualPower`),C(this.id,`residualPower.length`,r.length,1),T(this.id,n,[r])),t.output.normalizedResiduals&&(w(t.output.normalizedResiduals,[`float32`],`${this.id} normalizedResiduals`),S(this.id,`normalizedResiduals`,t.output.normalizedResiduals,B(t)),T(this.id,[t.output.normalizedResiduals],V(t)))}getCommandNodes(e){let{id:c}=this;s(e,c,this.props);let l=u(e,c,[this.props.weights]),d={...this.props,weights:{...this.props.weights,status:{overflow:l.view}}},p=B(d);s(e,c,d,{"row scratch":p*4,"moment partials":Math.ceil(p/A)*(`variableCount`in d?Number(d.variableCount):1)*12});let m=k(d.weights);b(e.device,c,`residual scratch`,p*Float32Array.BYTES_PER_ELEMENT,`reduce the row count`);let S=i(e,`${c}-finite-residuals`,`float32`,p),C=i(e,`${c}-residual-counts`,`uint32`,p),w=i(e,`${c}-maximum-residual`,`float32`,1),T=i(e,`${c}-normalized-sum`,`float32`,1),D=d.output.residualCount??i(e,`${c}-residual-count`,`uint32`,1),O=i(e,`${c}-residuals`,`float32`,p),j=i(e,`${c}-mean`,`float32`,1);x(c,e,[d.values,d.mask,...E(d.weights),d.weights.status?.overflow,d.output.statistic,d.output.status,d.output.normalizedResiduals,typeof d.residualPower==`object`?d.residualPower:void 0]);let M=h(e,`${c}-parameters`,this.residualPowerValues??d.residualPower),N=[...l.nodes,...M.nodes,...m.map(i=>f(e,{rowBase:i.rowStart,id:`${c}-residuals${i.idSuffix}`,operation:`GPULocalSpatialHeteroscedasticity`,variant:`residuals`,invocationCount:i.rowCount,bindings:[...U(d,i.weights),{name:`parameters`,view:M.parameters,type:`f32`,access:`read`},{name:`residuals`,view:O,type:`f32`,access:`read_write`}],declarations:`${W(d,p,1,i)}\n${t}\n${n}\n${r}`,body:`var result = getNaN();
if (included(index)) {
  let focus = values[valuesOffset + index];
  var weighted = 0.0;
  var weightedError = 0.0;
  var weightedErrorLow = 0.0;
  let runtimeZero = bitcast<u32>(parameters[parametersOffset]) >> 31u;
  var total = 0.0;
  var constantNeighborhood = true;
  ${G(`let difference = getRoundedDifference(values[valuesOffset + neighbor], focus, runtimeZero);
    // The rounded subtraction can lose the entire harmonic residual before multiplication.
    // Carry its low part as well as the product and running-sum rounding errors.
    let differenceError = getAdditionRoundingError(values[valuesOffset + neighbor], -focus, difference);
    let term = getRoundedDifference(weight * difference, 0.0, runtimeZero);
    let next = getRoundedDifference(weighted + term, 0.0, runtimeZero);
    let scaledDifferenceError = getRoundedDifference(weight * differenceError, 0.0, runtimeZero);
    weightedErrorLow += getMultiplicationRoundingError(weight, differenceError, scaledDifferenceError);
    // The corrections are themselves summed with compensation: their own rounding can be as
    // large as a harmonic residual's last place (review B1, R19 W5-16).
    for (var part = 0u; part < 3u; part++) {
      let correction = select(select(scaledDifferenceError, getMultiplicationRoundingError(weight, difference, term), part == 1u), getAdditionRoundingError(weighted, term, next), part == 0u);
      let nextError = getRoundedDifference(weightedError + correction, 0.0, runtimeZero);
      weightedErrorLow += getAdditionRoundingError(weightedError, correction, nextError);
      weightedError = nextError;
    }
    weighted = next; total += weight;
    constantNeighborhood = constantNeighborhood && values[valuesOffset + neighbor] == values[valuesOffset + index];`,i)}
  if (total > 0.0) {
    // weighted + weightedError + weightedErrorLow, adding the two leading parts with their error.
    let leading = getRoundedDifference(weighted + weightedError, 0.0, runtimeZero);
    let trailing = getAdditionRoundingError(weighted, weightedError, leading) + weightedErrorLow;
    var deviation = abs((leading + trailing) / total);
    // Equal finite values have exactly zero residual. An approximate GPU reciprocal in the
    // weighted mean must not create a residual field that later gets normalized into a pattern.
    // The weighted differences also preserve harmonic zero residuals with unequal neighbors.
    if (constantNeighborhood) { deviation = 0.0; }
    result = select(deviation * deviation, deviation, parameters[parametersOffset] == 1.0);
  }
}
residuals[residualsOffset + index] = result;`})),o(e,{id:`${c}-finite-residuals`,operation:`GPULocalSpatialHeteroscedasticity`,variant:`finite-residuals`,invocationCount:p,bindings:[{name:`residuals`,view:O,type:`f32`,access:`read`},{name:`finiteResiduals`,view:S,type:`f32`,access:`read_write`},{name:`residualCounts`,view:C,type:`u32`,access:`read_write`}],declarations:v,body:`let value = residuals[residualsOffset + index];
let finite = isFiniteBits(value);
finiteResiduals[finiteResidualsOffset + index] = select(0.0, value, finite);
residualCounts[residualCountsOffset + index] = u32(finite);`}),...new a({id:`${c}-maximum-residual`,input:S,output:w,operation:`max`}).getCommandNodes(e),...new a({id:`${c}-residual-count`,input:C,output:D,operation:`sum`}).getCommandNodes(e),o(e,{id:`${c}-scale-residuals`,operation:`GPULocalSpatialHeteroscedasticity`,variant:`scale-residuals`,invocationCount:p,bindings:[{name:`finiteResiduals`,view:S,type:`f32`,access:`read_write`},{name:`maximumResidual`,view:w,type:`f32`,access:`read`}],declarations:y,body:`let maximum = maximumResidual[maximumResidualOffset];
var scaled = 0.0;
if (maximum > 0.0) {
  // A direct division can flush the reciprocal of a large maximum to zero.
  scaled = getScaledQuotient(finiteResiduals[finiteResidualsOffset + index], maximum, 1.0, 0);
}
finiteResiduals[finiteResidualsOffset + index] = scaled;`}),...new a({id:`${c}-normalized-sum`,input:S,output:T,operation:`sum`}).getCommandNodes(e),o(e,{id:`${c}-mean`,operation:`GPULocalSpatialHeteroscedasticity`,variant:`mean`,invocationCount:1,bindings:[{name:`maximumResidual`,view:w,type:`f32`,access:`read`},{name:`normalizedSum`,view:T,type:`f32`,access:`read`},{name:`residualCount`,view:D,type:`u32`,access:`read`},{name:`mean`,view:j,type:`f32`,access:`read_write`}],declarations:`${_}
${g}
// 2^126 is finite; splitting larger exponents avoids an overflowing ldexp scale.
const MAXIMUM_MEAN_SCALE_EXPONENT: i32 = 126;`,body:`let count = residualCount[residualCountOffset];
let maximum = frexp(maximumResidual[maximumResidualOffset]);
// Keep the maximum's exponent out of float products, including compiler reassociation.
let fraction = maximum.fract * divideBySpatialCount(normalizedSum[normalizedSumOffset], count);
let firstExponent = min(maximum.exp, MAXIMUM_MEAN_SCALE_EXPONENT);
let average = ldexp(ldexp(fraction, firstExponent), maximum.exp - firstExponent);
mean[meanOffset] = select(getNaN(), average, count > 0u);`}),...m.map(t=>f(e,{rowBase:t.rowStart,id:`${c}-finish${t.idSuffix}`,operation:`GPULocalSpatialHeteroscedasticity`,variant:`finish`,invocationCount:t.rowCount,bindings:[{name:`offsets`,view:t.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.weights.weights,type:`f32`,access:`read`},{name:`residuals`,view:O,type:`f32`,access:`read`},{name:`mean`,view:j,type:`f32`,access:`read`},{name:`result`,view:d.output.statistic,type:`f32`,access:`read_write`},{name:`status`,view:d.output.status,type:`u32`,access:`read_write`},...d.weights.status?.overflow?[{name:`overflow`,view:d.weights.status.overflow,type:`u32`,access:`read`}]:[]],declarations:`${_}\n${v}\n${y}\n`,body:`var resultValue = getNaN(); var state = 1u;
if (isFiniteBits(residuals[residualsOffset + index])) {
  var total = 0.0; var weighted = 0.0;
  let rowBegin = offsets[offsetsOffset + ${H(t)}];
  let rowEnd = offsets[offsetsOffset + ${H(t)} + 1u];
  for (var slot = rowBegin; slot < min(rowEnd, CAPACITY); slot++) {
    let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
    if (neighbor >= ${p}u || neighbor == index || !(weight > 0.0) || !isFiniteBits(weight)) { continue; }
    let residual = residuals[residualsOffset + neighbor];
    if (isFiniteBits(residual)) { weighted += weight * residual; total += weight; }
  }
  state = 2u;
  if (total > 0.0 && mean[meanOffset] > 0.0) {
    if (isFiniteBits(weighted) && isFiniteBits(total) && isFiniteBits(mean[meanOffset])) {
      resultValue = getScaledQuotient(weighted, total, mean[meanOffset], 0);
    } else {
      resultValue = weighted / total / mean[meanOffset];
    }
    state = 0u;
  }
}
${d.weights.status?.overflow?`if (overflow[overflowOffset] != 0u) { state = 3u; resultValue = getNaN(); }`:``}
if (!isFiniteBits(resultValue) && state == 0u) { state = 2u; }
result[resultOffset + index] = resultValue; status[statusOffset + index] = state;`}))];return d.output.normalizedResiduals&&N.push(o(e,{id:`${c}-normalized-residuals`,operation:`GPULocalSpatialHeteroscedasticity`,variant:`normalized-residuals`,invocationCount:p,bindings:[{name:`residuals`,view:O,type:`f32`,access:`read`},{name:`mean`,view:j,type:`f32`,access:`read`},{name:`normalized`,view:d.output.normalizedResiduals,type:`f32`,access:`read_write`}],declarations:`${_}\n${v}\n${y}`,body:`let average = mean[meanOffset];
let residual = residuals[residualsOffset + index];
var normalizedValue = getNaN();
if (average > 0.0 && isFiniteBits(average)) {
  normalizedValue = residual;
  if (isFiniteBits(residual)) {
    normalizedValue = getScaledQuotient(residual, average, 1.0, 0);
  }
}
normalized[normalizedOffset + index] = normalizedValue;`})),N}},R=class{props;id;constructor(e){let t=I(e);this.props=t,this.id=t.id??`multivariate-local-geary`;let{includedCount:n,statistic:r,status:i}=t.output;if(z(this.id,t,t.variableCount),t.mode!==void 0&&t.mode!==`tiled`&&t.mode!==`reference`)throw Error(`${this.id} mode must be tiled or reference`);t.mode===`reference`&&C(this.id,`weights.rowCount (LOCAL_VARIABILITY_REFERENCE_MAXIMUM_ROWS)`,B(t),1,M),n&&(w(n,[`uint32`],`${this.id} output.includedCount`),C(this.id,`output.includedCount.length`,n.length,1),T(this.id,[n],V(t))),p(this.id,{statistic:r,status:i,includedCount:n},[[`statistic`,`status`]])}getCommandNodes(t){let{id:n}=this;s(t,n,this.props);let r=u(t,n,[this.props.weights]),a={...this.props,weights:{...this.props.weights,status:{overflow:r.view}}},{includedCount:c}=a.output,l=B(a);s(t,n,a,{"row scratch":l*4,"moment partials":Math.ceil(l/A)*(`variableCount`in a?Number(a.variableCount):1)*12});let d=k(a.weights),p=i(t,`${n}-variance`,`float32`,a.variableCount),m=U(a,d[0].weights);x(n,t,[a.values,a.mask,...E(a.weights),a.weights.status?.overflow,a.output.statistic,a.output.status]);let h=W(a,l,a.variableCount,d[0]),g=m.filter(e=>[`values`,`mask`,`overflow`].includes(e.name)),v=e(t,{id:n,rows:l,columns:a.variableCount,values:a.values,bindings:g,declarations:h}),b=[...r.nodes,...v.nodes,...a.mode===`reference`?[o(t,{id:`${n}-moments`,operation:`GPUMultivariateLocalGeary`,variant:`moments`,invocationCount:a.variableCount,bindings:[...g,{name:`centered`,view:v.values,type:`f32`,access:`read`},{name:`variance`,view:p,type:`f32`,access:`read_write`},...c?[{name:`populationCount`,view:c,type:`u32`,access:`read_write`}]:[]],declarations:h,body:`var count = 0.0; var mean = 0.0; var squared = 0.0;
for (var row = 0u; row < ${l}u; row++) {
  if (!included(row)) { continue; }
  let value = centered[centeredOffset + row * ${a.variableCount}u + index];
  count += 1.0; let difference = value - mean; mean += difference / count; squared += difference * (value - mean);
}
variance[varianceOffset + index] = select(getNaN(), squared / count, count > 0.0);
${c?`if (index == 0u) { populationCount[populationCountOffset] = u32(count); }`:``}`})]:N(t,{id:n,rows:l,columns:a.variableCount,bindings:g,declarations:h,variance:p,centered:v.values,count:c}),...d.map(e=>f(t,{rowBase:e.rowStart,id:`${n}-statistic${e.idSuffix}`,operation:`GPUMultivariateLocalGeary`,variant:`statistic`,invocationCount:e.rowCount,bindings:[...U(a,e.weights).filter(e=>e.name!==`overflow`),{name:`variance`,view:p,type:`f32`,access:`read`},{name:`result`,view:a.output.statistic,type:`f32`,access:`read_write`},{name:`status`,view:a.output.status,type:`u32`,access:`read_write`}],declarations:`${W({...a,weights:{...a.weights,status:void 0}},l,a.variableCount,e)}\n${y}`,body:`var state = 1u; var resultValue = getNaN();
if (included(index)) {
  var sum = 0.0; var total = 0.0; var defined = true;
  for (var column = 0u; column < ${a.variableCount}u; column++) { defined = defined && variance[varianceOffset + column] > 0.0 && isFiniteBits(variance[varianceOffset + column]); }
  if (defined) {
    ${G(`var distance = 0.0;
      for (var column = 0u; column < ${a.variableCount}u; column++) {
        let difference = values[valuesOffset + index * ${a.variableCount}u + column] - values[valuesOffset + neighbor * ${a.variableCount}u + column];
        // Normalize before squaring: the squared raw difference can overflow although the
        // variance and the dimensionless Geary statistic are finite. Exponent scaling also
        // prevents Metal's reciprocal lowering from flushing a large denominator to zero.
        let standardized = getScaledQuotient(difference, sqrt(variance[varianceOffset + column]), 1.0, 0);
        distance += standardized * standardized;
      }
      sum += weight * distance; total += weight;`,e)}
  }
  state = 2u;
  if (defined && total > 0.0) { resultValue = sum / total / ${a.variableCount}.0; state = select(2u, 0u, isFiniteBits(resultValue)); }
}
result[resultOffset + index] = resultValue; status[statusOffset + index] = state;`}))];return a.weights.status?.overflow&&b.push(o(t,{id:`${n}-upstream-status`,operation:`GPUMultivariateLocalGeary`,variant:`upstream-status`,invocationCount:l,bindings:[{name:`overflow`,view:a.weights.status.overflow,type:`u32`,access:`read`},{name:`result`,view:a.output.statistic,type:`f32`,access:`read_write`},{name:`status`,view:a.output.status,type:`u32`,access:`read_write`}],declarations:_,body:`if (overflow[overflowOffset] != 0u) { result[resultOffset + index] = getNaN(); status[statusOffset + index] = 3u; }`})),b}};function z(e,t,n){let r=D(e,t.weights);C(e,`weights.rowCount (LOCAL_VARIABILITY_MAXIMUM_ROWS)`,r,1,j),C(e,`variableCount (LOCAL_VARIABILITY_MAXIMUM_VARIABLE_COUNT)`,n,1,32),C(e,`values.length (uint32 row-major addressing)`,t.values.length,1,4294967295),m(e,{statistic:t.output.statistic,status:t.output.status});let i=[t.values,t.output.statistic,t.output.status,t.mask],a=[r*n,r,r,r];for(let t=0;t<i.length;t++){let n=i[t];if(n&&(w(n,[t<2?`float32`:`uint32`],e),n.length!==a[t]))throw Error(`${e}: invalid row count`)}T(e,[t.output.statistic,t.output.status],V(t))}function B(e){return O(e.weights)?e.weights.rowCount:e.weights.offsets.length-1}function V(e){return[e.values,e.mask,...d(e.id??`local-variability`,[e.weights]),...E(e.weights)]}function H(e){return`index - WEIGHTS_ROW_START`}function U(e,t){return[{name:`values`,view:e.values,type:`f32`,access:`read`},{name:`offsets`,view:t.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.weights,type:`f32`,access:`read`},...e.mask?[{name:`mask`,view:e.mask,type:`u32`,access:`read`}]:[],...e.weights.status?.overflow?[{name:`overflow`,view:e.weights.status.overflow,type:`u32`,access:`read`}]:[]]}function W(e,t,n,r){return`${_}\n${v}
const ROWS: u32 = ${t}u;

fn included(row: u32) -> bool {
  if (row >= ROWS) { return false; }
  ${e.mask?`if (mask[maskOffset + row] == 0u) { return false; }`:``}
  ${e.weights.status?.overflow?`if (overflow[overflowOffset] != 0u) { return false; }`:``}
  for (var column = 0u; column < ${n}u; column++) {
    if (!isFiniteBits(values[valuesOffset + row * ${n}u + column])) { return false; }
  }
  return true;
}`}function G(e,t){let n=H(t);return`for (var slot = offsets[offsetsOffset + ${n}]; slot < min(offsets[offsetsOffset + ${n} + 1u], CAPACITY); slot++) {
    let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
    if (neighbor == index || !included(neighbor) || !(weight > 0.0) || !isFiniteBits(weight)) { continue; }
    ${e}
  }`}export{R as n,L as t};