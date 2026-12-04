import{i as e,r as t,t as n}from"./local-regression-intercept-wgsl-Cqlk5Qxc.js";import{t as r}from"./compensated-sum-wgsl-BN0GHFR_.js";import{rt as i}from"./dist-DkmyNt-b.js";import{c as a,d as o,g as s,m as c,n as l}from"./construction-snapshot-DoJVhTks.js";import{t as u}from"./rounded-difference-wgsl-DgXXQtNj.js";import{s as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as f,_ as p,j as m,v as h,w as ee}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g,b as _,v as te}from"./spatial-context-DmS4L1rK.js";import{a as v,i as ne,n as re,r as ie,t as ae}from"./gwr-scalability-utils-BLP4NZ7k.js";import{i as y,t as b}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{o as x}from"./analysis-validation-error-CvcPbFHS.js";import{t as S}from"./gpu-reduction-3lRYdrui.js";import{n as oe,p as C,r as se,u as w}from"./wgsl-common-BKrfDSni.js";import{C as T,S as E,_ as D,a as O,d as ce,f as le,i as k,l as ue,n as A,o as de,r as j,s as fe,t as M,v as pe,w as me,x as he,y as N}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{n as ge}from"./gwr-golden-section-nodes-D_HQOLgq.js";import{n as P}from"./spatial-regression-solve-BI7Ti-Za.js";import{r as _e}from"./local-collinearity-wgsl-CKjcBBZN.js";import{n as F}from"./local-regression-pairs-wgsl-C5hbwSsM.js";import{n as I}from"./gwr-student-t-Vj_-6QB8.js";function L(e,t){let n=t.workgroupSize??256,r=b(t.operation,Math.max(t.invocationCount,1),n,e.device.limits.maxComputeWorkgroupsPerDimension),i=`${t.bindings.map((e,t)=>`const ${e.name}Offset: u32 = ${s(e.view)}u;
@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
${t.declarations??``}
@compute @workgroup_size(${n})
fn main(@builtin(local_invocation_index) localInvocationIndex: u32,
        @builtin(workgroup_id) workgroupId: vec3u,
        @builtin(num_workgroups) workgroupCount: vec3u) {
  ${t.bindings.map(e=>`_ = &${e.name};`).join(`
  `)}
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  let index = workgroupIndex * ${n}u + localInvocationIndex;
  ${t.body}
}`;return x({id:t.id,condition:t.condition,resources:[...t.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),...t.extraResources??[]],workload:{operation:t.operation,...t.variant?{variant:t.variant}:{},commandCount:1,maximumInvocationCount:t.invocationCount,maximumWorkgroupCount:r.x*r.y*r.z},compile:({device:e})=>{let n=new y(e,{id:t.id,source:i,shaderLayout:{bindings:t.bindings.map((e,t)=>({name:e.name,type:e.access===`read`?`read-only-storage`:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:i})=>n.dispatch(e,{bindings:Object.fromEntries(t.bindings.map(e=>[e.name,c(e.view,()=>i(e.view))])),x:r.x,y:r.y,z:r.z}),destroy:()=>n.destroy()}}})}function ve(e,t){return[[`global reduction channels and shrinking published reduction scratch`,Math.ceil(e/64)*64*t*4],[`global reduction scalar slots`,t*64*4]]}function ye(e,t){let{id:n,tileCount:r,candidateWidth:i,source:a}=t,s=i*5,c=Math.ceil(r/64)*64,l=o(e,`${n}-reduction-channels`,`float32`,c*s),u=o(e,`${n}-reduction-totals`,`float32`,s*64),f=Array.from({length:s},(t,n)=>({input:e.createDataView(l.buffer,{format:`float32`,length:r,byteOffset:n*c*4}),output:e.createDataView(u.buffer,{format:`float32`,length:1,byteOffset:n*64*4})}));return{totals:u,createNodes:t=>[d(e,{id:`${n}${t}-reduction-gather`,operation:`GPUGeographicallyWeightedRegression`,variant:`reduction-gather`,invocationCount:r*s,bindings:[{name:`sourceValues`,view:a,type:`f32`,access:`read`},{name:`channels`,view:l,type:`f32`,access:`read_write`}],declarations:`const TILE_COUNT: u32 = ${r}u;\nconst CHANNEL_COUNT: u32 = ${s}u;\nconst CHANNEL_STRIDE: u32 = ${c}u;`,body:`let tile = index / CHANNEL_COUNT;
  let channel = index % CHANNEL_COUNT;
  channels[channelsOffset + channel * CHANNEL_STRIDE + tile] = sourceValues[sourceValuesOffset + tile * CHANNEL_COUNT + channel];`}),...f.flatMap((r,i)=>new S({id:`${n}${t}-sum-${i}`,...r,operation:`sum`}).getCommandNodes(e))]}}function be(e,t){let{id:n,tileCount:r,statistics:i,summary:a}=t,s=[0,1,2].map(t=>o(e,`${n}-variance-channel-${t}`,`float32`,r)),c=[0,1,2].map(t=>o(e,`${n}-variance-total-${t}`,`float32`,1)),l=o(e,`${n}-variance-anchor-rows`,`float32`,r),f=o(e,`${n}-variance-first-tile`,`float32`,1),p=(e,t,n)=>({name:e,view:t,access:n,type:`f32`}),m=`const TILE_COUNT: u32 = ${r}u;`;return[d(e,{id:`${n}-variance-anchor-rows`,operation:`GPUGeographicallyWeightedRegression`,variant:`variance-anchor`,invocationCount:r,bindings:[p(`statistics`,i,`read`),p(`anchorRows`,l,`read_write`)],declarations:m,body:`anchorRows[anchorRowsOffset + index] = select(f32(TILE_COUNT), f32(index), statistics[statisticsOffset + 3u * index] > 0.0);`}),...new S({id:`${n}-variance-first-tile`,input:l,output:f,operation:`min`}).getCommandNodes(e),d(e,{id:`${n}-variance-centre`,operation:`GPUGeographicallyWeightedRegression`,variant:`variance-centre`,invocationCount:r,bindings:[p(`statistics`,i,`read`),p(`firstTile`,f,`read`),p(`counts`,s[0],`read_write`),p(`deviations`,s[1],`read_write`)],declarations:`${m}\n${u}`,body:`let count = statistics[statisticsOffset + 3u * index];
  let anchorIndex = min(u32(firstTile[firstTileOffset]), TILE_COUNT - 1u);
  let anchor = statistics[statisticsOffset + 3u * anchorIndex + 1u];
  let runtimeZero = bitcast<u32>(firstTile[firstTileOffset]) & 0x80000000u;
  counts[countsOffset + index] = count;
  deviations[deviationsOffset + index] = count * getRoundedDifference(statistics[statisticsOffset + 3u * index + 1u], anchor, runtimeZero);`}),...[0,1].flatMap(t=>new S({id:`${n}-variance-sum-${t}`,input:s[t],output:c[t],operation:`sum`}).getCommandNodes(e)),d(e,{id:`${n}-variance-squares`,operation:`GPUGeographicallyWeightedRegression`,variant:`variance-squares`,invocationCount:r,bindings:[p(`statistics`,i,`read`),p(`firstTile`,f,`read`),p(`totalCount`,c[0],`read`),p(`totalDeviation`,c[1],`read`),p(`squares`,s[2],`read_write`)],declarations:`${m}\n${u}`,body:`let count = statistics[statisticsOffset + 3u * index];
  let anchorIndex = min(u32(firstTile[firstTileOffset]), TILE_COUNT - 1u);
  let anchor = statistics[statisticsOffset + 3u * anchorIndex + 1u];
  let runtimeZero = bitcast<u32>(firstTile[firstTileOffset]) & 0x80000000u;
  let meanDeviation = totalDeviation[totalDeviationOffset] / max(totalCount[totalCountOffset], 1.0);
  let delta = getRoundedDifference(statistics[statisticsOffset + 3u * index + 1u], anchor, runtimeZero) - meanDeviation;
  squares[squaresOffset + index] = statistics[statisticsOffset + 3u * index + 2u] + count * delta * delta;`}),...new S({id:`${n}-variance-sum-2`,input:s[2],output:c[2],operation:`sum`}).getCommandNodes(e),d(e,{id:`${n}-summarize`,operation:`GPUGeographicallyWeightedRegression`,variant:`summarize`,invocationCount:1,bindings:[p(`totalSquares`,c[2],`read`),p(`summary`,a,`read_write`)],declarations:se,body:`let squares = totalSquares[totalSquaresOffset];
  var value = getNaN();
  if (summary[summaryOffset + 5u] > 0.5 && squares > 0.0) { value = 1.0 - summary[summaryOffset] / squares; }
  summary[summaryOffset + 3u] = value;`})]}function xe(e,t){let{id:n,tileCount:r,tileCandidates:i}=t,a=[0,1,2].map(t=>o(e,`${n}-search-bound-channel-${t}`,`float32`,r)),s=[0,1,2].map(t=>o(e,`${n}-search-bound-total-${t}`,`float32`,1));return[d(e,{id:`${n}-search-bound-channels`,operation:`GPUGeographicallyWeightedRegression`,variant:`search-bound-channels`,invocationCount:r,bindings:[{name:`sourceValues`,view:i,type:`f32`,access:`read`},...a.map((e,t)=>({name:`channel${t}`,view:e,type:`f32`,access:`read_write`}))],body:a.map((e,t)=>`channel${t}[channel${t}Offset + index] = sourceValues[sourceValuesOffset + index * 3u + ${t}u];`).join(`
`)}),...a.flatMap((t,r)=>new S({id:`${n}-search-bound-${r}`,input:t,output:s[r],operation:r===0?`min`:r===1?`max`:`sum`}).getCommandNodes(e)),d(e,{id:`${n}-search-bound-record`,operation:`GPUGeographicallyWeightedRegression`,variant:`search-bound-record`,invocationCount:1,bindings:[...s.map((e,t)=>({name:`total${t}`,view:e,type:`f32`,access:`read`})),{name:`tileCandidates`,view:i,type:`f32`,access:`read_write`}],body:s.map((e,t)=>`tileCandidates[tileCandidatesOffset + ${t}u] = total${t}[total${t}Offset];`).join(`
`)})]}function Se(e){let{coefficientCount:t,indexGridSize:r,hasConditionNumber:i,hasVariance:a,sphereRadius:o}=e,s=e.gaussianCutoff??null,c=!!r,l=e.preciseScalarFit&&t===2,d=l&&o===null?`getFitWeight(origin, getPosition(row), bandwidth)`:`getWeight(getDistance(origin, getPosition(row)), bandwidth)`;return`
${u}
${n}
${l?F():``}
${c?``:C}
${P(t)}
${A(t)}
${O(s)}
${i?_e(t):``}
${r?k(r,s):``}
struct LocalFit {
  ok: bool,
  hat: f32,
  weightSum: f32,
  weightedResponse: f32,
  // beta[0] is the fitted value minus response[i]; predictor columns are centered on row i.
  beta: array<f32, ${t}>,
  // diag((X'WX)^-1 X'W^2 X (X'WX)^-1) of the original (uncentered) coefficients; NaN when not
  // finite. Only filled when the squared-weight Gram matrix is accumulated.
  variance: array<f32, ${t}>
}

fn getPosition(row: u32) -> vec2f {
  return vec2f(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

${j(o)}

fn getWeight(distance: f32, bandwidth: f32) -> f32 {
  return getLocalKernelWeight(distance, bandwidth, getIsBisquare());
}

${l&&o===null?`fn getFitWeight(origin: vec2f, point: vec2f, bandwidth: f32) -> f32 {
  if (getIsBisquare() && bandwidth >= 1.0e-15 && bandwidth <= 1.0e15) {
    let delta = point - origin;
    // Most grid candidates can be rejected before forming either low word.
    if (dot(delta, delta) > (bandwidth * bandwidth) * 1.000001) { return 0.0; }
    let norm = addRegressionPairs(multiplyRegressionPair(vec2f(delta.x, 0.0), delta.x),
      multiplyRegressionPair(vec2f(delta.y, 0.0), delta.y));
    let bandSquared = multiplyRegressionPair(vec2f(bandwidth, 0.0), bandwidth);
    if (norm.x > bandSquared.x) { return 0.0; }
    let gap = addRegressionPairs(bandSquared, -norm);
    if (!(gap.x > 0.0)) { return 0.0; }
    let ratio = divideRegressionPair(gap, bandSquared);
    return multiplyRegressionPairs(ratio, ratio).x;
  }
  return getWeight(getDistance(origin, point), bandwidth);
}`:``}

${r&&o===null?ue():`// Keeps the maximumK smallest squared distances from row i (itself included) in ascending order.
fn selectNeighborDistances(i: u32, maximumK: u32, list: ptr<function, array<f32, MAXIMUM_NEIGHBORS>>) {
  for (var slot = 0u; slot < MAXIMUM_NEIGHBORS; slot++) {
    (*list)[slot] = SENTINEL;
  }
  let origin = getPosition(i);
  for (var row = 0u; row < ROW_COUNT; row++) {
    if (rowValid[rowValidOffset + row] == 0u) {
      continue;
    }
    let squared = getSquaredDistance(origin, getPosition(row));
    if (squared < (*list)[maximumK - 1u]) {
      var slot = maximumK - 1u;
      loop {
        if (slot == 0u || (*list)[slot - 1u] <= squared) {
          break;
        }
        (*list)[slot] = (*list)[slot - 1u];
        slot = slot - 1u;
      }
      (*list)[slot] = squared;
    }
  }
}`}

// Positive bandwidth of a ladder value for the focal row of the neighbour list, or -1 when the
// value is invalid there (fixed: not positive; adaptive: k outside [2, MAXIMUM_NEIGHBORS] or more
// than the included rows).
fn getBandwidthForValue(value: f32, isAdaptive: bool, list: ptr<function, array<f32, MAXIMUM_NEIGHBORS>>) -> f32 {
  if (!isAdaptive) {
    return select(-1.0, value, value > 0.0 && isFiniteBits(value));
  }
  if (!(value >= 2.0) || value > f32(MAXIMUM_NEIGHBORS)) {
    return -1.0;
  }
  let squared = (*list)[u32(floor(value + 0.5)) - 1u];
  if (squared >= SENTINEL) {
    return -1.0;
  }
  return sqrt(squared) * ADAPTIVE_FACTOR;
}

fn fitLocation(i: u32, bandwidth: f32) -> LocalFit {
  var a: array<f32, ${t*t}>;
  var b: array<f32, ${t}>;
  var z: array<f32, ${t}>;
  ${l?`var moments: array<vec2f, 5>;`:``}
  ${a?`var squared: array<f32, ${t*t}>;`:``}
  var fit: LocalFit;
  fit.ok = false;
  fit.hat = 0.0;
  fit.weightSum = 0.0;
  fit.weightedResponse = 0.0;
  for (var column = 0u; column < P; column++) {
    fit.beta[column] = 0.0;
    fit.variance[column] = getNaN();
    b[column] = 0.0;
  }
  for (var entry = 0u; entry < P * P; entry++) {
    a[entry] = 0.0;
    ${a?`squared[entry] = 0.0;`:``}
  }
  let origin = getPosition(i);
  let originBase = predictorsOffset + i * PREDICTOR_COUNT;
  z[0] = 1.0;
  ${M(`let weight = ${d};
    if (!(weight > 0.0)) {
      continue;
    }
    let rowBase = predictorsOffset + row * PREDICTOR_COUNT;
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      z[column + 1u] = predictors[rowBase + column] - predictors[originBase + column];
    }
    let y = response[responseOffset + row];
    // The validation pass writes one for retained rows. This independent buffer load
    // preserves the rounded anchor difference under GPU fast math.
    let runtimeZero = rowValid[rowValidOffset + i] - 1u;
    let anchoredResponse = getRoundedDifference(y, response[responseOffset + i], runtimeZero);
    ${l?``:`fit.weightedResponse += weight * anchoredResponse;`}
    ${l?`let weightedX = multiplyRegressionPair(vec2f(weight, 0.0), z[1]);
    moments[0] = addRegressionPairs(moments[0], vec2f(weight, 0.0));
    moments[1] = addRegressionPairs(moments[1], weightedX);
    moments[2] = addRegressionPairs(moments[2], multiplyRegressionPair(weightedX, z[1]));
    moments[3] = addRegressionPairs(moments[3], multiplyRegressionPair(vec2f(weight, 0.0), anchoredResponse));
    moments[4] = addRegressionPairs(moments[4], multiplyRegressionPair(weightedX, anchoredResponse));`:``}
    ${!l||a?`for (var r = 0u; r < P; r++) {
      let weighted = weight * z[r];
      ${l?``:`b[r] = b[r] + weighted * anchoredResponse;`}
      for (var c = 0u; c <= r; c++) {
        ${l?``:`a[r * P + c] = a[r * P + c] + weighted * z[c];`}
        ${a?`squared[r * P + c] = squared[r * P + c] + weighted * weight * z[c];`:``}
      }
    }`:``}`,c)}
  ${l?`fit.weightedResponse = moments[3].x;
  a[0] = moments[0].x;
  a[2] = moments[1].x;
  a[3] = moments[2].x;
  b[0] = moments[3].x;
  b[1] = moments[4].x;`:``}
  fit.weightSum = a[0];
  var scale: array<f32, ${t}>;
  if (!factorEquilibrated_${t}(&a, &scale)) {
    return fit;
  }
  var inverse00 = inverseDiagonalEquilibrated_${t}(&a, &scale, 0u);
  // b holds X'Wy of the centered design; the solve is in place and unscales the coefficients.
  solveEquilibrated_${t}(&a, &scale, &b);
  ${l?`// Keep the usual scaled-factor validation. Refine the scalar fit from the two
  // moment words wherever the reciprocals stay normal.
  if (moments[2].x >= 1.1754943508222875e-38 && moments[2].x <= 8.507059173023462e37) {
    let ratio = divideRegressionPair(moments[1], moments[2]);
    let schur = addRegressionPairs(moments[0], -multiplyRegressionPairs(ratio, moments[1]));
    if (schur.x >= 1.1754943508222875e-38) {
      let intercept = divideRegressionPair(addRegressionPairs(moments[3], -multiplyRegressionPairs(ratio, moments[4])), schur);
      let slope = divideRegressionPair(addRegressionPairs(moments[4], -multiplyRegressionPairs(moments[1], intercept)), moments[2]);
      let hat = divideRegressionPair(vec2f(1.0, 0.0), schur).x;
      if (isFiniteBits(intercept.x) && isFiniteBits(slope.x) && isFiniteBits(hat) && hat > 0.0) {
        b[0] = intercept.x;
        b[1] = slope.x;
        inverse00 = hat;
      }
    }
  }`:``}
  var finite = isFiniteBits(inverse00);
  for (var r = 0u; r < P; r++) {
    fit.beta[r] = b[r];
    finite = finite && isFiniteBits(fit.beta[r]);
  }
  fit.hat = inverse00;
  fit.ok = finite && fit.hat >= 0.0;
  ${a?`if (fit.ok) {
    // C C' = A^-1 B A^-1 with A = X'WX (centered design) and B = X'W^2 X. Column c of A^-1 comes
    // from the equilibrated factor: A^-1 e_c = s_c * (s o solve(e_c)). The original intercept is
    // gamma_0 - sum x_ic gamma_c, so its direction is t = (1, -x_i) and A^-1 t = s o solve(s o t);
    // variance_c = w' B w.
    for (var column = 0u; column < P; column++) {
      var w: array<f32, ${t}>;
      for (var r = 0u; r < P; r++) {
        w[r] = 0.0;
      }
      var columnScale = scale[column];
      if (column == 0u) {
        columnScale = 1.0;
        w[0] = scale[0];
        for (var r = 1u; r < P; r++) {
          w[r] = -scale[r] * predictors[originBase + r - 1u];
        }
      } else {
        w[column] = 1.0;
      }
      choleskySolve_${t}(&a, &w);
      for (var r = 0u; r < P; r++) {
        w[r] = scale[r] * w[r] * columnScale;
      }
      var quadratic = 0.0;
      for (var r = 0u; r < P; r++) {
        quadratic = quadratic + w[r] * w[r] * squared[r * P + r];
        for (var c = 0u; c < r; c++) {
          quadratic = quadratic + 2.0 * w[r] * w[c] * squared[r * P + c];
        }
      }
      fit.variance[column] = select(getNaN(), quadratic, quadratic >= 0.0 && isFiniteBits(quadratic));
    }
  }`:``}
  return fit;
}

// Weighted R^2 of the local fit over the neighborhood of row i: the residuals are those of local
// model i evaluated at every neighbor j (not each neighbor's own GWR residual).
fn getLocalR2(i: u32, bandwidth: f32, fit: LocalFit) -> f32 {
  let origin = getPosition(i);
  let originBase = predictorsOffset + i * PREDICTOR_COUNT;
  let weightedMean = fit.weightedResponse / fit.weightSum;
  var residualSum = 0.0;
  var totalSum = 0.0;
  ${M(`let weight = ${d};
    if (!(weight > 0.0)) {
      continue;
    }
    let rowBase = predictorsOffset + row * PREDICTOR_COUNT;
    var prediction = fit.beta[0];
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      prediction = prediction + fit.beta[column + 1u] * (predictors[rowBase + column] - predictors[originBase + column]);
    }
    let y = response[responseOffset + row];
    let runtimeZero = rowValid[rowValidOffset + i] - 1u;
    let anchoredResponse = getRoundedDifference(y, response[responseOffset + i], runtimeZero);
    let residual = anchoredResponse - prediction;
    residualSum = residualSum + weight * residual * residual;
    let deviation = anchoredResponse - weightedMean;
    totalSum = totalSum + weight * deviation * deviation;`,c)}
  return select(getNaN(), 1.0 - residualSum / totalSum, totalSum > 0.0);
}
${i?R(t,c):``}
`}function R(e,t){let n=e;return`
fn getLocalConditionNumber(i: u32, bandwidth: f32) -> f32 {
  var factor: array<f32, ${n*n}>;
  var designRow: array<f32, ${n}>;
  let origin = getPosition(i);
  ${M(`let weight = getWeight(getDistance(origin, getPosition(row)), bandwidth);
    if (!(weight > 0.0)) {
      continue;
    }
    let rowBase = predictorsOffset + row * PREDICTOR_COUNT;
    designRow[0] = weight;
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      designRow[column + 1u] = weight * predictors[rowBase + column];
    }
    updateDesignFactor_${n}(&factor, &designRow);`,t)}
  // Unit column norms: the squared norm of column c of R is the weighted sum of squares of column c.
  for (var c = 0u; c < P; c++) {
    var squaredNorm = 0.0;
    for (var r = 0u; r <= c; r++) {
      squaredNorm = squaredNorm + factor[r * P + c] * factor[r * P + c];
    }
    if (!(squaredNorm > 0.0) || !isFiniteBits(squaredNorm)) {
      return getNaN();
    }
    let scale = inverseSqrt(squaredNorm);
    for (var r = 0u; r <= c; r++) {
      factor[r * P + c] = factor[r * P + c] * scale;
    }
  }
  var vectors: array<f32, ${n*n}>;
  var singularValues: array<f32, ${n}>;
  // The sweeps are bounded; an unconverged result is still the best available estimate.
  getDesignSingularValues_${n}(&factor, &vectors, &singularValues);
  var largest = 0.0;
  var smallest = 3.0e38;
  for (var c = 0u; c < P; c++) {
    largest = max(largest, singularValues[c]);
    smallest = min(smallest, singularValues[c]);
  }
  return largest / max(smallest, 1.0e-30);
}
`}var z=4096,Ce=1e-10,we=32;function Te(){return`${I()}
${oe}
const GWR_QUANTILE_MINIMUM_DF: f32 = ${z}.0;
const GWR_QUANTILE_MINIMUM_TAIL: f32 = ${Ce};
fn gwrLargeSampleCriticalValue(tail: f32, degreesOfFreedom: f32) -> f32 {
  if (!(degreesOfFreedom >= GWR_QUANTILE_MINIMUM_DF) ||
      !(tail >= GWR_QUANTILE_MINIMUM_TAIL) || !(tail < 1.0)) {
    return gwrStudentCriticalValue(tail, degreesOfFreedom);
  }
  var lower = 0.0;
  var upper = 8.0;
  for (var iteration = 0u; iteration < ${we}u; iteration++) {
    let middle = 0.5 * (lower + upper);
    if (erfcValue(middle * 0.7071067811865476) < tail) {
      upper = middle;
    } else {
      lower = middle;
    }
  }
  let normal = 0.5 * (lower + upper);
  let squared = normal * normal;
  let inverse = 1.0 / min(degreesOfFreedom, GWR_T_MAXIMUM_DF);
  let first = normal * (squared + 1.0) / 4.0;
  let second = normal * (5.0 * squared * squared + 16.0 * squared + 3.0) / 96.0;
  let third = normal * (3.0 * squared * squared * squared + 19.0 * squared * squared + 17.0 * squared - 15.0) / 384.0;
  return normal + inverse * (first + inverse * (second + inverse * third));
}
`}var B=Object.freeze({...g,measure:`distance`}),V=`GPUGeographicallyWeightedRegression`,H=256,Ee=6,U=5,De=8,W=262144,Oe=1048576,G={SELECTED_INDEX:0,SELECTED_VALUE:1,KERNEL:2,MODE:3,SIGMA_SQUARED:4,CRITICAL_T:5,FOCUS_BASE:6},K=class{id;props;rowCount;coefficientCount;maximumBandwidthCount;maximumNeighborCount;indexGridSize;spatialContext;refinementPassCount;bandwidthSearch;maximumSearchIterations;gaussianCutoff;candidateWidth;candidateTableRowCount;focusRowCount;estimatedCommandNodeCount;constructor(e){e=l(e,[`id`,`positions`,`predictors`,`predictorCount`,`response`,`mask`,`parameters`,`maximumBandwidthCount`,`maximumNeighborCount`,`spatialContext`,`refinement`,`bandwidthSearch`,`maximumSearchIterations`,`gaussianCutoff`,`gaussianMode`,`indexGridSize`,`output`]);let t=l(e.output,[`coefficients`,`status`,`standardErrors`,`tValues`,`significant`,`localR2`,`fitted`,`residuals`,`hatDiagonal`,`localStatus`,`localConditionNumber`,`bandwidthScores`,`bandwidthSingularRowCounts`,`candidateTable`,`selectedBandwidth`,`searchState`,`summary`]);e={...e,spatialContext:e.spatialContext?a(e.spatialContext):void 0,indexGridSize:e.indexGridSize?[...e.indexGridSize]:e.indexGridSize,output:{...t,status:t.status?l(t.status,[`approximation`]):void 0}},this.id=e.id??`geographically-weighted-regression`,this.props=e;let n=this.id,{predictorCount:r}=e,i=ae(e.output);p(n,`predictorCount`,r,1,11),this.coefficientCount=r+1,this.spatialContext=_(n,e.spatialContext,B),this.spatialContext.metric===`great-circle`&&v(n,`spatialContext.sphereRadius`,te(this.spatialContext)),this.maximumBandwidthCount=e.maximumBandwidthCount??32,p(n,`maximumBandwidthCount`,this.maximumBandwidthCount,1,32),this.maximumNeighborCount=e.maximumNeighborCount??128,p(n,`maximumNeighborCount`,this.maximumNeighborCount,1,128);let o=e.refinement??!0;typeof o==`number`&&p(n,`refinement`,o,0,4);let s=e.bandwidthSearch??`ladder`;if(s!==`ladder`&&s!==`golden-section`)throw Error(`${n} bandwidthSearch must be 'ladder' or 'golden-section'`);this.bandwidthSearch=s;let c=s===`golden-section`;if(c){if(this.maximumBandwidthCount<2)throw Error(`${n} golden-section search needs maximumBandwidthCount >= 2`);if(this.maximumNeighborCount<2)throw Error(`${n} golden-section search needs maximumNeighborCount >= 2`)}this.maximumSearchIterations=c?e.maximumSearchIterations??30:0,c&&p(n,`maximumSearchIterations`,this.maximumSearchIterations,1,64);let{gaussianCutoff:u}=e;if(u!==void 0&&v(n,`gaussianCutoff`,u),e.gaussianMode!==void 0&&e.gaussianMode!==`exact`&&e.gaussianMode!==`truncated`)throw Error(`${n} gaussianMode must be exact or truncated`);if(e.gaussianMode===`exact`&&u!==void 0)throw Error(`${n} gaussianMode exact requires gaussianCutoff to be omitted`);if(this.refinementPassCount=this.maximumBandwidthCount<2||c?0:o===!0?2:o===!1?0:o,this.candidateWidth=c?2:this.maximumBandwidthCount,this.candidateTableRowCount=c?this.maximumSearchIterations+1:(1+this.refinementPassCount)*this.maximumBandwidthCount,m(e.positions,[`float32x2`],`${n} positions`),this.rowCount=e.positions.length,this.rowCount<1)throw Error(`${n} needs at least one row`);if(this.spatialContext.metric===`great-circle`){if(e.indexGridSize)throw Error(`${n} indexGridSize is planar-only; omit it for a great-circle context`);this.indexGridSize=null}else if(e.indexGridSize===!1)this.indexGridSize=null;else if(e.indexGridSize){let[t,r]=e.indexGridSize;if(!Number.isInteger(t)||!Number.isInteger(r)||t<1||r<1||t*r>=4294967295)throw Error(`${n} indexGridSize must be two positive integers with columns * rows < 2^32 - 1`);this.indexGridSize=[t,r]}else this.indexGridSize=fe(this.rowCount)??null;if(!this.indexGridSize&&this.rowCount>65536)throw Error(`${n} supports at most ${N} rows without a grid index`);p(n,`positions.length`,this.rowCount,1,this.indexGridSize?pe:N),e.gaussianMode===`exact`&&p(n,`positions.length for gaussianMode exact`,this.rowCount,1,D),this.gaussianCutoff=u??(e.gaussianMode===`truncated`||this.rowCount>1048576?8:null),this.focusRowCount=Math.min(this.rowCount,W);let d=Math.ceil(this.rowCount/this.focusRowCount),f=c?this.maximumSearchIterations:1+this.refinementPassCount;if(this.estimatedCommandNodeCount=2080+f*(5*d+3+this.candidateWidth*U*8)+8*d+32,h(n,this.estimatedCommandNodeCount),m(e.predictors,[`float32`],`${n} predictors`),e.predictors.length!==this.rowCount*r)throw Error(`${n} predictors length must equal rows * predictorCount`);if(m(e.response,[`float32`],`${n} response`),e.response.length!==this.rowCount)throw Error(`${n} response length must equal the row count`);if(e.mask&&(m(e.mask,[`uint32`],`${n} mask`),e.mask.length!==this.rowCount))throw Error(`${n} mask length must equal the row count`);m(e.parameters,[`float32`],`${n} parameters`);let g=me(this.maximumBandwidthCount);if(e.parameters.length<g)throw Error(`${n} parameters must hold ${g} float32 values`);let re=this.candidateTableRowCount*7,ie=[[`coefficients`,this.rowCount*this.coefficientCount],[`approximation`,1],[`standardErrors`,this.rowCount*this.coefficientCount],[`tValues`,this.rowCount*this.coefficientCount],[`significant`,this.rowCount*this.coefficientCount],[`localR2`,this.rowCount],[`fitted`,this.rowCount],[`residuals`,this.rowCount],[`hatDiagonal`,this.rowCount],[`localStatus`,this.rowCount],[`localConditionNumber`,this.rowCount],[`bandwidthScores`,this.maximumBandwidthCount],[`bandwidthSingularRowCounts`,this.maximumBandwidthCount],[`candidateTable`,re],[`selectedBandwidth`,2],[`searchState`,12],[`summary`,12]];if(i.searchState&&!c)throw Error(`${n} output.searchState needs bandwidthSearch 'golden-section'`);let y=new Set([`localStatus`,`significant`,`bandwidthSingularRowCounts`,`approximation`]);for(let[e,t]of ie){let r=i[e],a=e===`approximation`?`status.approximation`:e;if(!r){if(e===`coefficients`)throw Error(`${n} output.coefficients is required`)}else if(y.has(e)?m(r,[`uint32`],`${n} output.${a}`):m(r,[`float32`],`${n} output.${a}`),r.length<t)throw Error(`${n} output.${a} must hold at least ${t} values`)}ne(n,ie.map(([e])=>i[e]),[{writes:[i.selectedBandwidth,i.summary],reads:[i.candidateTable,i.searchState]},{writes:[i.candidateTable,i.searchState]},{writes:[i.bandwidthScores,i.bandwidthSingularRowCounts],reads:[i.candidateTable]},{writes:[i.localR2,i.fitted,i.residuals,i.hatDiagonal,i.localStatus,i.localConditionNumber]},{writes:[i.standardErrors,i.tValues,i.significant]}]),ee(n,ie.map(([e])=>i[e]),[e.positions,e.predictors,e.response,e.mask,e.parameters])}hasInference(){let{output:e}=this.props;return!!(e.standardErrors||e.tValues||e.significant)}hasTValues(){let{output:e}=this.props;return!!(e.tValues||e.significant)}getRowStateWordCount(){let{rowCount:e,coefficientCount:t}=this;return e+this.focusRowCount*Ee+(this.hasInference()?this.focusRowCount*t:0)+(this.hasTValues()?this.focusRowCount*t:0)+De}getCommandNodes(n){let{props:a,id:s,rowCount:c,coefficientCount:l,maximumBandwidthCount:p,maximumNeighborCount:m,indexGridSize:h,refinementPassCount:ee,maximumSearchIterations:g,candidateWidth:_,candidateTableRowCount:v,gaussianCutoff:ne,focusRowCount:y}=this,b=y<c,x=c>Oe,S=Math.ceil(c/y),oe=Math.ceil(y/H),C=this.bandwidthSearch===`golden-section`,{predictorCount:se,positions:w,predictors:E,response:D,parameters:O}=a,k=ae(a.output);f(s,n,[w,E,D,a.mask,O,...Object.values(k)]),ie(n.device,s,[w,E,D,a.mask,O,...Object.values(k)],[[`row-state`,this.getRowStateWordCount()*4],[`selection`,8],[`approximation`,4],[`focus indirect dispatch`,24],...x?[...ve(Math.ceil(c/H),_*U),...ve(Math.ceil(c/H),3)]:[],[`summary`,48],...C?[[`search-state`,48],[`search gate`,36]]:[],[`candidate-scratch`,y*_*8],[`tile-candidates`,Math.ceil(c/H)*_*U*4],[`tile-statistics`,Math.ceil(c/H)*3*4],[`ladders`,(1+(C?g:1+ee)*me(p))*4],[`candidate-table`,v*7*4],...C?[[`search-bounds-scratch`,c*8]]:[],...re(c,h)]);let ue=C?g:1+ee,A=Math.ceil(c/H),j=this.hasInference(),fe=this.hasTValues(),M=l,pe=me(p),N=(e,t,r)=>o(n,`${s}-${e}`,t,Math.max(r,1)),P=N(`row-state`,`uint32`,this.getRowStateWordCount()),_e=N(`candidate-scratch`,`float32`,y*_*2),F=N(`tile-candidates`,`float32`,A*_*U),I=x?ye(n,{id:s,tileCount:A,candidateWidth:_,source:F}):null,R=k.candidateTable??N(`candidate-table`,`float32`,v*7),z=N(`ladders`,`float32`,1+ue*pe),Ce=N(`tile-statistics`,`float32`,A*3),we=k.selectedBandwidth??N(`selected-bandwidth`,`float32`,2),B=C?k.searchState??N(`search-state`,`float32`,12):null,De=k.summary??N(`summary`,`float32`,12),W=h?N(`grid-positions`,`float32x2`,c):null,K=h&&W?de(n,{id:s,operation:V,positions:W,rowCount:c,gridSize:h}):null,Me=K?.cellOffsets??null,Ne=K?.sortedIds??null,q=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),J=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`}),Pe=c+y*Ee,Fe=Pe+(j?y*M:0),Ie=Fe+(fe?y*M:0),Le=this.spatialContext.metric===`great-circle`,Re=Le?te(this.spatialContext):null,Y=`const ROW_COUNT: u32 = ${c}u;
const FOCUS_ROWS: u32 = ${y}u;
const PREDICTOR_COUNT: u32 = ${se}u;
const P: u32 = ${M}u;
const LADDER: u32 = ${_}u;
const TABLE_ROWS: u32 = ${v}u;
const MAXIMUM_NEIGHBORS: u32 = ${m}u;
const TILE_ROWS: u32 = ${H}u;
const TILE_COUNT: u32 = ${A}u;
const LOCAL_STRIDE: u32 = ${Ee}u;
const TILE_CANDIDATE_STRIDE: u32 = ${U}u;
const TABLE_STRIDE: u32 = 7u;
// Layout of the rowValid binding: validity flags, local results, standard errors, t values, tail.
const LOCALS_BASE: u32 = ${c}u;
const STANDARD_ERROR_BASE: u32 = ${Pe}u;
const T_VALUE_BASE: u32 = ${Fe}u;
const TAIL_BASE: u32 = ${Ie}u;
const TAIL_FOCUS_BASE: u32 = ${G.FOCUS_BASE}u;
const TAIL_SELECTED_INDEX: u32 = ${G.SELECTED_INDEX}u;
const TAIL_SELECTED_VALUE: u32 = ${G.SELECTED_VALUE}u;
const TAIL_KERNEL: u32 = ${G.KERNEL}u;
const TAIL_MODE: u32 = ${G.MODE}u;
const TAIL_SIGMA_SQUARED: u32 = ${G.SIGMA_SQUARED}u;
const TAIL_CRITICAL_T: u32 = ${G.CRITICAL_T}u;
const HEADER: u32 = 4u;
const PARAMETER_LENGTH: u32 = ${pe}u;
const SENTINEL: f32 = 3.0e38;
const ADAPTIVE_FACTOR: f32 = ${ce};
const MINIMUM_VARIANCE: f32 = ${he};
const LN_TWO_PI: f32 = 1.8378770664093453;
${Ae}`,ze=h?[q(`cellOffsets`,Me,`u32`),q(`sortedIds`,Ne,`u32`)]:[],Be=a.mask,Ve=h?`if (index >= getFocalCount()) {
    return;
  }
  let focal = getFocalRow(index);`:`let focal = index;`,X=`rowValid[rowValidOffset + TAIL_BASE + TAIL_FOCUS_BASE]`,He=b?`let focal = ${X} + index;
  if (focal >= ROW_COUNT) { return; }`:Ve,Ue=`${Y}
fn getParameter(slot: u32) -> f32 {
  let passCursor = u32(params[paramsOffset]);
  return params[paramsOffset + 1u + passCursor * PARAMETER_LENGTH + slot];
}
fn getIsBisquare() -> bool {
  return getParameter(0u) > 0.5;
}
fn getIsAdaptive() -> bool {
  return getParameter(1u) > 0.5;
}
fn getCandidateCount() -> u32 {
  return min(u32(max(getParameter(2u), 0.0)), LADDER);
}`,We=`${Ue}
${Se({coefficientCount:M,indexGridSize:h,hasConditionNumber:!1,hasVariance:!1,preciseScalarFit:x,sphereRadius:Re,gaussianCutoff:ne})}
// Largest requested k among valid adaptive candidates, clamped to [1, MAXIMUM_NEIGHBORS].
fn getMaximumK(candidateCount: u32) -> u32 {
  var maximumK = 1u;
  for (var candidate = 0u; candidate < candidateCount; candidate++) {
    let k = getParameter(HEADER + candidate);
    if (k >= 1.0 && k <= f32(MAXIMUM_NEIGHBORS)) {
      maximumK = max(maximumK, u32(floor(k + 0.5)));
    }
  }
  return min(maximumK, MAXIMUM_NEIGHBORS);
}`,Ge=`${Y}
fn getIsBisquare() -> bool {
  return bitcast<f32>(rowValid[rowValidOffset + TAIL_BASE + TAIL_KERNEL]) > 0.5;
}
fn getIsAdaptive() -> bool {
  return bitcast<f32>(rowValid[rowValidOffset + TAIL_BASE + TAIL_MODE]) > 0.5;
}
${Se({coefficientCount:M,indexGridSize:h,hasConditionNumber:!!k.localConditionNumber,hasVariance:j,preciseScalarFit:x,sphereRadius:Re,gaussianCutoff:ne})}`,Z=[];Z.push(d(n,{id:`${s}-validate`,operation:V,variant:`validate`,bindings:[q(`positions`,w,`f32`),q(`predictors`,E,`f32`),q(`response`,D,`f32`),...Be?[q(`rowMask`,Be,`u32`)]:[],J(`rowValid`,P,`u32`)],invocationCount:c,declarations:Y,body:`var isValid = true;
  ${Be?`isValid = rowMask[rowMaskOffset + index] != 0u;`:``}
  if (!isFiniteBits(positions[positionsOffset + 2u * index]) ||
    !isFiniteBits(positions[positionsOffset + 2u * index + 1u]) ||
    !isFiniteBits(response[responseOffset + index])) {
    isValid = false;
  }
  ${Le?`if (!(abs(positions[positionsOffset + 2u * index + 1u]) <= 90.0)) {
    isValid = false;
  }`:``}
  for (var column = 0u; column < PREDICTOR_COUNT; column++) {
    if (!isFiniteBits(predictors[predictorsOffset + index * PREDICTOR_COUNT + column])) {
      isValid = false;
    }
  }
  rowValid[rowValidOffset + index] = select(0u, 1u, isValid);`})),K&&W&&Z.push(d(n,{id:`${s}-grid-positions`,operation:V,variant:`grid-positions`,bindings:[q(`positions`,w,`f32`),q(`rowValid`,P,`u32`),J(`gridPositions`,W,`f32`)],invocationCount:c,declarations:Y,body:`let included = rowValid[rowValidOffset + index] != 0u;
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  gridPositions[gridPositionsOffset + index * 2u] =
    select(invalid, positions[positionsOffset + index * 2u], included);
  gridPositions[gridPositionsOffset + index * 2u + 1u] =
    select(invalid, positions[positionsOffset + index * 2u + 1u], included);`}),...K.nodes),Z.push(d(n,{id:`${s}-ladder-init`,operation:V,variant:`ladder-init`,bindings:[q(`params`,O,`f32`),J(`ladders`,z,`f32`)],invocationCount:1,declarations:Y,body:`ladders[laddersOffset] = 0.0;
  for (var slot = 0u; slot < PARAMETER_LENGTH; slot++) {
    ladders[laddersOffset + 1u + slot] = params[paramsOffset + slot];
  }`}));let Ke=[q(`positions`,w,`f32`),q(`predictors`,E,`f32`),q(`response`,D,`f32`),q(`rowValid`,P,`u32`),q(`params`,z,`f32`),...ze],Q=C&&B?ge(n,{id:s,operation:V,rowCount:c,tileRows:H,tileCount:A,candidateWidth:_,maximumIterations:g,tableRowCount:v,common:x?Y.replace(`const TILE_COUNT: u32 = ${A}u;`,`const TILE_COUNT: u32 = 1u;`):Y,candidateDeclarations:We,focalRowWGSL:Ve,dispatchShapes:[[y],[oe*_],[_]],hasGrid:!!h,candidateBindings:Ke,rowValid:P,ladders:z,parameters:O,candidateScratch:b?N(`search-bounds-scratch`,`float32`,c*2):_e,tileCandidates:F,candidateTable:R,searchState:B}):null;Q&&(x?Z.push(...Q.setupNodes.slice(0,2),...xe(n,{id:s,tileCount:A,tileCandidates:F}),...Q.setupNodes.slice(2)):Z.push(...Q.setupNodes));let qe=(e,t)=>d(n,{id:`${s}-${e}`,operation:V,variant:t?`focus-reset`:`focus-advance`,bindings:[J(`rowValid`,P,`u32`)],invocationCount:1,declarations:Y,body:`rowValid[rowValidOffset + TAIL_BASE + TAIL_FOCUS_BASE] = ${t?`0u`:`${X} + FOCUS_ROWS`};`}),$=b&&Q?o(n,`${s}-focus-dispatch`,`uint32`,6,i.STORAGE|i.INDIRECT):null,Je=e=>({condition:{id:`${s}-focus-gate-${e}`,source:`gpu`,mode:`indirect`,buffer:$.buffer,byteOffset:$.byteOffset+e*12},extraResources:[{buffer:$,usage:`indirect`}]});for(let t=0;t<ue;t++){let i=t===0?``:C?`-search-${t}`:`-refine-${t}`,a=Q&&t>0?Q.gate:null;Q&&t>0?Z.push(Q.createIterationNode(t)):t>0&&Z.push(d(n,{id:`${s}-refine-${t}-ladder`,operation:V,variant:`refine-ladder`,bindings:[J(`ladders`,z,`f32`),q(`table`,R,`f32`)],invocationCount:1,declarations:`${Y}
${je}`,body:`refineLadder();`})),b&&Z.push(qe(`${i}-focus-reset`,!0));for(let e=0;e<S;e++){let t=b?`-batch-${e}`:``,o=Math.min(y,c-e*y),l=Math.ceil(o/H);a&&$&&Z.push(d(n,{id:`${s}${i}${t}-focus-dispatch`,operation:V,variant:`focus-dispatch`,invocationCount:1,bindings:[q(`rowValid`,P,`u32`),q(`searchDispatch`,Q.gate.view,`u32`),J(`focusDispatch`,$,`u32`)],declarations:Y,body:`let firstRow = ${X};
  let rows = min(FOCUS_ROWS, ROW_COUNT - min(firstRow, ROW_COUNT));
  let enabled = searchDispatch[searchDispatchOffset] > 0u;
  focusDispatch[focusDispatchOffset] = select(0u, (rows + 255u) / 256u, enabled);
  focusDispatch[focusDispatchOffset + 1u] = 1u;
  focusDispatch[focusDispatchOffset + 2u] = 1u;
  let tileInvocations = ((rows + TILE_ROWS - 1u) / TILE_ROWS) * LADDER;
  focusDispatch[focusDispatchOffset + 3u] = select(0u, (tileInvocations + 255u) / 256u, enabled);
  focusDispatch[focusDispatchOffset + 4u] = 1u;
  focusDispatch[focusDispatchOffset + 5u] = 1u;`})),Z.push((b?L:d)(n,{id:`${s}${i}${t}-candidates`,operation:V,variant:`candidates`,...a&&$?Je(0):a?.getGate(0),bindings:[...Ke,J(`candidateScratch`,_e,`f32`)],invocationCount:o,workgroupSize:b?256:void 0,declarations:We,body:`${He}
  let candidateCount = getCandidateCount();
  if (candidateCount == 0u || rowValid[rowValidOffset + focal] == 0u) {
    // Excluded rows are skipped by the tile sums, so their scratch is never read.
    return;
  }
  var neighbors: array<f32, MAXIMUM_NEIGHBORS>;
  let isAdaptive = getIsAdaptive();
  if (isAdaptive) {
    selectNeighborDistances(focal, getMaximumK(candidateCount), &neighbors);
  }
  for (var candidate = 0u; candidate < candidateCount; candidate++) {
    // Marker in the hat slot: -1 singular local system, -2 invalid bandwidth for this row.
    let slot = candidateScratchOffset + (candidate * FOCUS_ROWS + ${b?`index`:`focal`}) * 2u;
    candidateScratch[slot] = 0.0;
    candidateScratch[slot + 1u] = -1.0;
    let bandwidth = getBandwidthForValue(getParameter(HEADER + candidate), isAdaptive, &neighbors);
    if (bandwidth <= 0.0) {
      candidateScratch[slot + 1u] = -2.0;
      continue;
    }
    let fit = fitLocation(focal, bandwidth);
    if (!fit.ok) {
      continue;
    }
    let residual = -fit.beta[0];
    candidateScratch[slot] = residual * residual;
    candidateScratch[slot + 1u] = fit.hat;
  }`})),Z.push((b?L:d)(n,{id:`${s}${i}${t}-tile-candidates`,operation:V,variant:`tile-candidates`,...a&&$?Je(1):a?.getGate(1),bindings:[q(`candidateScratch`,_e,`f32`),q(`rowValid`,P,`u32`),J(`tileCandidates`,F,`f32`)],invocationCount:l*_,workgroupSize:b?256:void 0,declarations:x?`${Y}\n${r}`:Y,body:`let tile = index / LADDER + ${b?`${X} / TILE_ROWS`:`0u`};
  if (tile >= TILE_COUNT) { return; }
  let candidate = index % LADDER;
  let firstRow = tile * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var residualSum = 0.0;
  var traceSum = 0.0;
  ${x?`var rssPair = vec2f(0.0); var tracePair = vec2f(0.0);`:``}
  var singular = 0.0;
  var invalid = 0.0;
  var included = 0.0;
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + row] == 0u) {
      continue;
    }
    included = included + 1.0;
    let slot = candidateScratchOffset + (candidate * FOCUS_ROWS + row - ${b?X:`0u`}) * 2u;
    let hat = candidateScratch[slot + 1u];
    if (hat < -1.5) {
      invalid = invalid + 1.0;
    } else if (hat < 0.0) {
      singular = singular + 1.0;
    } else {
      ${x?`rssPair = addCompensatedValue(rssPair, candidateScratch[slot]);
      tracePair = addCompensatedValue(tracePair, hat);`:`residualSum = residualSum + candidateScratch[slot];
      traceSum = traceSum + hat;`}
    }
  }

  ${x?`residualSum = getCompensated(rssPair);
  traceSum = getCompensated(tracePair);`:``}
  let base = tileCandidatesOffset + (tile * LADDER + candidate) * TILE_CANDIDATE_STRIDE;
  tileCandidates[base] = residualSum;
  tileCandidates[base + 1u] = traceSum;
  tileCandidates[base + 2u] = singular;
  tileCandidates[base + 3u] = invalid;
  tileCandidates[base + 4u] = included;`})),b&&Z.push(qe(`${i}${t}-focus-advance`,!1))}I&&Z.push(...I.createNodes(i)),Z.push(d(n,{id:`${s}${i}-select`,operation:V,variant:`select`,...a?.getGate(2),bindings:[q(`tileCandidates`,I?.totals??F,`f32`),q(`params`,z,`f32`),J(`table`,R,`f32`)],invocationCount:_,declarations:Ue,body:`let candidate = index;
  let passCursor = u32(params[paramsOffset]);
  let nan = getNaN();
  ${C?`// One table row per evaluation, in order: pass 0 fills rows 0 and 1, pass p the row p + 1.
  // Rows of unused candidates keep the NaN fill of the search initialization.
  if (candidate >= getCandidateCount()) {
    return;
  }
  let base = tableOffset + select(passCursor + 1u, candidate, passCursor == 0u) * TABLE_STRIDE;`:`let base = tableOffset + (passCursor * LADDER + candidate) * TABLE_STRIDE;
  if (candidate >= getCandidateCount()) {
    for (var field = 0u; field < TABLE_STRIDE; field++) {
      table[base + field] = nan;
    }
    return;
  }`}
  ${I?`let reductionBase = tileCandidatesOffset + candidate * ${U*64}u;
  let residualSum = tileCandidates[reductionBase];
  let traceSum = tileCandidates[reductionBase + 64u];
  let singular = tileCandidates[reductionBase + 128u];
  let invalid = tileCandidates[reductionBase + 192u];
  let included = tileCandidates[reductionBase + 256u];`:`  var residualSum = 0.0;
  var traceSum = 0.0;
  var singular = 0.0;
  var invalid = 0.0;
  var included = 0.0;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    let tileBase = tileCandidatesOffset + (tile * LADDER + candidate) * TILE_CANDIDATE_STRIDE;
    residualSum = residualSum + tileCandidates[tileBase];
    traceSum = traceSum + tileCandidates[tileBase + 1u];
    singular = singular + tileCandidates[tileBase + 2u];
    invalid = invalid + tileCandidates[tileBase + 3u];
    included = included + tileCandidates[tileBase + 4u];
  }
`}
  // AICc over the non-singular rows; a row with an invalid bandwidth voids the candidate.
  let count = included - singular - invalid;
  let denominator = count - 2.0 - traceSum;
  var score = nan;
  if (invalid == 0.0 && count > 0.0 && denominator > 0.0) {
    let variance = max(residualSum / count, MINIMUM_VARIANCE);
    let candidateScore = ${e(`count`,`traceSum`,`denominator`,`log(variance)`,`LN_TWO_PI`)};
    if (isFiniteBits(candidateScore)) {
      score = candidateScore;
    }
  }
  table[base] = getParameter(HEADER + candidate);
  table[base + 1u] = score;
  table[base + 2u] = singular;
  table[base + 3u] = residualSum;
  table[base + 4u] = traceSum;
  table[base + 5u] = count;
  table[base + 6u] = included;`}))}Q&&Z.push(Q.createIterationNode(ue)),Z.push(d(n,{id:`${s}-choose`,operation:V,variant:`choose`,bindings:[q(`params`,O,`f32`),q(`table`,R,`f32`),J(`rowValid`,P,`u32`),J(`selection`,we,`f32`),J(`summary`,De,`f32`),...B?[q(`state`,B,`f32`)]:[]],invocationCount:1,declarations:`${Y}
${Te()}
${B?ke:``}
const DEFAULT_SIGNIFICANCE_LEVEL: f32 = ${le};`,body:`let nan = getNaN();
  // Fewest singular rows first, then the smallest AICc; ties go to the lowest index.
  var hasBest = false;
  var bestIndex = 0u;
  var bestSingular = 0.0;
  var bestScore = 0.0;
  for (var candidate = 0u; candidate < TABLE_ROWS; candidate++) {
    let base = tableOffset + candidate * TABLE_STRIDE;
    let score = table[base + 1u];
    if (!isFiniteBits(score)) {
      continue;
    }
    let singular = table[base + 2u];
    if (!hasBest || singular < bestSingular || (singular == bestSingular && score < bestScore)) {
      hasBest = true;
      bestIndex = candidate;
      bestSingular = singular;
      bestScore = score;
    }
  }
  ${B?`// Golden section returns the winner of its last comparison (mgwr), when it is valid.
  let optimumRow = state[stateOffset + STATE_OPTIMUM_ROW];
  if (optimumRow >= 0.0) {
    let optimumBase = tableOffset + u32(optimumRow) * TABLE_STRIDE;
    let optimumScore = table[optimumBase + 1u];
    if (isFiniteBits(optimumScore)) {
      hasBest = true;
      bestIndex = u32(optimumRow);
      bestSingular = table[optimumBase + 2u];
      bestScore = optimumScore;
    }
  }`:``}
  let base = tableOffset + bestIndex * TABLE_STRIDE;
  let selectedValue = table[base];
  let residualSum = select(nan, table[base + 3u], hasBest);
  let traceSum = select(nan, table[base + 4u], hasBest);
  let count = table[base + 5u];
  let included = table[tableOffset + 6u];
  let sigmaSquared = select(nan, residualSum / (count - traceSum), hasBest);
  let requestedLevel = params[paramsOffset + 3u];
  let level = select(DEFAULT_SIGNIFICANCE_LEVEL, requestedLevel, requestedLevel > 0.0 && requestedLevel < 1.0);
  let adjustedAlpha = select(nan, level * f32(P) / traceSum, hasBest && traceSum > 0.0);
  let criticalT = select(nan, gwrLargeSampleCriticalValue(adjustedAlpha, count - 1.0), hasBest && traceSum > 0.0);
  let logLikelihood = select(
    nan,
    ${t},
    hasBest
  );
  rowValid[rowValidOffset + TAIL_BASE + TAIL_FOCUS_BASE] = 0u;
  selection[selectionOffset] = f32(bestIndex);
  selection[selectionOffset + 1u] = selectedValue;
  rowValid[rowValidOffset + TAIL_BASE + TAIL_SELECTED_INDEX] = bestIndex;
  rowValid[rowValidOffset + TAIL_BASE + TAIL_SELECTED_VALUE] = bitcast<u32>(selectedValue);
  rowValid[rowValidOffset + TAIL_BASE + TAIL_KERNEL] = bitcast<u32>(params[paramsOffset]);
  rowValid[rowValidOffset + TAIL_BASE + TAIL_MODE] = bitcast<u32>(params[paramsOffset + 1u]);
  rowValid[rowValidOffset + TAIL_BASE + TAIL_SIGMA_SQUARED] = bitcast<u32>(sigmaSquared);
  rowValid[rowValidOffset + TAIL_BASE + TAIL_CRITICAL_T] = bitcast<u32>(criticalT);
  summary[summaryOffset] = residualSum;
  summary[summaryOffset + 1u] = traceSum;
  summary[summaryOffset + 2u] = select(nan, bestScore, hasBest);
  summary[summaryOffset + 3u] = nan;
  summary[summaryOffset + 4u] = select(included, count, hasBest);
  summary[summaryOffset + 5u] = select(0.0, 1.0, hasBest);
  summary[summaryOffset + 6u] = select(nan, bestSingular, hasBest);
  summary[summaryOffset + 7u] = sigmaSquared;
  summary[summaryOffset + 8u] = adjustedAlpha;
  summary[summaryOffset + 9u] = criticalT;
  summary[summaryOffset + 10u] = logLikelihood;
  summary[summaryOffset + 11u] = included;`}));let Ye=()=>{if(x?Z.push(...be(n,{id:s,tileCount:A,statistics:Ce,summary:De})):Z.push(d(n,{id:`${s}-summarize`,operation:V,variant:`summarize`,bindings:[q(`tileStatistics`,Ce,`f32`),J(`summary`,De,`f32`)],invocationCount:1,declarations:Y,body:`var count = 0.0;
  var mean = 0.0;
  var m2 = 0.0;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    let tileCountValue = tileStatistics[tileStatisticsOffset + 3u * tile];
    if (tileCountValue == 0.0) {
      continue;
    }
    let tileMean = tileStatistics[tileStatisticsOffset + 3u * tile + 1u];
    let delta = tileMean - mean;
    let total = count + tileCountValue;
    mean = mean + delta * tileCountValue / total;
    m2 = m2 + tileStatistics[tileStatisticsOffset + 3u * tile + 2u] + delta * delta * count * tileCountValue / total;
    count = total;
  }
  let hasValid = summary[summaryOffset + 5u] > 0.5;
  summary[summaryOffset + 3u] = select(getNaN(), 1.0 - summary[summaryOffset] / m2, hasValid && m2 > 0.0);`})),k.bandwidthScores||k.bandwidthSingularRowCounts){let e=[q(`table`,R,`f32`)];k.bandwidthScores&&e.push(J(`scores`,k.bandwidthScores,`f32`)),k.bandwidthSingularRowCounts&&e.push(J(`singularRowCounts`,k.bandwidthSingularRowCounts,`u32`)),Z.push(d(n,{id:`${s}-publish-candidates`,operation:V,variant:`publish-candidates`,bindings:e,invocationCount:p,declarations:Y,body:`${C?`// The golden-section table can hold fewer rows than the ladder capacity.
  let isRow = index < TABLE_ROWS;
  let base = tableOffset + min(index, TABLE_ROWS - 1u) * TABLE_STRIDE;`:`let base = tableOffset + index * TABLE_STRIDE;`}
  ${k.bandwidthScores?`scores[scoresOffset + index] = ${C?`select(getNaN(), table[base + 1u], isRow)`:`table[base + 1u]`};`:``}
  ${k.bandwidthSingularRowCounts?`let singular = table[base + 2u];\n  singularRowCounts[singularRowCountsOffset + index] = select(0u, u32(singular), ${C?`isRow && `:``}singular >= 0.0 && singular < 4.0e9);`:``}`}))}};for(let e=0;e<S;e++){let t=b?`-batch-${e}`:``,r=Math.min(y,c-e*y);Z.push((b?L:d)(n,{id:`${s}${t}-fit`,operation:V,variant:`fit`,bindings:[q(`positions`,w,`f32`),q(`predictors`,E,`f32`),q(`response`,D,`f32`),J(`rowValid`,P,`u32`),...ze,J(`coefficients`,k.coefficients,`f32`)],invocationCount:r,workgroupSize:b?256:void 0,declarations:Ge,body:`${He}
  let localRow = ${b?`index`:`focal`};
  let nan = getNaN();
  let coefficientBase = coefficientsOffset + focal * P;
  let localBase = rowValidOffset + LOCALS_BASE + localRow * LOCAL_STRIDE;
  var status = ${T.SINGULAR}u;
  var localR2 = nan;
  var conditionNumber = nan;
  var fittedValue = nan;
  var residual = nan;
  var hat = nan;
  for (var column = 0u; column < P; column++) {
    coefficients[coefficientBase + column] = nan;
    ${j?`rowValid[rowValidOffset + STANDARD_ERROR_BASE + localRow * P + column] = bitcast<u32>(nan);`:``}
    ${fe?`rowValid[rowValidOffset + T_VALUE_BASE + localRow * P + column] = bitcast<u32>(nan);`:``}
  }
  if (rowValid[rowValidOffset + focal] == 0u) {
    status = ${T.EXCLUDED}u;
  } else {
    let selectedValue = bitcast<f32>(rowValid[rowValidOffset + TAIL_BASE + TAIL_SELECTED_VALUE]);
    var neighbors: array<f32, MAXIMUM_NEIGHBORS>;
    let isAdaptive = getIsAdaptive();
    if (isAdaptive) {
      let maximumK = clamp(u32(max(floor(selectedValue + 0.5), 1.0)), 1u, MAXIMUM_NEIGHBORS);
      selectNeighborDistances(focal, maximumK, &neighbors);
    }
    let bandwidth = getBandwidthForValue(selectedValue, isAdaptive, &neighbors);
    if (bandwidth > 0.0) {
      let fit = fitLocation(focal, bandwidth);
      if (fit.ok) {
        status = ${T.OK}u;
        var intercept = vec2f(response[responseOffset + focal], fit.beta[0]);
        for (var column = 1u; column < P; column++) {
          let slope = fit.beta[column];
          coefficients[coefficientBase + column] = slope;
          intercept = subtractLocalRegressionInterceptProduct(intercept, slope, predictors[predictorsOffset + focal * PREDICTOR_COUNT + column - 1u]);
        }
        coefficients[coefficientBase] = intercept.x + intercept.y;
        fittedValue = response[responseOffset + focal] + fit.beta[0];
        residual = -fit.beta[0];
        hat = fit.hat;
        localR2 = getLocalR2(focal, bandwidth, fit);
        ${k.localConditionNumber?`conditionNumber = getLocalConditionNumber(focal, bandwidth);`:``}
        ${j?`let sigmaSquared = bitcast<f32>(rowValid[rowValidOffset + TAIL_BASE + TAIL_SIGMA_SQUARED]);
        for (var column = 0u; column < P; column++) {
          var standardError = nan;
          let variance = fit.variance[column] * sigmaSquared;
          if (isFiniteBits(variance) && variance >= 0.0) {
            standardError = sqrt(variance);
          }
          rowValid[rowValidOffset + STANDARD_ERROR_BASE + localRow * P + column] = bitcast<u32>(standardError);
          ${fe?`let coefficient = coefficients[coefficientBase + column];
          let tValue = select(nan, coefficient / standardError, isFiniteBits(standardError) && standardError > 0.0 && isFiniteBits(coefficient));
          rowValid[rowValidOffset + T_VALUE_BASE + localRow * P + column] = bitcast<u32>(tValue);`:``}
        }`:``}
      }
    }
  }
  rowValid[localBase] = bitcast<u32>(localR2);
  rowValid[localBase + 1u] = bitcast<u32>(fittedValue);
  rowValid[localBase + 2u] = bitcast<u32>(residual);
  rowValid[localBase + 3u] = bitcast<u32>(hat);
  rowValid[localBase + 4u] = status;
  rowValid[localBase + 5u] = bitcast<u32>(conditionNumber);`})),h&&!b&&Z.push((b?L:d)(n,{id:`${s}${t}-fit-excluded`,operation:V,variant:`fit-excluded`,bindings:[J(`rowValid`,P,`u32`),J(`coefficients`,k.coefficients,`f32`)],invocationCount:r,workgroupSize:b?256:void 0,declarations:Y,body:`if (rowValid[rowValidOffset + index] != 0u) {
    return;
  }
  let nan = getNaN();
  for (var column = 0u; column < P; column++) {
    coefficients[coefficientsOffset + index * P + column] = nan;
    ${j?`rowValid[rowValidOffset + STANDARD_ERROR_BASE + index * P + column] = bitcast<u32>(nan);`:``}
    ${fe?`rowValid[rowValidOffset + T_VALUE_BASE + index * P + column] = bitcast<u32>(nan);`:``}
  }
  let localBase = rowValidOffset + LOCALS_BASE + index * LOCAL_STRIDE;
  for (var word = 0u; word < LOCAL_STRIDE; word++) {
    rowValid[localBase + word] = bitcast<u32>(nan);
  }
  rowValid[localBase + 4u] = ${T.EXCLUDED}u;`})),Z.push((b?L:d)(n,{id:`${s}${t}-tile-statistics`,operation:V,variant:`tile-statistics`,bindings:[q(`response`,D,`f32`),q(`rowValid`,P,`u32`),J(`tileStatistics`,Ce,`f32`)],invocationCount:Math.ceil(r/H),workgroupSize:b?256:void 0,declarations:`${Y}\n${u}`,body:`let focusBase = ${b?X:`0u`};
  let firstRow = focusBase + index * TILE_ROWS;
  if (firstRow >= ROW_COUNT) { return; }
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var count = 0.0;
  var sum = 0.0;
  var anchor = 0.0;
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + LOCALS_BASE + (row - focusBase) * LOCAL_STRIDE + 4u] == ${T.OK}u) {
      if (count == 0.0) { anchor = response[responseOffset + row]; }
      count = count + 1.0;
      sum = sum + getRoundedDifference(response[responseOffset + row], anchor, rowValid[rowValidOffset + row] - 1u);
    }
  }
  let mean = sum / max(count, 1.0);
  var m2 = 0.0;
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + LOCALS_BASE + (row - focusBase) * LOCAL_STRIDE + 4u] == ${T.OK}u) {
      let deviation = getRoundedDifference(response[responseOffset + row], anchor, rowValid[rowValidOffset + row] - 1u) - mean;
      m2 = m2 + deviation * deviation;
    }
  }
  tileStatistics[tileStatisticsOffset + 3u * (firstRow / TILE_ROWS)] = count;
  tileStatistics[tileStatisticsOffset + 3u * (firstRow / TILE_ROWS) + 1u] = anchor + mean;
  tileStatistics[tileStatisticsOffset + 3u * (firstRow / TILE_ROWS) + 2u] = m2;`})),b||Ye();let i=[[`localR2`,k.localR2,`f32`,0],[`fitted`,k.fitted,`f32`,1],[`residuals`,k.residuals,`f32`,2],[`hatDiagonal`,k.hatDiagonal,`f32`,3],[`localStatus`,k.localStatus,`u32`,4],[`localConditionNumber`,k.localConditionNumber,`f32`,5]].filter(([,e])=>e);if(i.length>0&&Z.push((b?L:d)(n,{id:`${s}${t}-publish`,operation:V,variant:`publish`,bindings:[q(`rowValid`,P,`u32`),...i.map(([e,t,n])=>J(e,t,n))],invocationCount:r,workgroupSize:b?256:void 0,declarations:Y,body:`${b?`if (${X} + index >= ROW_COUNT) { return; }\n`:``}`+i.map(([e,,t,n])=>t===`f32`?`${e}[${e}Offset + ${b?`(${X} + index)`:`index`}] = bitcast<f32>(rowValid[rowValidOffset + LOCALS_BASE + index * LOCAL_STRIDE + ${n}u]);`:`${e}[${e}Offset + ${b?`(${X} + index)`:`index`}] = rowValid[rowValidOffset + LOCALS_BASE + index * LOCAL_STRIDE + ${n}u];`).join(`
  `)})),j){let e=[q(`rowValid`,P,`u32`)],i=[];k.standardErrors&&(e.push(J(`standardErrors`,k.standardErrors,`f32`)),i.push(`standardErrors[standardErrorsOffset + globalIndex] = bitcast<f32>(rowValid[rowValidOffset + STANDARD_ERROR_BASE + index]);`)),k.tValues&&(e.push(J(`tValues`,k.tValues,`f32`)),i.push(`tValues[tValuesOffset + globalIndex] = bitcast<f32>(rowValid[rowValidOffset + T_VALUE_BASE + index]);`)),k.significant&&(e.push(J(`significant`,k.significant,`u32`)),i.push(`let tValue = bitcast<f32>(rowValid[rowValidOffset + T_VALUE_BASE + index]);
  let criticalT = bitcast<f32>(rowValid[rowValidOffset + TAIL_BASE + TAIL_CRITICAL_T]);
  // NaN t values and a NaN critical value are never significant.
  significant[significantOffset + globalIndex] =
    select(0u, 1u, isFiniteBits(tValue) && isFiniteBits(criticalT) && abs(tValue) > criticalT);`)),Z.push((b?L:d)(n,{id:`${s}${t}-publish-inference`,operation:V,variant:`publish-inference`,bindings:e,invocationCount:r*M,workgroupSize:b?256:void 0,declarations:Y,body:`let globalIndex = ${b?`${X} * P + index`:`index`};\n  if (globalIndex >= ROW_COUNT * P) { return; }\n  `+i.join(`
  `)}))}b&&Z.push(qe(`${t}-fit-focus-advance`,!1))}return b&&Ye(),k.approximation&&Z.push(d(n,{id:`${s}-approximation`,operation:V,variant:`approximation`,invocationCount:1,bindings:[q(`params`,O,`f32`),J(`approximation`,k.approximation,`u32`)],body:`approximation[approximationOffset] = ${ne===null?`0u`:`select(1u, 0u, params[paramsOffset] > 0.5)`};`})),Z}},ke=Object.entries(E).map(([e,t])=>`const STATE_${e}: u32 = ${t}u;`).join(`
`),Ae=`
${se}

${w}
`,je=`
fn refineLadder() {
  let nan = getNaN();
  // Advance the GPU pass cursor: this node writes the ladder of pass passCursor.
  let passCursor = u32(ladders[laddersOffset]) + 1u;
  ladders[laddersOffset] = f32(passCursor);
  let callerBase = laddersOffset + 1u;
  let isAdaptive = ladders[callerBase + 1u] > 0.5;
  var hasBest = false;
  var bestValue = 0.0;
  var bestSingular = 0.0;
  var bestScore = 0.0;
  for (var candidate = 0u; candidate < passCursor * LADDER; candidate++) {
    let base = tableOffset + candidate * TABLE_STRIDE;
    let score = table[base + 1u];
    if (!isFiniteBits(score)) {
      continue;
    }
    let singular = table[base + 2u];
    if (!hasBest || singular < bestSingular || (singular == bestSingular && score < bestScore)) {
      hasBest = true;
      bestValue = table[base];
      bestSingular = singular;
      bestScore = score;
    }
  }
  // Adaptive ladders hold integer k, so values compare after rounding.
  if (isAdaptive) {
    bestValue = floor(bestValue + 0.5);
  }
  var lower = -SENTINEL;
  var upper = SENTINEL;
  for (var candidate = 0u; candidate < passCursor * LADDER; candidate++) {
    var value = table[tableOffset + candidate * TABLE_STRIDE];
    if (!isFiniteBits(value)) {
      continue;
    }
    if (isAdaptive) {
      value = floor(value + 0.5);
    }
    if (value < bestValue) {
      lower = max(lower, value);
    } else if (value > bestValue) {
      upper = min(upper, value);
    }
  }
  if (lower <= -SENTINEL) {
    lower = bestValue;
  }
  if (upper >= SENTINEL) {
    upper = bestValue;
  }
  let base = callerBase + passCursor * PARAMETER_LENGTH;
  for (var slot = 0u; slot < PARAMETER_LENGTH; slot++) {
    ladders[base + slot] = 0.0;
  }
  ladders[base] = ladders[callerBase];
  ladders[base + 1u] = ladders[callerBase + 1u];
  ladders[base + 3u] = ladders[callerBase + 3u];
  var count = 0u;
  if (hasBest) {
    if (isAdaptive) {
      let first = max(lower + 1.0, 2.0);
      let last = min(upper - 1.0, f32(MAXIMUM_NEIGHBORS));
      let isInside = first <= bestValue && bestValue <= last;
      let integers = max(last - first + 1.0 - select(0.0, 1.0, isInside), 0.0);
      if (integers > 0.0) {
        count = min(u32(integers), LADDER);
        for (var slot = 0u; slot < count; slot++) {
          var position = f32(slot);
          if (integers > f32(LADDER)) {
            position = floor((f32(slot) + 0.5) * integers / f32(LADDER));
          }
          var value = first + position;
          if (isInside && value >= bestValue) {
            value = value + 1.0;
          }
          ladders[base + HEADER + slot] = value;
        }
      }
    } else {
      let low = max(lower, 0.0);
      let span = upper - low;
      if (span > 1.0e-5 * max(abs(upper), 1.0e-30)) {
        count = LADDER;
        for (var slot = 0u; slot < LADDER; slot++) {
          ladders[base + HEADER + slot] = low + span * f32(slot + 1u) / f32(LADDER + 1u);
        }
      }
    }
  }
  ladders[base + 2u] = f32(count);
}
`;export{L as n,K as t};