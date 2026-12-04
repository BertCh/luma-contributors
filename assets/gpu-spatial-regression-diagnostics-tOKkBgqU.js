import{t as e}from"./regression-weights-snapshot-BvDmLWMU.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,O as a,_ as o,f as s,j as c,v as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as d}from"./spatial-weights-PUAK1p6Y.js";import{t as f}from"./gpu-spatial-weights-transpose-BTBTqXLs.js";import{a as p,i as m,n as h}from"./regression-weights-completeness-IaNDD53t.js";import{n as g}from"./spatial-regression-solve-BI7Ti-Za.js";import{n as _,p as v,r as y}from"./wgsl-common-BKrfDSni.js";import{t as b}from"./pairwise-sum-wgsl-iErcC5Or.js";import{c as x,i as S}from"./regression-row-tiles-DVPh92kO.js";import{t as C}from"./rounded-difference-wgsl-DgXXQtNj.js";import{i as w}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{r as T}from"./dense-solve-wgsl-TACaV1qx.js";function E(e,n){let{id:i,slotCount:a}=n,o=S(a,64);w(e.device,i,{"selected reference partials":3*o.tileCount});let s=t(e,`${i}-selected-reference`,`float32`,3),c=t(e,`${i}-selected-reference-weights`,`float32`,2),l={name:`observedOrigin`,view:n.origin,type:`f32`,access:`read`},u=`${n.constants}\n${n.rowScaleWGSL}\n${C}`;return[r(e,{id:`${i}-observed-origin-start`,operation:`GPUSpatialRegressionDiagnostics`,invocationCount:1,bindings:[n.table,{...l,access:`read_write`}],declarations:`${n.constants}\n${C}`,body:`observedOrigin[observedOriginOffset + 2u] = 0.0;
observedOrigin[observedOriginOffset + 3u] = 0.0;
observedOrigin[observedOriginOffset + 4u] = 0.0;
let selected = observedOrigin[observedOriginOffset + 1u];
if (selected > 0.0) {
  let base = tableOffset + (ROWS - u32(selected)) * TABLE_WIDTH;
  observedOrigin[observedOriginOffset + 3u] = getRoundedDifference(table[base + P], table[base + P + 1u], bitcast<u32>(observedOrigin[observedOriginOffset]));
}`}),...x(e,{id:`${i}-observed-origin-slots`,operation:`GPUSpatialRegressionDiagnostics`,variant:`observed-origin-slots`,rowCount:a,layout:o,sumCount:2,maximumCount:1,bindings:[...n.weightBindings,n.table,...n.rowScaleBindings,l],partial:t(e,`${i}-selected-reference-partials`,`float32`,3*o.tileCount),output:s,declarations:`${u}
fn accumulateRow(slot: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let selected = observedOrigin[observedOriginOffset + 1u];
  if (!(selected > 0.0)) { return; }
  let row = ROWS - u32(selected);
  if (slot < offsets[offsetsOffset + row] || slot >= offsets[offsetsOffset + row + 1u]) { return; }
  let neighbor = neighbors[neighborsOffset + slot];
  if (neighbor >= ROWS || table[tableOffset + neighbor * TABLE_WIDTH] < 0.5) { return; }
  let runtimeZero = bitcast<u32>(observedOrigin[observedOriginOffset]);
  let base = tableOffset + neighbor * TABLE_WIDTH;
  let fitted = getRoundedDifference(table[base + P], table[base + P + 1u], runtimeZero);
  let weight = weights[weightsOffset + slot] * getRowScale(row);
  (*terms)[0] += weight * getRoundedDifference(fitted, observedOrigin[observedOriginOffset + 3u], runtimeZero);
  (*terms)[1] += weight;
  // Sorted unique row IDs preserve the first valid off-diagonal reference exactly.
  if (neighbor != row) { (*terms)[2] = max((*terms)[2], f32(ROWS - neighbor)); }
}`}),r(e,{id:`${i}-observed-origin-weights`,operation:`GPUSpatialRegressionDiagnostics`,invocationCount:2,bindings:[...n.weightBindings,...n.rowScaleBindings,{name:`reference`,view:s,type:`f32`,access:`read`},l,{name:`selectedWeights`,view:c,type:`f32`,access:`read_write`}],declarations:`${u}
const MAXIMUM_SEARCH_ITERATIONS: u32 = 32u;
fn referenceWeight(row: u32, targetRow: u32) -> f32 {
  var low = offsets[offsetsOffset + row]; var high = offsets[offsetsOffset + row + 1u];
  for (var iteration = 0u; iteration < MAXIMUM_SEARCH_ITERATIONS; iteration++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u; let neighbor = neighbors[neighborsOffset + middle];
    if (neighbor == targetRow) { return weights[weightsOffset + middle] * getRowScale(row); }
    if (neighbor < targetRow) { low = middle + 1u; } else { high = middle; }
  }
  return 0.0;
}`,body:`selectedWeights[selectedWeightsOffset + index] = 0.0;
let selected = observedOrigin[observedOriginOffset + 1u];
let selectedNeighbor = reference[referenceOffset + 2u];
if (selected > 0.0 && selectedNeighbor > 0.0) {
  let row = ROWS - u32(selected); let neighbor = ROWS - u32(selectedNeighbor);
  selectedWeights[selectedWeightsOffset + index] = referenceWeight(select(row, neighbor, index == 1u), select(neighbor, row, index == 1u));
}`}),r(e,{id:`${i}-observed-origin`,operation:`GPUSpatialRegressionDiagnostics`,invocationCount:1,bindings:[{name:`reference`,view:s,type:`f32`,access:`read`},{name:`selectedWeights`,view:c,type:`f32`,access:`read`},{...l,access:`read_write`}],body:`observedOrigin[observedOriginOffset + 1u] = reference[referenceOffset];
observedOrigin[observedOriginOffset + 4u] = reference[referenceOffset + 1u];
observedOrigin[observedOriginOffset + 2u] = 0.5 * selectedWeights[selectedWeightsOffset] + 0.5 * selectedWeights[selectedWeightsOffset + 1u];`})]}function D(e,n){let{id:i,rowCount:a,width:o}=n,s=S(a),c=o*o+2;w(e.device,i,{"Moran precision rows":a*(o+2),"Moran precision partials":s.tileCount*c,"Moran precision parameters":2*o*o+5});let l=(n,r)=>t(e,`${i}-moran-${n}`,`float32`,r),u=l(`rows`,a*(o+2)),d=l(`reduced`,c),f=l(`parameters`,2*o*o+5),p=l(`norms`,a),m=l(`norm`,1),h=(e,t,n=`read`)=>({name:e,view:t,type:`f32`,access:n}),g=h(`table`,n.table),b=h(`summary`,n.summary),E=h(`origin`,n.origin),D=`${n.rowConstants}\nconst PP: u32 = ${o*o}u;`,O=`${D}
${n.rowScaleWGSL}
${C}
fn fitted(row: u32) -> bool { return table[tableOffset + row * TABLE_WIDTH] > 0.5; }
fn weightAt(row: u32, other: u32) -> f32 {
  var low = offsets[offsetsOffset + row]; var high = offsets[offsetsOffset + row + 1u];
  while (low < high) { let middle = (low + high) / 2u; let neighborRow = neighbors[neighborsOffset + middle];
    if (neighborRow == other) { return weights[weightsOffset + middle] * getRowScale(row); }
    if (neighborRow < other) { low = middle + 1u; } else { high = middle; }
  }
  return 0.0;
}
fn centeredWeight(row: u32, other: u32) -> f32 {
  if (row == other) { return 0.0; }
  return getRoundedDifference(0.5 * weightAt(row, other) + 0.5 * weightAt(other, row), origin[originOffset + 2u], bitcast<u32>(origin[originOffset]));
}`;return[r(e,{id:`${i}-moran-centered-products`,operation:`GPUSpatialRegressionDiagnostics`,variant:`moran-centered-products`,invocationCount:a,bindings:[...n.weightBindings,g,...n.rowScaleBindings,E,b,h(`rowsOut`,u,`read_write`)],declarations:O,body:`let base = rowsOutOffset + index * (P + 2u);
  for (var column = 0u; column < P + 2u; column++) { rowsOut[base + column] = 0.0; }
  if (summary[summaryOffset + 7u] != 0.0 || !fitted(index)) { return; }
  var products: array<f32, ${o}>; var residualLag = 0.0;
  for (var other = 0u; other < ROWS; other++) {
    if (!fitted(other)) { continue; }
    let weight = centeredWeight(index, other); let source = tableOffset + other * TABLE_WIDTH;
    for (var column = 0u; column < P; column++) { products[column] += weight * table[source + column]; }
    residualLag += weight * table[source + P + 1u];
  }
  for (var column = 0u; column < P; column++) { rowsOut[base + column] = products[column]; }
  let residual = table[tableOffset + index * TABLE_WIDTH + P + 1u];
  rowsOut[base + P] = residual * residualLag; rowsOut[base + P + 1u] = residual;`}),...x(e,{id:`${i}-moran-centered-moments`,operation:`GPUSpatialRegressionDiagnostics`,variant:`moran-centered-moments`,rowCount:a,layout:s,sumCount:c,bindings:[g,h(`rows`,u),b],partial:l(`moment-partials`,s.tileCount*c),output:d,declarations:`${D}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (summary[summaryOffset + 7u] != 0.0) { return; }
  let source = rowsOffset + row * (P + 2u);
  for (var first = 0u; first < P; first++) { for (var second = 0u; second < P; second++) {
    (*terms)[first * P + second] += table[tableOffset + row * TABLE_WIDTH + first] * rows[source + second];
  } }
  (*terms)[PP] += rows[source + P]; (*terms)[PP + 1u] += rows[source + P + 1u];
}`}),r(e,{id:`${i}-moran-centered-projection`,operation:`GPUSpatialRegressionDiagnostics`,variant:`moran-centered-projection`,invocationCount:1,bindings:[h(`moments`,n.moments),h(`reduced`,d),b,E,h(`parametersOut`,f,`read_write`)],declarations:`${D}\n${v}\n${T(o)}`,body:`parametersOut[parametersOutOffset + 2u * PP + 1u] = 0.0;
  if (summary[summaryOffset + 7u] != 0.0) { return; }
  var factor: array<f32, ${o*o}>;
  for (var slot = 0u; slot < PP; slot++) { factor[slot] = moments[momentsOffset + slot]; }
  var decomposition = factorDenseLU_${o}(&factor, P, 0u, 0.0, 0.0);
  if (decomposition.status != 0u) { return; }
  var inverse: array<f32, ${o*o}>;
  for (var column = 0u; column < P; column++) {
    var right: array<f32, ${o}>; right[column] = 1.0;
    if (!solveDenseLU_${o}(&factor, &decomposition, &right)) { return; }
    for (var row = 0u; row < P; row++) { inverse[row * P + column] = right[row]; }
  }
  var trace = 0.0;
  for (var row = 0u; row < P; row++) { for (var column = 0u; column < P; column++) {
    parametersOut[parametersOutOffset + row * P + column] = inverse[row * P + column];
    trace -= inverse[row * P + column] * reduced[reducedOffset + column * P + row];
    var value = 0.0;
    for (var first = 0u; first < P; first++) { for (var second = 0u; second < P; second++) {
      value += inverse[row * P + first] * reduced[reducedOffset + first * P + second] * inverse[second * P + column];
    } }
    parametersOut[parametersOutOffset + PP + row * P + column] = value;
  } }
  parametersOut[parametersOutOffset + 2u * PP] = trace;
  parametersOut[parametersOutOffset + 2u * PP + 1u] = 1.0;
  parametersOut[parametersOutOffset + 2u * PP + 2u] = summary[summaryOffset];
  parametersOut[parametersOutOffset + 2u * PP + 3u] = origin[originOffset + 2u];
  parametersOut[parametersOutOffset + 2u * PP + 4u] = origin[originOffset];`}),r(e,{id:`${i}-moran-centered-norms`,operation:`GPUSpatialRegressionDiagnostics`,variant:`moran-centered-norms`,invocationCount:a,bindings:[...n.weightBindings,g,...n.rowScaleBindings,h(`moranModel`,f),h(`rows`,u),h(`normsOut`,p,`read_write`)],declarations:O.replaceAll(`origin[originOffset + 2u]`,`moranModel[moranModelOffset + 2u * PP + 3u]`).replaceAll(`origin[originOffset]`,`moranModel[moranModelOffset + 2u * PP + 4u]`),body:`normsOut[normsOutOffset + index] = 0.0;
  if (moranModel[moranModelOffset + 2u * PP + 1u] == 0.0 || !fitted(index)) { return; }
  let meanTrace = moranModel[moranModelOffset + 2u * PP] / (moranModel[moranModelOffset + 2u * PP + 2u] - f32(P));
  var inverseFirst: array<f32, ${o}>; var adjustedFirst: array<f32, ${o}>;
  for (var column = 0u; column < P; column++) { for (var inner = 0u; inner < P; inner++) {
    let inverse = moranModel[moranModelOffset + inner * P + column];
    inverseFirst[column] += table[tableOffset + index * TABLE_WIDTH + inner] * inverse;
    adjustedFirst[column] += table[tableOffset + index * TABLE_WIDTH + inner] * moranModel[moranModelOffset + PP + inner * P + column] - rows[rowsOffset + index * (P + 2u) + inner] * inverse;
  } adjustedFirst[column] += meanTrace * inverseFirst[column]; }
  var norm = 0.0;
  for (var other = 0u; other < ROWS; other++) {
    if (!fitted(other)) { continue; }
    var value = centeredWeight(index, other) - select(0.0, meanTrace, index == other);
    for (var column = 0u; column < P; column++) {
      value += adjustedFirst[column] * table[tableOffset + other * TABLE_WIDTH + column] - inverseFirst[column] * rows[rowsOffset + other * (P + 2u) + column];
    }
    norm += value * value;
  }
  normsOut[normsOutOffset + index] = norm;`}),...x(e,{id:`${i}-moran-centered-norm`,operation:`GPUSpatialRegressionDiagnostics`,variant:`moran-centered-norm`,rowCount:a,layout:s,sumCount:1,bindings:[h(`norms`,p)],partial:l(`norm-partials`,s.tileCount),output:m,declarations:`fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) { (*terms)[0] += norms[normsOffset + row]; }`}),r(e,{id:`${i}-moran-centered-report`,operation:`GPUSpatialRegressionDiagnostics`,variant:`moran-centered-report`,invocationCount:1,bindings:[h(`summary`,n.summary,`read_write`),h(`tests`,n.tests,`read_write`),h(`moranModel`,f),h(`reduced`,d),h(`norm`,m),E],declarations:`${D}\n${y}\n${_}`,body:`if (summary[summaryOffset + 7u] != 0.0) { return; }
  let n = summary[summaryOffset]; let degrees = n - f32(P); let scale = n / summary[summaryOffset + 4u];
  let variance = select(getNaN(), 2.0 * scale * scale * norm[normOffset] / (degrees * (degrees + 2.0)), moranModel[moranModelOffset + 2u * PP + 1u] > 0.5);
  var z = getNaN(); var probability = getNaN();
  if (variance > 0.0) {
    let residualTotal = reduced[reducedOffset + PP + 1u];
    let quadratic = reduced[reducedOffset + PP] + origin[originOffset + 2u] * residualTotal * residualTotal;
    let numerator = scale * (quadratic / (summary[summaryOffset + 1u] * n) - moranModel[moranModelOffset + 2u * PP] / degrees);
    z = numerator / sqrt(variance); probability = erfcValue(abs(z) * 0.70710678);
  }
  summary[summaryOffset + 7u] = variance; summary[summaryOffset + 8u] = z; summary[summaryOffset + 9u] = probability;
  tests[testsOffset + 15u] = z; tests[testsOffset + 17u] = probability;`})]}var O=`GPUSpatialRegressionDiagnostics`,k=64,A=4096,j=64,ee=7,te=1;function ne(e){return s(e,4)}function re(e){return s(e,4)}var M=class{id;props;rowCount;tileRowCount;tileCount;estimatedCommandNodeCount;constructor(t){let r=n(t,[`id`,`weights`,`predictors`,`response`,`residuals`,`mask`,`predictorCount`,`restandardizeRows`,`tileRowCount`,`output`]),i=e(r.weights),a=n(r.output,[`tests`,`summary`,`status`]);t=Object.freeze({...r,weights:i,output:Object.freeze({...a,status:n(a.status,[`code`])})});let s=t.id??`spatial-regression-diagnostics`;this.id=s,this.props=t;let{predictorCount:f,output:p}=t;o(s,`predictorCount`,f,1,15);let g=d(s,t.weights);if(c(t.predictors,[`float32`],`${s} predictors`),c(t.response,[`float32`],`${s} response`),c(t.residuals,[`float32`],`${s} residuals`),t.response.length!==g)throw Error(`${s} response length must equal the weights row count`);if(t.residuals.length!==g)throw Error(`${s} residuals length must equal the weights row count`);if(t.predictors.length!==g*f)throw Error(`${s} predictors length must equal the weights row count * predictorCount`);if(t.mask&&(c(t.mask,[`uint32`],`${s} mask`),t.mask.length!==g))throw Error(`${s} mask length must equal the weights row count`);if(c(p.tests,[`float32`],`${s} output.tests`),p.tests.length<18)throw Error(`${s} output.tests must hold 18 float32 values`);if(c(p.summary,[`float32`],`${s} output.summary`),p.summary.length<13)throw Error(`${s} output.summary must hold 13 float32 values`);if(c(p.status.code,[`uint32`],`${s} output.status.code`),p.status.code.length<1)throw Error(`${s} output.status.code must hold one uint32 row`);t.tileRowCount!==void 0&&o(s,`tileRowCount`,t.tileRowCount),this.rowCount=g,this.tileRowCount=t.tileRowCount??Math.max(j,Math.ceil(g/A)),this.tileCount=Math.ceil(g/this.tileRowCount),this.estimatedCommandNodeCount=256+m(t.weights),l(s,this.estimatedCommandNodeCount);for(let e of h(t.weights))c(e,[`uint32`],`${s} weights.status`),o(s,`weights.status length`,e.length,1);u(s,[p.tests,p.summary,p.status.code],[t.predictors,t.response,t.residuals,t.mask,t.weights.offsets,t.weights.neighbors,t.weights.weights,...h(t.weights)])}getCommandNodes(e){let{id:n,props:o,rowCount:s,tileRowCount:c,tileCount:l}=this,{weights:u,output:d,predictorCount:m}=o;i(n,e,[o.predictors,o.response,o.residuals,o.mask,u.offsets,u.neighbors,u.weights,...h(u),d.tests,d.summary,d.status.code]);let _=m+1,T=5*_*_+ee+_+te;a(n,`rows x (predictorCount + 3)`,s*(m+3),ne(e.device)),a(n,`tiles x moments (rows, tileRowCount, predictorCount)`,l*T,re(e.device));let A=o.restandardizeRows===!0;w(e.device,n,{"observed origin partials":2*S(s).tileCount});let j=p(e,n,u),M=(r,i)=>t(e,`${n}-${r}`,`float32`,i),N=M(`partial-means`,l*(m+1)),P=M(`means`,m+1),F=M(`partial-moments`,l*T),I=M(`moments`,T),L=M(`row-table`,s*(_+2)),R=M(`transposed-lag-table`,s*_),z=M(`fitted-lag-projection`,_+1),B=M(`fitted-lag-residual-squares`,s),V=M(`fitted-lag-residual-norm`,1),H=A?M(`row-scale`,s):void 0,U={offsets:t(e,`${n}-transpose-offsets`,`uint32`,s+1),neighbors:t(e,`${n}-transpose-neighbors`,`uint32`,u.neighbors.length),weights:M(`transpose-weights`,u.neighbors.length)},oe=new f({id:`${n}-transpose`,weights:u,output:U}).getCommandNodes(e),W=`const ROWS: u32 = ${s}u;
const K: u32 = ${m}u;
const TABLE_WIDTH: u32 = ${_+2}u;
const P: u32 = ${_}u;`,G=`${W}
const TILE_ROWS: u32 = ${c}u;
const TILE_COUNT: u32 = ${l}u;`,K=`${G}
${v}
fn isFittedRow(row: u32) -> bool {
  ${o.mask?`if (rowMask[rowMaskOffset + row] == 0u) {
    return false;
  }`:``}
  if (!isFiniteValue(response[responseOffset + row]) ||
      !isFiniteValue(residuals[residualsOffset + row])) {
    return false;
  }
  for (var column = 0u; column < K; column++) {
    if (!isFiniteValue(design[designOffset + row * K + column])) {
      return false;
    }
  }
  return true;
}`,se=o.mask?[{name:`rowMask`,view:o.mask,type:`u32`,access:`read`}]:[],q=[{name:`design`,view:o.predictors,type:`f32`,access:`read`},{name:`response`,view:o.response,type:`f32`,access:`read`},{name:`residuals`,view:o.residuals,type:`f32`,access:`read`},...se],J=H?[{name:`rowScale`,view:H,type:`f32`,access:`read`}]:[],Y=H?`fn getRowScale(row: u32) -> f32 {
  return rowScale[rowScaleOffset + row];
}`:`fn getRowScale(row: u32) -> f32 {
  return 1.0;
}`,X=e=>b({count:`TILE_COUNT`,term:`partial[partialOffset + sumItem * ${e}u + index]`}),Z=[{name:`offsets`,view:u.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:u.neighbors,type:`u32`,access:`read`},{name:`weights`,view:u.weights,type:`f32`,access:`read`}],Q={name:`table`,view:L,type:`f32`,access:`read`},$=M(`observed-origin`,5),ce={name:`observedOrigin`,view:$,type:`f32`,access:`read`};return[...j.nodes,r(e,{id:`${n}-means-tiles`,operation:O,variant:`means-tiles`,workgroupSize:k,bindings:[...q,{name:`partial`,view:N,type:`f32`,access:`read_write`}],invocationCount:l,declarations:K,body:`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${m}>;
  var count = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    if (!isFittedRow(row)) {
      continue;
    }
    count = count + 1.0;
    for (var column = 0u; column < K; column++) {
      sums[column] = sums[column] + design[designOffset + row * K + column];
    }
  }
  for (var column = 0u; column < K; column++) {
    partial[partialOffset + index * ${m+1}u + column] = sums[column];
  }
  partial[partialOffset + index * ${m+1}u + K] = count;`}),r(e,{id:`${n}-means-merge`,operation:O,variant:`means-merge`,bindings:[{name:`partial`,view:N,type:`f32`,access:`read`},{name:`means`,view:P,type:`f32`,access:`read_write`}],invocationCount:m+1,declarations:G,body:`${X(m+1)}
  var rows = 0.0;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    rows = rows + partial[partialOffset + tile * ${m+1}u + K];
  }
  means[meansOffset + index] = select(sum, select(0.0, sum / rows, rows > 0.0), index < K);`}),r(e,{id:`${n}-row-table`,operation:O,variant:`row-table`,bindings:[...q,{name:`means`,view:P,type:`f32`,access:`read`},{name:`tableOut`,view:L,type:`f32`,access:`read_write`}],invocationCount:s,declarations:K,body:`let base = tableOutOffset + index * TABLE_WIDTH;
  if (!isFittedRow(index)) {
    for (var column = 0u; column < TABLE_WIDTH; column++) {
      tableOut[base + column] = 0.0;
    }
    return;
  }
  tableOut[base] = 1.0;
  for (var column = 0u; column < K; column++) {
    tableOut[base + 1u + column] =
      design[designOffset + index * K + column] - means[meansOffset + column];
  }
  tableOut[base + P] = response[responseOffset + index];
  tableOut[base + P + 1u] = residuals[residualsOffset + index];`}),...H?[r(e,{id:`${n}-row-scale`,operation:O,variant:`row-scale`,bindings:[...Z,Q,{name:`scaleOut`,view:H,type:`f32`,access:`read_write`}],invocationCount:s,declarations:G,body:`var total = 0.0;
  if (table[tableOffset + index * TABLE_WIDTH] > 0.5) {
    for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor < ROWS && table[tableOffset + neighbor * TABLE_WIDTH] > 0.5) {
        total += weights[weightsOffset + slot];
      }
    }
  }
  scaleOut[scaleOutOffset + index] = select(0.0, 1.0 / total, total > 0.0);`})]:[],...x(e,{id:`${n}-origin-row`,operation:O,variant:`origin-row`,rowCount:s,layout:S(s),sumCount:1,maximumCount:1,bindings:[Q],partial:M(`origin-partials`,2*S(s).tileCount),output:$,declarations:`${W}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (table[tableOffset + row * TABLE_WIDTH] > 0.5) { (*terms)[1] = max((*terms)[1], f32(ROWS - row)); }
}`}),...E(e,{id:n,slotCount:u.neighbors.length,constants:W,rowScaleWGSL:Y,weightBindings:Z,table:Q,rowScaleBindings:J,origin:$}),...oe,r(e,{id:`${n}-transposed-lag`,operation:O,variant:`transposed-lag`,bindings:[{name:`offsets`,view:U.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:U.neighbors,type:`u32`,access:`read`},{name:`weights`,view:U.weights,type:`f32`,access:`read`},Q,...J,{name:`lagOut`,view:R,type:`f32`,access:`read_write`}],invocationCount:s,declarations:`${G}
${Y}`,body:`var sums: array<f32, ${_}>;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    // The transposed link j -> i carries w_ji, scaled by the row scale of its source row j.
    let weight = weights[weightsOffset + slot] * getRowScale(neighbor);
    for (var column = 0u; column < P; column++) {
      sums[column] += weight * table[tableOffset + neighbor * TABLE_WIDTH + column];
    }
  }
  for (var column = 0u; column < P; column++) {
    lagOut[lagOutOffset + index * P + column] = sums[column];
  }`}),r(e,{id:`${n}-moments-tiles`,operation:O,variant:`moments-tiles`,workgroupSize:k,bindings:[...Z,Q,...J,{name:`transposedLag`,view:R,type:`f32`,access:`read`},ce,{name:`partial`,view:F,type:`f32`,access:`read_write`}],invocationCount:l,declarations:`${G}
const PP: u32 = ${_*_}u;
const MOMENTS: u32 = ${T}u;
${Y}
${C}
${ie()}`,body:`let base = partialOffset + index * MOMENTS;
  for (var slot = 0u; slot < MOMENTS; slot++) {
    partial[base + slot] = 0.0;
  }
  let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  for (var row = firstRow; row < lastRow; row++) {
    accumulateRow(row, base);
  }`}),r(e,{id:`${n}-moments-merge`,operation:O,variant:`moments-merge`,bindings:[{name:`partial`,view:F,type:`f32`,access:`read`},{name:`moments`,view:I,type:`f32`,access:`read_write`}],invocationCount:T,declarations:G,body:`${X(T)}
  moments[momentsOffset + index] = sum;`}),r(e,{id:`${n}-fitted-lag-projection`,operation:O,variant:`fitted-lag-projection`,invocationCount:1,bindings:[{name:`moments`,view:I,type:`f32`,access:`read`},{name:`projectionOut`,view:z,type:`f32`,access:`read_write`}],declarations:`${G}\n${y}\n${v}\n${g(_)}`,body:`projectionOut[projectionOutOffset + P] = 0.0;
  var scale: array<f32, ${_}>;
  for (var column = 0u; column < P; column++) { projectionOut[projectionOutOffset + column] = getNaN(); }
  for (var column = 0u; column < P; column++) {
    let diagonal = moments[momentsOffset + column * P + column];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) { return; }
    scale[column] = inverseSqrt(diagonal);
  }
  var factor: array<f32, ${_*_}>;
  var projected: array<f32, ${_}>;
  for (var row = 0u; row < P; row++) {
    for (var column = 0u; column < P; column++) {
      factor[row * P + column] = moments[momentsOffset + row * P + column] * scale[row] * scale[column];
    }
    projected[row] = moments[momentsOffset + ${5*_*_+7}u + row] * scale[row];
  }
  if (!choleskyFactor_${_}(&factor)) { return; }
  choleskySolve_${_}(&factor, &projected);
  for (var column = 0u; column < P; column++) { projectionOut[projectionOutOffset + column] = projected[column] * scale[column]; }`}),r(e,{id:`${n}-fitted-lag-residuals`,operation:O,variant:`fitted-lag-residuals`,invocationCount:s,bindings:[...Z,Q,...J,{name:`projection`,view:z,type:`f32`,access:`read`},ce,{name:`squaresOut`,view:B,type:`f32`,access:`read_write`}],declarations:`${G}\n${Y}\n${C}`,body:`squaresOut[squaresOutOffset + index] = 0.0;
  if (table[tableOffset + index * TABLE_WIDTH] < 0.5) { return; }
  var lagFitted = 0.0; var rowWeight = 0.0;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor < ROWS && table[tableOffset + neighbor * TABLE_WIDTH] > 0.5) {
      let base = tableOffset + neighbor * TABLE_WIDTH;
      let weight = weights[weightsOffset + slot] * getRowScale(index);
      let runtimeZero = bitcast<u32>(observedOrigin[observedOriginOffset]);
      let fitted = getRoundedDifference(table[base + P], table[base + P + 1u], runtimeZero);
      lagFitted += weight * getRoundedDifference(fitted, observedOrigin[observedOriginOffset + 3u], runtimeZero);
      rowWeight += weight;
    }
  }
  let runtimeZero = bitcast<u32>(projection[projectionOffset + P]);
  let weightedOrigin = observedOrigin[observedOriginOffset + 3u] * getRoundedDifference(rowWeight, observedOrigin[observedOriginOffset + 4u], runtimeZero);
  let centeredLag = getRoundedDifference(lagFitted, observedOrigin[observedOriginOffset + 1u], runtimeZero) + weightedOrigin;
  var residual = getRoundedDifference(centeredLag, projection[projectionOffset], runtimeZero);
  for (var column = 1u; column < P; column++) {
    residual -= table[tableOffset + index * TABLE_WIDTH + column] * projection[projectionOffset + column];
  }
  squaresOut[squaresOutOffset + index] = residual * residual;`}),...x(e,{id:`${n}-fitted-lag-norm`,operation:O,variant:`fitted-lag-norm`,rowCount:s,layout:S(s),sumCount:1,bindings:[{name:`squares`,view:B,type:`f32`,access:`read`}],declarations:`fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) { (*terms)[0] += squares[squaresOffset + row]; }`,partial:M(`fitted-lag-norm-partials`,S(s).tileCount),output:V}),r(e,{id:`${n}-finish`,operation:O,variant:`finish`,bindings:[{name:`moments`,view:I,type:`f32`,access:`read`},{name:`fittedProjectionNorm`,view:V,type:`f32`,access:`read`},{name:`testsOut`,view:d.tests,type:`f32`,access:`read_write`},{name:`summaryOut`,view:d.summary,type:`f32`,access:`read_write`},{name:`statusOut`,view:d.status.code,type:`u32`,access:`read_write`},...j.loss?[{name:`weightsOverflow`,view:j.loss,type:`u32`,access:`read`}]:[]],invocationCount:1,declarations:`${G}
const PP: u32 = ${_*_}u;
${ae(_)}`,body:`${j.loss?`if (weightsOverflow[weightsOverflowOffset] != 0u) { fail(3u, moments[momentsOffset + 5u * PP + 7u + P]); return; }`:``}
finish();`}),...D(e,{id:n,rowCount:s,width:_,rowConstants:W,rowScaleWGSL:Y,weightBindings:Z,rowScaleBindings:J,table:L,moments:I,origin:$,summary:d.summary,tests:d.tests})]}};function ie(){return`
fn tableValue(row: u32, column: u32) -> f32 {
  return table[tableOffset + row * TABLE_WIDTH + column];
}

fn accumulateRow(row: u32, base: u32) {
  // An excluded row (leading table entry 0) is outside the analysis.
  if (tableValue(row, 0u) < 0.5) {
    return;
  }
  let rowWeightScale = getRowScale(row);
  var z: array<f32, P>;
  var u: array<f32, P>;
  var v: array<f32, P>;
  for (var column = 0u; column < P; column++) {
    z[column] = tableValue(row, column);
    // (W'Z)_row, accumulated over the transposed CSR so one-way links are included.
    v[column] = transposedLag[transposedLagOffset + row * P + column];
  }
  var weightSum = 0.0;
  var squareSum = 0.0;
  var crossSum = 0.0;
  var lagResidual = 0.0;
  var lagResponse = 0.0;
  var lagFitted = 0.0;
  let residual = tableValue(row, P + 1u);
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    // Links to excluded rows are dropped from the restricted W.
    if (neighbor >= ROWS || tableValue(neighbor, 0u) < 0.5) {
      continue;
    }
    let weight = weights[weightsOffset + slot] * rowWeightScale;
    // Reverse weight w_ji by binary search of this row in the neighbor's sorted row; it is 0 for
    // a one-way link, which then contributes nothing to tr(WW).
    var reverse = 0.0;
    var low = offsets[offsetsOffset + neighbor];
    var high = offsets[offsetsOffset + neighbor + 1u];
    while (low < high) {
      let middle = (low + high) / 2u;
      let candidate = neighbors[neighborsOffset + middle];
      if (candidate == row) {
        reverse = weights[weightsOffset + middle] * getRowScale(neighbor);
        break;
      }
      if (candidate < row) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    weightSum += weight;
    squareSum += weight * weight;
    crossSum += weight * reverse;
    let neighborResponse = tableValue(neighbor, P);
    let neighborResidual = tableValue(neighbor, P + 1u);
    lagResponse += weight * neighborResponse;
    lagResidual += weight * neighborResidual;
    let runtimeZero = bitcast<u32>(observedOrigin[observedOriginOffset]);
    let fitted = getRoundedDifference(neighborResponse, neighborResidual, runtimeZero);
    lagFitted += weight * getRoundedDifference(fitted, observedOrigin[observedOriginOffset + 3u], runtimeZero);
    for (var column = 0u; column < P; column++) {
      u[column] += weight * tableValue(neighbor, column);
    }
  }
  for (var first = 0u; first < P; first++) {
    for (var second = 0u; second < P; second++) {
      let slot = first * P + second;
      partial[base + slot] += z[first] * z[second];
      partial[base + PP + slot] += z[first] * u[second];
      partial[base + 2u * PP + slot] += u[first] * u[second];
      partial[base + 3u * PP + slot] += v[first] * v[second];
      partial[base + 4u * PP + slot] += v[first] * u[second];
    }
  }
  let scalars = base + 5u * PP;
  let runtimeZero = bitcast<u32>(observedOrigin[observedOriginOffset]);
  lagFitted = getRoundedDifference(lagFitted, observedOrigin[observedOriginOffset + 1u], runtimeZero)
    + observedOrigin[observedOriginOffset + 3u] * getRoundedDifference(weightSum, observedOrigin[observedOriginOffset + 4u], runtimeZero);
  partial[scalars] += weightSum;
  partial[scalars + 1u] += squareSum;
  partial[scalars + 2u] += crossSum;
  partial[scalars + 3u] += residual * residual;
  partial[scalars + 4u] += residual * lagResidual;
  partial[scalars + 5u] += residual * lagResponse;
  partial[scalars + 6u] += lagFitted * lagFitted;
  for (var column = 0u; column < P; column++) {
    partial[scalars + 7u + column] += z[column] * lagFitted;
  }
  partial[scalars + 7u + P] += 1.0;
}
`}function ae(e){return`
var<private> columnScale: array<f32, ${e}>;

${y}

${v}

// Complementary error function, fractional error below 1.2e-7 (Numerical Recipes erfcc).
${_}

// Chi-square survival for the two degrees of freedom the LM tests use, in closed form:
// erfc(sqrt(x / 2)) for 1 and exp(-x / 2) for 2. Any other value is NaN, never the 2-degree
// form: a general caller uses getChiSquareSurvivalValue of analysis-core/kernels/incomplete-gamma-wgsl.
fn chiSquareSurvival(value: f32, degreesOfFreedom: u32) -> f32 {
  if (degreesOfFreedom == 1u) {
    return erfcValue(sqrt(max(value, 0.0) * 0.5));
  }
  if (degreesOfFreedom == 2u) {
    return exp(-max(value, 0.0) * 0.5);
  }
  return getNaN();
}

// Scaled (unit-diagonal Gram) entry of the p x p matrix stored at \`base\`.
fn scaledMoment(base: u32, row: u32, column: u32) -> f32 {
  return moments[momentsOffset + base + row * P + column] * columnScale[row] * columnScale[column];
}

${g(e)}

// result = (Z'Z)^-1 Q (or its transpose version) for the matrix Q stored at \`base\`.
fn solveMatrix(
  factor: ptr<function, array<f32, ${e*e}>>,
  base: u32,
  transposed: bool,
  result: ptr<function, array<f32, ${e*e}>>
) {
  for (var column = 0u; column < P; column++) {
    var rhs: array<f32, ${e}>;
    for (var row = 0u; row < P; row++) {
      rhs[row] = select(
        scaledMoment(base, row, column),
        scaledMoment(base, column, row),
        transposed
      );
    }
    choleskySolve_${e}(factor, &rhs);
    for (var row = 0u; row < P; row++) {
      (*result)[row * P + column] = rhs[row];
    }
  }
}

fn writeTest(row: u32, statistic: f32, degreesOfFreedom: u32) {
  testsOut[testsOutOffset + row * 3u] = statistic;
  testsOut[testsOutOffset + row * 3u + 1u] = f32(degreesOfFreedom);
  testsOut[testsOutOffset + row * 3u + 2u] = select(
    getNaN(),
    chiSquareSurvival(statistic, degreesOfFreedom),
    isFiniteValue(statistic)
  );
}

fn fail(status: u32, fittedRows: f32) {
  let nan = getNaN();
  for (var slot = 0u; slot < 18u; slot++) {
    testsOut[testsOutOffset + slot] = nan;
  }
  for (var slot = 0u; slot < 13u; slot++) {
    summaryOut[summaryOutOffset + slot] = nan;
  }
  summaryOut[summaryOutOffset] = fittedRows;
  summaryOut[summaryOutOffset + 12u] =
    f32(ROWS) - fittedRows;
  for (var row = 0u; row < 5u; row++) {
    testsOut[testsOutOffset + row * 3u + 1u] = select(1.0, 2.0, row == 4u);
  }
  testsOut[testsOutOffset + 16u] = 0.0;
  statusOut[statusOutOffset] = status;
}

fn finish() {
  let scalars = 5u * PP;
  // Rows analyzed: finite and unmasked. Everything below runs over those rows only.
  let n = moments[momentsOffset + scalars + 7u + P];
  let weightSum = moments[momentsOffset + scalars];
  let squareSum = moments[momentsOffset + scalars + 1u];
  let crossSum = moments[momentsOffset + scalars + 2u];
  let residualSquares = moments[momentsOffset + scalars + 3u];
  let residualLag = moments[momentsOffset + scalars + 4u];
  let responseLag = moments[momentsOffset + scalars + 5u];
  let fittedLagSquares = moments[momentsOffset + scalars + 6u];
  if (!(n > f32(P) + 1.0)) {
    fail(2u, select(0.0, n, isFiniteValue(n)));
    return;
  }
  if (!isFiniteValue(residualSquares) || !isFiniteValue(residualLag) ||
      !isFiniteValue(responseLag) || !isFiniteValue(fittedLagSquares) ||
      !isFiniteValue(squareSum) || !isFiniteValue(crossSum) || !(residualSquares > 0.0)) {
    fail(4u, n);
    return;
  }
  let traceT = squareSum + crossSum;
  if (!(weightSum > 0.0) || !(traceT > 0.0)) {
    fail(3u, n);
    return;
  }
  for (var column = 0u; column < P; column++) {
    let diagonal = moments[momentsOffset + column * P + column];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) {
      fail(1u, n);
      return;
    }
    columnScale[column] = 1.0 / sqrt(diagonal);
  }
  var factor: array<f32, ${e*e}>;
  for (var row = 0u; row < P; row++) {
    for (var column = 0u; column < P; column++) {
      factor[row * P + column] = scaledMoment(0u, row, column);
    }
  }
  if (!choleskyFactor_${e}(&factor)) {
    fail(1u, n);
    return;
  }
  var inverseC: array<f32, ${e*e}>;
  var inverseCTransposed: array<f32, ${e*e}>;
  var inverseD: array<f32, ${e*e}>;
  var inverseE: array<f32, ${e*e}>;
  var inverseF: array<f32, ${e*e}>;
  solveMatrix(&factor, PP, false, &inverseC);
  solveMatrix(&factor, PP, true, &inverseCTransposed);
  solveMatrix(&factor, 2u * PP, false, &inverseD);
  solveMatrix(&factor, 3u * PP, false, &inverseE);
  solveMatrix(&factor, 4u * PP, false, &inverseF);
  var traceC = 0.0;
  var traceD = 0.0;
  var traceE = 0.0;
  var traceF = 0.0;
  var traceCC = 0.0;
  var traceCCTransposed = 0.0;
  for (var row = 0u; row < P; row++) {
    traceC += inverseC[row * P + row];
    traceD += inverseD[row * P + row];
    traceE += inverseE[row * P + row];
    traceF += inverseF[row * P + row];
    for (var column = 0u; column < P; column++) {
      traceCC += inverseC[row * P + column] * inverseC[column * P + row];
      traceCCTransposed += inverseC[row * P + column] * inverseCTransposed[column * P + row];
    }
  }
  // Direct squared residual norm preserves J when v'v and its projection nearly cancel.
  let fittedLagResidualSquares = fittedProjectionNorm[fittedProjectionNormOffset];

  let sigmaSquared = residualSquares / n;
  let errorGradient = residualLag / sigmaSquared;
  let lagGradient = responseLag / sigmaSquared;
  let information = fittedLagResidualSquares / sigmaSquared + traceT;
  let lagStatistic = lagGradient * lagGradient / information;
  let errorStatistic = errorGradient * errorGradient / traceT;
  let robustDenominator = traceT - traceT * traceT / information;
  var robustError = getNaN();
  var robustLag = getNaN();
  var sarma = getNaN();
  if (robustDenominator > 0.0 && information > traceT) {
    let numerator = errorGradient - traceT * lagGradient / information;
    robustError = numerator * numerator / robustDenominator;
    let difference = lagGradient - errorGradient;
    robustLag = difference * difference / (information - traceT);
    sarma = lagStatistic + robustError;
  }
  writeTest(0u, lagStatistic, 1u);
  writeTest(1u, errorStatistic, 1u);
  writeTest(2u, robustLag, 1u);
  writeTest(3u, robustError, 1u);
  writeTest(4u, sarma, 2u);

  let degrees = n - f32(P);
  let scaleFactor = n / weightSum;
  let moranI = scaleFactor * residualLag / residualSquares;
  let moranExpectation = -scaleFactor * traceC / degrees;
  let traceMWMWt = squareSum - traceE - traceD + traceCCTransposed;
  let traceMWMW = crossSum - 2.0 * traceF + traceCC;
  let traceMW = -traceC;
  var moranVariance = scaleFactor * scaleFactor * (traceMWMWt + traceMWMW + traceMW * traceMW) /
    (degrees * (degrees + 2.0)) - moranExpectation * moranExpectation;
  let varianceScale = scaleFactor * scaleFactor * (abs(squareSum) + abs(traceE) + abs(traceD) +
    abs(traceCCTransposed) + abs(crossSum) + 2.0 * abs(traceF) + abs(traceCC) + traceMW * traceMW) /
    (degrees * (degrees + 2.0)) + moranExpectation * moranExpectation;
  if (abs(moranVariance) <= 7.62939453125e-6 * varianceScale) { moranVariance = 0.0; }
  var moranZ = getNaN();
  var moranP = getNaN();
  if (moranVariance > 0.0) {
    moranZ = (moranI - moranExpectation) / sqrt(moranVariance);
    moranP = erfcValue(abs(moranZ) * 0.70710678);
  }
  testsOut[testsOutOffset + 15u] = moranZ;
  testsOut[testsOutOffset + 16u] = 0.0;
  testsOut[testsOutOffset + 17u] = moranP;

  summaryOut[summaryOutOffset] = n;
  summaryOut[summaryOutOffset + 1u] = sigmaSquared;
  summaryOut[summaryOutOffset + 2u] = traceT;
  summaryOut[summaryOutOffset + 3u] = information;
  summaryOut[summaryOutOffset + 4u] = weightSum;
  summaryOut[summaryOutOffset + 5u] = moranI;
  summaryOut[summaryOutOffset + 6u] = moranExpectation;
  summaryOut[summaryOutOffset + 7u] = moranVariance;
  summaryOut[summaryOutOffset + 8u] = moranZ;
  summaryOut[summaryOutOffset + 9u] = moranP;
  summaryOut[summaryOutOffset + 10u] = residualLag;
  summaryOut[summaryOutOffset + 11u] = responseLag;
  summaryOut[summaryOutOffset + 12u] =
    f32(ROWS) - n;
  statusOut[statusOutOffset] = 0u;
}
`}export{M as t};