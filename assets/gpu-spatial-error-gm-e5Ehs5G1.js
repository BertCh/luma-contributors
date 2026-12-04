import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./regression-output-dispatches-BS2cuspK.js";import{t as n}from"./regression-certificate-snapshot-CTxcFVl_.js";import{o as r}from"./regression-weights-completeness-IaNDD53t.js";import{a as i,n as a,t as o}from"./regression-binding-plans-CCiOaW1L.js";import{i as s}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{a as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as l}from"./construction-snapshot-DoJVhTks.js";import{s as ee,u as te}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as ne,O as u,_ as d,j as f,v as p,w as re}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as m,o as h}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{a as ie,r as ae,t as oe}from"./chunked-weights-kernels-ClytEkIa.js";import{r as g,t as se}from"./gpu-ordinary-least-squares-SArEMDw9.js";import{t as _}from"./spatial-maximum-likelihood-wgsl-sSiFsSEX.js";import{n as v,r as y,t as ce}from"./gpu-spatial-weights-traces-BNGh1HIm.js";import{i as le,n as ue,t as de}from"./spatial-regression-solve-BI7Ti-Za.js";import{c as b}from"./spatial-maximum-likelihood-nodes-D7UdqALP.js";import{n as x,p as fe,r as pe}from"./wgsl-common-BKrfDSni.js";import{t as me}from"./pairwise-sum-wgsl-iErcC5Or.js";import{a as he,c as ge,i as S,n as C}from"./regression-row-tiles-DVPh92kO.js";import{t as w}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as T}from"./local-regression-pairs-wgsl-C5hbwSsM.js";import{r as E}from"./dense-solve-wgsl-TACaV1qx.js";import{n as D}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as O}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as k}from"./multiplication-rounding-error-wgsl-P721A62W.js";var _e=.99;function ve(e){return`${E(e)}
${w}
${O}
${k}

// A proposal only: the exact integer check below decides whether this rationalization is valid.
fn proposeRationalCoefficient(value: f32) -> vec2<f32> {
  if (value == 0.0) { return vec2<f32>(0.0, 1.0); }
  var remainder = abs(value);
  var previousNumerator = 0.0; var numerator = 1.0;
  var previousDenominator = 1.0; var denominator = 0.0;
  for (var iteration = 0u; iteration < 24u; iteration++) {
    let integer = floor(remainder);
    let nextNumerator = integer * numerator + previousNumerator;
    let nextDenominator = integer * denominator + previousDenominator;
    if (!(nextDenominator > 0.0) || nextDenominator > 65536.0 || !isFiniteValue(nextNumerator)) { break; }
    previousNumerator = numerator; numerator = nextNumerator;
    previousDenominator = denominator; denominator = nextDenominator;
    if (abs(numerator / denominator - abs(value)) <= 2.384185791015625e-7 * abs(value)) {
      return vec2<f32>(sign(value) * numerator, denominator);
    }
    let fraction = remainder - integer;
    if (!(fraction > 0.0)) { break; }
    remainder = 1.0 / fraction;
  }
  return vec2<f32>(value, 1.0);
}

fn proposeCommonDenominator() {
  var fractions: array<vec2<f32>, ${e+1}>;
  var denominator = 1u;
  for (var column = 1u; column < Q; column++) {
    fractions[column] = proposeRationalCoefficient(candidateOut[candidateOutOffset + column]);
    let next = u32(fractions[column].y);
    var first = denominator; var second = next;
    while (second > 0u) { let remainder = first % second; first = second; second = remainder; }
    let multiplier = next / max(first, 1u);
    if (denominator > 16777216u / max(multiplier, 1u)) { return; }
    denominator *= multiplier;
  }
  var numerators: array<f32, ${e+1}>;
  for (var column = 1u; column < Q; column++) {
    numerators[column] = fractions[column].x * f32(denominator / u32(fractions[column].y));
  }
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  let product = bitcast<f32>(bitcast<u32>(response[responseOffset] * f32(denominator)) ^ runtimeZero);
  var intercept = vec2<f32>(product, getMultiplicationRoundingError(response[responseOffset], f32(denominator), product));
  for (var column = 1u; column < Q; column++) {
    intercept = subtractAffineProduct(intercept, design[designOffset + column - 1u], numerators[column], runtimeZero);
  }
  numerators[0] = intercept.x + intercept.y;
  for (var column = 0u; column < Q; column++) {
    candidateOut[candidateOutOffset + Q + 1u + column] = numerators[column];
  }
  candidateOut[candidateOutOffset + 2u * Q + 1u] = f32(denominator);
}

// Preserve both errors of value - first*second; integer helpers prevent reassociation.
fn subtractAffineProduct(value: vec2<f32>, first: f32, second: f32, runtimeZero: u32) -> vec2<f32> {
  let product = bitcast<f32>(bitcast<u32>(first * second) ^ runtimeZero);
  let next = bitcast<f32>(bitcast<u32>(value.x - product) ^ runtimeZero);
  return vec2<f32>(next, value.y + getAdditionRoundingError(value.x, -product, next)
    - getMultiplicationRoundingError(first, second, product));
}

fn proposeAffineCandidate() {
  for (var column = 0u; column < Q; column++) {
    candidateOut[candidateOutOffset + column] = olsCoefficients[olsCoefficientsOffset + column];
    candidateOut[candidateOutOffset + Q + 1u + column] = olsCoefficients[olsCoefficientsOffset + column];
  }
  candidateOut[candidateOutOffset + Q] = 1.0;
  candidateOut[candidateOutOffset + 2u * Q + 1u] = 1.0;
  proposeCommonDenominator();
  if (ROWS <= K) { return; }
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  let sampleCount = min(ROWS, 256u);
  let sampleDenominator = max(sampleCount - 1u, 1u);
  var basis: array<f32, ${e*e}>;
  var selected: array<u32, ${e}>;
  var interpolation: array<f32, ${e*e}>;
  var targets: array<f32, ${e}>;
  for (var pivot = 0u; pivot < K; pivot++) {
    var largest = 0.0;
    var selectedRow = 0u;
    var best: array<f32, ${e}>;
    for (var sampleIndex = 0u; sampleIndex < sampleCount; sampleIndex++) {
      // Quotient/remainder form avoids overflowing sampleIndex * (ROWS-1).
      let row = ((ROWS - 1u) / sampleDenominator) * sampleIndex
        + (((ROWS - 1u) % sampleDenominator) * sampleIndex) / sampleDenominator;
      var used = row == 0u;
      for (var previous = 0u; previous < pivot; previous++) { used = used || selected[previous] == row; }
      if (used) { continue; }
      var residual: array<f32, ${e}>;
      for (var column = 0u; column < K; column++) {
        residual[column] = getRoundedDifference(design[designOffset + row*K + column], design[designOffset + column], runtimeZero);
      }
      // Reorthogonalization only chooses interpolation rows; it never certifies a fit.
      for (var sweepIndex = 0u; sweepIndex < 2u; sweepIndex++) {
        for (var previous = 0u; previous < pivot; previous++) {
          var product = 0.0;
          for (var column = 0u; column < K; column++) { product += residual[column] * basis[previous*K + column]; }
          for (var column = 0u; column < K; column++) { residual[column] -= product * basis[previous*K + column]; }
        }
      }
      var norm = 0.0;
      for (var column = 0u; column < K; column++) { norm += residual[column] * residual[column]; }
      if (isFiniteValue(norm) && norm > largest) { largest = norm; selectedRow = row; best = residual; }
    }
    if (!(largest > 0.0)) { return; }
    selected[pivot] = selectedRow;
    for (var column = 0u; column < K; column++) {
      basis[pivot*K + column] = best[column] / sqrt(largest);
      interpolation[pivot*K + column] = getRoundedDifference(design[designOffset + selectedRow*K + column], design[designOffset + column], runtimeZero);
    }
    targets[pivot] = getRoundedDifference(response[responseOffset + selectedRow], response[responseOffset], runtimeZero);
  }
  var original = interpolation;
  var factor = factorDenseLU_${e}(&interpolation, K, 0u, 0.0, 0.0);
  if (factor.status != 0u) { return; }
  var slopes = targets;
  if (!solveDenseLU_${e}(&interpolation, &factor, &slopes)) { return; }
  // Two bounded refinement steps improve the proposal; exact row verification decides.
  for (var iteration = 0u; iteration < 2u; iteration++) {
    var correction: array<f32, ${e}>;
    for (var row = 0u; row < K; row++) {
      var residual = vec2<f32>(targets[row], 0.0);
      for (var column = 0u; column < K; column++) { residual = subtractAffineProduct(residual, original[row*K + column], slopes[column], runtimeZero); }
      correction[row] = residual.x + residual.y;
    }
    if (!solveDenseLU_${e}(&interpolation, &factor, &correction)) { return; }
    for (var column = 0u; column < K; column++) { slopes[column] += correction[column]; }
  }
  var intercept = vec2<f32>(response[responseOffset], 0.0);
  for (var column = 0u; column < K; column++) {
    if (!isFiniteValue(slopes[column])) { return; }
    intercept = subtractAffineProduct(intercept, design[designOffset + column], slopes[column], runtimeZero);
  }
  let interceptValue = intercept.x + intercept.y;
  if (!isFiniteValue(interceptValue)) { return; }
  candidateOut[candidateOutOffset] = interceptValue;
  for (var column = 0u; column < K; column++) { candidateOut[candidateOutOffset + 1u + column] = slopes[column]; }
  proposeCommonDenominator();
}
`}function ye(){return`${D}
fn isExactAffineRow(row: u32, candidateBase: u32) -> bool {
  var lows: array<u32, 2u * Q>;
  var highs: array<u32, 2u * Q>;
  var exponents: array<i32, 2u * Q>;
  var negative: array<u32, 2u * Q>;
  var present: array<u32, 2u * Q>;
  var minimum = 100000;
  var maximum = -100000;
  for (var term = 0u; term < 2u * Q; term++) {
    var first = 0x3f800000u;
    var second = 0u;
    // Anchored exact identity: sum b_j*x_row - sum b_j*x_0 - d*y_row + d*y_0=0.
    // The expanded intercept need not be representable as one float32 (e.g. 16777217).
    if (term < K) {
      first = design[designOffset + row*K + term];
      second = candidate[candidateOffset + candidateBase + 1u + term];
    } else if (term < 2u * K) {
      first = design[designOffset + term - K];
      second = candidate[candidateOffset + candidateBase + 1u + term - K] ^ 0x80000000u;
    } else {
      first = response[responseOffset + select(row, 0u, term == 2u * K + 1u)];
      second = candidate[candidateOffset + candidateBase + Q];
      if (term == 2u * K) { second ^= 0x80000000u; }
    }
    let firstExponent = (first >> 23u) & 255u;
    let secondExponent = (second >> 23u) & 255u;
    if (firstExponent == 255u || secondExponent == 255u) { return false; }
    if ((first & 0x7fffffffu) == 0u || (second & 0x7fffffffu) == 0u) { continue; }
    if (firstExponent == 0u || secondExponent == 0u) { return false; }
    let product = multiply24((first & 0x7fffffu) | 0x800000u, (second & 0x7fffffu) | 0x800000u);
    lows[term] = product.x; highs[term] = product.y;
    exponents[term] = i32(firstExponent + secondExponent) - 300;
    negative[term] = (first ^ second) >> 31u;
    present[term] = 1u;
    minimum = min(minimum, exponents[term]); maximum = max(maximum, exponents[term]);
  }
  if (maximum < minimum) { return true; }
  if (maximum - minimum > 200) { return false; }
  var positive: array<u32, 8>;
  var negativeSum: array<u32, 8>;
  for (var term = 0u; term < 2u * Q; term++) {
    if (present[term] == 0u) { continue; }
    let shift = u32(exponents[term] - minimum);
    if (negative[term] != 0u) { accumulateShifted(&negativeSum, lows[term], highs[term], shift); }
    else { accumulateShifted(&positive, lows[term], highs[term], shift); }
  }
  for (var word = 0u; word < 8u; word++) { if (positive[word] != negativeSum[word]) { return false; } }
  return true;
}
`}var A=`GPUSpatialErrorGM`,be=64,j=7,M=5,N=3,P=1024,F=40,I=2,xe=`
${T}
fn getPreciseLag(row: u32) -> vec2f {
  return vec2f(lag[lagOffset + 2u * row], lag[lagOffset + 2u * row + 1u]);
}`;function Se({getRowOffset:e,firstRow:t,lastRow:n,partialTile:r}){return`
let firstRow = ${t};
let lastRow = ${n};
var sums: array<vec2f, ${j}>;
for (var row = firstRow; row < lastRow; row++) {
  let u = residual[residualOffset + row];
  let wu = getPreciseLag(row);
  var wwu = vec2f(0.0);
  for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) { continue; }
    let weight = weights[weightsOffset + slot];
    wwu = addRegressionPairs(wwu, multiplyRegressionPair(getPreciseLag(neighbor), weight));
    sums[6] = addRegressionPairs(sums[6], multiplyRegressionPair(vec2f(weight, 0.0), weight));
  }
  sums[0] = addRegressionPairs(sums[0], multiplyRegressionPair(vec2f(u, 0.0), u));
  sums[1] = addRegressionPairs(sums[1], multiplyRegressionPair(wu, u));
  sums[2] = addRegressionPairs(sums[2], multiplyRegressionPairs(wu, wu));
  sums[3] = addRegressionPairs(sums[3], multiplyRegressionPair(wwu, u));
  sums[4] = addRegressionPairs(sums[4], multiplyRegressionPairs(wu, wwu));
  sums[5] = addRegressionPairs(sums[5], multiplyRegressionPairs(wwu, wwu));
}
for (var slot = 0u; slot < ${j}u; slot++) {
  let destination = partialOffset + (${r} * ${j}u + slot) * 2u;
  partial[destination] = sums[slot].x;
  partial[destination + 1u] = sums[slot].y;
}`}function L(e){return n(e,[`id`,`weights`,`predictors`,`response`,`predictorCount`,`estimator`,`traceMode`,`traceProbeCount`,`traceParameters`,`tileRowCount`,`output`],[`table`,`summary`,`residuals`,`status`],`spatial-error-gm`,[`code`])}var Ce=class{id;props;rowCount;tileRowCount;tileCount;estimatedCommandNodeCount;estimator;constructor(n){let r=L(n),a=r.id??`spatial-error-gm`;this.id=a,this.props=r;let{predictorCount:o,output:s}=r;d(a,`predictorCount`,o,1,15);let c=r.estimator??`homoskedastic`;if(c!==`homoskedastic`&&c!==`kelejian-prucha`)throw Error(`${a} estimator must be 'homoskedastic' or 'kelejian-prucha'`);this.estimator=c,v(a,`traceParameters`,r.traceParameters);let l=m(a,r.weights);if(c===`homoskedastic`&&(e(a,r.traceMode===void 0||r.traceMode===`exact`||r.traceMode===`stochastic`,`traceMode must be 'exact' or 'stochastic'`),d(a,`traceProbeCount`,r.traceProbeCount??64),r.traceMode===`exact`&&u(a,`exact trace rows`,l,b)),c===`homoskedastic`&&h(r.weights))throw Error(`${a} weights must be whole weights for estimator 'homoskedastic': Gram traces require a whole-CSR transpose; use whole weights or estimator 'kelejian-prucha'`);if(f(r.predictors,[`float32`],`${a} predictors`),f(r.response,[`float32`],`${a} response`),r.response.length!==l)throw Error(`${a} response length must equal the weights row count`);if(r.predictors.length!==l*o)throw Error(`${a} predictors length must equal the weights row count * predictorCount`);if(f(s.table,[`float32`],`${a} output.table`),s.table.length<(o+2)*4)throw Error(`${a} output.table must hold (predictorCount + 2) * 4 float32 values`);if(f(s.summary,[`float32`],`${a} output.summary`),s.summary.length<13)throw Error(`${a} output.summary must hold 13 float32 values`);if(f(s.status.code,[`uint32`],`${a} output.status.code`),s.status.code.length<1)throw Error(`${a} output.status.code must hold one uint32 row`);if(s.residuals&&(f(s.residuals,[`float32`],`${a} output.residuals`),s.residuals.length<l))throw Error(`${a} output.residuals must hold one row per input row`);r.tileRowCount!==void 0&&d(a,`tileRowCount`,r.tileRowCount),this.rowCount=l,this.tileRowCount=S(l,r.tileRowCount).tileRowCount,this.tileCount=oe(r.weights,this.tileRowCount).tileCount,u(a,`tileCount`,this.tileCount,C),this.estimatedCommandNodeCount=5+y({weights:r.weights,rowCount:l,homoskedastic:c===`homoskedastic`,traceMode:r.traceMode,traceProbeCount:r.traceProbeCount}),p(a,this.estimatedCommandNodeCount),t(this.id,{...s,status:void 0,code:s.status.code},[[`table`,`summary`,`code`]]),re(a,[s.table,s.summary,s.status.code,s.residuals],[r.predictors,r.response,...Object.values(i(r.weights))])}getCommandNodes(e,t=!1){let{id:n,props:u,rowCount:d,tileRowCount:f,tileCount:p,estimator:re}=this,m=re===`homoskedastic`,h=t&&!m,g=j*(h?2:1),{weights:_,output:v,predictorCount:y}=u;c(e,n,{predictors:u.predictors,response:u.response,...i(_),traceParameters:m?u.traceParameters:void 0,table:v.table,summary:v.summary,code:v.status.code,residuals:v.residuals}),s(e.device,n,{...o({rowCount:d,predictorCount:y,edgeCount:a(_),tileRowCount:f,tileCount:p,homoskedastic:m,traceMode:u.traceMode,traceProbeCount:u.traceProbeCount}),"GM affine workspace":y+4+(y+1)+18,"GM affine candidates":2*(y+2),"GM affine row flags":2*d,"GM affine partial flags":2*p,...h?{"GM precise lag":2*d,"GM precise partial moments":g*p}:{}}),ne(n,e,[u.predictors,u.response,...Object.values(i(_)),v.table,v.summary,v.status.code,v.residuals]);let b=y+1,x=b*b+b+1,S=y+1,C=y+4+b,w=C+18,E=(t,r)=>l(e,`${n}-${t}`,`float32`,r),D=E(`ols-residuals`,d),O=E(`ols-coefficients`,b),k=E(`affine-coefficients`,2*(b+1)),P=E(`affine-rejected-rows`,d*2),F=E(`affine-partial`,p*2),L=l(e,`${n}-ols-status`,`uint32`,1),Ce=new se({id:`${n}-ols`,predictors:u.predictors,response:u.response,predictorCount:y,tileRowCount:f,output:{coefficients:O,standardErrors:E(`ols-standard-errors`,b),tStatistics:E(`ols-t-statistics`,b),summary:E(`ols-summary`,22),status:{code:L},residuals:D}}).getCommandNodes(e,h),ke=E(`partial-means`,p*S),B=E(`workspace`,w),V=E(`partial-weights-norm`,p),Ae=E(`lag-residuals`,d*(h?2:1)),je=E(`partial-moments`,p*g),Me=E(`moments`,g),Ne=E(`partial-filtered-moments`,p*x),H=E(`filtered-moments`,x),Pe=E(`partial-residuals`,p*M),Fe=E(`residual-sums`,M),U=v.residuals??E(`residuals`,d),W=`const ROWS: u32 = ${d}u;
const K: u32 = ${y}u;
const Q: u32 = ${b}u;
const TILE_ROWS: u32 = ${f}u;
const TILE_COUNT: u32 = ${p}u;
const W_YBAR: u32 = ${y}u;
const W_LAMBDA: u32 = ${y+1}u;
const W_OBJECTIVE: u32 = ${y+2}u;
const W_INTERCEPT: u32 = ${y+3}u;
const W_BETA: u32 = ${y+4}u;
const W_BOUND: u32 = ${C}u;
const W_LAMBDA_FINAL: u32 = ${C+1}u;
const W_OBJECTIVE_FINAL: u32 = ${C+2}u;
const W_APPROXIMATION: u32 = ${C+3}u;
const W_MOMENT_MATRIX: u32 = ${C+4}u;
const W_TRACE_TERMS: u32 = ${C+8}u;
const W_POWER_SUMS: u32 = ${C+12}u;
const W_RUNTIME_ZERO: u32 = ${C+15}u;
const W_AFFINE_REJECTED: u32 = ${C+16}u;`,G=e=>me({count:`TILE_COUNT`,term:`partial[partialOffset + sumItem * ${e}u + index]`}),K=(e,t,n)=>({name:e,view:t,type:`f32`,access:n}),q=e=>[{name:`offsets`,view:e.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.neighbors,type:`u32`,access:`read`},K(`weights`,e.weights,`read`)],Ie=e=>[...q(e),K(`design`,u.predictors,`read`),K(`response`,u.response,`read`),K(`workspace`,B,`read`)],J=(t,r,i,a,o,s)=>ee(e,{id:`${n}-${t}`,operation:A,variant:t,bindings:r,invocationCount:i,declarations:a,body:o,...s?{workgroupSize:s}:{}}),Y=(t,r,i,a,o)=>he(e,{id:`${n}-${t}`,operation:A,variant:t,bindings:r,invocationCount:i,declarations:a,body:o},{tileCount:p,partials:[{name:`partial`,termCount:r[0].view.length/p,...t===`weights-norm-merge`?{maxima:{0:0}}:{}}]}),Le=oe(_,f),X=(e,t,r,i)=>Le.dispatches.map(a=>{let o=ie(n,a),s=typeof r==`function`?r(o.getRowOffset):r;return J(`${e}${a.idSuffix}`,t(a.weights),a.chunkTileCount,`${s}${a.tileConstantsWGSL?`\n${a.tileConstantsWGSL}`:``}`,o.wrapBody(i(o)),be)}),Re=e=>`${W}
${we(e)}`,Z=`${pe}

${fe}`,ze=`${W}
${Z}

${ue(b)}`,Be=(e,t,n,r)=>X(`moments-tiles${e}`,e=>[...q(e),K(`residual`,t,`read`),K(`lag`,n,`read`),K(`partial`,r,`read_write`)],h?`${W}\n${xe}`:W,h?Se:({getRowOffset:e,firstRow:t,lastRow:n,partialTile:r})=>`let firstRow = ${t};
  let lastRow = ${n};
  var sums: array<f32, ${j}>;
  for (var row = firstRow; row < lastRow; row++) {
    let u = residual[residualOffset + row];
    let wu = lag[lagOffset + row];
    var wwu = 0.0;
    var squareSum = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      let weight = weights[weightsOffset + slot];
      wwu += weight * lag[lagOffset + neighbor];
      squareSum += weight * weight;
    }
    sums[0] += u * u;
    sums[1] += u * wu;
    sums[2] += wu * wu;
    sums[3] += u * wwu;
    sums[4] += wu * wwu;
    sums[5] += wwu * wwu;
    sums[6] += squareSum;
  }
  for (var slot = 0u; slot < ${j}u; slot++) {
    partial[partialOffset + ${r} * ${j}u + slot] = sums[slot];
  }`),Ve=(e,t,r)=>Le.dispatches.map(i=>J(`residual-lag${e}${i.idSuffix}`,[...q(i.weights),K(`residual`,t,`read`),K(`lag`,r,`read_write`)],i.rowCount,`${W}${i.constantsWGSL?`\n${i.constantsWGSL}`:``}${h?`\n${T}`:``}`,ae(n,i,e=>h?`var sum = vec2f(0.0);
  for (var slot = ${e(`index`)}; slot < ${e(`index`,1)}; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) { continue; }
    sum = addRegressionPairs(sum, multiplyRegressionPair(vec2f(residual[residualOffset + neighbor], 0.0), weights[weightsOffset + slot]));
  }
  lag[lagOffset + 2u * index] = sum.x;
  lag[lagOffset + 2u * index + 1u] = sum.y;`:`var sum = 0.0;
  for (var slot = ${e(`index`)}; slot < ${e(`index`,1)}; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) {
      continue;
    }
    sum += weights[weightsOffset + slot] * residual[residualOffset + neighbor];
  }
  lag[lagOffset + index] = sum;`))),He=(e,t,n)=>X(`filtered-moments-tiles${e}`,e=>[...Ie(e),K(`partial`,n,`read_write`)],Re,({firstRow:e,lastRow:n,partialTile:r})=>`let lambda = workspace[workspaceOffset + ${t}];
  let base = partialOffset + ${r} * ${x}u;
  for (var slot = 0u; slot < ${x}u; slot++) {
    partial[base + slot] = 0.0;
  }
  let firstRow = ${e};
  let lastRow = ${n};
  for (var row = firstRow; row < lastRow; row++) {
    var f: array<f32, ${b}>;
    var ys = 0.0;
    getFilteredRow(row, lambda, &f, &ys);
    for (var a = 0u; a < Q; a++) {
      for (var b = 0u; b < Q; b++) {
        partial[base + a * Q + b] += f[a] * f[b];
      }
      partial[base + Q * Q + a] += f[a] * ys;
    }
    partial[base + Q * Q + Q] += ys * ys;
  }`),Ue=(e,t,n)=>Y(`filtered-moments-merge${e}`,[K(`partial`,t,`read`),K(`filteredMoments`,n,`read_write`)],x,W,`${G(x)}
  filteredMoments[filteredMomentsOffset + index] = sum;`),Q=[...Ce,...X(`means-tiles`,()=>[K(`design`,u.predictors,`read`),K(`response`,u.response,`read`),K(`partial`,ke,`read_write`)],W,({firstRow:e,lastRow:t,partialTile:n})=>`let firstRow = ${e};
  let lastRow = ${t};
  var sums: array<f32, ${S}>;
  for (var row = firstRow; row < lastRow; row++) {
    for (var column = 0u; column < K; column++) {
      sums[column] = sums[column] + design[designOffset + row * K + column];
    }
    sums[K] = sums[K] + response[responseOffset + row];
  }
  for (var slot = 0u; slot < ${S}u; slot++) {
    partial[partialOffset + ${n} * ${S}u + slot] = sums[slot];
  }`),...Y(`means-merge`,[K(`partial`,ke,`read`),K(`workspace`,B,`read_write`)],S,W,`${G(S)}
  workspace[workspaceOffset + index] = sum / f32(ROWS);
  if (index == 0u) {
    // A zero the compiler cannot see: the runtime zero of getRoundedDifference.
    workspace[workspaceOffset + W_RUNTIME_ZERO] = 0.0;
  }`),...X(`weights-norm-tiles`,e=>[...q(e),K(`partial`,V,`read_write`)],W,({getRowOffset:e,firstRow:t,lastRow:n,partialTile:r})=>`let firstRow = ${t};
  let lastRow = ${n};
  var largest = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    var rowSum = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      if (neighbors[neighborsOffset + slot] < ROWS) {
        rowSum += abs(weights[weightsOffset + slot]);
      }
    }
    largest = max(largest, rowSum);
  }
  partial[partialOffset + ${r}] = largest;`),...Y(`weights-norm-merge`,[K(`partial`,V,`read`),K(`workspace`,B,`read_write`)],1,`${W}
${Z}`,`var largest = 0.0;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    largest = max(largest, partial[partialOffset + tile]);
  }
  let valid = largest > 0.0 && isFiniteValue(largest);
  workspace[workspaceOffset + W_BOUND] = select(getNaN(), ${te(_e)} / largest, valid);`)];Q.push(J(`affine-candidate`,[K(`design`,u.predictors,`read`),K(`response`,u.response,`read`),K(`olsCoefficients`,O,`read`),K(`workspace`,B,`read`),K(`candidateOut`,k,`read_write`)],1,`${W}
${Z}
${ve(y)}`,`proposeAffineCandidate();`),J(`affine-rows`,[{name:`design`,view:u.predictors,type:`u32`,access:`read`},{name:`response`,view:u.response,type:`u32`,access:`read`},{name:`candidate`,view:k,type:`u32`,access:`read`},K(`rejectedOut`,P,`read_write`)],d,`${W}
${ye()}`,`rejectedOut[rejectedOutOffset + 2u * index] = select(1.0, 0.0, isExactAffineRow(index, 0u));
  rejectedOut[rejectedOutOffset + 2u * index + 1u] = select(1.0, 0.0, isExactAffineRow(index, Q + 1u));`),...ge(e,{id:`${n}-affine-rejections`,operation:A,variant:`affine-rejections`,rowCount:d,layout:{tileCount:p,tileRowCount:f},sumCount:2,bindings:[K(`rejectedRows`,P,`read`)],partial:F,output:B,outputSlot:C+16,declarations:`fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  (*terms)[0] += rejectedRows[rejectedRowsOffset + 2u * row];
  (*terms)[1] += rejectedRows[rejectedRowsOffset + 2u * row + 1u];
}`}));let We=E(`trace-power-traces`,I),Ge=E(`trace-gram-traces`,4),Ke=E(`trace-infinity-norm`,1),qe=l(e,`${n}-trace-approximation`,`uint32`,1);m&&Q.push(...new ce({id:`${n}-traces`,weights:_,maximumPower:I,mode:u.traceMode,probeCount:u.traceProbeCount,parameters:u.traceParameters,includeGramTraces:!0,output:{powerTraces:We,powerSums:E(`trace-power-sums`,I),gramTraces:Ge,infinityNorm:Ke,status:{approximation:qe}}}).getCommandNodes(e)),Q.push(...Ve(``,D,Ae),...Be(``,D,Ae,je),...Y(`moments-merge`,[K(`partial`,je,`read`),K(`moments`,Me,`read_write`)],g,W,`${G(g)}
  moments[momentsOffset + index] = sum;`),J(`lambda-solve`,[K(`moments`,Me,`read`),K(`workspace`,B,`read_write`)],1,m?`${W}
${Z}
${Ee(!1)}
${R()}`:`${W}
${Z}
${Te(h)}
${R()}`,m?`solveFirstStepLambda();`:`solveLambda();`),...He(``,`W_LAMBDA`,Ne),...Ue(``,Ne,H),J(`filtered-solve`,[K(`filteredMoments`,H,`read`),K(`workspace`,B,`read_write`)],1,`${ze}
${z(b,`filteredMoments`,`solveFiltered`,!1)}`,`var beta: array<f32, ${b}>;
  var inverseDiagonal: array<f32, ${b}>;
  var interceptQuadratic = 0.0;
  var conditioning: array<f32, 3>;
  let ok = solveFiltered(&beta, &inverseDiagonal, &interceptQuadratic, &conditioning);
  var intercept = workspace[workspaceOffset + W_YBAR] + beta[0];
  for (var column = 0u; column < K; column++) {
    intercept -= workspace[workspaceOffset + column] * beta[1u + column];
  }
  workspace[workspaceOffset + W_INTERCEPT] = select(getNaN(), intercept, ok);
  for (var column = 0u; column < Q; column++) {
    workspace[workspaceOffset + W_BETA + column] = select(getNaN(), beta[column], ok);
  }`),...X(`residuals-tiles`,e=>[...Ie(e),K(`residualsOut`,U,`read_write`),K(`partial`,Pe,`read_write`)],Re,({firstRow:e,lastRow:t,partialTile:n})=>`let lambda = workspace[workspaceOffset + W_LAMBDA];
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  let firstRow = ${e};
  let lastRow = ${t};
  var sums: array<f32, ${M}>;
  for (var row = firstRow; row < lastRow; row++) {
    var f: array<f32, ${b}>;
    var ys = 0.0;
    getFilteredRow(row, lambda, &f, &ys);
    var filtered = ys;
    for (var column = 0u; column < Q; column++) {
      filtered -= f[column] * workspace[workspaceOffset + W_BETA + column];
    }
    // u = y - X b in the centered form (y - ybar) - a0 - (x - xbar) b, with a0 the intercept of
    // the centered model: y - (intercept + x b) would round every residual to a float32 step of
    // the response. Each difference from a mean is fixed with getRoundedDifference, because the
    // shader compiler of the test GPU otherwise regroups the chain around the mean.
    let centeredResponse = getRoundedDifference(response[responseOffset + row], workspace[workspaceOffset + W_YBAR], runtimeZero);
    var residual = centeredResponse - workspace[workspaceOffset + W_BETA];
    for (var column = 0u; column < K; column++) {
      residual -= getRoundedDifference(design[designOffset + row * K + column], workspace[workspaceOffset + column], runtimeZero)
        * workspace[workspaceOffset + W_BETA + 1u + column];
    }
    residualsOut[residualsOutOffset + row] = residual;
    sums[0] += filtered * filtered;
    sums[1] += residual;
    sums[2] += residual * residual;
    sums[3] += centeredResponse * residual;
    sums[4] += centeredResponse * centeredResponse;
  }
  for (var slot = 0u; slot < ${M}u; slot++) {
    partial[partialOffset + ${n} * ${M}u + slot] = sums[slot];
  }`),...Y(`residuals-merge`,[K(`partial`,Pe,`read`),K(`residualSums`,Fe,`read_write`)],M,W,`${G(M)}
  residualSums[residualSumsOffset + index] = sum;`));let $=H;if(m){let e=E(`lag-residuals-fgls`,d),t=E(`partial-moments-fgls`,p*j),n=E(`moments-fgls`,j),r=E(`partial-power-sums-first`,p*N),i=E(`power-sums-first`,N),a=E(`partial-power-sums-final`,p*N),o=E(`partial-filtered-moments-final`,p*x),s=E(`filtered-moments-final`,x);$=s;let c=(t,n,r)=>X(`power-sums-tiles${t}`,()=>[K(`residual`,U,`read`),K(`lag`,e,`read`),K(`workspace`,B,`read`),K(`partial`,r,`read_write`)],W,({firstRow:e,lastRow:t,partialTile:r})=>`let lambda = workspace[workspaceOffset + ${n}];
  let firstRow = ${e};
  let lastRow = ${t};
  var sums: array<f32, ${N}>;
  for (var row = firstRow; row < lastRow; row++) {
    let filtered = residual[residualOffset + row] - lambda * lag[lagOffset + row];
    let square = filtered * filtered;
    sums[0] += square;
    sums[1] += square * filtered;
    sums[2] += square * square;
  }
  for (var slot = 0u; slot < ${N}u; slot++) {
    partial[partialOffset + ${r} * ${N}u + slot] = sums[slot];
  }`);Q.push(...Ve(`-fgls`,U,e),...Be(`-fgls`,U,e,t),...Y(`moments-merge-fgls`,[K(`partial`,t,`read`),K(`moments`,n,`read_write`)],j,W,`${G(j)}
  moments[momentsOffset + index] = sum;`),...c(`-first`,`W_LAMBDA`,r),...Y(`power-sums-merge-first`,[K(`partial`,r,`read`),K(`powers`,i,`read_write`)],N,W,`${G(N)}
  powers[powersOffset + index] = sum;`),J(`lambda-solve-weighted`,[K(`moments`,n,`read`),K(`powers`,i,`read`),K(`powerTraces`,We,`read`),K(`gramTraces`,Ge,`read`),K(`infinityNorm`,Ke,`read`),{name:`approximation`,view:qe,type:`u32`,access:`read`},K(`workspace`,B,`read_write`)],1,`${W}
${Z}
${Ee(!0)}
${R()}`,`solveWeightedLambda();`),...c(`-final`,`W_LAMBDA_FINAL`,a),...Y(`power-sums-merge-final`,[K(`partial`,a,`read`),K(`workspace`,B,`read_write`)],N,W,`${G(N)}
  workspace[workspaceOffset + W_POWER_SUMS + index] = sum;`),...He(`-final`,`W_LAMBDA_FINAL`,o),...Ue(`-final`,o,s))}return Q.push(J(`finish`,[K(`filteredMoments`,H,`read`),...m?[K(`filteredMomentsFinal`,$,`read`)]:[],K(`workspace`,B,`read`),K(`residualSums`,Fe,`read`),{name:`olsStatus`,view:L,type:`u32`,access:`read`},K(`tableOut`,v.table,`read_write`),K(`summaryOut`,v.summary,`read_write`),{name:`statusOut`,view:v.status.code,type:`u32`,access:`read_write`}],1,`${ze}
${le(b)}
${de(b-1)}
${m?`${z(b,`filteredMoments`,`solveFiltered`,!1)}
${z(b,`filteredMomentsFinal`,`solveFilteredFinal`,!0)}
${De()}`:z(b,`filteredMoments`,`solveFilteredFinal`,!0)}
${Oe(y,m)}`,`finish();`)),[...Q,...r(e,n,u.weights,u.output,void 0,{table:(y+2)*4,summary:13,residuals:d})]}};function we(e){return`
${w}
// Every difference of a value and its mean goes through getRoundedDifference: the shader
// compiler of the test GPU otherwise regroups (y - mean) - lambda * lag - f * b as
// y - (mean + ...), which rounds the filtered residual to a float32 step of the response.
fn getFilteredRow(row: u32, lambda: f32, f: ptr<function, array<f32, Q>>, ys: ptr<function, f32>) {
  let responseMean = workspace[workspaceOffset + W_YBAR];
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var rowSum = 0.0;
  var lagResponse = 0.0;
  var lagged: array<f32, K>;
  for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) {
      continue;
    }
    let weight = weights[weightsOffset + slot];
    rowSum += weight;
    lagResponse += weight * getRoundedDifference(response[responseOffset + neighbor], responseMean, runtimeZero);
    for (var column = 0u; column < K; column++) {
      lagged[column] += weight * getRoundedDifference(design[designOffset + neighbor * K + column], workspace[workspaceOffset + column], runtimeZero);
    }
  }
  (*f)[0] = 1.0 - lambda * rowSum;
  for (var column = 0u; column < K; column++) {
    let centered = getRoundedDifference(design[designOffset + row * K + column], workspace[workspaceOffset + column], runtimeZero);
    (*f)[1u + column] = centered - lambda * lagged[column];
  }
  *ys = getRoundedDifference(response[responseOffset + row], responseMean, runtimeZero) - lambda * lagResponse;
}
`}function R(){return`
fn getObjective(lambda: f32) -> f32 { return -getMomentObjective(lambda); }
fn getDerivative(lambda: f32) -> f32 { return -getMomentSlope(lambda); }
${_(P,F)}
fn scanLambda(bound: f32) -> vec2<f32> {
  let result = searchParameter(bound);
  if (abs(result.parameter) <= 3.402823466e+38) {
    return vec2<f32>(result.parameter, getMomentObjective(result.parameter));
  }
  let startObjective = getMomentObjective(-bound);
  let endObjective = getMomentObjective(bound);
  if (endObjective < startObjective) {
    return vec2<f32>(bound, endObjective);
  }
  return vec2<f32>(-bound, startObjective);
}
`}function Te(e){return`
var<private> momentA: vec3<f32>;
var<private> momentB: vec3<f32>;
var<private> momentG: vec3<f32>;
${e?T:`var<private> momentSigma: vec3<f32>;`}

${e?`fn getMomentPair(slot: u32) -> vec2f {
  return vec2f(moments[momentsOffset + 2u * slot], moments[momentsOffset + 2u * slot + 1u]);
}

// Rotate the two variance moments so the nuisance variance lies only on the first axis.
fn rotateMoment(value: vec3f, ratio: f32, length: f32) -> vec3f {
  return vec3f((value.x + ratio * value.y) / length, (value.y - ratio * value.x) / length, value.z);
}`:``}

// Moment residual with sigma2 at its constrained optimum: least squares in sigma2, clamped at zero.
fn getMomentResidual(lambda: f32) -> vec3<f32> {
  let free = momentG - momentA * lambda - momentB * (lambda * lambda);
  ${e?`return vec3f(min(0.0, free.x), free.yz);`:`
  let sigma = max(dot(momentSigma, free) / dot(momentSigma, momentSigma), 0.0);
  return free - momentSigma * sigma;`}
}

fn getMomentObjective(lambda: f32) -> f32 {
  let residual = getMomentResidual(lambda);
  return dot(residual, residual);
}

// Half the derivative of the objective (envelope theorem: sigma2 is optimal or fixed at zero).
fn getMomentSlope(lambda: f32) -> f32 {
  return -dot(momentA + momentB * (2.0 * lambda), getMomentResidual(lambda));
}

fn solveLambda() {
  let n = f32(ROWS);
  let u2 = moments[momentsOffset];
  var finite = u2 > 0.0;
  for (var slot = 0u; slot < ${j*(e?2:1)}u; slot++) {
    finite = finite && isFiniteValue(moments[momentsOffset + slot]);
  }
  let bound = workspace[workspaceOffset + W_BOUND];
  if (!finite || !isFiniteValue(bound)) {
    workspace[workspaceOffset + W_LAMBDA] = getNaN();
    workspace[workspaceOffset + W_OBJECTIVE] = getNaN();
    return;
  }
  let uwu = moments[momentsOffset + ${e?2:1}u];
  let wu2 = moments[momentsOffset + ${e?4:2}u];
  let uwwu = moments[momentsOffset + ${e?6:3}u];
  let wuwwu = moments[momentsOffset + ${e?8:4}u];
  let wwu2 = moments[momentsOffset + ${e?10:5}u];
  let scale = 1.0 / u2;
  momentA = vec3<f32>(2.0 * uwu, 2.0 * wuwwu, uwwu + wu2) * scale;
  momentB = vec3<f32>(-wu2, -wwu2, -wuwwu) * scale;
  momentG = vec3<f32>(u2, wu2, uwu) * scale;
  ${e?`let ratio = divideRegressionPair(getMomentPair(6u), vec2f(n, 0.0));
  let norm = sqrt(1.0 + ratio.x * ratio.x);
  let u2Pair = getMomentPair(0u);
  let varianceMoment = addRegressionPairs(getMomentPair(2u), -multiplyRegressionPairs(u2Pair, ratio));
  momentA = rotateMoment(momentA, ratio.x, norm);
  momentB = rotateMoment(momentB, ratio.x, norm);
  momentG = rotateMoment(momentG, ratio.x, norm);
  momentG.y = (varianceMoment.x + varianceMoment.y) * scale / norm;`:`
  momentSigma = vec3<f32>(1.0, moments[momentsOffset + 6u] / n, 0.0);`}
  let best = scanLambda(bound);
  workspace[workspaceOffset + W_LAMBDA] = best.x;
  workspace[workspaceOffset + W_OBJECTIVE] = best.y;
}
`}function Ee(e){return`
var<private> momentA: vec2<f32>;
var<private> momentB: vec2<f32>;
var<private> momentTarget: vec2<f32>;
var<private> momentWeight: mat2x2<f32>;

fn getMomentResidual(lambda: f32) -> vec2<f32> {
  return momentA * lambda + momentB * (lambda * lambda) - momentTarget;
}

fn getMomentObjective(lambda: f32) -> f32 {
  let residual = getMomentResidual(lambda);
  return dot(residual, momentWeight * residual);
}

// Half the derivative of the objective: (dr/dlambda)' M r.
fn getMomentSlope(lambda: f32) -> f32 {
  return dot(momentA + momentB * (2.0 * lambda), momentWeight * getMomentResidual(lambda));
}

// Fills momentA, momentB, momentTarget from the seven moment sums; false if they are not usable.
fn setMomentSystem() -> bool {
  let n = f32(ROWS);
  let u2 = moments[momentsOffset];
  var finite = u2 > 0.0;
  for (var slot = 0u; slot < ${j}u; slot++) {
    finite = finite && isFiniteValue(moments[momentsOffset + slot]);
  }
  if (!finite) {
    return false;
  }
  let uwu = moments[momentsOffset + 1u];
  let wu2 = moments[momentsOffset + 2u];
  let uwwu = moments[momentsOffset + 3u];
  let wuwwu = moments[momentsOffset + 4u];
  let wwu2 = moments[momentsOffset + 5u];
  let t = moments[momentsOffset + 6u];
  let ratio = t / n;
  let scale = 1.0 + ratio * ratio;
  momentA = vec2<f32>(2.0 * (wuwwu - ratio * uwu) / scale, uwwu + wu2) / n;
  momentB = vec2<f32>(-(wwu2 - ratio * wu2) / scale, -wuwwu) / n;
  momentTarget = vec2<f32>((wu2 - ratio * u2) / scale, uwu) / n;
  return true;
}
${e?`
var<private> traceTerms: vec4<f32>;

// psi (including the 1 / n) from sigma2 and the fourth moment mu4 of the filtered residuals.
fn getPsi(n: f32, sigma: f32, mu4: f32) -> mat2x2<f32> {
  let psi11 = 2.0 * sigma * sigma * traceTerms.x + (mu4 - 3.0 * sigma * sigma) * traceTerms.w;
  let psi12 = sigma * sigma * traceTerms.y;
  let psi22 = sigma * sigma * traceTerms.z;
  return mat2x2<f32>(psi11 / n, psi12 / n, psi12 / n, psi22 / n);
}

fn getPsiDeterminant(psi: mat2x2<f32>) -> f32 {
  return psi[0][0] * psi[1][1] - psi[0][1] * psi[1][0];
}

fn invertPsi(psi: mat2x2<f32>) -> mat2x2<f32> {
  return mat2x2<f32>(psi[1][1], -psi[0][1], -psi[1][0], psi[0][0]) * (1.0 / getPsiDeterminant(psi));
}

fn solveWeightedLambda() {
  let n = f32(ROWS);
  let nan = getNaN();
  workspace[workspaceOffset + W_LAMBDA_FINAL] = nan;
  workspace[workspaceOffset + W_OBJECTIVE_FINAL] = nan;
  workspace[workspaceOffset + W_APPROXIMATION] = f32(approximation[approximationOffset]);
  let bound = workspace[workspaceOffset + W_BOUND];
  var finite = isFiniteValue(bound);
  for (var slot = 0u; slot < ${N}u; slot++) {
    finite = finite && isFiniteValue(powers[powersOffset + slot]);
  }
  for (var slot = 0u; slot < 2u; slot++) {
    finite = finite && isFiniteValue(powerTraces[powerTracesOffset + slot]);
  }
  for (var slot = 0u; slot < 4u; slot++) {
    finite = finite && isFiniteValue(gramTraces[gramTracesOffset + slot]);
  }
  if (!finite || !setMomentSystem()) {
    return;
  }
  // powerTraces hold tr((W/s)^q): tr(W) = s c_1 and tr(W^2) = s^2 c_2.
  let norm = infinityNorm[infinityNormOffset];
  // Trace terms: tr(A1 A1), tr(A1 2 A2), tr(2 A2 A2) and diag(A1)'diag(A1).
  let t = moments[momentsOffset + 6u];
  let ratio = t / n;
  let scale = 1.0 + ratio * ratio;
  let scaleSquared = scale * scale;
  traceTerms = vec4<f32>(
    (gramTraces[gramTracesOffset + 2u] - t * ratio) / scaleSquared,
    (2.0 * gramTraces[gramTracesOffset + 1u] - 2.0 * ratio * powerTraces[powerTracesOffset] * norm) / scale,
    powerTraces[powerTracesOffset + 1u] * norm * norm + t,
    (gramTraces[gramTracesOffset + 3u] - t * ratio) / scaleSquared
  );
  // psi at lambda1 from the power sums of u_s = u1 - lambda1 W u1.
  let sigma = powers[powersOffset] / n;
  let rawPsi = getPsi(n, sigma, powers[powersOffset + 2u] / n);
  let psiScale = max(max(abs(rawPsi[0][0]), abs(rawPsi[0][1])), max(abs(rawPsi[1][0]), abs(rawPsi[1][1])));
  if (!(psiScale > 0.0) || !isFiniteValue(psiScale)) { return; }
  let psi = rawPsi * (1.0 / psiScale);
  let determinant = getPsiDeterminant(psi);
  if (!(determinant > 0.0) || !isFiniteValue(determinant)) {
    return;
  }
  var weight = invertPsi(psi);
  // Normalize the weight to unit trace: same minimizer, well-scaled objective.
  let weightScale = weight[0][0] + weight[1][1];
  weight = weight * (1.0 / weightScale);
  momentWeight = weight;
  let best = scanLambda(bound);
  workspace[workspaceOffset + W_LAMBDA_FINAL] = best.x;
  workspace[workspaceOffset + W_OBJECTIVE_FINAL] = best.y * (weightScale / psiScale);
  workspace[workspaceOffset + W_MOMENT_MATRIX] = momentA.x;
  workspace[workspaceOffset + W_MOMENT_MATRIX + 1u] = momentA.y;
  workspace[workspaceOffset + W_MOMENT_MATRIX + 2u] = momentB.x;
  workspace[workspaceOffset + W_MOMENT_MATRIX + 3u] = momentB.y;
  for (var slot = 0u; slot < 4u; slot++) {
    workspace[workspaceOffset + W_TRACE_TERMS + slot] = traceTerms[slot];
  }
}
`:`
fn solveFirstStepLambda() {
  let bound = workspace[workspaceOffset + W_BOUND];
  if (!isFiniteValue(bound) || !setMomentSystem()) {
    workspace[workspaceOffset + W_LAMBDA] = getNaN();
    workspace[workspaceOffset + W_OBJECTIVE] = getNaN();
    return;
  }
  momentWeight = mat2x2<f32>(1.0, 0.0, 0.0, 1.0);
  let best = scanLambda(bound);
  workspace[workspaceOffset + W_LAMBDA] = best.x;
  workspace[workspaceOffset + W_OBJECTIVE] = best.y;
}
`}
`}function z(e,t,n,r){let i=e=>`${t}[${t}Offset + ${e}]`;return`
fn ${n}(
  beta: ptr<function, array<f32, ${e}>>,
  inverseDiagonal: ptr<function, array<f32, ${e}>>,
  interceptQuadratic: ptr<function, f32>,
  conditioning: ptr<function, array<f32, 3>>
) -> bool {
  var scale: array<f32, ${e}>;
  for (var a = 0u; a < Q; a++) {
    let diagonal = ${i(`a * Q + a`)};
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) {
      return false;
    }
    scale[a] = 1.0 / sqrt(diagonal);
  }
  var factor: array<f32, ${e*e}>;
  var rhs: array<f32, ${e}>;
  for (var a = 0u; a < Q; a++) {
    for (var b = 0u; b < Q; b++) {
      factor[a * Q + b] = ${i(`a * Q + b`)} * scale[a] * scale[b];
    }
    rhs[a] = ${i(`Q * Q + a`)} * scale[a];
  }
${r?`
  // Correlation condition number of the unit-diagonal matrix that is factored.
  var correlation = factor;
  let correlationRange = getSymmetricEigenvalueRange_${e}(&correlation);
  (*conditioning)[1] = correlationRange.y / max(correlationRange.x, 1.0e-30);
`:``}
  if (!choleskyFactor_${e}(&factor)) {
    return false;
  }
${r?`
  // Belsley condition number of the raw filtered design [f0, f_j + m_j f0] (f0 is the filtered
  // constant, not orthogonal to the centered columns), without forming its Gram matrix.
  // With the Cholesky factor L of the unit-diagonal Gram of [f0, f_1..f_K] the raw column j is
  // inPlane_j u0 + g_j sum_i L[j][i] e_i (u0 the unit f0, e_i orthonormal), so the helper's
  // alpha_j = inPlane_j / N_j, beta_j = g_j / N_j and factor = L without its first row and column.
  var belsleyFactor: array<f32, ${(e-1)*(e-1)}>;
  var belsleyAlpha: array<f32, ${e-1}>;
  var belsleyBeta: array<f32, ${e-1}>;
  for (var j = 0u; j < K; j++) {
    let column = 1.0 / scale[1u + j];
    let inPlane = workspace[workspaceOffset + j] / scale[0] + column * factor[(1u + j) * Q];
    var tail = 0.0;
    for (var i = 0u; i <= j; i++) {
      belsleyFactor[j * K + i] = factor[(1u + j) * Q + 1u + i];
      tail = tail + factor[(1u + j) * Q + 1u + i] * factor[(1u + j) * Q + 1u + i];
    }
    let rawNorm = sqrt(inPlane * inPlane + column * column * tail);
    belsleyAlpha[j] = inPlane / rawNorm;
    belsleyBeta[j] = column / rawNorm;
  }
  (*conditioning)[0] = getBelsleyConditionNumber_${e-1}(&belsleyFactor, &belsleyAlpha, &belsleyBeta);
  var inflation = 0.0;
  for (var b = 1u; b < Q; b++) {
    inflation = max(inflation, choleskyInverseDiagonal_${e}(&factor, b));
  }
  (*conditioning)[2] = inflation;
`:``}
  choleskySolve_${e}(&factor, &rhs);
  var meansScaled: array<f32, ${e}>;
  meansScaled[0] = scale[0];
  for (var b = 0u; b < K; b++) {
    meansScaled[1u + b] = -workspace[workspaceOffset + b] * scale[1u + b];
  }
  var solved = meansScaled;
  choleskySolve_${e}(&factor, &solved);
  var quadratic = 0.0;
  for (var b = 0u; b < Q; b++) {
    (*beta)[b] = rhs[b] * scale[b];
    (*inverseDiagonal)[b] = choleskyInverseDiagonal_${e}(&factor, b) * scale[b] * scale[b];
    quadratic += meansScaled[b] * solved[b];
  }
  *interceptQuadratic = quadratic;
  return true;
}
`}function De(){return`
var<private> traceTerms: vec4<f32>;

fn getPsi(n: f32, sigma: f32, mu4: f32) -> mat2x2<f32> {
  let psi11 = 2.0 * sigma * sigma * traceTerms.x + (mu4 - 3.0 * sigma * sigma) * traceTerms.w;
  let psi12 = sigma * sigma * traceTerms.y;
  let psi22 = sigma * sigma * traceTerms.z;
  return mat2x2<f32>(psi11 / n, psi12 / n, psi12 / n, psi22 / n);
}

// Standard error of lambda, NaN if psi is not positive definite.
fn getLambdaStandardError(n: f32, lambda: f32, sigma: f32, mu4: f32) -> f32 {
  for (var slot = 0u; slot < 4u; slot++) {
    traceTerms[slot] = workspace[workspaceOffset + W_TRACE_TERMS + slot];
  }
  let rawPsi = getPsi(n, sigma, mu4);
  let psiScale = max(max(abs(rawPsi[0][0]), abs(rawPsi[0][1])), max(abs(rawPsi[1][0]), abs(rawPsi[1][1])));
  if (!(psiScale > 0.0) || !isFiniteValue(psiScale)) { return getNaN(); }
  let psi = rawPsi * (1.0 / psiScale);
  let determinant = psi[0][0] * psi[1][1] - psi[0][1] * psi[1][0];
  if (!(determinant > 0.0) || !isFiniteValue(determinant)) {
    return getNaN();
  }
  let inverse = mat2x2<f32>(psi[1][1], -psi[0][1], -psi[1][0], psi[0][0]) * (1.0 / determinant);
  let j = vec2<f32>(
    workspace[workspaceOffset + W_MOMENT_MATRIX] + 2.0 * lambda * workspace[workspaceOffset + W_MOMENT_MATRIX + 2u],
    workspace[workspaceOffset + W_MOMENT_MATRIX + 1u] + 2.0 * lambda * workspace[workspaceOffset + W_MOMENT_MATRIX + 3u]
  );
  let jacobianScale = max(abs(j.x), abs(j.y));
  if (!(jacobianScale > 0.0) || !isFiniteValue(jacobianScale)) { return getNaN(); }
  let normalizedJacobian = j / jacobianScale;
  let quadratic = dot(normalizedJacobian, inverse * normalizedJacobian);
  return sqrt(((psiScale / jacobianScale) / jacobianScale) / (quadratic * n));
}
`}function Oe(e,t){let n=e=>`summaryOut[summaryOutOffset + ${e}u]`;return`
${x}

fn fail(status: u32) {
  let nan = getNaN();
  for (var slot = 0u; slot < ${(e+2)*4}u; slot++) {
    tableOut[tableOutOffset + slot] = nan;
  }
  for (var slot = 0u; slot < 13u; slot++) {
    summaryOut[summaryOutOffset + slot] = nan;
  }
  summaryOut[summaryOutOffset] = f32(ROWS);
  statusOut[statusOutOffset] = status;
}

fn finish() {
  let n = f32(ROWS);
  if (!(n > f32(Q + 1u))) {
    fail(2u);
    return;
  }
  if (olsStatus[olsStatusOffset] != 0u) {
    fail(select(1u, 2u, olsStatus[olsStatusOffset] == 2u));
    return;
  }
  if (workspace[workspaceOffset + W_AFFINE_REJECTED] == 0.0 || workspace[workspaceOffset + W_AFFINE_REJECTED + 1u] == 0.0) {
    // An exact affine response has zero true residuals: lambda is unidentified.
    fail(3u);
    return;
  }
  let lambda = workspace[workspaceOffset + ${t?`W_LAMBDA_FINAL`:`W_LAMBDA`}];
  if (!isFiniteValue(lambda)) {
    fail(3u);
    return;
  }
  var beta: array<f32, ${e+1}>;
  var inverseDiagonal: array<f32, ${e+1}>;
  var interceptQuadratic = 0.0;
  var conditioning: array<f32, 3>;
${t?`
  // The reported betas are the FGLS fit at lambda1; their variance uses the system at lambda.
  var unusedInverse: array<f32, ${e+1}>;
  var unusedQuadratic = 0.0;
  if (!solveFiltered(&beta, &unusedInverse, &unusedQuadratic, &conditioning)) {
    fail(1u);
    return;
  }
  var finalBeta: array<f32, ${e+1}>;
  if (!solveFilteredFinal(&finalBeta, &inverseDiagonal, &interceptQuadratic, &conditioning)) {
    fail(1u);
    return;
  }
  let sigmaSquared = workspace[workspaceOffset + W_POWER_SUMS] / n;
  let fourthMoment = workspace[workspaceOffset + W_POWER_SUMS + 2u] / n;
  let lambdaStandardError = getLambdaStandardError(n, lambda, sigmaSquared, fourthMoment);`:`
  if (!solveFilteredFinal(&beta, &inverseDiagonal, &interceptQuadratic, &conditioning)) {
    fail(1u);
    return;
  }
  let sigmaSquared = residualSums[residualSumsOffset] / n;`}
  let filteredSquares = residualSums[residualSumsOffset];
  let residualTotal = residualSums[residualSumsOffset + 1u];
  let residualSquares = residualSums[residualSumsOffset + 2u];
  let responseResidual = residualSums[residualSumsOffset + 3u];
  let responseSquares = residualSums[residualSumsOffset + 4u];
  if (!isFiniteValue(filteredSquares) || !isFiniteValue(residualSquares) || !isFiniteValue(responseSquares)) {
    fail(3u);
    return;
  }
  for (var row = 0u; row < Q; row++) {
    // Row 0 is the intercept, rows 1..K the predictors.
    let coefficient = select(beta[row], workspace[workspaceOffset + W_INTERCEPT], row == 0u);
    let variance = sigmaSquared * select(inverseDiagonal[row], interceptQuadratic, row == 0u);
    let standardError = sqrt(variance);
    let z = coefficient / standardError;
    tableOut[tableOutOffset + row * 4u] = coefficient;
    tableOut[tableOutOffset + row * 4u + 1u] = standardError;
    tableOut[tableOutOffset + row * 4u + 2u] = z;
    tableOut[tableOutOffset + row * 4u + 3u] = erfcValue(abs(z) * 0.70710678);
  }
  let nan = getNaN();
${t?`
  let lambdaZ = lambda / lambdaStandardError;
  tableOut[tableOutOffset + Q * 4u] = lambda;
  tableOut[tableOutOffset + Q * 4u + 1u] = lambdaStandardError;
  tableOut[tableOutOffset + Q * 4u + 2u] = lambdaZ;
  tableOut[tableOutOffset + Q * 4u + 3u] = erfcValue(abs(lambdaZ) * 0.70710678);`:`
  tableOut[tableOutOffset + Q * 4u] = lambda;
  tableOut[tableOutOffset + Q * 4u + 1u] = nan;
  tableOut[tableOutOffset + Q * 4u + 2u] = nan;
  tableOut[tableOutOffset + Q * 4u + 3u] = nan;`}
  // Squared correlation of y and y - u: the response is centered, so Syy = responseSquares.
  let predictedVariance = responseSquares - 2.0 * responseResidual + residualSquares - residualTotal * residualTotal / n;
  let covariance = responseSquares - responseResidual;
  let bound = workspace[workspaceOffset + W_BOUND];
  summaryOut[summaryOutOffset] = n;
  ${n(1)} = lambda;
  ${n(2)} = sigmaSquared;
  // Materialize both quotients through integer bits: regrouping the square-root denominators
  // would overflow responseSquares*predictedVariance and return zero at large response scales.
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  let normalizedCovariance = bitcast<f32>(bitcast<u32>(covariance / sqrt(responseSquares)) ^ runtimeZero);
  let correlation = bitcast<f32>(bitcast<u32>(normalizedCovariance / sqrt(predictedVariance)) ^ runtimeZero);
  ${n(3)} = correlation * correlation;
  ${n(4)} = residualSquares;
  ${n(5)} = workspace[workspaceOffset + ${t?`W_OBJECTIVE_FINAL`:`W_OBJECTIVE`}];
  ${n(6)} = conditioning[0];
  ${n(7)} = conditioning[1];
  ${n(8)} = conditioning[2];
  ${n(9)} =
    select(0.0, 1.0, conditioning[1] > ${te(g)});
  ${n(10)} = bound;
  ${n(11)} = ${t?`workspace[workspaceOffset + W_APPROXIMATION]`:`0.0`};
  ${n(12)} = select(0.0, 1.0, abs(lambda) >= bound * 0.9999);
  statusOut[statusOutOffset] = 0u;
}
`}export{Ce as t};