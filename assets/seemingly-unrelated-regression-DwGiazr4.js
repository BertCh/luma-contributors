import{C as e,O as t,_ as n,j as r,t as i,v as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as s}from"./analysis-validation-error-CvcPbFHS.js";import{a as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as l}from"./spatial-weights-PUAK1p6Y.js";import{d as u}from"./construction-snapshot-DoJVhTks.js";import{C as d,o as f,s as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as m,r as h,u as g}from"./wgsl-common-BKrfDSni.js";import{n as _,t as v}from"./gpu-ordinary-least-squares-SArEMDw9.js";import{t as y}from"./gpu-spatial-error-gm-e5Ehs5G1.js";import{c as b,i as x,r as S,t as C}from"./regression-row-tiles-DVPh92kO.js";import{n as w,r as T}from"./spatial-regression-solve-BI7Ti-Za.js";import{t as E}from"./pairwise-sum-wgsl-iErcC5Or.js";import{t as D}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as ee}from"./local-regression-pairs-wgsl-C5hbwSsM.js";import{rt as O}from"./dist-DkmyNt-b.js";import{i as k}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{t as te}from"./regression-output-dispatches-BS2cuspK.js";import{n as ne}from"./define-run-CmSjKmXo.js";import{n as re,o as ie}from"./text-fVlFSh6m.js";import{Hi as A}from"./entry-preview-BpX85BBF.js";import{_ as j,a as M,c as N,d as ae,f as P,l as F,o as I}from"./regression-Dh9q1Z7f.js";import{c as L,r as R}from"./probes-COAb6WT6.js";import{t as z}from"./kernel-Cm8qeQQI.js";function B(e){return Object.freeze({...e,...e.iteration?{iteration:Object.freeze({status:Object.freeze({...e.iteration.status})})}:{}})}function oe(e,t=2){return`
fn refineSURSolution_${e}(
  original: ptr<function, array<f32, ${e*e}>>,
  right: ptr<function, array<f32, ${e}>>,
  factor: ptr<function, array<f32, ${e*e}>>,
  scales: ptr<function, array<f32, ${e}>>,
  solution: ptr<function, array<f32, ${e}>>
) {
  for (var refinement = 0u; refinement < ${t}u; refinement++) {
    var correction: array<f32, ${e}>;
    for (var row = 0u; row < ${e}u; row++) {
      var remainder = vec2f((*right)[row], 0.0);
      for (var column = 0u; column < ${e}u; column++) {
        remainder = sub_fp64(remainder, mul_fp64(vec2f((*original)[row * ${e}u + column], 0.0), vec2f((*solution)[column], 0.0)));
      }
      correction[row] = (remainder.x + remainder.y) * (*scales)[row];
      if (!isFiniteBits(correction[row])) { return; }
    }
    choleskySolve_${e}(factor, &correction);
    for (var column = 0u; column < ${e}u; column++) {
      let corrected = sum_fp64(vec2f((*solution)[column], 0.0), mul_fp64(vec2f(correction[column], 0.0), vec2f((*scales)[column], 0.0)));
      correction[column] = corrected.x + corrected.y;
      if (!isFiniteBits(correction[column])) { return; }
    }
    for (var column = 0u; column < ${e}u; column++) { (*solution)[column] = correction[column]; }
  }
}
`}var V=2**-126,H=34028234663852886e22;function U(e={},t=new Float32Array(1)){let r=`getGPUSeeminglyUnrelatedRegressionParameterValues`,i=e.tolerance??1e-5;return s(r,Number.isFinite(Math.fround(i))&&Math.fround(i)>=V,`tolerance must round to a finite normal positive float32 in [${V}, ${H}]; values outside this range overflow or can become zero on the GPU; use CPUSeeminglyUnrelatedRegressionOperation for positive finite float64 tolerances outside this range`),n(r,`target.length`,t.length,1),t[0]=i,t}function W(e,t,n){let r=u(e,`${t}-parameters`,`float32`,1,O.STORAGE|O.COPY_DST);return{parameters:r,nodes:[{id:`${t}-upload-parameters`,type:`copy`,resources:[{buffer:r,usage:`copy-destination`}],workload:{operation:`GPUSeeminglyUnrelatedRegression`,commandCount:1,writeByteLength:n.byteLength},compile:({device:e})=>{let a=new i(e,{id:`${t}-parameter-source`,format:`float32`,length:1,values:n});return{encode:({commandEncoder:e,getBuffer:t})=>e.copyBufferToBuffer({sourceBuffer:a.buffer,destinationBuffer:t(r),size:4}),destroy:()=>a.destroy()}}}]}}function G(e,t,n){let r=e*(t+1),{tileRowCount:i,tileCount:a}=x(n),o=1+e*t,s=o+e,c=s+e*t,l=c+e*e,u=l+1,d=u+r,f=d+1,p=r*(r+1),m=f+a*p;return{tileRows:i,tileCount:a,meansStart:1,responsesStart:o,initialStart:s,precisionStart:c,errorScaleStart:l,centeredSolutionStart:u,runtimeZeroSlot:d,partialStart:f,partialStride:p,iterationStateStart:m,length:m+2}}function K(e,t,n){return G(e,t,n).length}function q(e,n,r){let{id:i,props:a}=n,o=a.output.iteration?.status.iterationCount,s=a.equationCount,c=a.predictorCount,l=a.rowCount;t(i,`equationCount`,s,4),t(i,`predictorCount`,c,7),t(i,`system coefficients`,s*(c+1),16),t(i,`SUR tileCount`,x(l).tileCount,S);let _=c+1,v=s*_,{tileRows:y,tileCount:b,meansStart:C,responsesStart:O,initialStart:k,precisionStart:te,errorScaleStart:ne,centeredSolutionStart:re,runtimeZeroSlot:ie,partialStart:A,partialStride:j,iterationStateStart:M,length:N}=G(s,c,l),ae=u(e,`${i}-statistics`,`float32`,N),P=a.iteration&&!a.parameters?W(e,i,Float32Array.of(a.iteration.tolerance??1e-5)):void 0,F=a.parameters??P?.parameters,I=F?[{name:`parameters`,view:F,type:`f32`,access:`read`}]:[],L=a.iteration&&r?{previous:u(e,`${i}-convergence-previous`,`float32`,v),disabled:W(e,`${i}-convergence-disabled`,Float32Array.of(0))}:void 0,R=a.iteration?Array.from({length:a.iteration.maximumIterations},(t,n)=>f(e,{id:`${i}-iteration-dispatch-${n+1}`,operation:`GPUSeeminglyUnrelatedRegression`,shapes:[[b*s*s,64],[1,64],[b*v,64],[1,64]]})):[],z=R[0],B={name:`scratch`,view:ae,type:`f32`,access:`read_write`},V={name:`status`,view:a.output.status,type:`u32`,access:`read_write`},H={name:`coefficients`,view:a.output.coefficients,type:`f32`,access:`read_write`},U={name:`covariance`,view:a.output.covariance,type:`f32`,access:`read_write`},K={name:`residualCovariance`,view:a.output.residualCovariance,type:`f32`,access:`read_write`},q=[{name:`predictors`,view:a.predictors,type:`f32`,access:`read`},{name:`responses`,view:a.responses,type:`f32`,access:`read`},...a.mask?[{name:`mask`,view:a.mask,type:`u32`,access:`read`}]:[],...a.initialResiduals?[{name:`initialResiduals`,view:a.initialResiduals,type:`f32`,access:`read`}]:[]],J=`${h}
${g}
${D}
const MEANS_START: u32 = ${C}u;
const RESPONSES_START: u32 = ${O}u;
const INITIAL_START: u32 = ${k}u;
const PRECISION_START: u32 = ${te}u;
const ERROR_SCALE_START: u32 = ${ne}u;
const CENTERED_SOLUTION_START: u32 = ${re}u;
const RUNTIME_ZERO_SLOT: u32 = ${ie}u;
const PARTIAL_START: u32 = ${A}u;
const PARTIAL_STRIDE: u32 = ${j}u;
const ITERATION_COUNT: u32 = ${M}u;
const ITERATION_ACTIVE: u32 = ${M+1}u;
// Fixed pairwise sum over the tiles (a float compensation is folded away by the shader compiler).
fn sumPartials(slot: u32) -> f32 {
  ${E({count:`${b}u`,name:`total`,term:`scratch[scratchOffset + PARTIAL_START + totalItem * PARTIAL_STRIDE + slot]`})}
  return total;
}`,Y=`${J}
fn included(row: u32) -> bool {
  ${a.mask?`if (mask[maskOffset + row] == 0u) { return false; }`:``}
  for (var equation = 0u; equation < ${s}u; equation++) {
    ${a.initialResiduals?`if (!isFiniteBits(initialResiduals[initialResidualsOffset + equation * ${l}u + row])) { return false; }`:``}
    if (!isFiniteBits(responses[responsesOffset + equation * ${l}u + row])) { return false; }
    for (var column = 0u; column < ${c}u; column++) {
      if (!isFiniteBits(predictors[predictorsOffset + (equation * ${l}u + row) * ${c}u + column])) { return false; }
    }
  }
  return true;
}
fn predictor(row: u32, equation: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return getRoundedDifference(
    predictors[predictorsOffset + (equation * ${l}u + row) * ${c}u + column - 1u],
    scratch[scratchOffset + MEANS_START + equation * ${c}u + column - 1u],
    bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]));
}
fn residual(row: u32, equation: u32) -> f32 {
  ${a.iteration?`if (scratch[scratchOffset + ITERATION_COUNT] > 0.0) {
    var value = getRoundedDifference(responses[responsesOffset + equation * ${l}u + row],
      scratch[scratchOffset + RESPONSES_START + equation],
      bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]));
    var magnitude = abs(value) + abs(scratch[scratchOffset + CENTERED_SOLUTION_START + equation * ${_}u]);
    value -= scratch[scratchOffset + CENTERED_SOLUTION_START + equation * ${_}u];
    for (var column = 0u; column < ${c}u; column++) {
      let term = predictor(row, equation, column + 1u) * scratch[scratchOffset + CENTERED_SOLUTION_START + equation * ${_}u + column + 1u];
      value -= term;
      magnitude += abs(term);
    }
    return select(value, 0.0, abs(value) <= f32(${_}u) * 9.5367431640625e-7 * magnitude);
  }`:``}
  ${a.initialResiduals?`return initialResiduals[initialResidualsOffset + equation * ${l}u + row];`:`
  var value = getRoundedDifference(responses[responsesOffset + equation * ${l}u + row],
    scratch[scratchOffset + RESPONSES_START + equation],
    bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]));
  var magnitude = abs(value);
  for (var column = 0u; column < ${c}u; column++) {
    let term = predictor(row, equation, column + 1u) * scratch[scratchOffset + INITIAL_START + equation * ${c}u + column];
    value -= term;
    magnitude += abs(term);
  }
  return select(value, 0.0, abs(value) <= f32(${_}u) * 9.5367431640625e-7 * magnitude);`}
}`,X=`${J}\n${m}\n${[...new Set([c,s,v])].map(e=>`${w(e)}\n${T(e)}`).join(`
`)}`,Z=(t,n,r,a,o,s)=>p(e,{id:`${i}-${t}`,operation:`GPUSeeminglyUnrelatedRegression`,variant:t,invocationCount:n,workgroupSize:64,modules:t.endsWith(`solve-gls`)?[d]:void 0,bindings:r,declarations:a,body:o,...s});return[...P?.nodes??[],...L?.disabled.nodes??[],...Array.from({length:Math.ceil(R.length/8)},(e,t)=>{let n=R.slice(t*8,t*8+8);return Z(`initialize-gates-${t}`,1,n.map((e,t)=>({...e.binding,name:`dispatch${t}`})),``,n.map((e,t)=>`for (var entry = 0u; entry < 12u; entry++) { dispatch${t}[dispatch${t}Offset + entry] = 0u; }`).join(`
`))}),Z(`tile-means`,b,[...q,B],Y,`
var count = 0u;
var means: array<f32, ${v}>;
for (var row = index * ${y}u; row < min((index + 1u) * ${y}u, ${l}u); row++) {
  if (!included(row)) { continue; }
  count++;
  for (var equation = 0u; equation < ${s}u; equation++) {
    let responseSlot = ${s*c}u + equation;
    means[responseSlot] += (responses[responsesOffset + equation * ${l}u + row] - means[responseSlot]) / f32(count);
    for (var column = 0u; column < ${c}u; column++) {
      let slot = equation * ${c}u + column;
      means[slot] += (predictors[predictorsOffset + (equation * ${l}u + row) * ${c}u + column] - means[slot]) / f32(count);
    }
  }
}
let start = scratchOffset + PARTIAL_START + index * PARTIAL_STRIDE;
scratch[start] = f32(count);
for (var slot = 0u; slot < ${v}u; slot++) { scratch[start + 1u + slot] = means[slot]; }
`),Z(`merge-means`,1,[B,V,H,U,K,...z?[z.binding]:[],...I],J,`
status[statusOffset] = 1u;
scratch[scratchOffset + ITERATION_COUNT] = 0.0;
scratch[scratchOffset + ITERATION_ACTIVE] = 1.0;
${z?.disarmWGSL??``}
scratch[scratchOffset + RUNTIME_ZERO_SLOT] = 0.0;
for (var slot = 0u; slot < ${v}u; slot++) { coefficients[coefficientsOffset + slot] = getNaN(); }
for (var slot = 0u; slot < ${v*v}u; slot++) { covariance[covarianceOffset + slot] = getNaN(); }
for (var slot = 0u; slot < ${s*s}u; slot++) { residualCovariance[residualCovarianceOffset + slot] = getNaN(); }
var count = 0u;
var means: array<f32, ${v}>;
for (var tile = 0u; tile < ${b}u; tile++) {
  let start = scratchOffset + PARTIAL_START + tile * PARTIAL_STRIDE;
  let tileCount = u32(scratch[start]);
  if (tileCount == 0u) { continue; }
  count += tileCount;
  for (var slot = 0u; slot < ${v}u; slot++) {
    means[slot] += (scratch[start + 1u + slot] - means[slot]) * (f32(tileCount) / f32(count));
  }
}
scratch[scratchOffset] = f32(count);
for (var slot = 0u; slot < ${v}u; slot++) { scratch[scratchOffset + MEANS_START + slot] = means[slot]; }
if (count > ${Math.max(_,s)}u) { status[statusOffset] = 0u; }
${F?`if (!isFiniteBits(parameters[parametersOffset]) || parameters[parametersOffset] < 1.1754943508222875e-38) { status[statusOffset] = 5u; }`:``}
${z?`if (status[statusOffset] == 0u) { ${z.armWGSL} }`:``}
`),Z(`tile-ols`,b*s,[...q,B,V],Y,`
if (status[statusOffset] != 0u) { return; }
let tile = index / ${s}u;
let equation = index % ${s}u;
var normal: array<f32, ${c*c}>;
var right: array<f32, ${c}>;
for (var row = tile * ${y}u; row < min((tile + 1u) * ${y}u, ${l}u); row++) {
  if (!included(row)) { continue; }
  let response = responses[responsesOffset + equation * ${l}u + row] - scratch[scratchOffset + RESPONSES_START + equation];
  for (var first = 0u; first < ${c}u; first++) {
    let value = predictor(row, equation, first + 1u);
    right[first] += value * response;
    for (var second = 0u; second < ${c}u; second++) { normal[first * ${c}u + second] += value * predictor(row, equation, second + 1u); }
  }
}
let start = scratchOffset + PARTIAL_START + tile * PARTIAL_STRIDE + equation * ${c*(c+1)}u;
for (var slot = 0u; slot < ${c*c}u; slot++) { scratch[start + slot] = normal[slot]; }
for (var slot = 0u; slot < ${c}u; slot++) { scratch[start + ${c*c}u + slot] = right[slot]; }
`),Z(`solve-ols`,1,[B,V],`${X}${r&&c===1?`\n${ee}`:``}`,`
if (status[statusOffset] != 0u) { return; }
for (var equation = 0u; equation < ${s}u; equation++) {
var normal: array<f32, ${c*c}>;
var right: array<f32, ${c}>;
var scales: array<f32, ${c}>;
let start = equation * ${c*(c+1)}u;
for (var slot = 0u; slot < ${c*c}u; slot++) { normal[slot] = sumPartials(start + slot); }
for (var slot = 0u; slot < ${c}u; slot++) { right[slot] = sumPartials(start + ${c*c}u + slot); }
${r&&c===1?`// Correct the scalar quotient by its remainder. An inaccurate reciprocal can
// move a representable slope by an ulp before GLS restores its intercept.
let variance = normal[0];
if (variance >= 1.1754943508222875e-38 && variance <= 8.507059173023462e37) {
  let slope = divideRegressionPair(vec2f(right[0], 0.0), vec2f(variance, 0.0)).x;
  if (isFiniteBits(slope)) { scratch[scratchOffset + INITIAL_START + equation] = slope; continue; }
}`:``}
for(var column=0u;column<${c}u;column++){let diagonal=normal[column*${c+1}u];if(!(diagonal>0.0)){status[statusOffset]=2u;return;}scales[column]=inverseSqrt(diagonal);right[column]*=scales[column];}
for(var first=0u;first<${c}u;first++){for(var second=0u;second<${c}u;second++){normal[first*${c}u+second]*=scales[first]*scales[second];}}
if(!choleskyFactorLimited_${c}(&normal)){status[statusOffset]=2u;return;}choleskySolve_${c}(&normal,&right);for(var column=0u;column<${c}u;column++){scratch[scratchOffset+INITIAL_START+equation*${c}u+column]=right[column]*scales[column];}}

`),...Array.from({length:a.iteration?.maximumIterations??1},(e,t)=>{let n=(e,n,i,o,s)=>{let u=e===`tile-error-covariance`?0:e===`solve-error-covariance`?1:e===`tile-gls`?2:3,d=e===`solve-gls`?R[t+1]:void 0,f=Z(a.iteration?`iteration-${t+1}-${e}`:e,n,[...i.map(t=>L&&e===`solve-gls`&&t.name===`parameters`?{...t,view:L.disabled.parameters}:t),...d?[d.binding]:[]],o,`${a.iteration?`if (scratch[scratchOffset + ITERATION_ACTIVE] == 0.0 || status[statusOffset] != 0u) { return; }`:``}\n${s}`,R[t]?.getGate(u));if(!L||!r||e!==`solve-gls`)return f;let p=[H,B,{name:`origins`,view:r.predictors,type:`f32`,access:`read`},{name:`spatialParameters`,view:r.parameters,type:`f32`,access:`read`},{name:`previous`,view:L.previous,type:`f32`,access:`read_write`}],m=`${J}
fn comparisonCoefficient(slot: u32) -> f32 {
 var value = coefficients[coefficientsOffset + slot];
 if (slot % ${_}u == 0u) {
  let equation = slot / ${_}u;
  ${Array.from({length:c},(e,t)=>`value = getRoundedDifference(value, (1.0 - spatialParameters[spatialParametersOffset + equation]) * origins[originsOffset + equation * ${l*c}u + ${t}u] * coefficients[coefficientsOffset + slot + ${t+1}u], bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]));`).join(`
`)}
 }
 return value;
}`;return[Z(`iteration-${t+1}-capture-convergence`,v,p,m,`previous[previousOffset + index] = comparisonCoefficient(index);`,R[t]?.getGate(3)),f,Z(`iteration-${t+1}-finish-convergence`,1,[...p,V,...I,...d?[d.binding]:[]],m,`if (scratch[scratchOffset + ITERATION_COUNT] <= 1.0 || (status[statusOffset] != 0u && status[statusOffset] != 4u)) { return; }
var largestChange = 0.0;
${Array.from({length:v},(e,t)=>`largestChange = max(largestChange, abs(comparisonCoefficient(${t}u) - previous[previousOffset + ${t}u]) / max(1.0, abs(previous[previousOffset + ${t}u])));`).join(`
`)}
if (largestChange < parameters[parametersOffset]) {
 status[statusOffset] = 0u; scratch[scratchOffset + ITERATION_ACTIVE] = 0.0;
 ${d?.disarmWGSL??``}
}`,R[t]?.getGate(3))]};return[n(`tile-error-covariance`,b*s*s,[...q,B,V],Y,`
if (status[statusOffset] != 0u) { return; }
let tile = index / ${s*s}u;
let slot = index % ${s*s}u;
var value = 0.0;
${r?`var unnormalized = 0.0; var rawFinite = true;`:``}
// Normalize during accumulation: the unnormalized sum can overflow for a finite covariance.
for (var row = tile * ${y}u; row < min((tile + 1u) * ${y}u, ${l}u); row++) {
  if (included(row)) {
    let first = residual(row, slot / ${s}u);
    let second = residual(row, slot % ${s}u);
    let product = first * second;
    ${r?`// The common divisor comes after the dot product on the spatial path. This
    // preserves cancelling products before dividing by a non-dyadic row count.
    unnormalized += getRoundedDifference(product, 0.0, bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]));
    rawFinite = rawFinite && isFiniteBits(product) && isFiniteBits(unnormalized);`:``}
    if (isFiniteBits(product)) {
      // Preserve the established rounding order whenever the product is representable.
      value += product / scratch[scratchOffset];
    } else {
      // A finite covariance can have an overflowing product before division by n.
      // Fix the quotient's bits before multiplying so fast math cannot regroup it.
      let normalizedFirst = getRoundedDifference(first / scratch[scratchOffset], 0.0,
        bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]));
      value += normalizedFirst * second;
    }
  }
}
${r?`if (rawFinite) { value = unnormalized / scratch[scratchOffset]; }`:``}
scratch[scratchOffset + PARTIAL_START + tile * PARTIAL_STRIDE + slot] = value;
`),n(`solve-error-covariance`,1,[B,V,K],X,`
if (status[statusOffset] != 0u) { return; }
var sigma: array<f32, ${s*s}>;
for (var slot = 0u; slot < ${s*s}u; slot++) { sigma[slot] = sumPartials(slot); }
for(var slot=0u;slot<${s*s}u;slot++){residualCovariance[residualCovarianceOffset+slot]=sigma[slot];}
// A common covariance scale cancels from coefficients and is restored to their covariance.
// Keep the precision and GLS products away from subnormal values for large error magnitudes.
var errorScale = 0.0;
for (var equation = 0u; equation < ${s}u; equation++) { errorScale = max(errorScale, sigma[equation * ${s+1}u]); }
if (!(errorScale > 0.0) || !isFiniteBits(errorScale)) { status[statusOffset] = 3u; return; }
scratch[scratchOffset + ERROR_SCALE_START] = errorScale;
for (var slot = 0u; slot < ${s*s}u; slot++) { sigma[slot] /= errorScale; }
if(!choleskyFactorLimited_${s}(&sigma)){status[statusOffset]=3u;return;}

for(var column=0u;column<${s}u;column++){var unit:array<f32,${s}>;unit[column]=1.0;choleskySolve_${s}(&sigma,&unit);for(var row=0u;row<${s}u;row++){scratch[scratchOffset+PRECISION_START+row*${s}u+column]=unit[row];}}

`),n(`tile-gls`,b*v,[...q,B,V],Y,`
if (status[statusOffset] != 0u) { return; }
let tile = index / ${v}u;
let first = index % ${v}u;
let equation = first / ${_}u;
${r?`var normal: array<f32, ${v}>;
var equationRight: array<f32, ${s}>;
let runtimeZero = bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]);
for (var row = tile * ${y}u; row < min((tile + 1u) * ${y}u, ${l}u); row++) {
  if (!included(row)) { continue; }
  let value = predictor(row, equation, first % ${_}u);
  for (var other = 0u; other < ${s}u; other++) {
    // Solve for the change from equation-wise OLS. Bringing the precision matrix into
    // each row product can bury a small cross-equation correction in rounded large terms.
    var residual = getRoundedDifference(responses[responsesOffset + other * ${l}u + row],
      scratch[scratchOffset + RESPONSES_START + other], runtimeZero);
    for (var column = 0u; column < ${c}u; column++) {
      residual = fma(-predictor(row, other, column + 1u),
        scratch[scratchOffset + INITIAL_START + other * ${c}u + column], residual);
    }
    equationRight[other] += value * residual;
  }
  for (var second = 0u; second < ${v}u; second++) {
    normal[second] += value * predictor(row, second / ${_}u, second % ${_}u);
  }
}
let start = scratchOffset + PARTIAL_START + tile * PARTIAL_STRIDE + first * ${v+1}u;
for (var second = 0u; second < ${v}u; second++) {
  scratch[start + second] = normal[second]
    * scratch[scratchOffset + PRECISION_START + equation * ${s}u + second / ${_}u];
}
var right = 0.0;
for (var other = 0u; other < ${s}u; other++) {
  right += scratch[scratchOffset + PRECISION_START + equation * ${s}u + other] * equationRight[other];
}
scratch[start + ${v}u] = right;`:`var normal: array<f32, ${v}>;
var right = 0.0;
for (var row = tile * ${y}u; row < min((tile + 1u) * ${y}u, ${l}u); row++) {
  if (!included(row)) { continue; }
  let value = predictor(row, equation, first % ${_}u);
  for (var other = 0u; other < ${s}u; other++) {
    right += scratch[scratchOffset + PRECISION_START + equation * ${s}u + other] * value
      * (responses[responsesOffset + other * ${l}u + row] - scratch[scratchOffset + RESPONSES_START + other]);
  }
  for (var second = 0u; second < ${v}u; second++) {
    normal[second] += scratch[scratchOffset + PRECISION_START + equation * ${s}u + second / ${_}u]
      * value * predictor(row, second / ${_}u, second % ${_}u);
  }
}
let start = scratchOffset + PARTIAL_START + tile * PARTIAL_STRIDE + first * ${v+1}u;
for (var second = 0u; second < ${v}u; second++) { scratch[start + second] = normal[second]; }
scratch[start + ${v}u] = right;`}
`),n(`solve-gls`,1,[B,V,H,U,...I],`${X}\n${oe(v,2)}`,`
if (status[statusOffset] != 0u) { return; }
${a.iteration?`var previous: array<f32, ${v}>;
for (var slot = 0u; slot < ${v}u; slot++) {
  if (scratch[scratchOffset + ITERATION_COUNT] > 0.0) { previous[slot] = coefficients[coefficientsOffset + slot]; }
  else {
    let equation = slot / ${_}u;
    let column = slot % ${_}u;
    if (column > 0u) { previous[slot] = scratch[scratchOffset + INITIAL_START + equation * ${c}u + column - 1u]; }
    else {
      previous[slot] = scratch[scratchOffset + RESPONSES_START + equation];
      for (var predictorColumn = 0u; predictorColumn < ${c}u; predictorColumn++) {
        previous[slot] -= scratch[scratchOffset + MEANS_START + equation * ${c}u + predictorColumn] * scratch[scratchOffset + INITIAL_START + equation * ${c}u + predictorColumn];
      }
    }
  }
}`:``}
var normal: array<f32, ${v*v}>;
var right: array<f32, ${v}>;
for (var first = 0u; first < ${v}u; first++) {
  right[first] = sumPartials(first * ${v+1}u + ${v}u);
  for (var second = 0u; second < ${v}u; second++) { normal[first * ${v}u + second] = sumPartials(first * ${v+1}u + second); }
}
// Keep the unscaled system: its residual can be evaluated in double-single precision.
var originalNormal: array<f32, ${v*v}>;
var originalRight: array<f32, ${v}>;
for (var slot = 0u; slot < ${v*v}u; slot++) { originalNormal[slot] = normal[slot]; }
for (var slot = 0u; slot < ${v}u; slot++) { originalRight[slot] = right[slot]; }
var scales:array<f32,${v}>;for(var column=0u;column<${v}u;column++){let diagonal=normal[column*${v+1}u];if(!(diagonal>0.0)){status[statusOffset]=2u;return;}scales[column]=inverseSqrt(diagonal);right[column]*=scales[column];}
for(var first=0u;first<${v}u;first++){for(var second=0u;second<${v}u;second++){normal[first*${v}u+second]*=scales[first]*scales[second];}}
if(!choleskyFactorLimited_${v}(&normal)){status[statusOffset]=2u;return;}choleskySolve_${v}(&normal,&right);
var solution: array<f32, ${v}>;
for (var slot = 0u; slot < ${v}u; slot++) { solution[slot] = right[slot] * scales[slot]; }
refineSURSolution_${v}(&originalNormal, &originalRight, &normal, &scales, &solution);
${r?`for (var equation = 0u; equation < ${s}u; equation++) {
  for (var column = 0u; column < ${c}u; column++) {
    solution[equation * ${_}u + column + 1u] +=
      scratch[scratchOffset + INITIAL_START + equation * ${c}u + column];
  }
}`:``}

for (var slot = 0u; slot < ${v}u; slot++) {
  scratch[scratchOffset + CENTERED_SOLUTION_START + slot] = solution[slot];
}
for(var equation=0u;equation<${s}u;equation++){var intercept=scratch[scratchOffset+RESPONSES_START+equation]+solution[equation*${_}u];for(var column=0u;column<${c}u;column++){let slot=equation*${_}u+column+1u;let coefficient=solution[slot];coefficients[coefficientsOffset+slot]=coefficient;intercept-=scratch[scratchOffset+MEANS_START+equation*${c}u+column]*coefficient;}coefficients[coefficientsOffset+equation*${_}u]=intercept;}
for(var targetColumn=0u;targetColumn<${v}u;targetColumn++){var transform:array<f32,${v}>;transform[targetColumn]=1.0;if(targetColumn%${_}u==0u){for(var column=0u;column<${c}u;column++){transform[targetColumn+column+1u]=-scratch[scratchOffset+MEANS_START+(targetColumn/${_}u)*${c}u+column];}}var covarianceRight: array<f32, ${v}>;for(var column=0u;column<${v}u;column++){covarianceRight[column]=transform[column];transform[column]*=scales[column];}choleskySolve_${v}(&normal,&transform);for(var column=0u;column<${v}u;column++){transform[column]*=scales[column];}
refineSURSolution_${v}(&originalNormal, &covarianceRight, &normal, &scales, &transform);
for(var destination=0u;destination<${v}u;destination++){var value=transform[destination];if(destination%${_}u==0u){for(var column=0u;column<${c}u;column++){value-=scratch[scratchOffset+MEANS_START+(destination/${_}u)*${c}u+column]*transform[destination+column+1u];}}covariance[covarianceOffset+destination*${v}u+targetColumn]=value*scratch[scratchOffset+ERROR_SCALE_START];}}
scratch[scratchOffset + ITERATION_COUNT] += 1.0;
${a.iteration?`var largestChange = 0.0;
for (var slot = 0u; slot < ${v}u; slot++) {
  largestChange = max(largestChange, abs(coefficients[coefficientsOffset + slot] - previous[slot]) / max(1.0, abs(previous[slot])));
}
if (${a.initialResiduals?`scratch[scratchOffset + ITERATION_COUNT] > 1.0 && `:``}largestChange < parameters[parametersOffset]) {
  scratch[scratchOffset + ITERATION_ACTIVE] = 0.0;
} ${t+1===a.iteration.maximumIterations?`else { status[statusOffset] = 4u; scratch[scratchOffset + ITERATION_ACTIVE] = 0.0; }`:`else { ${R[t+1]?.armWGSL??``} }`}`:``}

`)]}).flat(2),...a.iteration||o?[Z(`publish-iteration`,1,[B,...a.iteration?[V,H,U,K]:[],...o?[{name:`iterationCount`,view:o,type:`u32`,access:`read_write`}]:[]],J,`${o?`iterationCount[iterationCountOffset] = u32(scratch[scratchOffset + ITERATION_COUNT]);`:``}
${a.iteration?`if (status[statusOffset] != 0u && status[statusOffset] != 4u) {
  for (var slot = 0u; slot < ${v}u; slot++) { coefficients[coefficientsOffset + slot] = getNaN(); }
  for (var slot = 0u; slot < ${v*v}u; slot++) { covariance[covarianceOffset + slot] = getNaN(); }
  for (var slot = 0u; slot < ${s*s}u; slot++) { residualCovariance[residualCovarianceOffset + slot] = getNaN(); }
}`:``}`)]:[],Z(`residuals`,l*s,[...q,B,V,{name:`residuals`,view:a.output.residuals,type:`f32`,access:`read_write`}],Y,`
let equation = index / ${l}u;
let row = index % ${l}u;
var value = getNaN();
if ((status[statusOffset] == 0u ${a.iteration?`|| status[statusOffset] == 4u`:``}) && included(row)) {
  // The raw intercept can lose the small centered intercept when predictor means are large.
  // Predict from the centered fit, rounding the first difference before subtracting small terms.
  value = getRoundedDifference(responses[responsesOffset + index],
    scratch[scratchOffset + RESPONSES_START + equation],
    bitcast<u32>(scratch[scratchOffset + RUNTIME_ZERO_SLOT]));
  value -= scratch[scratchOffset + CENTERED_SOLUTION_START + equation * ${_}u];
  for (var column = 0u; column < ${c}u; column++) {
    value -= predictor(row, equation, column + 1u)
      * scratch[scratchOffset + CENTERED_SOLUTION_START + equation * ${_}u + column + 1u];
  }
}
residuals[residualsOffset + index] = value;
`)]}function J(e,t,n){let{tileCount:r}=x(e),i=n+1,a=t*i,o=i*i+i+1;return{..._(e,n),"SUR filtered predictors":t*e*n,"SUR filtered responses/residuals":t*e,"SUR centered responses":t*e,"SUR centered predictors":t*e*n,"SUR filtered coefficients":a,"SUR convergence previous coefficients":a,"SUR convergence disabled tolerance":1,"SUR filtered covariance":a*a,"SUR unfiltered equation":e*(n+2),"SUR statistics scratch":K(t,n,e),"SUR weight partials":r,"SUR GM table":(n+2)*4,"SUR GM summary":13,"SUR OLS summary":22,"SUR GM workspace":n+4+i+18,"SUR GM mean partials":r*i,"SUR GM moment partials":r*14,"SUR GM moments":14,"SUR GM residual lag":2*e,"SUR GM filtered partials":r*o,"SUR GM filtered moments":o,"SUR GM residual partials":r*5,"SUR GM residual totals":5}}function Y(e,t){let{id:n,props:r}=t,i=r.spatial,a=r.rowCount,o=r.equationCount,s=r.predictorCount,c=s+1,l=o*c,d=(t,r,i)=>u(e,`${n}-${t}`,r,i),f=(t,n,r)=>e.createDataView(t.buffer,{format:t.format,byteOffset:t.byteOffset+n*4,length:r}),m=d(`filtered-predictors`,`float32`,o*a*s),_=d(`filtered-responses`,`float32`,o*a),b=d(`centered-predictors`,`float32`,o*a*s),x=d(`centered-responses`,`float32`,o*a),S=d(`filtered-residuals`,`float32`,o*a),C=d(`filtered-coefficients`,`float32`,l),w=d(`filtered-covariance`,`float32`,l*l),T=d(`invalid-weights`,`float32`,1),E=d(`normalized-weights`,`float32`,i.weights.weights.length),ee={...i.weights,weights:E},O=X(e,{id:n,weights:i.weights,rowCount:a,output:T});O.push(p(e,{id:`${n}-normalize-weights`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`normalize-accepted-rows`,invocationCount:a,bindings:[{name:`offsets`,view:i.weights.offsets,type:`u32`,access:`read`},{name:`sourceWeights`,view:i.weights.weights,type:`f32`,access:`read`},{name:`normalizedWeights`,view:E,type:`f32`,access:`read_write`}],body:`let begin = min(offsets[offsetsOffset + index], ${i.weights.weights.length}u);
let end = min(offsets[offsetsOffset + index + 1u], ${i.weights.weights.length}u);
var total = 0.0;
for (var slot = begin; slot < end; slot++) { total += sourceWeights[sourceWeightsOffset + slot]; }
let divisor = select(1.0, total, total > 0.0);
for (var slot = begin; slot < end; slot++) { normalizedWeights[normalizedWeightsOffset + slot] = sourceWeights[sourceWeightsOffset + slot] / divisor; }`})),O.push(p(e,{id:`${n}-center-responses`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`shift-spatial-responses`,invocationCount:o*a,bindings:[{name:`responses`,view:r.responses,type:`f32`,access:`read`},{name:`centeredResponses`,view:x,type:`f32`,access:`read_write`}],declarations:g,body:`let origin = responses[responsesOffset + (index / ${a}u) * ${a}u];
centeredResponses[centeredResponsesOffset + index] = responses[responsesOffset + index] - select(0.0, origin, isFiniteBits(origin));`})),O.push(p(e,{id:`${n}-center-predictors`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`shift-spatial-predictors`,invocationCount:o*a*s,bindings:[{name:`predictors`,view:r.predictors,type:`f32`,access:`read`},{name:`invalidWeights`,view:T,type:`f32`,access:`read`},{name:`centered`,view:b,type:`f32`,access:`read_write`}],declarations:D,body:`let equation = index / ${a*s}u;
let column = index % ${s}u;
centered[centeredOffset + index] = getRoundedDifference(predictors[predictorsOffset + index], predictors[predictorsOffset + equation * ${a*s}u + column], bitcast<u32>(invalidWeights[invalidWeightsOffset]));`}));for(let t=0;t<o;t++){let r=f(b,t*a*s,a*s),o=f(x,t*a,a),l=d(`initial-residuals-${t}`,`float32`,a);O.push(...new v({id:`${n}-ols-${t}`,predictors:r,response:o,predictorCount:s,output:{coefficients:d(`ols-coefficients-${t}`,`float32`,c),standardErrors:d(`ols-errors-${t}`,`float32`,c),tStatistics:d(`ols-tests-${t}`,`float32`,c),summary:d(`ols-summary-${t}`,`float32`,22),status:{code:d(`ols-status-${t}`,`uint32`,1)},residuals:l}}).getCommandNodes(e,!0));let u=d(`gm-table-${t}`,`float32`,(s+2)*4),C=f(i.output.status,t,1);O.push(...new y({id:`${n}-gm-${t}`,predictors:r,response:o,predictorCount:s,weights:ee,estimator:`kelejian-prucha`,output:{table:u,summary:d(`gm-summary-${t}`,`float32`,13),status:{code:C}}}).getCommandNodes(e,!0)),O.push(p(e,{id:`${n}-parameter-${t}`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`spatial-error-parameter`,invocationCount:1,bindings:[{name:`invalidWeights`,view:T,type:`f32`,access:`read`},{name:`table`,view:u,type:`f32`,access:`read`},{name:`status`,view:C,type:`u32`,access:`read_write`},{name:`parameters`,view:f(i.output.parameters,t,1),type:`f32`,access:`read_write`}],declarations:`${h}\n${g}`,body:`parameters[parametersOffset] = getNaN();
if (invalidWeights[invalidWeightsOffset] != 0.0) { status[statusOffset] = 4u; return; }
if (status[statusOffset] == 0u) { parameters[parametersOffset] = table[tableOffset + ${c*4}u]; }`}));let w=d(`unfiltered-${t}`,`float32`,a*(s+2));O.push(p(e,{id:`${n}-pack-${t}`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`pack-spatial-system`,invocationCount:a,bindings:[{name:`predictors`,view:r,type:`f32`,access:`read`},{name:`response`,view:o,type:`f32`,access:`read`},{name:`residuals`,view:l,type:`f32`,access:`read`},{name:`packed`,view:w,type:`f32`,access:`read_write`}],body:`packed[packedOffset + index * ${s+2}u] = response[responseOffset + index] - response[responseOffset]; packed[packedOffset + index * ${s+2}u + 1u] = residuals[residualsOffset + index]; for (var column = 0u; column < ${s}u; column++) { packed[packedOffset + index * ${s+2}u + column + 2u] = predictors[predictorsOffset + index * ${s}u + column]; }`})),O.push(p(e,{id:`${n}-filter-${t}`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`spatial-error-filter`,invocationCount:a,bindings:[{name:`offsets`,view:i.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:i.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:E,type:`f32`,access:`read`},{name:`packed`,view:w,type:`f32`,access:`read`},{name:`parameter`,view:f(i.output.parameters,t,1),type:`f32`,access:`read`},{name:`predictors`,view:f(m,t*a*s,a*s),type:`f32`,access:`read_write`},{name:`response`,view:f(_,t*a,a),type:`f32`,access:`read_write`},{name:`residuals`,view:f(S,t*a,a),type:`f32`,access:`read_write`}],declarations:`${h}\n${g}`,body:`let parameterValue = parameter[parameterOffset];
let runtimeZero = offsets[offsetsOffset];  // Zero for every admitted spatial SUR graph.
for (var column = 0u; column < ${s+2}u; column++) {
  var lag = 0.0;
  for (var slot = offsets[offsetsOffset + index]; slot < min(offsets[offsetsOffset + index + 1u], ${i.weights.neighbors.length}u); slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor < ${a}u) { lag += weights[weightsOffset + slot] * packed[packedOffset + neighbor * ${s+2}u + column]; }
  }
  let original = packed[packedOffset + index * ${s+2}u + column];
  // Keep the lag dot product separate from the update to the original value.
  let roundedLag = bitcast<f32>(bitcast<u32>(lag) ^ runtimeZero);
  let value = select(getNaN(), fma(-parameterValue, roundedLag, original), isFiniteBits(parameterValue));
  if (column == 0u) { response[responseOffset + index] = value; }
  else if (column == 1u) { residuals[residualsOffset + index] = value; }
  else { predictors[predictorsOffset + index * ${s}u + column - 2u] = value; }
}`}))}return O.push(...new le({id:`${n}-filtered-system`,predictors:m,responses:_,initialResiduals:S,equationCount:o,predictorCount:s,rowCount:a,iteration:r.iteration,parameters:r.parameters,output:{coefficients:C,covariance:w,residualCovariance:r.output.residualCovariance,residuals:d(`filtered-final-residuals`,`float32`,a*o),status:r.output.status,iteration:r.output.iteration}}).getCommandNodes(e,{predictors:r.predictors,parameters:i.output.parameters})),O.push(p(e,{id:`${n}-unfilter-coefficients`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`restore-spatial-intercepts`,invocationCount:l*l,bindings:[{name:`parameters`,view:i.output.parameters,type:`f32`,access:`read`},{name:`responses`,view:r.responses,type:`f32`,access:`read`},{name:`predictors`,view:r.predictors,type:`f32`,access:`read`},{name:`sourceCoefficients`,view:C,type:`f32`,access:`read`},{name:`sourceCovariance`,view:w,type:`f32`,access:`read`},{name:`coefficients`,view:r.output.coefficients,type:`f32`,access:`read_write`},{name:`covariance`,view:r.output.covariance,type:`f32`,access:`read_write`},{name:`invalidWeights`,view:T,type:`f32`,access:`read`}],declarations:D,body:`let first = index / ${l}u; let second = index % ${l}u;
let firstEquation = first / ${c}u; let secondEquation = second / ${c}u;
let firstColumn = first % ${c}u; let secondColumn = second % ${c}u;
// Each equation has A[0,:] = [1/(1-lambda), -xOrigin], identity slope rows.
var transformed = 0.0;
for (var left = 0u; left < ${c}u; left++) {
 var leftFactor = select(0.0, 1.0, left == firstColumn);
 if (firstColumn == 0u) { if (left == 0u) { leftFactor = 1.0 / (1.0 - parameters[parametersOffset + firstEquation]); } else { leftFactor = -predictors[predictorsOffset + firstEquation * ${a*s}u + left - 1u]; } }
 for (var right = 0u; right < ${c}u; right++) {
  var rightFactor = select(0.0, 1.0, right == secondColumn);
  if (secondColumn == 0u) { if (right == 0u) { rightFactor = 1.0 / (1.0 - parameters[parametersOffset + secondEquation]); } else { rightFactor = -predictors[predictorsOffset + secondEquation * ${a*s}u + right - 1u]; } }
  transformed += leftFactor * sourceCovariance[sourceCovarianceOffset + (firstEquation * ${c}u + left) * ${l}u + secondEquation * ${c}u + right] * rightFactor;
 }
}
covariance[covarianceOffset + index] = transformed;
if (index < ${l}u) {
 let equation = index / ${c}u;
 var value = sourceCoefficients[sourceCoefficientsOffset + index];
 if (index % ${c}u == 0u) {
  let centeredIntercept = value / (1.0 - parameters[parametersOffset + equation]);
  var originDifference = responses[responsesOffset + equation * ${a}u];
  for (var column = 0u; column < ${s}u; column++) {
    originDifference = getRoundedDifference(originDifference, predictors[predictorsOffset + equation * ${a*s}u + column] * sourceCoefficients[sourceCoefficientsOffset + index + column + 1u], bitcast<u32>(invalidWeights[invalidWeightsOffset]));
  }
  value = originDifference + centeredIntercept;
 }
 coefficients[coefficientsOffset + index] = value;
}`})),O.push(p(e,{id:`${n}-residuals`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`structural-spatial-residuals`,invocationCount:o*a,bindings:[{name:`predictors`,view:b,type:`f32`,access:`read`},{name:`responses`,view:r.responses,type:`f32`,access:`read`},{name:`coefficients`,view:C,type:`f32`,access:`read`},{name:`parameters`,view:i.output.parameters,type:`f32`,access:`read`},{name:`invalidWeights`,view:T,type:`f32`,access:`read`},{name:`residuals`,view:r.output.residuals,type:`f32`,access:`read_write`}],declarations:D,body:`let equation = index / ${a}u; var residual = getRoundedDifference(responses[responsesOffset + index], responses[responsesOffset + equation * ${a}u], bitcast<u32>(invalidWeights[invalidWeightsOffset])); residual -= coefficients[coefficientsOffset + equation * ${c}u] / (1.0 - parameters[parametersOffset + equation]); for (var column = 0u; column < ${s}u; column++) { residual -= predictors[predictorsOffset + index * ${s}u + column] * coefficients[coefficientsOffset + equation * ${c}u + column + 1u]; } residuals[residualsOffset + index] = residual;`})),O}function X(t,n){c(t,n.id,{offsets:n.weights.offsets,neighbors:n.weights.neighbors,weights:n.weights.weights,overflow:n.weights.status?.overflow,candidateOverflow:n.weights.status?.candidateOverflow,output:n.output});let r=x(n.rowCount);return e(t.device,n.id,`weightValidationPartial`,r.tileCount*4,`reduce rowCount`),b(t,{id:`${n.id}-validate-weights`,operation:`GPUSeeminglyUnrelatedRegression`,variant:`validate-spatial-weights`,rowCount:n.rowCount,layout:r,sumCount:0,maximumCount:1,partial:u(t,`${n.id}-weight-validation-partial`,`float32`,r.tileCount),output:n.output,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.weights.weights,type:`f32`,access:`read`},...n.weights.status?.overflow?[{name:`overflow`,view:n.weights.status.overflow,type:`u32`,access:`read`}]:[],...n.weights.status?.candidateOverflow?[{name:`candidateOverflow`,view:n.weights.status.candidateOverflow,type:`u32`,access:`read`}]:[]],declarations:`${g}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  ${n.weights.status?.overflow?`if (overflow[overflowOffset] != 0u) { (*terms)[0] = 1.0; return; }`:``}
  ${n.weights.status?.candidateOverflow?`if (candidateOverflow[candidateOverflowOffset] != 0u) { (*terms)[0] = 1.0; return; }`:``}
  let begin = offsets[offsetsOffset + row];
  let end = offsets[offsetsOffset + row + 1u];
  if (row == 0u && begin != 0u) { (*terms)[0] = 1.0; return; }
  if (end < begin || end > ${n.weights.neighbors.length}u) { (*terms)[0] = 1.0; return; }
  var total = 0.0;
  for (var slot = begin; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let weight = weights[weightsOffset + slot];
    if (neighbor >= ROW_COUNT || neighbor == row || !isFiniteBits(weight) || weight < 0.0 || (slot > begin && neighbors[neighborsOffset + slot - 1u] >= neighbor)) { (*terms)[0] = 1.0; return; }
    total += weight;
  }
  if (abs(total - 1.0) > 1e-5) { (*terms)[0] = 1.0; }
}`})}var Z=C,se=C,ce=256,le=class{id;props;estimatedCommandNodeCount;constructor(e){this.id=e.id??`seemingly-unrelated-regression`,this.props={...e,iteration:e.iteration?{...e.iteration}:void 0,output:B(e.output),spatial:e.spatial?{...e.spatial,weights:{...e.spatial.weights,status:e.spatial.weights.status?{...e.spatial.weights.status}:void 0},output:{...e.spatial.output}}:void 0},e=this.props;let{iteration:t,...i}=e.output,c={...i,iterationCount:t?.status.iterationCount},u=e.equationCount,d=e.predictorCount,f=e.rowCount,p=u*(d+1);if(e.iteration&&(s(this.id,Number.isFinite(e.iteration.tolerance??1e-5)&&(e.iteration.tolerance??1e-5)>0,`iteration.tolerance must be a positive finite JavaScript number`),n(this.id,`iteration.maximumIterations`,e.iteration.maximumIterations,1,256),!e.parameters))try{U(e.iteration)}catch(e){throw Error(`${this.id} iteration.${e.message.replace(`getGPUSeeminglyUnrelatedRegressionParameterValues `,``)}`)}if(s(this.id,!e.parameters||!!e.iteration,`parameters requires iteration; omit parameters for one-step SUR`),this.estimatedCommandNodeCount=5+(e.spatial&&e.iteration?1+2*e.iteration.maximumIterations:0)+4*(e.iteration?.maximumIterations??1)+(e.iteration?Math.ceil(e.iteration.maximumIterations/8):0)+(e.iteration&&!e.parameters?1:0)+(e.iteration||e.output.iteration?.status.iterationCount?1:0)+(e.spatial?6+u*ce:0),a(this.id,this.estimatedCommandNodeCount),e.spatial){if(e.mask||e.initialResiduals||l(this.id,e.spatial.weights)!==f||e.spatial.output.parameters.length!==u||e.spatial.output.status.length!==u)throw Error(`${this.id}: spatial SUR requires complete aligned observations and equation outputs`);r(e.spatial.output.parameters,[`float32`],this.id),r(e.spatial.output.status,[`uint32`],this.id),o(this.id,[...Object.values(c),...Object.values(e.spatial.output)],[e.predictors,e.responses,e.spatial.weights.offsets,e.spatial.weights.neighbors,e.spatial.weights.weights,e.spatial.weights.status?.overflow,e.spatial.weights.status?.candidateOverflow])}n(this.id,`equationCount`,u,2,4),n(this.id,`predictorCount`,d,1,7),n(this.id,`system coefficients`,p,1,16),n(this.id,`rowCount`,f,1,e.spatial?se:Z);for(let[t,n,i]of[[e.predictors,`float32`,u*f*d],[e.responses,`float32`,u*f],[e.mask,`uint32`,f],[e.initialResiduals,`float32`,f*u],[e.parameters,`float32`,1],[e.output.coefficients,`float32`,p],[e.output.covariance,`float32`,p*p],[e.output.residualCovariance,`float32`,u*u],[e.output.residuals,`float32`,u*f],[e.output.status,`uint32`,1],[e.output.iteration?.status.iterationCount,`uint32`,1]])if(t&&(r(t,[n],this.id),t.length!==i))throw Error(`${this.id}: shape mismatch`);te(this.id,{...c,parameters:e.parameters,spatialParameters:e.spatial?.output.parameters,spatialStatus:e.spatial?.output.status},e.spatial?[{read:[`spatialParameters`],write:[`coefficients`,`covariance`]},{read:[`spatialParameters`],write:[`residuals`]},[`residualCovariance`,`status`,`iterationCount`],{read:[`parameters`],write:[`residualCovariance`,`status`]},[`spatialParameters`,`spatialStatus`]]:[[`coefficients`,`covariance`,`residualCovariance`,`status`,`iterationCount`],{read:[`parameters`],write:[`coefficients`,`covariance`,`residualCovariance`,`status`]},{read:[`status`],write:[`residuals`]}]),o(this.id,Object.values(c),[e.predictors,e.responses,e.mask,e.initialResiduals,e.parameters])}getCommandNodes(t,n){let{id:i,props:l}=this,{iteration:u,...d}=l.output,f={...d,iterationCount:u?.status.iterationCount};return n&&(l.iteration&&a(i,this.estimatedCommandNodeCount+1+2*l.iteration.maximumIterations),r(n.predictors,[`float32`],i),r(n.parameters,[`float32`],i),s(i,n.predictors.length===l.equationCount*l.rowCount*l.predictorCount,`convergenceCoordinates.predictors.length must equal ${l.equationCount*l.rowCount*l.predictorCount}; received ${n.predictors.length}`),s(i,n.parameters.length===l.equationCount,`convergenceCoordinates.parameters.length must equal equationCount ${l.equationCount}; received ${n.parameters.length}`),s(i,!l.spatial,`convergenceCoordinates requires a composed filtered system without spatial`),o(i,Object.values(f),[n.predictors,n.parameters])),c(t,i,{convergencePredictors:n?.predictors,convergenceParameters:n?.parameters,predictors:l.predictors,responses:l.responses,mask:l.mask,initialResiduals:l.initialResiduals,parameters:l.parameters,...f,spatialParameters:l.spatial?.output.parameters,spatialStatus:l.spatial?.output.status,offsets:l.spatial?.weights.offsets,neighbors:l.spatial?.weights.neighbors,weights:l.spatial?.weights.weights,overflow:l.spatial?.weights.status?.overflow,candidateOverflow:l.spatial?.weights.status?.candidateOverflow}),e(t.device,i,`statistics scratch`,K(l.equationCount,l.predictorCount,l.rowCount)*4,`reduce rowCount or the system coefficient count`),l.spatial?(k(t.device,i,J(l.rowCount,l.equationCount,l.predictorCount)),Y(t,this)):q(t,this,n)}},Q=[M+.08,.06,.97,.36],$=[1,2,-1.5,.5,-1,2],ue=ne({parameters:A,caption:`Two-equation SUR: coefficients against the truth (upper right), residuals of equation 1 (left), and both equations’ residuals at each tract (lower right).`,createInputs:({random:e,world:t})=>F(e,t),build(e,t){let n=t.tracts.count,r=e.upload(`predictors`,`float32`,Float32Array.from([...t.predictors,...t.predictors])),i=e.allocate(`responses`,`float32`,n*2),a=e.allocate(`coefficients`,`float32`,6),o=e.allocate(`residuals`,`float32`,n*2),s=e.allocate(`residual-covariance`,`float32`,4);e.graph.add(new le({equationCount:2,predictorCount:2,rowCount:n,predictors:r.view,responses:i.view,output:{coefficients:a.view,covariance:e.allocate(`covariance`,`float32`,36).view,residualCovariance:s.view,residuals:o.view,status:e.allocate(`status`,`uint32`,1).view}}));let c=N(e,a,1,$,[`1:int`,`1:x1`,`1:x2`,`2:int`,`2:x1`,`2:x2`]),l=e.allocate(`first-residuals`,`float32`,n),u=e.allocate(`second-residuals`,`float32`,n);return z(e,{id:`split-residuals`,invocationCount:n,bindings:[{name:`residuals`,buffer:o,access:`read`},{name:`first`,buffer:l,access:`read_write`},{name:`second`,buffer:u,access:`read_write`}],declarations:`const ROW_COUNT: u32 = ${n}u;`,body:`first[firstOffset + index] = residuals[residualsOffset + index];
  second[secondOffset + index] = residuals[residualsOffset + ROW_COUNT + index];`}),{outputs:{mesh:j(e,t),panel:c,residualCovariance:s,residualBuffer:o,firstResiduals:l,secondResiduals:u},update:e=>{let r=new Float32Array(n),a=new Float32Array(n),o=Math.sqrt(1-e.correlation**2);for(let i=0;i<n;i++){let s=t.normals[(i*7+3)%n],c=t.normals[i],l=$[0]+$[1]*t.predictors[i*2]+$[2]*t.predictors[i*2+1],u=$[3]+$[4]*t.predictors[i*2]+$[5]*t.predictors[i*2+1];r[i]=l+c*e.noise,a[i]=u+(e.correlation*c+o*s)*e.noise}i.write(Float32Array.from([...r,...a]))}}},interaction:{kind:`probe`,hint:`hover a tract`,rest:[.3,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=R(t.tracts,e.x,e.y),o=i(n.firstResiduals),s=i(n.secondResiduals),c=i(n.residualCovariance);if(a<0||!o||!s)return{};let[l,u]=I,d=e=>Math.min(1,Math.max(0,(e-l)/(u-l))),[f,p,m,h]=Q;return{focus:a,glyphs:[L(t.tracts,a),{shape:`ring`,at:[(f+d(o[a])*(m-f))*r.width,(p+d(s[a])*(h-p))*r.height],radius:.012}],readout:`tract ${a} · residuals ${o[a].toFixed(2)}, ${s[a].toFixed(2)} · sigma12 ${c?c[1].toFixed(2):`-`}`}}},draw:({inputs:e,outputs:t,world:n,theme:r})=>{let i=re({rectangle:ie(n,Q),x:{range:I,ticks:[-1,0,1],title:`Eq. 1`},y:{range:I,ticks:[-1,0,1],title:`Eq. 2`}});return[{layer:`text`,...i.grid},...P(e,t.mesh,t.firstResiduals),...ae(t.panel,{rectangle:[M+.08,.42,.97,.9],world:n,ink:r.ink}),{layer:`chart`,kind:`scatter`,values:t.secondResiduals,xValues:t.firstResiduals,xRange:I,range:I,radius:2.6,color:[.55,.65,.95,.9],rectangle:Q},{layer:`text`,rules:i.rules,labels:[{text:`Eq. 1 residuals`,at:[e.mapWidth/2,n.height],offset:[0,-8],role:`label`,priority:4},...i.labels??[]]}]}});export{ue as default};