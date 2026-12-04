import{d as e,n as t,o as n,r}from"./construction-snapshot-DoJVhTks.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{m as a,p as o,r as s,u as c}from"./wgsl-common-BKrfDSni.js";import{n as l}from"./incomplete-gamma-wgsl-viF5CiZB.js";import{r as u}from"./analysis-validation-error-CvcPbFHS.js";import{o as d}from"./spatial-weights-loss-CW3ZOBX8.js";import{c as f,i as p,t as m}from"./regression-row-tiles-DVPh92kO.js";import{n as h,r as g}from"./spatial-regression-solve-BI7Ti-Za.js";import{t as _}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as v}from"./binary-search-wgsl-KqEjkes6.js";import{D as y,N as b,_ as x,f as S,j as C,w}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as T,t as E}from"./regime-moments-BxXxrX4G.js";import{a as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as O}from"./regression-output-dispatches-BS2cuspK.js";import{c as k}from"./spatial-weights-PUAK1p6Y.js";import{n as A}from"./define-run-CmSjKmXo.js";import{c as j,r as M}from"./text-fVlFSh6m.js";import{Ui as N}from"./entry-preview-BpX85BBF.js";import{_ as P,a as F,h as I,l as L,m as R,p as z,s as B,u as V}from"./regression-Dh9q1Z7f.js";import{a as H}from"./weights-D9RRnpbk.js";var U=[`overflow`,`candidateOverflow`,`inputIncomplete`,`iterationLimitReached`,`invalidInput`,`invalidCount`,`unresolvedCount`,`approximation`],W=[`converged`,`complete`],G=[...U,...W,`count`,`requiredCount`,`iterationCount`,`uncertainCount`];function K(e,t,r=!1){let i=G,a=t=>u(e,i.includes(t),`robust.kernelWeights.status.${t} is unrecognized; accepted keys are ${i.join(`, `)}`);r&&t.iterationLimit!==void 0&&a(`iterationLimit`);for(let e=t;e&&!n(e);e=Object.getPrototypeOf(e))for(let n of Object.getOwnPropertyNames(e)){if(e!==t&&n===`constructor`){let t=Object.getOwnPropertyDescriptor(e,n)?.value;if(typeof t==`function`&&t.prototype===e)continue}a(n)}}function q(t,n){let{id:r,rowCount:c,predictorCount:u,coefficientCount:p,locations:m,robust:g,output:y}=n,b=g.type===`hac`?g.kernelWeights:void 0,x=2*p+3,S=e(t,`${r}-robust-scores`,`float32`,c*x),C=p*p,w=C,T=w+1,E=e(t,`${r}-robust-totals`,`float32`,T+1),D=e(t,`${r}-robust-shifted-covariance`,`float32`,C),O={name:`workspace`,view:n.workspace,type:`f32`,access:`read`},k=U.flatMap(e=>b?.status?.[e]?[b.status[e]]:[]),A=W.flatMap(e=>b?.status?.[e]?[b.status[e]]:[]),j=k.length||A.length?e(t,`${r}-robust-kernel-incomplete`,`uint32`,1):void 0,M=[i(t,{id:`${r}-robust-scores`,operation:`GPURestrictedRegimeRegression`,variant:`robust-scores`,invocationCount:c,bindings:[...n.inputs,O,{name:`scores`,view:S,type:`f32`,access:`read_write`}],declarations:`${n.declarations}\n${_}`,body:`let base = scoresOffset + index * ${x}u;
for (var slot = 0u; slot < ${x}u; slot++) { scores[base + slot] = 0.0; }
if (!isFiniteBits(workspace[workspaceOffset + ${m.estimate}u]) || workspace[workspaceOffset + ${m.count}u] <= ${p}.0 || !included(index)) { return; }
let regime = regimes[regimesOffset + index];
let level = workspaceOffset + ${m.levels}u + regime * ${u+2}u;
let formBase = workspaceOffset + ${m.forms}u;
let runtimeZero = bitcast<u32>(workspace[workspaceOffset + ${m.runtimeZero}u]);
let pivot = u32(workspace[formBase]);
let pivotDeviation = getRoundedDifference(rawValue(index, pivot), workspace[level + 1u + pivot], runtimeZero);
var design: array<f32, ${p}>;
var residual = getRoundedDifference(response[responseOffset + index], workspace[level + 1u], runtimeZero);
var residualScale = abs(residual);
for (var column = 0u; column < ${u+1}u; column++) {
  var deviation = 0.0;
  if (column > 0u) { deviation = getRoundedDifference(rawValue(index, column), workspace[level + 1u + column], runtimeZero); }
  let value = workspace[formBase + 1u + column] + deviation + workspace[formBase + ${u+2}u + column] * pivotDeviation;
  let slot = OFFSETS[column] + select(regime, 0u, COMMON[column]);
  design[slot] = value;
  let term = value * workspace[workspaceOffset + ${m.estimate}u + slot];
  residual = getRoundedDifference(residual, term, runtimeZero);
  residualScale += abs(term);
}
for (var first = 0u; first < ${p}u; first++) { var value = 0.0;
  for (var second = 0u; second < ${p}u; second++) { let term = workspace[workspaceOffset + ${m.inverse}u + first * ${p}u + second] * design[second]; value += term; }
  scores[base + first] = value * residual;
  scores[base + ${p+1}u + first] = value;
}
scores[base + ${p}u] = residual;
scores[base + ${2*p+1}u] = ${8*2**-23*p} * residualScale;`}),...f(t,{id:`${r}-robust-meat`,operation:`GPURestrictedRegimeRegression`,variant:`robust-meat`,rowCount:c,layout:n.layout,sumCount:w+1,maximumCount:1,bindings:[{name:`scores`,view:S,type:`f32`,access:`read`},...b?[{name:`offsets`,view:b.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:b.neighbors,type:`u32`,access:`read`},{name:`weights`,view:b.weights,type:`f32`,access:`read`},...[`requiredCount`,`count`].flatMap(e=>b.status?.[e]?[{name:`kernel_${e}`,view:b.status[e],type:`u32`,access:`read`}]:[])]:[]],declarations:`${o}\n${_}\n${b?v(`neighbors`):``}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let base = scoresOffset + row * ${x}u;
  var smoothed: array<f32, ${p}>;
  var compensation: array<f32, ${p}>;
  let runtimeZero = bitcast<u32>(scores[base + ${2*p+2}u]);
  ${b?`let begin = offsets[offsetsOffset + row]; let end = offsets[offsetsOffset + row + 1u];
  var diagonal = false; var previous = 0u;
  let retained = offsets[offsetsOffset + ${c}u];
  if (row == 0u) {
    if (retained > ${b.neighbors.length}u ${b.status?.count?`|| retained != kernel_count[kernel_countOffset]`:``} ${b.status?.requiredCount?`|| kernel_requiredCount[kernel_requiredCountOffset] > retained ${b.status?.count?`|| kernel_requiredCount[kernel_requiredCountOffset] > kernel_count[kernel_countOffset]`:``}`:``}) { (*terms)[${w}] += 1.0; }
  }
  if (begin > end || end > ${b.neighbors.length}u || (row == 0u && begin != 0u)) { (*terms)[${w}] += 1.0; return; }
  (*terms)[${T}] = max((*terms)[${T}], f32(end - begin));
  for (var slot = begin; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
    if (neighbor >= ${c}u || (slot > begin && neighbor <= previous) || !isFiniteValue(weight) || weight < 0.0) { (*terms)[${w}] += 1.0; continue; }
    previous = neighbor;
    if (neighbor == row && weight == 1.0) { diagonal = true; }
    // Check symmetry without a dense row scan. CSR rows must be sorted and unique.
    let otherBegin = min(offsets[offsetsOffset + neighbor], ${b.neighbors.length}u);
    let otherEnd = min(offsets[offsetsOffset + neighbor + 1u], ${b.neighbors.length}u);
    let low = lowerBoundNeighbors(otherBegin, otherEnd, row);
    if (low >= otherEnd) { (*terms)[${w}] += 1.0; }
    else if (neighbors[neighborsOffset + low] != row || weights[weightsOffset + low] != weight) { (*terms)[${w}] += 1.0; }
    for (var column = 0u; column < ${p}u; column++) {
      let value = scores[scoresOffset + neighbor * ${x}u + column];
      let term = weight * value;
      // Kahan with rounded differences prevents Metal fast math from deleting compensation.
      let adjusted = getRoundedDifference(term, compensation[column], runtimeZero);
      let next = getRoundedDifference(smoothed[column], -adjusted, runtimeZero);
      compensation[column] = getRoundedDifference(getRoundedDifference(next, smoothed[column], runtimeZero), adjusted, runtimeZero);
      smoothed[column] = next;
    }
  }
  if (!diagonal) { (*terms)[${w}] += 1.0; }`:`(*terms)[${T}] = 1.0; for (var column = 0u; column < ${p}u; column++) { smoothed[column] = scores[base + column]; }`}
  for (var first = 0u; first < ${p}u; first++) { for (var second = 0u; second < ${p}u; second++) {
    (*terms)[first * ${p}u + second] += scores[base + first] * smoothed[second];
  } }
}`,partial:e(t,`${r}-robust-partials`,`float32`,n.layout.tileCount*(T+1)),output:E}),...j?d(t,`${r}-robust-kernel-status`,k,j,!1,A):[],i(t,{id:`${r}-robust-covariance`,operation:`GPURestrictedRegimeRegression`,variant:`robust-covariance`,invocationCount:1,bindings:[O,{name:`totals`,view:E,type:`f32`,access:`read`},...b?.status?.requiredCount?[{name:`kernelRequiredCount`,view:b.status.requiredCount,type:`u32`,access:`read`}]:[],...j?[{name:`incomplete`,view:j,type:`u32`,access:`read`}]:[],{name:`shifted`,view:D,type:`f32`,access:`read_write`},{name:`covariance`,view:y.covariance,type:`f32`,access:`read_write`},{name:`status`,view:y.status,type:`u32`,access:`read_write`}],declarations:`${s}\n${o}`,body:`status[statusOffset] = 1u;
for (var slot = 0u; slot < ${C}u; slot++) { shifted[shiftedOffset + slot] = getNaN(); }
for (var slot = 0u; slot < ${C}u; slot++) { covariance[covarianceOffset + slot] = getNaN(); }
if (!isFiniteValue(workspace[workspaceOffset + ${m.estimate}u]) || workspace[workspaceOffset + ${m.count}u] <= ${p}.0) { return; }
status[statusOffset] = 2u;
if (totals[totalsOffset + ${w}u] != 0.0 ${j?`|| incomplete[incompleteOffset] != 0u`:``} ${b?.status?.requiredCount?`|| kernelRequiredCount[kernelRequiredCountOffset] > ${b.neighbors.length}u`:``}) { return; }
let count = workspace[workspaceOffset + ${m.count}u];
let correction = ${g.type===`white`&&g.smallSample?`count / (count - ${p}.0)`:`1.0`};
var matrix: array<f32, ${p*p}>; var product: array<f32, ${p*p}>;
status[statusOffset] = 3u;
for (var first = 0u; first < ${p}u; first++) { for (var second = 0u; second < ${p}u; second++) {
  let value = correction * (0.5 * totals[totalsOffset + first * ${p}u + second] + 0.5 * totals[totalsOffset + second * ${p}u + first]);
  if (!isFiniteValue(value)) { return; } matrix[first * ${p}u + second] = value;
} }
for (var first = 0u; first < ${p}u; first++) { for (var second = 0u; second < ${p}u; second++) { var value = 0.0;
  for (var inner = 0u; inner < ${p}u; inner++) { value += workspace[workspaceOffset + ${m.transform}u + first * ${p}u + inner] * matrix[inner * ${p}u + second]; }
  product[first * ${p}u + second] = value;
} }
var raw: array<f32, ${p*p}>;
for (var first = 0u; first < ${p}u; first++) { for (var second = 0u; second < ${p}u; second++) { var value = 0.0;
  for (var inner = 0u; inner < ${p}u; inner++) { value += product[first * ${p}u + inner] * workspace[workspaceOffset + ${m.transform}u + second * ${p}u + inner]; }
  if (!isFiniteValue(value)) { return; } raw[first * ${p}u + second] = value;
} }
for (var slot = 0u; slot < ${p*p}u; slot++) { shifted[shiftedOffset + slot] = matrix[slot]; covariance[covarianceOffset + slot] = raw[slot]; }
status[statusOffset] = 0u;`})],N=n.common.flatMap((e,t)=>e?[]:Array.from({length:n.regimeCount-1},()=>t)),P=n.common.flatMap((e,t)=>e?[]:Array.from({length:n.regimeCount-1},(e,r)=>n.offsets[t]+r+1)),F=n.common.flatMap((e,t)=>e?[]:Array.from({length:n.regimeCount-1},()=>n.offsets[t])),I=Math.max(1,P.length),L=e=>(e.length?e:[0]).map(e=>`${e}u`).join(`,`),R=2+I+I*p,z=I*I,B=3*z,V=e(t,`${r}-robust-basis`,`float32`,(u+2)*R),H=e(t,`${r}-robust-projected`,`float32`,(u+2)*B);M.push(i(t,{id:`${r}-robust-basis`,operation:`GPURestrictedRegimeRegression`,variant:`robust-basis`,invocationCount:u+2,bindings:[O,{name:`shifted`,view:D,type:`f32`,access:`read`},{name:`basis`,view:V,type:`f32`,access:`read_write`}],declarations:`${o}
const COLUMNS = array<u32, ${I}>(${L(N)});
const POSITIVES = array<u32, ${I}>(${L(P)});
const NEGATIVES = array<u32, ${I}>(${L(F)});`,body:`let test = index;
  var selected: array<u32, ${I}>; var count = 0u;
  for (var contrast = 0u; contrast < ${P.length}u; contrast++) { if (test == ${u+1}u || COLUMNS[contrast] == test) { selected[count] = contrast; count++; } }

  var rows: array<f32, ${I*p}>; var difference: array<f32, ${I}>;
  for (var first = 0u; first < count; first++) { let positive = POSITIVES[selected[first]]; let negative = NEGATIVES[selected[first]];
    difference[first] = workspace[workspaceOffset + ${m.origin}u + positive] - workspace[workspaceOffset + ${m.origin}u + negative];
    for (var slot = 0u; slot < ${p}u; slot++) { rows[first * ${p}u + slot] = workspace[workspaceOffset + ${m.transform}u + positive * ${p}u + slot] - workspace[workspaceOffset + ${m.transform}u + negative * ${p}u + slot]; }
  }
  // Orthogonalize the joint intercept/slope contrasts in the covariance metric.
  // A regime mean can be arbitrarily far from the informative rows after a leverage outlier.
  for (var first = 0u; first < count; first++) { if (COLUMNS[selected[first]] != 0u) { continue; }
    let regime = POSITIVES[selected[first]] - NEGATIVES[selected[first]];
    for (var second = 0u; second < count; second++) { let other = selected[second];
      if (COLUMNS[other] == 0u || POSITIVES[other] - NEGATIVES[other] != regime) { continue; }
      var cross = 0.0; var slopeVariance = 0.0;
      for (var left = 0u; left < ${p}u; left++) { for (var right = 0u; right < ${p}u; right++) {
        let entry = shifted[shiftedOffset + left * ${p}u + right];
        cross += rows[first * ${p}u + left] * entry * rows[second * ${p}u + right];
        slopeVariance += rows[second * ${p}u + left] * entry * rows[second * ${p}u + right];
      } }
      if (!(slopeVariance > 0.0) || !isFiniteValue(cross) || !isFiniteValue(slopeVariance)) { continue; }
      let weight = -cross / slopeVariance;
      for (var slot = 0u; slot < ${p}u; slot++) { rows[first * ${p}u + slot] += weight * rows[second * ${p}u + slot]; }
    }
  }

let destination = basisOffset + index * ${R}u;
basis[destination] = f32(count);
basis[destination + 1u] = ${g.type===`white`&&g.smallSample?`workspace[workspaceOffset + ${m.count}u] / (workspace[workspaceOffset + ${m.count}u] - ${p}.0)`:`1.0`};
for (var first = 0u; first < count; first++) {
  for (var slot = 0u; slot < ${p}u; slot++) { difference[first] += rows[first * ${p}u + slot] * workspace[workspaceOffset + ${m.estimate}u + slot]; }
  basis[destination + 2u + first] = difference[first];
  for (var slot = 0u; slot < ${p}u; slot++) { basis[destination + ${2+I}u + first * ${p}u + slot] = rows[first * ${p}u + slot]; }
}
`}));for(let i=0;i<u+2;i++)M.push(...f(t,{id:`${r}-robust-projected-${i}`,operation:`GPURestrictedRegimeRegression`,variant:`robust-projected`,rowCount:c,layout:n.layout,sumCount:B,bindings:[{name:`scores`,view:S,type:`f32`,access:`read`},{name:`basis`,view:V,type:`f32`,access:`read`},...b?[{name:`offsets`,view:b.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:b.neighbors,type:`u32`,access:`read`},{name:`weights`,view:b.weights,type:`f32`,access:`read`}]:[]],declarations:`${_}
fn projectRow(row: u32, values: ptr<function, array<f32, ${I}>>, errors: ptr<function, array<f32, ${I}>>) {
  let base = scoresOffset + row * ${x}u;
  let residual = scores[base + ${p}u];
  let residualError = scores[base + ${2*p+1}u];
  let count = u32(basis[basisOffset + ${i*R}u]);
  for (var contrast = 0u; contrast < count; contrast++) {
    var influence = 0.0; var absoluteInfluence = 0.0;
    for (var slot = 0u; slot < ${p}u; slot++) {
      let term = basis[basisOffset + ${i*R+2+I}u + contrast * ${p}u + slot] * scores[base + ${p+1}u + slot];
      influence += term; absoluteInfluence += abs(term);
    }
    (*values)[contrast] = influence * residual;
    // Take absolute values AFTER the signed influence meets the chosen contrast basis.
    (*errors)[contrast] = abs(influence) * residualError + ${2*2**-23*p} * absoluteInfluence * abs(residual);
  }
}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let count = u32(basis[basisOffset + ${i*R}u]);
  if (count == 0u) { return; }
  var values: array<f32, ${I}>; var errors: array<f32, ${I}>;
  projectRow(row, &values, &errors);
  var smoothed: array<f32, ${I}>; var smoothedErrors: array<f32, ${I}>;
  ${b?`var absoluteNeighbors: array<f32, ${I}>; var compensation: array<f32, ${I}>;
  let runtimeZero = bitcast<u32>(scores[scoresOffset + row * ${x}u + ${2*p+2}u]);
  let begin = min(offsets[offsetsOffset + row], ${b.neighbors.length}u);
  let end = min(offsets[offsetsOffset + row + 1u], ${b.neighbors.length}u);
  for (var slot = begin; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ${c}u) { continue; }
    var other: array<f32, ${I}>; var otherErrors: array<f32, ${I}>;
    projectRow(neighbor, &other, &otherErrors);
    let weight = weights[weightsOffset + slot];
    for (var column = 0u; column < count; column++) {
      let adjusted = getRoundedDifference(weight * other[column], compensation[column], runtimeZero);
      let next = getRoundedDifference(smoothed[column], -adjusted, runtimeZero);
      compensation[column] = getRoundedDifference(getRoundedDifference(next, smoothed[column], runtimeZero), adjusted, runtimeZero);
      smoothed[column] = next;
      absoluteNeighbors[column] += weight * abs(other[column]);
      smoothedErrors[column] += weight * otherErrors[column];
    }
  }
  for (var column = 0u; column < count; column++) {
    smoothedErrors[column] += (${4*2**-23} + ${8*2**-46} * f32(end - begin)) * absoluteNeighbors[column];
  }`:`smoothed = values; smoothedErrors = errors;`}
  let correction = basis[basisOffset + ${i*R+1}u];
  for (var first = 0u; first < count; first++) { for (var second = 0u; second < count; second++) {
    let entry = first * ${I}u + second;
    let product = values[first] * smoothed[second];
    (*terms)[entry] += correction * product;
    // Tile rounding applies to the smoothed product, not to uncancelled CSR terms.
    (*terms)[${z}u + entry] += correction * abs(product);
    (*terms)[${2*z}u + entry] += correction * (errors[first] * (abs(smoothed[second]) + smoothedErrors[second]) + abs(values[first]) * smoothedErrors[second]);
  } }
}`,partial:e(t,`${r}-robust-projected-partials-${i}`,`float32`,n.layout.tileCount*B),output:H,outputSlot:i*B}));return M.push(i(t,{id:`${r}-robust-tests`,operation:`GPURestrictedRegimeRegression`,variant:`robust-wald`,invocationCount:1,bindings:[{name:`basis`,view:V,type:`f32`,access:`read`},{name:`projected`,view:H,type:`f32`,access:`read`},{name:`covariance`,view:y.covariance,type:`f32`,access:`read_write`},{name:`status`,view:y.status,type:`u32`,access:`read_write`},{name:`stability`,view:y.stability,type:`f32`,access:`read_write`},{name:`chow`,view:y.chow,type:`f32`,access:`read_write`}],declarations:`${s}\n${a}\n${o}\n${l}\n${h(I)}
const COLUMNS = array<u32, ${I}>(${L(N)});
const POSITIVES = array<u32, ${I}>(${L(P)});
const NEGATIVES = array<u32, ${I}>(${L(F)});`,body:`for (var test = 0u; test < ${u+2}u; test++) { stability[stabilityOffset + test * 3u] = getNaN(); stability[stabilityOffset + test * 3u + 1u] = 0.0; stability[stabilityOffset + test * 3u + 2u] = getNaN(); }
chow[chowOffset] = getNaN(); chow[chowOffset + 1u] = 0.0; chow[chowOffset + 2u] = getNaN();
if (status[statusOffset] != 0u) { return; }
var results: array<f32, ${(u+2)*3}>;
for (var test = 0u; test < ${u+2}u; test++) {
  results[test * 3u] = getNaN(); results[test * 3u + 2u] = getNaN();
  let source = basisOffset + test * ${R}u;
  let count = u32(basis[source]);
  if (count == 0u) { continue; }
  var difference: array<f32, ${I}>;
  var normal: array<f32, ${I*I}>; var right: array<f32, ${I}>;
  var scales: array<f32, ${I}>; var uncertainty: array<f32, ${I*I}>;
  for (var first = 0u; first < ${I}u; first++) { normal[first * ${I+1}u] = 1.0; }
  var valid = true;
  for (var first = 0u; first < count; first++) {
    difference[first] = basis[source + 2u + first];
    for (var second = 0u; second < count; second++) {
      let entry = first * ${I}u + second;
      let reverse = second * ${I}u + first;
      let totalsBase = projectedOffset + test * ${B}u;
      normal[entry] = 0.5 * (projected[totalsBase + entry] + projected[totalsBase + reverse]);
      uncertainty[entry] = 0.5 * (
        ${8*2**-23*(n.layout.tileRowCount+Math.ceil(Math.log2(n.layout.tileCount))+p)} * (projected[totalsBase + ${z}u + entry] + projected[totalsBase + ${z}u + reverse]) +
        projected[totalsBase + ${2*z}u + entry] + projected[totalsBase + ${2*z}u + reverse]);
    }
    let diagonal = normal[first * ${I+1}u];
    if (!(diagonal > uncertainty[first * ${I+1}u]) || !isFiniteValue(diagonal)) { valid = false; }
    scales[first] = inverseSqrt(max(diagonal, 1e-30));
  }
  for (var first = 0u; first < count; first++) { right[first] = difference[first] * scales[first];
    for (var second = 0u; second < count; second++) { normal[first * ${I}u + second] *= scales[first] * scales[second]; uncertainty[first * ${I}u + second] *= scales[first] * scales[second]; }
  }
  if (valid) { valid = choleskyFactor_${I}(&normal); }
  if (valid) {
    var elimination: array<f32, ${I*I}>;
    for (var row = 0u; row < count; row++) {
      elimination[row * ${I+1}u] = 1.0;
      for (var previous = 0u; previous < row; previous++) {
        let weight = normal[row * ${I}u + previous] / normal[previous * ${I+1}u];
        for (var column = 0u; column < count; column++) { elimination[row * ${I}u + column] -= weight * elimination[previous * ${I}u + column]; }
      }
      var error = 0.0;
      for (var first = 0u; first < count; first++) { for (var second = 0u; second < count; second++) {
        error += abs(elimination[row * ${I}u + first]) * uncertainty[first * ${I}u + second] * abs(elimination[row * ${I}u + second]);
      } }
      let pivot = normal[row * ${I+1}u];
      if (!(pivot * pivot > error)) { valid = false; }
    }
  }
  if (!valid) { status[statusOffset] = 3u; break; }
  choleskySolve_${I}(&normal, &right);
  var statistic = 0.0; for (var first = 0u; first < count; first++) { statistic += difference[first] * scales[first] * right[first]; }
  if (!isFiniteValue(statistic) || statistic < 0.0) { status[statusOffset] = 3u; break; }
  results[test * 3u] = statistic; results[test * 3u + 1u] = f32(count); results[test * 3u + 2u] = getChiSquareSurvivalValue(statistic, f32(count));
}
if (status[statusOffset] != 0u) { for (var slot = 0u; slot < ${p*p}u; slot++) { covariance[covarianceOffset + slot] = getNaN(); } return; }
for (var slot = 0u; slot < ${(u+2)*3}u; slot++) { stability[stabilityOffset + slot] = results[slot]; }
for (var slot = 0u; slot < 3u; slot++) { chow[chowOffset + slot] = results[${(u+1)*3}u + slot]; }`})),M}function J(e,t,n=`views`){let i=r(e,t,G,`robust.kernelWeights.status`,n,`supported-order`,{beforeRead:()=>K(e,t,!0),afterRead:()=>K(e,t)});return Object.freeze(Object.fromEntries(Object.entries(i).filter(([,e])=>e!==void 0)))}function Y(e){if(!e)return;let n=t(e,[`rowCount`,`transform`,`symmetric`,`hasSelfWeights`,`provenance`]);return{...n,provenance:n.provenance&&t(n.provenance,[`source`,`criterion`,`neighborCount`,`radius`,`order`])}}var X=class{props;id;coefficientCount;coefficientOffsets;constructor(e){this.props=e;let{robust:t,output:n,...r}=e,{coefficients:i,covariance:a,fitted:o,chow:s,stability:c,status:l,robust:d}=n;if(this.props={...r,common:[...e.common],output:{coefficients:i,covariance:a,fitted:o,chow:s,stability:c,status:l,robust:d?{covariance:d.covariance,chow:d.chow,stability:d.stability,status:d.status}:void 0},robust:void 0},this.id=this.props.id??`restricted-regime-regression`,t){let{type:e}=t;if(u(this.id,e===`white`||e===`hac`,`robust.type must be 'white' or 'hac'`),e===`hac`){let{offsets:n,neighbors:r,weights:i,distances:a,spatialContext:o,information:s,status:c}=t.kernelWeights;this.props.robust={type:e,kernelWeights:{offsets:n,neighbors:r,weights:i,distances:a,spatialContext:o,information:Y(s),status:c&&J(this.id,c)}}}else this.props.robust={type:e,smallSample:t.smallSample}}e=this.props,x(this.id,`predictorCount`,e.predictorCount,1,7),x(this.id,`regimeCount`,e.regimeCount,2,8),x(this.id,`unrestricted coefficients`,(e.predictorCount+1)*e.regimeCount,1,16),x(this.id,`rows`,e.response.length,1,m),u(this.id,e.common.length===e.predictorCount+1&&e.common.every(e=>typeof e==`boolean`),`common must hold one boolean for the intercept and one for each of predictorCount predictors`);let f=0;this.coefficientOffsets=e.common.map(t=>{let n=f;return f+=t?1:e.regimeCount,n}),this.coefficientCount=f;let p=e.response.length;for(let[t,n,r,i]of[[`predictors`,e.predictors,`float32`,p*e.predictorCount],[`response`,e.response,`float32`,p],[`regimes`,e.regimes,`uint32`,p],[`mask`,e.mask,`uint32`,p],[`output.coefficients`,e.output.coefficients,`float32`,f],[`output.covariance`,e.output.covariance,`float32`,f*f],[`output.fitted`,e.output.fitted,`float32`,p],[`output.chow`,e.output.chow,`float32`,3],[`output.stability`,e.output.stability,`float32`,(e.predictorCount+2)*3],[`output.status`,e.output.status,`uint32`,1],[`output.robust.covariance`,e.output.robust?.covariance,`float32`,f*f],[`output.robust.chow`,e.output.robust?.chow,`float32`,3],[`output.robust.stability`,e.output.robust?.stability,`float32`,(e.predictorCount+2)*3],[`output.robust.status`,e.output.robust?.status,`uint32`,1]])n&&(C(n,[r],this.id),b(this.id,t,n,i));if(u(this.id,!!e.robust==!!e.output.robust,`robust and output.robust must be supplied together`),e.robust){if(e.robust.type===`white`)u(this.id,e.robust.smallSample===void 0||typeof e.robust.smallSample==`boolean`,`robust.smallSample must be boolean`);else{let t=e.robust.kernelWeights;for(let[e,n]of Object.entries(t.status??{}))n&&u(this.id,n.length===1,`robust.kernelWeights.status.${e} must hold exactly one value`);u(this.id,k(this.id,t,`robust.kernelWeights`)===p,`robust.kernelWeights must be square on the response rows`),u(this.id,t.information?.transform!==`row`&&t.information?.symmetric!==!1&&t.information?.hasSelfWeights!==!1,`robust.kernelWeights requires a symmetric unstandardized kernel with unit diagonal; use kernel weights with self weights`)}}let{robust:h,...g}=e.output;if(h)for(let e of[`covariance`,`chow`,`stability`,`status`])u(this.id,!!h[e],`output.robust.${e} is required with robust`);O(this.id,{...g,robustCovariance:h?.covariance,robustChow:h?.chow,robustStability:h?.stability,robustStatus:h?.status},[[`coefficients`,`covariance`,`chow`,`status`],{read:[`coefficients`],write:[`fitted`]},{read:[`status`],write:[`stability`]},[`robustCovariance`,`robustStatus`],[`robustCovariance`,`robustStatus`,`robustStability`,`robustChow`]]);let _=e.robust?.type===`hac`?e.robust.kernelWeights:void 0;w(this.id,[...Object.values(g),...Object.values(h??{})],[e.predictors,e.response,e.regimes,e.mask,..._?[_.offsets,_.neighbors,_.weights,...Object.values(_.status??{})]:[]])}getCommandNodes(t){let{id:n,props:r,coefficientCount:u}=this,d=r.predictorCount,v=(d+1)*r.regimeCount,b=r.response.length;if(r.robust){let e=r.robust.type===`hac`?r.robust.kernelWeights:void 0,{robust:i,...a}=r.output;D(t,n,{predictors:r.predictors,response:r.response,regimes:r.regimes,mask:r.mask,...a,robustCovariance:i?.covariance,robustChow:i?.chow,robustStability:i?.stability,robustStatus:i?.status,...e?{kernelOffsets:e.offsets,kernelNeighbors:e.neighbors,kernelWeights:e.weights,...Object.fromEntries(Object.entries(e.status??{}).map(([e,t])=>[`kernel_${e}`,t]))}:{}})}x(n,`rows`,b,1,Math.min(m,S(t.device,4*d),...r.robust?[S(t.device,4*(2*u+3))]:[]));let C=`${s}\n${c}
const OFFSETS = array<u32, ${d+1}>(${this.coefficientOffsets.map(e=>`${e}u`).join(`, `)});
const COMMON = array<bool, ${d+1}>(${r.common.join(`, `)});
fn included(row: u32) -> bool { if (regimes[regimesOffset + row] >= ${r.regimeCount}u || ${r.mask?`mask[maskOffset + row] == 0u || `:``}!isFiniteBits(response[responseOffset + row])) { return false; }
for (var column = 0u; column < ${d}u; column++) { if (!isFiniteBits(predictors[predictorsOffset + row * ${d}u + column])) { return false; } } return true; }
fn rawValue(row: u32, column: u32) -> f32 { if (column == 0u) { return 1.0; } return predictors[predictorsOffset + row * ${d}u + column - 1u]; }
`,w=T(d),O=r.regimeCount,k=d+2,A=2+u,j=A+u*u,M=j+v,N=M+3,P=N+O*k,F=P+O*k,I=F+u,L=I+u*u,R=L+u*u,z=R+u,B=1+2*(d+1),V=z+B,H=V+1,U=e(t,`${n}-workspace`,`float32`,H),W=p(b),G=`const D: u32 = ${d+1}u;
const STRIDE: u32 = ${w}u;
fn regimeRows(regime: u32) -> f32 { return f32(segmentOffsets[segmentOffsetsOffset + regime + 1u] - segmentOffsets[segmentOffsetsOffset + regime]); }
// Mean of a column (1..K predictors, K + 1 response) in one regime.
fn regimeMean(regime: u32, column: u32) -> f32 { return moments[momentsOffset + regime * STRIDE + column - 1u]; }
// Centered cross-product of two columns (1..K predictors, K + 1 response) in one regime.
fn centeredMoment(regime: u32, first: u32, second: u32) -> f32 {
  let low = min(first, second) - 1u;
  let high = max(first, second) - 1u;
  return moments[momentsOffset + regime * STRIDE + D + low * (2u * D - low + 1u) / 2u + (high - low)];
}
// Sum of the deviations of a column (1..K predictors, K + 1 response) from its float32 regime
// mean: what the float32 mean misses of the true mean, times the row count.
fn regimeDeviationSum(regime: u32, column: u32) -> f32 { return moments[momentsOffset + regime * STRIDE + D + D * (D + 1u) / 2u + column - 1u]; }
// Cross-product of two columns (0 the constant, 1..K predictors, K + 1 response) of one regime
// about the given shifts, exact for the stored float32 means: with offsets o = mean - shift,
// sum (a - sa)(b - sb) = C_ab + oa S_b + ob S_a + n oa ob, and sum (b - sb) = S_b + n ob.
fn momentAboutShifts(regime: u32, first: u32, second: u32, firstShift: f32, secondShift: f32) -> f32 {
  let count = regimeRows(regime);
  if (first == 0u && second == 0u) { return count; }
  if (first == 0u) { return regimeDeviationSum(regime, second) + count * (regimeMean(regime, second) - secondShift); }
  if (second == 0u) { return regimeDeviationSum(regime, first) + count * (regimeMean(regime, first) - firstShift); }
  let firstOffset = regimeMean(regime, first) - firstShift; let secondOffset = regimeMean(regime, second) - secondShift;
  return centeredMoment(regime, first, second) + firstOffset * regimeDeviationSum(regime, second) + secondOffset * regimeDeviationSum(regime, first) + count * firstOffset * secondOffset;
}
// Pooled mean of every column, the count-weighted mean of the regime means.
fn getPooledMeans() -> array<f32, ${d+2}> {
  var pooled: array<f32, ${d+2}>; var total = 0.0;
  for (var regime = 0u; regime < ${O}u; regime++) { let count = regimeRows(regime); total += count; for (var column = 1u; column < ${d+2}u; column++) { pooled[column] += count * regimeMean(regime, column); } }
  for (var column = 1u; column < ${d+2}u; column++) { pooled[column] /= max(total, 1.0); }
  return pooled;
}`,K=(e,t)=>`
fn destination_${e}(column: u32, regime: u32) -> u32 { return OFFSETS[column] + select(regime, 0u, COMMON[column]); }
// Cross-product about the pooled means of the columns (0 the constant, 1..K predictors, K + 1
// response) in one regime: the centered moment plus the product of the mean offsets.
fn pooledMoment_${e}(regime: u32, first: u32, second: u32, pooled: ptr<function, array<f32, ${d+2}>>) -> f32 {
  return momentAboutShifts(regime, first, second, (*pooled)[first], (*pooled)[second]);
}
// Cross-product of the design values of two source columns (the response is column K + 1, whose
// design value is its pooled deviation) in one regime.
fn designMoment_${e}(regime: u32, first: u32, second: u32, pooled: ptr<function, array<f32, ${d+2}>>, forms: ptr<function, array<f32, ${B}>>) -> f32 {
  let pivotColumn = u32((*forms)[0]);
  var firstIndices = array<u32, 3>(0u, first, pivotColumn); var secondIndices = array<u32, 3>(0u, second, pivotColumn);
  var firstWeights = array<f32, 3>(0.0, select(1.0, 0.0, first == 0u), 0.0); var secondWeights = array<f32, 3>(0.0, select(1.0, 0.0, second == 0u), 0.0);
  if (first <= ${d}u) { firstWeights[0] = (*forms)[1u + first]; firstWeights[2] = (*forms)[${d+2}u + first]; }
  if (second <= ${d}u) { secondWeights[0] = (*forms)[1u + second]; secondWeights[2] = (*forms)[${d+2}u + second]; }
  var value = 0.0;
  for (var left = 0u; left < 3u; left++) { if (firstWeights[left] == 0.0) { continue; }
    for (var other = 0u; other < 3u; other++) { if (secondWeights[other] == 0.0) { continue; }
      value += firstWeights[left] * secondWeights[other] * pooledMoment_${e}(regime, firstIndices[left], secondIndices[other], pooled); } }
  return value;
}
fn fit_${e}(estimate: ptr<function, array<f32, ${t}>>, levels: ptr<function, array<f32, ${O*k}>>, inverse: ptr<function, array<f32, ${t*t}>>, shiftedEstimate: ptr<function, array<f32, ${t}>>, shiftedInverse: ptr<function, array<f32, ${t*t}>>, transform: ptr<function, array<f32, ${t*t}>>, origin: ptr<function, array<f32, ${t}>>, forms: ptr<function, array<f32, ${B}>>) -> bool {
var pooled = getPooledMeans();
// Pivot: the varying-slope predictor whose pooled mean is largest against its pooled spread.
var pivot = 0u; var largestRatio = 1.0;
for (var column = 1u; column < ${d+1}u; column++) { if (COMMON[column]) { continue; }
  var squares = 0.0; var total = 0.0;
  for (var regime = 0u; regime < ${O}u; regime++) { squares += pooledMoment_${e}(regime, column, column, &pooled); total += regimeRows(regime); }
  if (!(squares > 0.0)) { continue; }
  let ratio = pooled[column] * pooled[column] * total / squares;
  if (ratio > largestRatio) { largestRatio = ratio; pivot = column; } }
for (var slot = 0u; slot < ${B}u; slot++) { (*forms)[slot] = 0.0; }
// With no pivot the pivot terms are all zero and column 1 only keeps the index in range.
(*forms)[0] = f32(max(pivot, 1u));
(*forms)[1] = select(1.0, 0.0, pivot != 0u); (*forms)[${d+2}u] = select(0.0, 1.0, pivot != 0u);
for (var column = 1u; column < ${d+1}u; column++) { if (COMMON[column]) { continue; }
  if (pivot == 0u || column == pivot) { (*forms)[1u + column] = pooled[column]; } else { (*forms)[${d+2}u + column] = -pooled[column] / pooled[pivot]; } }
var normal: array<f32, ${t*t}>; var right: array<f32, ${t}>;
for (var regime = 0u; regime < ${O}u; regime++) { for (var first = 0u; first < ${d+1}u; first++) { let row = destination_${e}(first, regime); right[row] += designMoment_${e}(regime, first, ${d+1}u, &pooled, forms);
 for (var second = 0u; second < ${d+1}u; second++) { normal[row * ${t}u + destination_${e}(second, regime)] += designMoment_${e}(regime, first, second, &pooled, forms); } } }
var scales: array<f32, ${t}>;
for (var column = 0u; column < ${t}u; column++) { let diagonal = normal[column * ${t+1}u]; if (!(diagonal > 0.0) || !isFiniteBits(diagonal)) { return false; } scales[column] = inverseSqrt(diagonal); right[column] *= scales[column]; }
for (var first = 0u; first < ${t}u; first++) { for (var second = 0u; second < ${t}u; second++) { normal[first * ${t}u + second] *= scales[first] * scales[second]; } }
if (!choleskyFactorLimited_${t}(&normal)) { return false; } choleskySolve_${t}(&normal, &right);
for (var column = 0u; column < ${t}u; column++) { (*shiftedEstimate)[column] = right[column] * scales[column]; (*origin)[column] = 0.0; var unit: array<f32, ${t}>; unit[column] = scales[column]; choleskySolve_${t}(&normal, &unit); for (var row = 0u; row < ${t}u; row++) { (*shiftedInverse)[row * ${t}u + column] = unit[row] * scales[row]; } }
// raw = T solution + t0. A slope is its own coefficient, and the pivot slope of a regime also
// collects the pivot terms of that regime's columns. The intercept collects the constant left by
// each form: 1 or -mean_p for the intercept slot, -mean_c for a common slope, and exactly 0 for a
// varying slope (mean_c - mean_c, or -mean_c + (mean_c / mean_p) mean_p).
for (var slot = 0u; slot < ${t*t}u; slot++) { (*transform)[slot] = 0.0; }
for (var column = 0u; column < ${t}u; column++) { (*transform)[column * ${t+1}u] = 1.0; }
let interceptSlot = OFFSETS[0]; (*origin)[interceptSlot] = pooled[${d+1}u];
(*transform)[interceptSlot * ${t+1}u] = select(1.0, -pooled[max(pivot, 1u)], pivot != 0u);
for (var column = 1u; column < ${d+1}u; column++) { if (COMMON[column]) { (*transform)[interceptSlot * ${t}u + OFFSETS[column]] = -pooled[column]; } }
if (pivot != 0u) { for (var regime = 0u; regime < ${O}u; regime++) { let pivotSlot = destination_${e}(pivot, regime);
  for (var column = 0u; column < ${d+1}u; column++) { if (column == pivot) { continue; } (*transform)[pivotSlot * ${t}u + destination_${e}(column, regime)] += (*forms)[${d+2}u + column]; } } }
for (var row = 0u; row < ${t}u; row++) { var value = (*origin)[row]; for (var column = 0u; column < ${t}u; column++) { value += (*transform)[row * ${t}u + column] * (*shiftedEstimate)[column]; } (*estimate)[row] = value; }
// Level records: every column of this model is taken about its pooled mean.
for (var regime = 0u; regime < ${O}u; regime++) { let level = regime * ${k}u; (*levels)[level] = (*shiftedEstimate)[interceptSlot]; for (var column = 1u; column < ${d+2}u; column++) { (*levels)[level + select(1u + column, 1u, column == ${d+1}u)] = pooled[column]; } }
// Inverse normal matrix of the raw design: T V T'.
var product: array<f32, ${t*t}>;
for (var row = 0u; row < ${t}u; row++) { for (var column = 0u; column < ${t}u; column++) { var value = 0.0; for (var inner = 0u; inner < ${t}u; inner++) { value += (*transform)[row * ${t}u + inner] * (*shiftedInverse)[inner * ${t}u + column]; } product[row * ${t}u + column] = value; } }
for (var row = 0u; row < ${t}u; row++) { for (var column = 0u; column < ${t}u; column++) { var value = 0.0; for (var inner = 0u; inner < ${t}u; inner++) { value += product[row * ${t}u + inner] * (*transform)[column * ${t}u + inner]; } (*inverse)[row * ${t}u + column] = value; } }
return true;
}`,J=(e,t,n)=>n&&r.common[0]?K(e,t):`
fn destination_${e}(column: u32, regime: u32) -> u32 { return ${n?`OFFSETS[column] + select(regime, 0u, COMMON[column])`:`column * ${O}u + regime`}; }
// Shift of a column (1..K predictors, K + 1 response) in one regime.
fn shift_${e}(regime: u32, column: u32, pooled: ptr<function, array<f32, ${d+2}>>) -> f32 {
  return regimeMean(regime, column);
}
// Cross-product about the shifts of design columns (0 intercept, 1..K predictors, K + 1 response)
// in one regime (momentAboutShifts with the shifts of this model).
fn shiftedMoment_${e}(regime: u32, first: u32, second: u32, pooled: ptr<function, array<f32, ${d+2}>>) -> f32 {
  var firstShift = 0.0; var secondShift = 0.0;
  if (first != 0u) { firstShift = shift_${e}(regime, first, pooled); }
  if (second != 0u) { secondShift = shift_${e}(regime, second, pooled); }
  return momentAboutShifts(regime, first, second, firstShift, secondShift);
}
fn fit_${e}(estimate: ptr<function, array<f32, ${t}>>, levels: ptr<function, array<f32, ${O*k}>>${n?`, inverse: ptr<function, array<f32, ${t*t}>>, shiftedEstimate: ptr<function, array<f32, ${t}>>, shiftedInverse: ptr<function, array<f32, ${t*t}>>, transform: ptr<function, array<f32, ${t*t}>>, origin: ptr<function, array<f32, ${t}>>, forms: ptr<function, array<f32, ${B}>>`:``}) -> bool {
var pooled = getPooledMeans();
${n?`// Design forms of the shifted basis: the intercept column is the constant 1, every predictor column its shifted value.
for (var slot = 0u; slot < ${B}u; slot++) { (*forms)[slot] = 0.0; } (*forms)[0] = 1.0; (*forms)[1] = 1.0;`:``}
var normal: array<f32, ${t*t}>; var right: array<f32, ${t}>;
for (var regime = 0u; regime < ${O}u; regime++) { for (var first = 0u; first < ${d+1}u; first++) { let row = destination_${e}(first, regime); right[row] += shiftedMoment_${e}(regime, first, ${d+1}u, &pooled);
 for (var second = 0u; second < ${d+1}u; second++) { normal[row * ${t}u + destination_${e}(second, regime)] += shiftedMoment_${e}(regime, first, second, &pooled); } } }
var scales: array<f32, ${t}>;
for (var column = 0u; column < ${t}u; column++) { let diagonal = normal[column * ${t+1}u]; if (!(diagonal > 0.0) || !isFiniteBits(diagonal)) { return false; } scales[column] = inverseSqrt(diagonal); right[column] *= scales[column]; }
for (var first = 0u; first < ${t}u; first++) { for (var second = 0u; second < ${t}u; second++) { normal[first * ${t}u + second] *= scales[first] * scales[second]; } }
if (!choleskyFactorLimited_${t}(&normal)) { return false; } choleskySolve_${t}(&normal, &right);
var solution: array<f32, ${t}>;
for (var column = 0u; column < ${t}u; column++) { solution[column] = right[column] * scales[column]; (*estimate)[column] = solution[column]; }
// Back to the raw design: slopes are unchanged, each intercept absorbs the shifts.
for (var regime = 0u; regime < ${O}u; regime++) {
  let interceptSlot = destination_${e}(0u, regime); let level = regime * ${k}u;
  let responseShift = shift_${e}(regime, ${d+1}u, &pooled);
  (*levels)[level] = solution[interceptSlot]; (*levels)[level + 1u] = responseShift;
  var intercept = solution[interceptSlot] + responseShift;
  for (var column = 1u; column < ${d+1}u; column++) { let shift = shift_${e}(regime, column, &pooled); (*levels)[level + 1u + column] = shift; intercept -= shift * solution[destination_${e}(column, regime)]; }
  (*estimate)[interceptSlot] = intercept;
}
${n?`for (var column = 0u; column < ${t}u; column++) { (*shiftedEstimate)[column] = solution[column]; (*origin)[column] = 0.0; var unit: array<f32, ${t}>; unit[column] = scales[column]; choleskySolve_${t}(&normal, &unit); for (var row = 0u; row < ${t}u; row++) { (*shiftedInverse)[row * ${t}u + column] = unit[row] * scales[row]; } }
// raw = T shifted + t0: T is the identity except that each intercept row carries minus the shifts.
for (var slot = 0u; slot < ${t*t}u; slot++) { (*transform)[slot] = 0.0; }
for (var column = 0u; column < ${t}u; column++) { (*transform)[column * ${t+1}u] = 1.0; }
for (var regime = 0u; regime < ${O}u; regime++) { let interceptSlot = destination_${e}(0u, regime); (*origin)[interceptSlot] = shift_${e}(regime, ${d+1}u, &pooled);
  for (var column = 1u; column < ${d+1}u; column++) { (*transform)[interceptSlot * ${t}u + destination_${e}(column, regime)] = -shift_${e}(regime, column, &pooled); } }
// Inverse normal matrix of the raw design: T V T'.
var product: array<f32, ${t*t}>;
for (var row = 0u; row < ${t}u; row++) { for (var column = 0u; column < ${t}u; column++) { var value = 0.0; for (var inner = 0u; inner < ${t}u; inner++) { value += (*transform)[row * ${t}u + inner] * (*shiftedInverse)[inner * ${t}u + column]; } product[row * ${t}u + column] = value; } }
for (var row = 0u; row < ${t}u; row++) { for (var column = 0u; column < ${t}u; column++) { var value = 0.0; for (var inner = 0u; inner < ${t}u; inner++) { value += product[row * ${t}u + inner] * (*transform)[column * ${t}u + inner]; } (*inverse)[row * ${t}u + column] = value; } }`:``}
return true;
}`,Y=[{name:`predictors`,view:r.predictors,type:`f32`,access:`read`},{name:`response`,view:r.response,type:`f32`,access:`read`},{name:`regimes`,view:r.regimes,type:`u32`,access:`read`},...r.mask?[{name:`mask`,view:r.mask,type:`u32`,access:`read`}]:[]];y(n,t,[r.predictors,r.response,r.regimes,r.mask,...Object.values(r.output).filter(e=>e!==r.output.robust),...Object.values(r.output.robust??{}),...r.robust?.type===`hac`?[r.robust.kernelWeights.offsets,r.robust.kernelWeights.neighbors,r.robust.kernelWeights.weights,...Object.values(r.robust.kernelWeights.status??{})]:[]]);let X=E(t,{id:n,operation:`GPURestrictedRegimeRegression`,predictors:r.predictors,predictorCount:d,response:r.response,regimes:r.regimes,regimeCount:O,mask:r.mask}),Z=[...X.nodes,i(t,{id:`${n}-fit`,operation:`GPURestrictedRegimeRegression`,variant:`nested-models`,invocationCount:1,bindings:[{name:`segmentOffsets`,view:X.views.segmentOffsets,type:`u32`,access:`read`},{name:`moments`,view:X.views.moments,type:`f32`,access:`read`},{name:`workspace`,view:U,type:`f32`,access:`read_write`}],declarations:`${s}\n${c}
const OFFSETS = array<u32, ${d+1}>(${this.coefficientOffsets.map(e=>`${e}u`).join(`, `)});
const COMMON = array<bool, ${d+1}>(${r.common.join(`, `)});
${G}\n${o}\n${h(u)}\n${g(u)}\n${v===u?``:`${h(v)}\n${g(v)}`}\n${J(`restricted`,u,!0)}\n${J(`unrestricted`,v,!1)}`,body:`for (var slot = 0u; slot < ${H}u; slot++) { workspace[workspaceOffset + slot] = getNaN(); }
workspace[workspaceOffset + ${V}u] = 0.0;
let count = segmentOffsets[segmentOffsetsOffset + ${O}u] - segmentOffsets[segmentOffsetsOffset];
workspace[workspaceOffset + 0u] = f32(count);
workspace[workspaceOffset + 1u] = 1.0; if (count <= ${r.robust?u:v}u) { return; }
var estimate: array<f32, ${u}>; var inverse: array<f32, ${u*u}>; var levels: array<f32, ${O*k}>;
var shiftedEstimate: array<f32, ${u}>; var shiftedInverse: array<f32, ${u*u}>; var transform: array<f32, ${u*u}>; var origin: array<f32, ${u}>; var forms: array<f32, ${B}>;
workspace[workspaceOffset + 1u] = select(2.0, 1.0, count <= ${v}u); if (!fit_restricted(&estimate, &levels, &inverse, &shiftedEstimate, &shiftedInverse, &transform, &origin, &forms)) { return; }
for (var slot = 0u; slot < ${B}u; slot++) { workspace[workspaceOffset + ${z}u + slot] = forms[slot]; }
for (var slot = 0u; slot < ${u}u; slot++) { workspace[workspaceOffset + 2u + slot] = estimate[slot]; workspace[workspaceOffset + ${F}u + slot] = shiftedEstimate[slot]; workspace[workspaceOffset + ${R}u + slot] = origin[slot]; }
for (var slot = 0u; slot < ${u*u}u; slot++) { workspace[workspaceOffset + ${A}u + slot] = inverse[slot]; workspace[workspaceOffset + ${I}u + slot] = shiftedInverse[slot]; workspace[workspaceOffset + ${L}u + slot] = transform[slot]; }
for (var slot = 0u; slot < ${O*k}u; slot++) { workspace[workspaceOffset + ${N}u + slot] = levels[slot]; }
var fullEstimate: array<f32, ${v}>; var fullLevels: array<f32, ${O*k}>;
${r.robust?`if (count <= ${v}u) { workspace[workspaceOffset + 1u] = 1.0; return; }`:``}
workspace[workspaceOffset + 1u] = 3.0; if (!fit_unrestricted(&fullEstimate, &fullLevels)) { return; }
for (var slot = 0u; slot < ${v}u; slot++) { workspace[workspaceOffset + ${j}u + slot] = fullEstimate[slot]; }
for (var slot = 0u; slot < ${O*k}u; slot++) { workspace[workspaceOffset + ${P}u + slot] = fullLevels[slot]; }
workspace[workspaceOffset + 1u] = 0.0;`}),...f(t,{id:`${n}-residual-squares`,operation:`GPURestrictedRegimeRegression`,variant:`residual-squares`,rowCount:b,layout:W,sumCount:3,bindings:[...Y,{name:`workspace`,view:U,type:`f32`,access:`read`}],declarations:`${C}
${_}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (!included(row)) { return; }
  let regime = regimes[regimesOffset + row];
  let restrictedLevel = workspaceOffset + ${N}u + regime * ${k}u;
  let unrestrictedLevel = workspaceOffset + ${P}u + regime * ${k}u;
  let observed = response[responseOffset + row];
  // Restricted model: the response about its shift minus, per source column, the shifted-basis
  // coefficient times the design value constant + deviation + pivotTerm * pivotDeviation (the
  // intercept column has no deviation of its own). The unrestricted model has regime-mean shifts
  // and a shifted intercept that carries what the float32 regime means miss.
  // Every difference of a value and its shift goes through getRoundedDifference: the compiler of
  // the test GPU otherwise regroups the chain as value - (shift + small terms) and the residual
  // comes out in float32 steps of the value.
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + ${V}u]);
  let formBase = workspaceOffset + ${z}u;
  let estimateBase = workspaceOffset + ${F}u;
  let pivotColumn = u32(workspace[formBase]);
  let pivotDeviation = getRoundedDifference(rawValue(row, pivotColumn), workspace[restrictedLevel + 1u + pivotColumn], runtimeZero);
  var restrictedResidual = getRoundedDifference(observed, workspace[restrictedLevel + 1u], runtimeZero);
  restrictedResidual -= workspace[estimateBase + OFFSETS[0] + select(regime, 0u, COMMON[0])] * (workspace[formBase + 1u] + workspace[formBase + ${d+2}u] * pivotDeviation);
  var unrestrictedResidual = getRoundedDifference(observed, workspace[unrestrictedLevel + 1u], runtimeZero);
  unrestrictedResidual -= workspace[unrestrictedLevel];
  for (var column = 1u; column < ${d+1}u; column++) {
    let value = rawValue(row, column);
    let designValue = workspace[formBase + 1u + column] + getRoundedDifference(value, workspace[restrictedLevel + 1u + column], runtimeZero) + workspace[formBase + ${d+2}u + column] * pivotDeviation;
    restrictedResidual -= designValue * workspace[estimateBase + OFFSETS[column] + select(regime, 0u, COMMON[column])];
    unrestrictedResidual -= getRoundedDifference(value, workspace[unrestrictedLevel + 1u + column], runtimeZero) * workspace[workspaceOffset + ${j}u + column * ${O}u + regime];
  }
  (*terms)[0] += restrictedResidual * restrictedResidual;
  (*terms)[1] += unrestrictedResidual * unrestrictedResidual;
  // SSE_restricted - SSE_unrestricted of nested least squares is the squared distance of the fits.
  let fitDifference = restrictedResidual - unrestrictedResidual;
  (*terms)[2] += fitDifference * fitDifference;
}`,partial:e(t,`${n}-residual-partials`,`float32`,W.tileCount*3),output:U,outputSlot:M}),i(t,{id:`${n}-finish`,operation:`GPURestrictedRegimeRegression`,variant:`finish`,invocationCount:1,bindings:[{name:`workspace`,view:U,type:`f32`,access:`read`},{name:`coefficients`,view:r.output.coefficients,type:`f32`,access:`read_write`},{name:`covariance`,view:r.output.covariance,type:`f32`,access:`read_write`},{name:`chow`,view:r.output.chow,type:`f32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],declarations:`${s}\n${c}`,body:`for (var slot = 0u; slot < ${u}u; slot++) { coefficients[coefficientsOffset + slot] = getNaN(); }
for (var slot = 0u; slot < ${u*u}u; slot++) { covariance[covarianceOffset + slot] = getNaN(); }
for (var slot = 0u; slot < 3u; slot++) { chow[chowOffset + slot] = getNaN(); }
var code = u32(workspace[workspaceOffset + 1u]);
let squares = workspace[workspaceOffset + ${M}u]; let fullSquares = workspace[workspaceOffset + ${M+1}u]; let fitSquares = workspace[workspaceOffset + ${M+2}u];
if (code == 0u || code == 3u) { if (!isFiniteBits(squares)) { code = 2u; } }
status[statusOffset] = code; if (code == 1u || code == 2u) { return; }
let count = u32(workspace[workspaceOffset + 0u]);
let variance = squares / f32(count - ${u}u);
for (var slot = 0u; slot < ${u}u; slot++) { coefficients[coefficientsOffset + slot] = workspace[workspaceOffset + 2u + slot]; }
for (var slot = 0u; slot < ${u*u}u; slot++) { covariance[covarianceOffset + slot] = workspace[workspaceOffset + ${A}u + slot] * variance; }
if (code == 0u && !isFiniteBits(fullSquares)) { code = 3u; status[statusOffset] = 3u; }
if (code != 0u) { return; }
chow[chowOffset + 1u] = ${v-u}.0; chow[chowOffset + 2u] = f32(count - ${v}u);
${v>u?`if (fullSquares > 0.0) { chow[chowOffset] = fitSquares / ${v-u}.0 / (fullSquares/f32(count-${v}u)); }`:``}`}),i(t,{id:`${n}-predict`,operation:`GPURestrictedRegimeRegression`,variant:`predict`,invocationCount:b,bindings:[...Y,{name:`coefficients`,view:r.output.coefficients,type:`f32`,access:`read`},{name:`fitted`,view:r.output.fitted,type:`f32`,access:`read_write`}],declarations:C,body:`var prediction = getNaN(); if (included(index)) { prediction = 0.0; let regime = regimes[regimesOffset+index]; for (var column=0u; column<${d+1}u; column++) { let coefficient = OFFSETS[column]+select(regime,0u,COMMON[column]); prediction += rawValue(index,column)*coefficients[coefficientsOffset+coefficient]; } } fitted[fittedOffset+index]=prediction;`})];if(r.output.stability){let e=r.common.flatMap((e,t)=>e?[]:[t]),c=Math.max(1,e.length*(r.regimeCount-1)),f=e.flatMap(e=>Array.from({length:r.regimeCount-1},()=>e)),p=e.flatMap(e=>Array.from({length:r.regimeCount-1},(t,n)=>this.coefficientOffsets[e]+n+1)),m=e.flatMap(e=>Array.from({length:r.regimeCount-1},()=>this.coefficientOffsets[e]));Z.push(i(t,{id:`${n}-stability`,operation:`GPURestrictedRegimeRegression`,variant:`wald-stability`,invocationCount:d+2,bindings:[{name:`workspace`,view:U,type:`f32`,access:`read`},{name:`status`,view:r.output.status,type:`u32`,access:`read`},{name:`stability`,view:r.output.stability,type:`f32`,access:`read_write`}],declarations:`${s}\n${a}\n${l}\n${o}\n${h(c)}
const COLUMNS = array<u32, ${c}>(${(f.length?f:[0]).map(e=>`${e}u`).join(`,`)});
const OFFSETS = array<u32, ${c}>(${(p.length?p:[0]).map(e=>`${e}u`).join(`,`)});
const BASES = array<u32, ${c}>(${(m.length?m:[0]).map(e=>`${e}u`).join(`,`)});`,body:`stability[stabilityOffset + index * 3u] = getNaN(); stability[stabilityOffset + index * 3u + 1u] = 0.0; stability[stabilityOffset + index * 3u + 2u] = getNaN();
if (status[statusOffset] != 0u) { return; }
var selected: array<u32, ${c}>; var count = 0u;
for (var contrast = 0u; contrast < ${f.length}u; contrast++) { if (index == ${d+1}u || COLUMNS[contrast] == index) { selected[count] = contrast; count++; } }
if (count == 0u) { return; }
var normal: array<f32, ${c*c}>; var right: array<f32, ${c}>; var difference: array<f32, ${c}>;
for (var first = 0u; first < ${c}u; first++) { normal[first * ${c+1}u] = 1.0; }
// Each contrast of raw coefficients is formed in the shifted basis (raw = T shifted + t0): the
// rows of T and the origins are differenced first, so the large shifts of two regimes cancel
// before they meet a coefficient or the covariance.
let variance = workspace[workspaceOffset + ${M}u] / (workspace[workspaceOffset + 0u] - ${u}.0);
var contrastRows: array<f32, ${c*u}>; var projected: array<f32, ${c*u}>;
for (var first = 0u; first < count; first++) { let positive = OFFSETS[selected[first]]; let negative = BASES[selected[first]];
  difference[first] = workspace[workspaceOffset + ${R}u + positive] - workspace[workspaceOffset + ${R}u + negative];
  for (var slot = 0u; slot < ${u}u; slot++) { contrastRows[first * ${u}u + slot] = workspace[workspaceOffset + ${L}u + positive * ${u}u + slot] - workspace[workspaceOffset + ${L}u + negative * ${u}u + slot]; } }
// Joint tests: an intercept contrast and a slope contrast of the same regime are almost parallel
// when the predictor has a large mean (the intercept row holds minus the shift of each regime).
// Adding the base regime's shift times the slope contrast to the intercept contrast spans the same
// hypothesis, leaves the statistic unchanged and keeps only the difference of the two shifts.
for (var first = 0u; first < count; first++) { if (COLUMNS[selected[first]] != 0u) { continue; } let regime = OFFSETS[selected[first]] - BASES[selected[first]];
  for (var second = 0u; second < count; second++) { let other = selected[second]; if (COLUMNS[other] == 0u || OFFSETS[other] - BASES[other] != regime) { continue; }
    let weight = contrastRows[first * ${u}u + BASES[other]];
    for (var slot = 0u; slot < ${u}u; slot++) { contrastRows[first * ${u}u + slot] += weight * contrastRows[second * ${u}u + slot]; } } }
for (var first = 0u; first < count; first++) { var value = difference[first];
  for (var slot = 0u; slot < ${u}u; slot++) { value += contrastRows[first * ${u}u + slot] * workspace[workspaceOffset + ${F}u + slot]; }
  difference[first] = value; right[first] = value; }
for (var first = 0u; first < count; first++) { for (var slot = 0u; slot < ${u}u; slot++) { var value = 0.0; for (var inner = 0u; inner < ${u}u; inner++) { value += contrastRows[first * ${u}u + inner] * workspace[workspaceOffset + ${I}u + inner * ${u}u + slot]; } projected[first * ${u}u + slot] = value; } }
for (var first = 0u; first < count; first++) { for (var second = 0u; second < count; second++) { var value = 0.0; for (var slot = 0u; slot < ${u}u; slot++) { value += projected[first * ${u}u + slot] * contrastRows[second * ${u}u + slot]; } normal[first * ${c}u + second] = value * variance; } }
if (!choleskyFactor_${c}(&normal)) { return; } choleskySolve_${c}(&normal, &right);
var statistic = 0.0; for (var contrast = 0u; contrast < count; contrast++) { statistic += difference[contrast] * right[contrast]; }
statistic = max(0.0, statistic); stability[stabilityOffset + index * 3u] = statistic; stability[stabilityOffset + index * 3u + 1u] = f32(count); stability[stabilityOffset + index * 3u + 2u] = getChiSquareSurvivalValue(statistic, f32(count));`}))}return r.robust&&r.output.robust&&Z.push(...q(t,{id:n,rowCount:b,predictorCount:d,regimeCount:O,coefficientCount:u,common:r.common,offsets:this.coefficientOffsets,inputs:Y,declarations:C,workspace:U,layout:W,robust:r.robust,output:r.output.robust,locations:{count:0,status:1,levels:N,estimate:F,inverse:I,transform:L,origin:R,forms:z,runtimeZero:V}})),Z}},Z=[F+.08,.42,.97,.9],Q=A({parameters:N,caption:`Restricted regimes: coefficients (right), Chow F below, fitted map (left).`,createInputs:({random:e,world:t})=>{let n=L(e,t);return{...n,boundary:n.mapWidth/2}},build(e,t,n){let r=t.tracts.count,i=[n.commonIntercept===1,n.commonFirst===1,n.commonSecond===1],a=i.reduce((e,t)=>e+(t?1:2),0),o=e.upload(`predictors`,`float32`,t.predictors),s=e.allocate(`response`,`float32`,r),c=e.allocate(`regimes`,`uint32`,r),l=e.allocate(`coefficients`,`float32`,a),u=e.allocate(`fitted`,`float32`,r),d=e.allocate(`chow`,`float32`,3);return e.graph.add(new X({predictors:o.view,predictorCount:2,response:s.view,regimes:c.view,regimeCount:2,common:i,output:{coefficients:l.view,covariance:e.allocate(`covariance`,`float32`,a**2).view,fitted:u.view,chow:d.view,status:e.allocate(`status`,`uint32`,1).view}})),{outputs:{mesh:P(e,t),fitted:u,coefficients:l,regimes:c,zeros:e.upload(`zeros`,`float32`,new Float32Array(64)),chowStatistic:H(e,`chow`,d,3,0,1)},update:e=>{c.write(Uint32Array.from({length:r},(e,n)=>t.tracts.centers[n*2]<t.boundary?0:1)),s.write(V(t,{noise:.4,coefficients:n=>t.regimes[n]===0?B:[B[0]+.6*e.contrast,B[1]-1.1*e.contrast,B[2]+.9*e.contrast]}))}}},rebuildOn:[`commonIntercept`,`commonFirst`,`commonSecond`],interaction:{kind:`level`,hint:`move the regime break`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let i=Math.round((.15+.7*e.unitX)*t.mapWidth*50)/50,a=i!==t.boundary;t.boundary=i;let o=r(n.chowStatistic);return{rerun:a,glyphs:[{shape:`curtain`,x:i}],readout:`break at x ${(i/t.mapWidth).toFixed(2)} · Chow F ${o?o[0].toFixed(0):`-`}`}}},draw:({inputs:e,outputs:t,world:n})=>{let r=j({labels:[{text:`coefficients (a shared one is one bar)`,at:[(F+.08)*n.width,.9*n.height],anchor:`bottom-left`,offset:[0,3],role:`label`,priority:4},{text:`Chow F`,at:[(F+.08)*n.width,.34*n.height],anchor:`bottom-left`,offset:[0,3],role:`label`,priority:4}]});return[...R(e,t.mesh,t.fitted,{ramp:`sequential`,range:[-2,4]}),{layer:`polygons`,positions:t.mesh.vertices,indices:t.mesh.indices,owners:t.mesh.owners,values:t.regimes,triangleCount:e.tracts.triangleCount,ramp:`categorical`,alpha:.4},...z(t.coefficients,Z,3),I(t.zeros,Z),{layer:`chart`,kind:`bars`,values:t.chowStatistic,color:[.95,.6,.3,.95],range:[0,60],rectangle:[F+.08,.08,.97,.34]},{layer:`text`,...r},{layer:`text`,...M({corner:`top-left`,title:`regime tint`,entries:[{label:`west`,swatch:0},{label:`east`,swatch:1}]})}]}});export{Q as default};