import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{o as n}from"./weights-construction-snapshot-BSTQgOz3.js";import{o as r,s as i,u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as o,D as s,N as c,_ as l,f as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as m,p as h,r as g,u as _}from"./wgsl-common-BKrfDSni.js";import{a as v,c as y}from"./spatial-weights-PUAK1p6Y.js";import{a as b,n as x,r as S}from"./spatial-regression-solve-BI7Ti-Za.js";import{t as C}from"./rounded-difference-wgsl-DgXXQtNj.js";import{c as ee,i as te,s as w,t as T}from"./regression-row-tiles-DVPh92kO.js";import{n as E}from"./dense-solve-wgsl-TACaV1qx.js";import{i as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as O}from"./analysis-validation-error-CvcPbFHS.js";import{n as k}from"./define-run-CmSjKmXo.js";import{c as A,n as j,o as M}from"./text-fVlFSh6m.js";import{Wi as N}from"./entry-preview-BpX85BBF.js";import{_ as P,a as F,c as I,d as L,h as R,l as z,m as B,p as V,t as H}from"./regression-Dh9q1Z7f.js";var U=new WeakSet;function W(e,t,r){let i=new WeakMap,a=e&&n(r(e),i);return{diagnosticWeights:a,lagWeights:t===e?a:t&&n(r(t),i)}}function ne(e,n){let r=n===`named`?e:void 0;if(r&&U.has(r))return r;let i=t(e,[`id`,`predictorCount`,`predictors`,`response`,`mask`,`maximumIterations`,`tolerance`,`parameters`,`spatialDiagnostics`,`spatialLag`,`output`]),a=i.spatialDiagnostics&&t(i.spatialDiagnostics,[`weights`,`output`]),o=i.spatialLag&&t(i.spatialLag,[`weights`,`output`]),{diagnosticWeights:s,lagWeights:c}=W(a?.weights,o?.weights,e=>e),l=Object.freeze({...i,...r?t(r,[`rowCount`]):{},output:t(i.output,[`coefficients`,`standardErrors`,`fitted`,`marginalEffects`,`summary`,`status`]),spatialDiagnostics:a&&Object.freeze({weights:s,output:t(a.output,[`tests`,`status`])}),spatialLag:o&&Object.freeze({weights:c,output:t(o.output,[`coefficients`,`standardErrors`,`status`])})});return r&&U.add(l),l}function re(e,t,n=`weights`){let r;if(t.neighbors.length)r=y(e,t,n);else{for(let[r,i,a]of[[`offsets`,t.offsets,`uint32`],[`neighbors`,t.neighbors,`uint32`],[`weights`,t.weights,`float32`],[`distances`,t.distances,`float32`]])i&&(d(i,[a],`${e} ${n}.${r}`),r!==`offsets`&&O(e,i.length===0,`${n}.${r} length must equal zero neighbor capacity`));l(e,`${n}.offsets length`,t.offsets.length,2),r=t.offsets.length-1,t.information&&O(e,t.information.rowCount===r,`${n}.information.rowCount must equal the row count`)}for(let[r,i]of Object.entries(t.status??{}))i&&(d(i,[`uint32`],`${e} ${n}.status.${r}`),O(e,i.length===1,`${n}.status.${r} must hold exactly one uint32 value`));return r}function G(e){return e===`complete`||e===`converged`?`==`:`!=`}function K(e){return Object.entries(e.status??{}).filter(([e,t])=>t&&![`count`,`requiredCount`,`iterationCount`].includes(e))}function q(e){return Math.ceil(K(e).length/7)+(e.status?.requiredCount||e.status?.count?1:0)}function ie(t,n,r){let a=K(r),o=[],s=[];for(let r=0;r<a.length;r+=7){let c=a.slice(r,r+7),l=e(t,`${n}-weights-incomplete-${r}`,`uint32`,1);o.push(i(t,{id:`${n}-weights-status-${r}`,operation:`GPUProbitRegression`,variant:`weights-status`,invocationCount:1,bindings:[...c.map(([,e],t)=>({name:`flag${t}`,view:e,type:`u32`,access:`read`})),{name:`summary`,view:l,type:`u32`,access:`read_write`}],body:`summary[summaryOffset] = select(0u, 1u, ${c.map(([e],t)=>`flag${t}[flag${t}Offset] ${G(e)} 0u`).join(` || `)});`})),s.push([`incomplete`,l])}if(r.status?.requiredCount||r.status?.count){let a=e(t,`${n}-weights-counter-loss`,`uint32`,1),c=r.status.requiredCount,l=r.status.count;o.push(i(t,{id:`${n}-weights-counts`,operation:`GPUProbitRegression`,variant:`weights-counts`,invocationCount:1,bindings:[{name:`offsets`,view:r.offsets,type:`u32`,access:`read`},...c?[{name:`required`,view:c,type:`u32`,access:`read`}]:[],...l?[{name:`count`,view:l,type:`u32`,access:`read`}]:[],{name:`summary`,view:a,type:`u32`,access:`read_write`}],body:`let first = offsets[offsetsOffset];
let last = offsets[offsetsOffset + ${r.offsets.length-1}u];
let accessible = min(max(first, last) - first, ${r.neighbors.length}u);
let written = ${l?`count[countOffset]`:`accessible`};
summary[summaryOffset] = select(0u, 1u, written > ${r.neighbors.length}u ${c?`|| required[requiredOffset] > min(written, accessible)`:``});`})),s.push([`incomplete`,a])}return{nodes:o,entries:s}}function ae(e,t,n,r){let i=3*(r+1),a=r+2,s=i*(i+a)+1;for(let[c,l]of[[`spatialLag.seed`,n*(r+5)],[`spatialLag.sparseProduct`,n*(r+4)],[`spatialLag.design`,n*(i+a+1)],[`spatialLag.projectedGradients`,n*a],[`spatialLag.firstStagePartials`,te(n).tileCount*s]])o(e.device,t,c,l*4,`reduce the row count or use CPUProbitRegressionOperation`)}function oe(t,n){let{rows:r,columns:a,weights:o,output:s}=n,c=`${n.id}-spatial-lag`,l=a+2,u=a+1,d=3*u,f=u+4,p=u+3,m=d+l+1,_=d*(d+l),v=l*l+l,y=te(r),x=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),S=(n,r)=>e(t,`${c}-${n}`,`float32`,r),C=S(`seed`,r*f),w=S(`sparse-product`,r*p),T=S(`design`,r*m),D=S(`first-moments`,_+1),O=S(`instrument-means`,d+1),k=S(`projection`,d*l+1),A=S(`projected`,r*l),j=S(`second-moments`,v+1),M=S(`solution`,l*l+l+1),N=S(`meat`,l*l),P=`${g}\n${h}
const ROWS: u32 = ${r}u;
const C: u32 = ${a}u;
const P: u32 = ${u}u;
const Q: u32 = ${l}u;
const M: u32 = ${d}u;
const SEED_STRIDE: u32 = ${f}u;
const SPARSE_STRIDE: u32 = ${p}u;
const DESIGN_STRIDE: u32 = ${m}u;`,F=[x(`offsets`,o.offsets,`read`,`u32`),x(`neighbors`,o.neighbors,`read`,`u32`),x(`weights`,o.weights),x(`seed`,C)],I=(e,n,r,a,o=P)=>i(t,{id:`${c}-${e}`,operation:`GPUProbitRegression`,variant:`spatial-lag-${e}`,invocationCount:n,bindings:r,declarations:o,body:a}),L=(e,n,i,a,o,s)=>ee(t,{id:`${c}-${e}`,operation:`GPUProbitRegression`,variant:`spatial-lag-${e}`,rowCount:r,layout:y,sumCount:n,maximumCount:i,bindings:a,declarations:`${P}\nfn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) { ${o} }`,partial:S(`${e}-partial`,y.tileCount*(n+i)),output:s}),R=ie(t,c,o),z=R.entries,B=b**2;return[...R.nodes,I(`seed`,r,[...n.rowBindings,x(`modelStatus`,n.modelStatus,`read`,`u32`),x(`seed`,C,`read_write`)],`let start = seedOffset + index * ${f}u;
for (var slot = 0u; slot < ${f}u; slot++) { seed[start + slot] = getNaN(); }
if (modelStatus[modelStatusOffset] != 0u || !included(index)) { return; }
let design = getDesign(index); var linear = 0.0;
for (var column = 0u; column < P; column++) { linear += design[column] * stateAt(S_ESTIMATE + column); seed[start + 3u + column] = design[column]; }
let fitted = probability(linear); let derivative = density(linear); let scale = inverseSqrt(fitted * (1.0 - fitted));
seed[start] = linear; seed[start + 1u] = derivative * scale;
seed[start + 2u] = (response[responseOffset + index] - fitted + derivative * linear) * scale;
var errorScale = 1.0; for (var column = 0u; column < P; column++) { errorScale += abs(design[column]) * (1.0 + abs(stateAt(S_ESTIMATE + column))); }
seed[start + 3u + P] = ${(n.columns+8)*2**-23} * errorScale;`,n.rowDeclarations),I(`sparse-product`,r,[...F,x(`sparseProduct`,w,`read_write`)],`let start = sparseProductOffset + index * SPARSE_STRIDE;
for (var column = 0u; column < SPARSE_STRIDE; column++) { sparseProduct[start + column] = 0.0; }
let begin = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u];
if (offsets[offsetsOffset] != 0u || end < begin || end > ${o.neighbors.length}u) { sparseProduct[start] = 1.0; return; }
for (var slot = begin; slot < end; slot++) {
 let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
 if (neighbor >= ROWS || neighbor == index || !isFiniteValue(weight) || weight < 0.0 || (slot > begin && neighbors[neighborsOffset + slot - 1u] >= neighbor)) { sparseProduct[start] = 1.0; continue; }
 if (!isFiniteValue(seed[seedOffset + index * SEED_STRIDE]) || !isFiniteValue(seed[seedOffset + neighbor * SEED_STRIDE])) { continue; }
 sparseProduct[start + 1u] += weight * seed[seedOffset + neighbor * SEED_STRIDE];
 for (var column = 0u; column < P; column++) { sparseProduct[start + 2u + column] += weight * seed[seedOffset + neighbor * SEED_STRIDE + 3u + column]; }
 sparseProduct[start + 2u + P] += weight * seed[seedOffset + neighbor * SEED_STRIDE + 3u + P];
}`),I(`design`,r,[...F,x(`sparseProduct`,w),x(`design`,T,`read_write`)],`let start = designOffset + index * DESIGN_STRIDE;
for (var slot = 0u; slot < DESIGN_STRIDE; slot++) { design[start + slot] = 0.0; }
design[start + M + Q] = getNaN();
if (!isFiniteValue(seed[seedOffset + index * SEED_STRIDE])) { return; }
for (var column = 0u; column < P; column++) {
 design[start + column] = seed[seedOffset + index * SEED_STRIDE + 3u + column];
 design[start + P + column] = sparseProduct[sparseProductOffset + index * SPARSE_STRIDE + 2u + column];
}
let begin = min(offsets[offsetsOffset + index], ${o.neighbors.length}u); let end = min(offsets[offsetsOffset + index + 1u], ${o.neighbors.length}u);
for (var slot = begin; slot < end; slot++) {
 let neighbor = neighbors[neighborsOffset + slot]; if (neighbor >= ROWS || !isFiniteValue(seed[seedOffset + neighbor * SEED_STRIDE])) { continue; }
 for (var column = 0u; column < P; column++) { design[start + 2u * P + column] += weights[weightsOffset + slot] * sparseProduct[sparseProductOffset + neighbor * SPARSE_STRIDE + 2u + column]; }
}
let derivative = seed[seedOffset + index * SEED_STRIDE + 1u];
for (var column = 0u; column < P; column++) { design[start + M + column] = derivative * seed[seedOffset + index * SEED_STRIDE + 3u + column]; }
design[start + M + P] = derivative * sparseProduct[sparseProductOffset + index * SPARSE_STRIDE + 1u];
design[start + M + Q] = seed[seedOffset + index * SEED_STRIDE + 2u];`),...L(`instrument-means`,d+1,0,[x(`design`,T)],`let start = designOffset + row * DESIGN_STRIDE; if (!isFiniteValue(design[start + M + Q])) { return; }
for (var column = 1u; column < M; column++) { (*terms)[column] += design[start + column]; } (*terms)[M] += 1.0;`,O),...L(`first-moments`,_,1,[x(`design`,T),x(`sparseProduct`,w),x(`instrumentMeans`,O)],`(*terms)[SUM_COUNT] = max((*terms)[SUM_COUNT], sparseProduct[sparseProductOffset + row * SPARSE_STRIDE]);
let start = designOffset + row * DESIGN_STRIDE; if (!isFiniteValue(design[start + M + Q])) { return; }
for (var first = 0u; first < M; first++) {
 let firstValue = design[start + first] - instrumentMeans[instrumentMeansOffset + first] / max(1.0, instrumentMeans[instrumentMeansOffset + M]);
 for (var second = 0u; second < M; second++) { let secondValue = design[start + second] - instrumentMeans[instrumentMeansOffset + second] / max(1.0, instrumentMeans[instrumentMeansOffset + M]); (*terms)[first * M + second] += firstValue * secondValue; }
 for (var column = 0u; column < Q; column++) { (*terms)[M * M + first * Q + column] += firstValue * design[start + M + column]; }
}`,D),I(`project-solve`,1,[x(`moments`,D),x(`modelStatus`,n.modelStatus,`read`,`u32`),...z.map(([,e],t)=>x(`weightStatus${t}`,e,`read`,`u32`)),x(`projection`,k,`read_write`)],`for (var entry = 0u; entry < M * Q; entry++) { projection[projectionOffset + entry] = 0.0; }
projection[projectionOffset + M * Q] = 1.0;
if (modelStatus[modelStatusOffset] != 0u) { return; }
if (moments[momentsOffset + ${_}u] != 0.0 ${z.map(([e],t)=>`|| weightStatus${t}[weightStatus${t}Offset] ${G(e)} 0u`).join(` `)}) { projection[projectionOffset + M * Q] = 5.0; return; }
projection[projectionOffset + M * Q] = 2.0;
// Select an independent instrument basis in declared order. Each trial uses the shared dense
// factorization; a redundant column is dropped at the same 1e-3 factor-pivot floor as probit.
var selected: array<u32, ${d}>; var rank = 0u;
var factor: array<f32, ${d*d}>;
var factorization: DenseCholesky_${d};
for (var candidate = 0u; candidate < M; candidate++) {
 selected[rank] = candidate;
 for (var row = 0u; row <= rank; row++) { for (var column = 0u; column <= row; column++) { factor[row * M + column] = moments[momentsOffset + selected[row] * M + selected[column]]; } }
 let trial = factorDenseCholesky_${d}(&factor, rank + 1u, true, ${B});
 if (trial.status == 0u) { rank++; }
}
if (rank < Q) { return; }
for (var row = 0u; row < rank; row++) { for (var column = 0u; column <= row; column++) { factor[row * M + column] = moments[momentsOffset + selected[row] * M + selected[column]]; } }
factorization = factorDenseCholesky_${d}(&factor, rank, true, ${B});
if (factorization.status != 0u) { return; }
for (var column = 0u; column < Q; column++) {
 var right: array<f32, ${d}>;
 for (var row = 0u; row < rank; row++) { right[row] = moments[momentsOffset + M * M + selected[row] * Q + column]; }
 if (!solveDenseCholesky_${d}(&factor, &factorization, &right)) { return; }
 for (var row = 0u; row < rank; row++) { projection[projectionOffset + selected[row] * Q + column] = right[row]; }
}
projection[projectionOffset + M * Q] = 0.0;`,`${P}\n${E(d)}`),I(`project`,r,[x(`design`,T),x(`projection`,k),x(`instrumentMeans`,O),x(`projected`,A,`read_write`)],`for (var column = 0u; column < Q; column++) {
 var value = 0.0;
 if (projection[projectionOffset + M * Q] == 0.0 && isFiniteValue(design[designOffset + index * DESIGN_STRIDE + M + Q])) {
  for (var instrument = 0u; instrument < M; instrument++) { let instrumentValue = design[designOffset + index * DESIGN_STRIDE + instrument] - instrumentMeans[instrumentMeansOffset + instrument] / max(1.0, instrumentMeans[instrumentMeansOffset + M]); value += instrumentValue * projection[projectionOffset + instrument * Q + column]; }
 }
 projected[projectedOffset + index * Q + column] = value;
}`),...L(`second-moments`,v,1,[x(`design`,T),x(`projected`,A),x(`sparseProduct`,w)],`let rowTarget = design[designOffset + row * DESIGN_STRIDE + M + Q]; if (!isFiniteValue(rowTarget)) { return; }
if (abs(sparseProduct[sparseProductOffset + row * SPARSE_STRIDE + 1u]) > sparseProduct[sparseProductOffset + row * SPARSE_STRIDE + 2u + P]) { (*terms)[SUM_COUNT] = 1.0; }
for (var first = 0u; first < Q; first++) {
 let value = projected[projectedOffset + row * Q + first]; (*terms)[Q * Q + first] += value * rowTarget;
 for (var second = 0u; second < Q; second++) { (*terms)[first * Q + second] += value * projected[projectedOffset + row * Q + second]; }
}`,j),I(`second-solve`,1,[x(`secondMoments`,j),x(`projection`,k),x(`solution`,M,`read_write`)],`let code = projection[projectionOffset + M * Q]; solution[solutionOffset + Q * Q + Q] = code;
if (code != 0.0) { return; }
solution[solutionOffset + Q * Q + Q] = 3.0;
if (secondMoments[secondMomentsOffset + ${v}u] == 0.0) { return; }
var factor: array<f32, ${l*l}>; var right: array<f32, ${l}>;
for (var row = 0u; row < Q; row++) { right[row] = secondMoments[secondMomentsOffset + Q * Q + row]; for (var column = 0u; column <= row; column++) { factor[row * Q + column] = secondMoments[secondMomentsOffset + row * Q + column]; } }
var factorization = factorDenseCholesky_${l}(&factor, Q, true, ${B});
if (factorization.status != 0u || !solveDenseCholesky_${l}(&factor, &factorization, &right)) { return; }
var inverse: array<f32, ${l*l}>; if (!invertDenseCholesky_${l}(&factor, &factorization, &inverse)) { return; }
for (var entry = 0u; entry < Q * Q; entry++) { solution[solutionOffset + entry] = inverse[entry]; }
for (var column = 0u; column < Q; column++) { solution[solutionOffset + Q * Q + column] = right[column]; }
solution[solutionOffset + Q * Q + Q] = select(0.0, 4.0, abs(right[Q - 1u]) >= 1.0);`,`${P}\n${E(l)}`),...L(`meat`,l*l,0,[x(`design`,T),x(`projected`,A),x(`solution`,M)],`let code = solution[solutionOffset + Q * Q + Q]; if (code != 0.0 && code != 4.0) { return; }
let start = designOffset + row * DESIGN_STRIDE; var residual = design[start + M + Q]; if (!isFiniteValue(residual)) { return; }
for (var column = 0u; column < Q; column++) { residual -= design[start + M + column] * solution[solutionOffset + Q * Q + column]; }
for (var first = 0u; first < Q; first++) { for (var second = 0u; second < Q; second++) { (*terms)[first * Q + second] += residual * residual * projected[projectedOffset + row * Q + first] * projected[projectedOffset + row * Q + second]; } }`,N),I(`publish`,1,[x(`solution`,M),x(`meat`,N),x(`state`,n.state),x(`coefficients`,s.coefficients,`read_write`),x(`errors`,s.standardErrors,`read_write`),x(`status`,s.status,`read_write`,`u32`)],`let code = u32(solution[solutionOffset + Q * Q + Q]); status[statusOffset] = code;
for (var column = 0u; column < Q; column++) { coefficients[coefficientsOffset + column] = getNaN(); errors[errorsOffset + column] = getNaN(); }
if (code != 0u && code != 4u) { return; }
var estimate: array<f32, ${l}>; var errorsResult: array<f32, ${l}>;
var intercept = solution[solutionOffset + Q * Q];
for (var column = 1u; column < P; column++) {
 let slope = solution[solutionOffset + Q * Q + column] * state[stateOffset + ${n.scalesSlot}u + column - 1u]; estimate[column] = slope;
 intercept -= state[stateOffset + ${n.meansSlot}u + column - 1u] * slope;
}
estimate[0] = intercept; estimate[Q - 1u] = solution[solutionOffset + Q * Q + Q - 1u];
for (var column = 0u; column < Q; column++) {
 var transform: array<f32, ${l}>;
 if (column == 0u) { transform[0] = 1.0; for (var other = 1u; other < P; other++) { transform[other] = -state[stateOffset + ${n.meansSlot}u + other - 1u] * state[stateOffset + ${n.scalesSlot}u + other - 1u]; } }
 else if (column < P) { transform[column] = state[stateOffset + ${n.scalesSlot}u + column - 1u]; } else { transform[column] = 1.0; }
 var influence: array<f32, ${l}>;
 for (var row = 0u; row < Q; row++) { for (var other = 0u; other < Q; other++) { influence[row] += solution[solutionOffset + row * Q + other] * transform[other]; } }
 var variance = 0.0; for (var row = 0u; row < Q; row++) { for (var other = 0u; other < Q; other++) { variance += influence[row] * meat[meatOffset + row * Q + other] * influence[other]; } }
 errorsResult[column] = sqrt(max(variance, 0.0));
 if (!isFiniteValue(estimate[column]) || !isFiniteValue(variance) || !isFiniteValue(errorsResult[column])) { status[statusOffset] = 3u; return; }
}
for (var column = 0u; column < Q; column++) { coefficients[coefficientsOffset + column] = estimate[column]; errors[errorsOffset + column] = errorsResult[column]; }`)]}var se=.01,ce=1e-5,le=2**-126;function ue(e,t){let n=t??1e-5;return O(e,Number.isFinite(n)&&n>0&&n<=.01,`tolerance must be a positive finite number at most ${se}; received ${String(n)}`),Math.min(n,ce)}function de(e,t){return Math.max(Math.fround(ue(e,t)),le)}var fe=`fn getProbitStepVerdict(scale: f32, direction: f32, candidate: f32, tolerance: f32) -> u32 {
 let threshold = tolerance * (1.0 + abs(candidate));
 if (!(abs(scale * direction) <= threshold)) { return 0u; }
 if (!(abs(direction) <= threshold)) { return 1u; }
 return 2u;
}`,J=`GPUProbitRegression`,pe=11,me=256,he=64,Y=24,ge=1e-4,_e=14,ve=3,X=6,Z=5;function ye(e){return(e+5)*2**-23}var be=5,xe=class{id;estimatedCommandNodeCount;props;convergenceThreshold;constructor(e){this.props=e=ne(e),this.id=e.id??`probit-regression`;let t=e.response.length,n=e.predictorCount;if(e.spatialLag){O(this.id,re(this.id,e.spatialLag.weights,`spatialLag.weights`)===t,`spatialLag.weights row count must equal response.length`);for(let[t,r]of Object.entries(e.spatialLag.output))d(r,[t===`status`?`uint32`:`float32`],this.id),O(this.id,r.length===(t===`status`?1:n+2),`spatialLag.output.${t} length must equal ${t===`status`?1:n+2}`)}if(e.spatialDiagnostics){let n=e.spatialDiagnostics;if(re(this.id,n.weights)!==t||n.output.tests.length!==6||n.output.status.length!==1)throw Error(`${this.id}: diagnostic shape mismatch`);d(n.output.tests,[`float32`],this.id),d(n.output.status,[`uint32`],this.id),p(this.id,[...Object.values(e.output),...Object.values(n.output)],[e.predictors,e.response,e.mask,...v(n.weights)])}l(this.id,`rows`,t,1,T),l(this.id,`predictorCount`,n,1,pe);let r=e.maximumIterations??he;l(this.id,`maximumIterations`,r,1,me),this.convergenceThreshold=de(this.id,e.tolerance),e.parameters!==void 0&&(d(e.parameters,[`float32`],`${this.id} parameters`,this.id),c(this.id,`parameters`,e.parameters,1),p(this.id,[...Object.values(e.output),...Object.values(e.spatialDiagnostics?.output??{}),...Object.values(e.spatialLag?.output??{})],{parameters:e.parameters}));for(let[r,i,a]of[[e.predictors,`float32`,t*n],[e.response,`float32`,t],[e.mask,`uint32`,t],[e.output.coefficients,`float32`,n+1],[e.output.standardErrors,`float32`,n+1],[e.output.fitted,`float32`,t],[e.output.marginalEffects,`float32`,n],[e.output.summary,`float32`,4],[e.output.status,`uint32`,1]])if(r&&(d(r,[i],this.id),r.length!==a))throw Error(`${this.id}: shape mismatch`);p(this.id,Object.values(e.output),[e.predictors,e.response,e.mask]),D(this.id,Object.fromEntries([...Object.entries(e.output).map(([e,t])=>[`output.${e}`,t]),...Object.entries(e.spatialLag?.output??{}).map(([e,t])=>[`spatialLag.output.${e}`,t]),...Object.entries(e.spatialDiagnostics?.output??{}).map(([e,t])=>[`spatialDiagnostics.output.${e}`,t])])),(e.spatialLag||e.spatialDiagnostics)&&p(this.id,[...Object.values(e.output),...Object.values(e.spatialLag?.output??{}),...Object.values(e.spatialDiagnostics?.output??{})],[e.predictors,e.response,e.mask,...e.spatialLag?[...v(e.spatialLag.weights),...Object.values(e.spatialLag.weights.status??{})]:[],...e.spatialDiagnostics?[...v(e.spatialDiagnostics.weights),...Object.values(e.spatialDiagnostics.weights.status??{})]:[]]),this.estimatedCommandNodeCount=7+6*r+3+5+(e.spatialDiagnostics?4+(e.spatialDiagnostics.weights.status?.requiredCount||e.spatialDiagnostics.weights.status?.count||K(e.spatialDiagnostics.weights).length>4?q(e.spatialDiagnostics.weights):0):0)+(e.spatialLag?15+q(e.spatialLag.weights):0),f(this.id,this.estimatedCommandNodeCount)}getCommandNodes(t){let{id:n,props:o}=this,c=o.response.length,d=o.predictorCount,f=d+1,p=o.maximumIterations??he;o.spatialLag&&(ae(t,n,c,d),s(n,t,[...Object.values(o.spatialLag.output),...v(o.spatialLag.weights),...Object.values(o.spatialLag.weights.status??{})])),l(n,`rows`,c,1,Math.min(T,u(t.device,4*Math.max(d,o.spatialDiagnostics?be:1)))),s(n,t,[o.predictors,o.response,o.mask,...Object.values(o.output)]),o.parameters&&s(`${n} parameters`,t,[o.parameters]);let y=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),b=[y(`predictors`,o.predictors),y(`response`,o.response),...o.mask?[y(`mask`,o.mask,`read`,`u32`)]:[]],E=Se(d),D=te(c),O=e(t,`${n}-state`,`float32`,E.length),k=f+f*(f+1)/2,[A,j]=w(D,k+2),M=r(t,{id:`${n}-iteration-dispatch`,operation:J,shapes:[A,j,A,[62]]}),N=(r,i)=>e(t,`${n}-${r}-partials`,`float32`,D.tileCount*i),P=N(`information`,k+2),F=N(`line-search`,62),I=`fn getOrderKey(value: f32) -> f32 { return bitcast<f32>(0x7f7fffffu - (bitcast<u32>(value) & 0x7fffffffu)); }
fn getOrderKeyMagnitude(key: f32) -> f32 { return bitcast<f32>(0x7f7fffffu - bitcast<u32>(key)); }`,L=`${g}\n${_}\n${m}
fn included(row: u32) -> bool {
 if (${o.mask?`mask[maskOffset + row] == 0u || `:``}!isFiniteBits(response[responseOffset + row])) { return false; }
 for (var column = 0u; column < ${d}u; column++) { if (!isFiniteBits(predictors[predictorsOffset + row * ${d}u + column])) { return false; } } return true;
}
fn probability(value: f32) -> f32 { return clamp(0.5 * erfcValue(-value * 0.7071067811865475), 1e-7, 1.0 - 1e-7); }
fn density(value: f32) -> f32 { return 0.3989422804014327 * exp(-0.5 * value * value); }
// Phi(value) through erfc, so the lower tail keeps its relative accuracy down to the smallest
// normal f32 (value near -13), where it is floored. Called with +eta for a response of 1 and
// -eta for a response of 0 it is the probability of the observed outcome.
fn tailProbability(value: f32) -> f32 { return max(0.5 * erfcValue(-value * 0.7071067811865475), 1.1754944e-38); }
${I}
`,R=`const C: u32 = ${d}u;
const P: u32 = ${f}u;
${Object.entries(E).map(([e,t])=>`const S_${e.replace(/[A-Z]/g,e=>`_${e}`).toUpperCase()}: u32 = ${t}u;`).join(`
`)}
fn stateAt(slot: u32) -> f32 { return state[stateOffset + slot]; }`,z=`${L}\n${R}\n${`${C}
fn getDesign(row: u32) -> array<f32, ${f}> { var design: array<f32, ${f}>; design[0] = 1.0; let runtimeZero = bitcast<u32>(stateAt(S_RUNTIME_ZERO));
 for (var column = 0u; column < C; column++) { design[column + 1u] = getRoundedDifference(predictors[predictorsOffset + row * C + column], stateAt(S_MEANS + column), runtimeZero) * stateAt(S_SCALES + column); } return design; }`}`,B=[...b,y(`state`,O)],V=e=>2*e,H=e=>`${z}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
 if (!included(row)) { return; }
 let design = getDesign(row); let side = 2.0 * response[responseOffset + row] - 1.0;
 var estimate: array<f32, ${f}>; var direction: array<f32, ${f}>;
 for (var column = 0u; column < P; column++) { estimate[column] = stateAt(S_ESTIMATE + column); direction[column] = stateAt(S_DIRECTION + column); }
 var rowMove = 0.0; var rowScale = 0.0; var standsStill = true;
 for (var column = 0u; column < P; column++) {
  let candidate = stateAt(S_SEPARATION_DIRECTION + column); let term = design[column] * candidate; rowMove += term; rowScale += abs(term);
  if (candidate != 0.0) { if (column == 0u) { standsStill = false; } else if (predictors[predictorsOffset + row * C + column - 1u] != stateAt(S_MEANS + column - 1u)) { standsStill = false; } }
 }
 if (!standsStill) {
  let signedMove = side * rowMove; let errorBound = ${a(ye(d))} * rowScale;
  let decided = isFiniteBits(rowScale) && isFiniteBits(rowMove) && rowScale >= 1.0e-30;
  if (decided && signedMove > errorBound) { (*terms)[${V(e)+2}u] = 1.0; }
  else if (decided && signedMove < -errorBound) { (*terms)[${V(e)}u] = 1.0; }
  else { (*terms)[${V(e)+1}u] = 1.0; }
 }
 for (var threshold = 0u; threshold < ${ve}u; threshold++) {
  let thresholdSign = stateAt(S_THRESHOLDS + 3u * threshold + 2u);
  if (thresholdSign == 0.0) { continue; }
  let value = predictors[predictorsOffset + row * C + u32(stateAt(S_THRESHOLDS + 3u * threshold))];
  let thresholdValue = stateAt(S_THRESHOLDS + 3u * threshold + 1u);
  // Exact: a comparison of two float32 values.
  let thresholdMove = thresholdSign * side * select(select(0.0, 1.0, value > thresholdValue), -1.0, value < thresholdValue);
  if (thresholdMove < 0.0) { (*terms)[${V(e)+3}u + 2u * threshold] = 1.0; }
  if (thresholdMove > 0.0) { (*terms)[${V(e)+4}u + 2u * threshold] = 1.0; }
  if (threshold == 0u) {
   if (value <= thresholdValue) { if (value >= 0.0) { (*terms)[${V(e)+9}u] = max((*terms)[${V(e)+9}u], value); (*terms)[${V(e)+10}u] = 1.0; } else { (*terms)[${V(e)+11}u] = max((*terms)[${V(e)+11}u], getOrderKey(value)); } }
   if (value >= thresholdValue) { if (value < 0.0) { (*terms)[${V(e)+12}u] = max((*terms)[${V(e)+12}u], -value); } else { (*terms)[${V(e)+13}u] = max((*terms)[${V(e)+13}u], getOrderKey(value)); } }
  }
 }
${e===1?` for (var column = 0u; column < C; column++) {
  let extremes = ${V(e)+_e}u + ${X}u * column; let value = predictors[predictorsOffset + row * C + column];
  (*terms)[extremes] = max((*terms)[extremes], design[column + 1u]);
  (*terms)[extremes + 1u] = max((*terms)[extremes + 1u], -design[column + 1u]);
  // Exact comparisons with the lowest and the highest value of the column: is there a row
  // above the lowest value with a response of 1, of 0; below the highest value with 1, with 0.
  if (value > stateAt(S_RAW_MINIMUM + column)) { (*terms)[extremes + select(3u, 2u, side > 0.0)] = 1.0; }
  if (value < stateAt(S_RAW_MAXIMUM + column)) { (*terms)[extremes + select(5u, 4u, side > 0.0)] = 1.0; }
 }`:``}
 var scale = 1.0;
 for (var step = 0u; step < ${e}u; step++) {
  var linear = 0.0; for (var column = 0u; column < P; column++) { linear += design[column] * (estimate[column] + scale * direction[column]); }
  let signedLinear = side * linear;
  (*terms)[${e}u + step] = max((*terms)[${e}u + step], select(0.0, abs(linear), signedLinear < 0.0 || !isFiniteBits(linear)));
  (*terms)[step] += log(tailProbability(signedLinear));
  scale *= 0.5;
 }
}`,U=(e,r,i,a,o,s,l=B,u=!1)=>ee(t,{id:`${n}-${e}`,operation:J,variant:e.replace(/-\d+/g,``),rowCount:c,layout:D,sumCount:r,maximumCount:i,bindings:l,declarations:a,partial:s,output:O,outputSlot:o,...u?{tileGate:M.getGate(e.startsWith(`iteration`)&&e.endsWith(`information`)?0:2),mergeGate:M.getGate(e.endsWith(`information`)?1:3)}:{}}),W=(e,r,a,o)=>i(t,{id:`${n}-${e}`,operation:J,variant:e.replace(/iteration-\d+-/,``),invocationCount:1,bindings:r,declarations:a,body:o}),ne=o.parameters?`convergenceTolerance`:a(this.convergenceThreshold),re=o.parameters?`let parameterTolerance = parameters[parametersOffset];
let minimumTolerance = ${a(le)};
var convergenceTolerance = minimumTolerance;
if (isFiniteBits(parameterTolerance)) {
 convergenceTolerance = clamp(parameterTolerance, minimumTolerance, ${a(ce)});
}
`:``,q=[...U(`prepare`,d+2,1,`${L}
const C: u32 = ${d}u;
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
 if (!included(row)) { return; } let outcome = response[responseOffset + row];
 // Binary means the stored bits are +0, -0 or exactly 1.0: a float comparison may flush a subnormal word to zero and admit it.
 let outcomeBits = bitcast<u32>(outcome);
 if (outcomeBits != 0u && outcomeBits != 0x80000000u && outcomeBits != 0x3f800000u) { (*terms)[SUM_COUNT] = 1.0; }
 (*terms)[0] += 1.0; (*terms)[1] += outcome;
 for (var column = 0u; column < C; column++) { (*terms)[2u + column] += predictors[predictorsOffset + row * C + column]; }
}`,E.prepare,N(`prepare`,d+3),b),...U(`variance`,d,Z*d,`${z}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
 if (!included(row)) { return; } let count = stateAt(S_PREPARE);
 for (var column = 0u; column < C; column++) {
  let value = predictors[predictorsOffset + row * C + column]; let difference = value - stateAt(S_PREPARE + 2u + column) / count; (*terms)[column] += difference * difference;
  let extremes = C + ${Z}u * column;
  if (value >= 0.0) { (*terms)[extremes] = max((*terms)[extremes], value); (*terms)[extremes + 1u] = 1.0; (*terms)[extremes + 4u] = max((*terms)[extremes + 4u], getOrderKey(value)); }
  else { (*terms)[extremes + 2u] = max((*terms)[extremes + 2u], getOrderKey(value)); (*terms)[extremes + 3u] = max((*terms)[extremes + 3u], -value); }
 }
}`,E.variance,N(`variance`,6*d),B),W(`initialize`,[y(`state`,O,`read_write`),M.binding],`${R}\n${I}`,`${M.disarmWGSL}
state[stateOffset + S_DONE] = 1.0; state[stateOffset + S_CODE] = 1.0; state[stateOffset + S_COUNTED] = 0.0;
state[stateOffset + S_ITERATIONS] = 0.0; state[stateOffset + S_ITERATION] = 0.0; state[stateOffset + S_LARGEST] = 0.0;
// No direction has been tested for separation yet (no certificate, no undecided direction, no threshold); and a zero the compiler cannot see (the runtime zero of getRoundedDifference).
state[stateOffset + S_SEPARATING] = 0.0; state[stateOffset + S_UNDECIDED] = 0.0; state[stateOffset + S_RUNTIME_ZERO] = 0.0;
for (var slot = 0u; slot < 9u; slot++) { state[stateOffset + S_THRESHOLDS + slot] = 0.0; }
// The lowest and highest raw value of every column, from the order-key maxima of the variance pass.
for (var column = 0u; column < C; column++) {
 let extremes = S_VARIANCE + C + ${Z}u * column;
 var highest = stateAt(extremes); if (stateAt(extremes + 1u) == 0.0) { highest = -getOrderKeyMagnitude(stateAt(extremes + 2u)); }
 var lowest = -stateAt(extremes + 3u); if (stateAt(extremes + 3u) == 0.0) { lowest = getOrderKeyMagnitude(stateAt(extremes + 4u)); }
 state[stateOffset + S_RAW_MINIMUM + column] = lowest; state[stateOffset + S_RAW_MAXIMUM + column] = highest;
}
for (var column = 0u; column < P; column++) { state[stateOffset + S_ESTIMATE + column] = 0.0; state[stateOffset + S_DIRECTION + column] = 0.0; state[stateOffset + S_SEPARATION_DIRECTION + column] = 0.0; }
let count = stateAt(S_PREPARE); let successes = stateAt(S_PREPARE + 1u);
for (var column = 0u; column < C; column++) { state[stateOffset + S_MEANS + column] = stateAt(S_PREPARE + 2u + column) / count; state[stateOffset + S_SCALES + column] = 0.0; }
if (stateAt(S_PREPARE + C + 2u) != 0.0) { state[stateOffset + S_CODE] = 4.0; return; }
state[stateOffset + S_COUNTED] = 1.0;
if (count <= f32(P)) { return; } if (successes == 0.0 || successes == count) { state[stateOffset + S_CODE] = 4.0; return; }
for (var column = 0u; column < C; column++) { let variance = stateAt(S_VARIANCE + column); if (!(variance > 0.0)) { state[stateOffset + S_CODE] = 2.0; return; } state[stateOffset + S_SCALES + column] = sqrt(count / variance); }
// Likelihood noise floor: the tiled pairwise sum is good to a few eps * |loglik|, the per-row log/erfc errors add roughly sqrt(count) of that.
state[stateOffset + S_NOISE] = 4.0 * 1.1920929e-7 * max(1.0, sqrt(count));
state[stateOffset + S_CODE] = 3.0; state[stateOffset + S_DONE] = 0.0;
${M.armWGSL}`),...U(`initial-likelihood`,1,15+X*d,H(1),E.current,N(`initial-likelihood`,16+X*d))];for(let e=0;e<=p;e++){let t=`iteration-${e}`;if(q.push(...U(`${t}-information`,k,2,`${z}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
 if (!included(row)) { return; } let design = getDesign(row);
 var linear = 0.0; for (var column = 0u; column < P; column++) { linear += design[column] * stateAt(S_ESTIMATE + column); }
 if (!isFiniteBits(linear)) { (*terms)[SUM_COUNT + 1u] = 1.0; return; }
 (*terms)[SUM_COUNT] = max((*terms)[SUM_COUNT], abs(linear));
 // Score (y - p) phi / (p (1 - p)) and weight phi^2 / (p (1 - p)) as ratios of the density to
 // the two tail probabilities, which stay accurate where p or 1 - p is below float32 rounding.
 let side = 2.0 * response[responseOffset + row] - 1.0; let derivative = density(linear);
 let observedRatio = derivative / tailProbability(side * linear); let score = side * observedRatio; let weight = observedRatio * (derivative / tailProbability(-side * linear));
 var slot = P;
 for (var first = 0u; first < P; first++) { (*terms)[first] += design[first] * score; for (var second = first; second < P; second++) { (*terms)[slot] += design[first] * design[second] * weight; slot++; } }
}`,E.information,P,B,!0),W(`${t}-solve`,[y(`state`,O,`read_write`),M.binding],`${g}\n${_}\n${R}\n${h}\n${I}\n${x(f)}\n${S(f)}`,`if (stateAt(S_DONE) != 0.0) { return; }
let iteration = u32(stateAt(S_ITERATION)); state[stateOffset + S_ITERATION] = f32(iteration + 1u);
let informationSums = ${k}u;
let extremes = S_CURRENT + 16u;
// A column separates at its lowest (or highest) value when the rows above (below) that value all have the same response: the direction that moves exactly those rows moves none of them towards the wrong side, and the rows at the value itself stand still. The four flags of the initial pass are exact comparisons of raw values, so this is a certificate, and it does not depend on the fit (an indicator of a group of rows that all have a response of 1 is the usual case).
for (var column = 0u; column < C; column++) { let flags = extremes + ${X}u * column + 2u; if ((stateAt(flags) != 0.0) != (stateAt(flags + 1u) != 0.0) || (stateAt(flags + 2u) != 0.0) != (stateAt(flags + 3u) != 0.0)) { state[stateOffset + S_SEPARATING] = 1.0; } }
// A linear predictor that overflowed: the fit cannot go on. Not converged (status 3, the iterate is written); separated only with a certificate.
if (stateAt(S_INFORMATION + informationSums + 1u) != 0.0) { state[stateOffset + S_CODE] = select(3.0, 4.0, stateAt(S_SEPARATING) == 1.0); state[stateOffset + S_DONE] = 1.0; ${M.disarmWGSL} return; }
state[stateOffset + S_LARGEST] = stateAt(S_INFORMATION + informationSums);
var information: array<f32, ${f*f}>; var gradient: array<f32, ${f}>; var slot = P;
for (var first = 0u; first < P; first++) { gradient[first] = stateAt(S_INFORMATION + first); for (var second = first; second < P; second++) { let value = stateAt(S_INFORMATION + slot); slot++; information[first * P + second] = value; information[second * P + first] = value; } }
// A singular information matrix at the start is a collinear design (status 2). With a certificate of separation it means the rows that still carry information no longer span the design: the fit is running away (status 4).
if (!choleskyFactorLimited_${f}(&information)) { state[stateOffset + S_CODE] = select(2.0, 4.0, stateAt(S_SEPARATING) == 1.0); state[stateOffset + S_DONE] = 1.0; ${M.disarmWGSL} return; }
for (var entry = 0u; entry < ${f*f}u; entry++) { state[stateOffset + S_FACTOR + entry] = information[entry]; }
if (stateAt(S_CODE) == 0.0 || iteration == ${p}u) { state[stateOffset + S_DONE] = 1.0; ${M.disarmWGSL} return; }
choleskySolve_${f}(&information, &gradient);
for (var column = 0u; column < P; column++) { state[stateOffset + S_DIRECTION + column] = gradient[column]; }
// The candidates of the separation tests, from the Fisher direction with its rounding taken out. Any direction that provably moves no row towards the wrong side certifies separation, however it was found, so nothing done here can produce a false certificate; it only decides whether a true one is seen.
// (a) A coefficient that has settled has a direction that is rounding of the score sums: a column whose largest contribution to any row is below ${ge} of the largest contribution of any column is dropped.
var contributions: array<f32, ${f}>; var largestContribution = 0.0;
for (var column = 1u; column < P; column++) { let extent = max(stateAt(extremes + ${X}u * (column - 1u)), stateAt(extremes + ${X}u * (column - 1u) + 1u)); contributions[column] = abs(gradient[column]) * extent; largestContribution = max(largestContribution, contributions[column]); }
let noiseLevel = ${a(ge)} * largestContribution;
var candidate: array<f32, ${f}>; candidate[0] = gradient[0]; var lowCorner = gradient[0]; var highCorner = gradient[0]; var keptCount = 0u; var keptColumn = 1u;
for (var column = 1u; column < P; column++) { if (contributions[column] >= noiseLevel && largestContribution > 0.0) { candidate[column] = gradient[column]; keptCount++; keptColumn = column; lowCorner += gradient[column] * -stateAt(extremes + ${X}u * (column - 1u) + 1u); highCorner += gradient[column] * stateAt(extremes + ${X}u * (column - 1u)); } }
// (b) The intercept of the centered model compensates the kept columns for the rows they do not touch (the rows outside a small group that an indicator separates): for those rows the move is a difference of two equal terms, each a fraction of the group's share of the rows, and its rounding grows against them as the group shrinks. When the move of a row at the low (or the high) end of every kept column is itself below the noise level, the intercept is set so that such a row does not move at all.
if (abs(lowCorner) <= noiseLevel && abs(lowCorner) <= abs(highCorner)) { candidate[0] = gradient[0] - lowCorner; } else if (abs(highCorner) <= noiseLevel) { candidate[0] = gradient[0] - highCorner; }
for (var column = 0u; column < P; column++) { state[stateOffset + S_SEPARATION_DIRECTION + column] = candidate[column]; }
// (c) A candidate with one column is the direction sign * (x - value) of that predictor: the value is where the candidate changes sign, and the move of a row is then decided by comparing its predictor with the value, which is exact, where the float32 sum of two terms that cancel is not. The line-search pass also reports the data values next to it, which are the thresholds of the following pass.
var thresholdSign = 0.0; var thresholdValue = 0.0;
if (keptCount == 1u) {
 let predictor = keptColumn - 1u; let slope = candidate[keptColumn] * stateAt(S_SCALES + predictor);
 thresholdSign = select(select(0.0, 1.0, slope > 0.0), -1.0, slope < 0.0);
 thresholdValue = stateAt(S_MEANS + predictor) - candidate[0] / slope;
 if (!isFiniteValue(thresholdValue)) { thresholdSign = 0.0; thresholdValue = 0.0; }
 state[stateOffset + S_THRESHOLDS] = f32(predictor);
}
state[stateOffset + S_THRESHOLDS + 1u] = thresholdValue; state[stateOffset + S_THRESHOLDS + 2u] = thresholdSign;`)),e===p)break;q.push(...U(`${t}-line-search`,Y,38,H(Y),E.lineSearch,F,B,!0),W(`${t}-decide`,[y(`state`,O,`read_write`),M.binding,...o.parameters?[y(`parameters`,o.parameters)]:[]],`${_}\n${R}\n${I}\n${fe}`,`if (stateAt(S_DONE) != 0.0) { return; }
// Separation is certified by a direction that provably moves some row towards the right side and no row towards the wrong side: the candidate direction when the sign of every row's move was decided, or a single-column threshold (exact comparisons). Data that are not separated have no such direction. The certificate is kept once found, because the directions of a separated fit end as rounding (the score of the separated rows falls below the float32 noise of the score sums near a linear predictor of 6).
let separation = S_LINE_SEARCH + 48u;
let movesWrong = stateAt(separation) != 0.0; let undecided = stateAt(separation + 1u) != 0.0; let movesRight = stateAt(separation + 2u) != 0.0;
var certified = movesRight && !movesWrong && !undecided;
for (var threshold = 0u; threshold < ${ve}u; threshold++) { if (stateAt(S_THRESHOLDS + 3u * threshold + 2u) != 0.0 && stateAt(separation + 3u + 2u * threshold) == 0.0 && stateAt(separation + 4u + 2u * threshold) != 0.0) { certified = true; } }
if (certified) { state[stateOffset + S_SEPARATING] = 1.0; }
// A candidate that moves no row towards the wrong side as far as float32 can tell, but leaves the sign of some row undecided, is not a certificate. It is remembered, because a step that later falls below the tolerance on such data may be rounding and not a maximum: the fit is then status 3, not 0.
if (movesRight && !movesWrong && undecided) { state[stateOffset + S_UNDECIDED] = 1.0; }
// The data values next to the current threshold become the thresholds of the next pass: a column that separates at a value where both outcomes occur needs that value exactly.
let thresholdSign = stateAt(S_THRESHOLDS + 2u); var lowerSign = 0.0; var lowerValue = 0.0; var upperSign = 0.0; var upperValue = 0.0;
if (thresholdSign != 0.0) {
 if (stateAt(separation + 10u) != 0.0) { lowerValue = stateAt(separation + 9u); lowerSign = thresholdSign; } else if (stateAt(separation + 11u) > 0.0) { lowerValue = -getOrderKeyMagnitude(stateAt(separation + 11u)); lowerSign = thresholdSign; }
 if (stateAt(separation + 12u) > 0.0) { upperValue = -stateAt(separation + 12u); upperSign = thresholdSign; } else if (stateAt(separation + 13u) > 0.0) { upperValue = getOrderKeyMagnitude(stateAt(separation + 13u)); upperSign = thresholdSign; }
}
state[stateOffset + S_THRESHOLDS + 3u] = stateAt(S_THRESHOLDS); state[stateOffset + S_THRESHOLDS + 4u] = lowerValue; state[stateOffset + S_THRESHOLDS + 5u] = lowerSign;
state[stateOffset + S_THRESHOLDS + 6u] = stateAt(S_THRESHOLDS); state[stateOffset + S_THRESHOLDS + 7u] = upperValue; state[stateOffset + S_THRESHOLDS + 8u] = upperSign;
let current = stateAt(S_CURRENT); let noiseScale = stateAt(S_NOISE);
var scale = 1.0; var accepted = false; var chosen = 0u;
for (var attempt = 0u; attempt < ${Y}u; attempt++) {
 let candidateLikelihood = stateAt(S_LINE_SEARCH + attempt); let lastLargestLinear = stateAt(S_LINE_SEARCH + ${Y}u + attempt);
 // Halve the step until the likelihood does not decrease beyond its noise and every row the step puts on the wrong side stays bounded (|eta| <= 12, the largest value the line-search pass reports); rows on the right side are not bounded.
 let likelihoodAccepts = candidateLikelihood >= current - noiseScale * (abs(current) + 1.0) && isFiniteBits(candidateLikelihood);
 if (likelihoodAccepts && lastLargestLinear <= 12.0) { accepted = true; chosen = attempt; break; }
 // A step shortened here, by the bound or by the likelihood, is tested against its full direction below (verdict 1).
 scale *= 0.5; }
if (!accepted) { state[stateOffset + S_DONE] = 1.0; ${M.disarmWGSL} return; }
// Per coefficient, so that one large coefficient cannot certify an unrelated small one: the verdict is the minimum of getProbitStepVerdict over the coefficients (0 step too large, 1 step small but full direction large, 2 both small).
${re}var verdict = 2u;
for (var column = 0u; column < P; column++) { let direction = stateAt(S_DIRECTION + column); let candidate = stateAt(S_ESTIMATE + column) + scale * direction; verdict = min(verdict, getProbitStepVerdict(scale, direction, candidate, ${ne})); state[stateOffset + S_ESTIMATE + column] = candidate; }
state[stateOffset + S_CURRENT] = stateAt(S_LINE_SEARCH + chosen); state[stateOffset + S_ITERATIONS] = stateAt(S_ITERATIONS) + 1.0;
if (verdict != 0u) {
 // A small accepted step means convergence only when the full Fisher step is small too. A step shortened by the bound or by likelihood backtracking cannot certify a large full direction: not converged (the code stays 3 and the iterate is written).
 if (verdict == 1u) { state[stateOffset + S_DONE] = 1.0; ${M.disarmWGSL} return; }
 // Separated data have no maximum to converge to: a small step there is a step along the separating direction below the tolerance, or rounding. Status 4, not 0.
 if (stateAt(S_SEPARATING) == 1.0) { state[stateOffset + S_CODE] = 4.0; state[stateOffset + S_DONE] = 1.0; ${M.disarmWGSL} return; }
 // A direction of this fit could not be told from a separating one: the small step is not accepted as a maximum (the code stays 3).
 if (stateAt(S_UNDECIDED) == 1.0) { state[stateOffset + S_DONE] = 1.0; ${M.disarmWGSL} return; }
 state[stateOffset + S_CODE] = 0.0; }`))}if(q.push(W(`finish`,[y(`state`,O),y(`coefficients`,o.output.coefficients,`read_write`),y(`errors`,o.output.standardErrors,`read_write`),y(`summary`,o.output.summary,`read_write`),y(`status`,o.output.status,`read_write`,`u32`)],`${g}\n${R}\n${h}\n${x(f)}`,`for (var column = 0u; column < P; column++) { coefficients[coefficientsOffset + column] = getNaN(); errors[errorsOffset + column] = getNaN(); }
for (var slot = 0u; slot < 4u; slot++) { summary[summaryOffset + slot] = getNaN(); }
let code = u32(stateAt(S_CODE)); status[statusOffset] = code;
if (stateAt(S_COUNTED) == 0.0) { return; }
summary[summaryOffset] = stateAt(S_PREPARE); summary[summaryOffset + 3u] = 0.0;
if (code == 1u || code == 2u || code == 4u) { return; }
// Separation: a direction that provably moves no row towards the wrong side was found, so there is no maximum, however the fit ended. An unfinished fit of data without a certificate stays status 3 and publishes its iterate, however large its linear predictors are.
if (stateAt(S_SEPARATING) == 1.0) { status[statusOffset] = 4u; return; }
var information: array<f32, ${f*f}>; for (var entry = 0u; entry < ${f*f}u; entry++) { information[entry] = stateAt(S_FACTOR + entry); }
var intercept = stateAt(S_ESTIMATE); var interceptTransform: array<f32, ${f}>; interceptTransform[0] = 1.0;
for (var column = 0u; column < C; column++) { let scale = stateAt(S_SCALES + column); let mean = stateAt(S_MEANS + column); let coefficient = stateAt(S_ESTIMATE + column + 1u) * scale; coefficients[coefficientsOffset + column + 1u] = coefficient; intercept -= mean * coefficient; interceptTransform[column + 1u] = -mean * scale; if (code == 0u) { errors[errorsOffset + column + 1u] = scale * sqrt(choleskyInverseDiagonal_${f}(&information, column + 1u)); } }
coefficients[coefficientsOffset] = intercept;
if (code == 0u) { var solved = interceptTransform; choleskySolve_${f}(&information, &solved); var variance = 0.0; for (var column = 0u; column < P; column++) { variance += solved[column] * interceptTransform[column]; } errors[errorsOffset] = sqrt(max(variance, 0.0)); }
let current = stateAt(S_CURRENT);
summary[summaryOffset + 1u] = current; summary[summaryOffset + 2u] = -2.0 * current; summary[summaryOffset + 3u] = stateAt(S_ITERATIONS);`),i(t,{id:`${n}-predict`,operation:J,variant:`predict`,invocationCount:c,bindings:[...B,y(`status`,o.output.status,`read`,`u32`),y(`fitted`,o.output.fitted,`read_write`)],declarations:z,body:`var prediction = getNaN(); let code = status[statusOffset]; if ((code == 0u || code == 3u) && included(index)) { let design = getDesign(index); var linear = 0.0; for (var column = 0u; column < P; column++) { linear += design[column] * stateAt(S_ESTIMATE + column); } if (isFiniteBits(linear)) { prediction = probability(linear); } } fitted[fittedOffset + index] = prediction;`}),...U(`effects`,2,0,`${z}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
 if (!included(row)) { return; } let design = getDesign(row); var linear = 0.0;
 for (var column = 0u; column < P; column++) { linear += design[column] * stateAt(S_ESTIMATE + column); }
 (*terms)[0] += density(linear); (*terms)[1] += 1.0;
}`,E.effects,N(`effects`,2),B),i(t,{id:`${n}-effects`,operation:J,variant:`average-marginal-effects`,invocationCount:d,bindings:[y(`state`,O),y(`coefficients`,o.output.coefficients),y(`effects`,o.output.marginalEffects,`read_write`)],declarations:R,body:`effects[effectsOffset + index] = stateAt(S_EFFECTS) / stateAt(S_EFFECTS + 1u) * coefficients[coefficientsOffset + index + 1u];`})),o.spatialDiagnostics){let r=o.spatialDiagnostics,a=K(r.weights),l=r.weights.status?.requiredCount||r.weights.status?.count||a.length>4?ie(t,`${n}-diagnostic`,r.weights):{nodes:[],entries:a},u=l.entries,d=r.weights.neighbors.length,f=e(t,`${n}-diagnostic-residuals`,`float32`,c*be);s(n,t,[...Object.values(r.output),...v(r.weights),...Object.values(r.weights.status??{})]),q.push(...l.nodes,i(t,{id:`${n}-diagnostic-residuals`,operation:J,variant:`generalized-residuals`,invocationCount:c,bindings:[...B,y(`fitted`,o.output.fitted),y(`residuals`,f,`read_write`)],declarations:z,body:`for (var slot = 0u; slot < 5u; slot++) { residuals[residualsOffset + index * 5u + slot] = getNaN(); }
let fittedProbability = fitted[fittedOffset + index]; let observed = response[responseOffset + index];
if (!isFiniteBits(observed) || !isFiniteBits(fittedProbability) || !(fittedProbability > 0.0 && fittedProbability < 1.0) ${o.mask?`|| mask[maskOffset + index] == 0u`:``}) { return; }
let design = getDesign(index); var linear = 0.0; for (var column = 0u; column < P; column++) { linear += design[column] * stateAt(S_ESTIMATE + column); }
let rowDensity = density(linear); let variance = fittedProbability * (1.0 - fittedProbability); let naive = observed - fittedProbability;
residuals[residualsOffset + index * 5u] = naive; residuals[residualsOffset + index * 5u + 1u] = rowDensity * naive / variance; residuals[residualsOffset + index * 5u + 2u] = naive / sqrt(variance); residuals[residualsOffset + index * 5u + 3u] = variance; residuals[residualsOffset + index * 5u + 4u] = rowDensity * rowDensity / variance;`}),...U(`diagnostics`,7,1,`${_}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
 let retained = isFiniteBits(residuals[residualsOffset + row * 5u]);
 if (retained) { (*terms)[0] += 1.0; (*terms)[1] += residuals[residualsOffset + row * 5u + 4u]; }
 let begin = offsets[offsetsOffset + row]; let end = offsets[offsetsOffset + row + 1u]; if (offsets[offsetsOffset] != 0u || end < begin || end > ${d}u) { (*terms)[SUM_COUNT] = 1.0; return; }
 for (var slot = begin; slot < end; slot++) { let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot]; if (neighbor >= ROW_COUNT || neighbor == row || !isFiniteBits(weight) || weight < 0.0 || (slot > begin && neighbors[neighborsOffset + slot - 1u] >= neighbor)) { (*terms)[SUM_COUNT] = 1.0; return; }
 if (!retained || !isFiniteBits(residuals[residualsOffset + neighbor * 5u])) { continue; }
 var reciprocal = 0.0; for (var other = offsets[offsetsOffset + neighbor]; other < min(offsets[offsetsOffset + neighbor + 1u], ${d}u); other++) { if (neighbors[neighborsOffset + other] == row) { reciprocal = weights[weightsOffset + other]; } }
 let contribution = weight * (weight + reciprocal); (*terms)[2] += contribution; (*terms)[3] += contribution * residuals[residualsOffset + row * 5u + 3u] * residuals[residualsOffset + neighbor * 5u + 3u];
 (*terms)[4] += weight * residuals[residualsOffset + row * 5u] * residuals[residualsOffset + neighbor * 5u]; (*terms)[5] += weight * residuals[residualsOffset + row * 5u + 1u] * residuals[residualsOffset + neighbor * 5u + 1u]; (*terms)[6] += weight * residuals[residualsOffset + row * 5u + 2u] * residuals[residualsOffset + neighbor * 5u + 2u]; }
}`,E.diagnostics,N(`diagnostics`,8),[y(`offsets`,r.weights.offsets,`read`,`u32`),y(`neighbors`,r.weights.neighbors,`read`,`u32`),y(`weights`,r.weights.weights),y(`residuals`,f)]),i(t,{id:`${n}-spatial-diagnostics`,operation:J,variant:`pinkse-kp-pinkse-slade`,invocationCount:1,bindings:[y(`state`,O),...u.map(([,e],t)=>y(`weightStatus${t}`,e,`read`,`u32`)),y(`modelStatus`,o.output.status,`read`,`u32`),y(`tests`,r.output.tests,`read_write`),y(`diagnosticStatus`,r.output.status,`read_write`,`u32`)],declarations:`${g}\n${m}\n${R}`,body:`diagnosticStatus[diagnosticStatusOffset] = 1u; ${Array.from({length:6},(e,t)=>`tests[testsOffset + ${t}u] = getNaN();`).join(` `)} if (modelStatus[modelStatusOffset] != 0u) { return; }
${u.map(([e],t)=>`if (weightStatus${t}[weightStatus${t}Offset] ${G(e)} 0u) { diagnosticStatus[diagnosticStatusOffset] = 2u; return; }`).join(`
`)}
if (stateAt(S_DIAGNOSTICS + 7u) != 0.0) { diagnosticStatus[diagnosticStatusOffset] = 2u; return; }
let count = stateAt(S_DIAGNOSTICS); var information = stateAt(S_DIAGNOSTICS + 1u); let trace = stateAt(S_DIAGNOSTICS + 2u); let varianceTrace = stateAt(S_DIAGNOSTICS + 3u);
let naiveProduct = stateAt(S_DIAGNOSTICS + 4u); let generalizedProduct = stateAt(S_DIAGNOSTICS + 5u); let standardizedProduct = stateAt(S_DIAGNOSTICS + 6u);
if (!(count > 0.0)) { return; } diagnosticStatus[diagnosticStatusOffset] = 3u; information /= count; if (!(trace > 0.0 && varianceTrace > 0.0 && information > 0.0)) { return; }
let pinkse = generalizedProduct * generalizedProduct / (information * information * trace); let kelejian = naiveProduct / sqrt(varianceTrace); let slade = standardizedProduct * standardizedProduct / trace;
tests[testsOffset] = pinkse; tests[testsOffset + 1u] = erfcValue(sqrt(pinkse * 0.5)); tests[testsOffset + 2u] = kelejian; tests[testsOffset + 3u] = erfcValue(abs(kelejian) * 0.7071067811865476); tests[testsOffset + 4u] = slade; tests[testsOffset + 5u] = erfcValue(sqrt(slade * 0.5)); diagnosticStatus[diagnosticStatusOffset] = 0u;`}))}return o.spatialLag&&q.push(...oe(t,{id:n,rows:c,columns:d,predictors:o.predictors,modelStatus:o.output.status,weights:o.spatialLag.weights,output:o.spatialLag.output,rowBindings:B,rowDeclarations:z,state:O,meansSlot:E.means,scalesSlot:E.scales})),q}};function Se(e){let t=e+1,n=0,r=e=>{let t=n;return n+=e,t};return{prepare:r(e+3),variance:r(6*e),rawMinimum:r(e),rawMaximum:r(e),means:r(e),scales:r(e),code:r(1),done:r(1),counted:r(1),iterations:r(1),iteration:r(1),current:r(16+X*e),noise:r(1),largest:r(1),separating:r(1),undecided:r(1),thresholds:r(9),runtimeZero:r(1),estimate:r(t),direction:r(t),separationDirection:r(t),factor:r(t*t),information:r(t+t*(t+1)/2+2),lineSearch:r(62),effects:r(2),diagnostics:r(8),length:n}}var Q=[-1.2,2.4,-1.8],Ce=[[0,1],[.3,2],[.55,3],[.8,8]],$=[F+.08,.08,.97,.34],we=H[1]/4;function Te(e){return j({rectangle:M(e,$),x:{categories:[`x1`,`x2`]},y:{range:[-we,we],ticks:[-.5,0,.5]}})}var Ee=k({parameters:N,caption:`Fitted probabilities (left), probit coefficients against the truth (upper right), and marginal effects on probability (lower right).`,createInputs:({random:e,world:t})=>z(e,t),build(e,t,n){let r=t.tracts.count,i=e.upload(`predictors`,`float32`,t.predictors),a=e.allocate(`response`,`float32`,r),o=e.allocate(`coefficients`,`float32`,3),s=e.allocate(`fitted`,`float32`,r),c=e.allocate(`marginal-effects`,`float32`,2);e.graph.add(new xe({predictors:i.view,predictorCount:2,response:a.view,maximumIterations:n.maximumIterations,output:{coefficients:o.view,standardErrors:e.allocate(`standard-errors`,`float32`,3).view,fitted:s.view,marginalEffects:c.view,summary:e.allocate(`summary`,`float32`,4).view,status:e.allocate(`status`,`uint32`,1).view}}));let l=I(e,o,1,Q,[`int`,`x1`,`x2`]);return{outputs:{mesh:P(e,t),fitted:s,response:a,marginalEffects:c,panel:l},update:e=>{a.write(Float32Array.from({length:r},(n,r)=>+(Q[0]+Q[1]*t.predictors[r*2]+Q[2]*t.predictors[r*2+1]+t.normals[r]*e.noise>0))),l.truth.write(Float32Array.from(Q,t=>t/e.noise))}}},rebuildOn:[`maximumIterations`],buildCache:5,interaction:{kind:`time`,hint:`step the iterations`,rest:[.9,.5],resolve(e,{outputs:t,peek:n,values:r}){let i=Ce.reduce((t,[n,r])=>e.unitX>=n?r:t,1),a=n(t.panel.estimates),o=e.x;return{settle:{maximumIterations:i},glyphs:[{shape:`curtain`,x:o}],readout:`maximumIterations ${i} · x1 ${a?a[1].toFixed(2):`-`} (true ${(Q[1]/r.noise).toFixed(2)})`}}},draw:({inputs:e,outputs:t,world:n,theme:r})=>{let i=Te(n);return[...B(e,t.mesh,t.fitted,{ramp:`sequential`,range:[0,1]}),{layer:`dots`,positions:t.mesh.centers,values:t.response,ramp:`sequential`,range:[0,1],radius:3.2},...L(t.panel,{rectangle:[F+.08,.42,.97,.9],world:n,ink:r.ink}),{layer:`text`,...i.grid},...V(t.marginalEffects,$,we),R(t.panel.zeros,$),{layer:`text`,...A(i,{labels:[{text:`P(y = 1)`,at:[e.mapWidth/2,n.height],offset:[0,-8],role:`label`,priority:4},{text:`Probit fit`,at:[(F+.08)*n.width,n.height],anchor:`top-left`,offset:[0,-4],role:`label`,priority:4},{text:`Marginal effects`,at:[(F+.08)*n.width,$[3]*n.height],anchor:`bottom-left`,offset:[0,3],role:`label`,priority:4}]})}]}});export{Te as createProbitMarginalAxes,Ee as default};