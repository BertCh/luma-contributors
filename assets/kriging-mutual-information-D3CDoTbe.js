import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,c as n,i as r,n as i,o as a,r as o,s}from"./gpu-kriging-variance-reduction-24wIgfjX.js";import{C as c,D as l,N as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as h,n as g,r as _}from"./construction-snapshot-DoJVhTks.js";import{a as v,i as ee}from"./graph-chunk-dispatch-DLy3DHz3.js";import{h as y,p as b,r as te}from"./wgsl-common-BKrfDSni.js";import{m as ne,o as x,s as re,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{mm as T}from"./entry-preview-BpX85BBF.js";import{n as E}from"./gather-45TOX1fq.js";var D=`
${t}
${o}
fn readSite(row: u32) -> vec2f {
  if (row >= CANDIDATE_START) { return readCandidate(row - CANDIDATE_START); }
  if (row >= TARGET_COUNT) { return readObservation(row - TARGET_COUNT); }
  let offset = targetsOffset + 2u * row;
  return vec2f(targets[offset], targets[offset + 1u]);
}

fn hasCoincidentSite(position: vec2f, startRow: u32, endRow: u32) -> bool {
  // Searches only the fixed design list: at most 256 targets or 32 observations.
  for (var site = startRow; site < endRow; site++) {
    if (all(position == readSite(site))) { return true; }
  }
  return false;
}
`,ie=b+r,ae=`
state[stateOffset + VALIDITY] = 0u;
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + ACTIVE_TARGET_COUNT] = 0u;
for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
  state[stateOffset + SELECTED_FLAGS + candidate] = 0u;
}
if (!loadCovarianceParameters() || !validDesignParameters()) { return; }
for (var site = 0u; site < SITE_COUNT; site++) {
  let position = readSite(site);
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) { return; }
}
let noise = measurementErrorFraction();
var activeTargetCount = 0u;
for (var site = 0u; site < TARGET_COUNT; site++) {
  let position = readSite(site);
  let redundant = hasCoincidentSite(position, 0u, site) ||
    (noise == 0.0 && hasCoincidentSite(position, TARGET_COUNT, CANDIDATE_START));
  let activeFlag = u32(!redundant);
  state[stateOffset + TARGET_FLAGS + site] = activeFlag;
  activeTargetCount += activeFlag;
}
state[stateOffset + ACTIVE_TARGET_COUNT] = activeTargetCount;
state[stateOffset + NOISE] = bitcast<u32>(noise);
state[stateOffset + LATENT_VARIANCE] = bitcast<u32>(covarianceStructures[0u].y + covarianceStructures[0u].z);
state[stateOffset + VALIDITY] = 1u;
`,oe=`
let row = index / SITE_COUNT;
let column = index % SITE_COUNT;
if (column > row || !loadCovarianceParameters()) { return; }
covariances[covariancesOffset + index] = processCovariance(readSite(row), readSite(column));
`,se=`
${b}

fn measurementNoise() -> f32 { return bitcast<f32>(state[stateOffset + NOISE]); }
fn latentVariance() -> f32 { return bitcast<f32>(state[stateOffset + LATENT_VARIANCE]); }

fn isResolvedPivot(latentPivot: f32, noise: f32) -> bool {
  let pivot = latentPivot + noise;
  return isFiniteValue(pivot) &&
    latentPivot >= -ORDER_TOLERANCE * latentVariance() &&
    pivot >= MINIMUM_NORMAL && pivot > PIVOT_TOLERANCE * (latentVariance() + noise);
}
fn lowerTriangleEntry(first: u32, second: u32) -> u32 {
  return max(first, second) * SITE_COUNT + min(first, second);
}
fn conditionalCovariance(first: u32, second: u32) -> f32 {
  return covariances[covariancesOffset + lowerTriangleEntry(first, second)];
}
`,ce=`
if (state[stateOffset + VALIDITY] == 0u) { return; }
state[stateOffset + PIVOT] = 0u;
if (state[stateOffset + ACTIVE_TARGET_COUNT] == 0u) { return; }
let site = CONDITIONING_ROW;
let noise = measurementNoise();
if (noise == 0.0 && hasCoincidentSite(readSite(site), TARGET_COUNT, site)) { return; }
let latentPivot = conditionalCovariance(site, site);
if (!isResolvedPivot(latentPivot, noise)) {
  state[stateOffset + VALIDITY] = 0u;
  disarmPreparation();
  return;
}
state[stateOffset + CONDITIONED_SITE] = site;
state[stateOffset + PIVOT] = bitcast<u32>(latentPivot + noise);
`,le=`
let pivot = bitcast<f32>(state[stateOffset + PIVOT]);
if (pivot == 0.0 || state[stateOffset + ACTIVE_TARGET_COUNT] == 0u) { return; }
let site = state[stateOffset + CONDITIONED_SITE];
let row = index / SITE_COUNT;
let column = index % SITE_COUNT;
let removedObservationEnd = select(CANDIDATE_START, site + 1u, IS_OBSERVATION);
if (column > row || row == site || column == site ||
    (row >= TARGET_COUNT && row < removedObservationEnd) ||
    (column >= TARGET_COUNT && column < removedObservationEnd)) { return; }
let destination = covariancesOffset + index;
// Each lower-triangle cell has one writer; the conditioned row and column are read-only.
if (measurementNoise() == 0.0) {
  let position = readSite(site);
  if (all(readSite(row) == position) || all(readSite(column) == position)) {
    covariances[destination] = 0.0;
    return;
  }
}
covariances[destination] -= conditionalCovariance(row, site) *
  (conditionalCovariance(column, site) / pivot);
`,ue=`
fn targetFactorEntry(row: u32, column: u32) -> u32 {
  return targetFactorOffset + row * TARGET_COUNT + column;
}
fn isUnknownTarget(row: u32) -> bool {
  return state[stateOffset + TARGET_FLAGS + row] != 0u;
}
`,de=`
var<workgroup> shouldFactor: u32;
var<workgroup> factorFailed: atomic<u32>;
`,fe=`
if (localInvocationIndex == 0u) {
  // The score pass writes zeros for selected rows without consulting the factor.
  shouldFactor = u32(state[stateOffset + VALIDITY] != 0u &&
    state[stateOffset + ACTIVE_TARGET_COUNT] != 0u &&
    state[stateOffset + ITERATION_COUNT] < CANDIDATE_COUNT);
  atomicStore(&factorFailed, 0u);
}
if (workgroupUniformLoad(&shouldFactor) == 0u) { return; }
workgroupBarrier();
// The single workgroup factors the conditional covariance of the unknown targets.
// Each column has one diagonal writer and disjoint off-diagonal writers.
for (var column = 0u; column < TARGET_COUNT; column++) {
  let useColumn = isUnknownTarget(column);
  let diagonalEntry = targetFactorEntry(column, column);
  if (localInvocationIndex == 0u && atomicLoad(&factorFailed) == 0u) {
    var diagonal = 0.0;
    if (useColumn) {
      diagonal = conditionalCovariance(column, column);
      for (var component = 0u; component < column; component++) {
        let loading = targetFactor[targetFactorEntry(column, component)];
        diagonal -= loading * loading;
      }
      if (!isResolvedPivot(diagonal, 0.0)) { atomicStore(&factorFailed, 1u); }
    }
    targetFactor[diagonalEntry] = sqrt(max(0.0, diagonal));
  }
  storageBarrier();
  workgroupBarrier();
  if (atomicLoad(&factorFailed) == 0u) {
    for (var row = column + 1u + localInvocationIndex; row < TARGET_COUNT; row += FACTOR_WORKGROUP_SIZE) {
      var loading = 0.0;
      if (useColumn && isUnknownTarget(row)) {
        var crossCovariance = conditionalCovariance(row, column);
        for (var component = 0u; component < column; component++) {
          crossCovariance -= targetFactor[targetFactorEntry(row, component)] *
            targetFactor[targetFactorEntry(column, component)];
        }
        loading = crossCovariance / targetFactor[diagonalEntry];
        if (!isFiniteValue(loading)) { atomicStore(&factorFailed, 1u); }
      }
      targetFactor[targetFactorEntry(row, column)] = loading;
    }
  }
  storageBarrier();
  workgroupBarrier();
}
if (localInvocationIndex == 0u && atomicLoad(&factorFailed) != 0u) {
  state[stateOffset + VALIDITY] = 0u;
}
`,pe=`
fn candidateGain(candidate: u32) -> f32 {
  if (state[stateOffset + VALIDITY] == 0u) { return getNaN(); }
  if (state[stateOffset + ACTIVE_TARGET_COUNT] == 0u ||
      state[stateOffset + SELECTED_FLAGS + candidate] != 0u) { return 0.0; }
  let site = CANDIDATE_START + candidate;
  let position = readSite(site);
  let noise = measurementNoise();
  if (noise == 0.0) {
    if (hasCoincidentSite(position, TARGET_COUNT, CANDIDATE_START)) { return 0.0; }
    let iterations = state[stateOffset + ITERATION_COUNT];
    for (var iteration = 0u; iteration < iterations; iteration++) {
      let picked = state[stateOffset + SELECTIONS + iteration];
      if (all(position == readCandidate(picked))) { return 0.0; }
    }
  }

  let candidateVariance = conditionalCovariance(site, site);
  if (!isResolvedPivot(candidateVariance, noise)) { return getNaN(); }
  var projection: array<f32, TARGET_COUNT>;
  var explained = 0.0;
  var residual = 0.0;
  var coincident = false;
  for (var row = 0u; row < TARGET_COUNT; row++) {
    if (isUnknownTarget(row) && all(position == readSite(row))) {
      coincident = true;
      break;
    }
  }
  if (coincident) {
    if (noise == 0.0) {
      var infinityBits = 0x7f800000u;
      return bitcast<f32>(infinityBits);
    }
    explained = max(0.0, candidateVariance);
    residual = noise;
  } else {
    // If L Lᵀ is the conditional target covariance, L⁻¹ times the conditional
    // cross-covariance has squared norm equal to the target-explained variance.
    for (var row = 0u; row < TARGET_COUNT; row++) {
      var value = 0.0;
      if (isUnknownTarget(row)) {
        value = conditionalCovariance(site, row);
        for (var component = 0u; component < row; component++) {
          value -= targetFactor[targetFactorEntry(row, component)] * projection[component];
        }
        value /= targetFactor[targetFactorEntry(row, row)];
      }
      projection[row] = value;
      explained += value * value;
    }
    let remainingVariance = candidateVariance - explained;
    if (!isResolvedPivot(remainingVariance, noise)) { return getNaN(); }
    residual = remainingVariance + noise;
  }
  let ratioIncrement = explained / residual;
  if (!isFiniteValue(ratioIncrement)) { return getNaN(); }
  if (ratioIncrement < 1e-4) {
    return 0.5 * ratioIncrement * (1.0 - 0.5 * ratioIncrement);
  }
  return 0.5 * log(1.0 + ratioIncrement);
}
`,O=`
${y}
struct Choice {
  row: u32,
  gainBits: u32,
  valid: bool,
}

fn findChoice() -> Choice {
  var choice = Choice(MISSING_ROW, 0u, state[stateOffset + VALIDITY] != 0u);
  if (!choice.valid) { return choice; }
  for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
    let gain = scores[scoresOffset + candidate];
    if (isNanValue(gain)) { return Choice(MISSING_ROW, 0u, false); }
    // Unsigned float bit patterns order nonnegative gains, including positive infinity.
    let gainBits = bitcast<u32>(gain);
    if (gainBits > choice.gainBits) { choice = Choice(candidate, gainBits, true); }
  }
  return choice;
}
`,me=`
let choice = findChoice();
if (choice.row == MISSING_ROW) {
  state[stateOffset + VALIDITY] = u32(choice.valid);
  return;
}
let site = CANDIDATE_START + choice.row;
let noise = measurementNoise();
let iteration = state[stateOffset + ITERATION_COUNT];
state[stateOffset + SELECTIONS + iteration] = choice.row;
state[stateOffset + SELECTION_GAINS + iteration] = choice.gainBits;
state[stateOffset + SELECTED_FLAGS + choice.row] = 1u;
state[stateOffset + ITERATION_COUNT] = iteration + 1u;
state[stateOffset + CONDITIONED_SITE] = site;
state[stateOffset + PIVOT] = bitcast<u32>(conditionalCovariance(site, site) + noise);
if (noise == 0.0) {
  let position = readSite(site);
  for (var row = 0u; row < TARGET_COUNT; row++) {
    let flag = stateOffset + TARGET_FLAGS + row;
    if (state[flag] != 0u && all(position == readSite(row))) {
      state[flag] = 0u;
      state[stateOffset + ACTIVE_TARGET_COUNT] -= 1u;
    }
  }
}
`,k=s,he=4*k,A=`GPUKrigingMutualInformation`,j=64,M=2,ge=8,_e=32,N=0,ve=1,ye=2,be=3,P=3;function F(t,n){let{id:r,props:i}=n,{output:o,maximumIterations:s}=i,l=i.observationPositions.length,u=i.targetPositions.length,d=i.candidatePositions.length,f=u+l,p=f+d,m=p**2,g=7+u,_=[[1,M],[m,j],[j,j],[d,j]],ee=2+Math.floor(s/2),y=Array.from({length:ee},()=>_).flat(),b=g+d,C=b+s,w=C+s,T=Math.max(1,s),{limits:E}=t.device;e(r,E.maxStorageBuffersPerShaderStage>=ge,`device maxStorageBuffersPerShaderStage must be at least ${ge} for initial scores`),e(r,E.maxComputeWorkgroupStorageSize>=_e,`device maxComputeWorkgroupStorageSize must be at least ${_e} bytes for the target factor`);for(let[e,n]of[..._,[T,T===1?M:j]])ne(t,{id:r,operation:r,invocationCount:e,workgroupSize:n,bindings:[]});for(let[e,n]of[[`latent covariance`,m],[`target covariance factor`,u**2],[`selection state`,w],[`candidate scores`,d],[`round indirect dispatch`,P*y.length],[`preparation indirect dispatch`,P]])c(t.device,r,e,n*4,`Reduce the input row counts`);let F=I(t,o.mutualInformation,d),R=s?I(t,o.selectedCandidateRows,s):void 0,z=s?I(t,o.selectedMutualInformation,s):void 0;v(t,r,{observationPositions:l?i.observationPositions:void 0,candidatePositions:i.candidatePositions,targetPositions:i.targetPositions,parameters:i.parameters,"output.mutualInformation":F,"output.selectedCandidateRows":R,"output.selectedMutualInformation":z,"output.validity":o.validity,"output.status.iterationCount":o.status.iterationCount,"output.status.converged":o.status.converged,"output.status.iterationLimitReached":o.status.iterationLimitReached});let B=h(t,`${r}-state`,`uint32`,w),xe=h(t,`${r}-covariances`,`float32`,m),Se=h(t,`${r}-target-factor`,`float32`,u**2),V=h(t,`${r}-scores`,`float32`,d),Ce=l?i.observationPositions:h(t,`${r}-empty-observations`,`float32x2`,1),H=x(t,{id:`${r}-preparation-dispatch`,operation:A,shapes:[[m,j]]}),U=[0,1].map(e=>x(t,{id:`${r}-selection-dispatch-${e}`,operation:A,shapes:y}));function W(e,t){return _.length*(1+Math.floor(e/2))+t}function G(e,t){return U[e%2].getGate(W(e,t))}let we=`
const TARGET_COUNT: u32 = ${u}u;
const CANDIDATE_START: u32 = ${f}u;
const CANDIDATE_COUNT: u32 = ${d}u;
const SITE_COUNT: u32 = ${p}u;
const VALIDITY: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const NOISE: u32 = 2u;
const LATENT_VARIANCE: u32 = 3u;
const CONDITIONED_SITE: u32 = 4u;
const PIVOT: u32 = 5u;
const ACTIVE_TARGET_COUNT: u32 = 6u;
const TARGET_FLAGS: u32 = 7u;
const FACTOR_WORKGROUP_SIZE: u32 = ${j}u;
const SELECTED_FLAGS: u32 = ${g}u;
const SELECTIONS: u32 = ${b}u;
const SELECTION_GAINS: u32 = ${C}u;
const MISSING_ROW: u32 = 0xffffffffu;
const PIVOT_TOLERANCE: f32 = ${S(k)};
const ORDER_TOLERANCE: f32 = ${S(he)};
`,K=`const MINIMUM_NORMAL: f32 = ${S(a)};\n`+se,Te=`fn disarmPreparation() { ${H.disarmWGSL} }\n`,q=[L(`observations`,Ce,`f32`),L(`candidates`,i.candidatePositions,`f32`),L(`targets`,i.targetPositions,`f32`)],Ee=L(`params`,i.parameters,`f32`),J=L(`state`,B,`u32`),Y=L(`state`,B,`u32`,`read_write`),X=L(`covariances`,xe,`f32`),De=L(`covariances`,xe,`f32`,`read_write`),Oe=L(`scores`,V,`f32`),ke=L(`scores`,V,`f32`,`read_write`),Ae=L(`targetFactor`,Se,`f32`),je=L(`targetFactor`,Se,`f32`,`read_write`),Z=(e,n,i,a,o=1,s)=>re(t,{id:`${r}-${e}`,operation:A,invocationCount:o,workgroupSize:s?.workgroupSize??(o===1?M:j),guardIndex:s?.guardIndex,bindings:n,declarations:we+i,body:a,constants:s?.overrides,...s?.dispatch}),Me=[...q,J,X,Ae,ke],Ne=D+K+ue+te+pe,Pe=`
let gain = candidateGain(index);
scores[scoresOffset + index] = gain;`,Q=[Z(`initialize`,[...q,Ee,Y,H.binding],D+ie,H.disarmWGSL+ae+H.armWGSL),Z(`initialize-covariance`,[...q,Ee,De],D+ie,oe,m,{dispatch:H.getGate(0)})];function Fe(e,t,n){return Z(e,[...q,J,De],D+K+`const IS_OBSERVATION: bool = ${t};\n`,le,m,{dispatch:n})}function $(e,t){return Z(e,[Y,X,je],K+ue+de,fe,j,{dispatch:t,guardIndex:!1})}for(let e=u;e<f;e++)Q.push(Z(`prepare-observation-${e}`,[...q,Y,X,H.binding],D+K+Te+`override CONDITIONING_ROW: u32;
`,ce,1,{overrides:{CONDITIONING_ROW:e}}),Fe(`condition-${e}`,!0,H.getGate(0)));Q.push($(`initial-target-factor`),Z(`initial-scores`,[...Me,L(`initialScores`,F,`f32`,`read_write`)],Ne,Pe+` initialScores[initialScoresOffset + index] = gain;`,d));for(let[e,t]of U.entries())Q.push(Z(`initialize-selection-dispatch-${e}`,[t.binding],``,t.armWGSL+`
for (var slot = ${_.length}u; slot < ${y.length}u; slot++) {
  dispatch[dispatchOffset + slot * ${P}u] = 0u;
}
${e===0&&s>0?`dispatch[dispatchOffset + ${W(0,N)*P}u] = dispatch[dispatchOffset];`:``}
`));for(let e=0;e<s;e++){let t=e+1,n=U[t%2];Q.push(Z(`choose-${e}`,[...q,Y,X,Oe,n.binding],D+K+O+`override NEXT_DISPATCH_WORD: u32;
`,me+`
for (var phase = 0u; phase < ${_.length}u; phase++) {
  let word = phase * ${P}u;
  dispatch[dispatchOffset + NEXT_DISPATCH_WORD + word] = dispatch[dispatchOffset + word];
}
`,1,{dispatch:G(e,N),overrides:{NEXT_DISPATCH_WORD:W(t,N)*P}}),Fe(`update-${e}`,!1,G(t,ve)),$(`factor-${e}`,G(t,ye)),Z(`score-${e}`,Me,Ne,Pe,d,{dispatch:G(t,be),workgroupSize:j}))}let Ie=R&&z?[L(`pickedRows`,R,`u32`,`read_write`),L(`pickedGains`,z,`f32`,`read_write`)]:[],Le=R?`
var pickedRow = MISSING_ROW;
var pickedGain = getNaN();
if (index < iterations) {
  pickedRow = state[stateOffset + SELECTIONS + index];
  pickedGain = bitcast<f32>(state[stateOffset + SELECTION_GAINS + index]);
}
pickedRows[pickedRowsOffset + index] = pickedRow;
pickedGains[pickedGainsOffset + index] = pickedGain;`:``;return Q.push(Z(`publish`,[J,Oe,...Ie,L(`validity`,o.validity,`u32`,`read_write`),L(`iterationCount`,o.status.iterationCount,`u32`,`read_write`),L(`converged`,o.status.converged,`u32`,`read_write`),L(`iterationLimitReached`,o.status.iterationLimitReached,`u32`,`read_write`)],te+O,`
let iterations = state[stateOffset + ITERATION_COUNT];
${Le}
if (index == 0u) {
  let remaining = findChoice();
  validity[validityOffset] = u32(remaining.valid);
  iterationCount[iterationCountOffset] = iterations;
  converged[convergedOffset] = u32(remaining.valid && remaining.row == MISSING_ROW);
  iterationLimitReached[iterationLimitReachedOffset] =
    u32(remaining.valid && remaining.row != MISSING_ROW);
}`,T)),Q}function I(e,t,n){return t.length===n?t:e.createDataView(t.buffer,{format:t.format,byteOffset:t.byteOffset,length:n})}function L(e,t,n,r=`read`){return{name:e,view:t,type:n,access:r}}var R=[`iterationCount`,`converged`,`iterationLimitReached`],z=class{id;props;spatialContext;estimatedCommandNodeCount;constructor(t){let n=g(t,[`id`,`observationPositions`,`candidatePositions`,`targetPositions`,`parameters`,`maximumIterations`,`spatialContext`,`output`]);this.id=n.id??`kriging-mutual-information`;let{id:r}=this;e(r,!!n.output,`output must supply the caller-owned views`);let a=g(n.output,[`mutualInformation`,`selectedCandidateRows`,`selectedMutualInformation`,`validity`,`status`]);e(r,!!a.status,`output.status must supply the three iteration scalars`),this.spatialContext=i(r,n.spatialContext),this.props=Object.freeze({...n,spatialContext:this.spatialContext,output:Object.freeze({...a,status:_(r,a.status,R)})});let o={observationPositions:n.observationPositions,candidatePositions:n.candidatePositions,targetPositions:n.targetPositions},s={"output.mutualInformation":a.mutualInformation,"output.selectedMutualInformation":a.selectedMutualInformation},c={id:r,contributor:`GPUKrigingMutualInformation`};for(let[e,t]of Object.entries(o))f(t,[`float32x2`],c,e);for(let[e,t]of Object.entries({...s,parameters:n.parameters}))f(t,[`float32`],c,e);let l={"output.selectedCandidateRows":a.selectedCandidateRows,"output.validity":a.validity,...Object.fromEntries(R.map(e=>[`output.status.${e}`,this.props.output.status[e]]))};for(let[e,t]of Object.entries(l))f(t,[`uint32`],c,e),e!==`output.selectedCandidateRows`&&u(r,e,t,1);u(r,`parameters`,n.parameters,8),d(r,`observationPositions.length`,o.observationPositions.length,0,32),d(r,`candidatePositions.length`,o.candidatePositions.length,1,128),d(r,`targetPositions.length`,o.targetPositions.length,1,256);let h=o.candidatePositions.length,{maximumIterations:v}=n;d(r,`maximumIterations`,v,0,Math.min(h,32));for(let[t,n,i]of[[`output.mutualInformation`,a.mutualInformation,h],[`output.selectedCandidateRows`,a.selectedCandidateRows,v],[`output.selectedMutualInformation`,a.selectedMutualInformation,v]])e(r,n.length>=i,`${t}.length must be at least ${i}`);let y={...s,...l,"output.selectedCandidateRows":v?a.selectedCandidateRows:void 0,"output.selectedMutualInformation":v?a.selectedMutualInformation:void 0};ee(r,y,{strictAlignedBindings:!0}),m(r,y,{...o,parameters:n.parameters}),this.estimatedCommandNodeCount=7+2*o.observationPositions.length+4*v,p(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,{output:r}=n;return l(t,e,[n.observationPositions,n.candidatePositions,n.targetPositions,n.parameters,r.mutualInformation,r.selectedCandidateRows,r.selectedMutualInformation,r.validity,...Object.values(r.status)]),F(e,this)}},B=C({parameters:T,caption:`Gray dots are synthetic targets. Solid ink marks existing sites. Candidate color shows initial gain in nats and rings mark greedy picks.`,createInputs({random:e,world:t}){let n=Float32Array.of(.27*t.width,.41,.45*t.width,.69),r=Float32Array.from([[.23,.39],[.28,.48],[.32,.42],[.32,.42],[.38,.51],[.65,.57],[.71,.66],[.76,.58],[.81,.69]].flatMap(([e,n])=>[e*t.width,n])),i=new Float32Array(108);for(let n=0;n<6;n++)for(let r=0;r<9;r++){let a=(n*9+r)*2;i[a]=(.08+(r+.25*e())*.1)*t.width,i[a+1]=.13+(n+.25*e())*.145}return{observationPositions:n,candidatePositions:i,targetPositions:r}},build(e,t,{maximumIterations:r}){let i=e.upload(`observations`,`float32x2`,t.observationPositions),a=e.upload(`candidates`,`float32x2`,t.candidatePositions),o=e.upload(`targets`,`float32x2`,t.targetPositions),s=e.allocate(`parameters`,`float32`,8),c=e.allocate(`initial-information`,`float32`,a.length),l=e.allocate(`selected-rows`,`uint32`,r),u=e.allocate(`selected-information`,`float32`,r),d=e.allocate(`validity`,`uint32`,1),f=e.allocate(`iteration-count`,`uint32`,1);return e.graph.add(new z({observationPositions:i.view,candidatePositions:a.view,targetPositions:o.view,parameters:s.view,maximumIterations:r,output:{mutualInformation:c.view,selectedCandidateRows:l.view,selectedMutualInformation:u.view,validity:d.view,status:{iterationCount:f.view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view}}})),{outputs:{observations:i,candidates:a,targets:o,scores:c,selected:E(e,l,a,`selected-positions`),validity:d,iterationCount:f},update:e=>s.write(n({model:`spherical`,sill:1,range:e[`covariance.range`]},e.measurementErrorVariance))}},rebuildOn:[`maximumIterations`],buildCache:5,interaction:w(T,{kind:`pad`,hint:`range and error`,x:`covariance.range`,y:`measurementErrorVariance`,decorate(e,t,{outputs:n,peek:r}){let i=r(n.validity)?.[0],a=r(n.iterationCount)?.[0],o=a===void 0?``:` · picks ${a}`;return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:i===0?`Unresolved covariance`:`range ${e[`covariance.range`].toFixed(2)} · error ${e.measurementErrorVariance.toFixed(2)}${o}`}}}),draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.targets,radius:2.5},{layer:`dots`,context:!0,positions:e.observations,radius:4,color:[...t.ink,1]},{layer:`dots`,positions:e.candidates,values:e.scores,radius:4.5,range:[0,1],sizeByValue:!0},{layer:`dots`,positions:e.selected,radius:15,color:[...t.ink,1]},{layer:`dots`,positions:e.selected,radius:8,color:t.background}]});export{B as default};