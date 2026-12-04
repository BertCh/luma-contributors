import{C as e,d as t,s as n,t as r,u as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as a,r as o}from"./analysis-validation-error-CvcPbFHS.js";import{C as s,D as c,N as l,O as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as g}from"./dist-DkmyNt-b.js";import{b as _,s as v}from"./spatial-context-DmS4L1rK.js";import{t as y}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as b,n as x,r as S}from"./construction-snapshot-DoJVhTks.js";import{a as C,i as w,s as T}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as E}from"./gpu-scan-DYqXBYCv.js";import{i as D,t as O}from"./sorted-segment-sums-CXGMYNg_.js";import{t as k}from"./counter-random-stream-kernels-8i3rYjhA.js";import{t as A}from"./binary-search-wgsl-KqEjkes6.js";import{t as j}from"./rounded-difference-wgsl-DgXXQtNj.js";import{a as M,h as N,l as P,p as F,r as I,t as L}from"./wgsl-common-BKrfDSni.js";import{n as R}from"./define-run-CmSjKmXo.js";import{Al as z}from"./entry-preview-BpX85BBF.js";var B=`particle-filter-localization`,V=4096,H=2**24,U=2**24,W=2**-16,G=Math.fround(2*Math.PI),K=[`approximation`,`complete`,`invalidCount`,`unresolvedCount`];function ee({forward:e=0,lateral:t=0,headingDelta:n=0,forwardStandardDeviation:r=0,lateralStandardDeviation:i=0,headingStandardDeviation:a=0,resampleThreshold:o=.5}={}){let s=U,c=G,l=[[`forward`,e,-s,s],[`lateral`,t,-s,s],[`headingDelta`,n,-c,c],[`forwardStandardDeviation`,r,0,s],[`lateralStandardDeviation`,i,0,s],[`headingStandardDeviation`,a,0,c],[`resampleThreshold`,o,0,1]];for(let[e,t,n,r]of l)h(B,e,t,n,r);return new Float32Array(l.map(([,e])=>e))}function te({seed:e,scenario:t=0,step:n=0}){for(let[r,i]of Object.entries({seed:e,scenario:t,step:n}))d(B,r,i,0,4294967295);return Uint32Array.of(e,t,n)}function ne({landmarkX:e,landmarkY:t,range:n,standardDeviation:r}){let i=U;return h(B,`landmarkX`,e,-i,i),h(B,`landmarkY`,t,-i,i),h(B,`range`,n,0,i),h(B,`standardDeviation`,r,W,i),Float32Array.of(e,t,n,r)}var re=`1.1754943508222875e-38`,ie=`
const POSTERIOR_PEAK_WORD = 0u;
const INVALID_COUNT_WORD = 1u;
const OBSERVATION_PEAK_WORD = 2u;
const RANGE_REFERENCE_LOW_WORD = 3u;
const RANGE_VALIDITY_WORD = 4u;
const ROUNDED_DIFFERENCE_ZERO_WORD = 5u;
`,q=`
${F}
const LENGTH_LIMIT = ${i(U)};
const HEADING_LIMIT = ${i(G)};
const MINIMUM_RANGE_DEVIATION = ${i(W)};

fn isBounded(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
`,J=`
${k}
fn getParticleRandomKey(particleRow: u32, draw: u32) -> CounterRandomKey {
  return CounterRandomKey(randomKey[randomKeyOffset], randomKey[randomKeyOffset + 1u],
    particleRow, randomKey[randomKeyOffset + 2u], draw);
}
`,ae=`
${q}
${I}
${J}

fn wrapHeading(heading: f32) -> f32 {
  let halfTurn = 0.5 * HEADING_LIMIT;
  let wrapped = heading - HEADING_LIMIT * floor((heading + halfTurn) / HEADING_LIMIT);
  if (wrapped >= halfTurn) { return wrapped - HEADING_LIMIT; }
  if (wrapped < -halfTurn) { return wrapped + HEADING_LIMIT; }
  return wrapped;
}
`,oe=`
  let candidateOffset = candidatesOffset + 4u * index;
  candidates[candidateOffset] = getNaN();
  candidates[candidateOffset + 1u] = getNaN();
  candidates[candidateOffset + 2u] = getNaN();
  candidates[candidateOffset + 3u] = getNaN();

  let forward = parameters[parametersOffset];
  let lateral = parameters[parametersOffset + 1u];
  let headingDelta = parameters[parametersOffset + 2u];
  let forwardDeviation = parameters[parametersOffset + 3u];
  let lateralDeviation = parameters[parametersOffset + 4u];
  let headingDeviation = parameters[parametersOffset + 5u];
  let resampleThreshold = parameters[parametersOffset + 6u];
  if (!isBounded(forward, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(lateral, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(headingDelta, -HEADING_LIMIT, HEADING_LIMIT) ||
      !isBounded(forwardDeviation, 0.0, LENGTH_LIMIT) ||
      !isBounded(lateralDeviation, 0.0, LENGTH_LIMIT) ||
      !isBounded(headingDeviation, 0.0, HEADING_LIMIT) ||
      !isBounded(resampleThreshold, 0.0, 1.0)) { return; }

  let priorWeight = priorWeights[priorWeightsOffset + index];
  let priorBits = bitcast<u32>(priorWeight);
  if (!isFiniteValue(priorWeight) || priorBits > 0x80000000u) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return;
  }
  if (priorWeight < ${re}) { return; }

  let poseOffset = priorPosesOffset + 3u * index;
  let priorX = priorPoses[poseOffset];
  let priorY = priorPoses[poseOffset + 1u];
  let priorHeading = priorPoses[poseOffset + 2u];
  if (!isBounded(priorX, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(priorY, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(priorHeading, -HEADING_LIMIT, HEADING_LIMIT)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return;
  }

  var bodyForward = forward;
  var bodyLateral = lateral;
  var turn = headingDelta;
  if (forwardDeviation > 0.0) { bodyForward += forwardDeviation * counterRandomNormal(getParticleRandomKey(index, 0u)); }
  if (lateralDeviation > 0.0) { bodyLateral += lateralDeviation * counterRandomNormal(getParticleRandomKey(index, 1u)); }
  if (headingDeviation > 0.0) { turn += headingDeviation * counterRandomNormal(getParticleRandomKey(index, 2u)); }
  let headingCosine = cos(priorHeading);
  let headingSine = sin(priorHeading);
  let positionX = priorX + (headingCosine * bodyForward - headingSine * bodyLateral);
  let positionY = priorY + (headingSine * bodyForward + headingCosine * bodyLateral);
  if (!isBounded(positionX, -LENGTH_LIMIT, LENGTH_LIMIT) ||
      !isBounded(positionY, -LENGTH_LIMIT, LENGTH_LIMIT)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return;
  }
  candidates[candidateOffset] = positionX;
  candidates[candidateOffset + 1u] = positionY;
  candidates[candidateOffset + 2u] = wrapHeading(priorHeading + turn);
  candidates[candidateOffset + 3u] = log(priorWeight);
`,se=q,ce=`
  let landmarkX = observationValues[observationValuesOffset];
  let landmarkY = observationValues[observationValuesOffset + 1u];
  let observedRange = observationValues[observationValuesOffset + 2u];
  let deviation = observationValues[observationValuesOffset + 3u];
  let usable = isBounded(landmarkX, -LENGTH_LIMIT, LENGTH_LIMIT) &&
    isBounded(landmarkY, -LENGTH_LIMIT, LENGTH_LIMIT) &&
    isBounded(observedRange, 0.0, LENGTH_LIMIT) &&
    isBounded(deviation, MINIMUM_RANGE_DEVIATION, LENGTH_LIMIT);
  atomicStore(&diagnostics[diagnosticsOffset + RANGE_VALIDITY_WORD], u32(usable));
  if (!usable) { atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u); }
`,le=`
fn getRangeResidualMagnitude(position: vec2f) -> vec2f {
  let differenceX = sub_fp64(vec2f(position.x, 0.0),
    vec2f(observationValues[observationValuesOffset], 0.0));
  let differenceY = sub_fp64(vec2f(position.y, 0.0),
    vec2f(observationValues[observationValuesOffset + 1u], 0.0));
  let squaredDistance = sum_fp64(mul_fp64(differenceX, differenceX),
    mul_fp64(differenceY, differenceY));
  let observedRange = vec2f(observationValues[observationValuesOffset + 2u], 0.0);
  let residual = sub_fp64(sqrt_fp64(squaredDistance), observedRange);
  return select(residual, -residual, residual.x < 0.0);
}
`;function ue(e){let t=q+I+M;return e.kind===`range`?t+le:t+N+j+`
fn getObservationScore(position: vec2f) -> f32 {
  let runtimeZero = atomicLoad(&diagnostics[diagnosticsOffset + ROUNDED_DIFFERENCE_ZERO_WORD]);
  let relativeHigh = vec2f(
    getRoundedDifference(position.x, affineParameters[affineParametersOffset + 4u], runtimeZero),
    getRoundedDifference(position.y, affineParameters[affineParametersOffset + 5u], runtimeZero)
  );
  let relative = relativeHigh - vec2f(affineParameters[affineParametersOffset + 6u],
    affineParameters[affineParametersOffset + 7u]);
  let pixel = vec2f(
    dot(relative, vec2f(affineParameters[affineParametersOffset], affineParameters[affineParametersOffset + 1u])),
    dot(relative, vec2f(affineParameters[affineParametersOffset + 2u], affineParameters[affineParametersOffset + 3u]))
  );
  var cell = floor(pixel);
  if (affineParameters[affineParametersOffset + 8u] != 0.0) {
    // Compare the fractional part, avoiding pixel + 0.5 rounding up a large integer center.
    cell += step(vec2f(0.5), pixel - cell);
  }
  if (any(cell < vec2f(0.0)) || any(cell >= vec2f(${e.width}.0, ${e.height}.0))) {
    return getNaN();
  }
  let cellRow = u32(cell.y) * ${e.width}u + u32(cell.x);
  ${e.validity?`if (observationValidity[observationValidityOffset + cellRow] == 0u) { return getNaN(); }`:``}
  let occupancy = observationValues[observationValuesOffset + cellRow];
  ${e.hasFiniteNoData?`if (occupancy == affineParameters[affineParametersOffset + 9u]) { return getNaN(); }`:``}
  if (isNanValue(occupancy)) { return getNaN(); }
  if (!isBounded(occupancy, 0.0, 1.0)) {
    atomicAdd(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD], 1u);
    return getNaN();
  }
  if (occupancy == 1.0) { return getNaN(); }
  return log(1.0 - occupancy);
}
`}function de(e){let t=`
  let candidateOffset = candidatesOffset + 4u * index;
  let priorLogWeight = candidates[candidateOffset + 3u];
  let position = vec2f(candidates[candidateOffset], candidates[candidateOffset + 1u]);
`;return e===`range`?t+`
  let scoreOffset = scoresOffset + 2u * index;
  scores[scoreOffset] = getNaN();
  scores[scoreOffset + 1u] = 0.0;
  if (!isFiniteValue(priorLogWeight)) { return; }
  if (atomicLoad(&diagnostics[diagnosticsOffset + RANGE_VALIDITY_WORD]) == 0u) { return; }
  let residual = getRangeResidualMagnitude(position);
  if (!isFiniteValue(residual.x) || !isFiniteValue(residual.y)) { return; }
  scores[scoreOffset] = residual.x;
  scores[scoreOffset + 1u] = residual.y;
  atomicMax(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD], getOrderedKey(-residual.x));
`:t+`
  scores[scoresOffset + index] = getNaN();
  if (!isFiniteValue(priorLogWeight)) { return; }
  let score = getObservationScore(position);
  if (isFiniteValue(score)) {
    scores[scoresOffset + index] = score;
    atomicMax(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD], getOrderedKey(score));
  }
`}var fe=F+M,pe=`
  let scoreOffset = scoresOffset + 2u * index;
  let residualHigh = scores[scoreOffset];
  if (!isFiniteValue(residualHigh)) { return; }
  let referenceHighKey = atomicLoad(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD]);
  // Among the rows with the smallest high limb, take the smallest low limb from that set.
  if (getOrderedKey(-residualHigh) == referenceHighKey) {
    let residualLow = scores[scoreOffset + 1u];
    atomicMax(&diagnostics[diagnosticsOffset + RANGE_REFERENCE_LOW_WORD], getOrderedKey(-residualLow));
  }
`,me=`
  let deviation = observationValues[observationValuesOffset + 3u];
  let residual = vec2f(score, scores[scoreOffset + 1u]);
  let reference = vec2f(
    -decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD])),
    -decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + RANGE_REFERENCE_LOW_WORD]))
  );
  // Difference the squares in factored form. Round each factor only after the cancellation.
  let residualDifference = sub_fp64(residual, reference).x;
  let residualSum = sum_fp64(residual, reference).x;
  let relativeLogLikelihood = -0.5 * (residualDifference / deviation) * (residualSum / deviation);
`;function he(e){return`
  let candidateOffset = candidatesOffset + 4u * index;
  let scoreOffset = scoresOffset + ${e===`range`?`2u * index`:`index`};
  let score = scores[scoreOffset];
  if (!isFiniteValue(score)) {
    candidates[candidateOffset + 3u] = getNaN();
    return;
  }
  ${e===`range`?me:`
  let peakScore = decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + OBSERVATION_PEAK_WORD]));
  let relativeLogLikelihood = score - peakScore;`}
  // Centering before adding the prior preserves prior ratios when all likelihoods are tiny.
  let logWeight = candidates[candidateOffset + 3u] + relativeLogLikelihood;
  candidates[candidateOffset + 3u] = logWeight;
  atomicMax(&diagnostics[diagnosticsOffset + POSTERIOR_PEAK_WORD], getOrderedKey(logWeight));
`}var ge=F+I+M+L,_e=F+L,ve=`
  let weightOffset = candidatesOffset + 4u * index + 3u;
  let logWeight = candidates[weightOffset];
  var mass = 0.0;
  if (isFiniteValue(logWeight)) {
    let peak = decodeOrderedKey(atomicLoad(&diagnostics[diagnosticsOffset + POSTERIOR_PEAK_WORD]));
    if (logWeight == peak) {
      mass = 1.0;
    } else {
      mass = min(1.0, exp(min(0.0, logWeight - peak)));
    }
  }
  candidates[weightOffset] = mass;
  resampleMasses[resampleMassesOffset + index] = u32(round(f32(MASS_SCALE) * mass));
`,Y=O,ye=`
  if (workgroupIndex >= 6u * MOMENT_TILE_COUNT) { return; }
  let moment = workgroupIndex / MOMENT_TILE_COUNT;
  let tileRow = workgroupIndex % MOMENT_TILE_COUNT;
  let particleRow = tileRow * 256u + localInvocationIndex;
  var partialSum = 0.0;
  if (particleRow < PARTICLE_COUNT) {
    let candidateOffset = candidatesOffset + 4u * particleRow;
    let mass = candidates[candidateOffset + 3u];
    // Never multiply zero by a NaN candidate from propagation or observation rejection.
    if (mass > 0.0) {
      switch (moment) {
        case 0u: { partialSum = mass; }
        case 1u: { partialSum = mass * mass; }
        case 2u: { partialSum = mass * candidates[candidateOffset]; }
        case 3u: { partialSum = mass * candidates[candidateOffset + 1u]; }
        case 4u: { partialSum = mass * cos(candidates[candidateOffset + 2u]); }
        default: { partialSum = mass * sin(candidates[candidateOffset + 2u]); }
      }
    }
  }
  ${D()}
  if (localInvocationIndex == 0u) {
    momentPartials[momentPartialsOffset + workgroupIndex] = partialSums[0];
  }
`,be=`
  if (workgroupIndex >= 6u) { return; }
  var partialSum = 0.0;
  if (localInvocationIndex < MOMENT_TILE_COUNT) {
    partialSum = momentPartials[momentPartialsOffset + workgroupIndex * MOMENT_TILE_COUNT + localInvocationIndex];
  }
  ${D()}
  if (localInvocationIndex == 0u) { moments[momentsOffset + workgroupIndex] = partialSums[0]; }
`,X=`
fn getPosteriorWeight(particleRow: u32, total: f32) -> f32 {
  return candidates[candidatesOffset + 4u * particleRow + 3u] / max(total, 1.0);
}
`,xe=I+P,Se=`
  let total = moments[momentsOffset];
  var position = vec2f(getNaN());
  var heading = getNaN();
  var effectiveCount = 0.0;
  var didResample = 0u;
  if (total > 0.0) {
    let squaredMassSum = moments[momentsOffset + 1u];
    effectiveCount = clamp(total * total / squaredMassSum, 1.0, f32(PARTICLE_COUNT));
    position = vec2f(moments[momentsOffset + 2u], moments[momentsOffset + 3u]) / total;
    let direction = vec2f(moments[momentsOffset + 4u], moments[momentsOffset + 5u]) / total;
    if (dot(direction, direction) > 1e-12) { heading = guardedAtan2(direction.y, direction.x); }
    didResample = u32(effectiveCount < parameters[parametersOffset + 6u] * f32(PARTICLE_COUNT));
  }
  estimate[estimateOffset] = position.x;
  estimate[estimateOffset + 1u] = position.y;
  estimate[estimateOffset + 2u] = heading;
  effectiveSampleSize[effectiveSampleSizeOffset] = effectiveCount;
  resampled[resampledOffset] = didResample;
  stateSummary[stateSummaryOffset] = total;
  stateSummary[stateSummaryOffset + 1u] = f32(didResample);
`,Ce=`
  let hasPosterior = stateSummary[stateSummaryOffset] > 0.0;
  let rejected = atomicLoad(&diagnostics[diagnosticsOffset + INVALID_COUNT_WORD]);
  statusApproximation[statusApproximationOffset] = u32(stateSummary[stateSummaryOffset + 1u]);
  statusComplete[statusCompleteOffset] = u32(hasPosterior && rejected == 0u);
  statusInvalidCount[statusInvalidCountOffset] = rejected;
  statusUnresolvedCount[statusUnresolvedCountOffset] = select(PARTICLE_COUNT, 0u, hasPosterior);
`,we=X,Te=`
  posteriorWeights[posteriorWeightsOffset + index] = getPosteriorWeight(index, stateSummary[stateSummaryOffset]);
`,Ee=X+I+J+A(`prefixes`),De=`
  let total = stateSummary[stateSummaryOffset];
  var ancestor = 0xffffffffu;
  var weight = 0.0;
  var pose = vec3f(getNaN());
  if (total > 0.0) {
    if (stateSummary[stateSummaryOffset + 1u] != 0.0) {
      let resampleTotal = prefixes[prefixesOffset + PARTICLE_COUNT - 1u];
      // For U in [0, 1), floor(resampleTotal * (index + U) / count) in integer arithmetic.
      // floor(resampleTotal * U) fits in 31 bits; index * remainder is less than count squared.
      // Removing the fractional remainder before division does not change the floor.
      let randomFraction = counterRandomUint32(getParticleRandomKey(0u, 3u)) & 0xffffff00u;
      let offset = philoxMulHiLo(resampleTotal, randomFraction).x;
      let quotient = resampleTotal / PARTICLE_COUNT;
      let remainder = resampleTotal % PARTICLE_COUNT;
      let threshold = index * quotient + (index * remainder + offset) / PARTICLE_COUNT;
      ancestor = upperBoundPrefixes(0u, PARTICLE_COUNT, threshold);
      weight = 1.0 / f32(PARTICLE_COUNT);
    } else {
      weight = getPosteriorWeight(index, total);
      if (weight > 0.0) {
        ancestor = index;
      }
    }
    if (ancestor != 0xffffffffu) {
      let candidateOffset = candidatesOffset + 4u * ancestor;
      pose = vec3f(candidates[candidateOffset], candidates[candidateOffset + 1u], candidates[candidateOffset + 2u]);
    }
  }
  let destinationOffset = nextPosesOffset + 3u * index;
  nextPoses[destinationOffset] = pose.x;
  nextPoses[destinationOffset + 1u] = pose.y;
  nextPoses[destinationOffset + 2u] = pose.z;
  nextWeights[nextWeightsOffset + index] = weight;
  ancestorIds[ancestorIdsOffset + index] = ancestor;
  validity[validityOffset + index] = u32(ancestor != 0xffffffffu);
`,Z=6,Oe=2;function ke(i,a,o){let{particleCount:c,poses:l,weights:d,observation:f,parameters:p,randomKey:m,output:h}=o,g=`GPUParticleFilterLocalization`,_=Math.ceil(c/256),v=_*6,y=f.kind===`occupancy`,x={candidates:c*4,diagnostics:Z,scores:c*(y?1:2),"resample masses":c,prefixes:c,"moment partials":v,moments:6,"state summary":Oe,...y?{"raster affine":10}:{}};for(let[e,t]of Object.entries(x)){let n=t*Uint32Array.BYTES_PER_ELEMENT;s(i.device,a,e,n,`reduce particleCount`),u(a,`${e} byteLength`,n,i.device.limits.maxBufferSize)}let S=i.device.limits;u(a,`state publication storage bindings`,8,S.maxStorageBuffersPerShaderStage),u(a,`moment workgroup size`,256,S.maxComputeWorkgroupSizeX),u(a,`moment workgroup invocations`,256,S.maxComputeInvocationsPerWorkgroup),u(a,`moment workgroup storage bytes`,256*Float32Array.BYTES_PER_ELEMENT,S.maxComputeWorkgroupStorageSize);let C=`
const PARTICLE_COUNT = ${c}u;
const MASS_SCALE = ${2**Math.min(24,Math.floor(Math.log2(2**31/c)))}u;
const MOMENT_TILE_COUNT = ${_}u;
${ie}
`,w=(e,t)=>n(i,{...t,id:`${a}-${e}`,operation:g,variant:e,declarations:C+(t.declarations??``)}),D=b(i,`${a}-candidates`,`float32x4`,c),O=b(i,`${a}-diagnostics`,`uint32`,Z),k=b(i,`${a}-scores`,y?`float32`:`float32x2`,c),A=b(i,`${a}-resample-masses`,`uint32`,c),j=b(i,`${a}-prefixes`,`uint32`,c),M=b(i,`${a}-moment-partials`,`float32`,v),N=b(i,`${a}-moments`,`float32`,6),P=b(i,`${a}-state-summary`,`float32`,Oe),F=t(`diagnostics`,O,`atomic`),I=t(`candidates`,D),L=t(`candidates`,D,`read_write`),R=t(`parameters`,p),z=t(`randomKey`,m),B=t(`prefixes`,j),V=t(`stateSummary`,P),H=f.kind===`occupancy`?T(i,`${a}-raster-affine`,f.affineParameters):void 0,U=t(`observationValues`,f.values),W=[U];return f.kind===`occupancy`&&f.validity&&W.push(t(`observationValidity`,f.validity)),H&&W.push(t(`affineParameters`,H.parameters)),[...H?.nodes??[],r(i,{id:`${a}-reset`,operation:g,view:O,type:`u32`,value:`0u`}),...f.kind===`range`?[w(`validate-observation`,{bindings:[U,F],invocationCount:1,declarations:se,body:ce})]:[],w(`propagate`,{bindings:[t(`priorPoses`,l),t(`priorWeights`,d),R,z,L,F],invocationCount:c,declarations:ae,body:oe}),w(`score`,{bindings:[I,F,t(`scores`,k,`read_write`),...W],invocationCount:c,modules:y?void 0:[e],declarations:ue(f),body:de(f.kind)}),...y?[]:[w(`select-range-reference`,{bindings:[t(`scores`,k),F],invocationCount:c,declarations:fe,body:pe})],w(`combine-weights`,{bindings:[L,F,t(`scores`,k),...f.kind===`range`?[U]:[]],invocationCount:c,modules:y?void 0:[e],declarations:ge,body:he(f.kind)}),w(`prepare-masses`,{bindings:[L,F,t(`resampleMasses`,A,`read_write`)],invocationCount:c,declarations:_e,body:ve}),...new E({id:`${a}-prefix-scan`,input:A,output:j,mode:`inclusive`}).getCommandNodes(i),w(`moment-partials`,{bindings:[I,t(`momentPartials`,M,`read_write`)],invocationCount:v*256,workgroupSize:256,guardIndex:!1,declarations:Y,body:ye}),w(`moments`,{bindings:[t(`momentPartials`,M),t(`moments`,N,`read_write`)],invocationCount:1536,workgroupSize:256,guardIndex:!1,declarations:Y,body:be}),w(`summarize`,{bindings:[R,t(`moments`,N),t(`estimate`,h.estimate,`read_write`),t(`effectiveSampleSize`,h.effectiveSampleSize,`read_write`),t(`resampled`,h.resampled,`read_write`),t(`stateSummary`,P,`read_write`)],invocationCount:1,declarations:xe,body:Se}),w(`publish-status`,{bindings:[V,F,t(`statusApproximation`,h.status.approximation,`read_write`),t(`statusComplete`,h.status.complete,`read_write`),t(`statusInvalidCount`,h.status.invalidCount,`read_write`),t(`statusUnresolvedCount`,h.status.unresolvedCount,`read_write`)],invocationCount:1,body:Ce}),w(`publish-posterior`,{bindings:[I,V,t(`posteriorWeights`,h.posteriorWeights,`read_write`)],invocationCount:c,declarations:we,body:Te}),w(`publish-state`,{bindings:[B,I,V,z,t(`nextPoses`,h.poses,`read_write`),t(`nextWeights`,h.weights,`read_write`),t(`ancestorIds`,h.ancestorIds,`read_write`),t(`validity`,h.validity,`read_write`)],invocationCount:c,declarations:Ee,body:De})]}function Ae(e,t){o(e,typeof t==`object`&&!!t,`observation must provide an occupancy band and grid or one range row`);let n=t.kind;if(a(e,`observation.kind`,n,[`occupancy`,`range`]),n===`range`){let{values:r}=x(t,[`values`]);return f(r,[`float32x4`],e,`observation.values`),l(e,`observation.values`,r,1),Object.freeze({kind:n,values:r})}let{grid:r,band:i}=x(t,[`grid`,`band`]);o(e,typeof r==`object`&&!!r,`observation.grid must provide width, height, affine and pixelInterpretation`);let{width:s,height:c,affine:u,pixelInterpretation:p}=x(r,[`width`,`height`,`affine`,`pixelInterpretation`]),m=H;d(e,`observation.grid.width`,s,1,m),d(e,`observation.grid.height`,c,1,m),d(e,`observation.grid.width * height`,s*c,1,m),a(e,`observation.grid.pixelInterpretation`,p,[`area`,`point`]),o(e,Array.isArray(u)&&u.length===6,`observation.grid.affine must have six finite coefficients`);let g=[...u];o(e,g.every(Number.isFinite),`observation.grid.affine must have six finite coefficients`);let[_,v,y,b,S,C]=g,w=_*S-v*b,T=[S,-v,-b,_].map(e=>Math.fround(e/w)),[E,D,O,k]=T,A=E*k-D*O,j=U;o(e,T.every(e=>Number.isFinite(e)&&Math.abs(e)<=j)&&A!==0&&Math.sign(A)===Math.sign(w),`observation.grid.affine must have a nonsingular float32 inverse with axes within ±${j}`),h(e,`observation.grid.affine originX`,y,-j,j),h(e,`observation.grid.affine originY`,C,-j,j),o(e,typeof i==`object`&&!!i,`observation.band must provide a packed float32 occupancy band`);let{format:M,storage:N,validity:P,scale:F,offset:I,noDataValue:L}=x(i,[`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);o(e,M===`float32`,`observation.band.format must be float32`),o(e,N?.kind===`buffer`,`observation.band.storage must be buffer`);let{values:R}=x(N,[`values`]);o(e,F===void 0||F===1,`observation.band.scale must be omitted or 1 for raw occupancy probabilities`),o(e,I===void 0||I===0,`observation.band.offset must be omitted or 0 for raw occupancy probabilities`);let z=L!==void 0&&!Number.isNaN(L);z&&h(e,`observation.band.noDataValue`,L),f(R,[`float32`],e,`observation.band.storage.values`),l(e,`observation.band.storage.values`,R,s*c),P!==void 0&&(f(P,[`uint32`],e,`observation.band.validity`),l(e,`observation.band.validity`,P,s*c));let B=Math.fround(y),V=Math.fround(C);return Object.freeze({kind:n,width:s,height:c,values:R,validity:P,hasFiniteNoData:z,affineParameters:Float32Array.of(...T,B,V,y-B,C-V,p===`point`?.5:0,z?L:0)})}var je=class{id;spatialContext;estimatedCommandNodeCount;state;views;constructor(e){let t=x(e,[`id`,`particleCount`,`spatialContext`,`poses`,`weights`,`observation`,`parameters`,`randomKey`,`output`]),n=t.id??`particle-filter-localization`,r={id:n,contributor:`GPUParticleFilterLocalization`},{particleCount:i,poses:a,weights:s,parameters:c,randomKey:u}=t;d(r,`particleCount`,i,1,V);let h=_(n,t.spatialContext,{...v,metrics:[`native`],measure:`distance`});f(a,[`float32x3`],r,`poses`),l(r,`poses`,a,i),f(s,[`float32`],r,`weights`),l(r,`weights`,s,i),f(c,[`float32`],r,`parameters`),l(r,`parameters`,c,7),f(u,[`uint32`],r,`randomKey`),l(r,`randomKey`,u,3);let b=Ae(r,t.observation);o(r,t.output!==null&&typeof t.output==`object`,`output must provide the particle, estimate and status views`);let C=x(t.output,[`poses`,`weights`,`posteriorWeights`,`ancestorIds`,`validity`,`estimate`,`effectiveSampleSize`,`resampled`,`status`]);o(r,C.status!==null&&typeof C.status==`object`,`output.status must provide the named uint32 scalar views`);let T=S(r,C.status,K),E={};for(let[e,t]of[[`poses`,`float32x3`],[`weights`,`float32`],[`posteriorWeights`,`float32`],[`ancestorIds`,`uint32`],[`validity`,`uint32`]]){let n=`output.${e}`,a=C[e];f(a,[t],r,n),o(r,a.length>=i,`${n} must have at least ${i} rows`),E[n]=a}for(let[e,t]of[[`estimate`,`float32x3`],[`effectiveSampleSize`,`float32`],[`resampled`,`uint32`]]){let n=`output.${e}`,i=C[e];f(i,[t],r,n),l(r,n,i,1),E[n]=i}for(let e of K){let t=`output.status.${e}`;f(T[e],[`uint32`],r,t),l(r,t,T[e],1),E[t]=T[e]}let D={poses:a,weights:s,parameters:c,randomKey:u,...b.kind===`occupancy`?{"observation.band.storage.values":b.values,"observation.band.validity":b.validity}:{"observation.values":b.values}};w(n,E,{strictAlignedBindings:!0}),m(n,E,D),y(n,E,D);let O={...D,...E};for(let[e,t]of Object.entries(O))t&&o(r,(t.buffer.usage&g.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`);this.estimatedCommandNodeCount=16+Number(b.kind===`range`),p(n,this.estimatedCommandNodeCount),this.id=n,this.spatialContext=h,this.state=Object.freeze({particleCount:i,poses:a,weights:s,parameters:c,randomKey:u,observation:b,output:Object.freeze({...C,status:T})}),this.views=Object.freeze(O)}getCommandNodes(e){return c(this.id,e,Object.values(this.views)),C(e,this.id,this.views),ke(e,this.id,this.state)}},Q=160,$=4,Me=[.5,.32],Ne=R({parameters:z,caption:`Synthetic poses update from one landmark range. The large dot is the pose estimate.`,createInputs({seed:e,world:t}){let n=Math.min(t.width,t.height)/18,r=t.width/2,i=t.height/2,a=new Float32Array(480),o=new Float32Array(320),s=new Float32Array(Q);for(let e=0;e<Q;e++){let t=e*Math.PI*(3-Math.sqrt(5)),c=Math.sqrt((e+.5)/Q),l=5.75*c*Math.cos(t)-.5,u=4.5*c*Math.sin(t);a.set([l,u,.3*Math.sin(t)],3*e),o.set([r+n*l,i+n*u],2*e),s[e]=e%2==0?1:3}return{poses:a,positions:o,weights:s,scale:n,centerX:r,centerY:i,randomKey:te({seed:e>>>0,step:1}),landmark:[0,Math.fround((.5-Me[1])*t.height/n)]}},build(e,t){let r=e.upload(`prior-poses`,`float32x3`,t.poses),i=e.upload(`prior-positions`,`float32x2`,t.positions),a=e.upload(`prior-weights`,`float32`,t.weights),o=e.upload(`random-key`,`uint32`,t.randomKey),s=e.allocate(`parameters`,`float32`,7),c=e.allocate(`landmark-range`,`float32x4`,1),l=e.allocate(`next-poses`,`float32x3`,Q),u=e.allocate(`next-weights`,`float32`,Q),d=e.allocate(`estimate`,`float32x3`,1),f=e.allocate(`effective-sample-size`,`float32`,1),p=e.allocate(`resampled`,`uint32`,1),m=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new je({particleCount:Q,poses:r.view,weights:a.view,parameters:s.view,randomKey:o.view,observation:{kind:`range`,values:c.view},output:{poses:l.view,weights:u.view,posteriorWeights:e.allocate(`posterior-weights`,`float32`,Q).view,ancestorIds:e.allocate(`ancestor-ids`,`uint32`,Q).view,validity:e.allocate(`validity`,`uint32`,Q).view,estimate:d.view,effectiveSampleSize:f.view,resampled:p.view,status:{approximation:m(`approximation`),complete:m(`complete`),invalidCount:m(`invalid-count`),unresolvedCount:m(`unresolved-count`)}}}));let h=e.allocate(`next-positions`,`float32x2`,Q),g=e.allocate(`estimate-position`,`float32x2`,1);return e.graph.add({getCommandNodes:e=>[n(e,{id:`particle-localization-display`,operation:`ParticleLocalizationDisplay`,invocationCount:Q,bindings:[{name:`nextPoseWords`,view:l.view,type:`f32`,access:`read`},{name:`estimateWords`,view:d.view,type:`f32`,access:`read`},{name:`nextPositionWords`,view:h.view,type:`f32`,access:`read_write`},{name:`estimatePositionWords`,view:g.view,type:`f32`,access:`read_write`}],body:`
let scale = f32(${t.scale.toFixed(9)});
let centerX = f32(${t.centerX.toFixed(9)});
let centerY = f32(${t.centerY.toFixed(9)});
let poseWord = nextPoseWordsOffset + 3u * index;
let positionWord = nextPositionWordsOffset + 2u * index;
nextPositionWords[positionWord] = centerX + scale * nextPoseWords[poseWord];
nextPositionWords[positionWord + 1u] = centerY + scale * nextPoseWords[poseWord + 1u];
if (index == 0u) {
  estimatePositionWords[estimatePositionWordsOffset] = centerX + scale * estimateWords[estimateWordsOffset];
  estimatePositionWords[estimatePositionWordsOffset + 1u] = centerY + scale * estimateWords[estimateWordsOffset + 1u];
}
`})]}),{outputs:{priorPositions:i,nextPositions:h,nextWeights:u,estimatePosition:g,effectiveSampleSize:f,resampled:p},update:({forward:e,standardDeviation:n})=>{s.write(ee({forward:e,forwardStandardDeviation:.16,lateralStandardDeviation:.12,resampleThreshold:.5})),c.write(ne({landmarkX:t.landmark[0],landmarkY:t.landmark[1],range:$,standardDeviation:n}))}}},interaction:{kind:`place`,hint:`move the landmark`,rest:Me,resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=Math.fround((e.unitX-.5)*r.width/t.scale),o=Math.fround((.5-e.unitY)*r.height/t.scale),s=a!==t.landmark[0]||o!==t.landmark[1];t.landmark=[a,o];let c=[t.centerX+t.scale*a,t.centerY+t.scale*o],l=i(n.effectiveSampleSize)?.[0],u=i(n.resampled)?.[0];return{rerun:s,glyphs:[{shape:`crosshair`,at:c},{shape:`ring`,at:c,radius:$*t.scale}],readout:l===void 0?`Range ${$} m`:`ESS ${l.toFixed(0)}/${Q}${u?` · resampled`:``}`}}},draw:({outputs:e})=>[{layer:`dots`,positions:e.priorPositions,radius:1.8,context:!0},{layer:`dots`,positions:e.nextPositions,values:e.nextWeights,range:[0,2/Q],radius:3.6,sizeByValue:!0,fade:!0},{layer:`dots`,positions:e.estimatePosition,color:[.92,.39,.16,1],radius:5.2}]});export{Ne as default};