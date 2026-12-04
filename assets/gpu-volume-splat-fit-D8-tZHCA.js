import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,N as c,P as l,_ as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./splat-voxel-grid-BAR_1WPC.js";import{t as g}from"./permutation-random-DeOcgHca.js";import{t as _}from"./philox-random-CF1QEW4n.js";import{n as v}from"./uint64-wgsl-j3I60ZlC.js";import{d as y,o as b,s as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{t as T}from"./gpu-reduction-3lRYdrui.js";import{t as E}from"./gpu-scan-DYqXBYCv.js";import{t as D}from"./gpu-uint64-scan--vn3YvRq.js";import{t as O}from"./binary-search-wgsl-KqEjkes6.js";import{i as k,t as ee}from"./gpu-adam-step-DXERoAHf.js";import{t as A}from"./compensated-sum-wgsl-BN0GHFR_.js";import{t as j}from"./multiplication-rounding-error-wgsl-P721A62W.js";var M=`volume-splat-fit`,N=2**20,P=10000000150474662e14,te=2**40,ne=.25,re=8192,F=Math.fround(1e-20),I=0x56bc7600000000000,L=65536,R=Math.fround(1e-8);function ie(t={}){let{origin:n=[0,0,0],cellSize:r=1,initialSigma:i=1,learningRate:a=.03,tolerance:o=0,seed:s=0}=t,c=M;m(c,`cellSize`,r,F,I),e(c,Array.isArray(n)&&n.length===3,`origin must have exactly 3 coordinates`);let l=Math.fround(Math.fround(r)*L);for(let[e,t]of n.entries())m(c,`origin[${e}]`,t,-l,l);return m(c,`initialSigma`,i,ne,re),m(c,`learningRate`,a,R,1),m(c,`tolerance`,o,0,1),u(c,`seed`,s,0,4294967295),new Float32Array([...n,r,i,a,o,s&65535,s>>>16])}var ae=`
fn isUsableDensity(density: f32) -> bool {
  let bits = bitcast<u32>(density);
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u || (bits == magnitude && magnitude >= 0x00800000u
    && magnitude <= bitcast<u32>(f32(${S(P)})));
}
`,oe=`
${C}
fn getVolumeOrigin() -> vec3<f32> {
  return vec3<f32>(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]);
}
fn isUsableSeedHalf(value: f32) -> bool {
  return value >= 0.0 && value <= 65535.0 && value == floor(value);
}
fn areVolumeSettingsUsable() -> bool {
  for (var word = 0u; word < 9u; word++) {
    if (!isFiniteValue(settings[settingsOffset + word])) { return false; }
  }
  let cellSize = settings[settingsOffset + 3u];
  let initialSigma = settings[settingsOffset + 4u];
  let learningRate = settings[settingsOffset + 5u];
  let tolerance = settings[settingsOffset + 6u];
  return cellSize >= ${S(F)}
    && cellSize <= ${S(I)}
    && all(abs(getVolumeOrigin()) <= vec3<f32>(cellSize * ${L}.0))
    && initialSigma >= ${S(ne)}
    && initialSigma <= ${S(re)}
    && learningRate >= ${S(R)}
    && learningRate <= ${S(1)}
    && tolerance >= 0.0 && tolerance <= 1.0
    && isUsableSeedHalf(settings[settingsOffset + 7u])
    && isUsableSeedHalf(settings[settingsOffset + 8u]);
}
`,se=`
${g}
fn makeVolumeDraw(row: u32, iteration: u32, phase: u32) -> PhiloxStream {
  let seed = u32(settings[settingsOffset + 7u]) | (u32(settings[settingsOffset + 8u]) << 16u);
  let key = vec2<u32>(seed, 0u);
  return createPhiloxStream(key, row, 8u * iteration + phase, ${_.fittingMinibatchOrder.id}u);
}
fn drawVolumeRank(row: u32, iteration: u32, phase: u32, count: u32) -> u32 {
  var stream = makeVolumeDraw(row, iteration, phase);
  return nextPhiloxBelow(&stream, count);
}
`,ce=`
${v}
fn drawVolumeImportanceRank(row: u32, phase: u32, total: vec2<u32>) -> vec2<u32> {
  var stream = makeVolumeDraw(row, 0u, phase);
  if (total.x == 0u) {
    return vec2<u32>(0u, nextPhiloxBelow(&stream, total.y));
  }
  // Uniform on a whole number of 32-bit low-word ranges. Only the last range
  // may be partial, so each pair is accepted with probability at least one half.
  let largest = subtractUint64(total, vec2<u32>(0u, 1u));
  loop {
    let high = nextPhiloxBelow(&stream, largest.x + 1u);
    let low = nextPhiloxUint32(&stream);
    let rank = vec2<u32>(high, low);
    if (isLessUint64(rank, total)) { return rank; }
  }
}
`,z=`
override COLUMNS: u32;
override ROWS: u32;

fn getVoxelCentre(index: u32) -> vec3<f32> {
  return vec3<f32>(f32(index % COLUMNS), f32((index / COLUMNS) % ROWS),
    f32(index / (COLUMNS * ROWS))) + vec3<f32>(0.5);
}
`,le=`
fn getGaussianFalloff(displacementInSigmas: vec3<f32>) -> f32 {
  let squaredDistance = dot(displacementInSigmas, displacementInSigmas);
  return select(exp(-0.5 * squaredDistance), 1.0, squaredDistance == 0.0);
}
`,ue=`
fn getNormalizedDensity(value: f32, peakValue: f32) -> f32 {
  // Preserve an exactly unit peak across GPU division implementations.
  return select(clamp(value / peakValue, 0.0, 1.0), 1.0, value == peakValue);
}
`,de=`
const WEIGHTS_PER_SPLAT = 7u;

fn getModelCentre(base: u32) -> vec3<f32> {
  return vec3<f32>(weights[base], weights[base + 1u], weights[base + 2u]);
}
fn getModelLogScale(base: u32) -> vec3<f32> {
  return vec3<f32>(weights[base + 3u], weights[base + 4u], weights[base + 5u]);
}
fn getModelAmplitude(base: u32) -> f32 {
  return weights[base + 6u];
}
`,fe=`
fn getModelPrediction(centre: vec3<f32>) -> f32 {
  var prediction = 0.0;
  // contract-allow: single-invocation GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS = 64.
  for (var splat = 0u; splat < SPLAT_COUNT; splat++) {
    let base = weightsOffset + splat * WEIGHTS_PER_SPLAT;
    let displacementInSigmas = (centre - getModelCentre(base)) * exp(-getModelLogScale(base));
    prediction += getModelAmplitude(base) * getGaussianFalloff(displacementInSigmas);
  }
  return prediction;
}
`,pe=`
override TILE_COLUMNS: u32;
override TILE_ROWS: u32;
const TILE_SIZE = 4u;
const TILE_VOXELS = TILE_SIZE * TILE_SIZE * TILE_SIZE;

fn getTileOrigin(tile: u32) -> vec3<u32> {
  return TILE_SIZE * vec3<u32>(tile % TILE_COLUMNS,
    (tile / TILE_COLUMNS) % TILE_ROWS, tile / (TILE_COLUMNS * TILE_ROWS));
}
fn getTileVoxel(origin: vec3<u32>, slot: u32) -> vec3<u32> {
  return origin + vec3<u32>(slot % TILE_SIZE, (slot / TILE_SIZE) % TILE_SIZE,
    slot / (TILE_SIZE * TILE_SIZE));
}
`,me=`GPUVolumeSplatFit`,B=y,V=(e,t)=>y(e,t,`read_write`),he=k();function H(e,t,r,i,a){let{volume:o,parameters:s,dimensions:c,output:l,splatCount:u,maximumIterations:d}=r,{voxelCount:f,batchCount:p,weightCount:m}=i,{status:h}=l,g=a?.warmStart,_=m+1,v=p*u,[y,C,w]=c,k={COLUMNS:y,ROWS:C},A={...k,SPLAT_COUNT:u},j=(r,i)=>n(e,`${t}-${r}`,`float32`,i),M=(r,i)=>n(e,`${t}-${r}`,`uint32`,i),N=(n,r)=>x(e,{id:`${t}-${n}`,operation:me,variant:n,...r}),P=j(`clean-density`,f),F=M(`eligible`,f),I=M(`rejected`,f),L=M(`eligible-prefix`,f),R=M(`importance-low`,f),ie=M(`importance-high`,f),pe=M(`importance-prefix-low`,f),H=M(`importance-prefix-high`,f),U=M(`importance-prefix`,2*f),W=j(`density-peak`,1),G=B(`settings`,s),K=B(`peak`,W),q=B(`density`,P),J=B(`eligiblePrefix`,L),Y=`override VOXEL_COUNT: u32;`,X={VOXEL_COUNT:f},_e=z+de+`
override SPLAT_COUNT: u32;
`,Z=b(e,{id:`${t}-training-gate`,operation:me,shapes:[[p],[v],[_],[m],[1]]}),Q=j(`weights`,m),ve=j(`first-moment`,m),ye=j(`second-moment`,m),be=j(`optimizer-parameters`,6),xe=M(`optimizer-invalid`,1),Se=j(`loss-history`,d+1),Ce=M(`run-state`,1),we=M(`batch-rows`,p),Te=j(`batch-residuals`,p),Ee=j(`batch-terms`,p*_),De=j(`batch-term-sums`,_),Oe=e.createDataView(De.buffer,{format:`float32`,length:m}),ke=e.createDataView(De.buffer,{format:`float32`,byteOffset:4*m,length:1}),Ae=M(`encoded-errors`,f),je=g?.initialize?`
  if (previousFit[previousFitOffset] != 0.0) {
    let base = weightsOffset + index * WEIGHTS_PER_SPLAT;
    let previousBase = previousFitOffset + 1u + index * WEIGHTS_PER_SPLAT;
    for (var parameter = 0u; parameter < WEIGHTS_PER_SPLAT - 1u; parameter++) {
      weights[base + parameter] = previousFit[previousBase + parameter];
    }
    weights[base + 6u] = select(0.0, previousFit[previousBase + 6u], state == 2u);
    return;
  }`:``,Me=o.validity?[B(`inputValidity`,o.validity)]:[],$=[N(`classify-density`,{invocationCount:f,bindings:[B(`inputDensity`,o.values),...Me,V(`density`,P),V(`eligible`,F),V(`rejected`,I)],declarations:ae,body:`let observed = inputDensity[inputDensityOffset + index];
  let included = ${o.validity?`inputValidity[inputValidityOffset + index] != 0u`:`true`};
  let usable = isUsableDensity(observed);
  density[densityOffset + index] = select(-1.0, observed, included && usable);
  eligible[eligibleOffset + index] = u32(included && usable);
  rejected[rejectedOffset + index] = u32(included && !usable);`}),...new T({id:`${t}-peak`,input:P,output:W,operation:`max`}).getCommandNodes(e),...new T({id:`${t}-invalid-count`,input:I,output:h.invalidCount,operation:`sum`}).getCommandNodes(e),...new E({id:`${t}-eligible-scan`,input:F,output:L,mode:`inclusive`}).getCommandNodes(e),N(`make-importance`,{invocationCount:f,bindings:[q,K,V(`importanceLow`,R),V(`importanceHigh`,ie)],declarations:ue,body:`let observed = density[densityOffset + index];
  var mass = 0.0;
  if (observed > 0.0) {
    let normalized = getNormalizedDensity(observed, peak[peakOffset]);
    mass = round(normalized * ${te}.0);
  }
  let high = u32(mass / 4294967296.0);
  importanceLow[importanceLowOffset + index] = u32(mass - f32(high) * 4294967296.0);
  importanceHigh[importanceHighOffset + index] = high;`}),...new D({id:`${t}-importance-scan`,inputLow:R,inputHigh:ie,outputLow:pe,outputHigh:H}).getCommandNodes(e),N(`pack-importance-prefix`,{invocationCount:f,bindings:[B(`prefixLow`,pe),B(`prefixHigh`,H),V(`importancePrefix`,U)],body:`let destination = importancePrefixOffset + 2u * index;
  importancePrefix[destination] = prefixLow[prefixLowOffset + index];
  importancePrefix[destination + 1u] = prefixHigh[prefixHighOffset + index];`}),N(`prepare-fit`,{invocationCount:1,bindings:[G,J,K,V(`runState`,Ce),V(`adamSettings`,be),Z.binding],declarations:Y+oe,constants:X,body:`let eligibleCount = eligiblePrefix[eligiblePrefixOffset + VOXEL_COUNT - 1u];
  let usable = eligibleCount > 0u && areVolumeSettingsUsable();
  let hasSignal = peak[peakOffset] > 0.0;
  runState[runStateOffset] = select(0u, select(1u, 2u, hasSignal), usable);
  adamSettings[adamSettingsOffset] = settings[settingsOffset + 5u];
  adamSettings[adamSettingsOffset + 1u] = ${S(he[1])};
  adamSettings[adamSettingsOffset + 2u] = ${S(he[2])};
  adamSettings[adamSettingsOffset + 3u] = ${S(he[3])};
  adamSettings[adamSettingsOffset + 4u] = select(0.0, settings[settingsOffset + 6u],
    eligibleCount <= ${p}u);
  adamSettings[adamSettingsOffset + 5u] = 0.0;
  ${Z.armWGSL}
  if (!usable || !hasSignal) { ${Z.disarmWGSL} }`}),N(`reset-optimizer`,{invocationCount:m,bindings:[B(`runState`,Ce),V(`firstMoment`,ve),V(`secondMoment`,ye),V(`iterations`,h.iterationCount),V(`converged`,h.converged),V(`limited`,h.iterationLimitReached),V(`optimizerInvalid`,xe)],body:`firstMoment[firstMomentOffset + index] = 0.0;
  secondMoment[secondMomentOffset + index] = 0.0;
  if (index == 0u) {
    let state = runState[runStateOffset];
    iterations[iterationsOffset] = 0u;
    converged[convergedOffset] = u32(state == 1u);
    limited[limitedOffset] = 0u;
    optimizerInvalid[optimizerInvalidOffset] = u32(state == 0u);
  }`}),N(`initialize-splats`,{invocationCount:u,bindings:[G,B(`runState`,Ce),q,K,J,B(`importancePrefix`,U),...g?.initialize?[B(`previousFit`,g.previousFit)]:[],V(`weights`,Q)],declarations:Y+z+de+se+ce+ue+O(`eligiblePrefix`)+O(`importancePrefix`,`u64`)+`
override INITIAL_AMPLITUDE_SCALE: f32;
`,constants:{...k,...X,INITIAL_AMPLITUDE_SCALE:Math.fround(1/u)},body:`let state = runState[runStateOffset];
  if (state == 0u) { return; }${je}
  let last = VOXEL_COUNT - 1u;
  let eligibleCount = eligiblePrefix[eligiblePrefixOffset + last];
  var voxel: u32;
  var amplitude = 0.0;
  if (state == 2u) {
    let massWord = importancePrefixOffset + 2u * last;
    let total = vec2<u32>(importancePrefix[massWord + 1u], importancePrefix[massWord]);
    let rank = drawVolumeImportanceRank(index, 3u, total);
    voxel = upperBoundImportancePrefix(0u, VOXEL_COUNT, rank);
    amplitude = getNormalizedDensity(density[densityOffset + voxel], peak[peakOffset])
      * INITIAL_AMPLITUDE_SCALE;
  } else {
    let rank = drawVolumeRank(index, 0u, 3u, eligibleCount);
    voxel = upperBoundEligiblePrefix(0u, VOXEL_COUNT, rank);
  }
  let centre = getVoxelCentre(voxel);
  let logSigma = log(settings[settingsOffset + 4u]);
  let base = weightsOffset + index * WEIGHTS_PER_SPLAT;
  weights[base] = centre.x;
  weights[base + 1u] = centre.y;
  weights[base + 2u] = centre.z;
  weights[base + 3u] = logSigma;
  weights[base + 4u] = logSigma;
  weights[base + 5u] = logSigma;
  weights[base + 6u] = amplitude;`})],Ne=e=>N(`${e}-sample-and-evaluate`,{invocationCount:p,...Z.getGate(0),bindings:[J,G,K,q,B(`weights`,Q),B(`iterations`,h.iterationCount),V(`batchRows`,we),V(`batchResiduals`,Te)],declarations:Y+_e+le+fe+se+ue+O(`eligiblePrefix`),constants:{...A,...X},body:`let eligibleCount = eligiblePrefix[eligiblePrefixOffset + VOXEL_COUNT - 1u];
  var rank = index;
  if (eligibleCount > INVOCATION_COUNT) {
    rank = drawVolumeRank(index, iterations[iterationsOffset], 4u,
      eligibleCount);
  }
  var voxel = VOXEL_COUNT;
  var residual = 0.0;
  if (rank < eligibleCount) {
    voxel = upperBoundEligiblePrefix(0u, VOXEL_COUNT, rank);
    let observed = getNormalizedDensity(density[densityOffset + voxel], peak[peakOffset]);
    residual = getModelPrediction(getVoxelCentre(voxel)) - observed;
  }
  batchRows[batchRowsOffset + index] = voxel;
  batchResiduals[batchResidualsOffset + index] = residual;`}),Pe=n=>new ee({id:`${t}-${n}-adam`,gradients:Oe,loss:ke,parameters:be,maximumIterations:d,output:{weights:Q,firstMoment:ve,secondMoment:ye,lossHistory:Se,status:{iterationCount:h.iterationCount,converged:h.converged,iterationLimitReached:h.iterationLimitReached,invalidCount:xe}}}).getCommandNodes(e);for(let e=0;e<d;e++){let t=`round-${e}`;$.push(Ne(t),N(`${t}-differentiate`,{invocationCount:v,...Z.getGate(1),bindings:[J,B(`weights`,Q),B(`batchRows`,we),B(`batchResiduals`,Te),V(`terms`,Ee)],declarations:Y+_e+le+`
override BATCH_COUNT: u32;
`,constants:{...A,...X,BATCH_COUNT:p},body:`let row = index / SPLAT_COUNT;
  let splat = index % SPLAT_COUNT;
  let termCount = SPLAT_COUNT * WEIGHTS_PER_SPLAT + 1u;
  let destination = termsOffset + row * termCount + splat * WEIGHTS_PER_SPLAT;
  let voxel = batchRows[batchRowsOffset + row];
  let denominator = f32(min(BATCH_COUNT, eligiblePrefix[eligiblePrefixOffset + VOXEL_COUNT - 1u]));
  let residual = batchResiduals[batchResidualsOffset + row];

  var centreGradient = vec3<f32>(0.0);
  var logScaleGradient = vec3<f32>(0.0);
  var amplitudeGradient = 0.0;
  if (voxel < VOXEL_COUNT) {
    let base = weightsOffset + splat * WEIGHTS_PER_SPLAT;
    let inverseSigma = exp(-getModelLogScale(base));
    let inSigmas = (getVoxelCentre(voxel) - getModelCentre(base)) * inverseSigma;
    amplitudeGradient = (2.0 * residual / denominator) * getGaussianFalloff(inSigmas);
    let scaledGradient = amplitudeGradient * getModelAmplitude(base);
    centreGradient = scaledGradient * inSigmas * inverseSigma;
    logScaleGradient = scaledGradient * inSigmas * inSigmas;
  }
  terms[destination] = centreGradient.x;
  terms[destination + 1u] = centreGradient.y;
  terms[destination + 2u] = centreGradient.z;
  terms[destination + 3u] = logScaleGradient.x;
  terms[destination + 4u] = logScaleGradient.y;
  terms[destination + 5u] = logScaleGradient.z;
  terms[destination + 6u] = amplitudeGradient;
  if (splat == 0u) {
    terms[termsOffset + row * termCount + termCount - 1u] = residual * residual / denominator;
  }`}),N(`${t}-sums-tiles`,{invocationCount:_,...Z.getGate(2),bindings:[B(`terms`,Ee),V(`sums`,De)],declarations:`override BATCH_COUNT: u32;`,constants:{BATCH_COUNT:p},body:`var total = 0.0;
  for (var row = 0u; row < 256u; row++) {
    if (row == BATCH_COUNT) { break; }
    total += terms[termsOffset + row * INVOCATION_COUNT + index];
  }
  sums[sumsOffset + index] = total;`}),...Pe(t),N(`${t}-project`,{invocationCount:m,...Z.getGate(3),bindings:[V(`weights`,Q)],declarations:`const WEIGHTS_PER_SPLAT = 7u;`,body:`let parameter = index % WEIGHTS_PER_SPLAT;
  let destination = weightsOffset + index;
  let value = weights[destination];
  if (parameter < 3u) {
    let maximumCentre = vec3<f32>(${y}.0, ${C}.0, ${w}.0)[parameter] - 0.5;
    weights[destination] = clamp(value, 0.5, maximumCentre);
  } else if (parameter < 6u) {
    weights[destination] = clamp(value,
      log(${S(ne)}),
      log(${S(re)}));
  } else {
    weights[destination] = clamp(value, 0.0, 1.0);
  }`}),N(`${t}-stop`,{invocationCount:1,bindings:[B(`converged`,h.converged),B(`optimizerInvalid`,xe),Z.binding],body:`if (converged[convergedOffset] != 0u || optimizerInvalid[optimizerInvalidOffset] != 0u) {
    ${Z.disarmWGSL}
  }`}))}if(d>0){let[e]=Pe(`final`);$.push(Ne(`final`),N(`final-loss`,{invocationCount:1,...Z.getGate(4),bindings:[J,B(`batchResiduals`,Te),V(`loss`,ke)],declarations:Y+`
override BATCH_COUNT: u32;
`,constants:{...X,BATCH_COUNT:p},body:`let count = min(BATCH_COUNT, eligiblePrefix[eligiblePrefixOffset + VOXEL_COUNT - 1u]);
  let denominator = f32(count);
  var meanLoss = 0.0;
  // contract-allow: single-invocation GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE = 256.
  for (var row = 0u; row < 256u; row++) {
    if (row == count) { break; }
    let residual = batchResiduals[batchResidualsOffset + row];
    meanLoss += residual * residual / denominator;
  }
  loss[lossOffset] = meanLoss;`}),e)}return $.push(...ge(e,t,r,i,Q,Ce,xe,W,P,Ae,a?.tileScaledSquares)),g?.retain&&$.push(N(`retain-accepted-fit`,{invocationCount:m,bindings:[B(`fitValidity`,h.validity),B(`weights`,Q),V(`previousFit`,g.previousFit)],body:`if (fitValidity[fitValidityOffset] == 0u) { return; }
  previousFit[previousFitOffset + 1u + index] = weights[weightsOffset + index];
  if (index == 0u) { previousFit[previousFitOffset] = 1.0; }`})),$}function ge(e,t,n,r,i,a,o,s,c,l,u){let{output:d,parameters:f,splatCount:p,maximumIterations:m}=n,{splats:h,status:g,error:_}=d,[v,y,b]=n.dimensions,S=B(`settings`,f),C=u?`
  tileScaledSquares[tileScaledSquaresOffset + index] = scaledSquares;`:``,T=(n,r)=>x(e,{id:`${t}-${n}`,operation:me,variant:n,...r});return[T(`publish-status`,{invocationCount:1,bindings:[B(`runState`,a),B(`optimizerInvalid`,o),B(`peak`,s),V(`fitValidity`,g.validity),V(`approximation`,g.approximation),V(`limited`,g.iterationLimitReached),V(`densityScale`,d.densityScale)],body:`let state = runState[runStateOffset];
  let valid = state != 0u && optimizerInvalid[optimizerInvalidOffset] == 0u;
  fitValidity[fitValidityOffset] = u32(valid);
  approximation[approximationOffset] = u32(valid && state == 2u);
  densityScale[densityScaleOffset] = select(0.0, max(0.0, peak[peakOffset]), valid);
  if (!valid) {
    limited[limitedOffset] = 0u;
  } else if (${m}u == 0u) {
    limited[limitedOffset] = u32(state == 2u);
  }`}),T(`publish-splats`,{invocationCount:p,bindings:[S,B(`weights`,i),B(`fitValidity`,g.validity),V(`positions`,h.positions),V(`scales`,h.scales),V(`rotations`,h.rotations),V(`opacities`,h.opacities)],declarations:oe+de,body:`var position = vec3<f32>(0.0);
  var scale = vec3<f32>(1.0);
  var opacity = 0.0;
  if (fitValidity[fitValidityOffset] != 0u) {
    let base = weightsOffset + index * WEIGHTS_PER_SPLAT;
    let cellSize = settings[settingsOffset + 3u];
    position = getVolumeOrigin() + cellSize * getModelCentre(base);
    scale = cellSize * exp(getModelLogScale(base));
    opacity = getModelAmplitude(base);
  }
  let positionWord = positionsOffset + 3u * index;
  positions[positionWord] = position.x;
  positions[positionWord + 1u] = position.y;
  positions[positionWord + 2u] = position.z;
  let scaleWord = scalesOffset + 3u * index;
  scales[scaleWord] = scale.x;
  scales[scaleWord + 1u] = scale.y;
  scales[scaleWord + 2u] = scale.z;
  let rotationWord = rotationsOffset + 4u * index;
  rotations[rotationWord] = 1.0;
  rotations[rotationWord + 1u] = 0.0;
  rotations[rotationWord + 2u] = 0.0;
  rotations[rotationWord + 3u] = 0.0;
  opacities[opacitiesOffset + index] = opacity;`}),T(`measure-voxel-error`,{invocationCount:r.voxelCount,bindings:[S,B(`fitValidity`,g.validity),B(`peak`,s),B(`density`,c),B(`positions`,h.positions),B(`scales`,h.scales),B(`opacities`,h.opacities),V(`encodedErrors`,l)],declarations:oe+z+A+j+`
override SPLAT_COUNT: u32;
`,constants:{COLUMNS:v,ROWS:y,SPLAT_COUNT:p},body:`let destination = encodedErrorsOffset + index;
  let observed = density[densityOffset + index];
  if (fitValidity[fitValidityOffset] == 0u || observed < 0.0) {
    encodedErrors[destination] = 0xffffffffu;
    return;
  }
  let densityScale = peak[peakOffset];
  if (densityScale == 0.0) {
    encodedErrors[destination] = 0u;
    return;
  }
  let voxelCentre = getVoxelCentre(index);
  let cellSize = settings[settingsOffset + 3u];
  let origin = getVolumeOrigin();
  // Start with the negative observation so cancellation retains the residual in density units.
  var residual = vec2<f32>(-observed, 0.0);
  var precisionLimited = false;
  let minimumNormal = bitcast<f32>(0x00800000u);
  // Opacities are at most one. Below this exponent even unit opacity cannot recover a normal
  // density contribution. In the remaining interval flag a potentially flushed normalized tail.
  let recoverableExponent = log(minimumNormal) - log(densityScale);
  // Use the caller-visible float32 positions and scales when measuring the error.
  // contract-allow: single-invocation GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS = 64.
  for (var splat = 0u; splat < SPLAT_COUNT; splat++) {
    let positionWord = positionsOffset + 3u * splat;
    let position = vec3<f32>(positions[positionWord], positions[positionWord + 1u],
      positions[positionWord + 2u]);
    let scaleWord = scalesOffset + 3u * splat;
    let scale = vec3<f32>(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
    let centreInVoxels = (position - origin) / cellSize;
    let sigmaInVoxels = scale / cellSize;
    let displacement = (voxelCentre - centreInVoxels) / sigmaInVoxels;
    let exponent = -0.5 * dot(displacement, displacement);
    let opacity = opacities[opacitiesOffset + splat];
    if (opacity == 0.0) { continue; }
    let falloff = select(exp(exponent), 1.0, exponent == 0.0);
    let normalized = opacity * falloff;
    if (densityScale > 1.0 && normalized < minimumNormal
        && exponent >= recoverableExponent) {
      precisionLimited = true;
    }
    if (normalized == 0.0) { continue; }
    let contribution = normalized * densityScale;
    let normalizedCorrection = getMultiplicationRoundingError(opacity, falloff, normalized);
    let scaleCorrection = getMultiplicationRoundingError(normalized, densityScale, contribution);
    addCompensated(&residual, contribution);
    addCompensated(&residual, normalizedCorrection * densityScale + scaleCorrection);
  }
  // The sign bit of the nonnegative error carries the precision flag.
  let errorMagnitude = bitcast<u32>(abs(getCompensated(residual))) & 0x7fffffffu;
  encodedErrors[destination] = errorMagnitude | select(0u, 0x80000000u, precisionLimited);`}),T(`publish-tile-error`,{invocationCount:r.tileCount,bindings:[B(`encodedErrors`,l),B(`peak`,s),V(`maximumError`,_.maximumAbsoluteError),V(`rootMeanSquaredError`,_.rootMeanSquaredError),V(`peakSignalToNoiseRatio`,_.peakSignalToNoiseRatio),V(`validCount`,_.validCount),V(`precisionLimited`,_.precisionLimited),...u?[V(`tileScaledSquares`,u)]:[]],declarations:w+z+pe+`
override LAYERS: u32;
`,constants:{COLUMNS:v,ROWS:y,LAYERS:b,TILE_COLUMNS:r.tileColumns,TILE_ROWS:r.tileRows},body:`let tileOrigin = getTileOrigin(index);
  var count = 0u;
  var maximum = 0.0;
  var scaledSquares = 0.0;
  var limited = false;
  // Maintain sum((error / maximum)^2) so small representable errors survive squaring.
  for (var slot = 0u; slot < TILE_VOXELS; slot++) {
    let voxel = getTileVoxel(tileOrigin, slot);
    if (any(voxel >= vec3<u32>(COLUMNS, ROWS, LAYERS))) { continue; }
    let voxelIndex = voxel.x + COLUMNS * (voxel.y + ROWS * voxel.z);
    let errorWord = encodedErrors[encodedErrorsOffset + voxelIndex];
    if (errorWord == 0xffffffffu) { continue; }
    limited = limited || (errorWord & 0x80000000u) != 0u;
    let absoluteError = bitcast<f32>(errorWord & 0x7fffffffu);
    count += 1u;
    if (absoluteError > maximum) {
      let ratio = maximum / absoluteError;
      scaledSquares = scaledSquares * ratio * ratio + 1.0;
      maximum = absoluteError;
    } else if (maximum > 0.0) {
      let ratio = absoluteError / maximum;
      scaledSquares += ratio * ratio;
    }
  }
  validCount[validCountOffset + index] = count;
  precisionLimited[precisionLimitedOffset + index] = u32(limited);${C}
  if (count == 0u || limited) {
    maximumError[maximumErrorOffset + index] = getNaN();
    rootMeanSquaredError[rootMeanSquaredErrorOffset + index] = getNaN();
    peakSignalToNoiseRatio[peakSignalToNoiseRatioOffset + index] = getNaN();
  } else if (maximum == 0.0) {
    maximumError[maximumErrorOffset + index] = 0.0;
    rootMeanSquaredError[rootMeanSquaredErrorOffset + index] = 0.0;
    var infinityBits = 0x7f800000u;
    peakSignalToNoiseRatio[peakSignalToNoiseRatioOffset + index] = bitcast<f32>(infinityBits);
  } else {
    let rmsFactor = sqrt(scaledSquares / f32(count));
    maximumError[maximumErrorOffset + index] = maximum;
    rootMeanSquaredError[rootMeanSquaredErrorOffset + index] = maximum * rmsFactor;
    peakSignalToNoiseRatio[peakSignalToNoiseRatioOffset + index] =
      6.020599913 * (log2(peak[peakOffset]) - log2(maximum) - log2(rmsFactor));
  }`})]}var U=[`positions`,`scales`,`rotations`,`opacities`],W=[`maximumAbsoluteError`,`rootMeanSquaredError`,`peakSignalToNoiseRatio`,`validCount`,`precisionLimited`],G=[`validity`,`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`approximation`];function K(e,n){return t(e,n,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`]})}var q=class{id;spatialContext;estimatedCommandNodeCount;plan;constructor(e){this.plan=J(e),this.id=this.plan.id,this.spatialContext=this.plan.props.spatialContext,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){Y(e,this.plan);let{id:t,props:n,layout:r}=this.plan;return H(e,t,n,r)}};function J(t){let n=r(t,[`id`,`search`,`dimensions`,`spatialContext`,`volume`,`splatCount`,`batchSize`,`maximumIterations`,`parameters`,`output`]),a=n.id??`volume-splat-fit`;e(a,n.search===`exhaustive`,`search must be 'exhaustive'`);let s=K(a,n.spatialContext);e(a,Array.isArray(n.dimensions)&&n.dimensions.length===3,`dimensions must have 3 axes`);let m=Object.freeze([n.dimensions[0],n.dimensions[1],n.dimensions[2]]);for(let[e,t]of m.entries())u(a,`dimensions[${e}]`,t,1,h,`GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS`);let[g,_,v]=m,y=g*_*v;u(a,`dimensions voxel count`,y,1,N,`GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS`);let{splatCount:b,batchSize:x,maximumIterations:S,parameters:C}=n;u(a,`splatCount`,b,1,64,`GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS`),u(a,`batchSize`,x,1,256,`GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE`),u(a,`maximumIterations`,S,0,128,`GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS`);let w=124+S*7+(S>0?3:0);f(a,w),e(a,n.volume!=null&&typeof n.volume==`object`,`volume must be given as an object`);let T=r(n.volume,[`values`,`validity`]);e(a,n.output!=null&&typeof n.output==`object`,`output must be given as an object`);let E=r(n.output,[`splats`,`densityScale`,`error`,`status`]);e(a,E.splats!=null&&typeof E.splats==`object`,`output.splats must be given as an object`),e(a,E.error!=null&&typeof E.error==`object`,`output.error must be given as an object`),e(a,E.status!==null&&typeof E.status==`object`,`output.status must be an object`);let D=Object.freeze({splats:r(E.splats,U),densityScale:E.densityScale,error:r(E.error,W),status:i(a,E.status,G)}),O=Math.ceil(g/4),k=Math.ceil(_/4),ee=O*k*Math.ceil(v/4),A=[[`output.splats.positions`,D.splats.positions,`float32x3`,b],[`output.splats.scales`,D.splats.scales,`float32x3`,b],[`output.splats.rotations`,D.splats.rotations,`float32x4`,b],[`output.splats.opacities`,D.splats.opacities,`float32`,b],[`output.densityScale`,D.densityScale,`float32`,1],...W.map(e=>[`output.error.${e}`,D.error[e],e===`validCount`||e===`precisionLimited`?`uint32`:`float32`,ee]),...G.map(e=>[`output.status.${e}`,D.status[e],`uint32`,1])];for(let[e,t,n,r]of[[`volume.values`,T.values,`float32`,y],...T.validity===void 0?[]:[[`volume.validity`,T.validity,`uint32`,y]],[`parameters`,C,`float32`,9],...A])d(t,[n],`${a} ${e}`,a),c(a,e,t,r);let j={"volume.values":T.values,"volume.validity":T.validity,parameters:C},M=Object.fromEntries(A.map(([e,t])=>[e,t]));p(a,M,j),o(a,M),l(a,Object.fromEntries(U.map(e=>[`output.splats.${e}`,D.splats[e]])),{"output.status.validity":D.status.validity});let P={voxelCount:y,tileCount:ee,tileColumns:O,tileRows:k,weightCount:b*7,batchCount:Math.min(x,y)};return{id:a,props:Object.freeze({...n,dimensions:m,spatialContext:s,volume:T,output:D}),layout:P,inputs:j,outputs:M,estimatedCommandNodeCount:w}}function Y(e,{id:t,layout:n,inputs:r,outputs:i}){a(e,t,{...r,...i});for(let[r,i]of[[`voxel scratch`,n.voxelCount],[`batch terms scratch`,n.batchCount*(n.weightCount+1)],[`packed importance prefix scratch`,2*n.voxelCount]]){let n=i*Float32Array.BYTES_PER_ELEMENT;u(t,`${r} byteLength`,n,0,e.device.limits.maxBufferSize,`device maxBufferSize`),s(e.device,t,r,n,`reduce the fit size`)}}export{H as a,Y as i,J as n,ie as o,K as r,q as t};