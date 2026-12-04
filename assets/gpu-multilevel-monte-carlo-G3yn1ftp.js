import{rt as e}from"./dist-DkmyNt-b.js";import{n as t,r as n}from"./analysis-validation-error-CvcPbFHS.js";import{l as r}from"./wgsl-interface-scan-BrL43Z2M.js";import{t as i}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as a,n as o,r as s}from"./construction-snapshot-DoJVhTks.js";import{a as c,i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as u,D as d,N as f,_ as p,j as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as _,d as v,s as y,u as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./counter-random-stream-kernels-8i3rYjhA.js";import{t as S}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{a as T,d as E,f as D,i as O,l as k,n as A,o as j,r as M,s as N,t as P}from"./multilevel-monte-carlo-parameters-BTQNkadm.js";var F=64,I=w+C,L=`
override CONTROL_VARIATE: u32;

fn readSetting(word: u32) -> f32 {
  return bitcast<f32>(settings[settingsOffset + word]);
}

fn termCost(term: u32) -> f32 {
  if (CONTROL_VARIATE == 1u) {
    return readSetting(${N.costs}u) +
      readSetting(${N.costs+1}u);
  }
  var result = readSetting(${N.costs}u + term);
  if (term > 0u) {
    result += readSetting(${N.costs-1}u + term);
  }
  return result;
}
`,R=`
  let goal = readSetting(${N.targetMSE}u);
  var valid = isFiniteValue(goal) &&
    goal >= ${b(j)} &&
    goal <= ${b(A)} &&
    settings[settingsOffset + ${N.scenarioOffset}u] <= ${O}u;
  if (CONTROL_VARIATE == 1u) {
    valid = valid && isFiniteValue(readSetting(${N.coarseMean}u));
  }
  // This walks the small (at most eight) fidelity hierarchy, once per submission.
  for (var level = 0u; level < LEVEL_COUNT; level++) {
    let cost = readSetting(${N.costs}u + level);
    valid = valid && isFiniteValue(cost) &&
      cost >= ${b(T)} &&
      cost <= ${b(P)};
  }
  activeCounts[activeCountsOffset + index] = select(0u, PILOT_SAMPLE_COUNT, valid);
  if (index == 0u) {
    coefficientValue[coefficientValueOffset] = 0.0;
  }
`,z=S+`
// The two components retain the subtraction's low bits through the parallel mean tree.
// Use the integer-significand rounding error so reassociation cannot erase that component.
fn addMonteCarloMeans(first: vec2<f32>, second: vec2<f32>) -> vec2<f32> {
  let leading = first.x + second.x;
  let remainder = getAdditionRoundingError(first.x, second.x, leading) + (first.y + second.y);
  let normalized = leading + remainder;
  return vec2<f32>(normalized, getAdditionRoundingError(leading, remainder, normalized));
}
`,B=`
const MOMENT_WORD_COUNT: u32 = 8u;

struct MonteCarloMoments {
  count: u32,
  invalidCount: u32,
  mean: vec2<f32>,
  variance: f32,
  controlMean: f32,
  controlVariance: f32,
  covariance: f32,
}

fn emptyMoments() -> MonteCarloMoments {
  return MonteCarloMoments(0u, 0u, vec2<f32>(0.0), 0.0, 0.0, 0.0, 0.0);
}

fn sampleVariance(moment: MonteCarloMoments) -> f32 {
  return moment.variance * (f32(moment.count) / f32(moment.count - 1u));
}

fn hasUsableMoments(moment: MonteCarloMoments, expectedCount: u32) -> bool {
  return expectedCount >= 2u && moment.count == expectedCount &&
    moment.invalidCount == 0u && isFiniteValue(moment.mean.x) &&
    isFiniteValue(moment.mean.y) && isFiniteValue(moment.variance);
}
`;function V(e,t){return`
fn ${t}(row: u32) -> MonteCarloMoments {
  let word = ${e}Offset + row * MOMENT_WORD_COUNT;
  return MonteCarloMoments(
    u32(${e}[word]), u32(${e}[word + 1u]),
    vec2<f32>(${e}[word + 2u], ${e}[word + 3u]),
    ${e}[word + 4u], ${e}[word + 5u],
    ${e}[word + 6u], ${e}[word + 7u]
  );
}
`}var H=`
var<workgroup> monteCarloTree: array<MonteCarloMoments, ${F}>;

// Parallel centered moments, normalized by count to avoid the range of a raw second moment sum.
fn mergeMoments(left: MonteCarloMoments, right: MonteCarloMoments) -> MonteCarloMoments {
  let invalidCount = left.invalidCount + right.invalidCount;
  if (left.count == 0u) {
    var result = right;
    result.invalidCount = invalidCount;
    return result;
  }
  if (right.count == 0u) {
    var result = left;
    result.invalidCount = invalidCount;
    return result;
  }
  let count = left.count + right.count;
  let leftWeight = f32(left.count) / f32(count);
  let rightWeight = f32(right.count) / f32(count);
  let meanDifference = addMonteCarloMeans(right.mean, -left.mean);
  let difference = meanDifference.x + meanDifference.y;
  let controlDifference = right.controlMean - left.controlMean;
  let leftShift = difference * leftWeight;
  let rightShift = difference * rightWeight;
  let leftControlShift = controlDifference * leftWeight;
  let rightControlShift = controlDifference * rightWeight;
  return MonteCarloMoments(
    count,
    invalidCount,
    addMonteCarloMeans(left.mean, meanDifference * rightWeight),
    left.variance * leftWeight + right.variance * rightWeight + leftShift * rightShift,
    left.controlMean + rightControlShift,
    left.controlVariance * leftWeight + right.controlVariance * rightWeight +
      leftControlShift * rightControlShift,
    left.covariance * leftWeight + right.covariance * rightWeight +
      leftShift * rightControlShift
  );
}

fn reduceWorkgroup(lane: u32, value: MonteCarloMoments) {
  monteCarloTree[lane] = value;
  workgroupBarrier();
  // Exactly six fixed strides. Inactive lanes contribute the empty moment and reach every barrier.
  for (var stride = ${F/2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      monteCarloTree[lane] = mergeMoments(monteCarloTree[lane], monteCarloTree[lane + stride]);
    }
    workgroupBarrier();
  }
}

fn writePartial(row: u32, moment: MonteCarloMoments) {
  let word = partialsOffset + row * MOMENT_WORD_COUNT;
  partials[word] = f32(moment.count);
  partials[word + 1u] = f32(moment.invalidCount);
  partials[word + 2u] = moment.mean.x;
  partials[word + 3u] = moment.mean.y;
  partials[word + 4u] = moment.variance;
  partials[word + 5u] = moment.controlMean;
  partials[word + 6u] = moment.controlVariance;
  partials[word + 7u] = moment.covariance;
}
`,U=B+V(`pilotMoments`,`readPilotMoment`),W=B+V(`finalMoments`,`readFinalMoment`),G=z+U+V(`finalMoments`,`readFinalMoment`),K=V(`fitMoments`,`readControlFitMoment`),q=B+K,J=`
  let moments = readControlFitMoment(0u);
  var coefficient = getNaN();
  if (hasUsableMoments(moments, FIT_SAMPLE_COUNT) &&
      isFiniteValue(moments.controlVariance) && isFiniteValue(moments.covariance)) {
    coefficient = 0.0;
    if (moments.controlVariance > 0.0) {
      coefficient = moments.covariance / moments.controlVariance;
    }
  }
  coefficientValue[coefficientValueOffset] = coefficient;
`;function Y(e,t,n){return I+B+z+H+x+`
override TERM: u32;
override PHASE: u32;
override FIRST_PATH: u32;
override CONTROL_VARIATE: u32;
override DESTINATION_ROW: u32;

struct MultilevelMonteCarloKey {
  seed: u32,
  scenario: u32,
  sampleIndex: u32,
}

// A matching (step, draw) denotes the same random source in both members of a pair.
fn multilevelMonteCarloRandomKey(key: MultilevelMonteCarloKey, step: u32, draw: u32) -> CounterRandomKey {
  return CounterRandomKey(key.seed, key.scenario, key.sampleIndex, step, draw);
}

fn readMultilevelMonteCarloModelParameter(parameterIndex: u32) -> f32 {
  ${t>0?`if (parameterIndex < ${t}u) {
    return modelParameters[modelParametersOffset + parameterIndex];
  }`:``}
  return getNaN();
}

${e}

fn evaluatePath(sampleIndex: u32) -> MonteCarloMoments {
  let key = MultilevelMonteCarloKey(
    settings[settingsOffset + ${N.seed}u],
    settings[settingsOffset + ${N.scenarioOffset}u] + TERM * 2u + PHASE,
    sampleIndex
  );
  var value = 0.0;
  var coarse = 0.0;
  if (CONTROL_VARIATE == 1u) {
    value = evaluateMonteCarloModel(1u, key);
    coarse = evaluateMonteCarloModel(0u, key);
  } else {
    // Keep the predecessor calculation at runtime, including when TERM specializes to zero.
    var level = TERM;
    value = evaluateMonteCarloModel(level, key);
    if (level > 0u) {
      coarse = evaluateMonteCarloModel(level - 1u, key);
    }
  }
  if (!isFiniteValue(value) || !isFiniteValue(coarse)) {
    var rejected = emptyMoments();
    rejected.invalidCount = 1u;
    return rejected;
  }
  var mean = vec2<f32>(value, 0.0);
  if (CONTROL_VARIATE == 0u) {
    mean = addMonteCarloMeans(mean, vec2<f32>(-coarse, 0.0));
    coarse = 0.0;
  }${n?` else {
    let coefficient = coefficientValue[coefficientValueOffset];
    // Still evaluate the full pilot when fitting failed, so attempted cost and bad paths are counted.
    if (isFiniteValue(coefficient) && coefficient != 0.0) {
      let coarseMean = bitcast<f32>(settings[settingsOffset + ${N.coarseMean}u]);
      let adjustment = coefficient * (coarse - coarseMean);
      mean = addMonteCarloMeans(mean, vec2<f32>(-adjustment, 0.0));
    }
    coarse = 0.0;
  }`:``}
  if (!isFiniteValue(mean.x) || !isFiniteValue(mean.y)) {
    var rejected = emptyMoments();
    rejected.invalidCount = 1u;
    return rejected;
  }
  return MonteCarloMoments(1u, 0u, mean, 0.0, coarse, 0.0, 0.0);
}
`}function X(e){return`
  let pathCount = min(activeCounts[activeCountsOffset + TERM], INVOCATION_COUNT);
  var moment = emptyMoments();
  if (index < pathCount) {
    moment = evaluatePath(FIRST_PATH + index);
  }
  reduceWorkgroup(localInvocationIndex, moment);
  // The fixed pilot pass publishes an empty row even when settings fail validation.
  let groupCount = (${e?`INVOCATION_COUNT`:`pathCount`} + ${F-1}u) / ${F}u;
  if (localInvocationIndex == 0u && workgroupIndex < groupCount) {
    writePartial(DESTINATION_ROW + workgroupIndex, monteCarloTree[0]);
  }
`}var ee=I+B+z+V(`previousPartials`,`readPartial`)+H+`
override TERM: u32;
override PATH_CAPACITY: u32;
override PATHS_PER_PARTIAL: u32;
override DESTINATION_ROW: u32;
`,te=`
  let pathCount = min(activeCounts[activeCountsOffset + TERM], PATH_CAPACITY);
  let writtenPartials = (pathCount + PATHS_PER_PARTIAL - 1u) / PATHS_PER_PARTIAL;
  var moment = emptyMoments();
  if (index < min(writtenPartials, INVOCATION_COUNT)) {
    moment = readPartial(index);
  }
  reduceWorkgroup(localInvocationIndex, moment);
  let groupCount = (INVOCATION_COUNT + ${F-1}u) / ${F}u;
  if (localInvocationIndex == 0u && workgroupIndex < groupCount) {
    writePartial(DESTINATION_ROW + workgroupIndex, monteCarloTree[0]);
  }
`,ne=`
  let pilotCount = min(pilotCounts[pilotCountsOffset], VALIDATION_SAMPLE_COUNT);
  let coefficient = coefficientValue[coefficientValueOffset];
  var valid = pilotCount > 0u;
  for (var term = 0u; term < TERM_COUNT; term++) {
    let moments = readPilotMoment(term);
    var variance = getNaN();
    if (hasUsableMoments(moments, pilotCount) && isFiniteValue(coefficient)) {
      variance = sampleVariance(moments);
      if (!isFiniteValue(variance)) { variance = getNaN(); }
    }
    valid = valid && isFiniteValue(variance);
    allocation[allocationOffset + 1u + term] = variance;
    productionCounts[productionCountsOffset + term] = 0u;
  }
  allocation[allocationOffset] = coefficient;
  if (!valid) {
    if (CONTROL_VARIATE == 1u) {
      allocation[allocationOffset] = getNaN();
    }
    return;
  }

  // Walk the breakpoints of clamp(scale * sqrt(V / C), 2, cap). Between breakpoints
  // each bounded term contributes a constant and each interior term contributes sqrt(V*C)/scale.
  // There are at most two breakpoints per term. Solve the continuous budget before rounding up.
  let goal = readSetting(${N.targetMSE}u);
  let cap = f32(MAXIMUM_SAMPLE_COUNT);
  var scale = 0.0;
  for (var interval = 0u; interval <= 2u * TERM_COUNT; interval++) {
    var fixedMSE = 0.0;
    var freeWeight = 0.0;
    var nextScale = 0.0;
    for (var term = 0u; term < TERM_COUNT; term++) {
      let variance = allocation[allocationOffset + 1u + term];
      if (variance == 0.0) { continue; }
      let cost = termCost(term);
      let ratio = sqrt(variance) / sqrt(cost);
      let minimumScale = 2.0 / ratio;
      let maximumScale = cap / ratio;
      var breakpoint = 0.0;
      if (scale < minimumScale) {
        fixedMSE += variance * 0.5;
        breakpoint = minimumScale;
      } else if (scale < maximumScale) {
        freeWeight += sqrt(variance) * sqrt(cost);
        breakpoint = maximumScale;
      } else {
        fixedMSE += variance / cap;
      }
      if (breakpoint > 0.0 && (nextScale == 0.0 || breakpoint < nextScale)) {
        nextScale = breakpoint;
      }
    }
    if (nextScale == 0.0 || (freeWeight == 0.0 && fixedMSE <= goal)) { break; }
    if (goal > fixedMSE && freeWeight > 0.0) {
      let candidate = freeWeight / (goal - fixedMSE);
      if (candidate <= nextScale) {
        scale = max(scale, candidate);
        break;
      }
    }
    scale = nextScale;
  }

  for (var term = 0u; term < TERM_COUNT; term++) {
    let variance = allocation[allocationOffset + 1u + term];
    var count = 2u;
    if (variance > 0.0) {
      let ratio = sqrt(variance) / sqrt(termCost(term));
      if (scale >= cap / ratio) {
        count = MAXIMUM_SAMPLE_COUNT;
      } else if (scale > 2.0 / ratio) {
        count = u32(clamp(ceil(scale * ratio), 2.0, cap));
      }
    }
    productionCounts[productionCountsOffset + term] = count;
  }
`,re=`
  let count = productionCounts[productionCountsOffset + index];
  var mean = getNaN();
  var variance = getNaN();
  if (count > 0u) {
    let moments = readFinalMoment(index);
    if (hasUsableMoments(moments, count)) {
      let estimate = sampleVariance(moments);
      if (isFiniteValue(estimate)) {
        mean = moments.mean.x + moments.mean.y;
        variance = estimate;
      }
    }
  }
  meanOutput[meanOutputOffset + index] = mean;
  varianceOutput[varianceOutputOffset + index] = variance;
  pilotVarianceOutput[pilotVarianceOutputOffset + index] = allocation[allocationOffset + 1u + index];
  countOutput[countOutputOffset + index] = count;
`;function ie(e){return`
  let pilotCount = pilotCounts[pilotCountsOffset];
  var valid = pilotCount > 0u;
  var invalidCount = ${e?`readControlFitMoment(0u).invalidCount`:`0u`};
  var totalMean = vec2<f32>(0.0);
  var estimatedMSE = 0.0;
  var estimatedCost = 0.0;
  for (var term = 0u; term < TERM_COUNT; term++) {
    let count = productionCounts[productionCountsOffset + term];
    invalidCount += readPilotMoment(term).invalidCount;
    if (pilotCount > 0u) {
      estimatedCost += f32(pilotCount + count) * termCost(term);
    }
    if (count == 0u) {
      valid = false;
      continue;
    }
    let moment = readFinalMoment(term);
    invalidCount += moment.invalidCount;
    if (hasUsableMoments(moment, count)) {
      let variance = sampleVariance(moment);
      valid = valid && isFiniteValue(variance);
      totalMean = addMonteCarloMeans(totalMean, moment.mean);
      estimatedMSE += variance / f32(count);
    } else {
      valid = false;
    }
  }
  let estimate = totalMean.x + totalMean.y;
  valid = valid && isFiniteValue(estimate) && isFiniteValue(estimatedMSE);
  summary[summaryOffset] = bitcast<u32>(select(getNaN(), estimate, valid));
  summary[summaryOffset + 1u] = bitcast<u32>(select(getNaN(), estimatedMSE, valid));
  summary[summaryOffset + 2u] = bitcast<u32>(select(getNaN(), estimatedCost, pilotCount > 0u));
  summary[summaryOffset + 3u] = bitcast<u32>(allocation[allocationOffset]);
  summary[summaryOffset + 4u] = select(0u, 1u, valid);
  summary[summaryOffset + 5u] = invalidCount;
  summary[summaryOffset + 6u] = select(0u, 1u, valid);
`}var ae=`
  estimateOutput[estimateOutputOffset] = bitcast<f32>(summary[summaryOffset]);
  mseOutput[mseOutputOffset] = bitcast<f32>(summary[summaryOffset + 1u]);
  costOutput[costOutputOffset] = bitcast<f32>(summary[summaryOffset + 2u]);
  coefficientOutput[coefficientOutputOffset] = bitcast<f32>(summary[summaryOffset + 3u]);
  validityOutput[validityOutputOffset] = summary[summaryOffset + 4u];
  invalidCountOutput[invalidCountOutputOffset] = summary[summaryOffset + 5u];
  approximationOutput[approximationOutputOffset] = summary[summaryOffset + 6u];
`;function Z(e,t,n,r){let{levelCount:i,pilotSampleCount:o,maximumSampleCount:s,modelParameters:c,modelWGSL:l,output:d}=n,f=Math.max(o,s),m=e.device.limits;u(e.device,t,`pilotSampleCount / maximumSampleCount moment scratch`,Math.max(r,Math.ceil(f/64))*8*4,`reduce pilotSampleCount or maximumSampleCount`),p(t,`required workgroup size`,64,1,Math.min(m.maxComputeWorkgroupSizeX,m.maxComputeInvocationsPerWorkgroup)),p(t,`required workgroup moment bytes`,2048,1,m.maxComputeWorkgroupStorageSize),p(t,`required storage bindings`,8,1,m.maxStorageBuffersPerShaderStage);let h=[],g=k,b=(n,r)=>{h.push(y(e,{...r,id:`${t}-${n}`,operation:g,variant:n}))},x=v,S=(e,t)=>v(e,t,`read_write`),C=(n,r)=>a(e,`${t}-${n}`,`float32`,r),w=(n,r)=>a(e,`${t}-${n}`,`uint32`,r),T=x(`settings`,n.parameters),D=w(`pilot-counts`,r),O=w(`production-counts`,r),A=C(`pilot-moments`,r*8),j=C(`production-moments`,r*8),M=C(`coefficient-value`,1),N=C(`allocation`,1+r),P=w(`summary`,7),F=Number(n.method===`control-variate`),z=F?E(o):0,B=o-z,V=z>0?C(`control-fit-moments`,8):void 0;b(`prepare-pilot`,{invocationCount:r,bindings:[T,S(`activeCounts`,D),S(`coefficientValue`,M)],declarations:I+L+`
override LEVEL_COUNT: u32;
override PILOT_SAMPLE_COUNT: u32;
`,constants:{LEVEL_COUNT:i,CONTROL_VARIATE:F,PILOT_SAMPLE_COUNT:o},body:R});function H(n,i,a,o){let s=n!==`production`,u=s?D:O,d=F===1&&n!==`control-fit`,f=Y(l,c?.length??0,d),p=X(s);for(let l=0;l<r;l++){let r=`${n}-term-${l}`,m=s?void 0:_(e,{id:`${t}-${r}-dispatch`,operation:g,count:u,countRow:l,maximumItemCount:i,workgroupSize:64});m&&h.push(m.updateNode);let v=Math.ceil(i/64),y=v===1?o:C(`${r}-sample-partials`,v*8);b(`${r}-sample`,{invocationCount:i,guardIndex:!1,workgroupSize:64,condition:m?.condition,extraResources:m?[{buffer:m.condition.buffer,usage:`indirect`}]:[],bindings:[T,x(`activeCounts`,u),S(`partials`,y),...d?[x(`coefficientValue`,M)]:[],...c?[x(`modelParameters`,c)]:[]],declarations:f,constants:{TERM:l,PHASE:Number(!s),FIRST_PATH:a,CONTROL_VARIATE:F,DESTINATION_ROW:v===1?l:0},body:p});let w=64;for(;v>1;){let e=Math.ceil(v/64),t=y;y=e===1?o:C(`${r}-partials-${w}`,e*8),b(`${r}-fold-${w}`,{invocationCount:v,guardIndex:!1,workgroupSize:64,bindings:[x(`activeCounts`,u),x(`previousPartials`,t),S(`partials`,y)],declarations:ee,constants:{TERM:l,PATH_CAPACITY:i,PATHS_PER_PARTIAL:w,DESTINATION_ROW:e===1?l:0},body:te}),v=e,w*=64}}}V&&(H(`control-fit`,z,0,V),b(`fit-control`,{invocationCount:1,bindings:[x(`fitMoments`,V),S(`coefficientValue`,M)],declarations:I+q+`override FIT_SAMPLE_COUNT: u32;`,constants:{FIT_SAMPLE_COUNT:z},body:J})),H(`pilot`,B,z,A);let Z=I+L;return b(`allocate-production`,{invocationCount:1,bindings:[T,x(`pilotCounts`,D),x(`pilotMoments`,A),x(`coefficientValue`,M),S(`allocation`,N),S(`productionCounts`,O)],declarations:Z+U+`override TERM_COUNT: u32;override MAXIMUM_SAMPLE_COUNT: u32; override VALIDATION_SAMPLE_COUNT: u32;`,constants:{TERM_COUNT:r,CONTROL_VARIATE:F,MAXIMUM_SAMPLE_COUNT:s,VALIDATION_SAMPLE_COUNT:B},body:ne}),H(`production`,s,0,j),b(`publish-terms`,{invocationCount:r,bindings:[x(`productionCounts`,O),x(`finalMoments`,j),x(`allocation`,N),S(`meanOutput`,d.mean),S(`varianceOutput`,d.variance),S(`pilotVarianceOutput`,d.pilotVariance),S(`countOutput`,d.sampleCount)],declarations:I+W,body:re}),b(`summarize`,{invocationCount:1,bindings:[T,x(`pilotCounts`,D),x(`productionCounts`,O),x(`pilotMoments`,A),x(`finalMoments`,j),x(`allocation`,N),...V?[x(`fitMoments`,V)]:[],S(`summary`,P)],declarations:Z+G+`override TERM_COUNT: u32;`+(V?K:``),constants:{TERM_COUNT:r,CONTROL_VARIATE:F},body:ie(!!V)}),b(`publish-summary`,{invocationCount:1,bindings:[x(`summary`,P),S(`estimateOutput`,d.estimate),S(`mseOutput`,d.estimatedMSE),S(`costOutput`,d.estimatedCost),S(`coefficientOutput`,d.controlCoefficient),S(`validityOutput`,d.validity),S(`invalidCountOutput`,d.status.invalidCount),S(`approximationOutput`,d.status.approximation)],body:ae}),h}var oe=[`mean`,`variance`,`pilotVariance`,`sampleCount`],se=[`estimate`,`estimatedMSE`,`estimatedCost`,`controlCoefficient`],Q=[`invalidCount`,`approximation`],ce=class{id;estimatedCommandNodeCount;configuration;termCount;constructor(a){let c=o(a,[`id`,`method`,`levelCount`,`pilotSampleCount`,`maximumSampleCount`,`modelWGSL`,`parameters`,`modelParameters`,`output`]),u=c.id??`multilevel-monte-carlo`,d={id:u,contributor:`GPUMultilevelMonteCarlo`};this.id=u;let _=c.method??`multilevel`;t(u,`method`,_,[`multilevel`,`control-variate`]),p(u,`levelCount`,c.levelCount,1,8),_===`control-variate`&&p(u,`levelCount for control-variate`,c.levelCount,2,2),this.termCount=_===`control-variate`?1:c.levelCount,p(u,`pilotSampleCount`,c.pilotSampleCount,2,M),p(u,`maximumSampleCount`,c.maximumSampleCount,2,M),n(u,typeof c.modelWGSL==`string`&&/\bfn\s+evaluateMonteCarloModel\s*\(/.test(r(c.modelWGSL)),`modelWGSL must define evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32`),n(u,!!c.output,`output must provide the named result views`);let v=o(c.output,[`mean`,`variance`,`pilotVariance`,`sampleCount`,`estimate`,`estimatedMSE`,`estimatedCost`,`controlCoefficient`,`validity`,`status`]);n(u,!!v.status,`output.status must provide invalidCount and approximation views`);let y=s(u,v.status,Q),b=Object.freeze({...v,status:y}),x=Object.freeze({...c,method:_,output:b});m(x.parameters,[`uint32`],d,`parameters`),f(u,`parameters`,x.parameters,N.costs+c.levelCount),x.modelParameters!==void 0&&(m(x.modelParameters,[`float32`],d,`modelParameters`),p(u,`modelParameters.length`,x.modelParameters.length));for(let e of oe){let t=`output.${e}`;m(b[e],[e===`sampleCount`?`uint32`:`float32`],d,t),f(u,t,b[e],this.termCount)}for(let e of se)m(b[e],[`float32`],d,`output.${e}`),f(u,`output.${e}`,b[e],1);m(b.validity,[`uint32`],d,`output.validity`),f(u,`output.validity`,b.validity,1);for(let e of Q)m(y[e],[`uint32`],d,`output.status.${e}`),f(u,`output.status.${e}`,y[e],1);let{inputs:S,outputs:C,termOutputs:w,summaryOutputs:T}=$(x);for(let[t,r]of Object.entries({...S,...C}))n(u,!r||!!(r.buffer.usage&e.STORAGE),`${t} buffer usage must include Buffer.STORAGE`);g(u,C,S),l(u,C,{separateDispatches:!0}),l(u,w,{strictAlignedBindings:!0}),l(u,T,{strictAlignedBindings:!0}),i(u,C,S);let O=_===`control-variate`?E(c.pilotSampleCount):0;this.estimatedCommandNodeCount=5+this.termCount*(1+D(c.pilotSampleCount-O)+D(c.maximumSampleCount))+(O>0?D(O)+1:0),h(u,this.estimatedCommandNodeCount),this.configuration=x}getCommandNodes(e){let{id:t,configuration:n,termCount:r}=this,{inputs:i,outputs:a}=$(n),o={...i,...a};return d(t,e,Object.values(o)),c(e,t,o),Z(e,t,n,r)}};function $({parameters:e,modelParameters:t,output:n}){let r={"output.mean":n.mean,"output.variance":n.variance,"output.pilotVariance":n.pilotVariance,"output.sampleCount":n.sampleCount},i={"output.estimate":n.estimate,"output.estimatedMSE":n.estimatedMSE,"output.estimatedCost":n.estimatedCost,"output.controlCoefficient":n.controlCoefficient,"output.validity":n.validity,"output.status.invalidCount":n.status.invalidCount,"output.status.approximation":n.status.approximation};return{inputs:{parameters:e,modelParameters:t},outputs:{...r,...i},termOutputs:r,summaryOutputs:i}}export{ce as t};