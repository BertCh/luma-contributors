import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-sort-DJW-ayr2.js";import{t as n}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as i,O as a,_ as o,f as s,j as c,v as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d,i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as p}from"./analysis-validation-error-CvcPbFHS.js";import{a as m,r as h,u as g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./scaled-quotient-wgsl-UDyhQag6.js";import{i as v,t as y}from"./graph-chunk-groups-Dy8Uitqd.js";import{n as b}from"./sorted-segment-sums-CXGMYNg_.js";import{n as x}from"./sorted-segment-offsets-CEdZBaHs.js";import{n as S}from"./define-run-CmSjKmXo.js";import{t as C}from"./workplace-rows-CUMmyrOz.js";import{C as w,d as T}from"./helpers-Drz5mMx0.js";import{Rh as E}from"./entry-preview-BpX85BBF.js";function D(e){return s(e,44)}function O(e){return s(e,4)}var k=2**112;function A(e={},t=new Float32Array(4)){p(`inequality`,t.length>=4,`target must hold at least 4 float32 elements`);let n=e.epsilon??1;p(`inequality`,Number.isFinite(n)&&n>=0&&n<=32,`epsilon must be in [0, 32]`);let r=Math.fround(n);p(`inequality`,r>=0&&r<=32&&(n===0||r>0),`epsilon must stay in [0, 32] in float32 and remain positive when supplied as positive`);let i=j(`palmaTopShare`,e.palmaTopShare??.1),a=j(`palmaBottomShare`,e.palmaBottomShare??.4);return t.set([r,i,a,0]),t}function j(e,t){let n=typeof t==`number`?Math.fround(t):NaN;return p(`inequality`,n>0&&n<=1&&t<=1,`${e} must be in (0, 1] before and after float32 packing`),n}var M={MEAN:0,GINI:1,THEIL_T:2,THEIL_L:3,ATKINSON:4,HOOVER:5,PALMA:6,TOTAL_WEIGHT:7,TOTAL_INCOME:8,WEIGHTED_X_LOG_X:9},N=`
${_}
${h}

${g}

${m}

// Stable divided differences: keep the epsilon-near-one signal before float32 rounding.
// The short Taylor branches avoid subtracting nearly equal exp/log values.
fn getAtkinsonExpm1OverArgument(argument: f32) -> f32 {
  if (abs(argument) < 0.01) {
    return 1.0 + argument * (0.5 + argument * (1.0 / 6.0 + argument * (1.0 / 24.0 + argument / 120.0)));
  }
  return (exp(argument) - 1.0) / argument;
}
fn getAtkinsonLog1pOverArgument(argument: f32) -> f32 {
  if (abs(argument) < 0.01) {
    return 1.0 + argument * (-0.5 + argument * (1.0 / 3.0 + argument * (-0.25 + argument / 5.0)));
  }
  return log(1.0 + argument) / argument;
}
fn getAtkinsonCenteredTerm(logRatio: f32, power: f32) -> f32 {
  return logRatio * getAtkinsonExpm1OverArgument(power * logRatio);
}
fn shouldNormalizeAtkinsonWeights(population: f32) -> bool {
  // Below this threshold even the largest logarithmic and centered terms have exponent headroom.
  // Above it, reduce fractional population contributions directly.
  return isFiniteBits(population) && population > ${k};
}
// value and mean are positive here. Forming their quotient can underflow even when both
// logarithms are finite; retain the original ratio arithmetic on the ordinary path.
fn getAtkinsonLogRatio(value: f32, mean: f32, ratio: f32) -> f32 {
  if (ratio > 0.0 && isFiniteBits(ratio)) { return log(ratio); }
  return log(value) - log(mean);
}
fn getAtkinsonFromCenteredMean(positiveCenteredMean: f32, power: f32, zeroFraction: f32) -> f32 {
  // Positive rows contribute (r^power - 1)/power; each zero contributes -1/power.
  // Keep the zero population fraction separate until after the positive reduction.
  let centeredMean = positiveCenteredMean - zeroFraction / power;
  let logarithm = centeredMean * getAtkinsonLog1pOverArgument(power * positiveCenteredMean - zeroFraction);
  if (logarithm < -80.0) { return 1.0; }
  return -logarithm * getAtkinsonExpm1OverArgument(logarithm);
}

fn interpolateLorenz(cut: f32, previousP: f32, nextP: f32, previousL: f32, nextL: f32) -> f32 {
  if (cut >= nextP) {
    return nextL;
  }
  return previousL + getScaledQuotient(cut - previousP, nextP - previousP, 1.0, 0) * (nextL - previousL);
}
`;function P(e){return`let value = values[valuesOffset + index];
  let zone = zoneIds[zoneIdsOffset + index];
  var isValid = isFiniteBits(value) && value >= 0.0 && zone < ZONE_COUNT;
  ${e.hasMask?`isValid = isValid && rowMask[rowMaskOffset + index] != 0u;`:``}
  ${e.hasWeights?`let weight = weights[weightsOffset + index];
  isValid = isValid && isFiniteBits(weight) && weight > 0.0;`:``}
  // Valid keys are below 0xff800000, so invalid rows sort after every valid row; -0 sorts as +0.
  valueKeys[valueKeysOffset + index] = select(0xffffffffu, getOrderedKey(select(value, 0.0, value == 0.0)), isValid);
  rowIndices[rowIndicesOffset + index] = index;`}var F=`let row = sortedRows[sortedRowsOffset + index];
  let isValid = sortedValueKeys[sortedValueKeysOffset + index] != 0xffffffffu;
  zoneKeys[zoneKeysOffset + index] = select(ZONE_COUNT, zoneIds[zoneIdsOffset + row], isValid);`;function I(e,t){return`let zone = index;
  var searchLow = 0u;
  var searchHigh = ROW_COUNT;
  while (searchLow < searchHigh) {
    let middle = (searchLow + searchHigh) / 2u;
    if (sortedZones[sortedZonesOffset + middle] < zone) {
      searchLow = middle + 1u;
    } else {
      searchHigh = middle;
    }
  }
  let rangeStart = searchLow;
  searchHigh = ROW_COUNT;
  while (searchLow < searchHigh) {
    let middle = (searchLow + searchHigh) / 2u;
    if (sortedZones[sortedZonesOffset + middle] <= zone) {
      searchLow = middle + 1u;
    } else {
      searchHigh = middle;
    }
  }
  let rangeEnd = searchLow;
  let count = rangeEnd - rangeStart;
  counts[countsOffset + zone] = count;
  let nan = getNaN();
  let base = statsOffset + zone * STATS_STRIDE;
  let knotBase = lorenzOffset + zone * KNOT_COUNT;
  for (var slot = 0u; slot < STATS_STRIDE; slot++) {
    stats[base + slot] = nan;
  }
  for (var knot = 0u; knot < KNOT_COUNT; knot++) {
    lorenz[knotBase + knot] = nan;
  }
  stats[base + 7u] = 0.0;
  stats[base + 8u] = 0.0;
  stats[base + 9u] = 0.0;
  if (count == 0u) {
    return;
  }

  // Pass 1: totals in sorted order.
  var totalWeight = 0.0;
  var totalIncome = 0.0;
  var weightedXLogX = 0.0;
  var hasZero = false;
  var zeroWeight = 0.0;
  for (var position = rangeStart; position < rangeEnd; position++) {
    let row = sortedRows[sortedRowsOffset + position];
    let x = values[valuesOffset + row];
    let w = ${e};
    totalWeight = totalWeight + w;
    totalIncome = totalIncome + w * x;
    if (x > 0.0) {
      weightedXLogX = weightedXLogX + w * x * log(x);
    } else {
      hasZero = true;
      zeroWeight = zeroWeight + w;
    }
  }
  let mean = getScaledQuotient(totalIncome, totalWeight, 1.0, 0);
  stats[base] = mean;
  stats[base + 7u] = totalWeight;
  stats[base + 8u] = totalIncome;
  stats[base + 9u] = weightedXLogX;
  if (!(totalIncome > 0.0)) {
    return;
  }

  // Pass 2: Lorenz walk and the mean-relative sums, in the same order.
  let epsilon = params[paramsOffset];
  let palmaBottom = params[paramsOffset + 2u];
  let power = 1.0 - epsilon;
  let usePower = epsilon != 1.0;
  let useCenteredPower = usePower && abs(power) <= 0.01 && (power > 0.0 || !hasZero);
  let normalizeWeights = shouldNormalizeAtkinsonWeights(totalWeight);
  let normalizeLogWeights = !usePower && normalizeWeights;
  let palmaBottomTarget = palmaBottom;
  var cumulativeWeight = 0.0;
  var cumulativeIncome = 0.0;
  var previousP = 0.0;
  var previousL = 0.0;
  var trapezoidArea = 0.0;
  var sumTheilT = 0.0;
  var sumLog = 0.0;
  var sumPower = 0.0;
  var sumAbsolute = 0.0;
  var nextKnot = 1u;
  var bottomL = nan;
  var isBottomDone = false;
  lorenz[knotBase] = 0.0;
  for (var position = rangeStart; position < rangeEnd; position++) {
    let row = sortedRows[sortedRowsOffset + position];
    let x = values[valuesOffset + row];
    let w = ${e};
    cumulativeWeight = cumulativeWeight + w;
    cumulativeIncome = cumulativeIncome + w * x;
    let nextP = getScaledQuotient(cumulativeWeight, totalWeight, 1.0, 0);
    let nextL = getScaledQuotient(cumulativeIncome, totalIncome, 1.0, 0);
    trapezoidArea = trapezoidArea + (nextP - previousP) * (previousL + nextL);
    sumAbsolute = sumAbsolute + w * abs(x - mean);
    if (x > 0.0) {
      let ratio = getScaledQuotient(x, mean, 1.0, 0);
      let logRatio = log(ratio);
      sumTheilT = sumTheilT + w * (getScaledQuotient(x, mean, 1.0, 0)) * logRatio;
      if (normalizeLogWeights) {
        let weightFraction = getScaledQuotient(w, totalWeight, 1.0, 0);
        sumLog = sumLog + weightFraction * getAtkinsonLogRatio(x, mean, ratio);
      } else {
        sumLog = sumLog + w * logRatio;
      }
      if (usePower) {
        if (useCenteredPower) {
          var atkinsonWeight = w;
          if (normalizeWeights) {
            atkinsonWeight = getScaledQuotient(w, totalWeight, 1.0, 0);
          }
          sumPower = sumPower + atkinsonWeight * getAtkinsonCenteredTerm(getAtkinsonLogRatio(x, mean, ratio), power);
        } else {
          sumPower = sumPower + w * exp(power * logRatio);
        }
      }
    }
    while (nextKnot < KNOT_COUNT && f32(nextKnot) / f32(KNOT_COUNT - 1u) <= nextP) {
      lorenz[knotBase + nextKnot] = interpolateLorenz(f32(nextKnot) / f32(KNOT_COUNT - 1u), previousP, nextP, previousL, nextL);
      nextKnot = nextKnot + 1u;
    }
    if (!isBottomDone && palmaBottomTarget <= nextP) {
      bottomL = interpolateLorenz(palmaBottomTarget, previousP, nextP, previousL, nextL);
      isBottomDone = true;
    }
    previousP = nextP;
    previousL = nextL;
  }
  // Rounding can leave the last cumulative share a hair below a cut of exactly 1.
  while (nextKnot < KNOT_COUNT) {
    lorenz[knotBase + nextKnot] = previousL;
    nextKnot = nextKnot + 1u;
  }
  if (!isBottomDone) {
    bottomL = previousL;
  }

  stats[base + 1u] = 1.0 - trapezoidArea;
  stats[base + 2u] = getScaledQuotient(sumTheilT, totalWeight, 1.0, 0);
  var weightedLogMean = sumLog;
  if (!normalizeLogWeights) {
    weightedLogMean = getScaledQuotient(sumLog, totalWeight, 1.0, 0);
  }
  stats[base + 3u] = select(-weightedLogMean, nan, hasZero);
  var atkinson = nan;
  if (!usePower) {
    if (!hasZero) {
      atkinson = 1.0 - exp(weightedLogMean);
    }
  } else if (power > 0.0 || !hasZero) {
    if (useCenteredPower) {
      var centeredMean = sumPower;
      if (!normalizeWeights) {
        centeredMean = getScaledQuotient(sumPower, totalWeight, 1.0, 0);
      }
      atkinson = getAtkinsonFromCenteredMean(centeredMean, power, getScaledQuotient(zeroWeight, totalWeight, 1.0, 0));
    } else {
      let powerMean = getScaledQuotient(sumPower, totalWeight, 1.0, 0);
      atkinson = 1.0 - pow(powerMean, 1.0 / power);
    }
  }
  stats[base + 4u] = select(nan, atkinson, isFiniteBits(atkinson));
  stats[base + 5u] = getScaledQuotient(sumAbsolute, totalIncome, 2.0, 0);
  ${t?`
  if (bottomL > 0.0) {
    let palmaTop = params[paramsOffset + 1u];
    var upperIncomeShare = palmaTop;
    if (palmaTop > 0.0 && palmaTop < 1.0) {
      var upperPopulation = 0.0;
      var upperIncome = 0.0;
      var previousPopulationShare = 0.0;
      var previousIncomeShare = 0.0;
      // The reference route's constructor bounds this walk to the same row cap as the forward walk.
      for (var position = rangeEnd; position > rangeStart; position--) {
        let row = sortedRows[sortedRowsOffset + position - 1u];
        let weight = ${e};
        upperPopulation += weight;
        upperIncome += weight * values[valuesOffset + row];
        let nextPopulationShare = getScaledQuotient(upperPopulation, totalWeight, 1.0, 0);
        let nextIncomeShare = getScaledQuotient(upperIncome, totalIncome, 1.0, 0);
        upperIncomeShare = interpolateLorenz(palmaTop, previousPopulationShare, nextPopulationShare, previousIncomeShare, nextIncomeShare);
        if (nextPopulationShare >= palmaTop) { break; }
        previousPopulationShare = nextPopulationShare;
        previousIncomeShare = nextIncomeShare;
      }
    } else if (palmaTop <= 0.0 || palmaTop >= 1.0) {
      upperIncomeShare = clamp(palmaTop, 0.0, 1.0);
    }
    stats[base + 6u] = getScaledQuotient(upperIncomeShare, bottomL, 1.0, 0);
  }`:``}`}var L=`
var<workgroup> laneFirst: array<f32, 256>;
var<workgroup> laneSecond: array<f32, 256>;
var<workgroup> laneThird: array<f32, 256>;
var<workgroup> laneIncluded: array<u32, 256>;`,R=`let lane = localInvocationIndex;
  var laneWeight = 0.0;
  var laneIncome = 0.0;
  var laneXLogX = 0.0;
  var laneCount = 0u;
  for (var zone = lane; zone < ZONE_COUNT; zone += 256u) {
    let zoneCount = counts[countsOffset + zone];
    if (zoneCount == 0u) {
      continue;
    }
    let base = statsOffset + zone * STATS_STRIDE;
    laneWeight = laneWeight + stats[base + 7u];
    laneIncome = laneIncome + stats[base + 8u];
    laneXLogX = laneXLogX + stats[base + 9u];
    laneCount = laneCount + zoneCount;
  }
  laneFirst[lane] = laneWeight;
  laneSecond[lane] = laneIncome;
  laneThird[lane] = laneXLogX;
  laneIncluded[lane] = laneCount;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      laneFirst[lane] = laneFirst[lane] + laneFirst[lane + stride];
      laneSecond[lane] = laneSecond[lane] + laneSecond[lane + stride];
      laneThird[lane] = laneThird[lane] + laneThird[lane + stride];
      laneIncluded[lane] = laneIncluded[lane] + laneIncluded[lane + stride];
    }
    workgroupBarrier();
  }
  // Every lane reads the totals, then all lanes pass a barrier before the arrays are reused.
  let totalWeight = laneFirst[0];
  let totalIncome = laneSecond[0];
  let weightedXLogX = laneThird[0];
  let includedCount = laneIncluded[0];
  workgroupBarrier();
  // Lanes contribute nothing to pass B when the pooled income is not positive.
  let hasIncome = totalIncome > 0.0;
  var laneBetween = 0.0;
  var laneWithin = 0.0;
  for (var zone = lane; zone < ZONE_COUNT; zone += 256u) {
    if (!hasIncome || counts[countsOffset + zone] == 0u) {
      continue;
    }
    let base = statsOffset + zone * STATS_STRIDE;
    let zoneIncome = stats[base + 8u];
    if (!(zoneIncome > 0.0)) {
      continue;
    }
    let incomeShare = getScaledQuotient(zoneIncome, totalIncome, 1.0, 0);
    let populationShare = getScaledQuotient(stats[base + 7u], totalWeight, 1.0, 0);
    laneBetween = laneBetween + incomeShare * log(getScaledQuotient(incomeShare, populationShare, 1.0, 0));
    laneWithin = laneWithin + incomeShare * stats[base + 2u];
  }
  laneFirst[lane] = laneBetween;
  laneSecond[lane] = laneWithin;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      laneFirst[lane] = laneFirst[lane] + laneFirst[lane + stride];
      laneSecond[lane] = laneSecond[lane] + laneSecond[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let nan = getNaN();
    summary[summaryOffset + 4u] = f32(includedCount);
    summary[summaryOffset + 5u] = select(nan, getScaledQuotient(totalIncome, totalWeight, 1.0, 0), includedCount != 0u);
    summary[summaryOffset + 6u] = totalWeight;
    summary[summaryOffset + 7u] = totalIncome;
    if (!hasIncome) {
      summary[summaryOffset] = nan;
      summary[summaryOffset + 1u] = nan;
      summary[summaryOffset + 2u] = nan;
    } else {
      // The direct x*log(x) moment can overflow while normalized Theil terms remain finite.
      var pooledTheil = laneFirst[0] + laneSecond[0];
      if (isFiniteBits(weightedXLogX)) {
        pooledTheil = getScaledQuotient(weightedXLogX, totalIncome, 1.0, 0) - log(getScaledQuotient(totalIncome, totalWeight, 1.0, 0));
      }
      summary[summaryOffset] = pooledTheil;
      summary[summaryOffset + 1u] = laneFirst[0];
      summary[summaryOffset + 2u] = laneSecond[0];
    }
  }`,z=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),B=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`});function V(t,n){let{id:r,sortedZones:i,sortedRows:a,values:o,weights:s,zoneCount:c,reverse:l=!1}=n,u=a.length,d=`getChunkParameter(36u)`,f=[],p=(n,i)=>e(t,`${r}-${n}`,`float32`,i),m=(n,i)=>e(t,`${r}-${n}`,`uint32`,i),h=p(`weights`,u),g=p(`incomes`,u),_=Math.ceil(u/256),v={keys:i,length:u,weights:h,incomes:g,tailKeys:m(`tail-keys-0`,_),tailPairs:p(`tail-pairs-0`,_*2)},b=[v];f.push(y(t,{id:`${r}-rows`,operation:`GPUInequality`,variant:`lorenz-prefix-rows`,invocationCount:_,parameterValues:[u,c],bindings:[z(`zoneKeys`,i,`u32`),z(`sortedRows`,a,`u32`),z(`values`,o,`f32`),...s?[z(`weights`,s,`f32`)]:[],B(`prefixWeights`,h,`f32`),B(`prefixIncomes`,g,`f32`),B(`tailKeys`,v.tailKeys,`u32`),B(`tailPairs`,v.tailPairs,`f32`)],body:`let firstRow = index * 256u;
  let endRow = min(firstRow + 256u, getChunkParameter(36u));
  var previousZone = 0xffffffffu;
  var population = 0.0;
  var income = 0.0;
  for (var position = firstRow; position < endRow; position++) {
    let sourcePosition = ${l?`${d} - 1u - position`:`position`};
    let zone = zoneKeys[zoneKeysOffset + sourcePosition];
    if (zone != previousZone) { population = 0.0; income = 0.0; }
    if (zone < getChunkParameter(37u)) {
      let row = sortedRows[sortedRowsOffset + sourcePosition];
      let weight = ${s?`weights[weightsOffset + row]`:`1.0`};
      population += weight;
      income += weight * values[valuesOffset + row];
    }
    prefixWeights[prefixWeightsOffset + position] = population;
    prefixIncomes[prefixIncomesOffset + position] = income;
    previousZone = zone;
  }
  tailKeys[tailKeysOffset + index] = previousZone;
  tailPairs[tailPairsOffset + 2u * index] = population;
  tailPairs[tailPairsOffset + 2u * index + 1u] = income;`}));let x=v.tailKeys,S=v.tailPairs;do{let e=b.length,n=x.length,i=Math.ceil(n/256),a={keys:x,length:n,pairs:p(`prefix-pairs-${e}`,n*2),tailKeys:m(`tail-keys-${e}`,i),tailPairs:p(`tail-pairs-${e}`,i*2)};f.push(y(t,{id:`${r}-summaries-${e}`,operation:`GPUInequality`,variant:`lorenz-prefix-summaries`,invocationCount:i,parameterValues:[n],bindings:[z(`zoneKeys`,x,`u32`),z(`inputPairs`,S,`f32`),B(`prefixPairs`,a.pairs,`f32`),B(`tailKeys`,a.tailKeys,`u32`),B(`tailPairs`,a.tailPairs,`f32`)],body:`let firstRow = index * 256u;
  let endRow = min(firstRow + 256u, getChunkParameter(36u));
  var previousZone = 0xffffffffu;
  var population = 0.0;
  var income = 0.0;
  for (var position = firstRow; position < endRow; position++) {
    let zone = zoneKeys[zoneKeysOffset + position];
    if (zone != previousZone) { population = 0.0; income = 0.0; }
    population += inputPairs[inputPairsOffset + 2u * position];
    income += inputPairs[inputPairsOffset + 2u * position + 1u];
    prefixPairs[prefixPairsOffset + 2u * position] = population;
    prefixPairs[prefixPairsOffset + 2u * position + 1u] = income;
    previousZone = zone;
  }
  tailKeys[tailKeysOffset + index] = previousZone;
  tailPairs[tailPairsOffset + 2u * index] = population;
  tailPairs[tailPairsOffset + 2u * index + 1u] = income;`})),b.push(a),x=a.tailKeys,S=a.tailPairs}while(x.length>1);for(let e=b.length-1;e>=0;e--){let n=b[e],i=b[e+1],a=i?.keys??n.tailKeys,o=i?.pairs??n.tailPairs;f.push(y(t,{id:`${r}-carry-${e}`,operation:`GPUInequality`,variant:n.pairs?`lorenz-summary-carry`:`lorenz-row-carry`,invocationCount:n.length,parameterValues:l&&!n.pairs?[u]:void 0,bindings:[z(`zoneKeys`,n.keys,`u32`),z(`parentKeys`,a,`u32`),z(`parentPairs`,o,`f32`),...n.pairs?[B(`prefixPairs`,n.pairs,`f32`)]:[B(`prefixWeights`,n.weights,`f32`),B(`prefixIncomes`,n.incomes,`f32`)]],body:`let block = index / 256u;
  let keyPosition = ${l&&!n.pairs?`${d} - 1u - index`:`index`};
  if (block > 0u && zoneKeys[zoneKeysOffset + keyPosition] == parentKeys[parentKeysOffset + block - 1u]) {
    let population = parentPairs[parentPairsOffset + 2u * (block - 1u)];
    let income = parentPairs[parentPairsOffset + 2u * (block - 1u) + 1u];
    ${n.pairs?`prefixPairs[prefixPairsOffset + 2u * index] += population;
    prefixPairs[prefixPairsOffset + 2u * index + 1u] += income;`:`prefixWeights[prefixWeightsOffset + index] += population;
    prefixIncomes[prefixIncomesOffset + index] += income;`}
  }`}))}return{weights:h,incomes:g,nodes:f}}var H=6,U=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),W=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`});function G(t,n){let{id:r,sortedZones:i,sortedRows:a,values:o,weights:s,zoneCount:c,parameters:l,stats:u,counts:d,lorenz:f,knotCount:p,withPalma:m}=n,h=V(t,{id:`${r}-lorenz-prefix`,sortedZones:i,sortedRows:a,values:o,weights:s,zoneCount:c}),g=m?V(t,{id:`${r}-lorenz-suffix`,sortedZones:i,sortedRows:a,values:o,weights:s,zoneCount:c,reverse:!0}):void 0,_=e(t,`${r}-zone-offsets`,`uint32`,c+1),v=e(t,`${r}-row-terms`,`float32`,o.length),S=e(t,`${r}-term-totals`,`float32`,c),C=`const STATS_STRIDE: u32 = 10u;\n${N}`,w=[...h.nodes,...g?.nodes??[],...x(t,{id:r,operation:`GPUInequality`,groupCount:c,sortedGroupKeys:i,segmentOffsets:_})];w.push(y(t,{id:`${r}-zone-stats`,operation:`GPUInequality`,variant:`zone-totals`,invocationCount:c,bindings:[U(`zoneOffsets`,_,`u32`),U(`sortedRows`,a,`u32`),U(`values`,o,`f32`),U(`prefixWeights`,h.weights,`f32`),U(`prefixIncomes`,h.incomes,`f32`),W(`stats`,u,`f32`),W(`counts`,d,`u32`)],declarations:C,body:`let begin = zoneOffsets[zoneOffsetsOffset + index];
  let end = zoneOffsets[zoneOffsetsOffset + index + 1u];
  let base = statsOffset + index * STATS_STRIDE;
  let nan = getNaN();
  for (var slot = 0u; slot < STATS_STRIDE; slot++) { stats[base + slot] = nan; }
  counts[countsOffset + index] = end - begin;
  stats[base + 7u] = 0.0; stats[base + 8u] = 0.0; stats[base + 9u] = 0.0;
  if (begin == end) { return; }
  let population = prefixWeights[prefixWeightsOffset + end - 1u];
  let income = prefixIncomes[prefixIncomesOffset + end - 1u];
  stats[base] = getScaledQuotient(income, population, 1.0, 0);
  stats[base + 7u] = population; stats[base + 8u] = income;
  let hasZero = values[valuesOffset + sortedRows[sortedRowsOffset + begin]] == 0.0;
  stats[base + 3u] = select(0.0, nan, hasZero);
  if (income > 0.0) {
    var low = begin; var high = end;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (values[valuesOffset + sortedRows[sortedRowsOffset + middle]] == 0.0) { low = middle + 1u; }
      else { high = middle; }
    }
    // Atkinson's slot temporarily holds zero-income weight until term 4 publishes the index.
    var zeroWeight = 0.0;
    if (low > begin) { zeroWeight = prefixWeights[prefixWeightsOffset + low - 1u]; }
    stats[base + 4u] = zeroWeight;
  }`}));for(let e=0;e<H;e++)e!==1&&(w.push(y(t,{id:`${r}-terms-${e}`,operation:`GPUInequality`,variant:`inequality-row-term`,invocationCount:o.length,parameterValues:[e,c],bindings:[U(`sortedRows`,a,`u32`),U(`zoneKeys`,i,`u32`),U(`values`,o,`f32`),...s?[U(`weights`,s,`f32`)]:[],U(`stats`,u,`f32`),U(`params`,l,`f32`),W(`terms`,v,`f32`)],declarations:C,body:`let zone = zoneKeys[zoneKeysOffset + index];
  terms[termsOffset + index] = 0.0;
  if (zone >= getChunkParameter(37u)) { return; }
  let row = sortedRows[sortedRowsOffset + index];
  let value = values[valuesOffset + row];
  let weight = ${s?`weights[weightsOffset + row]`:`1.0`};
  let base = statsOffset + zone * STATS_STRIDE;
  let population = stats[base + 7u]; let income = stats[base + 8u];
  let term = getChunkParameter(36u);
  var contribution = 0.0;
  if (term == 0u) {
    if (value > 0.0) { contribution = weight * value * log(value); }
  } else if (income > 0.0) {
    let ratio = getScaledQuotient(value, stats[base], 1.0, 0);
    if (term == 5u) { contribution = weight * abs(value - stats[base]);
    } else if (value > 0.0) {
      let logRatio = log(ratio);
      if (term == 2u) { contribution = weight * ratio * logRatio; }
      if (term == 3u) {
        if (params[paramsOffset] == 1.0 && shouldNormalizeAtkinsonWeights(population)) {
          let weightFraction = getScaledQuotient(weight, population, 1.0, 0);
          contribution = weightFraction * getAtkinsonLogRatio(value, stats[base], ratio);
        } else {
          contribution = weight * logRatio;
        }
      }
      if (term == 4u) {
        let power = 1.0 - params[paramsOffset];
        if (power != 0.0 && abs(power) <= 0.01 && (power > 0.0 || stats[base + 4u] == 0.0)) {
          var atkinsonWeight = weight;
          if (shouldNormalizeAtkinsonWeights(population)) {
            atkinsonWeight = getScaledQuotient(weight, population, 1.0, 0);
          }
          contribution = atkinsonWeight * getAtkinsonCenteredTerm(getAtkinsonLogRatio(value, stats[base], ratio), power);
        } else { contribution = weight * exp(power * logRatio); }
      }
    }
  }
  terms[termsOffset + index] = contribution;`})),w.push(b(t,{id:`${r}-term-sum-${e}`,operation:`GPUInequality`,input:v,segmentOffsets:_,segmentCount:c,output:S})),w.push(y(t,{id:`${r}-term-finish-${e}`,operation:`GPUInequality`,variant:`inequality-term-finish`,invocationCount:c,parameterValues:[e],bindings:[U(`totals`,S,`f32`),U(`counts`,d,`u32`),U(`params`,l,`f32`),W(`stats`,u,`f32`)],declarations:C,body:`if (counts[countsOffset + index] == 0u) { return; }
  let base = statsOffset + index * STATS_STRIDE;
  let term = getChunkParameter(36u);
  let total = totals[totalsOffset + index];
  if (term == 0u) { stats[base + 9u] = total; return; }
  let population = stats[base + 7u]; let income = stats[base + 8u];
  if (!(income > 0.0)) { return; }
  if (term == 2u) { stats[base + 2u] = getScaledQuotient(total, population, 1.0, 0); }
  if (term == 3u && isFiniteBits(stats[base + 3u])) {
    var weightedLogMean = total;
    if (!(params[paramsOffset] == 1.0 && shouldNormalizeAtkinsonWeights(population))) {
      weightedLogMean = getScaledQuotient(total, population, 1.0, 0);
    }
    stats[base + 3u] = -weightedLogMean;
  }
  if (term == 4u) {
    let power = 1.0 - params[paramsOffset]; var atkinson = getNaN();
    // Positive-weight zeros at a positive mean have the continuous boundary value 1.
    if (power <= 0.0 && stats[base + 4u] > 0.0) { atkinson = 1.0; }
    else if (power == 0.0) { atkinson = 1.0 - exp(-stats[base + 3u]); }
    else if (abs(power) <= 0.01 && (power > 0.0 || stats[base + 4u] == 0.0)) {
      var centeredMean = total;
      if (!shouldNormalizeAtkinsonWeights(population)) {
        centeredMean = getScaledQuotient(total, population, 1.0, 0);
      }
      atkinson = getAtkinsonFromCenteredMean(centeredMean, power,
        getScaledQuotient(stats[base + 4u], population, 1.0, 0));
    }
    else if (power > 0.0 || isFiniteBits(stats[base + 3u])) { atkinson = 1.0 - pow(getScaledQuotient(total, population, 1.0, 0), 1.0 / power); }
    stats[base + 4u] = select(getNaN(), atkinson, isFiniteBits(atkinson));
  }
  if (term == 5u) { stats[base + 5u] = getScaledQuotient(total, income, 2.0, 0); }`})));return w.push(y(t,{id:`${r}-lorenz-cuts`,operation:`GPUInequality`,variant:`lorenz-cuts`,invocationCount:c*p,parameterValues:[p,a.length],bindings:[U(`zoneOffsets`,_,`u32`),U(`prefixWeights`,h.weights,`f32`),U(`prefixIncomes`,h.incomes,`f32`),...g?[U(`suffixWeights`,g.weights,`f32`),U(`suffixIncomes`,g.incomes,`f32`)]:[],U(`params`,l,`f32`),W(`stats`,u,`f32`),W(`lorenz`,f,`f32`)],declarations:`${C}
fn readLorenzCut(zone: u32, cut: f32) -> f32 {
  let begin = zoneOffsets[zoneOffsetsOffset + zone]; let end = zoneOffsets[zoneOffsetsOffset + zone + 1u];
  let population = stats[statsOffset + zone * STATS_STRIDE + 7u]; let income = stats[statsOffset + zone * STATS_STRIDE + 8u];
  if (begin == end || !(income > 0.0)) { return getNaN(); }
  if (cut <= 0.0) { return 0.0; } if (cut >= 1.0) { return 1.0; }
  let threshold = cut * population; var low = begin; var high = end;
  while (low < high) { let middle = low + (high - low) / 2u;
    if (prefixWeights[prefixWeightsOffset + middle] < threshold) { low = middle + 1u; } else { high = middle; }
  }
  let position = min(low, end - 1u); var previousPopulation = 0.0; var previousIncome = 0.0;
  if (position > begin) { previousPopulation = prefixWeights[prefixWeightsOffset + position - 1u]; previousIncome = prefixIncomes[prefixIncomesOffset + position - 1u]; }
  let nextPopulation = prefixWeights[prefixWeightsOffset + position]; let nextIncome = prefixIncomes[prefixIncomesOffset + position];
  let fraction = select(1.0, clamp(getScaledQuotient(threshold - previousPopulation, nextPopulation - previousPopulation, 1.0, 0), 0.0, 1.0), nextPopulation > previousPopulation);
  return getScaledQuotient(previousIncome + fraction * (nextIncome - previousIncome), income, 1.0, 0);
}
${g?`
fn readUpperIncomeShare(zone: u32, cut: f32) -> f32 {
  let rowCount = getChunkParameter(37u);
  let begin = rowCount - zoneOffsets[zoneOffsetsOffset + zone + 1u];
  let end = rowCount - zoneOffsets[zoneOffsetsOffset + zone];
  let population = stats[statsOffset + zone * STATS_STRIDE + 7u];
  let income = stats[statsOffset + zone * STATS_STRIDE + 8u];
  if (begin == end || !(income > 0.0)) { return getNaN(); }
  if (cut <= 0.0) { return 0.0; }
  if (cut >= 1.0) { return 1.0; }
  var low = begin;
  var high = end;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    let populationShare = getScaledQuotient(suffixWeights[suffixWeightsOffset + middle], population, 1.0, 0);
    if (populationShare < cut) { low = middle + 1u; } else { high = middle; }
  }
  let position = min(low, end - 1u);
  var previousPopulationShare = 0.0;
  var previousIncomeShare = 0.0;
  if (position > begin) {
    previousPopulationShare = getScaledQuotient(suffixWeights[suffixWeightsOffset + position - 1u], population, 1.0, 0);
    previousIncomeShare = getScaledQuotient(suffixIncomes[suffixIncomesOffset + position - 1u], income, 1.0, 0);
  }
  let nextPopulationShare = getScaledQuotient(suffixWeights[suffixWeightsOffset + position], population, 1.0, 0);
  let nextIncomeShare = getScaledQuotient(suffixIncomes[suffixIncomesOffset + position], income, 1.0, 0);
  return interpolateLorenz(cut, previousPopulationShare, nextPopulationShare, previousIncomeShare, nextIncomeShare);
}`:``}`,body:`let knotCount = getChunkParameter(36u);
  let zone = index / knotCount; let knot = index % knotCount;
  lorenz[lorenzOffset + index] = readLorenzCut(zone, f32(knot) / f32(knotCount - 1u));
  ${g?`if (knot == 0u) {
    let bottom = readLorenzCut(zone, params[paramsOffset + 2u]);
    if (bottom > 0.0) {
      let top = readUpperIncomeShare(zone, params[paramsOffset + 1u]);
      stats[statsOffset + zone * STATS_STRIDE + 6u] = getScaledQuotient(top, bottom, 1.0, 0);
    }
  }`:``}`})),w}var K=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),q=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`});function J(t,n){let{id:r,sortedRows:i,sortedZones:a,values:o,weights:s,zoneCount:c,output:l,outputStride:u,outputSlot:d}=n,f=i.length,p=e(t,`${r}-reverse-rows`,`uint32`,f),m=e(t,`${r}-reverse-zones`,`uint32`,f),g=e(t,`${r}-offsets`,`uint32`,c+1),_=e(t,`${r}-totals`,`float32`,3*c),v=e(t,`${r}-income-exponents`,`float32`,c),S=e(t,`${r}-terms`,`float32`,f),C=e(t,`${r}-sums`,`float32`,c),w=V(t,{id:`${r}-left`,sortedRows:i,sortedZones:a,values:o,weights:s,zoneCount:c}),T=V(t,{id:`${r}-right`,sortedRows:p,sortedZones:m,values:o,weights:s,zoneCount:c});return[y(t,{id:`${r}-reverse`,operation:`GPUInequality`,variant:`gini-reverse`,invocationCount:f,parameterValues:[f],bindings:[K(`rows`,i,`u32`),K(`zones`,a,`u32`),q(`reverseRows`,p,`u32`),q(`reverseZones`,m,`u32`)],body:`let source = getChunkParameter(36u) - 1u - index;
  reverseRows[reverseRowsOffset + index] = rows[rowsOffset + source];
  reverseZones[reverseZonesOffset + index] = zones[zonesOffset + source];`}),...w.nodes,...T.nodes,...x(t,{id:r,operation:`GPUInequality`,groupCount:c,sortedGroupKeys:a,segmentOffsets:g}),y(t,{id:`${r}-income-row-exponents`,operation:`GPUInequality`,variant:`gini-income-row-exponents`,invocationCount:f,parameterValues:[c],bindings:[K(`rows`,i,`u32`),K(`zones`,a,`u32`),K(`values`,o,`f32`),...s?[K(`weights`,s,`f32`)]:[],q(`terms`,S,`f32`)],body:`terms[termsOffset + index] = -512.0;
  if (zones[zonesOffset + index] >= getChunkParameter(36u)) { return; }
  let row = rows[rowsOffset + index]; let value = values[valuesOffset + row];
  if (!(value > 0.0)) { return; }
  let weight = ${s?`weights[weightsOffset + row]`:`1.0`};
  terms[termsOffset + index] = f32(frexp(value).exp + frexp(weight).exp);`}),b(t,{id:`${r}-income-exponent-maximum`,operation:`GPUInequality`,input:S,segmentOffsets:g,segmentCount:c,output:v,reduction:`max`}),y(t,{id:`${r}-income-terms`,operation:`GPUInequality`,variant:`gini-scaled-income-terms`,invocationCount:f,parameterValues:[c],bindings:[K(`rows`,i,`u32`),K(`zones`,a,`u32`),K(`values`,o,`f32`),...s?[K(`weights`,s,`f32`)]:[],K(`exponents`,v,`f32`),q(`terms`,S,`f32`)],body:`terms[termsOffset + index] = 0.0;
  let zone = zones[zonesOffset + index];
  if (zone >= getChunkParameter(36u)) { return; }
  let row = rows[rowsOffset + index]; let value = values[valuesOffset + row];
  if (!(value > 0.0)) { return; }
  let valueParts = frexp(value);
  let weightParts = frexp(${s?`weights[weightsOffset + row]`:`1.0`});
  terms[termsOffset + index] = ldexp(valueParts.fract * weightParts.fract,
    valueParts.exp + weightParts.exp - i32(exponents[exponentsOffset + zone]));`}),b(t,{id:`${r}-income-sum`,operation:`GPUInequality`,input:S,segmentOffsets:g,segmentCount:c,output:C}),y(t,{id:`${r}-totals`,operation:`GPUInequality`,variant:`gini-gap-totals`,invocationCount:c,bindings:[K(`offsets`,g,`u32`),K(`population`,w.weights,`f32`),K(`income`,C,`f32`),K(`exponents`,v,`f32`),q(`totals`,_,`f32`)],body:`let begin = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u];
  var populationTotal = 0.0; var incomeTotal = 0.0;
  if (end > begin) { populationTotal = population[populationOffset + end - 1u]; incomeTotal = income[incomeOffset + index]; }
  totals[totalsOffset + 3u * index] = populationTotal;
  totals[totalsOffset + 3u * index + 1u] = incomeTotal;
  totals[totalsOffset + 3u * index + 2u] = exponents[exponentsOffset + index];`}),y(t,{id:`${r}-terms`,operation:`GPUInequality`,variant:`gini-gap-terms`,invocationCount:f,parameterValues:[f,c],bindings:[K(`rows`,i,`u32`),K(`zones`,a,`u32`),K(`values`,o,`f32`),K(`left`,w.weights,`f32`),K(`right`,T.weights,`f32`),K(`totals`,_,`f32`),q(`terms`,S,`f32`)],body:`terms[termsOffset + index] = 0.0;
  let rowCount = getChunkParameter(36u);
  let zone = zones[zonesOffset + index];
  if (zone >= getChunkParameter(37u) || index + 1u >= rowCount) { return; }
  if (zones[zonesOffset + index + 1u] != zone) { return; }
  let value = values[valuesOffset + rows[rowsOffset + index]];
  let nextValue = values[valuesOffset + rows[rowsOffset + index + 1u]];
  let nextParts = frexp(nextValue);
  var previousScaled = 0.0;
  if (value > 0.0) {
    let previousParts = frexp(value);
    previousScaled = ldexp(previousParts.fract, previousParts.exp - nextParts.exp);
  }
  // Subtract bounded mantissas before restoring the exponent: even a subnormal raw gap survives.
  let gap = nextParts.fract - previousScaled;
  let income = totals[totalsOffset + 3u * zone + 1u];
  if (!(gap > 0.0) || !(income > 0.0)) { return; }
  let gapParts = frexp(gap);
  let leftParts = frexp(left[leftOffset + index]);
  let rightParts = frexp(right[rightOffset + rowCount - 2u - index]);
  let populationParts = frexp(totals[totalsOffset + 3u * zone]);
  let incomeParts = frexp(income);
  let quotient = frexp((gapParts.fract * leftParts.fract * rightParts.fract) / (populationParts.fract * incomeParts.fract));
  terms[termsOffset + index] = ldexp(quotient.fract, gapParts.exp + nextParts.exp + leftParts.exp + rightParts.exp - populationParts.exp - incomeParts.exp - i32(totals[totalsOffset + 3u * zone + 2u]) + quotient.exp);`}),b(t,{id:`${r}-sum`,operation:`GPUInequality`,input:S,segmentOffsets:g,segmentCount:c,output:C}),y(t,{id:`${r}-publish`,operation:`GPUInequality`,variant:`gini-gap-publish`,invocationCount:c,parameterValues:[u,d],bindings:[K(`sums`,C,`f32`),K(`totals`,_,`f32`),q(`output`,l,`f32`)],declarations:h,body:`let stride = getChunkParameter(36u);
  let slot = getChunkParameter(37u);
  output[outputOffset + index * stride + slot] = select(getNaN(), sums[sumsOffset + index], totals[totalsOffset + 3u * index + 1u] > 0.0);`})]}var Y=[`gini`,`theilT`,`theilL`,`atkinson`,`hoover`,`palma`,`mean`,`counts`,`lorenzKnots`,`globalSummary`],X=new Set(Y);function Z(e,t){for(let n of Object.keys(t))p(e,n!==`weightedGini`,`output.weightedGini is a host result alias; select output.gini for an operation instead`),p(e,X.has(n),`output.${n} must be a supported output port (${Y.join(`, `)}); received ${n}`)}var Q=`GPUInequality`,$=2147483648,ee=2,te=1025,ne=class{id;props;rowCount;lorenzKnotCount;mode;estimatedCommandNodeCount;constructor(e){this.id=e.id??`inequality`,this.props={...e,output:{...e.output}};let t=this.id;this.mode=e.mode??`parallel`,p(t,this.mode===`parallel`||this.mode===`reference`,`mode must be parallel or reference`),this.estimatedCommandNodeCount=2176,l(t,this.estimatedCommandNodeCount);let{output:n,zoneCount:r}=e;if(Z(t,n),o(t,`zoneCount`,r,1,4294967294),this.lorenzKnotCount=e.lorenzKnotCount??11,o(t,`lorenzKnotCount`,this.lorenzKnotCount,ee,te),c(e.values,[`float32`],`${t} values`),c(e.zoneIds,[`uint32`],`${t} zoneIds`),this.rowCount=e.values.length,o(t,`values length`,this.rowCount,1,$),e.zoneIds.length!==this.rowCount)throw Error(`${t} zoneIds length must equal the row count`);if(e.weights&&(c(e.weights,[`float32`],`${t} weights`),e.weights.length!==this.rowCount))throw Error(`${t} weights length must equal the row count`);if(e.mask&&(c(e.mask,[`uint32`],`${t} mask`),e.mask.length!==this.rowCount))throw Error(`${t} mask length must equal the row count`);if(c(e.parameters,[`float32`],`${t} parameters`),e.parameters.length<4)throw Error(`${t} parameters must hold 4 float32 values`);let i=[[`gini`,r,`float32`],[`theilT`,r,`float32`],[`theilL`,r,`float32`],[`atkinson`,r,`float32`],[`hoover`,r,`float32`],[`palma`,r,`float32`],[`mean`,r,`float32`],[`counts`,r,`uint32`],[`lorenzKnots`,r*this.lorenzKnotCount,`float32`],[`globalSummary`,8,`float32`]],a=0;for(let[e,r,o]of i){let i=n[e];if(i&&(a++,c(i,[o],`${t} output.${e}`),i.length<r))throw Error(`${t} output.${e} must hold at least ${r} values`)}if(a===0)throw Error(`${t} needs at least one output`);{let e=n,r=[[n.gini,n.theilT,n.theilL,n.atkinson],[n.hoover,n.palma,n.mean],...this.mode===`reference`?[[n.counts,n.lorenzKnots]]:[],...n.globalSummary?[[n.counts,n.globalSummary]]:[]];f(t,e,{separateDispatches:!0});for(let n of r)f(t,Object.fromEntries(n.map((t,n)=>[Object.entries(e).find(([,e])=>e===t)?.[0]??String(n),t])))}u(t,i.map(([e])=>n[e]),[e.values,e.zoneIds,e.weights,e.mask,e.parameters])}getCommandNodes(s){let{props:c,id:l,rowCount:u,lorenzKnotCount:f}=this,{output:p,zoneCount:m,values:h,zoneIds:g,weights:_,mask:y,parameters:b}=c;o(l,`zoneCount`,m,1,D(s.device)),a(l,`zoneCount x lorenzKnotCount`,m*f,O(s.device)),d(s,l,{values:h,zoneIds:g,weights:_,mask:y,parameters:b,...p});let x=Math.ceil(u/256);for(let[e,t]of[[`row scratch`,u],[`stats scratch`,m*10],[`counts scratch`,m],[`lorenz scratch`,m*f],...p.globalSummary?[[`Gini tile scratch`,Math.max(2,2*x)]]:[]])a(l,`${e} byteLength`,t*4,s.device.limits.maxBufferSize),i(s.device,l,e,t*4,`reduce values length, zoneCount or lorenzKnotCount`);v(s,l,8);for(let e of[u,m,m*f])n(l,e,256,s.device.limits.maxComputeWorkgroupsPerDimension);for(let[e,t]of[[`zone offset scratch`,m+1],[`Lorenz summary scratch`,2*Math.ceil(u/256)]])i(s.device,l,e,t*4,`reduce row count or zoneCount`),a(l,`${e} byteLength`,t*4,s.device.limits.maxBufferSize);let S=(t,n,r)=>e(s,`${l}-${t}`,n,Math.max(r,1)),C=S(`value-keys`,`uint32`,u),w=S(`row-indices`,`uint32`,u),T=S(`sorted-value-keys`,`uint32`,u),E=S(`sorted-rows`,`uint32`,u),k=S(`zone-keys`,`uint32`,u),A=S(`sorted-zone-keys`,`uint32`,u),j=S(`zone-sorted-rows`,`uint32`,u),z=S(`stats`,`float32`,m*10),B=p.counts??S(`counts`,`uint32`,m),V=p.lorenzKnots??S(`lorenz`,`float32`,m*f),H=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),U=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`}),W=`const ROW_COUNT: u32 = ${u}u;
const ZONE_COUNT: u32 = ${m}u;
const KNOT_COUNT: u32 = ${f}u;
const STATS_STRIDE: u32 = 10u;
${N}`,K=_?`weights[weightsOffset + row]`:`1.0`,q=[];q.push(r(s,{id:`${l}-keys`,operation:Q,variant:`keys`,bindings:[H(`values`,h,`f32`),H(`zoneIds`,g,`u32`),...y?[H(`rowMask`,y,`u32`)]:[],..._?[H(`weights`,_,`f32`)]:[],U(`valueKeys`,C,`u32`),U(`rowIndices`,w,`u32`)],invocationCount:u,declarations:W,body:P({hasMask:!!y,hasWeights:!!_})})),q.push(...new t({id:`${l}-value-sort`,keys:C,values:w,outputKeys:T,outputValues:E,keyBits:32}).getCommandNodes(s)),q.push(r(s,{id:`${l}-zone-keys`,operation:Q,variant:`zone-keys`,bindings:[H(`sortedValueKeys`,T,`u32`),H(`sortedRows`,E,`u32`),H(`zoneIds`,g,`u32`),U(`zoneKeys`,k,`u32`)],invocationCount:u,declarations:W,body:F}));let Y=Math.max(1,Math.ceil(Math.log2(m+1)));q.push(...new t({id:`${l}-zone-sort`,keys:k,values:E,outputKeys:A,outputValues:j,algorithm:`radix`,keyBits:Math.min(32,Y)}).getCommandNodes(s)),this.mode===`parallel`?q.push(...G(s,{id:l,sortedZones:A,sortedRows:j,values:h,weights:_,zoneCount:m,parameters:b,stats:z,counts:B,lorenz:V,knotCount:f,withPalma:!!p.palma})):q.push(r(s,{id:`${l}-zone-stats`,operation:Q,variant:`zone-stats`,bindings:[H(`sortedZones`,A,`u32`),H(`sortedRows`,j,`u32`),H(`values`,h,`f32`),..._?[H(`weights`,_,`f32`)]:[],H(`params`,b,`f32`),U(`stats`,z,`f32`),U(`lorenz`,V,`f32`),U(`counts`,B,`u32`)],invocationCount:m,declarations:W,body:I(K,!!p.palma)})),p.gini&&q.push(...J(s,{id:`${l}-zone-gini`,sortedRows:j,sortedZones:A,values:h,weights:_,zoneCount:m,output:z,outputStride:10,outputSlot:M.GINI})),p.atkinson&&q.push(r(s,{id:`${l}-atkinson-zero-boundary`,operation:Q,variant:`atkinson-zero-boundary`,invocationCount:m,bindings:[H(`params`,b,`f32`),H(`zones`,A,`u32`),H(`rows`,j,`u32`),H(`values`,h,`f32`),U(`stats`,z,`f32`)],declarations:W,body:`let base = statsOffset + index * STATS_STRIDE;
  if (!(params[paramsOffset] >= 1.0)) { return; }
  var low = 0u; var high = ROW_COUNT;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (zones[zonesOffset + middle] < index) { low = middle + 1u; } else { high = middle; }
  }
  let begin = low;
  high = ROW_COUNT;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (zones[zonesOffset + middle] <= index) { low = middle + 1u; } else { high = middle; }
  }
  let end = low;
  // Included weights are positive. Positive mean is equivalent to at least one positive income;
  // testing the endpoints avoids relying on a weighted product that may underflow to zero.
  if (end > begin && values[valuesOffset + rows[rowsOffset + begin]] == 0.0 && values[valuesOffset + rows[rowsOffset + end - 1u]] > 0.0) {
    stats[base + 4u] = 1.0;
  }`}));let X=(e,t)=>{let n=t.filter(([,,e])=>e);n.length!==0&&q.push(r(s,{id:`${l}-${e}`,operation:Q,variant:e,bindings:[H(`stats`,z,`f32`),...n.map(([e,,t])=>U(e,t,`f32`))],invocationCount:m,declarations:W,body:n.map(([e,t])=>`${e}[${e}Offset + index] = stats[statsOffset + index * STATS_STRIDE + ${t}u];`).join(`
  `)}))};if(X(`publish-indices`,[[`gini`,M.GINI,p.gini],[`theilT`,M.THEIL_T,p.theilT],[`theilL`,M.THEIL_L,p.theilL],[`atkinson`,M.ATKINSON,p.atkinson]]),X(`publish-moments`,[[`hoover`,M.HOOVER,p.hoover],[`palma`,M.PALMA,p.palma],[`mean`,M.MEAN,p.mean]]),p.globalSummary){q.push(r(s,{id:`${l}-global-sums`,operation:Q,variant:`global-sums`,bindings:[H(`stats`,z,`f32`),U(`counts`,B,`u32`),U(`summary`,p.globalSummary,`f32`)],invocationCount:256,workgroupSize:256,guardIndex:!1,declarations:`${W}${L}`,body:R}));let e=S(`pooled-zones`,`uint32`,u);q.push(r(s,{id:`${l}-pooled-zones`,operation:Q,variant:`pooled-zones`,invocationCount:u,bindings:[H(`keys`,T,`u32`),U(`zones`,e,`u32`)],body:`zones[zonesOffset + index] = select(0u, 1u, keys[keysOffset + index] == 0xffffffffu);`})),q.push(...J(s,{id:`${l}-global-gini`,sortedRows:E,sortedZones:e,values:h,weights:_,zoneCount:1,output:p.globalSummary,outputStride:8,outputSlot:3}))}return q}},re=[[0,1],[0,2],[0,1],[0,1]],ie=[`Gini`,`Theil T`,`Atkinson`,`Hoover`],ae=40;function oe({world:e,random:t}){let n=C(t,e);return{...n,world:e,probe:T(n.tracts,n.keys),focus:{tract:-1}}}function se(e,t,n){let r=t.map(t=>e[t]).sort((e,t)=>e-t),i=r.reduce((e,t)=>e+t,0)||1,a=Math.max(1,Math.ceil(r.length/ae)),o=[n[0],n[1]],s=0;return r.forEach((e,t)=>{s+=e,((t+1)%a===0||t===r.length-1)&&o.push(n[0]+(t+1)/r.length*(n[2]-n[0]),n[1]+s/i*(n[3]-n[1]))}),o}var ce=S({parameters:E,caption:`Concentration of jobs across observed workplace blocks in each Chicago tract.`,createInputs:oe,build(e,t){let{tracts:n}=t,r=e.upload(`jobs`,`float32`,t.jobs),i=e.allocate(`parameters`,`float32`,4),a=e.allocate(`gini`,`float32`,n.count),o=e.allocate(`theil-t`,`float32`,n.count),s=e.allocate(`atkinson`,`float32`,n.count),c=e.allocate(`hoover`,`float32`,n.count);return e.graph.add(new ne({values:r.view,zoneIds:e.upload(`zone-ids`,`uint32`,t.keys).view,zoneCount:n.count,parameters:i.view,output:{gini:a.view,theilT:o.view,atkinson:s.view,hoover:c.view}})),{outputs:{...w(e,n),gini:a,theilT:o,atkinson:s,hoover:c},update:e=>{i.write(A({epsilon:e.epsilon}))}}},rebuildOn:[],interaction:{kind:`probe`,hint:`hover a tract`,rest:({inputs:e})=>{let t=e.tracts.centers.subarray(e.probe.richest*2,e.probe.richest*2+2);return[t[0]/e.world.width,1-t[1]/e.world.height]},resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=t.probe.findTract(e.x,e.y);a>=0&&(t.focus.tract=a);let o=t.focus.tract;if(o<0)return{readout:`hover a tract`};let s=[.03*t.world.width,.04,.03*t.world.width+.24,.28],c=[{shape:`polyline`,points:t.probe.getRing(o),closed:!0},{shape:`box`,minimum:[s[0],s[1]],maximum:[s[2],s[3]]},{shape:`line`,from:[s[0],s[1]],to:[s[2],s[3]],dashed:!0},{shape:`polyline`,points:se(t.jobs,t.probe.members[o],s)}],l=e=>{let t=i(e)?.[o];return t===void 0?`…`:t.toFixed(2)},u=[n.gini,n.theilT,n.atkinson,n.hoover];return{glyphs:c,readout:`tract ${t.tracts.geoids[o].slice(-6)} · ${ie[r.output]} ${l(u[r.output])} · ${t.probe.members[o].length} blocks`}}},draw:({inputs:e,outputs:t,values:n})=>[{layer:`polygons`,positions:t.vertices,indices:t.indices,owners:t.owners,values:[t.gini,t.theilT,t.atkinson,t.hoover][n.output],triangleCount:e.tracts.triangleCount,range:re[n.output]},{layer:`lines`,context:!0,segments:t.outline,count:e.tracts.outlineCount}]});export{ce as default};