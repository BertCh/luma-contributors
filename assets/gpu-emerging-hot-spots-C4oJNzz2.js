import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,v as r}from"./construction-snapshot-DoJVhTks.js";import{u as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as a}from"./statistics-kernel-node-DbH0yRV-.js";import{D as o,_ as s,j as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as d}from"./weights-construction-snapshot-BSTQgOz3.js";import{n as f,r as p,t as m}from"./gpu-multiple-testing-adjustment-Bdt7ypnU.js";import{t as h}from"./spatial-autocorrelation-kernels-Ugacgch5.js";import{o as g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./compensated-sum-wgsl-BN0GHFR_.js";import{a as ee,c as v,i as y,t as te}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{t as ne}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as re}from"./spatial-statistics-collective-node-CzcacNSu.js";import{t as x}from"./spatial-statistics-counts-wgsl-Dz-SZIk5.js";import{t as S}from"./ordinary-least-squares-statistics-CwGRlKQI.js";function ie(e){let{sliceCount:t,usesAdjustment:n,finalSlice:r,hasWeightsLoss:i}=e;return`let cell = index / MANN_KENDALL_LANES;
  let lane = localInvocationIndex;
  let isActiveCell = cell < CELL_COUNT;
  let base = cell * SLICE_COUNT;
  for (var slice = lane; slice < SLICE_COUNT; slice += MANN_KENDALL_LANES) {
    var value = getQuietNaN(index);
    if (isActiveCell) {
      value = giZScores[giZScoresOffset + base + slice];
    }
    sharedSeries[slice] = value;
    tieCandidates[slice] = 0u;
  }
  for (var word = lane; word < ${Math.ceil(t/32)}u; word += MANN_KENDALL_LANES) {
    atomicStore(&equalBeforeBits[word], 0u);
  }
  workgroupBarrier();
  var laneStatistic = 0;
  for (var first = lane; first < SLICE_COUNT; first += MANN_KENDALL_LANES) {
    let firstValue = sharedSeries[first];
    if (isFiniteFloat(firstValue)) {
      var groupSize = 1u;
      for (var second = first + 1u; second < SLICE_COUNT; second++) {
        let secondValue = sharedSeries[second];
        if (isFiniteFloat(secondValue)) {
          laneStatistic += select(select(0, -1, secondValue < firstValue), 1, secondValue > firstValue);
          if (secondValue == firstValue) {
            groupSize++;
            atomicOr(&equalBeforeBits[second / 32u], 1u << (second % 32u));
          }
        }
      }
      if (groupSize > 1u) {
        tieCandidates[first] = groupSize * (groupSize - 1u) * (2u * groupSize + 5u);
      }
    }
  }
  partialStatistics[lane] = laneStatistic;
  workgroupBarrier();
  var laneTieTerm = 0u;
  for (var first = lane; first < SLICE_COUNT; first += MANN_KENDALL_LANES) {
    let hasEqualBefore = (atomicLoad(&equalBeforeBits[first / 32u]) & (1u << (first % 32u))) != 0u;
    if (!hasEqualBefore) {
      laneTieTerm += tieCandidates[first];
    }
  }
  partialTieTerms[lane] = laneTieTerm;
  workgroupBarrier();
  for (var stride = MANN_KENDALL_LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      partialStatistics[lane] += partialStatistics[lane + stride];
      partialTieTerms[lane] += partialTieTerms[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u && isActiveCell) {
  let statistic = partialStatistics[0];
  let tieTerm = partialTieTerms[0];
  ${w({valueExpression:`sharedSeries[slice]`,adjustedExpression:`adjustedPValues[adjustedPValuesOffset + base + slice]`,usesAdjustment:n,collectSeries:!1})}
  ${T({cellName:`cell`,finalSlice:r,hasWeightsLoss:i})}
  }`}function C(e){return e?`fn getSliceState(z: f32, adjustedP: f32, level: f32) -> u32 {
  if (adjustedP <= level) {
    if (z > 0.0) {
      return 1u;
    }
    if (z < 0.0) {
      return 2u;
    }
  }
  return 0u;
}`:`fn getSliceState(z: f32, criticalZ: f32) -> u32 {
  if (z >= criticalZ) {
    return 1u;
  }
  if (z <= -criticalZ) {
    return 2u;
  }
  return 0u;
}`}function w(e){let t=e.usesAdjustment?`getSliceState(value, ${e.adjustedExpression}, significanceLevel)`:`getSliceState(value, criticalZ)`;return`let criticalZ = parameters[parametersOffset + 2u];
  let significanceLevel = parameters[parametersOffset + 6u];
  var valid = 0u;
  var hot = 0u;
  var cold = 0u;
  var trailingHot = 0u;
  var trailingCold = 0u;
  var finalState = 0u;
  var lastValid = 0xffffffffu;
  for (var slice = 0u; slice < SLICE_COUNT; slice++) {
    let value = ${e.valueExpression};
    if (isFiniteFloat(value)) {
      ${e.collectSeries?`series[valid] = value;`:``}
      valid++;
      lastValid = slice;
      let state = ${t};
      if (state == 1u) {
        hot++;
        trailingHot++;
        trailingCold = 0u;
        finalState = 1u;
      } else if (state == 2u) {
        cold++;
        trailingCold++;
        trailingHot = 0u;
        finalState = 2u;
      } else {
        trailingHot = 0u;
        trailingCold = 0u;
        finalState = 0u;
      }
    }
  }`}function T(e){let{cellName:t}=e;return`let trendLevel = parameters[parametersOffset + 3u];
  let fraction = parameters[parametersOffset + 4u];
  let minimumTrendSliceCount = parameters[parametersOffset + 5u];
  let isLegacySporadic = parameters[parametersOffset + 7u] != 0.0;
  var numerator = 0u;
  if (valid >= 2u) {
    numerator = valid * (valid - 1u) * (2u * valid + 5u) - tieTerm;
  }
  var trendZScore = 0.0;
  var trendPValue = 1.0;
  if (numerator > 0u) {
    let deviation = sqrt(f32(numerator) / 18.0${e.applyVarianceCorrection?` * varianceCorrection`:``});
    if (statistic > 0) {
      trendZScore = f32(statistic - 1) / deviation;
    } else if (statistic < 0) {
      trendZScore = f32(statistic + 1) / deviation;
    }
    trendPValue = getTwoSidedPValue(trendZScore);
  }
  // Too few finite slices for a Mann-Kendall decision: no trend z or p, and no trend category.
  let isTrendKnown = f32(valid) >= minimumTrendSliceCount;
  if (!isTrendKnown${e.hasWeightsLoss?` || weightsLoss[weightsLossOffset] != 0u`:``}) {
    trendZScore = getQuietNaN(${t});
    trendPValue = getQuietNaN(${t});
  }
  trendZ[trendZOffset + ${t}] = trendZScore;
  trendP[trendPOffset + ${t}] = trendPValue;
  trendS[trendSOffset + ${t}] = statistic;
  let threshold = fraction * f32(valid);
  let hotPersistent = f32(hot) >= threshold;
  let coldPersistent = f32(cold) >= threshold;
  let trendSignificant = trendPValue <= trendLevel;
  let trendUp = trendSignificant && trendZScore > 0.0;
  let trendDown = trendSignificant && trendZScore < 0.0;
  var result = 0u;
  if (valid > 0u) {
    if (finalState == 1u) {
      if (hot == 1u) {
        result = 1u;
      } else if (trailingHot >= 2u && trailingHot == hot && !hotPersistent) {
        result = 2u;
      } else if (hotPersistent) {
        result = select(17u, select(select(4u, 5u, trendDown), 3u, trendUp), isTrendKnown);
      } else {
        result = select(7u, 6u, cold == 0u);
      }
    } else if (finalState == 2u) {
      if (cold == 1u) {
        result = 9u;
      } else if (trailingCold >= 2u && trailingCold == cold && !coldPersistent) {
        result = 10u;
      } else if (coldPersistent) {
        result = select(17u, select(select(12u, 13u, trendUp), 11u, trendDown), isTrendKnown);
      } else {
        result = select(15u, 14u, hot == 0u);
      }
    } else if (hot > 0u && hotPersistent) {
      result = 8u;
    } else if (cold > 0u && coldPersistent) {
      result = 16u;
    } else if (isLegacySporadic && hot > 0u && cold == 0u) {
      result = 6u;
    } else if (isLegacySporadic && cold > 0u && hot == 0u) {
      result = 14u;
    }
    ${e.finalSlice===`require`?`// A missing final slice makes the pattern undecidable instead of silently shifting it.
    if (lastValid != SLICE_COUNT - 1u) {
      result = 17u;
    }`:``}
  }
  ${e.hasWeightsLoss?`if (weightsLoss[weightsLossOffset] != 0u) { result = 17u; }
  `:``}category[categoryOffset + ${t}] = result;`}function ae(e){let{sliceCount:t,trendCorrection:n}=e,r=n!==`none`;return`let base = index * SLICE_COUNT;
  var series: array<f32, SLICE_COUNT>;
  var hasEqualBefore: array<u32, ${Math.ceil(t/32)}>;
  ${w({valueExpression:`giZScores[giZScoresOffset + base + slice]`,adjustedExpression:`adjustedPValues[adjustedPValuesOffset + base + slice]`,usesAdjustment:e.usesAdjustment,collectSeries:!0})}
  var statistic = 0;
  var tieTerm = 0u;
  for (var first = 0u; first < valid; first++) {
    let firstValue = series[first];
    var groupSize = 1u;
    for (var second = first + 1u; second < valid; second++) {
      let secondValue = series[second];
      statistic += select(select(0, -1, secondValue < firstValue), 1, secondValue > firstValue);
      if (secondValue == firstValue) {
        groupSize++;
        hasEqualBefore[second / 32u] |= 1u << (second % 32u);
      }
    }
    let isFirstMember = (hasEqualBefore[first / 32u] & (1u << (first % 32u))) == 0u;
    if (isFirstMember && groupSize > 1u) {
      tieTerm += groupSize * (groupSize - 1u) * (2u * groupSize + 5u);
    }
  }
  ${r?E(t,n,e.maximumLag,e.criticalZ):``}
  ${T({cellName:`index`,finalSlice:e.finalSlice,applyVarianceCorrection:r,hasWeightsLoss:e.hasWeightsLoss})}`}function E(e,t,n,r){let a=t===`hamed-rao`,o=a?`  var ranks: array<f32, ${e}>;
    for (var first = 0u; first < valid; first++) {
      var lower = 0u;
      var equal = 0u;
      for (var second = 0u; second < valid; second++) {
        if (detrended[second] < detrended[first]) {
          lower++;
        } else if (detrended[second] == detrended[first]) {
          equal++;
        }
      }
      ranks[first] = f32(lower) + 0.5 * f32(equal + 1u);
    }`:``,s=a?`ranks`:`detrended`,c=a?`  let lagFilter = ${i(r)} / sqrt(lengthValue);
      if (abs(correlation) > lagFilter) {
        let gap = lengthValue - f32(lag);
        lagSum += gap * (gap - 1.0) * (gap - 2.0) * correlation;
      }`:`  lagSum += (1.0 - f32(lag) / lengthValue) * correlation;`,l=a?`2.0 / (lengthValue * (lengthValue - 1.0) * (lengthValue - 2.0))`:`2.0`;return`var varianceCorrection = 1.0;
  if (valid >= 3u) {
    let lengthValue = f32(valid);
    let slope = getTheilSenSlope(&series, valid);
    var detrended: array<f32, ${e}>;
    for (var row = 0u; row < valid; row++) {
      detrended[row] = series[row] - slope * f32(row + 1u);
    }
    ${o}
    var seriesMean = 0.0;
    var hasVariation = false;
    for (var row = 0u; row < valid; row++) {
      seriesMean += ${s}[row];
      hasVariation = hasVariation || ${s}[row] != ${s}[0];
    }
    seriesMean /= lengthValue;
    var variance = 0.0;
    for (var row = 0u; row < valid; row++) {
      variance += (${s}[row] - seriesMean) * (${s}[row] - seriesMean);
    }
    // Mean division may round even when every signal value is identical (Metal fast math).
    // Such equal nonzero residuals would invent r_k = (n-k)/n. A constant signal has no
    // autocorrelation correction, independently of that arithmetic rounding.
    if (hasVariation && variance > 0.0) {
      var lagSum = 0.0;
      let lastLag = ${n>0?`min(${n}u, valid - 1u)`:`valid - 1u`};
      for (var lag = 1u; lag <= lastLag; lag++) {
        var covariance = 0.0;
        for (var row = 0u; row + lag < valid; row++) {
          covariance += (${s}[row] - seriesMean) * (${s}[row + lag] - seriesMean);
        }
        let correlation = covariance / variance;
        ${c}
      }
      let factor = 1.0 + ${l} * lagSum;
      if (factor > 0.0) {
        varianceCorrection = factor;
      }
    }
  }`}function oe(e){let t=e*(e-1)/2;return`
fn getTheilSenSlope(series: ptr<function, array<f32, ${e}>>, count: u32) -> f32 {
  let pairCount = count * (count - 1u) / 2u;
  if (pairCount == 0u) {
    return 0.0;
  }
  let heapTarget = pairCount / 2u + 1u;
  var heap: array<f32, ${Math.floor(t/2)+1}>;
  var size = 0u;
  for (var first = 0u; first + 1u < count; first++) {
    for (var second = first + 1u; second < count; second++) {
      let slope = ((*series)[second] - (*series)[first]) / f32(second - first);
      if (size < heapTarget) {
        var child = size;
        heap[child] = slope;
        size++;
        while (child > 0u) {
          let parent = (child - 1u) / 2u;
          if (heap[parent] >= heap[child]) {
            break;
          }
          let swapped = heap[parent];
          heap[parent] = heap[child];
          heap[child] = swapped;
          child = parent;
        }
      } else if (slope < heap[0]) {
        heap[0] = slope;
        var parent = 0u;
        loop {
          let left = 2u * parent + 1u;
          if (left >= size) {
            break;
          }
          var larger = left;
          if (left + 1u < size && heap[left + 1u] > heap[left]) {
            larger = left + 1u;
          }
          if (heap[parent] >= heap[larger]) {
            break;
          }
          let swapped = heap[parent];
          heap[parent] = heap[larger];
          heap[larger] = swapped;
          parent = larger;
        }
      }
    }
  }
  var median = heap[0];
  if (pairCount % 2u == 0u && size >= 2u) {
    var secondLargest = heap[1];
    if (size > 2u) {
      secondLargest = max(secondLargest, heap[2]);
    }
    median = 0.5 * (median + secondLargest);
  }
  return median;
}`}var D={NO_PATTERN:0,NEW_HOT:1,CONSECUTIVE_HOT:2,INTENSIFYING_HOT:3,PERSISTENT_HOT:4,DIMINISHING_HOT:5,SPORADIC_HOT:6,OSCILLATING_HOT:7,HISTORICAL_HOT:8,NEW_COLD:9,CONSECUTIVE_COLD:10,INTENSIFYING_COLD:11,PERSISTENT_COLD:12,DIMINISHING_COLD:13,SPORADIC_COLD:14,OSCILLATING_COLD:15,HISTORICAL_COLD:16,UNDETERMINED:17},O=Object.freeze({.9:1.6448536269514722,.95:1.959963984540054,.99:2.5758293035489004});function k(e){return typeof e==`number`&&Object.hasOwn(O,e)}function A(t,n=`emerging-hot-spots`){return e(n,k(t),`confidenceLevel must be 0.9, 0.95 or 0.99; received ${t}`),O[t]}function j(e){return n(e,[`radius`,`temporalWindow`,`confidenceLevel`,`criticalZ`,`multipleTesting`,`minimumTrendSliceCount`,`trendSignificanceLevel`,`persistentFraction`,`sporadicRequiresFinalSlice`])}function M(t,n=new Float32Array(8),r=`GPUEmergingHotSpots`){t=j(t),e(r,n.length>=8,`target length must be at least 8; received ${n.length}`);let{temporalWindow:i}=t,a=t.radius??0;e(r,Number.isFinite(a)&&a>=0,`radius must be a finite number >= 0; received ${a}`),u(r,`radius float32`,Math.fround(a),0),e(r,Number.isInteger(i)&&i>=0,`temporalWindow must be an integer >= 0; received ${i}`),u(r,`temporalWindow float32`,Math.fround(i),0);let o=t.confidenceLevel??.95;e(r,o>0&&o<1,`confidenceLevel must be in (0, 1); received ${o}`);let s=Math.fround(1-o);e(r,s>0&&s<1,`confidenceLevel must produce a float32 significanceLevel in (0, 1); choose a confidence level farther from 0 or 1`);let c=p(`${r} multipleTesting`,t.multipleTesting??`benjamini-hochberg`),l=t.criticalZ;l===void 0?l=c===`none`||k(o)?A(o,r):0:(e(r,c===`none`,`criticalZ requires multipleTesting 'none'; received ${c}`),e(r,Number.isFinite(l)&&l>0,`criticalZ must be a finite number > 0; received ${l}`),e(r,Number.isFinite(Math.fround(l))&&Math.fround(l)>0,`criticalZ must round to a finite float32 > 0; choose a representable positive threshold`));let d=t.minimumTrendSliceCount??10;e(r,Number.isInteger(d)&&d>=0,`minimumTrendSliceCount must be an integer >= 0; received ${d}`),u(r,`minimumTrendSliceCount float32`,Math.fround(d),0);let f=t.trendSignificanceLevel??1-o;e(r,f>0&&f<1,`trendSignificanceLevel must be in (0, 1); received ${f}`),e(r,Math.fround(f)>0&&Math.fround(f)<1,`trendSignificanceLevel must round to a float32 in (0, 1); choose a representable probability`);let m=t.persistentFraction??.9;return e(r,m>.5&&m<=1,`persistentFraction must be in (0.5, 1]; received ${m}`),e(r,Math.fround(m)>.5&&Math.fround(m)<=1,`persistentFraction must round to a float32 in (0.5, 1]; choose a fraction farther above 0.5`),n.set([a,i,l,f,m,d,s,+(t.sporadicRequiresFinalSlice===!1)]),n}var N=`GPUEmergingHotSpots`,se=4096,P=256,F=256,ce=`${_}
fn mergeEmergingSums(total: vec2<f32>, partial: vec2<f32>) -> vec2<f32> {
  return addCompensatedValue(addCompensatedValue(total, partial.x), partial.y);
}`,I=64,le=64,ue=1.959963984540054,L=2**31-1,R=2**24-1,de=7,z=6,B=`
fn getPopulationDeviationExponent(value: f32) -> u32 {
  return (bitcast<u32>(value) >> 23u) & 255u;
}`;function V(e){let t=n(e,[`id`,`values`,`weights`,`selfWeight`,`gridWidth`,`gridHeight`,`sliceCount`,`maximumRadius`,`mask`,`parameters`,`multipleTesting`,`finalSlice`,`trendAutocorrelationCorrection`,`trendCorrectionMaximumLag`,`trendCorrectionCriticalZ`,`output`]);return Object.freeze({...t,output:n(t.output,[`giZScores`,`pValues`,`adjustedPValues`,`lastValidSlice`,`trendZ`,`trendP`,`trendS`,`category`,`hotSliceCount`,`coldSliceCount`,`globalStatistics`,`includedCount`]),weights:t.weights?d(t.weights):void 0})}var H=class{id;props;multipleTesting;finalSlice;trendAutocorrelationCorrection;constructor(t){let n=V(t);this.id=n.id??`emerging-hot-spots`,this.props=n;let i=this.id,{output:a}=n;this.multipleTesting=p(`${i} multipleTesting`,n.multipleTesting??`benjamini-hochberg`),this.finalSlice=n.finalSlice??`require`,this.trendAutocorrelationCorrection=n.trendAutocorrelationCorrection??`none`,e(i,this.finalSlice===`require`||this.finalSlice===`last-valid`,`finalSlice must be 'require' or 'last-valid'; received ${this.finalSlice}`),e(i,[`none`,`hamed-rao`,`yue-wang`].includes(this.trendAutocorrelationCorrection),`trendAutocorrelationCorrection must be 'none', 'hamed-rao' or 'yue-wang'; received ${this.trendAutocorrelationCorrection}`),this.trendAutocorrelationCorrection!==`none`&&s(i,`sliceCount with trendAutocorrelationCorrection`,n.sliceCount,1,63),n.trendCorrectionMaximumLag!==void 0&&s(i,`trendCorrectionMaximumLag`,n.trendCorrectionMaximumLag,1),n.trendCorrectionCriticalZ!==void 0&&u(i,`trendCorrectionCriticalZ float32`,Math.fround(n.trendCorrectionCriticalZ),0);let{gridWidth:o,gridHeight:d,sliceCount:m}=n,h=o!==void 0||d!==void 0;e(i,h!==(n.weights!==void 0),`gridWidth and gridHeight, or weights needs exactly one route; received lattice=${h}, weights=${n.weights!==void 0}`);let g=n.selfWeight??1;e(i,Number.isFinite(Math.fround(g))&&g>=0,`selfWeight must round to a finite float32 >= 0; received ${g}`),h&&(s(i,`gridWidth`,o??NaN),s(i,`gridHeight`,d??NaN)),s(i,`sliceCount`,m,1,256);let _=n.weights?v(i,n.weights):o*d;e(i,_<=R,`cellCount must be at most ${R}; received ${_}`);let y=_*m;e(i,y<=L,`cellCount * sliceCount must be below 2^31; received ${y}`),s(i,`maximumRadius`,n.maximumRadius??4,0,32),c(n.values,[`float32`,`uint32`],`${i} values`),e(i,n.values.length===y,`values length must equal cellCount * sliceCount (${y}); received ${n.values.length}`),c(n.parameters,[`float32`],`${i} parameters`),e(i,n.parameters.length>=8,`parameters length must be at least 8; received ${n.parameters.length}`),n.mask&&(r(n.mask,`${i} mask`),e(i,n.mask.length===_,`mask length must equal the cell count (${_}); received ${n.mask.length}`)),c(a.giZScores,[`float32`],`${i} giZScores`),e(i,a.giZScores.length===y,`giZScores length must equal values length (${y}); received ${a.giZScores.length}`);for(let[t,n]of[[`pValues`,a.pValues],[`adjustedPValues`,a.adjustedPValues]])n&&(c(n,[`float32`],`${i} ${t}`),e(i,n.length===y,`${t} length must equal values length (${y}); received ${n.length}`));e(i,!(this.multipleTesting!==`none`||a.pValues||a.adjustedPValues)||y<f,`multiple testing bins must be less than ${f}; received ${y}`),a.lastValidSlice&&(r(a.lastValidSlice,`${i} lastValidSlice`),e(i,a.lastValidSlice.length===_,`lastValidSlice length must equal the cell count (${_}); received ${a.lastValidSlice.length}`)),c(a.trendZ,[`float32`],`${i} trendZ`),c(a.trendP,[`float32`],`${i} trendP`),c(a.trendS,[`sint32`],`${i} trendS`),r(a.category,`${i} category`),r(a.hotSliceCount,`${i} hotSliceCount`),r(a.coldSliceCount,`${i} coldSliceCount`);for(let[t,n]of[[`trendZ`,a.trendZ],[`trendP`,a.trendP],[`trendS`,a.trendS],[`category`,a.category],[`hotSliceCount`,a.hotSliceCount],[`coldSliceCount`,a.coldSliceCount]])e(i,n.length===_,`${t} length must equal the cell count (${_}); received ${n.length}`);a.globalStatistics&&(c(a.globalStatistics,[`float32`],`${i} globalStatistics`),e(i,a.globalStatistics.length>=4,`globalStatistics length must be at least 4; received ${a.globalStatistics.length}`)),a.includedCount&&(r(a.includedCount,`${i} output.includedCount`),s(i,`output.includedCount length`,a.includedCount.length,1,1)),b(i,a),l(i,[a.giZScores,a.pValues,a.adjustedPValues,a.lastValidSlice,a.trendZ,a.trendP,a.trendS,a.category,a.hotSliceCount,a.coldSliceCount,a.globalStatistics,a.includedCount],[n.values,n.parameters,n.mask,...n.weights?ee(n.weights):[]])}getParameterValues(e,t){return M(this._resolveSettings(e),t,this.id)}getInferenceMetadata(e){let t=this._resolveSettings(e),n=M(t,void 0,this.id);return{alternative:`two-sided`,permutationCount:0,multipleTesting:this.multipleTesting,significanceLevel:this.multipleTesting===`none`&&t.criticalZ!==void 0?S(n[2]*n[2],1):1-(t.confidenceLevel??.95),testedRowsDefinition:`valid space-time bins`}}_resolveSettings(t){return t=j(t),e(this.id,t.multipleTesting===void 0||t.multipleTesting===this.multipleTesting,`settings.multipleTesting must match the node (${this.multipleTesting}); received ${t.multipleTesting}`),{...t,multipleTesting:this.multipleTesting}}getCommandNodes(n){let{id:r,props:s}=this;ne(n,r,s,{"centered bins":s.values.length*4,moments:28});let{values:c,mask:l,parameters:u,weights:d,sliceCount:f,output:p}=s,{giZScores:_,includedCount:v}=p,b=s.gridWidth??1,S=s.gridHeight??1,T=s.selfWeight??1;o(r,n,[c,l,u,...d?ee(d):[],_,p.trendZ,p.trendP,p.pValues,p.adjustedPValues,p.lastValidSlice,p.trendS,p.category,p.hotSliceCount,p.coldSliceCount,p.globalStatistics]);let{finalSlice:E,multipleTesting:D}=this,O=D!==`none`,k=O||p.pValues!==void 0||p.adjustedPValues!==void 0,A=s.maximumRadius??4,j=d?te(d):[],M=d?j.reduce((e,t)=>e+t.rowCount,0):b*S,L=M*f,R=Math.floor(n.device.limits.maxStorageBufferBindingSize/4);e(r,L<=R,`cube bin count must be at most ${R} for maxStorageBufferBindingSize; received ${L}`);let V=f>=le,H=Math.ceil(L/se),fe=c.format===`uint32`?`u32`:`f32`,U=t(n,`${r}-sum-partials`,`float32`,H),W=t(n,`${r}-count-partials`,`uint32`,H),G=t(n,`${r}-square-partials`,`float32`,H),pe=t(n,`${r}-statistics`,`float32`,de),me=t(n,`${r}-first-deviations`,`float32`,L),K=t(n,`${r}-deviation-partials`,`float32`,H*(d?2:1)),he=t(n,`${r}-internal-deviation-exponent-partials`,`uint32`,H),ge=t(n,`${r}-residual-mean`,`float32`,1),_e=d?`vec2<f32>(0.0)`:`0.0`,ve=`
${d?ce:``}
${B}
var<workgroup> partialSums: array<${d?`vec2<f32>`:`f32`}, ${P}>;
var<workgroup> partialExponents: array<u32, ${P}>;`,ye=d?`partialSums[localInvocationIndex] = mergeEmergingSums(partialSums[localInvocationIndex], partialSums[localInvocationIndex + stride]);`:`partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];`,be=`
const GRID_WIDTH: u32 = ${b}u;
const GRID_HEIGHT: u32 = ${S}u;
const CELL_COUNT: u32 = ${M}u;
const SLICE_COUNT: u32 = ${f}u;
const BIN_COUNT: u32 = ${L}u;
const BIN_BLOCK: u32 = ${se}u;
const MAXIMUM_RADIUS: f32 = ${A}.0;
const SELF_WEIGHT: f32 = ${i(T)};
${h}
`,xe=`${be}
fn readValue(bin: u32) -> f32 {
  return f32(values[valuesOffset + bin]);
}

fn isBinValid(bin: u32, cell: u32) -> bool {
  ${l?`if (mask[maskOffset + cell] == 0u) { return false; }`:``}
  return isFiniteFloat(readValue(bin));
}
`,Se=`${be}
fn readDeviation(bin: u32) -> f32 {
  return centeredValues[centeredValuesOffset + bin];
}

fn isBinValid(bin: u32, cell: u32) -> bool {
  return isFiniteFloat(readDeviation(bin));
}
`,Ce={name:`residualMean`,view:ge,type:`f32`,access:`read`},q=e=>({name:`centeredValues`,view:me,type:`f32`,access:e}),we=e=>({name:`deviationExponentPartials`,view:he,type:`u32`,access:e}),Te={name:`values`,view:c,type:fe,access:`read`},J=l?[{name:`mask`,view:l,type:`u32`,access:`read`}]:[],Y={name:`parameters`,view:u,type:`f32`,access:`read`},X=e=>({name:`statistics`,view:pe,type:`f32`,access:e}),Ee=Math.max(1,Math.floor(F/f)),De=e=>d?`var weighted = vec2<f32>(0.0);
    var unweighted = vec2<f32>(0.0);
    var weightCount = 0u;
    var weightMoment = vec3<f32>(0.0);
    let bin = cell * SLICE_COUNT + slice;
    // A common power-of-two scale keeps squared coefficient differences normal. Choose the
    // verified majority coefficient when comparable, falling back to the smallest comparable
    // coefficient. Both choices are independent of CSR order. Sparse positive or negative
    // deviations then remain exceptional terms, rather than thousands of cancelling offsets.
    var maximumCoefficient = abs(SELF_WEIGHT);
    var majorityCandidate = SELF_WEIGHT;
    var coefficientCount = select(0u, 1u, SELF_WEIGHT != 0.0 && isBinValid(bin, cell));
    var majorityBalance = coefficientCount;
    for (var slot = offsets[offsetsOffset + ${e}]; slot < offsets[offsetsOffset + ${e} + 1u]; slot++) {
      let neighborCell = neighbors[neighborsOffset + slot];
      if (neighborCell < CELL_COUNT && neighborCell != cell && isBinValid(neighborCell * SLICE_COUNT + slice, neighborCell)) {
        let coefficient = weights[weightsOffset + slot];
        maximumCoefficient = max(maximumCoefficient, abs(coefficient));
        coefficientCount++;
        if (majorityBalance == 0u) {
          majorityCandidate = coefficient;
          majorityBalance = 1u;
        } else if (coefficient == majorityCandidate) {
          majorityBalance++;
        } else {
          majorityBalance--;
        }
      }
    }
    let coefficientScale = getEmergingCoefficientScale(maximumCoefficient);
    let scaledSelf = SELF_WEIGHT / coefficientScale;
    // Only usable coefficients choose this slice's origin. Save the scale alongside the origin
    // so temporal merging can convert both before combining the sums and central moments.
    // A distant coefficient can erase a tiny focal weight in (origin + relative mean).
    // Only a comparable neighbor coefficient is a safe origin; scaled magnitudes are < 4,
    // so this magnitude gate cannot overflow even at the largest finite input coefficient.
    coefficientOrigin = scaledSelf;
    var majorityCount = select(0u, 1u, SELF_WEIGHT != 0.0 && isBinValid(bin, cell) && SELF_WEIGHT == majorityCandidate);
    for (var slot = offsets[offsetsOffset + ${e}]; slot < offsets[offsetsOffset + ${e} + 1u]; slot++) {
      let neighborCell = neighbors[neighborsOffset + slot];
      if (neighborCell < CELL_COUNT && neighborCell != cell && isBinValid(neighborCell * SLICE_COUNT + slice, neighborCell)) {
        let candidateOrigin = weights[weightsOffset + slot] / coefficientScale;
        if (weights[weightsOffset + slot] == majorityCandidate) { majorityCount++; }
        if (scaledSelf > 0.0 && candidateOrigin >= scaledSelf * 0.5 && candidateOrigin <= scaledSelf * 2.0) {
          coefficientOrigin = min(coefficientOrigin, candidateOrigin);
        }
      }
    }
    // Boyer-Moore proposes a candidate, but only a strict, verified majority may replace the
    // deterministic fallback. An unverified candidate would reintroduce order dependence.
    let scaledMajority = majorityCandidate / coefficientScale;
    if (majorityCount > coefficientCount / 2u && scaledSelf > 0.0 && scaledMajority >= scaledSelf * 0.5 && scaledMajority <= scaledSelf * 2.0) {
      coefficientOrigin = scaledMajority;
    }
    // The focal cell has weight SELF_WEIGHT; its CSR row never lists the cell itself.
    if (SELF_WEIGHT != 0.0 && isBinValid(bin, cell)) {
      let centeredValue = readDeviation(bin);
      unweighted = addCompensatedValue(unweighted, centeredValue);
      let relativeSelf = scaledSelf - coefficientOrigin;
      weighted = addCompensatedValue(weighted, relativeSelf * centeredValue);
      weightCount++;
      weightMoment = addEmergingWeightMoment(weightMoment, weightCount, relativeSelf);
    }
    for (var slot = offsets[offsetsOffset + ${e}]; slot < offsets[offsetsOffset + ${e} + 1u]; slot++) {
      let neighborCell = neighbors[neighborsOffset + slot];
      if (neighborCell >= CELL_COUNT || neighborCell == cell) {
        continue;
      }
      let weight = weights[weightsOffset + slot];
      let neighborBin = neighborCell * SLICE_COUNT + slice;
      if (isBinValid(neighborBin, neighborCell)) {
        let relativeWeight = weight / coefficientScale - coefficientOrigin;
        let centeredValue = readDeviation(neighborBin);
        weighted = addCompensatedValue(weighted, relativeWeight * centeredValue);
        unweighted = addCompensatedValue(unweighted, centeredValue);
        weightCount++;
        weightMoment = addEmergingWeightMoment(weightMoment, weightCount, relativeWeight);
      }
    }
    instantWeighted[local] = weighted;
    instantWeight[local] = weightMoment.x;
    instantSquare[local] = getCompensated(weightMoment.yz);
    instantCount[local] = weightCount;
    instantUnweighted[local] = unweighted;
    instantScale[local] = coefficientScale;`:`var weighted = 0.0;
    var neighborCount = 0u;
    let column = i32(cell % GRID_WIDTH);
    let row = i32(cell / GRID_WIDTH);
    for (var deltaRow = -reach; deltaRow <= reach; deltaRow++) {
      let neighborRow = row + deltaRow;
      if (neighborRow < 0 || neighborRow >= i32(GRID_HEIGHT)) {
        continue;
      }
      for (var deltaColumn = -reach; deltaColumn <= reach; deltaColumn++) {
        let neighborColumn = column + deltaColumn;
        if (neighborColumn < 0 || neighborColumn >= i32(GRID_WIDTH) ||
            f32(deltaRow * deltaRow + deltaColumn * deltaColumn) > radiusSquared) {
          continue;
        }
        let neighborCell = u32(neighborRow) * GRID_WIDTH + u32(neighborColumn);
        let neighborBin = neighborCell * SLICE_COUNT + slice;
        if (isBinValid(neighborBin, neighborCell)) {
          weighted += readDeviation(neighborBin);
          neighborCount++;
        }
      }
    }
    instantWeighted[local] = weighted;
    instantWeight[local] = f32(neighborCount);
    instantSquare[local] = 0.0;
    instantCount[local] = neighborCount;`,Oe=d?`var weightedSum = vec2<f32>(0.0);
    var unweightedSum = vec2<f32>(0.0);
    var weightMean = 0.0;
    var weightSquares = 0.0;
    var supportCount = 0u;
    // Missing bins can change a slice's maximum usable weight. Convert to the largest scale
    // in the window so none of the ratios amplify a slice's moments.
    var windowScale = instantScale[local];
    for (var windowSlice = firstSlice; windowSlice < slice; windowSlice++) {
      let slot = cellInGroup * SLICE_COUNT + windowSlice;
      windowScale = max(windowScale, instantScale[slot]);
    }
    let windowOrigin = coefficientOrigin * (instantScale[local] / windowScale);
    for (var windowSlice = firstSlice; windowSlice <= slice; windowSlice++) {
      let slot = cellInGroup * SLICE_COUNT + windowSlice;
      let scaleRatio = instantScale[slot] / windowScale;
      let originDifference = instantOrigin[slot] * scaleRatio - windowOrigin;
      // Bring both parts of the sums into the window coordinates before rounding them together.
      let scaledWeighted = instantWeighted[slot] * scaleRatio;
      let sliceUnweighted = instantUnweighted[slot];
      let originAdjustment = sliceUnweighted * originDifference;
      weightedSum = mergeEmergingSums(mergeEmergingSums(weightedSum, scaledWeighted), originAdjustment);
      unweightedSum = mergeEmergingSums(unweightedSum, sliceUnweighted);
      let sliceCount = instantCount[slot];
      if (sliceCount > 0u) {
        let mergedCount = supportCount + sliceCount;
        let difference = (instantWeight[slot] * scaleRatio + originDifference) - weightMean;
        weightSquares += (instantSquare[slot] * scaleRatio) * scaleRatio + difference * difference * f32(supportCount) * f32(sliceCount) / f32(mergedCount);
        weightMean += difference * f32(sliceCount) / f32(mergedCount);
        supportCount = mergedCount;
      }
    }`:`var weightedSum = 0.0;
    var weightSum = 0.0;
    var supportCount = 0u;
    for (var windowSlice = firstSlice; windowSlice <= slice; windowSlice++) {
      let slot = cellInGroup * SLICE_COUNT + windowSlice;
      weightedSum += instantWeighted[slot];
      weightSum += instantWeight[slot];
      supportCount += instantCount[slot];
    }`,ke=()=>`let chunkRowStart = getChunkParameter(36u);
  let chunkRowCount = getChunkParameter(37u);
  let group = index / ${F}u;
  let local = localInvocationIndex;
  let cellInGroup = local / SLICE_COUNT;
  let slice = local % SLICE_COUNT;
  let cell = group * CELLS_PER_GROUP + cellInGroup + chunkRowStart;
  let isActive = index < INVOCATION_COUNT && cellInGroup < CELLS_PER_GROUP && cell < chunkRowStart + chunkRowCount;
  let rawRadius = ${d?`0.0`:`parameters[parametersOffset]`};
  let rawWindow = parameters[parametersOffset + 1u];
  let count = (u32(statistics[statisticsOffset + 4u]) << 16u) | u32(statistics[statisticsOffset + 5u]);
  let variance = statistics[statisticsOffset + 2u];
  let deviation = statistics[statisticsOffset + 3u];
  let parametersValid = isFiniteFloat(rawRadius) && isFiniteFloat(rawWindow) && rawRadius >= 0.0 && rawWindow >= 0.0;
  let radius = min(rawRadius, MAXIMUM_RADIUS);
  let radiusSquared = radius * radius;
  let reach = i32(floor(radius));
  ${d?`var coefficientOrigin = 0.0;`:``}
  instantWeighted[local] = ${d?`vec2<f32>(0.0)`:`0.0`};
  instantWeight[local] = 0.0;
  instantSquare[local] = 0.0;
  instantCount[local] = 0u;
  ${d?`instantUnweighted[local] = vec2<f32>(0.0); instantOrigin[local] = 0.0; instantScale[local] = 0.0;`:``}
  if (isActive && parametersValid) {
    ${De(`(cell - chunkRowStart)`)}
    ${d?`instantOrigin[local] = coefficientOrigin;`:``}
  }
  // Every invocation reaches the barrier.
  workgroupBarrier();
  if (isActive) {
    var zScore = getQuietNaN(index);
    if (parametersValid && isBinValid(cell * SLICE_COUNT + slice, cell)) {
      let windowSize = u32(min(floor(rawWindow), f32(SLICE_COUNT - 1u)));
      let firstSlice = slice - min(windowSize, slice);
      ${Oe}
      ${d?`let outsideCount = count - min(count, supportCount);
      let supportMean = windowOrigin + weightMean;
      let zeroContribution = divideBySpatialCount(multiplyBySpatialCount(multiplyBySpatialCount(supportMean * supportMean, supportCount), outsideCount), max(count, 1u));
      let spread = divideBySpatialCount(multiplyBySpatialCount(weightSquares + zeroContribution, count), max(count, 2u) - 1u);`:`let spread = divideBySpatialCount(multiplyBySpatialCount(weightSum, count - min(count, supportCount)), max(count, 2u) - 1u);`}
      if (count >= 2u && variance > 0.0 && spread > 0.0 && isFiniteFloat(spread)) {
        // sum_j w_j (x_j - X): the stored deviations from the provisional mean, corrected once by
        // the mean of those deviations.
        ${d?`let residualTotal = residualMean[residualMeanOffset] * f32(supportCount);
        var centeredSum = addCompensatedValue(weightedSum, -residualTotal * weightMean);
        // A common coefficient on the complete population contributes exactly zero. On a
        // subset it contributes that subset's centered sum, with omitted bins weighted zero.
        if (supportCount < count) {
          let centeredUnweighted = addCompensatedValue(unweightedSum, -residualTotal);
          centeredSum = addCompensatedValue(centeredSum, windowOrigin * centeredUnweighted.x);
          centeredSum = addCompensatedValue(centeredSum, windowOrigin * centeredUnweighted.y);
        }`:`let centeredSum = weightedSum - residualMean[residualMeanOffset] * weightSum;`}
        zScore = ${d?`getCompensated(centeredSum)`:`centeredSum`} / (deviation * sqrt(spread));
      }
    }
    giZScores[giZScoresOffset + cell * SLICE_COUNT + slice] = zScore;
  }`,Ae=p.pValues??(k?t(n,`${r}-p-values`,`float32`,L):void 0),Z=p.adjustedPValues??(k?t(n,`${r}-adjusted-p-values`,`float32`,L):void 0),je=()=>[a(n,{id:`${r}-p-values`,operation:N,variant:`two-sided-p-values`,bindings:[{name:`giZScores`,view:_,type:`f32`,access:`read`},{name:`pValues`,view:Ae,type:`f32`,access:`read_write`}],invocationCount:L,declarations:h,body:`let zScore = giZScores[giZScoresOffset + index];
  // erfc(|z| / sqrt(2)); NaN z (missing bin) stays NaN and is excluded from the family.
  pValues[pValuesOffset + index] = select(
    getQuietNaN(index),
    // The shared analytic p-value, floored at the smallest normal f32 instead of reporting exact
    // zeros that would tie in the correction.
    getTwoSidedPValue(zScore),
    isFiniteFloat(zScore)
  );`}),...new m({id:`${r}-adjustment`,pValues:Ae,method:D,output:{adjustedPValues:Z}}).getCommandNodes(n)],Me=d?y(d):[],Q=Me.length?t(n,`${r}-weights-loss`,`uint32`,1):void 0,$=[];return $.push(a(n,{id:`${r}-block-sums`,operation:N,variant:`block-sums`,bindings:[Te,...J,{name:`sumPartials`,view:U,type:`f32`,access:`read_write`},{name:`countPartials`,view:W,type:`u32`,access:`read_write`}],workgroupSize:P,invocationCount:H*P,guardIndex:!1,declarations:`${xe}
var<workgroup> partialSums: array<f32, ${P}>;
var<workgroup> partialCounts: array<u32, ${P}>;`,body:`let blockIndex = index / ${P}u;
  let isInRange = index < INVOCATION_COUNT;
  var sum = 0.0;
  var count = 0u;
  if (isInRange) {
    let begin = blockIndex * BIN_BLOCK;
    let end = min(begin + BIN_BLOCK, BIN_COUNT);
    for (var bin = begin + localInvocationIndex; bin < end; bin += ${P}u) {
      if (isBinValid(bin, bin / SLICE_COUNT)) {
        sum += readValue(bin);
        count++;
      }
    }
  }
  partialSums[localInvocationIndex] = sum;
  partialCounts[localInvocationIndex] = count;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
      partialCounts[localInvocationIndex] += partialCounts[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    sumPartials[sumPartialsOffset + blockIndex] = partialSums[0];
    countPartials[countPartialsOffset + blockIndex] = partialCounts[0];
  }`}),a(n,{id:`${r}-mean`,operation:N,variant:`mean`,bindings:[{name:`sumPartials`,view:U,type:`f32`,access:`read`},{name:`countPartials`,view:W,type:`u32`,access:`read`},X(`read_write`)],workgroupSize:P,invocationCount:P,guardIndex:!1,declarations:`${x}
const BLOCK_COUNT: u32 = ${H}u;
var<workgroup> partialSums: array<f32, ${P}>;
var<workgroup> partialCounts: array<u32, ${P}>;`,body:`var sum = 0.0;
  var count = 0u;
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += ${P}u) {
    sum += sumPartials[sumPartialsOffset + blockIndex];
    count += countPartials[countPartialsOffset + blockIndex];
  }
  partialSums[localInvocationIndex] = sum;
  partialCounts[localInvocationIndex] = count;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
      partialCounts[localInvocationIndex] += partialCounts[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    count = partialCounts[0];
    statistics[statisticsOffset] = f32(count);
    statistics[statisticsOffset + 4u] = f32(count >> 16u);
    statistics[statisticsOffset + 5u] = f32(count & 65535u);
    statistics[statisticsOffset + 1u] = select(0.0, divideBySpatialCount(partialSums[0], count), count > 0u);
    statistics[statisticsOffset + 2u] = 0.0;
    statistics[statisticsOffset + 3u] = 0.0;
  }`}),a(n,{id:`${r}-block-deviations`,operation:N,variant:`block-deviations`,bindings:[Te,...J,X(`read`),q(`read_write`),we(`read_write`),{name:`deviationPartials`,view:K,type:`f32`,access:`read_write`}],workgroupSize:P,invocationCount:H*P,guardIndex:!1,declarations:`${xe}${ve}`,body:`let blockIndex = index / ${P}u;
  let isInRange = index < INVOCATION_COUNT;
  let provisionalMean = statistics[statisticsOffset + 1u];
  var sum = ${_e};
  var maximumDeviationExponent = 0u;
  if (isInRange) {
    let begin = blockIndex * BIN_BLOCK;
    let end = min(begin + BIN_BLOCK, BIN_COUNT);
    for (var bin = begin + localInvocationIndex; bin < end; bin += ${P}u) {
      let valid = isBinValid(bin, bin / SLICE_COUNT);
      let deviation = readValue(bin) - provisionalMean;
      centeredValues[centeredValuesOffset + bin] = select(getQuietNaN(bin), deviation, valid);
      let term = select(0.0, deviation, valid);
      ${d?`sum = addCompensatedValue(sum, term);`:`sum += term;`}
      maximumDeviationExponent = max(maximumDeviationExponent, getPopulationDeviationExponent(term));
    }
  }
  partialSums[localInvocationIndex] = sum;
  partialExponents[localInvocationIndex] = maximumDeviationExponent;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      ${ye}
      partialExponents[localInvocationIndex] = max(partialExponents[localInvocationIndex], partialExponents[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    deviationExponentPartials[deviationExponentPartialsOffset + blockIndex] = partialExponents[0];
    ${d?`let destination = deviationPartialsOffset + 2u * blockIndex;
    deviationPartials[destination] = partialSums[0].x;
    deviationPartials[destination + 1u] = partialSums[0].y;`:`deviationPartials[deviationPartialsOffset + blockIndex] = partialSums[0];`}
  }`}),a(n,{id:`${r}-mean-correction`,operation:N,variant:`mean-correction`,bindings:[we(`read`),{name:`deviationPartials`,view:K,type:`f32`,access:`read`},X(`read_write`),{name:`residualMean`,view:ge,type:`f32`,access:`read_write`}],workgroupSize:P,invocationCount:P,guardIndex:!1,declarations:`${x}
const BLOCK_COUNT: u32 = ${H}u;
${ve}`,body:`var sum = ${_e};
  var maximumDeviationExponent = 0u;
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += ${P}u) {
    ${d?`let source = deviationPartialsOffset + 2u * blockIndex;
    sum = mergeEmergingSums(sum, vec2<f32>(deviationPartials[source], deviationPartials[source + 1u]));`:`sum += deviationPartials[deviationPartialsOffset + blockIndex];`}
    maximumDeviationExponent = max(maximumDeviationExponent, deviationExponentPartials[deviationExponentPartialsOffset + blockIndex]);
  }
  partialSums[localInvocationIndex] = sum;
  partialExponents[localInvocationIndex] = maximumDeviationExponent;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      ${ye}
      partialExponents[localInvocationIndex] = max(partialExponents[localInvocationIndex], partialExponents[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let count = (u32(statistics[statisticsOffset + 4u]) << 16u) | u32(statistics[statisticsOffset + 5u]);
    // Mean of the first-pass deviations: added to the reported mean and subtracted from every
    // stored deviation by the next kernel.
    let residual = select(0.0, divideBySpatialCount(${d?`getCompensated(partialSums[0])`:`partialSums[0]`}, count), count > 0u);
    statistics[statisticsOffset + 1u] += residual;
    residualMean[residualMeanOffset] = residual;
    // For largest operand exponent e, abs(deviation - residual) <= 2^(e+2).
    // Bound the whole nonnegative sum by 2^127, leaving room below float32 overflow.
    let maximumExponent = i32(max(partialExponents[0], getPopulationDeviationExponent(residual))) - 127i;
    let countExponent = i32(32u - countLeadingZeros(max(count, 1u) - 1u));
    let needsScale = 2i * (maximumExponent + 2i) + countExponent > 127i;
    // Cap at 126 so the inverse scale stays normal. That bounds each scaled difference by 8
    // and the full sum of scaled squares by 2^37 for fewer than 2^31 bins.
    statistics[statisticsOffset + ${z}u] = f32(select(0i, min(maximumExponent, 126i), needsScale));
  }`}),a(n,{id:`${r}-block-squares`,operation:N,variant:`block-squares`,bindings:[q(`read`),Ce,X(`read`),{name:`squarePartials`,view:G,type:`f32`,access:`read_write`}],workgroupSize:P,invocationCount:H*P,guardIndex:!1,declarations:`${Se}
var<workgroup> partialSums: array<f32, ${P}>;`,body:`let blockIndex = index / ${P}u;
  let isInRange = index < INVOCATION_COUNT;
  let residual = residualMean[residualMeanOffset];
  let scaleExponent = u32(statistics[statisticsOffset + ${z}u]);
  let scale = bitcast<f32>((127u - scaleExponent) << 23u);
  var sum = 0.0;
  if (isInRange) {
    let begin = blockIndex * BIN_BLOCK;
    let end = min(begin + BIN_BLOCK, BIN_COUNT);
    for (var bin = begin + localInvocationIndex; bin < end; bin += ${P}u) {
      if (isBinValid(bin, bin / SLICE_COUNT)) {
        if (scaleExponent == 0u) {
          let centered = readDeviation(bin) - residual;
          sum += centered * centered;
        } else {
          let centered = readDeviation(bin) * scale - residual * scale;
          sum += centered * centered;
        }
      }
    }
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    squarePartials[squarePartialsOffset + blockIndex] = partialSums[0];
  }`}),a(n,{id:`${r}-deviation`,operation:N,variant:`deviation`,bindings:[{name:`squarePartials`,view:G,type:`f32`,access:`read`},X(`read_write`)],workgroupSize:P,invocationCount:P,guardIndex:!1,declarations:`${x}
${B}
const BLOCK_COUNT: u32 = ${H}u;
var<workgroup> partialSums: array<f32, ${P}>;`,body:`var sum = 0.0;
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += ${P}u) {
    sum += squarePartials[squarePartialsOffset + blockIndex];
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = ${P/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let count = (u32(statistics[statisticsOffset + 4u]) << 16u) | u32(statistics[statisticsOffset + 5u]);
    var variance = select(0.0, divideBySpatialCount(partialSums[0], count), count > 0u);
    let scaleExponent = i32(statistics[statisticsOffset + ${z}u]);
    if (scaleExponent != 0i) {
      // Restore the exponent only after division. The square scale itself can exceed float32.
      let exponent = getPopulationDeviationExponent(variance);
      let significand = (bitcast<u32>(variance) & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
      variance = roundSpatialCountValue(vec2<u32>(0u, significand),
        i32(max(exponent, 1u)) - 150i + 2i * scaleExponent, 0u, false);
    }
    statistics[statisticsOffset + 2u] = variance;
    statistics[statisticsOffset + 3u] = sqrt(variance);
  }`}),...p.globalStatistics||v?[a(n,{id:`${r}-publish-moments`,operation:N,invocationCount:p.globalStatistics?4:1,bindings:[X(`read`),...p.globalStatistics?[{name:`globalStatistics`,view:p.globalStatistics,type:`f32`,access:`read_write`}]:[],...v?[{name:`exactCount`,view:v,type:`u32`,access:`read_write`}]:[]],body:`${p.globalStatistics?`globalStatistics[globalStatisticsOffset + index] = statistics[statisticsOffset + index];`:``}
          ${v?`if (index == 0u) { exactCount[exactCountOffset] = (u32(statistics[statisticsOffset + 4u]) << 16u) | u32(statistics[statisticsOffset + 5u]); }`:``}`})]:[],...(d?j:[void 0]).map(e=>re(n,{id:`${r}-gi-star${e?.idSuffix??``}`,operation:N,variant:d?`gi-star-weights`:`gi-star`,bindings:[q(`read`),Ce,Y,...e?[{name:`offsets`,view:e.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:e.weights.weights,type:`f32`,access:`read`}]:[],X(`read`),{name:`giZScores`,view:_,type:`f32`,access:`read_write`}],workgroupSize:F,invocationCount:Math.ceil((e?.rowCount??M)/Ee)*F,parameterValues:[e?.rowStart??0,e?.rowCount??M],declarations:`${Se}
const CELLS_PER_GROUP: u32 = ${Ee}u;
var<workgroup> instantWeighted: array<${d?`vec2<f32>`:`f32`}, ${F}>;
var<workgroup> instantWeight: array<f32, ${F}>;
var<workgroup> instantSquare: array<f32, ${F}>;
var<workgroup> instantCount: array<u32, ${F}>;
${d?`var<workgroup> instantUnweighted: array<vec2<f32>, ${F}>;
var<workgroup> instantOrigin: array<f32, ${F}>;
var<workgroup> instantScale: array<f32, ${F}>;
${ce}
fn getEmergingCoefficientScale(maximum: f32) -> f32 {
  // Normal power of two with a normal reciprocal, even if the backend lowers division to multiply.
  return bitcast<f32>(clamp(bitcast<u32>(maximum) & 0x7f800000u, 0x00800000u, 0x7e800000u));
}
// Central moments in scaled coefficient-offset coordinates: mean, square sum, square correction.
fn addEmergingWeightMoment(previous: vec3<f32>, count: u32, value: f32) -> vec3<f32> {
  let difference = value - previous.x;
  let mean = previous.x + difference / f32(count);
  let squares = addCompensatedValue(previous.yz, difference * (value - mean));
  return vec3<f32>(mean, squares);
}`:``}`,body:ke()})),...Me.map((e,t)=>a(n,{id:`${r}-incomplete-aggregate-${t}`,operation:N,variant:`aggregate-weights-loss`,invocationCount:1,bindings:[{name:`loss`,view:e,type:`u32`,access:`read`},{name:`weightsLoss`,view:Q,type:`u32`,access:`read_write`}],body:`weightsLoss[weightsLossOffset] ${t===0?`=`:`|=`} select(0u, 1u, loss[lossOffset] != 0u);`})),...Q?[a(n,{id:`${r}-incomplete-gi`,operation:N,variant:`incomplete-weights-gi`,invocationCount:L,bindings:[{name:`weightsLoss`,view:Q,type:`u32`,access:`read`},{name:`giZScores`,view:_,type:`f32`,access:`read_write`}],declarations:g,body:`if (weightsLoss[weightsLossOffset] != 0u) {
  giZScores[giZScoresOffset + index] = getQuietNaN(index);
}`})]:[],...k?je():[],a(n,{id:`${r}-slice-counts`,operation:N,variant:`slice-counts`,bindings:[Y,{name:`giZScores`,view:_,type:`f32`,access:`read`},...O?[{name:`adjustedPValues`,view:Z,type:`f32`,access:`read`}]:[],{name:`hotSliceCount`,view:p.hotSliceCount,type:`u32`,access:`read_write`},{name:`coldSliceCount`,view:p.coldSliceCount,type:`u32`,access:`read_write`},...p.lastValidSlice?[{name:`lastValidSlice`,view:p.lastValidSlice,type:`u32`,access:`read_write`}]:[]],invocationCount:M,declarations:`const SLICE_COUNT: u32 = ${f}u;
${h}
${C(O)}`,body:`let base = index * SLICE_COUNT;
  ${w({valueExpression:`giZScores[giZScoresOffset + base + slice]`,adjustedExpression:`adjustedPValues[adjustedPValuesOffset + base + slice]`,usesAdjustment:O,collectSeries:!1})}
  hotSliceCount[hotSliceCountOffset + index] = hot;
  coldSliceCount[coldSliceCountOffset + index] = cold;
  ${p.lastValidSlice?`lastValidSlice[lastValidSliceOffset + index] = lastValid;`:``}`}),a(n,{id:`${r}-mann-kendall`,operation:N,variant:V?`mann-kendall-cooperative`:`mann-kendall-classify`,bindings:[Y,{name:`giZScores`,view:_,type:`f32`,access:`read`},...O?[{name:`adjustedPValues`,view:Z,type:`f32`,access:`read`}]:[],...Q?[{name:`weightsLoss`,view:Q,type:`u32`,access:`read`}]:[],{name:`trendZ`,view:p.trendZ,type:`f32`,access:`read_write`},{name:`trendP`,view:p.trendP,type:`f32`,access:`read_write`},{name:`trendS`,view:p.trendS,type:`i32`,access:`read_write`},{name:`category`,view:p.category,type:`u32`,access:`read_write`}],workgroupSize:V?I:void 0,invocationCount:V?M*I:M,guardIndex:!V,declarations:V?`const CELL_COUNT: u32 = ${M}u;
const SLICE_COUNT: u32 = ${f}u;
const MANN_KENDALL_LANES: u32 = ${I}u;
var<workgroup> partialStatistics: array<i32, ${I}>;
var<workgroup> partialTieTerms: array<u32, ${I}>;
var<workgroup> sharedSeries: array<f32, ${f}>;
var<workgroup> tieCandidates: array<u32, ${f}>;
var<workgroup> equalBeforeBits: array<atomic<u32>, ${Math.ceil(f/32)}>;
${h}
${C(O)}`:`const SLICE_COUNT: u32 = ${f}u;
${this.trendAutocorrelationCorrection===`none`?``:oe(f)}
${h}
${C(O)}`,body:V?ie({sliceCount:f,usesAdjustment:O,finalSlice:E,hasWeightsLoss:!!Q}):ae({sliceCount:f,hasWeightsLoss:!!Q,usesAdjustment:O,finalSlice:E,trendCorrection:this.trendAutocorrelationCorrection,maximumLag:s.trendCorrectionMaximumLag??0,criticalZ:s.trendCorrectionCriticalZ??ue})})),$}};export{j as i,D as n,M as r,H as t};