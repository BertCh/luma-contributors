// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUHistogram} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {CRPS_LANES} from '../../analysis-core/kernels/ensemble-score-crps';
import {GPU_UPPER_INCOMPLETE_GAMMA_WGSL} from '../../analysis-core/kernels/incomplete-gamma-wgsl';
import {
  getSegmentTreeSumWGSL,
  getSortedSegmentSumNodes,
  SEGMENT_PARTIAL_SUMS_WGSL,
  SEGMENT_WORKGROUP_SIZE
} from '../../analysis-core/kernels/sorted-segment-sums';
import {
  ERFC_VALUE_WGSL,
  GET_NAN_WGSL,
  IS_NAN_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUEnsembleReliabilityProps} from './gpu-ensemble-reliability';
import {
  ENSEMBLE_RELIABILITY_VERDICT,
  MINIMUM_ENSEMBLE_RELIABILITY_EXPECTED_COUNT
} from './ensemble-reliability-parameters';
import {
  ENSEMBLE_RELIABILITY_RANK_TIE_PURPOSE,
  ENSEMBLE_RELIABILITY_CELL_WGSL,
  ENSEMBLE_RELIABILITY_ORDER_WGSL,
  ENSEMBLE_RELIABILITY_SETTINGS_WGSL,
  ENSEMBLE_RELIABILITY_TOTAL_WGSL
} from './ensemble-reliability-numerics';

const OPERATION = 'GPUEnsembleReliability';

/** @internal Declare the per-cell, histogram, bin aggregation and publication passes. */
export function getEnsembleReliabilityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUEnsembleReliabilityProps
): GPUCommandNode<Parameters>[] {
  const {
    cellCount,
    memberCount,
    spreadBinCount,
    probabilityBinCount,
    ensemble,
    observations,
    parameters,
    mask,
    output
  } = props;
  const rankCount = memberCount + 1;
  const invalidRank = rankCount;
  const ranks = createTransientView(graph, `${id}-ranks`, 'uint32', cellCount);
  const votes = createTransientView(graph, `${id}-votes`, 'uint32', cellCount);
  // Components are mean, population spread, Gaussian CRPS and absolute prediction error.
  const moments = createTransientView(graph, `${id}-moments`, 'float32', cellCount * 4);
  const allRankCounts = createTransientView(graph, `${id}-rank-counts`, 'uint32', rankCount + 1);
  const spreadKeys = createTransientView(graph, `${id}-spread-keys`, 'uint32', cellCount);
  const probabilityKeys = createTransientView(graph, `${id}-probability-keys`, 'uint32', cellCount);
  const spreadEdges = createTransientView(graph, `${id}-spread-edges`, 'float32', spreadBinCount);
  const spreadScales = createTransientView(
    graph,
    `${id}-spread-scales`,
    'uint32',
    2 * spreadBinCount
  );
  const contributions = createTransientView(graph, `${id}-contributions`, 'float32', cellCount * 4);
  // The vectors do not escape the contributor. Published gather supports word-aligned strides.
  const contribution = (component: number) =>
    graph.createDataView(contributions.buffer, {
      format: 'float32',
      length: cellCount,
      byteOffset: component * 4,
      byteStride: 16
    });

  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-cells`,
      operation: OPERATION,
      variant: 'cells',
      bindings: [
        {name: 'ensemble', view: ensemble, type: 'u32', access: 'read'},
        {name: 'observations', view: observations, type: 'u32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        ...(mask ? [{name: 'mask', view: mask, type: 'u32', access: 'read'} as const] : []),
        {name: 'ranks', view: ranks, type: 'u32', access: 'read_write'},
        {name: 'votes', view: votes, type: 'u32', access: 'read_write'},
        {name: 'moments', view: moments, type: 'f32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: `
${ERFC_VALUE_WGSL}
${ENSEMBLE_RELIABILITY_SETTINGS_WGSL}
const MEMBER_COUNT: u32 = ${memberCount}u;
const CELL_COUNT: u32 = ${cellCount}u;
const INVALID_RANK: u32 = ${invalidRank}u;
const RANK_TIE_PURPOSE: u32 = ${ENSEMBLE_RELIABILITY_RANK_TIE_PURPOSE}u;
${ENSEMBLE_RELIABILITY_CELL_WGSL}
fn writeReliabilityMoments(row: u32, values: vec4<f32>) {
  let base = momentsOffset + row * 4u;
  moments[base] = values.x;
  moments[base + 1u] = values.y;
  moments[base + 2u] = values.z;
  moments[base + 3u] = values.w;
}

fn getReliabilitySpread(cell: u32, minimumKey: u32, maximumKey: u32) -> f32 {
  let anchor = decodeOrderedKey(minimumKey);
  let scale = decodeOrderedKey(maximumKey) - anchor;
  if (scale == 0.0) { return 0.0; }

  // Use the same anchor and scale for every permutation. Sum both passes on the exact
  // float32 grid so that rounding in the reduction cannot move a cell across a bin edge.
  var total: ReliabilityTotal;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let value = bitcast<f32>(ensemble[ensembleOffset + member * CELL_COUNT + cell]);
    let centered = (value - anchor) / scale;
    addReliabilityValue(&total, bitcast<u32>(centered), 1i);
  }
  let normalizedMean = getReliabilityAverage(&total);
  total = ReliabilityTotal();
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let value = bitcast<f32>(ensemble[ensembleOffset + member * CELL_COUNT + cell]);
    let difference = (value - anchor) / scale - normalizedMean;
    addReliabilityValue(&total, bitcast<u32>(difference * difference), 1i);
  }
  return sqrt(getReliabilityAverage(&total)) * scale;
}`,
      body: `
  ranks[ranksOffset + index] = 0xffffffffu;
  votes[votesOffset + index] = 0u;
  writeReliabilityMoments(index, vec4<f32>(0.0));
  ${mask ? 'if (mask[maskOffset + index] == 0u) { return; }' : ''}
  if (!validReliabilitySettings(parameters[parametersOffset], parameters[parametersOffset + 1u],
      parameters[parametersOffset + 2u])) { return; }
  let observed = observations[observationsOffset + index];
  if (!validReliabilityValue(observed)) {
    ranks[ranksOffset + index] = INVALID_RANK;
    return;
  }
  let observedKey = getReliabilityValueKey(observed);
  let thresholdKey = getReliabilityValueKey(parameters[parametersOffset]);
  var below = 0u;
  var tied = 0u;
  var exceedances = 0u;
  var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  var memberTotal: ReliabilityTotal;
  for (var member = 0u; member < MEMBER_COUNT; member++) {
    let value = ensemble[ensembleOffset + member * CELL_COUNT + index];
    if (!validReliabilityValue(value)) {
      ranks[ranksOffset + index] = INVALID_RANK;
      return;
    }
    let valueKey = getReliabilityValueKey(value);
    below += u32(valueKey < observedKey);
    tied += u32(valueKey == observedKey);
    exceedances += u32(valueKey > thresholdKey);
    minimumKey = min(minimumKey, valueKey);
    maximumKey = max(maximumKey, valueKey);
    addReliabilityValue(&memberTotal, value, 1i);
  }
  let rank = getReliabilityRank(index, parameters[parametersOffset + 3u], below, tied);
  if (rank == INVALID_RANK) {
    ranks[ranksOffset + index] = INVALID_RANK;
    return;
  }
  let mean = getReliabilityAverage(&memberTotal);
  addReliabilityValue(&memberTotal, observed, -i32(MEMBER_COUNT));
  let error = abs(getReliabilityAverage(&memberTotal));
  let spread = getReliabilitySpread(index, minimumKey, maximumKey);
  ranks[ranksOffset + index] = rank;
  votes[votesOffset + index] = exceedances | (u32(observedKey > thresholdKey) << 31u);
  writeReliabilityMoments(index,
    vec4<f32>(mean, spread, getGaussianCRPS(error, spread), error)); `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-empirical-crps`,
      operation: OPERATION,
      variant: 'empirical-crps',
      bindings: [
        {name: 'ensemble', view: ensemble, type: 'u32', access: 'read'},
        {name: 'observations', view: observations, type: 'u32', access: 'read'},
        {name: 'ranks', view: ranks, type: 'u32', access: 'read'},
        {name: 'empiricalCRPS', view: output.empiricalCRPS, type: 'f32', access: 'read_write'}
      ],
      workgroupSize: CRPS_LANES,
      invocationCount: cellCount * CRPS_LANES,
      guardIndex: false,
      declarations: `
${GET_NAN_WGSL}
${ENSEMBLE_RELIABILITY_ORDER_WGSL}
${ENSEMBLE_RELIABILITY_TOTAL_WGSL}
const CELL_COUNT: u32 = ${cellCount}u;
const MEMBER_COUNT: u32 = ${memberCount}u;
var<workgroup> memberWords: array<u32, MEMBER_COUNT>;
var<workgroup> scoreTotals: array<ReliabilityTotal, ${CRPS_LANES}>;
`,
      body: `
  let cell = index / ${CRPS_LANES}u;
  let lane = localInvocationIndex;
  var observationRank = 0xffffffffu;
  if (cell < CELL_COUNT) { observationRank = ranks[ranksOffset + cell]; }
  let valid = observationRank <= MEMBER_COUNT;
  if (valid) {
    for (var member = lane; member < MEMBER_COUNT; member += ${CRPS_LANES}u) {
      memberWords[member] = ensemble[ensembleOffset + member * CELL_COUNT + cell];
    }
  }
  workgroupBarrier();
  var total: ReliabilityTotal;
  if (valid) {
    for (var member = lane; member < MEMBER_COUNT; member += ${CRPS_LANES}u) {
      let word = memberWords[member];
      let key = getReliabilityValueKey(word);
      var rank = 0u;
      for (var other = 0u; other < MEMBER_COUNT; other++) {
        let otherKey = getReliabilityValueKey(memberWords[other]);
        rank += u32(otherKey < key || (otherKey == key && other < member));
      }
      // In the squared-CDF integral, the left interval's width adds its weight to
      // this breakpoint and the right interval subtracts its weight. The difference
      // of consecutive squared integer counts gives an odd weight for each member.
      // The observation can occupy any position among tied members: their gaps are zero.
      let weight = select(2i * i32(MEMBER_COUNT - rank) - 1i, -2i * i32(rank) - 1i,
        rank < observationRank);
      addReliabilityValue(&total, word, weight);
    }
    if (lane == 0u) {
      let weight = i32(MEMBER_COUNT) * (2i * i32(observationRank) - i32(MEMBER_COUNT));
      addReliabilityValue(&total, observations[observationsOffset + cell], weight);
    }
  }
  scoreTotals[lane] = total;
  workgroupBarrier();
  for (var stride = ${CRPS_LANES / 2}u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      for (var limb = 0u; limb < RELIABILITY_LIMB_COUNT; limb++) {
        scoreTotals[lane][limb] += scoreTotals[lane + stride][limb];
      }
    }
    workgroupBarrier();
  }
  if (lane == 0u && cell < CELL_COUNT) {
    var score = getNaN();
    if (valid) {
      var numerator = scoreTotals[0];
      score = getReliabilityQuotient(&numerator, f32(MEMBER_COUNT * MEMBER_COUNT));
    }
    empiricalCRPS[empiricalCRPSOffset + cell] = score;
  } `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-cells`,
      operation: OPERATION,
      variant: 'publish-cells',
      bindings: [
        {name: 'ranks', view: ranks, type: 'u32', access: 'read'},
        {name: 'moments', view: moments, type: 'f32', access: 'read'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        {name: 'mean', view: output.mean, type: 'f32', access: 'read_write'},
        {name: 'spread', view: output.standardDeviation, type: 'f32', access: 'read_write'},
        {name: 'gaussianCRPS', view: output.gaussianCRPS, type: 'f32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: GET_NAN_WGSL,
      body: `
  let valid = ranks[ranksOffset + index] < ${rankCount}u;
  let momentBase = momentsOffset + index * 4u;
  let missing = getNaN();
  validity[validityOffset + index] = u32(valid);
  mean[meanOffset + index] = select(missing, moments[momentBase], valid);
  spread[spreadOffset + index] = select(missing, moments[momentBase + 1u], valid);
  gaussianCRPS[gaussianCRPSOffset + index] = select(missing, moments[momentBase + 2u], valid); `
    }),
    ...new GPUHistogram({
      id: `${id}-rank-histogram`,
      input: ranks,
      domain: [0, invalidRank],
      output: allRankCounts
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-spread-bins`,
      operation: OPERATION,
      variant: 'prepare-spread-bins',
      bindings: [
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'spreadEdges', view: spreadEdges, type: 'f32', access: 'read_write'},
        {name: 'spreadScales', view: spreadScales, type: 'u32', access: 'read_write'}
      ],
      invocationCount: spreadBinCount,
      declarations: ENSEMBLE_RELIABILITY_SETTINGS_WGSL,
      body: `
  let width = bitcast<f32>(parameters[parametersOffset + 1u]);
  var edge = 0.0;
  if (validReliabilitySettings(parameters[parametersOffset], parameters[parametersOffset + 1u],
      parameters[parametersOffset + 2u])) {
    edge = f32(index) * width;
  }
  spreadEdges[spreadEdgesOffset + index] = edge;
  spreadScales[spreadScalesOffset + index * 2u] = 0u;
  spreadScales[spreadScalesOffset + index * 2u + 1u] = 0u; `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-classify-bins`,
      operation: OPERATION,
      variant: 'classify-bins',
      bindings: [
        {name: 'ranks', view: ranks, type: 'u32', access: 'read'},
        {name: 'votes', view: votes, type: 'u32', access: 'read'},
        {name: 'moments', view: moments, type: 'f32', access: 'read'},
        {name: 'spreadEdges', view: spreadEdges, type: 'f32', access: 'read'},
        {name: 'spreadScales', view: spreadScales, type: 'atomic<u32>', access: 'read_write'},
        {name: 'spreadKeys', view: spreadKeys, type: 'u32', access: 'read_write'},
        {name: 'probabilityKeys', view: probabilityKeys, type: 'u32', access: 'read_write'},
        {name: 'contributions', view: contributions, type: 'f32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: getBinarySearchWGSL('spreadEdges', 'f32'),
      body: `
  let contributionBase = contributionsOffset + index * 4u;
  if (ranks[ranksOffset + index] >= ${rankCount}u) {
    spreadKeys[spreadKeysOffset + index] = 0xffffffffu;
    probabilityKeys[probabilityKeysOffset + index] = 0xffffffffu;
    contributions[contributionBase] = 0.0;
    contributions[contributionBase + 1u] = 0.0;
    contributions[contributionBase + 2u] = 0.0;
    contributions[contributionBase + 3u] = 0.0;
    return;
  }
  let momentBase = momentsOffset + index * 4u;
  let spread = moments[momentBase + 1u];
  let error = moments[momentBase + 3u];
  let spreadBin = upperBoundSpreadEdges(1u, ${spreadBinCount}u, spread) - 1u;
  let vote = votes[votesOffset + index];
  let exceedances = vote & 0x7fffffffu;
  let probabilityBin = min(${probabilityBinCount - 1}u, exceedances * ${probabilityBinCount}u / ${memberCount}u);
  // On nonnegative floats, unsigned bit order preserves the exact maxima independent of scheduling.
  atomicMax(&spreadScales[spreadScalesOffset + spreadBin * 2u], bitcast<u32>(abs(spread)));
  atomicMax(&spreadScales[spreadScalesOffset + spreadBin * 2u + 1u], bitcast<u32>(error));
  spreadKeys[spreadKeysOffset + index] = spreadBin;
  probabilityKeys[probabilityKeysOffset + index] = probabilityBin;
  contributions[contributionBase] = spread;
  contributions[contributionBase + 1u] = error;
  contributions[contributionBase + 2u] = f32(exceedances) / f32(${memberCount}u);
  contributions[contributionBase + 3u] = f32(vote >> 31u); `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-scale-spread-terms`,
      operation: OPERATION,
      variant: 'scale-spread-terms',
      bindings: [
        {name: 'spreadKeys', view: spreadKeys, type: 'u32', access: 'read'},
        {name: 'spreadScales', view: spreadScales, type: 'u32', access: 'read'},
        {name: 'contributions', view: contributions, type: 'f32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: `
fn getScaledSquare(value: f32, scaleWord: u32) -> f32 {
  let scale = bitcast<f32>(scaleWord);
  if (scale == 0.0) { return 0.0; }
  let ratio = value / scale;
  return ratio * ratio;
}`,
      body: `
  let bin = spreadKeys[spreadKeysOffset + index];
  if (bin >= ${spreadBinCount}u) { return; }
  let scaleBase = spreadScalesOffset + bin * 2u;
  let contributionBase = contributionsOffset + index * 4u;
  contributions[contributionBase] =
    getScaledSquare(contributions[contributionBase], spreadScales[scaleBase]);
  contributions[contributionBase + 1u] =
    getScaledSquare(contributions[contributionBase + 1u], spreadScales[scaleBase + 1u]); `
    })
  ];

  nodes.push(
    ...getDiagramNodes(
      graph,
      `${id}-spread-skill`,
      spreadKeys,
      output.spreadSkill.cellCount,
      contribution(0),
      contribution(1),
      output.spreadSkill.rootMeanSquareSpread,
      output.spreadSkill.rootMeanSquaredError,
      spreadScales
    ),
    ...getDiagramNodes(
      graph,
      `${id}-reliability`,
      probabilityKeys,
      output.reliability.cellCount,
      contribution(2),
      contribution(3),
      output.reliability.meanProbability,
      output.reliability.observedFrequency
    )
  );

  // The final private histogram bin holds rejected observations.
  const verdictWords = createTransientView(graph, `${id}-verdict-words`, 'uint32', 4);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-rank-test`,
      operation: OPERATION,
      variant: 'rank-test',
      bindings: [
        {name: 'rankCounts', view: allRankCounts, type: 'u32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'rankHistogram', view: output.rankHistogram, type: 'u32', access: 'read_write'},
        {name: 'verdictWords', view: verdictWords, type: 'u32', access: 'read_write'},
        {
          name: 'chiSquareStatistic',
          view: output.chiSquareStatistic,
          type: 'f32',
          access: 'read_write'
        },
        {name: 'pValue', view: output.pValue, type: 'f32', access: 'read_write'}
      ],
      // One lane per rank, padded to the shared workgroup tree size. All lanes reach the barriers.
      workgroupSize: SEGMENT_WORKGROUP_SIZE,
      invocationCount: SEGMENT_WORKGROUP_SIZE,
      guardIndex: false,
      declarations: `
${GET_NAN_WGSL}
${IS_NAN_BITS_WGSL}
${GPU_UPPER_INCOMPLETE_GAMMA_WGSL}
${ENSEMBLE_RELIABILITY_SETTINGS_WGSL}
${SEGMENT_PARTIAL_SUMS_WGSL}
var<workgroup> rankStatistics: array<vec4<f32>, ${SEGMENT_WORKGROUP_SIZE}>;
const RANK_COUNT: u32 = ${rankCount}u;
const MEMBER_COUNT: f32 = ${memberCount}.0;
const MINIMUM_EXPECTED_COUNT: f32 = ${MINIMUM_ENSEMBLE_RELIABILITY_EXPECTED_COUNT}.0;`,
      body: `
  let rank = localInvocationIndex;
  var frequency = 0u;
  if (rank < RANK_COUNT) {
    frequency = rankCounts[rankCountsOffset + rank];
    rankHistogram[rankHistogramOffset + rank] = frequency;
  }
  // Counts and all tree partials are exact in f32 under the maximum cell count.
  let partialSum = f32(frequency);
  ${getSegmentTreeSumWGSL()}
  let count = u32(partialSums[0]);
  let expected = f32(count) / f32(RANK_COUNT);
  var terms = vec4<f32>(0.0);
  let uniformRankVariance = MEMBER_COUNT * (MEMBER_COUNT + 2.0) / 12.0;
  if (rank < RANK_COUNT) {
    // The centered quadratic weights sum to zero and are orthogonal to a linear rank tilt.
    let centeredRank = f32(rank) - 0.5 * MEMBER_COUNT;
    let weight = centeredRank * centeredRank - uniformRankVariance;
    let deviation = f32(frequency) - expected;
    terms = vec4<f32>(deviation * deviation, weight * deviation, weight * weight,
      centeredRank * deviation);
  }
  rankStatistics[rank] = terms;
  workgroupBarrier();
  for (var stride = ${SEGMENT_WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
    if (rank < stride) {
      rankStatistics[rank] += rankStatistics[rank + stride];
    }
    workgroupBarrier();
  }
  if (rank != 0u) { return; }
  let invalidCount = rankCounts[rankCountsOffset + RANK_COUNT];
  let validSettings = validReliabilitySettings(parameters[parametersOffset],
    parameters[parametersOffset + 1u], parameters[parametersOffset + 2u]);
  var verdict = ${ENSEMBLE_RELIABILITY_VERDICT.insufficientData}u;
  var statistic = getNaN();
  var probability = getNaN();
  if (!validSettings) {
    verdict = ${ENSEMBLE_RELIABILITY_VERDICT.invalidParameters}u;
  } else if (count > 0u) {
    let summary = rankStatistics[0];
    statistic = summary.x / expected;
    if (count >= RANK_COUNT * u32(MINIMUM_EXPECTED_COUNT)) {
      probability = getChiSquareSurvivalValue(statistic, MEMBER_COUNT);
      let significance = bitcast<f32>(parameters[parametersOffset + 2u]);
      verdict = ${ENSEMBLE_RELIABILITY_VERDICT.calibrated}u;
      if (probability < significance) {
        let contrastStatistic = summary.y * summary.y / (expected * summary.z);
        let contrastProbability = getChiSquareSurvivalValue(contrastStatistic, 1.0);
        let linearStatistic = summary.w * summary.w / (f32(count) * uniformRankVariance);
        let linearProbability = getChiSquareSurvivalValue(linearStatistic, 1.0);
        verdict = ${ENSEMBLE_RELIABILITY_VERDICT.otherMiscalibration}u;
        if (contrastProbability < significance && linearProbability >= significance) {
          verdict = select(${ENSEMBLE_RELIABILITY_VERDICT.overDispersed}u,
            ${ENSEMBLE_RELIABILITY_VERDICT.underDispersed}u, summary.y > 0.0);
        }
      }
    }
  }
  chiSquareStatistic[chiSquareStatisticOffset] = statistic;
  pValue[pValueOffset] = probability;
  verdictWords[verdictWordsOffset] = verdict;
  verdictWords[verdictWordsOffset + 1u] = u32(validSettings && invalidCount == 0u);
  verdictWords[verdictWordsOffset + 2u] = count;
  verdictWords[verdictWordsOffset + 3u] = invalidCount; `
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'publish-status',
      bindings: [
        {name: 'verdictWords', view: verdictWords, type: 'u32', access: 'read'},
        {name: 'verdict', view: output.status.verdict, type: 'u32', access: 'read_write'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {name: 'validCount', view: output.status.validCount, type: 'u32', access: 'read_write'},
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        }
      ],
      invocationCount: 1,
      body: `
  verdict[verdictOffset] = verdictWords[verdictWordsOffset];
  complete[completeOffset] = verdictWords[verdictWordsOffset + 1u];
  validCount[validCountOffset] = verdictWords[verdictWordsOffset + 2u];
  invalidCount[invalidCountOffset] = verdictWords[verdictWordsOffset + 3u];
  approximation[approximationOffset] = 1u; `
    })
  );
  return nodes;
}

function getDiagramNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  keys: GraphDataView<'uint32'>,
  counts: GraphDataView<'uint32'>,
  firstContribution: GraphDataView<'float32'>,
  secondContribution: GraphDataView<'float32'>,
  firstOutput: GraphDataView<'float32'>,
  secondOutput: GraphDataView<'float32'>,
  scales?: GraphDataView<'uint32'>
): readonly GPUCommandNode<Parameters>[] {
  const binCount = counts.length;
  const histogram = createTransientView(graph, `${id}-histogram`, 'uint32', binCount);
  const firstSums = createTransientView(graph, `${id}-first-sums`, 'float32', binCount);
  const secondSums = createTransientView(graph, `${id}-second-sums`, 'float32', binCount);
  return [
    ...new GPUHistogram({
      id: `${id}-counts`,
      input: keys,
      // A singleton still needs a non-degenerate integer domain. All admitted keys are zero.
      domain: [0, Math.max(1, binCount - 1)],
      output: histogram
    }).getCommandNodes(graph),
    ...getSortedSegmentSumNodes(graph, {
      id,
      operation: OPERATION,
      segmentCount: binCount,
      segmentKeys: keys,
      reductions: [
        {name: 'first', contributions: firstContribution, output: firstSums},
        {name: 'second', contributions: secondContribution, output: secondSums}
      ]
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      variant: scales ? 'spread-skill' : 'reliability',
      bindings: [
        {name: 'histogram', view: histogram, type: 'u32', access: 'read'},
        {name: 'firstSums', view: firstSums, type: 'f32', access: 'read'},
        {name: 'secondSums', view: secondSums, type: 'f32', access: 'read'},
        ...(scales ? [{name: 'scales', view: scales, type: 'u32', access: 'read'} as const] : []),
        {name: 'counts', view: counts, type: 'u32', access: 'read_write'},
        {name: 'firstOutput', view: firstOutput, type: 'f32', access: 'read_write'},
        {name: 'secondOutput', view: secondOutput, type: 'f32', access: 'read_write'}
      ],
      invocationCount: binCount,
      declarations: GET_NAN_WGSL,
      body: `
  let count = histogram[histogramOffset + index];
  counts[countsOffset + index] = count;
  if (count == 0u) {
    firstOutput[firstOutputOffset + index] = getNaN();
    secondOutput[secondOutputOffset + index] = getNaN();
    return;
  }
  let firstMean = firstSums[firstSumsOffset + index] / f32(count);
  let secondMean = secondSums[secondSumsOffset + index] / f32(count);
  ${
    scales
      ? `
  let scaleBase = scalesOffset + index * 2u;
  firstOutput[firstOutputOffset + index] = sqrt(firstMean) * bitcast<f32>(scales[scaleBase]);
  secondOutput[secondOutputOffset + index] = sqrt(secondMean) * bitcast<f32>(scales[scaleBase + 1u]);
  `
      : `
  firstOutput[firstOutputOffset + index] = firstMean;
  secondOutput[secondOutputOffset + index] = secondMean;
  `
  }`
    })
  ];
}
