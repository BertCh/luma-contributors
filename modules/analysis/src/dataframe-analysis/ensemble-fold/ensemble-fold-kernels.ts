// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandNode, GraphDataView} from '@luma.gl/graph/gpu-core';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createPreflightedWGSLKernelNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  ENSEMBLE_FOLD_CONTROL_WORD_COUNT,
  ENSEMBLE_FOLD_MOMENT_WORD_COUNT,
  ENSEMBLE_FOLD_OPERATION,
  ENSEMBLE_FOLD_PERCENTILE_DENOMINATOR,
  ENSEMBLE_PARAMETER_WORD,
  MAXIMUM_QUANTIZED_VALUE,
  type resolveEnsembleFoldConfiguration
} from './ensemble-fold-parameters';
import type {
  EnsembleFoldPhase,
  GPUEnsembleFoldOutput,
  GPUEnsembleFoldState
} from './gpu-ensemble-fold';

type Configuration = ReturnType<typeof resolveEnsembleFoldConfiguration>;
type Finalize = Extract<EnsembleFoldPhase, {phase: 'finalize'}>;

const CONTROL_SCENARIO_COUNT = 0;
const CONTROL_ITERATION_LIMIT_REACHED = 1;
const CONTROL_COVERAGE_LOSS = 2;

const MOMENT_LAYOUT = /* wgsl */ `
const MOMENT_WORD_COUNT = ${ENSEMBLE_FOLD_MOMENT_WORD_COUNT}u;
const VALID_COUNT_WORD = 0u;
const SUM_WORD = 1u;
const SQUARED_SUM_LOW_WORD = 2u;
const SQUARED_SUM_HIGH_WORD = 3u;
const MINIMUM_WORD = 4u;
const MAXIMUM_WORD = 5u;
const COVERAGE_WORD = 6u;
const HISTOGRAM_LOSS = 1u;
const MOMENT_LOSS = 2u;
`;

// Keep sample ordering and publication in integer storage, including signed subnormal encodings.
const ENSEMBLE_FLOAT_WORDS = /* wgsl */ `
const MISSING_VALUE_BITS = 0x7fc00000u;
fn getEnsembleValueKey(bits: u32) -> u32 {
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn getEnsembleValueBits(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}
`;

const RESTORE_HISTOGRAM_KEY = /* wgsl */ `
fn restoreHistogramKey(normalized: f32, scaleExponent: i32) -> u32 {
  let bits = bitcast<u32>(normalized);
  let normalizedExponent = i32((bits >> 23u) & 255u);
  if (normalizedExponent == 0) { return 0x80000000u; }

  let scaledExponent = normalizedExponent + scaleExponent;
  let fractionBits = bits & 0x7fffffu;
  var magnitudeBits = 0u;
  if (scaledExponent >= 255) {
    // The caller clamps this key back to finite observed extrema without float arithmetic.
    magnitudeBits = 0x7f800000u;
  } else if (scaledExponent > 0) {
    magnitudeBits = (u32(scaledExponent) << 23u) | fractionBits;
  } else if (scaledExponent >= -22) {
    // Restore subnormal output by bits. Truncation costs less than one subnormal ulp.
    magnitudeBits = (0x800000u | fractionBits) >> u32(1 - scaledExponent);
  }
  return getEnsembleValueKey((bits & 0x80000000u) | magnitudeBits);
}
`;

export function getEnsembleFoldNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: Configuration,
  state: GPUEnsembleFoldState,
  phase: EnsembleFoldPhase
): readonly GPUCommandNode<Parameters>[] {
  switch (phase.phase) {
    case 'reset':
      return [createResetNode(graph, id, configuration, state, phase.parameters)];
    case 'fold':
      return createFoldNodes(graph, id, configuration, state, phase);
    case 'finalize': {
      const nodes = [
        createExtremaNode(graph, id, configuration, state, phase.output),
        createMomentsNode(graph, id, configuration, state, phase.output)
      ];
      if (state.exceedanceCounts && phase.output.exceedanceProbability) {
        nodes.push(
          createProbabilityNode(
            graph,
            id,
            configuration,
            state,
            state.exceedanceCounts,
            phase.output.exceedanceProbability
          )
        );
      }
      if (phase.percentileParameters && phase.output.percentiles) {
        nodes.push(
          createPercentileNode(
            graph,
            id,
            configuration,
            state,
            phase.percentileParameters,
            phase.output.percentiles
          )
        );
      }
      nodes.push(createStatusNode(graph, id, state, phase));
      return nodes;
    }
  }
}

function createResetNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {lengths}: Configuration,
  state: GPUEnsembleFoldState,
  parameters: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'moments', view: state.moments, type: 'u32', access: 'read_write'},
    {name: 'histogram', view: state.histogram, type: 'u32', access: 'read_write'},
    {name: 'control', view: state.control, type: 'u32', access: 'read_write'},
    {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
    {name: 'ensembleParameters', view: state.parameters, type: 'u32', access: 'read_write'}
  ];
  if (state.exceedanceCounts) {
    bindings.push({
      name: 'exceedanceCounts',
      view: state.exceedanceCounts,
      type: 'u32',
      access: 'read_write'
    });
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-reset`,
    operation: ENSEMBLE_FOLD_OPERATION,
    variant: 'reset',
    bindings,
    invocationCount: Math.max(
      lengths.moments,
      lengths.histogram,
      lengths.exceedanceCounts,
      lengths.parameters
    ),
    declarations: /* wgsl */ `
override MOMENT_COUNT: u32;
override HISTOGRAM_COUNT: u32;
override PARAMETER_WORD_COUNT: u32;
${state.exceedanceCounts ? 'override EXCEEDANCE_COUNT: u32;' : ''}`,
    constants: {
      MOMENT_COUNT: lengths.moments,
      HISTOGRAM_COUNT: lengths.histogram,
      PARAMETER_WORD_COUNT: lengths.parameters,
      ...(state.exceedanceCounts && {EXCEEDANCE_COUNT: lengths.exceedanceCounts})
    },
    body: /* wgsl */ `
  if (index < PARAMETER_WORD_COUNT) {
    ensembleParameters[ensembleParametersOffset + index] = parameters[parametersOffset + index];
  }
  if (index < MOMENT_COUNT) { moments[momentsOffset + index] = 0u; }
  if (index < HISTOGRAM_COUNT) { histogram[histogramOffset + index] = 0u; }
  ${state.exceedanceCounts ? 'if (index < EXCEEDANCE_COUNT) { exceedanceCounts[exceedanceCountsOffset + index] = 0u; }' : ''}
  if (index < ${ENSEMBLE_FOLD_CONTROL_WORD_COUNT}u) { control[controlOffset + index] = 0u; }
`
  });
}

function createFoldNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: Configuration,
  state: GPUEnsembleFoldState,
  {values, mask}: Extract<EnsembleFoldPhase, {phase: 'fold'}>
): GPUCommandNode<Parameters>[] {
  const {cellCount, binCount, thresholdCount} = configuration;
  const bindings: WGSLKernelBinding[] = [
    {name: 'values', view: values, type: 'u32', access: 'read'},
    {name: 'ensembleParameters', view: state.parameters, type: 'u32', access: 'read'},
    {name: 'moments', view: state.moments, type: 'u32', access: 'read_write'},
    {name: 'histogram', view: state.histogram, type: 'u32', access: 'read_write'},
    {name: 'control', view: state.control, type: 'atomic<u32>', access: 'read_write'}
  ];
  if (mask) bindings.push({name: 'mask', view: mask, type: 'u32', access: 'read'});
  if (state.exceedanceCounts) {
    bindings.push({
      name: 'exceedanceCounts',
      view: state.exceedanceCounts,
      type: 'u32',
      access: 'read_write'
    });
  }
  const foldKernel = {
    id: `${id}-fold`,
    operation: ENSEMBLE_FOLD_OPERATION,
    bindings,
    invocationCount: cellCount
  };
  const preflight = preflightWGSLKernelNode(graph, foldKernel);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-accepted-scenario`,
    operation: ENSEMBLE_FOLD_OPERATION,
    shapes: [[cellCount, preflight.workgroupSize]]
  });
  const reserve = createWGSLKernelNode(graph, {
    id: `${id}-reserve`,
    operation: ENSEMBLE_FOLD_OPERATION,
    variant: 'reserve-scenario',
    bindings: [
      {name: 'control', view: state.control, type: 'u32', access: 'read_write'},
      gate.binding
    ],
    invocationCount: 1,
    declarations: 'override MAXIMUM_ITERATIONS: u32;',
    constants: {MAXIMUM_ITERATIONS: configuration.maximumIterations},
    body: /* wgsl */ `
  let countAddress = controlOffset + ${CONTROL_SCENARIO_COUNT}u;
  let scenarioCount = control[countAddress];
  if (scenarioCount >= MAXIMUM_ITERATIONS) {
    control[controlOffset + ${CONTROL_ITERATION_LIMIT_REACHED}u] = 1u;
    ${gate.disarmWGSL}
    return;
  }
  control[countAddress] = scenarioCount + 1u;
  ${gate.armWGSL}
`
  });
  const fold = createPreflightedWGSLKernelNode(
    graph,
    {
      ...foldKernel,
      variant: 'fold-scenario',
      ...gate.getGate(0),
      declarations: /* wgsl */ `
${MOMENT_LAYOUT}
${UINT64_WGSL}
${FIXED_POINT_WGSL}
${ENSEMBLE_FLOAT_WORDS}
${getBinarySearchWGSL('ensembleParameters', 'u32', 'HistogramEdge')}
const BIN_COUNT = ${binCount}u;
const THRESHOLD_COUNT = ${thresholdCount}u;
const HISTOGRAM_EDGE_WORD = ${ENSEMBLE_PARAMETER_WORD.histogramEdges}u;
const MAXIMUM_QUANTIZED_VALUE = ${MAXIMUM_QUANTIZED_VALUE}i;
`,
      body: /* wgsl */ `
  ${mask ? 'if (mask[maskOffset + index] == 0u) { return; }' : ''}
  let valueBits = values[valuesOffset + index];
  if ((valueBits & 0x7f800000u) == 0x7f800000u) { return; }
  let key = getEnsembleValueKey(valueBits);

  let base = momentsOffset + index * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  moments[base + VALID_COUNT_WORD] = count + 1u;
  moments[base + MINIMUM_WORD] = select(min(moments[base + MINIMUM_WORD], key), key, count == 0u);
  moments[base + MAXIMUM_WORD] = max(moments[base + MAXIMUM_WORD], key);
  let priorLoss = moments[base + COVERAGE_WORD];
  var coverageLoss = priorLoss;

  let minimumMomentKey = ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.momentMinimumKey}u];
  let maximumMomentKey = ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.momentMaximumKey}u];
  if (key >= minimumMomentKey && key <= maximumMomentKey) {
    let origin = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.momentOrigin}u]);
    let unitBits = ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.momentUnit}u];
    let unitExponent = i32(unitBits >> 23u) - 127;
    // Decode the centered difference before scaling. The origin and input can each be too large
    // to scale separately, even when the centered difference fits the moment coverage.
    let centered = bitcast<f32>(valueBits) - origin;
    let quantized = clamp(bitcast<i32>(quantizeFixedPoint(centered, unitExponent).x),
      -MAXIMUM_QUANTIZED_VALUE, MAXIMUM_QUANTIZED_VALUE);
    let runningSum = bitcast<i32>(moments[base + SUM_WORD]) + quantized;
    let runningSquares = addUint64(
      vec2<u32>(moments[base + SQUARED_SUM_HIGH_WORD], moments[base + SQUARED_SUM_LOW_WORD]),
      vec2<u32>(0u, u32(quantized * quantized))
    );
    moments[base + SUM_WORD] = bitcast<u32>(runningSum);
    moments[base + SQUARED_SUM_LOW_WORD] = runningSquares.y;
    moments[base + SQUARED_SUM_HIGH_WORD] = runningSquares.x;
  } else {
    coverageLoss |= MOMENT_LOSS;
  }

  let histogramMinimumKey = ensembleParameters[ensembleParametersOffset + HISTOGRAM_EDGE_WORD];
  let histogramMaximumKey = ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.histogramMaximumKey}u];
  if (key >= histogramMinimumKey && key <= histogramMaximumKey) {
    let upperEdge = upperBoundHistogramEdge(HISTOGRAM_EDGE_WORD, HISTOGRAM_EDGE_WORD + BIN_COUNT, key);
    let bin = upperEdge - HISTOGRAM_EDGE_WORD - 1u;
    histogram[histogramOffset + index * BIN_COUNT + bin] += 1u;
  } else {
    coverageLoss |= HISTOGRAM_LOSS;
  }

  if (coverageLoss != priorLoss) {
    moments[base + COVERAGE_WORD] = coverageLoss;
    atomicOr(&control[controlOffset + ${CONTROL_COVERAGE_LOSS}u], coverageLoss);
  }
  ${
    state.exceedanceCounts
      ? /* wgsl */ `
  for (var threshold = 0u; threshold < THRESHOLD_COUNT; threshold += 1u) {
    let thresholdKey = ensembleParameters[ensembleParametersOffset + HISTOGRAM_EDGE_WORD + BIN_COUNT + threshold];
    if (key > thresholdKey) {
      let thresholdAddress = exceedanceCountsOffset + index * THRESHOLD_COUNT + threshold;
      exceedanceCounts[thresholdAddress] += 1u;
    }
  }`
      : ''
  }
`
    },
    preflight
  );
  return [reserve, fold];
}

function createExtremaNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: Configuration,
  state: GPUEnsembleFoldState,
  output: GPUEnsembleFoldOutput
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-extrema`,
    operation: ENSEMBLE_FOLD_OPERATION,
    variant: 'publish-extrema',
    bindings: [
      {name: 'moments', view: state.moments, type: 'u32', access: 'read'},
      {name: 'validCount', view: output.validCount, type: 'u32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
      {name: 'minimum', view: output.minimum, type: 'u32', access: 'read_write'},
      {name: 'maximum', view: output.maximum, type: 'u32', access: 'read_write'}
    ],
    invocationCount: configuration.cellCount,
    declarations: `${MOMENT_LAYOUT}${ENSEMBLE_FLOAT_WORDS}`,
    body: /* wgsl */ `
  let base = momentsOffset + index * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  validCount[validCountOffset + index] = count;
  validity[validityOffset + index] = select(0u, 1u, count != 0u);
  minimum[minimumOffset + index] = select(MISSING_VALUE_BITS, getEnsembleValueBits(moments[base + MINIMUM_WORD]), count != 0u);
  maximum[maximumOffset + index] = select(MISSING_VALUE_BITS, getEnsembleValueBits(moments[base + MAXIMUM_WORD]), count != 0u);
`
  });
}

function createMomentsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: Configuration,
  state: GPUEnsembleFoldState,
  output: GPUEnsembleFoldOutput
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-moments`,
    operation: ENSEMBLE_FOLD_OPERATION,
    variant: 'publish-moments',
    bindings: [
      {name: 'moments', view: state.moments, type: 'u32', access: 'read'},
      {name: 'ensembleParameters', view: state.parameters, type: 'u32', access: 'read'},
      {name: 'mean', view: output.mean, type: 'f32', access: 'read_write'},
      {name: 'variance', view: output.variance, type: 'f32', access: 'read_write'},
      {name: 'standardDeviation', view: output.standardDeviation, type: 'f32', access: 'read_write'}
    ],
    invocationCount: configuration.cellCount,
    declarations: `${MOMENT_LAYOUT}${UINT64_WGSL}${GET_NAN_WGSL}`,
    body: /* wgsl */ `
  let base = momentsOffset + index * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  if (count == 0u || (moments[base + COVERAGE_WORD] & MOMENT_LOSS) != 0u) {
    let missing = getNaN();
    mean[meanOffset + index] = missing;
    variance[varianceOffset + index] = missing;
    standardDeviation[standardDeviationOffset + index] = missing;
    return;
  }
  let runningSum = bitcast<i32>(moments[base + SUM_WORD]);
  let runningSquares = vec2<u32>(moments[base + SQUARED_SUM_HIGH_WORD], moments[base + SQUARED_SUM_LOW_WORD]);
  let sumMagnitude = u32(abs(runningSum));
  // Subtract in integer space to preserve small variance on a large baseline.
  let numerator = subtractUint64(
    multiplyUint64ByUint32(runningSquares, count),
    multiplyUint32Wide(sumMagnitude, sumMagnitude)
  );
  let floatCount = f32(count);
  let varianceInUnits = uint64ToFloat(numerator) / (floatCount * floatCount);
  let origin = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.momentOrigin}u]);
  let unit = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.momentUnit}u]);
  mean[meanOffset + index] = origin + (f32(runningSum) / floatCount) * unit;
  variance[varianceOffset + index] = varianceInUnits * (unit * unit);
  standardDeviation[standardDeviationOffset + index] = sqrt(varianceInUnits) * unit;
`
  });
}

function createProbabilityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: Configuration,
  state: GPUEnsembleFoldState,
  exceedanceCounts: GraphDataView<'uint32'>,
  probability: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  const {cellCount, thresholdCount, lengths} = configuration;
  return createWGSLKernelNode(graph, {
    id: `${id}-probabilities`,
    operation: ENSEMBLE_FOLD_OPERATION,
    variant: 'publish-probabilities',
    bindings: [
      {name: 'moments', view: state.moments, type: 'u32', access: 'read'},
      {name: 'control', view: state.control, type: 'u32', access: 'read'},
      {name: 'exceedanceCounts', view: exceedanceCounts, type: 'u32', access: 'read'},
      {name: 'probability', view: probability, type: 'f32', access: 'read_write'}
    ],
    invocationCount: lengths.exceedanceCounts,
    declarations: `${MOMENT_LAYOUT}${GET_NAN_WGSL}
override CELL_COUNT: u32;
override THRESHOLD_COUNT: u32;`,
    constants: {CELL_COUNT: cellCount, THRESHOLD_COUNT: thresholdCount},
    body: /* wgsl */ `
  let cell = index % CELL_COUNT;
  let threshold = index / CELL_COUNT;
  if (moments[momentsOffset + cell * MOMENT_WORD_COUNT + VALID_COUNT_WORD] == 0u) {
    probability[probabilityOffset + index] = getNaN();
    return;
  }
  let count = exceedanceCounts[exceedanceCountsOffset + cell * THRESHOLD_COUNT + threshold];
  probability[probabilityOffset + index] = f32(count) / f32(control[controlOffset + ${CONTROL_SCENARIO_COUNT}u]);
`
  });
}

function createPercentileNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  configuration: Configuration,
  state: GPUEnsembleFoldState,
  percentileParameters: GraphDataView<'uint32'>,
  percentiles: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  const {cellCount, binCount} = configuration;
  return createWGSLKernelNode(graph, {
    id: `${id}-percentiles`,
    operation: ENSEMBLE_FOLD_OPERATION,
    variant: 'publish-percentiles',
    bindings: [
      {name: 'moments', view: state.moments, type: 'u32', access: 'read'},
      {name: 'histogram', view: state.histogram, type: 'u32', access: 'read'},
      {name: 'parameters', view: percentileParameters, type: 'u32', access: 'read'},
      {name: 'ensembleParameters', view: state.parameters, type: 'u32', access: 'read'},
      {name: 'percentiles', view: percentiles, type: 'u32', access: 'read_write'}
    ],
    invocationCount: cellCount * percentileParameters.length,
    declarations: /* wgsl */ `
${MOMENT_LAYOUT}
${UINT64_WGSL}
${ENSEMBLE_FLOAT_WORDS}
${RESTORE_HISTOGRAM_KEY}
override CELL_COUNT: u32;
override BIN_COUNT: u32;
const PERCENTILE_DENOMINATOR = ${ENSEMBLE_FOLD_PERCENTILE_DENOMINATOR}u;
`,
    constants: {CELL_COUNT: cellCount, BIN_COUNT: binCount},
    body: /* wgsl */ `
  let query = parameters[parametersOffset + index / CELL_COUNT];
  let cell = index % CELL_COUNT;
  let base = momentsOffset + cell * MOMENT_WORD_COUNT;
  let count = moments[base + VALID_COUNT_WORD];
  let destination = percentilesOffset + index;
  if (count == 0u || query > PERCENTILE_DENOMINATOR || (moments[base + COVERAGE_WORD] & HISTOGRAM_LOSS) != 0u) {
    percentiles[destination] = MISSING_VALUE_BITS;
    return;
  }
  let lowKey = moments[base + MINIMUM_WORD];
  let highKey = moments[base + MAXIMUM_WORD];
  if (query == 0u || lowKey == highKey) {
    percentiles[destination] = getEnsembleValueBits(lowKey);
    return;
  }
  if (query == PERCENTILE_DENOMINATOR) {
    percentiles[destination] = getEnsembleValueBits(highKey);
    return;
  }

  // NumPy's linear percentile interpolates adjacent zero-based order statistics.
  let rank = multiplyUint32Wide(query, count - 1u);
  let lowerRank = (rank.x << 8u) | (rank.y >> 24u);
  let fractionWord = rank.y & (PERCENTILE_DENOMINATOR - 1u);
  let upperRank = lowerRank + select(0u, 1u, fractionWord != 0u);
  var cumulative = 0u;
  var lowerBin = 0u;
  for (var bin = 0u; bin < BIN_COUNT; bin += 1u) {
    cumulative += histogram[histogramOffset + cell * BIN_COUNT + bin];
    if (cumulative <= lowerRank) { lowerBin = bin + 1u; }
    if (cumulative > upperRank) {
      let fraction = f32(fractionWord) * (1.0 / f32(PERCENTILE_DENOMINATOR));
      let binCoordinate = f32(lowerBin) + 0.5 + fraction * f32(bin - lowerBin);
      let normalizedMinimum = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.normalizedMinimum}u]);
      let normalizedBinWidth = bitcast<f32>(ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.normalizedBinWidth}u]);
      let scaleExponent = bitcast<i32>(ensembleParameters[ensembleParametersOffset + ${ENSEMBLE_PARAMETER_WORD.histogramScaleExponent}u]);
      // The bin coordinate and normalized reconstruction avoid underflow in the interpolation.
      let estimate = normalizedMinimum + binCoordinate * normalizedBinWidth;
      let key = clamp(restoreHistogramKey(estimate, scaleExponent), lowKey, highKey);
      percentiles[destination] = getEnsembleValueBits(key);
      return;
    }
  }
  percentiles[destination] = MISSING_VALUE_BITS;
`
  });
}

function createStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  state: GPUEnsembleFoldState,
  {output, percentileParameters}: Finalize
): GPUCommandNode<Parameters> {
  const {iterationCount, iterationLimitReached, complete, approximation} = output.status;
  const bindings: WGSLKernelBinding[] = [
    {name: 'control', view: state.control, type: 'u32', access: 'read'},
    {name: 'iterationCount', view: iterationCount, type: 'u32', access: 'read_write'},
    {name: 'iterationLimitReached', view: iterationLimitReached, type: 'u32', access: 'read_write'},
    {name: 'complete', view: complete, type: 'u32', access: 'read_write'},
    {name: 'approximation', view: approximation, type: 'u32', access: 'read_write'}
  ];
  if (percentileParameters) {
    bindings.push({name: 'parameters', view: percentileParameters, type: 'u32', access: 'read'});
  }
  // The query count is a validated graph shape (at most 16). Emit one check per parameter word.
  const validPercentiles = percentileParameters
    ? Array.from(
        {length: percentileParameters.length},
        (_, queryIndex) =>
          `parameters[parametersOffset + ${queryIndex}u] <= ${ENSEMBLE_FOLD_PERCENTILE_DENOMINATOR}u`
      ).join('\n    && ')
    : 'true';
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: ENSEMBLE_FOLD_OPERATION,
    variant: 'publish-status',
    bindings,
    invocationCount: 1,
    body: /* wgsl */ `
  let limitReached = control[controlOffset + ${CONTROL_ITERATION_LIMIT_REACHED}u];
  let isComplete = limitReached == 0u
    && control[controlOffset + ${CONTROL_COVERAGE_LOSS}u] == 0u
    && ${validPercentiles};
  iterationCount[iterationCountOffset] = control[controlOffset + ${CONTROL_SCENARIO_COUNT}u];
  iterationLimitReached[iterationLimitReachedOffset] = limitReached;
  complete[completeOffset] = select(0u, 1u, isComplete);
  approximation[approximationOffset] = 1u;
`
  });
}
