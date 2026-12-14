// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan, GPUScanUint64} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  getGPUAdamStepParameterValues,
  GPU_ADAM_STEP_PARAMETER_LENGTH
} from '../../analysis-core/kernels/adam-step-parameters';
import {GPUAdamStep} from '../../analysis-core/kernels/gpu-adam-step';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUVolumeSplatFitProps} from './gpu-volume-splat-fit';
import {
  VOLUME_DENSITY_WGSL,
  VOLUME_FIT_DRAW_WGSL,
  VOLUME_FIT_GAUSSIAN_WGSL,
  VOLUME_FIT_GRID_WGSL,
  VOLUME_FIT_IMPORTANCE_DRAW_WGSL,
  VOLUME_FIT_MODEL_WGSL,
  VOLUME_FIT_NORMALIZE_WGSL,
  VOLUME_FIT_PREDICTION_WGSL,
  VOLUME_FIT_TILE_WGSL,
  VOLUME_SETTINGS_WGSL,
  VOLUME_SPLAT_FIT_WEIGHTS_PER_SPLAT
} from './volume-fit-kernels';
import {
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE,
  VOLUME_SPLAT_FIT_IMPORTANCE_SCALE,
  VOLUME_SPLAT_FIT_INITIALIZATION_PHASE,
  VOLUME_SPLAT_FIT_MAXIMUM_SIGMA,
  VOLUME_SPLAT_FIT_MINIBATCH_PHASE,
  VOLUME_SPLAT_FIT_MINIMUM_SIGMA
} from './volume-fit-parameters';

const OPERATION = 'GPUVolumeSplatFit';
// Published inclusive scans and reductions do not expose their command count.
const SCAN_NODE_ALLOWANCE = 32;
const WIDE_SCAN_NODE_ALLOWANCE = 2 * SCAN_NODE_ALLOWANCE + 2;
export const VOLUME_SPLAT_FIT_REDUCTION_NODE_ALLOWANCE = 8;
export const VOLUME_SPLAT_FIT_NODE_ALLOWANCE =
  10 +
  SCAN_NODE_ALLOWANCE +
  WIDE_SCAN_NODE_ALLOWANCE +
  2 * VOLUME_SPLAT_FIT_REDUCTION_NODE_ALLOWANCE;
export const VOLUME_SPLAT_FIT_NODES_PER_ITERATION = 7;
export const VOLUME_SPLAT_FIT_FINAL_CHECK_NODES = 3;

export type VolumeSplatFitLayout = {
  voxelCount: number;
  tileCount: number;
  tileColumns: number;
  tileRows: number;
  weightCount: number;
  batchCount: number;
};

/** The flag and weights share one binding so warm initialization fits the WebGPU binding floor. */
type VolumeSplatFitWarmStart = {
  previousFit: GraphDataView<'float32'>;
  initialize: boolean;
  retain: boolean;
};

type VolumeSplatFitSequenceViews = {
  tileScaledSquares: GraphDataView<'float32'>;
  warmStart?: VolumeSplatFitWarmStart;
};

const read = getWGSLKernelBinding;
const write = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view, 'read_write');

const DEFAULT_ADAM = getGPUAdamStepParameterValues();

export function getVolumeSplatFitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUVolumeSplatFitProps>,
  layout: VolumeSplatFitLayout,
  sequence?: VolumeSplatFitSequenceViews
): readonly GPUCommandNode<Parameters>[] {
  const {volume, parameters, dimensions, output, splatCount, maximumIterations} = props;
  const {voxelCount, batchCount, weightCount} = layout;
  const {status} = output;
  const warmStart = sequence?.warmStart;
  const termCount = weightCount + 1;
  const pairCount = batchCount * splatCount;
  const [columns, rows, layers] = dimensions;
  const gridConstants = {COLUMNS: columns, ROWS: rows};
  const modelConstants = {...gridConstants, SPLAT_COUNT: splatCount};
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const kernel = (
    name: string,
    definition: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${name}`,
      operation: OPERATION,
      variant: name,
      ...definition
    });

  const density = floats('clean-density', voxelCount);
  const eligible = words('eligible', voxelCount);
  const rejected = words('rejected', voxelCount);
  const eligiblePrefix = words('eligible-prefix', voxelCount);
  const importanceLow = words('importance-low', voxelCount);
  const importanceHigh = words('importance-high', voxelCount);
  const importancePrefixLow = words('importance-prefix-low', voxelCount);
  const importancePrefixHigh = words('importance-prefix-high', voxelCount);
  const importancePrefix = words('importance-prefix', 2 * voxelCount);
  const peak = floats('density-peak', 1);
  const settings = read('settings', parameters);
  const readPeak = read('peak', peak);
  const readDensity = read('density', density);
  const readEligiblePrefix = read('eligiblePrefix', eligiblePrefix);
  const volumeRange = /* wgsl */ `override VOXEL_COUNT: u32;`;
  const volumeConstants = {VOXEL_COUNT: voxelCount};
  const modelSource =
    VOLUME_FIT_GRID_WGSL + VOLUME_FIT_MODEL_WGSL + '\noverride SPLAT_COUNT: u32;\n';
  // The Adam step owns an independent gate for its update.
  const trainingGate = createWGSLDispatchGate(graph, {
    id: `${id}-training-gate`,
    operation: OPERATION,
    shapes: [[batchCount], [pairCount], [termCount], [weightCount], [1]]
  });

  const weights = floats('weights', weightCount);
  const firstMoment = floats('first-moment', weightCount);
  const secondMoment = floats('second-moment', weightCount);
  const optimizerParameters = floats('optimizer-parameters', GPU_ADAM_STEP_PARAMETER_LENGTH);
  const optimizerInvalid = words('optimizer-invalid', 1);
  const lossHistory = floats('loss-history', maximumIterations + 1);
  const runState = words('run-state', 1); // 0 unusable, 1 usable all-zero, 2 usable positive peak
  const batchRows = words('batch-rows', batchCount);
  const batchResiduals = floats('batch-residuals', batchCount);
  const terms = floats('batch-terms', batchCount * termCount);
  const termSums = floats('batch-term-sums', termCount);
  const gradients = graph.createDataView(termSums.buffer, {format: 'float32', length: weightCount});
  const loss = graph.createDataView(termSums.buffer, {
    format: 'float32',
    byteOffset: 4 * weightCount,
    length: 1
  });
  const encodedErrors = words('encoded-errors', voxelCount);

  const initializeFromPreviousFit = warmStart?.initialize
    ? `
  if (previousFit[previousFitOffset] != 0.0) {
    let base = weightsOffset + index * WEIGHTS_PER_SPLAT;
    let previousBase = previousFitOffset + 1u + index * WEIGHTS_PER_SPLAT;
    for (var parameter = 0u; parameter < WEIGHTS_PER_SPLAT - 1u; parameter++) {
      weights[base + parameter] = previousFit[previousBase + parameter];
    }
    weights[base + 6u] = select(0.0, previousFit[previousBase + 6u], state == 2u);
    return;
  }`
    : '';
  const maskBinding = volume.validity ? [read('inputValidity', volume.validity)] : [];
  const nodes: GPUCommandNode<Parameters>[] = [
    kernel('classify-density', {
      invocationCount: voxelCount,
      bindings: [
        read('inputDensity', volume.values),
        ...maskBinding,
        write('density', density),
        write('eligible', eligible),
        write('rejected', rejected)
      ],
      declarations: VOLUME_DENSITY_WGSL,
      body: `let observed = inputDensity[inputDensityOffset + index];
  let included = ${volume.validity ? 'inputValidity[inputValidityOffset + index] != 0u' : 'true'};
  let usable = isUsableDensity(observed);
  density[densityOffset + index] = select(-1.0, observed, included && usable);
  eligible[eligibleOffset + index] = u32(included && usable);
  rejected[rejectedOffset + index] = u32(included && !usable);`
    }),
    ...new GPUReduction({
      id: `${id}-peak`,
      input: density,
      output: peak,
      operation: 'max'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-invalid-count`,
      input: rejected,
      output: status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-eligible-scan`,
      input: eligible,
      output: eligiblePrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    kernel('make-importance', {
      invocationCount: voxelCount,
      bindings: [
        readDensity,
        readPeak,
        write('importanceLow', importanceLow),
        write('importanceHigh', importanceHigh)
      ],
      declarations: VOLUME_FIT_NORMALIZE_WGSL,
      body: `let observed = density[densityOffset + index];
  var mass = 0.0;
  if (observed > 0.0) {
    let normalized = getNormalizedDensity(observed, peak[peakOffset]);
    mass = round(normalized * ${VOLUME_SPLAT_FIT_IMPORTANCE_SCALE}.0);
  }
  let high = u32(mass / 4294967296.0);
  importanceLow[importanceLowOffset + index] = u32(mass - f32(high) * 4294967296.0);
  importanceHigh[importanceHighOffset + index] = high;`
    }),
    ...new GPUScanUint64({
      id: `${id}-importance-scan`,
      inputLow: importanceLow,
      inputHigh: importanceHigh,
      outputLow: importancePrefixLow,
      outputHigh: importancePrefixHigh
    }).getCommandNodes(graph),
    kernel('pack-importance-prefix', {
      invocationCount: voxelCount,
      bindings: [
        read('prefixLow', importancePrefixLow),
        read('prefixHigh', importancePrefixHigh),
        write('importancePrefix', importancePrefix)
      ],
      body: `let destination = importancePrefixOffset + 2u * index;
  importancePrefix[destination] = prefixLow[prefixLowOffset + index];
  importancePrefix[destination + 1u] = prefixHigh[prefixHighOffset + index];`
    }),
    kernel('prepare-fit', {
      invocationCount: 1,
      bindings: [
        settings,
        readEligiblePrefix,
        readPeak,
        write('runState', runState),
        write('adamSettings', optimizerParameters),
        trainingGate.binding
      ],
      declarations: volumeRange + VOLUME_SETTINGS_WGSL,
      constants: volumeConstants,
      body: `let eligibleCount = eligiblePrefix[eligiblePrefixOffset + VOXEL_COUNT - 1u];
  let usable = eligibleCount > 0u && areVolumeSettingsUsable();
  let hasSignal = peak[peakOffset] > 0.0;
  runState[runStateOffset] = select(0u, select(1u, 2u, hasSignal), usable);
  adamSettings[adamSettingsOffset] = settings[settingsOffset + 5u];
  adamSettings[adamSettingsOffset + 1u] = ${getWGSLFloatLiteral(DEFAULT_ADAM[1])};
  adamSettings[adamSettingsOffset + 2u] = ${getWGSLFloatLiteral(DEFAULT_ADAM[2])};
  adamSettings[adamSettingsOffset + 3u] = ${getWGSLFloatLiteral(DEFAULT_ADAM[3])};
  adamSettings[adamSettingsOffset + 4u] = select(0.0, settings[settingsOffset + 6u],
    eligibleCount <= ${batchCount}u);
  adamSettings[adamSettingsOffset + 5u] = 0.0;
  ${trainingGate.armWGSL}
  if (!usable || !hasSignal) { ${trainingGate.disarmWGSL} }`
    }),
    kernel('reset-optimizer', {
      invocationCount: weightCount,
      bindings: [
        read('runState', runState),
        write('firstMoment', firstMoment),
        write('secondMoment', secondMoment),
        write('iterations', status.iterationCount),
        write('converged', status.converged),
        write('limited', status.iterationLimitReached),
        write('optimizerInvalid', optimizerInvalid)
      ],
      body: `firstMoment[firstMomentOffset + index] = 0.0;
  secondMoment[secondMomentOffset + index] = 0.0;
  if (index == 0u) {
    let state = runState[runStateOffset];
    iterations[iterationsOffset] = 0u;
    converged[convergedOffset] = u32(state == 1u);
    limited[limitedOffset] = 0u;
    optimizerInvalid[optimizerInvalidOffset] = u32(state == 0u);
  }`
    }),
    kernel('initialize-splats', {
      invocationCount: splatCount,
      bindings: [
        settings,
        read('runState', runState),
        readDensity,
        readPeak,
        readEligiblePrefix,
        read('importancePrefix', importancePrefix),
        ...(warmStart?.initialize ? [read('previousFit', warmStart.previousFit)] : []),
        write('weights', weights)
      ],
      declarations:
        volumeRange +
        VOLUME_FIT_GRID_WGSL +
        VOLUME_FIT_MODEL_WGSL +
        VOLUME_FIT_DRAW_WGSL +
        VOLUME_FIT_IMPORTANCE_DRAW_WGSL +
        VOLUME_FIT_NORMALIZE_WGSL +
        getBinarySearchWGSL('eligiblePrefix') +
        getBinarySearchWGSL('importancePrefix', 'u64') +
        '\noverride INITIAL_AMPLITUDE_SCALE: f32;\n',
      constants: {
        ...gridConstants,
        ...volumeConstants,
        INITIAL_AMPLITUDE_SCALE: Math.fround(1 / splatCount)
      },
      body: `let state = runState[runStateOffset];
  if (state == 0u) { return; }${initializeFromPreviousFit}
  let last = VOXEL_COUNT - 1u;
  let eligibleCount = eligiblePrefix[eligiblePrefixOffset + last];
  var voxel: u32;
  var amplitude = 0.0;
  if (state == 2u) {
    let massWord = importancePrefixOffset + 2u * last;
    let total = vec2<u32>(importancePrefix[massWord + 1u], importancePrefix[massWord]);
    let rank = drawVolumeImportanceRank(index, ${VOLUME_SPLAT_FIT_INITIALIZATION_PHASE}u, total);
    voxel = upperBoundImportancePrefix(0u, VOXEL_COUNT, rank);
    amplitude = getNormalizedDensity(density[densityOffset + voxel], peak[peakOffset])
      * INITIAL_AMPLITUDE_SCALE;
  } else {
    let rank = drawVolumeRank(index, 0u, ${VOLUME_SPLAT_FIT_INITIALIZATION_PHASE}u, eligibleCount);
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
  weights[base + 6u] = amplitude;`
    })
  ];

  const createBatchNode = (round: string) =>
    kernel(`${round}-sample-and-evaluate`, {
      invocationCount: batchCount,
      ...trainingGate.getGate(0),
      bindings: [
        readEligiblePrefix,
        settings,
        readPeak,
        readDensity,
        read('weights', weights),
        read('iterations', status.iterationCount),
        write('batchRows', batchRows),
        write('batchResiduals', batchResiduals)
      ],
      declarations:
        volumeRange +
        modelSource +
        VOLUME_FIT_GAUSSIAN_WGSL +
        VOLUME_FIT_PREDICTION_WGSL +
        VOLUME_FIT_DRAW_WGSL +
        VOLUME_FIT_NORMALIZE_WGSL +
        getBinarySearchWGSL('eligiblePrefix'),
      constants: {...modelConstants, ...volumeConstants},
      body: `let eligibleCount = eligiblePrefix[eligiblePrefixOffset + VOXEL_COUNT - 1u];
  var rank = index;
  if (eligibleCount > INVOCATION_COUNT) {
    rank = drawVolumeRank(index, iterations[iterationsOffset], ${VOLUME_SPLAT_FIT_MINIBATCH_PHASE}u,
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
  batchResiduals[batchResidualsOffset + index] = residual;`
    });
  const createAdamNodes = (round: string) =>
    new GPUAdamStep({
      id: `${id}-${round}-adam`,
      gradients,
      loss,
      parameters: optimizerParameters,
      maximumIterations,
      output: {
        weights,
        firstMoment,
        secondMoment,
        lossHistory,
        status: {
          iterationCount: status.iterationCount,
          converged: status.converged,
          iterationLimitReached: status.iterationLimitReached,
          invalidCount: optimizerInvalid
        }
      }
    }).getCommandNodes(graph);

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const round = `round-${iteration}`;
    nodes.push(
      createBatchNode(round),
      kernel(`${round}-differentiate`, {
        invocationCount: pairCount,
        ...trainingGate.getGate(1),
        bindings: [
          readEligiblePrefix,
          read('weights', weights),
          read('batchRows', batchRows),
          read('batchResiduals', batchResiduals),
          write('terms', terms)
        ],
        declarations:
          volumeRange + modelSource + VOLUME_FIT_GAUSSIAN_WGSL + '\noverride BATCH_COUNT: u32;\n',
        constants: {...modelConstants, ...volumeConstants, BATCH_COUNT: batchCount},
        body: `let row = index / SPLAT_COUNT;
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
  }`
      }),
      // Construct this reduction with its indirect condition. GPUFittingGradientSums
      // currently exposes only direct dispatch and records that mode at construction.
      kernel(`${round}-sums-tiles`, {
        invocationCount: termCount,
        ...trainingGate.getGate(2),
        bindings: [read('terms', terms), write('sums', termSums)],
        declarations: 'override BATCH_COUNT: u32;',
        constants: {BATCH_COUNT: batchCount},
        body: `var total = 0.0;
  for (var row = 0u; row < ${GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE}u; row++) {
    if (row == BATCH_COUNT) { break; }
    total += terms[termsOffset + row * INVOCATION_COUNT + index];
  }
  sums[sumsOffset + index] = total;`
      }),
      // Control runs to disarm its own gate even on a skipped round or a replay.
      ...createAdamNodes(round),
      kernel(`${round}-project`, {
        invocationCount: weightCount,
        ...trainingGate.getGate(3),
        bindings: [write('weights', weights)],
        declarations: `const WEIGHTS_PER_SPLAT = ${VOLUME_SPLAT_FIT_WEIGHTS_PER_SPLAT}u;`,
        body: `let parameter = index % WEIGHTS_PER_SPLAT;
  let destination = weightsOffset + index;
  let value = weights[destination];
  if (parameter < 3u) {
    let maximumCentre = vec3<f32>(${columns}.0, ${rows}.0, ${layers}.0)[parameter] - 0.5;
    weights[destination] = clamp(value, 0.5, maximumCentre);
  } else if (parameter < 6u) {
    weights[destination] = clamp(value,
      log(${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MINIMUM_SIGMA)}),
      log(${getWGSLFloatLiteral(VOLUME_SPLAT_FIT_MAXIMUM_SIGMA)}));
  } else {
    weights[destination] = clamp(value, 0.0, 1.0);
  }`
      }),
      kernel(`${round}-stop`, {
        invocationCount: 1,
        bindings: [
          read('converged', status.converged),
          read('optimizerInvalid', optimizerInvalid),
          trainingGate.binding
        ],
        body: `if (converged[convergedOffset] != 0u || optimizerInvalid[optimizerInvalidOffset] != 0u) {
    ${trainingGate.disarmWGSL}
  }`
      })
    );
  }

  if (maximumIterations > 0) {
    // The last loss belongs to projected weights. Publish Adam's control decision only.
    const [finalControl] = createAdamNodes('final');
    nodes.push(
      createBatchNode('final'),
      kernel('final-loss', {
        invocationCount: 1,
        ...trainingGate.getGate(4),
        bindings: [readEligiblePrefix, read('batchResiduals', batchResiduals), write('loss', loss)],
        declarations: volumeRange + '\noverride BATCH_COUNT: u32;\n',
        constants: {...volumeConstants, BATCH_COUNT: batchCount},
        body: `let count = min(BATCH_COUNT, eligiblePrefix[eligiblePrefixOffset + VOXEL_COUNT - 1u]);
  let denominator = f32(count);
  var meanLoss = 0.0;
  // contract-allow: single-invocation GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE = 256.
  for (var row = 0u; row < ${GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE}u; row++) {
    if (row == count) { break; }
    let residual = batchResiduals[batchResidualsOffset + row];
    meanLoss += residual * residual / denominator;
  }
  loss[lossOffset] = meanLoss;`
      }),
      finalControl
    );
  }
  nodes.push(
    ...getPublicationNodes(
      graph,
      id,
      props,
      layout,
      weights,
      runState,
      optimizerInvalid,
      peak,
      density,
      encodedErrors,
      sequence?.tileScaledSquares
    )
  );
  if (warmStart?.retain) {
    nodes.push(
      kernel('retain-accepted-fit', {
        invocationCount: weightCount,
        bindings: [
          read('fitValidity', status.validity),
          read('weights', weights),
          write('previousFit', warmStart.previousFit)
        ],
        body: `if (fitValidity[fitValidityOffset] == 0u) { return; }
  previousFit[previousFitOffset + 1u + index] = weights[weightsOffset + index];
  if (index == 0u) { previousFit[previousFitOffset] = 1.0; }`
      })
    );
  }
  return nodes;
}

function getPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUVolumeSplatFitProps>,
  layout: VolumeSplatFitLayout,
  weights: GraphDataView<'float32'>,
  runState: GraphDataView<'uint32'>,
  optimizerInvalid: GraphDataView<'uint32'>,
  peak: GraphDataView<'float32'>,
  density: GraphDataView<'float32'>,
  encodedErrors: GraphDataView<'uint32'>,
  tileScaledSquares?: GraphDataView<'float32'>
): readonly GPUCommandNode<Parameters>[] {
  const {output, parameters, splatCount, maximumIterations} = props;
  const {splats, status, error} = output;
  const [columns, rows, layers] = props.dimensions;
  const settings = read('settings', parameters);
  const publishTileScaledSquares = tileScaledSquares
    ? '\n  tileScaledSquares[tileScaledSquaresOffset + index] = scaledSquares;'
    : '';
  const kernel = (
    name: string,
    definition: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${name}`,
      operation: OPERATION,
      variant: name,
      ...definition
    });

  return [
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        read('runState', runState),
        read('optimizerInvalid', optimizerInvalid),
        read('peak', peak),
        write('fitValidity', status.validity),
        write('approximation', status.approximation),
        write('limited', status.iterationLimitReached),
        write('densityScale', output.densityScale)
      ],
      body: `let state = runState[runStateOffset];
  let valid = state != 0u && optimizerInvalid[optimizerInvalidOffset] == 0u;
  fitValidity[fitValidityOffset] = u32(valid);
  approximation[approximationOffset] = u32(valid && state == 2u);
  densityScale[densityScaleOffset] = select(0.0, max(0.0, peak[peakOffset]), valid);
  if (!valid) {
    limited[limitedOffset] = 0u;
  } else if (${maximumIterations}u == 0u) {
    limited[limitedOffset] = u32(state == 2u);
  }`
    }),
    kernel('publish-splats', {
      invocationCount: splatCount,
      bindings: [
        settings,
        read('weights', weights),
        read('fitValidity', status.validity),
        write('positions', splats.positions),
        write('scales', splats.scales),
        write('rotations', splats.rotations),
        write('opacities', splats.opacities)
      ],
      declarations: VOLUME_SETTINGS_WGSL + VOLUME_FIT_MODEL_WGSL,
      body: `var position = vec3<f32>(0.0);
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
  opacities[opacitiesOffset + index] = opacity;`
    }),
    kernel('measure-voxel-error', {
      invocationCount: layout.voxelCount,
      bindings: [
        settings,
        read('fitValidity', status.validity),
        read('peak', peak),
        read('density', density),
        read('positions', splats.positions),
        read('scales', splats.scales),
        read('opacities', splats.opacities),
        write('encodedErrors', encodedErrors)
      ],
      declarations:
        VOLUME_SETTINGS_WGSL +
        VOLUME_FIT_GRID_WGSL +
        COMPENSATED_SUM_WGSL +
        MULTIPLICATION_ROUNDING_ERROR_WGSL +
        '\noverride SPLAT_COUNT: u32;\n',
      constants: {COLUMNS: columns, ROWS: rows, SPLAT_COUNT: splatCount},
      body: `let destination = encodedErrorsOffset + index;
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
  encodedErrors[destination] = errorMagnitude | select(0u, 0x80000000u, precisionLimited);`
    }),
    kernel('publish-tile-error', {
      invocationCount: layout.tileCount,
      bindings: [
        read('encodedErrors', encodedErrors),
        read('peak', peak),
        write('maximumError', error.maximumAbsoluteError),
        write('rootMeanSquaredError', error.rootMeanSquaredError),
        write('peakSignalToNoiseRatio', error.peakSignalToNoiseRatio),
        write('validCount', error.validCount),
        write('precisionLimited', error.precisionLimited),
        ...(tileScaledSquares ? [write('tileScaledSquares', tileScaledSquares)] : [])
      ],
      declarations:
        GET_NAN_WGSL + VOLUME_FIT_GRID_WGSL + VOLUME_FIT_TILE_WGSL + '\noverride LAYERS: u32;\n',
      constants: {
        COLUMNS: columns,
        ROWS: rows,
        LAYERS: layers,
        TILE_COLUMNS: layout.tileColumns,
        TILE_ROWS: layout.tileRows
      },
      body: `let tileOrigin = getTileOrigin(index);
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
  precisionLimited[precisionLimitedOffset + index] = u32(limited);${publishTileScaledSquares}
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
  }`
    })
  ];
}
