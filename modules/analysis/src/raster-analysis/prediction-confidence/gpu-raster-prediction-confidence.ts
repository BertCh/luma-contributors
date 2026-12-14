// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUIterationStatusPort, GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  isGraphDataView,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getNamedRasterAlgebraInputViews,
  getRasterAlgebraInputNodes,
  validateRasterAlgebraInput,
  validateRasterAlgebraInputBindings
} from '../raster-algebra/raster-algebra-input';
import {
  getRasterAlgebraStackNodeCount,
  getRasterAlgebraStackNodes
} from '../raster-algebra/raster-algebra-stack-input';
import {snapshotRasterBand, snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  CALIBRATION_CONTRIBUTION_WORD_COUNT,
  CALIBRATION_SEGMENT_NODE_ALLOWANCE,
  CALIBRATION_SUM_WORD_COUNT,
  getConfidenceCalibrationNodes
} from './prediction-confidence-calibration';
import {
  DEFAULT_TEMPERATURE_ITERATIONS,
  MAXIMUM_BIN_COUNT,
  MAXIMUM_CELL_COUNT,
  MAXIMUM_CLASS_COUNT,
  MAXIMUM_INPUT_VALUE_COUNT,
  MAXIMUM_MEMBER_COUNT,
  MAXIMUM_TEMPERATURE_ITERATIONS,
  PREDICTION_CONFIDENCE_ID,
  TEMPERATURE_PARAMETER_COUNT
} from './prediction-confidence-parameters';
import {
  getConfidenceTemperatureNodes,
  getTemperatureLevelCounts,
  getTemperatureScratchByteLengths
} from './prediction-confidence-temperature';
import {getConfidenceModelWGSL, getConfidenceSurfaceWGSL} from './prediction-confidence-wgsl';

type FloatView = GraphDataView<'float32'>;
type UintView = GraphDataView<'uint32'>;

export type GPURasterPredictionConfidenceEnsembleOutput = {
  /** Mean class probability as class-major planes, each containing grid.width * grid.height cells. */
  meanProbability: FloatView;
  /** Entropy of the mean probability, in nats. */
  predictiveEntropy: FloatView;
  /** Arithmetic mean of the member entropies, in nats. */
  expectedEntropy: FloatView;
  /** Predictive entropy minus expected entropy (BALD), in nats. */
  mutualInformation: FloatView;
  /** One minus the fraction of members voting for the modal class. */
  variationRatio: FloatView;
};

export type GPURasterPredictionConfidenceTemperatureStatus = Required<GPUIterationStatusPort> & {
  /** One if the parameters were valid and at least one labeled prediction supported the fit. */
  validity: GPUStatusScalar;
};

export type GPURasterPredictionConfidenceTemperatureOutput = {
  /** Temperature with the lowest evaluated likelihood loss. NaN when the fit is unavailable. */
  temperature: FloatView;
  /** Mean negative log predictive probability in nats. NaN if a positive fit loss reduced to zero. */
  negativeLogLikelihood: FloatView;
  status: GPURasterPredictionConfidenceTemperatureStatus;
};

export type GPURasterPredictionConfidenceCalibrationOutput = {
  /** One row per equal-width top-confidence bin, including empty bins. */
  binCounts: UintView;
  /** Average winning probability per bin; NaN for empty bins. */
  meanConfidence: FloatView;
  /** Fraction of correct argmax classes per bin; NaN for empty bins. */
  accuracy: FloatView;
  /** Number of cells with both valid predictions and a valid reference class. */
  validCount: UintView;
  expectedCalibrationError: FloatView;
  maximumCalibrationError: FloatView;
  /** Mean across valid labeled cells of the sum of squared class errors, without halving. */
  brierScore: FloatView;
  temperatureScaling?: GPURasterPredictionConfidenceTemperatureOutput;
};

export type GPURasterPredictionConfidenceOutput = {
  /** Zero-based winning class, ties to the lowest index; 0xffffffff when invalid. */
  argmaxClass: UintView;
  maximumProbability: FloatView;
  /** Highest minus second-highest probability, zero for a tie. */
  margin: FloatView;
  /** Predictive entropy divided by log(classCount), in [0, 1]. */
  normalizedEntropy: FloatView;
  /** Zero if any class band of any member is missing or the distribution is malformed. */
  validity: UintView;
  /** Required for two or more members. May also be requested for a single member. */
  ensemble?: GPURasterPredictionConfidenceEnsembleOutput;
  calibration?: GPURasterPredictionConfidenceCalibrationOutput;
};

export type GPURasterPredictionConfidenceCalibration = {
  /** Zero-based labels on the same grid; native uint32 values with identity calibration. */
  reference: GPURasterBand<'uint32'>;
  /** Number of uniform bins spanning [0, 1]. */
  binCount: number;
  temperatureScaling?: {
    /** Per-frame float32 view from getGPURasterPredictionConfidenceParameterValues. Logits only. */
    parameters: FloatView;
    /** Golden-section bracket updates, including zero. Defaults to 24. */
    maximumIterations?: number;
  };
};

export type GPURasterPredictionConfidenceProps = {
  id?: string;
  /** Common grid for all bands and outputs. Linear indices follow the grid without row reversal. */
  grid: GPURasterMetadata;
  /** Member-major, class-ordered float32 bands. Supply one inner array for a single model. */
  input: readonly (readonly GPURasterBand<'float32'>[])[];
  /** Defaults to probability; logit applies a stable softmax independently to each member. */
  inputKind?: 'probability' | 'logit';
  calibration?: GPURasterPredictionConfidenceCalibration;
  output: GPURasterPredictionConfidenceOutput;
};

const SURFACE_FIELDS = [
  'argmaxClass',
  'maximumProbability',
  'margin',
  'normalizedEntropy',
  'validity',
  'ensemble',
  'calibration'
] as const;
const ENSEMBLE_FIELDS = [
  'meanProbability',
  'predictiveEntropy',
  'expectedEntropy',
  'mutualInformation',
  'variationRatio'
] as const;
const CALIBRATION_FIELDS = [
  'binCounts',
  'meanConfidence',
  'accuracy',
  'validCount',
  'expectedCalibrationError',
  'maximumCalibrationError',
  'brierScore',
  'temperatureScaling'
] as const;
const TEMPERATURE_STATUS_FIELDS = [
  'validity',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;
const SINGLE_METRIC_PLANE_COUNT = 3;
const ENSEMBLE_METRIC_PLANE_COUNT = 6;
/** One published canonicalization pass today; reserve one more for its implementation. */
const REFERENCE_NODE_ALLOWANCE = 2;
/** The published GPURasterNeighborhood and GPURasterTextureToBuffer use 8 × 8 tiles. */
const BAND_CONVERSION_WORKGROUP_DIMENSION = 8;

function validateBandStorage(id: string, name: string, band: GPURasterBand): void {
  const {storage} = band;
  if (storage.kind === 'buffer') {
    validateRequirement(
      id,
      isGraphDataView(storage.values),
      `${name}.storage.values must be one packed buffer view`
    );
    return;
  }
  validateRequirement(
    id,
    storage.kind === 'texture',
    `${name}.storage.kind must be buffer or texture`
  );
  const view = storage.view;
  validateRequirement(
    id,
    Boolean(view?.texture?.graph) && typeof view.texture.usage === 'number',
    `${name}.storage.view must be a graph texture view`
  );
  validateRequirement(
    id,
    (view.texture.usage & Texture.SAMPLE) !== 0,
    `${name}.storage.view.texture.usage must include Texture.SAMPLE`
  );
}

function captureOutput(
  id: string,
  output: GPURasterPredictionConfidenceOutput
): GPURasterPredictionConfidenceOutput {
  const captured = captureConstructionFields(output, SURFACE_FIELDS);
  const ensemble =
    captured.ensemble && captureConstructionFields(captured.ensemble, ENSEMBLE_FIELDS);
  const calibration =
    captured.calibration && captureConstructionFields(captured.calibration, CALIBRATION_FIELDS);
  const temperature =
    calibration?.temperatureScaling &&
    captureConstructionFields(calibration.temperatureScaling, [
      'temperature',
      'negativeLogLikelihood',
      'status'
    ]);
  if (temperature) {
    validateRequirement(
      id,
      Boolean(temperature.status),
      'output.calibration.temperatureScaling.status must supply four uint32 scalar destinations'
    );
  }
  return Object.freeze({
    ...captured,
    ensemble,
    calibration:
      calibration &&
      Object.freeze({
        ...calibration,
        temperatureScaling:
          temperature &&
          Object.freeze({
            ...temperature,
            status: captureWritableStatusFields(
              id,
              temperature.status,
              TEMPERATURE_STATUS_FIELDS,
              'output.calibration.temperatureScaling.status'
            )
          })
      })
  });
}

function getOutputViews(
  id: string,
  output: GPURasterPredictionConfidenceOutput,
  cellCount: number,
  classCount: number,
  binCount: number
): Record<string, GraphDataView> {
  const views: Record<string, GraphDataView> = {};
  const owners = new Map<unknown, string>();
  function add(
    name: string,
    view: GraphDataView,
    format: 'float32' | 'uint32',
    length: number
  ): void {
    validateSinglePackedView(view, [format], `${id} ${name}`, id);
    if (name.includes('.status.')) {
      validateViewLength(id, name, view, length);
    } else {
      validateRequirement(id, view.length >= length, `${name} must have at least ${length} rows`);
    }
    const identity = getGraphViewBufferIdentity(view);
    const existing = owners.get(identity);
    validateRequirement(
      id,
      existing === undefined,
      `${name} must use a distinct output buffer (shares with ${existing})`
    );
    owners.set(identity, name);
    views[name] = view;
  }
  add('output.argmaxClass', output.argmaxClass, 'uint32', cellCount);
  add('output.validity', output.validity, 'uint32', cellCount);
  for (const name of ['maximumProbability', 'margin', 'normalizedEntropy'] as const) {
    add(`output.${name}`, output[name], 'float32', cellCount);
  }
  if (output.ensemble) {
    for (const name of ENSEMBLE_FIELDS) {
      add(
        `output.ensemble.${name}`,
        output.ensemble[name],
        'float32',
        name === 'meanProbability' ? classCount * cellCount : cellCount
      );
    }
  }
  if (output.calibration) {
    const calibration = output.calibration;
    add('output.calibration.binCounts', calibration.binCounts, 'uint32', binCount);
    add('output.calibration.validCount', calibration.validCount, 'uint32', 1);
    for (const name of ['meanConfidence', 'accuracy'] as const) {
      add(`output.calibration.${name}`, calibration[name], 'float32', binCount);
    }
    for (const name of [
      'expectedCalibrationError',
      'maximumCalibrationError',
      'brierScore'
    ] as const) {
      add(`output.calibration.${name}`, calibration[name], 'float32', 1);
    }
    if (calibration.temperatureScaling) {
      const fit = calibration.temperatureScaling;
      add('output.calibration.temperatureScaling.temperature', fit.temperature, 'float32', 1);
      add(
        'output.calibration.temperatureScaling.negativeLogLikelihood',
        fit.negativeLogLikelihood,
        'float32',
        1
      );
      for (const name of TEMPERATURE_STATUS_FIELDS) {
        add(`output.calibration.temperatureScaling.status.${name}`, fit.status[name], 'uint32', 1);
      }
    }
  }
  return views;
}

/**
 * Cellwise classification confidence and ensemble disagreement with optional reference calibration.
 *
 * The grid, member and class counts, band metadata and storage layouts, inputKind, requested
 * output groups, binCount, maximumIterations and all view shapes are compile-time. Band values
 * and validity flags, reference labels and the three temperature parameter words are per-frame.
 *
 * Valid probability members have finite values in [0, 1] and mass within 1e-4 of one, and are
 * renormalized. A cell needs all members. Invalid cells publish NaN floats and a missing class.
 * Temperature fitting for logits scales each member before averaging and applies the best
 * evaluated temperature to all result surfaces and calibration scores. An unavailable fit uses T=1.
 * At extreme magnitudes a positive temperature-fit loss can underflow after scaling by the full
 * raster size. When detected, the reported NLL is NaN and the selected temperature is retained.
 * All scratch is graph-owned. The caller supplies disjoint storage buffers for the outputs.
 */
export class GPURasterPredictionConfidence implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: GPURasterMetadata;
  private readonly bands: readonly GPURasterBand[];
  private readonly cellCount: number;
  private readonly classCount: number;
  private readonly memberCount: number;
  private readonly logits: boolean;
  private readonly reference?: GPURasterBand;
  private readonly binCount: number;
  private readonly parameters?: FloatView;
  private readonly maximumIterations: number;
  private readonly output: GPURasterPredictionConfidenceOutput;
  private readonly outputViews: Record<string, GraphDataView>;

  constructor(props: GPURasterPredictionConfidenceProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'inputKind',
      'calibration',
      'output'
    ]);
    const id = captured.id ?? PREDICTION_CONFIDENCE_ID;
    this.id = id;
    validateRequirement(
      id,
      Boolean(captured.grid) && Array.isArray(captured.grid.affine),
      'grid must supply dimensions and a six-value affine'
    );
    this.grid = snapshotRasterGrid(captured.grid);
    this.cellCount = validateRasterGrid(id, this.grid);
    const [affineXX, affineXY, , affineYX, affineYY] = this.grid.affine;
    const determinant = affineXX * affineYY - affineXY * affineYX;
    validateRequirement(
      id,
      Number.isFinite(determinant) && determinant !== 0,
      'grid affine must be invertible'
    );
    validateMaximumCount(id, 'grid cellCount', this.cellCount, MAXIMUM_CELL_COUNT);

    validateRequirement(
      id,
      Array.isArray(captured.input),
      'input must be a member-major array of class bands'
    );
    this.memberCount = captured.input.length;
    validateCapacity(id, 'memberCount', this.memberCount, 1, MAXIMUM_MEMBER_COUNT);
    const members = Array.from({length: this.memberCount}, (_, member) => captured.input[member]);
    const firstMember = members[0];
    this.classCount = Array.isArray(firstMember) ? firstMember.length : 0;
    validateCapacity(id, 'classCount', this.classCount, 2, MAXIMUM_CLASS_COUNT);
    validateMaximumCount(
      id,
      'input value count',
      this.cellCount * this.classCount * this.memberCount,
      MAXIMUM_INPUT_VALUE_COUNT
    );
    const inputKind = captured.inputKind ?? 'probability';
    validateRequirement(
      id,
      inputKind === 'probability' || inputKind === 'logit',
      'inputKind must be probability or logit'
    );
    this.logits = inputKind === 'logit';
    const bands: GPURasterBand[] = [];
    for (const [memberIndex, member] of members.entries()) {
      validateRequirement(
        id,
        Array.isArray(member) && member.length === this.classCount,
        `input[${memberIndex}] must contain exactly ${this.classCount} class bands`
      );
      const memberBands = Array.from(
        {length: this.classCount},
        (_, classIndex) => member[classIndex]
      );
      for (const [classIndex, band] of memberBands.entries()) {
        const name = `input[${memberIndex}][${classIndex}]`;
        validateRequirement(id, Boolean(band?.storage), `${name} must be a float32 raster band`);
        const snapshot = snapshotRasterBand(band);
        validateRequirement(id, snapshot.format === 'float32', `${name}.format must be float32`);
        validateBandStorage(id, name, snapshot);
        validateRasterAlgebraInput(id, name, snapshot, this.grid, this.cellCount);
        bands.push(snapshot);
      }
    }
    this.bands = bands;

    validateRequirement(
      id,
      Boolean(captured.output),
      'output must supply the confidence destinations'
    );
    this.output = captureOutput(id, captured.output);
    validateRequirement(
      id,
      this.memberCount === 1 || Boolean(this.output.ensemble),
      'output.ensemble is required for memberCount greater than one'
    );
    const calibration =
      captured.calibration &&
      captureConstructionFields(captured.calibration, [
        'reference',
        'binCount',
        'temperatureScaling'
      ]);
    validateRequirement(
      id,
      Boolean(calibration) === Boolean(this.output.calibration),
      'calibration and output.calibration must be supplied together'
    );
    this.binCount = calibration?.binCount ?? 0;
    if (calibration) {
      validateCapacity(id, 'calibration.binCount', this.binCount, 1, MAXIMUM_BIN_COUNT);
      validateRequirement(
        id,
        Boolean(calibration.reference?.storage),
        'calibration.reference must be a uint32 raster band'
      );
      this.reference = snapshotRasterBand(calibration.reference);
      validateRequirement(
        id,
        this.reference.format === 'uint32',
        'calibration.reference.format must be uint32'
      );
      validateRequirement(
        id,
        (this.reference.scale ?? 1) === 1 && (this.reference.offset ?? 0) === 0,
        'calibration.reference scale and offset must be 1 and 0'
      );
      validateBandStorage(id, 'calibration.reference', this.reference);
      validateRasterAlgebraInput(
        id,
        'calibration.reference',
        this.reference,
        this.grid,
        this.cellCount
      );
    }
    const temperature =
      calibration?.temperatureScaling &&
      captureConstructionFields(calibration.temperatureScaling, [
        'parameters',
        'maximumIterations'
      ]);
    validateRequirement(
      id,
      Boolean(temperature) === Boolean(this.output.calibration?.temperatureScaling),
      'calibration.temperatureScaling and output.calibration.temperatureScaling must be supplied together'
    );
    this.maximumIterations = temperature?.maximumIterations ?? DEFAULT_TEMPERATURE_ITERATIONS;
    if (temperature) {
      validateRequirement(
        id,
        this.logits,
        'calibration.temperatureScaling requires inputKind logit'
      );
      validateCapacity(
        id,
        'calibration.temperatureScaling.maximumIterations',
        this.maximumIterations,
        0,
        MAXIMUM_TEMPERATURE_ITERATIONS
      );
      const parameterName = 'calibration.temperatureScaling.parameters';
      this.parameters = temperature.parameters;
      validateSinglePackedView(this.parameters, ['float32'], `${id} ${parameterName}`, id);
      validateViewLength(id, parameterName, this.parameters, TEMPERATURE_PARAMETER_COUNT);
    }

    this.outputViews = getOutputViews(
      id,
      this.output,
      this.cellCount,
      this.classCount,
      this.binCount
    );
    const inputs: Record<string, GraphDataView | undefined> = Object.assign(
      {parameters: this.parameters},
      getNamedRasterAlgebraInputViews(this.reference, 'calibration.reference'),
      ...bands.map((band, index) =>
        getNamedRasterAlgebraInputViews(
          band,
          `input[${Math.floor(index / this.classCount)}][${index % this.classCount}]`
        )
      )
    );
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, inputs);
    this.estimatedCommandNodeCount =
      getRasterAlgebraStackNodeCount(bands) +
      2 +
      Number(Boolean(this.output.ensemble)) +
      (calibration ? REFERENCE_NODE_ALLOWANCE + CALIBRATION_SEGMENT_NODE_ALLOWANCE + 2 : 0) +
      (temperature
        ? (this.maximumIterations + 2) * getTemperatureLevelCounts(this.cellCount).length +
          this.maximumIterations +
          3
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      id,
      grid,
      cellCount,
      classCount,
      memberCount,
      bands,
      logits,
      output,
      reference,
      parameters,
      binCount
    } = this;
    const ensemble = output.ensemble;
    const calibration = output.calibration;
    const fit = calibration?.temperatureScaling;
    const operation = PREDICTION_CONFIDENCE_ID;
    const metricPlaneCount = ensemble ? ENSEMBLE_METRIC_PLANE_COUNT : SINGLE_METRIC_PLANE_COUNT;
    const views = [...Object.values(this.outputViews), parameters];
    const {limits} = graph.device;
    for (const [name, dimension, limit] of [
      ['width', grid.width, limits.maxComputeWorkgroupSizeX],
      ['height', grid.height, limits.maxComputeWorkgroupSizeY]
    ] as const) {
      validateMaximumCount(
        id,
        `grid.${name} raster conversion workgroup size`,
        BAND_CONVERSION_WORKGROUP_DIMENSION,
        limit
      );
      validateMaximumCount(
        id,
        `grid.${name} raster conversion workgroups`,
        Math.ceil(dimension / BAND_CONVERSION_WORKGROUP_DIMENSION),
        limits.maxComputeWorkgroupsPerDimension
      );
    }
    validateMaximumCount(
      id,
      'raster conversion invocations per workgroup',
      BAND_CONVERSION_WORKGROUP_DIMENSION ** 2,
      limits.maxComputeInvocationsPerWorkgroup
    );
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterAlgebraInputBindings(graph, id, [...bands, reference], grid);
    validateRasterStorageBindings(graph, id, views, {
      'prediction stack': bands.length * cellCount * 4,
      'confidence metrics': metricPlaneCount * cellCount * 4,
      'mean probability': calibration && !ensemble ? classCount * cellCount * 4 : 0,
      'calibration bin keys and sort planes': calibration ? cellCount * 4 : 0,
      'calibration contributions': calibration
        ? CALIBRATION_CONTRIBUTION_WORD_COUNT * cellCount * 4
        : 0,
      'calibration bin sums': binCount * CALIBRATION_SUM_WORD_COUNT * 4,
      'calibration segment offsets': calibration ? (binCount + 1) * 4 : 0,
      ...(fit ? getTemperatureScratchByteLengths(cellCount) : {})
    });
    validateMaximumCount(
      id,
      'storage bindings per kernel',
      calibration ? 8 : ensemble ? 5 : 4,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );

    const stack = getRasterAlgebraStackNodes(graph, id, bands, grid, cellCount);
    const labelSource =
      reference && getRasterAlgebraInputNodes(graph, `${id}-reference`, reference, grid);
    const nodes = [...stack.nodes, ...(labelSource?.nodes ?? [])];
    if (fit && parameters && labelSource) {
      nodes.push(
        ...getConfidenceTemperatureNodes(graph, {
          id,
          predictions: stack.values,
          labels: labelSource.values,
          parameters,
          output: fit,
          cellCount,
          classCount,
          memberCount,
          maximumIterations: this.maximumIterations
        })
      );
    }
    const mean =
      ensemble?.meanProbability ??
      (calibration &&
        createTransientView(graph, `${id}-calibration-mean`, 'float32', classCount * cellCount));
    const metrics = createTransientView(
      graph,
      `${id}-confidence-metrics`,
      'float32',
      metricPlaneCount * cellCount
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-surfaces`,
        operation,
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('predictions', stack.values),
          getWGSLKernelBinding('argmaxClass', output.argmaxClass, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write'),
          getWGSLKernelBinding('metrics', metrics, 'read_write'),
          ...(mean ? [getWGSLKernelBinding('meanProbability', mean, 'read_write')] : []),
          ...(fit ? [getWGSLKernelBinding('temperatureValues', fit.temperature)] : [])
        ],
        declarations: getConfidenceModelWGSL(cellCount, classCount, memberCount, logits),
        body: getConfidenceSurfaceWGSL(
          Boolean(mean),
          Boolean(ensemble),
          Boolean(fit),
          logits,
          memberCount
        )
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-confidence`,
        operation,
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('metrics', metrics),
          getWGSLKernelBinding('maximumProbability', output.maximumProbability, 'read_write'),
          getWGSLKernelBinding('margin', output.margin, 'read_write'),
          getWGSLKernelBinding('normalizedEntropy', output.normalizedEntropy, 'read_write')
        ],
        declarations: RASTER_FINITE_WGSL,
        body: `
maximumProbability[maximumProbabilityOffset + index] = metrics[metricsOffset + index];
margin[marginOffset + index] = metrics[metricsOffset + ${cellCount}u + index];
let entropy = metrics[metricsOffset + ${2 * cellCount}u + index];
var normalized = missing();
if (finite(entropy)) { normalized = clamp(entropy / log(f32(${classCount}u)), 0.0, 1.0); }
normalizedEntropy[normalizedEntropyOffset + index] = normalized;`
      })
    );
    if (ensemble) {
      const metricsNames = [
        'predictiveEntropy',
        'expectedEntropy',
        'mutualInformation',
        'variationRatio'
      ] as const;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-ensemble`,
          operation,
          invocationCount: cellCount,
          bindings: [
            getWGSLKernelBinding('metrics', metrics),
            ...metricsNames.map(name => getWGSLKernelBinding(name, ensemble[name], 'read_write'))
          ],
          body: metricsNames
            .map(
              (name, metricIndex) =>
                `${name}[${name}Offset + index] = metrics[metricsOffset + ${(metricIndex + 2) * cellCount}u + index];`
            )
            .join('\n')
        })
      );
    }
    if (calibration && labelSource && mean) {
      nodes.push(
        ...getConfidenceCalibrationNodes(graph, {
          id,
          cellCount,
          classCount,
          binCount,
          labels: labelSource.values,
          meanProbability: mean,
          surface: output,
          output: calibration
        })
      );
    }
    return nodes;
  }
}
