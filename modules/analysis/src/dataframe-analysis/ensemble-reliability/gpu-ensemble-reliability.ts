// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getEnsembleReliabilityNodes} from './ensemble-reliability-kernels';
import {
  ENSEMBLE_RELIABILITY_ID,
  ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT,
  MAXIMUM_ENSEMBLE_RELIABILITY_BIN_COUNT,
  MAXIMUM_ENSEMBLE_RELIABILITY_CELL_COUNT,
  MAXIMUM_ENSEMBLE_RELIABILITY_MEMBER_COUNT
} from './ensemble-reliability-parameters';

/** All status views hold one uint32 row and are overwritten each submission. */
export type GPUEnsembleReliabilityStatus = Required<
  GPUCompletenessStatusPort & GPUApproximationStatusPort & GPUInvalidStatusPort
> & {
  /** Number of unmasked cells that entered the diagnostics. */
  readonly validCount: GPUStatusScalar;
  /** One of ENSEMBLE_RELIABILITY_VERDICT. */
  readonly verdict: GPUStatusScalar;
};

/** Caller-owned packed output views. Empty or excluded floating-point results are NaN. */
export type GPUEnsembleReliabilityOutput = {
  /** One row per cell. Nonzero wherever all per-cell diagnostics were evaluated. */
  readonly validity: GraphDataView<'uint32'>;
  readonly mean: GraphDataView<'float32'>;
  /** Population standard deviation over the members (divisor memberCount). */
  readonly standardDeviation: GraphDataView<'float32'>;
  readonly empiricalCRPS: GraphDataView<'float32'>;
  readonly gaussianCRPS: GraphDataView<'float32'>;
  /** memberCount + 1 counts, ordered by the observation's zero-based rank. */
  readonly rankHistogram: GraphDataView<'uint32'>;
  readonly spreadSkill: {
    readonly cellCount: GraphDataView<'uint32'>;
    /** RMS of cell population standard deviations, with no finite-ensemble correction. */
    readonly rootMeanSquareSpread: GraphDataView<'float32'>;
    readonly rootMeanSquaredError: GraphDataView<'float32'>;
  };
  readonly reliability: {
    readonly cellCount: GraphDataView<'uint32'>;
    readonly meanProbability: GraphDataView<'float32'>;
    readonly observedFrequency: GraphDataView<'float32'>;
  };
  /** One row. Pearson statistic for a uniform rank distribution. */
  readonly chiSquareStatistic: GraphDataView<'float32'>;
  /** One row. Upper tail with memberCount degrees of freedom. NaN for sparse histograms. */
  readonly pValue: GraphDataView<'float32'>;
  /**
   * complete certifies usable settings and that every unmasked cell entered the diagnostics.
   * invalidCount counts rejected unmasked cells with usable settings. approximation is one for
   * the Gaussian CRPS and chi-square numerical approximations.
   */
  readonly status: GPUEnsembleReliabilityStatus;
};

export type GPUEnsembleReliabilityProps = {
  readonly id?: string;
  /** Packed member-major float32 values at member * cellCount + cell. */
  readonly ensemble: GraphDataView<'float32'>;
  readonly observations: GraphDataView<'float32'>;
  /** Optional nonzero selection, one uint32 per cell. */
  readonly mask?: GraphDataView<'uint32'>;
  readonly memberCount: number;
  readonly cellCount: number;
  readonly spreadBinCount: number;
  readonly probabilityBinCount: number;
  /** Replayable settings from getGPUEnsembleReliabilityParameterValues. */
  readonly parameters: GraphDataView<'uint32'>;
  readonly output: GPUEnsembleReliabilityOutput;
};

const CELL_OUTPUT_FIELDS = [
  'validity',
  'mean',
  'standardDeviation',
  'empiricalCRPS',
  'gaussianCRPS'
] as const;
const SPREAD_FIELDS = ['cellCount', 'rootMeanSquareSpread', 'rootMeanSquaredError'] as const;
const RELIABILITY_FIELDS = ['cellCount', 'meanProbability', 'observedFrequency'] as const;
const STATUS_FIELDS = [
  'complete',
  'approximation',
  'invalidCount',
  'validCount',
  'verdict'
] as const;
const SCALAR_FIELDS = ['chiSquareStatistic', 'pValue'] as const;

/** Covers local passes, the score and histogram passes, and two bounded bin-key radix sorts. */
const COMMAND_NODE_ALLOWANCE = 1024;

/**
 * Calibration diagnostics for a member-major ensemble over matched observation cells.
 *
 * Compile-time: counts and view shapes, plus whether a mask is present. Per-frame: all view
 * contents, including seed, threshold, spread bin width and significance. A cell enters every
 * diagnostic only if unmasked and all its values are finite and within the named magnitude bound.
 * Probability bins cover [0, 1]; spread bins have equal width except the open-ended last bin.
 *
 * A Pearson uniformity test first checks the rank histogram. For a rejection, a significant
 * positive/negative centered quadratic contrast and a nonsignificant linear contrast give
 * under-/over-dispersion respectively. Other rejections, including linear tilt, get their own
 * verdict. A null-test non-rejection is labeled
 * calibrated. The nominal significance assumes independent verification cells and at least five
 * expected counts per rank.
 */
export class GPUEnsembleReliability implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = COMMAND_NODE_ALLOWANCE;
  private readonly props: GPUEnsembleReliabilityProps;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUEnsembleReliabilityProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'ensemble',
      'observations',
      'mask',
      'memberCount',
      'cellCount',
      'spreadBinCount',
      'probabilityBinCount',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? ENSEMBLE_RELIABILITY_ID;
    this.id = id;
    const {memberCount, cellCount, spreadBinCount, probabilityBinCount} = snapshot;
    validateCapacity(id, 'memberCount', memberCount, 2, MAXIMUM_ENSEMBLE_RELIABILITY_MEMBER_COUNT);
    validateCapacity(id, 'cellCount', cellCount, 1, MAXIMUM_ENSEMBLE_RELIABILITY_CELL_COUNT);
    validateCapacity(
      id,
      'spreadBinCount',
      spreadBinCount,
      1,
      MAXIMUM_ENSEMBLE_RELIABILITY_BIN_COUNT
    );
    validateCapacity(
      id,
      'probabilityBinCount',
      probabilityBinCount,
      1,
      MAXIMUM_ENSEMBLE_RELIABILITY_BIN_COUNT
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const suppliedOutput = snapshot.output;
    validateRequirement(id, suppliedOutput != null, 'output must provide the required views');
    const selected = captureConstructionFields(suppliedOutput, [
      ...CELL_OUTPUT_FIELDS,
      ...SCALAR_FIELDS,
      'rankHistogram',
      'spreadSkill',
      'reliability',
      'status'
    ]);
    validateRequirement(
      id,
      selected.spreadSkill != null,
      'output.spreadSkill must provide the required views'
    );
    validateRequirement(
      id,
      selected.reliability != null,
      'output.reliability must provide the required views'
    );
    validateRequirement(
      id,
      selected.status != null,
      'output.status must provide the required views'
    );
    validateStatusFields(
      id,
      selected.status,
      STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported`
    );
    const output = Object.freeze({
      ...selected,
      spreadSkill: captureConstructionFields(selected.spreadSkill, SPREAD_FIELDS),
      reliability: captureConstructionFields(selected.reliability, RELIABILITY_FIELDS),
      status: captureConstructionFields(selected.status, STATUS_FIELDS)
    });

    const inputs = {
      ensemble: snapshot.ensemble,
      observations: snapshot.observations,
      mask: snapshot.mask,
      parameters: snapshot.parameters
    };
    const validatePort = (
      name: string,
      view: GraphDataView,
      format: 'uint32' | 'float32',
      length: number
    ) => {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    };
    validatePort('ensemble', inputs.ensemble, 'float32', memberCount * cellCount);
    validatePort('observations', inputs.observations, 'float32', cellCount);
    validatePort(
      'parameters',
      inputs.parameters,
      'uint32',
      ENSEMBLE_RELIABILITY_PARAMETER_WORD_COUNT
    );
    if (inputs.mask !== undefined) validatePort('mask', inputs.mask, 'uint32', cellCount);

    const writable: Record<string, GraphDataView> = {};
    const validateOutput = (
      name: string,
      view: GraphDataView,
      format: 'uint32' | 'float32',
      length: number
    ) => {
      const path = `output.${name}`;
      validatePort(path, view, format, length);
      writable[path] = view;
    };
    for (const name of CELL_OUTPUT_FIELDS) {
      validateOutput(name, output[name], name === 'validity' ? 'uint32' : 'float32', cellCount);
    }
    validateOutput('rankHistogram', output.rankHistogram, 'uint32', memberCount + 1);
    for (const name of SPREAD_FIELDS) {
      validateOutput(
        `spreadSkill.${name}`,
        output.spreadSkill[name],
        name === 'cellCount' ? 'uint32' : 'float32',
        spreadBinCount
      );
    }
    for (const name of RELIABILITY_FIELDS) {
      validateOutput(
        `reliability.${name}`,
        output.reliability[name],
        name === 'cellCount' ? 'uint32' : 'float32',
        probabilityBinCount
      );
    }
    for (const name of SCALAR_FIELDS) validateOutput(name, output[name], 'float32', 1);
    for (const name of STATUS_FIELDS)
      validateOutput(`status.${name}`, output.status[name], 'uint32', 1);

    validateGraphOutputsDisjointFromInputs(id, writable, inputs);
    validateDisjointWritableViews(id, writable, {strictAlignedBindings: true});
    this.views = {...inputs, ...writable};
    this.props = Object.freeze({...snapshot, output});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, id, this.views);
    // These cover the peak binding width of every derived allocation. The histogram includes
    // a private invalid-count bin; shared segmented sums require one extra offset per diagram.
    for (const [name, words, hint] of [
      ['private rank histogram', props.memberCount + 2, 'reduce memberCount'],
      ['cell scratch', props.cellCount * 4, 'reduce cellCount'],
      ['spread scale scratch', props.spreadBinCount * 2, 'reduce spreadBinCount'],
      [
        'diagram segment offsets',
        Math.max(props.spreadBinCount, props.probabilityBinCount) + 1,
        'reduce diagram bin counts'
      ]
    ] as const) {
      const byteLength = words * 4;
      validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, hint);
      validateMaximumCount(id, `${name} byteLength`, byteLength, graph.device.limits.maxBufferSize);
    }
    validateMaximumCount(
      id,
      'storage bindings per kernel',
      8,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    return getEnsembleReliabilityNodes(graph, id, props);
  }
}
