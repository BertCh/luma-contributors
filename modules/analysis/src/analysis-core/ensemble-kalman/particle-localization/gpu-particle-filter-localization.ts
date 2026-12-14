// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../contracts/status';
import {validateWritableImportHandles} from '../../counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../kernels/gpu-contributor-utils';
import {getParticleLocalizationNodes} from './particle-localization-nodes';
import {
  captureParticleLocalizationObservation,
  type GPUParticleFilterLocalizationObservation,
  type ParticleLocalizationObservation
} from './particle-localization-observation';
import {
  MAXIMUM_PARTICLE_LOCALIZATION_COUNT,
  PARTICLE_LOCALIZATION_ID,
  PARTICLE_LOCALIZATION_PARAMETER_COUNT,
  PARTICLE_LOCALIZATION_RANDOM_KEY_COUNT,
  PARTICLE_LOCALIZATION_STATUS_FIELDS
} from './particle-localization-parameters';

export type GPUParticleFilterLocalizationStatus = Required<
  GPUApproximationStatusPort &
    GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
>;

export type GPUParticleFilterLocalizationOutput = {
  /** Next state's [x, y, heading] in particle order. Invalid slots contain three NaNs. */
  poses: GraphDataView<'float32x3'>;
  /** Next state's weights. Resampling gives each new slot weight 1 / particleCount. */
  weights: GraphDataView<'float32'>;
  /** Normalized posterior before resampling, indexed by input particle row. */
  posteriorWeights: GraphDataView<'float32'>;
  /** Input particle row for each next-state slot, or 0xffffffff when the slot has zero mass. */
  ancestorIds: GraphDataView<'uint32'>;
  /** One for a populated next-state slot, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** One row [weighted mean x, weighted mean y, circular mean heading], before resampling. */
  estimate: GraphDataView<'float32x3'>;
  /** One pre-resampling ESS value. Zero when there is no posterior. */
  effectiveSampleSize: GraphDataView<'float32'>;
  /** One word. One if systematic resampling ran, zero otherwise. */
  resampled: GraphDataView<'uint32'>;
  /** One uint32 row per field. All fields are overwritten on every submission. */
  status: GPUParticleFilterLocalizationStatus;
};

export type GPUParticleFilterLocalizationProps = {
  id?: string;
  particleCount: number;
  /** Native planar positions in a shared local frame, with counterclockwise headings in radians. */
  spatialContext?: GPUSpatialContext;
  /** [x, y, heading] of each prior particle. */
  poses: GraphDataView<'float32x3'>;
  /** Finite nonnegative prior masses. Equal positive masses give a uniform prior. */
  weights: GraphDataView<'float32'>;
  observation: GPUParticleFilterLocalizationObservation;
  /** Seven float32 words from getGPUParticleFilterLocalizationParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Three uint32 words from getGPUParticleFilterLocalizationRandomKeyValues. */
  randomKey: GraphDataView<'uint32'>;
  output: GPUParticleFilterLocalizationOutput;
};

/** @internal Read-only construction fields passed to the graph declaration. */
export type ParticleLocalizationState = Readonly<{
  particleCount: number;
  poses: GraphDataView<'float32x3'>;
  weights: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  randomKey: GraphDataView<'uint32'>;
  observation: ParticleLocalizationObservation;
  output: Readonly<GPUParticleFilterLocalizationOutput>;
}>;

// A packed scan covers up to sixteen 256-row blocks, with at most three command nodes. Leave
// one additional command for upstream changes to GPUScan within the supported peer version.
const SCAN_COMMAND_NODE_ALLOWANCE = 4;
// Includes one range validation dispatch or one occupancy affine upload. The range route also
// selects the low limb of its reference in a separate dispatch.
const PARTICLE_LOCALIZATION_COMMAND_NODE_COUNT = 12;

/**
 * One bootstrap particle-filter step for planar poses. Propagate independent body-frame Gaussian
 * increments, weight by prior mass and one observation, and optionally resample the posterior.
 * Resampling uses a single counter-based uniform offset, selected by seed, scenario and step.
 * Float32 masses determine normalized weights, ESS and pose estimate. Quantized masses feed
 * the inclusive scan for ancestor selection.
 * The range route carries double-single residuals through likelihood centering.
 * If the weighted heading resultant is at most 1e-6, only the heading estimate is NaN.
 *
 * Compile-time: particleCount, spatialContext, observation kind, raster metadata and view layouts.
 * Per-frame: contents of the prior, observation, parameter and random-key views. The caller owns
 * all input and output views. The graph owns scratch. Per-particle output tails stay untouched.
 *
 * Zero and positive subnormal prior masses are inactive. Malformed participating particle rows and a
 * malformed range observation each increment invalidCount once.
 * Missing occupancy support and occupied cells simply receive zero likelihood. With no posterior,
 * all weights and ESS are zero, every pose and the estimate are NaN, ancestor IDs are missing,
 * resampled is zero and unresolvedCount is particleCount. Complete certifies a usable step with
 * no malformed input rows encountered by the step. Approximation is one when resampling uses
 * the quantized CDF.
 */
export class GPUParticleFilterLocalization implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly state: ParticleLocalizationState;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUParticleFilterLocalizationProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'particleCount',
      'spatialContext',
      'poses',
      'weights',
      'observation',
      'parameters',
      'randomKey',
      'output'
    ]);
    const id = snapshot.id ?? PARTICLE_LOCALIZATION_ID;
    const identity = {id, contributor: 'GPUParticleFilterLocalization'};
    const {particleCount, poses, weights, parameters, randomKey} = snapshot;
    validateCapacity(
      identity,
      'particleCount',
      particleCount,
      1,
      MAXIMUM_PARTICLE_LOCALIZATION_COUNT
    );
    const spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      metrics: ['native'],
      measure: 'distance'
    });
    validateSinglePackedView(poses, ['float32x3'], identity, 'poses');
    validateViewLength(identity, 'poses', poses, particleCount);
    validateSinglePackedView(weights, ['float32'], identity, 'weights');
    validateViewLength(identity, 'weights', weights, particleCount);
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(identity, 'parameters', parameters, PARTICLE_LOCALIZATION_PARAMETER_COUNT);
    validateSinglePackedView(randomKey, ['uint32'], identity, 'randomKey');
    validateViewLength(identity, 'randomKey', randomKey, PARTICLE_LOCALIZATION_RANDOM_KEY_COUNT);
    const observation = captureParticleLocalizationObservation(identity, snapshot.observation);

    validateRequirement(
      identity,
      snapshot.output !== null && typeof snapshot.output === 'object',
      'output must provide the particle, estimate and status views'
    );
    const output = captureConstructionFields(snapshot.output, [
      'poses',
      'weights',
      'posteriorWeights',
      'ancestorIds',
      'validity',
      'estimate',
      'effectiveSampleSize',
      'resampled',
      'status'
    ]);
    validateRequirement(
      identity,
      output.status !== null && typeof output.status === 'object',
      'output.status must provide the named uint32 scalar views'
    );
    const status = captureWritableStatusFields(
      identity,
      output.status,
      PARTICLE_LOCALIZATION_STATUS_FIELDS
    );
    const outputs: Record<string, GraphDataView> = {};
    for (const [field, format] of [
      ['poses', 'float32x3'],
      ['weights', 'float32'],
      ['posteriorWeights', 'float32'],
      ['ancestorIds', 'uint32'],
      ['validity', 'uint32']
    ] as const) {
      const path = `output.${field}`;
      const view = output[field];
      validateSinglePackedView(view, [format], identity, path);
      validateRequirement(
        identity,
        view.length >= particleCount,
        `${path} must have at least ${particleCount} rows`
      );
      outputs[path] = view;
    }
    for (const [field, format] of [
      ['estimate', 'float32x3'],
      ['effectiveSampleSize', 'float32'],
      ['resampled', 'uint32']
    ] as const) {
      const path = `output.${field}`;
      const view = output[field];
      validateSinglePackedView(view, [format], identity, path);
      validateViewLength(identity, path, view, 1);
      outputs[path] = view;
    }
    for (const field of PARTICLE_LOCALIZATION_STATUS_FIELDS) {
      const path = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], identity, path);
      validateViewLength(identity, path, status[field], 1);
      outputs[path] = status[field];
    }
    const inputs = {
      poses,
      weights,
      parameters,
      randomKey,
      ...(observation.kind === 'occupancy'
        ? {
            'observation.band.storage.values': observation.values,
            'observation.band.validity': observation.validity
          }
        : {'observation.values': observation.values})
    };
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    const views = {...inputs, ...outputs};
    for (const [name, view] of Object.entries(views)) {
      if (view) {
        validateRequirement(
          identity,
          (view.buffer.usage & Buffer.STORAGE) !== 0,
          `${name} buffer usage must include Buffer.STORAGE`
        );
      }
    }
    this.estimatedCommandNodeCount =
      PARTICLE_LOCALIZATION_COMMAND_NODE_COUNT +
      SCAN_COMMAND_NODE_ALLOWANCE +
      Number(observation.kind === 'range');
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.spatialContext = spatialContext;
    this.state = Object.freeze({
      particleCount,
      poses,
      weights,
      parameters,
      randomKey,
      observation,
      output: Object.freeze({...output, status})
    });
    this.views = Object.freeze(views);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    return getParticleLocalizationNodes(graph, this.id, this.state);
  }
}
