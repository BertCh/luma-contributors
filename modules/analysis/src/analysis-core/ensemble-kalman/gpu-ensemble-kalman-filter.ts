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
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../contracts/status';
import {validateWritableImportHandles} from '../counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {
  DEFAULT_ENSEMBLE_KALMAN_ITERATIONS,
  ENSEMBLE_KALMAN_ID,
  ENSEMBLE_KALMAN_PARAMETER_COUNT,
  ENSEMBLE_KALMAN_STATUS_FIELDS,
  ENSEMBLE_KALMAN_TILE_CELL_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS,
  MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT,
  MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT
} from './ensemble-kalman-parameters';
import {getEnsembleKalmanNodes} from './ensemble-kalman-nodes';

/** 'stochastic' uses all accepted observations; 'letkf' uses a separate local solve per cell. */
export type GPUEnsembleKalmanFilterMethod = 'stochastic' | 'letkf';

export type GPUEnsembleKalmanFilterObservations = {
  /** Row-major grid cell index sampled by each observation. Repeated cells are allowed. */
  cellRows: GraphDataView<'uint32'>;
  /** One [observed value, error variance] pair per observation. Errors are independent. */
  values: GraphDataView<'float32x2'>;
  /** Optional uint32 row mask. Zero skips the observation without reporting an invalid row. */
  mask?: GraphDataView<'uint32'>;
};

export type GPUEnsembleKalmanFilterStatus = Required<
  GPUApproximationStatusPort &
    GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    GPUIterationStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
>;

export type GPUEnsembleKalmanFilterOutput = {
  /** Cell-major analysis, with memberCount consecutive float32 values per cell. */
  values: GraphDataView<'float32'>;
  /** One flag per cell. Zero means its members are NaN. Finite budget-limited output is valid. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 row per field. All fields are rewritten on each submission. */
  status: GPUEnsembleKalmanFilterStatus;
};

export type GPUEnsembleKalmanFilterProps = {
  id?: string;
  method: GPUEnsembleKalmanFilterMethod;
  width: number;
  height: number;
  memberCount: number;
  /** LETKF only. Maximum Jacobi sweeps per cell, including zero. Defaults to 16. */
  maximumIterations?: number;
  /** Cell-major scalar background ensemble, in row-major order on a unit-spaced 2D grid. */
  background: GraphDataView<'float32'>;
  observations: GPUEnsembleKalmanFilterObservations;
  /** Stochastic only. Independent standard normal draws in observation-major, then member order. */
  perturbations?: GraphDataView<'float32'>;
  /** Exactly two float32 words written by getGPUEnsembleKalmanFilterParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUEnsembleKalmanFilterOutput;
};

type EnsembleKalmanSnapshot = Readonly<
  Omit<GPUEnsembleKalmanFilterProps, 'observations' | 'output'> & {
    observations: Readonly<GPUEnsembleKalmanFilterObservations>;
    output: Readonly<
      Omit<GPUEnsembleKalmanFilterOutput, 'status'> & {
        status: Readonly<GPUEnsembleKalmanFilterStatus>;
      }
    >;
  }
>;

/**
 * One GPU analysis step for a scalar ensemble on a unit-spaced, nonperiodic 2D simulation grid.
 * Reference tier. LETKF explicitly scans up to 128 point observations per cell and uses a bounded
 * dense eigensolve of order up to 64. Stochastic EnKF factors one global augmented system by QR.
 * Local transforms share bounded storage across tiles. Centered differences and increments must
 * fit float32. With no selected observations and unit inflation, the GPU copies finite members.
 *
 * Compile-time: id, method, width, height, memberCount, maximumIterations and view layouts.
 * Per-frame: contents of the views. Stochastic draws can be supplied by GPUCounterRandomStream.
 * The caller owns every input/output view. The graph owns scratch.
 *
 * A masked observation is skipped. A malformed unmasked observation is skipped and increments
 * invalidCount once. A cell with nonfinite background or failed analysis has validity zero and
 * increments unresolvedCount. The largest sweep count across cells is iterationCount. Any local
 * budget exit sets iterationLimitReached and approximation. Converged means all cells successfully
 * finished their solves for the accepted observations. Complete also requires zero invalid rows.
 * With no accepted observations, valid cells publish the inflated background.
 *
 * LETKF follows Hunt, Kostelich and Szunyogh (2007), equations 20–25 and algorithm steps 5–8,
 * doi:10.1016/j.physd.2006.11.008. Stochastic EnKF uses the perturbed observations of Burgers,
 * van Leeuwen and Evensen (1998).
 */
export class GPUEnsembleKalmanFilter implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: EnsembleKalmanSnapshot;
  readonly cellCount: number;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly inputViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPUEnsembleKalmanFilterProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'method',
      'width',
      'height',
      'memberCount',
      'maximumIterations',
      'background',
      'observations',
      'perturbations',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? ENSEMBLE_KALMAN_ID;
    const identity = {id, contributor: 'GPUEnsembleKalmanFilter'};
    validateOption(identity, 'method', snapshot.method, ['stochastic', 'letkf']);
    validateCapacity(identity, 'width', snapshot.width, 1, MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT);
    validateCapacity(identity, 'height', snapshot.height, 1, MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT);
    const cellCount = snapshot.width * snapshot.height;
    validateCapacity(identity, 'width * height', cellCount, 1, MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT);
    validateCapacity(
      identity,
      'memberCount',
      snapshot.memberCount,
      2,
      MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT
    );
    const isLocal = snapshot.method === 'letkf';
    validateRequirement(
      identity,
      isLocal || snapshot.maximumIterations === undefined,
      'maximumIterations must be omitted for the stochastic method'
    );
    const maximumIterations = isLocal
      ? (snapshot.maximumIterations ?? DEFAULT_ENSEMBLE_KALMAN_ITERATIONS)
      : 0;
    validateCapacity(
      identity,
      'maximumIterations',
      maximumIterations,
      0,
      MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS
    );
    validateRequirement(
      identity,
      isLocal ? snapshot.perturbations === undefined : snapshot.perturbations != null,
      'perturbations must be supplied for stochastic and omitted for letkf'
    );
    validateRequirement(
      identity,
      Boolean(snapshot.observations),
      'observations must provide cellRows and values'
    );
    validateRequirement(
      identity,
      Boolean(snapshot.output),
      'output must provide values, validity and status'
    );

    const observations = captureConstructionFields(snapshot.observations, [
      'cellRows',
      'values',
      'mask'
    ]);
    const output = captureConstructionFields(snapshot.output, ['values', 'validity', 'status']);
    validateRequirement(
      identity,
      output.status !== null && typeof output.status === 'object',
      'output.status must provide the named uint32 status views'
    );
    const status = captureWritableStatusFields(
      identity,
      output.status,
      ENSEMBLE_KALMAN_STATUS_FIELDS
    );
    const ensembleLength = cellCount * snapshot.memberCount;
    validateSinglePackedView(snapshot.background, ['float32'], identity, 'background');
    validateViewLength(identity, 'background', snapshot.background, ensembleLength);
    validateSinglePackedView(observations.cellRows, ['uint32'], identity, 'observations.cellRows');
    const observationCount = observations.cellRows.length;
    validateCapacity(
      identity,
      'observations.cellRows.length',
      observationCount,
      0,
      MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT
    );
    validateSinglePackedView(observations.values, ['float32x2'], identity, 'observations.values');
    validateViewLength(identity, 'observations.values', observations.values, observationCount);
    if (observations.mask !== undefined) {
      validateSinglePackedView(observations.mask, ['uint32'], identity, 'observations.mask');
      validateViewLength(identity, 'observations.mask', observations.mask, observationCount);
    }
    if (!isLocal) {
      const perturbations = snapshot.perturbations!;
      validateSinglePackedView(perturbations, ['float32'], identity, 'perturbations');
      validateViewLength(
        identity,
        'perturbations',
        perturbations,
        observationCount * snapshot.memberCount
      );
    }
    validateSinglePackedView(snapshot.parameters, ['float32'], identity, 'parameters');
    validateViewLength(
      identity,
      'parameters',
      snapshot.parameters,
      ENSEMBLE_KALMAN_PARAMETER_COUNT
    );
    validateSinglePackedView(output.values, ['float32'], identity, 'output.values');
    validateRequirement(
      identity,
      output.values.length >= ensembleLength,
      `output.values must have at least ${ensembleLength} rows`
    );
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateRequirement(
      identity,
      output.validity.length >= cellCount,
      `output.validity must have at least ${cellCount} rows`
    );
    const outputs: Record<string, GraphDataView> = {
      'output.values': output.values,
      'output.validity': output.validity
    };
    for (const field of ENSEMBLE_KALMAN_STATUS_FIELDS) {
      const path = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], identity, path);
      validateViewLength(identity, path, status[field], 1);
      outputs[path] = status[field];
    }
    const inputs = {
      background: snapshot.background,
      'observations.cellRows': observations.cellRows,
      'observations.values': observations.values,
      'observations.mask': observations.mask,
      perturbations: snapshot.perturbations,
      parameters: snapshot.parameters
    };
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      if (!view?.length) continue;
      validateRequirement(
        identity,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} buffer usage must include Buffer.STORAGE`
      );
    }
    // Reset and publish surround either a single prior update, local tiles, or a global solve and apply.
    this.estimatedCommandNodeCount =
      observationCount === 0
        ? 3
        : isLocal
          ? 3 + Math.ceil(cellCount / ENSEMBLE_KALMAN_TILE_CELL_COUNT)
          : 5;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = Object.freeze({
      ...snapshot,
      observations,
      output: Object.freeze({...output, status})
    });
    this.cellCount = cellCount;
    this.maximumIterations = maximumIterations;
    this.inputViews = Object.freeze(inputs);
    this.outputViews = Object.freeze(outputs);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const views = {...this.inputViews, ...this.outputViews};
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(views));
    // Empty observation views are accepted but are never bound to a kernel.
    const boundViews = Object.fromEntries(Object.entries(views).filter(([, view]) => view?.length));
    validateGraphChunkBindingRanges(graph, this.id, boundViews);
    return getEnsembleKalmanNodes(graph, this);
  }
}
