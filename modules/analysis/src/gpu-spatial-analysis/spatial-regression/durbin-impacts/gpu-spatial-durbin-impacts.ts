// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUApproximationStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSpatialLagImpacts, GPU_SPATIAL_LAG_IMPACTS_STRIDE} from '../gpu-spatial-lag-impacts';
import type {GPUSpatialLagMaximumLikelihoodOutput} from '../gpu-spatial-lag-maximum-likelihood';
import {
  GPU_SPATIAL_LAG_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT,
  GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE
} from '../spatial-maximum-likelihood-parameters';
import {GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER} from '../spatial-weights-traces-parameters';
import {getSpatialDurbinImpactsKernel} from './spatial-durbin-impacts-kernel';

const OPERATION = 'GPUSpatialDurbinImpacts';

export type GPUSpatialDurbinImpactsOutput = {
  /** `predictorCount * 3` float32 values, `[direct, indirect, total]` in original predictor order. */
  impacts: GraphDataView<'float32'>;
  /** Optional one-word uint32 `approximation` set to 1 on every submission to identify the method. */
  status?: GPUApproximationStatusPort;
};

export type GPUSpatialDurbinImpactsProps = {
  /** Graph node and scratch prefix. Defaults to `'spatial-durbin-impacts'`. */
  id?: string;
  /** The Durbin ML output with all three weight moment views supplied. Convergence is diagnostic. */
  fit: Pick<GPUSpatialLagMaximumLikelihoodOutput, 'table' | 'status'> &
    Required<
      Pick<GPUSpatialLagMaximumLikelihoodOutput, 'powerTraces' | 'powerSums' | 'infinityNorm'>
    >;
  /** Number of original predictors, excluding the intercept and lagged columns. */
  predictorCount: number;
  /** Same zero-based selection and order as in the fit. Omit when every column was lagged in order. */
  laggedPredictorColumns?: readonly number[];
  /** Number of rows of the weights the moments describe. */
  rowCount: number;
  /** Highest power of W used, at most the number of moments written by the fit. */
  maximumPower: number;
  output: GPUSpatialDurbinImpactsOutput;
};

/**
 * Consumes the Durbin fit table `[intercept, beta..., theta..., rho]` and the moments of its W.
 * Direct is the mean diagonal of `(I - rho W)^-1 (beta I + theta W)`, total is the mean row
 * sum, and indirect is the mean off-diagonal row sum. A predictor omitted from the lagged
 * design has theta = 0, so it uses the unmodified spatial lag impacts.
 *
 * The finite series retains terms through W^maximumPower. With `t = rho * ||W||_inf`,
 * `|t| < 1`, and exact moments, the omitted matrix has infinity norm bounded by
 * `|rho * beta + theta| * ||W||_inf * |t|^maximumPower / (1 - |t|)`. Stochastic moments
 * add sampling error. Float32 accumulation and output range limit numerical accuracy.
 * Nonzero fit code or an inadmissible rho/norm produces NaN impacts. The fit's optional
 * convergence flag describes stationarity, so successful boundary fits remain admissible.
 * Nonfinite coefficients invalidate their predictor's row. The nonzero-theta path requires
 * `rho * beta + theta` to evaluate to a finite float32. An overflow here writes NaN to the
 * entire row even when the exact scaled effects would be finite.
 *
 * Per-frame: fit and moment view contents. Compile-time: counts, lagged column mapping,
 * maximum power, and the shape and presence of every view. The fit and its output views
 * must describe the same weights and column mapping used to construct this contributor.
 */
export class GPUSpatialDurbinImpacts implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount = 2;
  private readonly fit: Readonly<GPUSpatialDurbinImpactsProps['fit']>;
  private readonly laggedCoefficientRows: readonly number[];
  private readonly maximumPower: number;
  private readonly rhoIndex: number;
  private readonly rowCount: number;
  private readonly output: Readonly<GPUSpatialDurbinImpactsOutput>;

  constructor(input: GPUSpatialDurbinImpactsProps) {
    const props = captureConstructionFields(input, [
      'id',
      'fit',
      'predictorCount',
      'laggedPredictorColumns',
      'rowCount',
      'maximumPower',
      'output'
    ]);
    const id = props.id ?? 'spatial-durbin-impacts';
    this.id = id;
    const identity = {id, contributor: OPERATION};
    const {predictorCount, rowCount, maximumPower} = props;
    const maximumDesignColumns = GPU_SPATIAL_LAG_MAXIMUM_LIKELIHOOD_MAXIMUM_PREDICTOR_COUNT;
    validateCapacity(id, 'predictorCount', predictorCount, 1, maximumDesignColumns - 1);
    validateCapacity(id, 'rowCount', rowCount);
    validateCapacity(id, 'maximumPower', maximumPower, 1, GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER);
    this.rowCount = rowCount;
    this.maximumPower = maximumPower;

    const requestedColumns = props.laggedPredictorColumns;
    validateRequirement(
      id,
      requestedColumns === undefined || Array.isArray(requestedColumns),
      'laggedPredictorColumns must be an array of predictor indices'
    );
    const laggedColumns =
      requestedColumns === undefined
        ? Array.from({length: predictorCount}, (_, column) => column)
        : Array.from(requestedColumns);
    validateCapacity(
      id,
      'laggedPredictorColumns.length',
      laggedColumns.length,
      1,
      Math.min(predictorCount, maximumDesignColumns - predictorCount)
    );
    const coefficientRows = new Array<number>(predictorCount).fill(0);
    for (const [laggedIndex, column] of laggedColumns.entries()) {
      validateCapacity(id, 'laggedPredictorColumns entry', column, 0, predictorCount - 1);
      validateRequirement(
        id,
        coefficientRows[column] === 0,
        'laggedPredictorColumns must contain unique indices'
      );
      coefficientRows[column] = 1 + predictorCount + laggedIndex;
    }
    this.laggedCoefficientRows = Object.freeze(coefficientRows);
    this.rhoIndex = 1 + predictorCount + laggedColumns.length;

    validateRequirement(
      id,
      typeof props.fit === 'object' && props.fit !== null,
      'fit must supply the Durbin table, moments and solver status'
    );
    const fit = captureConstructionFields(props.fit, [
      'table',
      'powerTraces',
      'powerSums',
      'infinityNorm',
      'status'
    ]);
    validateRequirement(
      id,
      typeof fit.status === 'object' && fit.status !== null,
      'fit.status must supply a one-word code view'
    );
    validateStatusFields(
      id,
      fit.status,
      ['code', 'converged'],
      field => `fit.status.${String(field)} is unsupported; use code and optional converged`
    );
    const status = captureConstructionFields(fit.status, ['code', 'converged']);
    validateSinglePackedView(status.code, ['uint32'], identity, 'fit.status.code');
    validateCapacity(id, 'fit.status.code.length', status.code.length, 1, 1);
    if (status.converged !== undefined) {
      validateSinglePackedView(status.converged, ['uint32'], identity, 'fit.status.converged');
      validateCapacity(id, 'fit.status.converged.length', status.converged.length, 1, 1);
    }
    this.fit = {...fit, status};
    validateSinglePackedView(fit.table, ['float32'], identity, 'fit.table');
    const tableLength = (this.rhoIndex + 1) * GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE;
    validateRequirement(
      id,
      fit.table.length >= tableLength,
      `fit.table must hold at least ${tableLength} float32 values`
    );
    for (const field of ['powerTraces', 'powerSums'] as const) {
      const view = fit[field];
      validateSinglePackedView(view, ['float32'], identity, `fit.${field}`);
      validateRequirement(
        id,
        view.length >= maximumPower,
        `fit.${field} must hold maximumPower (${maximumPower}) float32 values`
      );
    }
    validateSinglePackedView(fit.infinityNorm, ['float32'], identity, 'fit.infinityNorm');
    validateCapacity(id, 'fit.infinityNorm.length', fit.infinityNorm.length);

    validateRequirement(
      id,
      typeof props.output === 'object' && props.output !== null,
      'output must supply an impacts view'
    );
    const output = captureConstructionFields(props.output, ['impacts', 'status']);
    validateRequirement(
      id,
      output.status === undefined || (typeof output.status === 'object' && output.status !== null),
      'output.status must be a record of approximation views when supplied'
    );
    const outputStatus =
      output.status === undefined
        ? undefined
        : captureWritableStatusFields(id, output.status, ['approximation']);
    const {impacts} = output;
    const approximation = outputStatus?.approximation;
    validateSinglePackedView(impacts, ['float32'], identity, 'output.impacts');
    validateRequirement(
      id,
      impacts.length >= predictorCount * GPU_SPATIAL_LAG_IMPACTS_STRIDE,
      'output.impacts must hold predictorCount * 3 float32 values'
    );
    if (approximation !== undefined) {
      validateSinglePackedView(approximation, ['uint32'], identity, 'output.status.approximation');
      validateCapacity(id, 'output.status.approximation.length', approximation.length, 1, 1);
    }
    validateDisjointWritableViews(id, {
      'output.impacts': impacts,
      'output.status.approximation': approximation
    });
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.impacts': impacts, 'output.status.approximation': approximation},
      {
        'fit.table': fit.table,
        'fit.powerTraces': fit.powerTraces,
        'fit.powerSums': fit.powerSums,
        'fit.infinityNorm': fit.infinityNorm,
        'fit.status.code': status.code,
        'fit.status.converged': status.converged
      }
    );
    this.output = {impacts, status: outputStatus};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, fit, output, maximumPower, rowCount, rhoIndex, laggedCoefficientRows} = this;
    const {table, powerTraces, powerSums, infinityNorm} = fit;
    const {code} = fit.status;
    const {impacts} = output;
    const approximation = output.status?.approximation;
    const views = {table, powerTraces, powerSums, infinityNorm, code, impacts, approximation};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);

    const predictorCount = laggedCoefficientRows.length;
    const scratchLength = predictorCount * GPU_SPATIAL_LAG_IMPACTS_STRIDE;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'lag impact scratch',
      scratchLength * Float32Array.BYTES_PER_ELEMENT,
      'reduce predictorCount'
    );
    const ordinaryImpacts = createContributorTransientView(
      graph,
      `${id}-internal-lag-impacts`,
      'float32',
      scratchLength
    );
    const lag = new GPUSpatialLagImpacts({
      id: `${id}-lag`,
      coefficients: table,
      coefficientStride: GPU_SPATIAL_MAXIMUM_LIKELIHOOD_TABLE_STRIDE,
      rhoIndex,
      predictorCount,
      rowCount,
      maximumPower,
      traces: {powerTraces, powerSums, infinityNorm},
      status: code,
      output: {impacts: ordinaryImpacts}
    });
    return [
      ...lag.getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-impacts`,
        operation: OPERATION,
        variant: 'impacts',
        // contract-allow: single-invocation Durbin evaluator walks only the weight power axis, capped at GPU_SPATIAL_WEIGHTS_TRACES_MAXIMUM_POWER = 256.
        invocationCount: predictorCount,
        bindings: [
          {name: 'table', view: table, type: 'f32', access: 'read'},
          {name: 'powerTraces', view: powerTraces, type: 'f32', access: 'read'},
          {name: 'powerSums', view: powerSums, type: 'f32', access: 'read'},
          {name: 'infinityNorm', view: infinityNorm, type: 'f32', access: 'read'},
          {name: 'ordinaryImpacts', view: ordinaryImpacts, type: 'f32', access: 'read'},
          {name: 'impacts', view: impacts, type: 'f32', access: 'read_write'},
          ...(approximation
            ? [
                {
                  name: 'approximation',
                  view: approximation,
                  type: 'u32',
                  access: 'read_write'
                } as const
              ]
            : [])
        ],
        ...getSpatialDurbinImpactsKernel({
          rowCount,
          maximumPower,
          rhoIndex,
          laggedCoefficientRows,
          hasApproximation: approximation !== undefined
        })
      })
    ];
  }
}
