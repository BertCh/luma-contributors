// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {assertCompatibleGPUVerticalDatums} from '../../analysis-core/contracts/vertical-datum';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  captureVarianceProductGrid,
  getVarianceBandShader,
  getVarianceInputShader,
  planVarianceBand,
  planVarianceInput,
  preflightVarianceProduct,
  snapshotVarianceProductStatus,
  validateVarianceBandCalibrationView,
  validateVarianceProductPorts,
  validateVarianceProductView,
  type GPUVarianceProductInput,
  type GPUVarianceProductStatus,
  type VarianceInputPlan
} from './variance-products-inputs';
import {
  createPackedCovarianceNode,
  createPackedVarianceEstimateNode,
  createVarianceProductScratch,
  createVarianceProductStatusNode,
  getVarianceChangeScratchLayout,
  CHANGE_VARIANCE_RANGE_WGSL,
  VARIANCE_COVARIANCE_WGSL,
  VARIANCE_FINITE_WGSL,
  VARIANCE_NORMAL_TAIL_WGSL
} from './variance-products-kernels';
import {CHANGE_SIGNIFICANCE_ID} from './variance-products-parameters';

/** Caller-owned outputs. Each cell has one row and each output has its own buffer. */
export type GPURasterChangeSignificanceOutput = {
  /** Signed estimate after minus before, in the units of the means. NaN at invalid cells. */
  difference: GraphDataView<'float32'>;
  /** Variance of the difference, in squared mean units. NaN at invalid cells. */
  variance: GraphDataView<'float32'>;
  /** Two-sided Gaussian p-value for zero change, or NaN at invalid cells. */
  pValue: GraphDataView<'float32'>;
  /** One when all three cell outputs are usable, otherwise zero. */
  validity: GraphDataView<'uint32'>;
  status: GPUVarianceProductStatus;
};

/** Independence is explicit. The covariance band gives same-cell cross-epoch covariance. */
export type GPURasterChangeSignificanceDependence =
  | {kind: 'independent'; covariance?: never; calibration?: never}
  | {
      kind: 'covariance';
      covariance: GPURasterBufferBand<'float32'>;
      /** Optional live calibration, three float32 words. Overrides covariance band metadata. */
      calibration?: GraphDataView<'float32'>;
    };

export type GPURasterChangeSignificanceProps = {
  id?: string;
  /** Both epochs and any covariance band use this same grid. */
  grid: GPURasterMetadata;
  before: GPUVarianceProductInput;
  after: GPUVarianceProductInput;
  dependence: GPURasterChangeSignificanceDependence;
  output: GPURasterChangeSignificanceOutput;
};

/**
 * Tests zero change per cell under a Gaussian difference model, with variance
 * Var(before) + Var(after) - 2 Cov(before, after). Perfectly correlated epochs are allowed.
 * A zero difference variance gives p = 1 for equal means and p = 0 for unequal means.
 * Missing values, negative or subnormal variance words, infeasible covariance and nonfinite
 * results give NaN and validity zero. Change variance rounded to the largest finite float32 is
 * also invalid because that word can conceal overflow. status.approximation is one.
 *
 * Per-frame: all view contents, including covariance, optional live calibration, and producer status. Compile-time: grid,
 * input kinds, band metadata, dependence kind, views and layouts. The caller supplies co-registered
 * cells in matching units and supports. The resulting p-values are per pixel and unadjusted.
 */
export class GPURasterChangeSignificance implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly cellCount: number;
  private readonly before: VarianceInputPlan;
  private readonly after: VarianceInputPlan;
  private readonly covariance?: ReturnType<typeof planVarianceBand>;
  private readonly covarianceCalibration?: GraphDataView<'float32'>;
  private readonly output: Readonly<GPURasterChangeSignificanceOutput>;

  constructor(props: GPURasterChangeSignificanceProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'before',
      'after',
      'dependence',
      'output'
    ]);
    const id = fields.id ?? CHANGE_SIGNIFICANCE_ID;
    this.id = id;
    const {grid, cellCount} = captureVarianceProductGrid(id, fields.grid);
    this.cellCount = cellCount;
    this.before = planVarianceInput(id, 'before', fields.before, grid, this.cellCount);
    this.after = planVarianceInput(id, 'after', fields.after, grid, this.cellCount);
    if ('bands' in this.before && 'bands' in this.after) {
      assertCompatibleGPUVerticalDatums(
        id,
        this.before.bands.mean.verticalDatum,
        this.after.bands.mean.verticalDatum,
        'before.mean.verticalDatum'
      );
    }
    const beforeSampling = this.before.sampling;
    const afterSampling = this.after.sampling;
    if (beforeSampling && afterSampling) {
      validateRequirement(
        id,
        beforeSampling.cameraParameters === afterSampling.cameraParameters &&
          beforeSampling.cameraKind === afterSampling.cameraKind &&
          beforeSampling.depthKind === afterSampling.depthKind &&
          beforeSampling.splatDepth === afterSampling.splatDepth,
        'before and after splat-depth estimates must share cameraParameters, cameraKind, depthKind and splatDepth'
      );
    }
    validateRequirement(
      id,
      fields.dependence != null,
      'dependence must explicitly specify independence or covariance'
    );
    const dependence = captureConstructionFields(fields.dependence, [
      'kind',
      'covariance',
      'calibration'
    ]);
    validateRequirement(
      id,
      dependence.kind === 'independent' || dependence.kind === 'covariance',
      "dependence.kind must be 'independent' or 'covariance'"
    );
    if (dependence.kind === 'covariance') {
      validateRequirement(id, dependence.covariance != null, 'dependence.covariance must be given');
      this.covariance = planVarianceBand(
        id,
        'dependence.covariance',
        dependence.covariance,
        this.cellCount
      );
      if (dependence.calibration !== undefined) {
        validateVarianceBandCalibrationView(
          id,
          'dependence.calibration',
          dependence.calibration,
          1
        );
        this.covarianceCalibration = dependence.calibration;
      }
    } else {
      validateRequirement(
        id,
        dependence.covariance === undefined,
        'dependence.covariance must be absent when independent'
      );
      validateRequirement(
        id,
        dependence.calibration === undefined,
        'dependence.calibration must be absent when independent'
      );
    }

    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, [
      'difference',
      'variance',
      'pValue',
      'validity',
      'status'
    ]);
    const status = snapshotVarianceProductStatus(id, output.status);
    for (const name of ['difference', 'variance', 'pValue'] as const) {
      validateVarianceProductView(id, `output.${name}`, output[name], 'float32', this.cellCount);
    }
    validateVarianceProductView(id, 'output.validity', output.validity, 'uint32', this.cellCount);
    this.output = {...output, status};
    validateVarianceProductPorts(id, this.getInputViews(), this.getOutputViews(), {
      'before.mean.cameraParameters': beforeSampling?.cameraParameters,
      'after.mean.cameraParameters': afterSampling?.cameraParameters
    });
  }

  private getInputViews() {
    return {
      ...this.before.views,
      ...this.after.views,
      'dependence.covariance.storage.values': this.covariance?.values,
      'dependence.covariance.validity': this.covariance?.validity,
      'dependence.calibration': this.covarianceCalibration
    };
  }

  private getOutputViews() {
    const {difference, variance, pValue, validity, status} = this.output;
    return {
      'output.difference': difference,
      'output.variance': variance,
      'output.pValue': pValue,
      'output.validity': validity,
      'output.status.approximation': status.approximation,
      'output.status.inputIncomplete': status.inputIncomplete
    };
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, cellCount, before, after, covariance, covarianceCalibration, output} = this;
    const operation = 'GPURasterChangeSignificance';
    const beforeShader = getVarianceInputShader(before);
    const afterShader = getVarianceInputShader(after);
    const covarianceShader =
      covariance &&
      getVarianceBandShader('covarianceValues', covariance, covarianceCalibration ? 0 : undefined);
    const losses = [...before.losses, ...after.losses];
    const layout = getVarianceChangeScratchLayout(cellCount, Boolean(covarianceShader));
    preflightVarianceProduct(
      graph,
      id,
      {...this.getInputViews(), ...this.getOutputViews()},
      layout.beforeLength,
      layout.allocationLength,
      Math.max(
        beforeShader.bindings.length + 2,
        afterShader.bindings.length + 2,
        6 + Number(Boolean(covarianceShader)),
        losses.length + 2
      )
    );
    const scratch = createVarianceProductScratch(graph, id, layout.allocationLength);
    const getScratchView = (length: number, wordOffset: number) =>
      graph.createDataView(scratch.buffer, {
        format: 'float32',
        length,
        byteOffset: wordOffset * Float32Array.BYTES_PER_ELEMENT
      });
    const packedBefore = getScratchView(layout.beforeLength, 0);
    const packedAfter = getScratchView(layout.afterLength, layout.afterOffset);
    const packedCovariance = covarianceShader && getScratchView(cellCount, layout.covarianceOffset);
    return [
      createVarianceProductStatusNode(graph, id, operation, output.status, losses),
      createPackedVarianceEstimateNode(
        graph,
        id,
        operation,
        'before',
        cellCount,
        beforeShader,
        packedBefore,
        output.status.inputIncomplete,
        Boolean(covarianceShader)
      ),
      createPackedVarianceEstimateNode(
        graph,
        id,
        operation,
        'after',
        cellCount,
        afterShader,
        packedAfter,
        output.status.inputIncomplete
      ),
      ...(covarianceShader && packedCovariance
        ? [
            createPackedCovarianceNode(
              graph,
              id,
              operation,
              cellCount,
              covarianceShader,
              packedCovariance,
              covarianceCalibration
            )
          ]
        : []),
      createWGSLKernelNode(graph, {
        id,
        operation,
        invocationCount: cellCount,
        bindings: [
          {name: 'beforeEstimate', view: packedBefore, access: 'read', type: 'f32'},
          {name: 'afterEstimate', view: packedAfter, access: 'read', type: 'f32'},
          ...(packedCovariance
            ? [
                {
                  name: 'packedCovariance',
                  view: packedCovariance,
                  access: 'read',
                  type: 'f32'
                } as const
              ]
            : []),
          {name: 'difference', view: output.difference, access: 'read_write', type: 'f32'},
          {name: 'variance', view: output.variance, access: 'read_write', type: 'f32'},
          {name: 'pValue', view: output.pValue, access: 'read_write', type: 'f32'},
          {name: 'validity', view: output.validity, access: 'read_write', type: 'u32'}
        ],
        declarations:
          VARIANCE_FINITE_WGSL +
          VARIANCE_NORMAL_TAIL_WGSL +
          CHANGE_VARIANCE_RANGE_WGSL +
          (covarianceShader ? VARIANCE_COVARIANCE_WGSL : ''),
        body: /* wgsl */ `
let beforeIndex = beforeEstimateOffset + index * 2u;
let afterIndex = afterEstimateOffset + index * 2u;
let beforeMean = beforeEstimate[beforeIndex];
let afterMean = afterEstimate[afterIndex];
let beforeVariance = beforeEstimate[beforeIndex + 1u];
let afterVariance = afterEstimate[afterIndex + 1u];
var cellDifference = getNaN();
var cellVariance = getNaN();
var cellProbability = getNaN();
var usable = false;
if (isFiniteValue(beforeMean) && isFiniteValue(afterMean)) {
  let candidateDifference = afterMean - beforeMean;
  ${
    covarianceShader
      ? `
  let covarianceValue = packedCovariance[packedCovarianceOffset + index];
  var candidateVariance = getNaN();
  if (isFiniteValue(covarianceValue) &&
      (covarianceValue > 0.0 || hasChangeVarianceHeadroom(beforeVariance, afterVariance)) &&
      isVarianceCovarianceFeasible(beforeVariance, afterVariance, covarianceValue)) {
    let runtimeZero = bitcast<u32>(beforeEstimate[beforeEstimateOffset + 2u * INVOCATION_COUNT]);
    candidateVariance = getVarianceOfDifference(beforeVariance, afterVariance, covarianceValue, runtimeZero);
  }
  `
      : `
  var candidateVariance = getNaN();
  if (hasChangeVarianceHeadroom(beforeVariance, afterVariance)) {
    candidateVariance = beforeVariance + afterVariance;
  }
  `
  }
  if (isFiniteValue(candidateDifference) && isUsableChangeVariance(candidateVariance)) {
    cellDifference = candidateDifference;
    cellVariance = candidateVariance;
    if (candidateVariance == 0.0) {
      cellProbability = select(0.0, 1.0, candidateDifference == 0.0);
    } else {
      cellProbability = getVarianceTwoSidedNormalTail(abs(candidateDifference) / sqrt(candidateVariance));
    }
    usable = true;
  }
}
difference[differenceOffset + index] = cellDifference;
variance[varianceOffset + index] = cellVariance;
pValue[pValueOffset + index] = cellProbability;
validity[validityOffset + index] = select(0u, 1u, usable);`
      })
    ];
  }
}
