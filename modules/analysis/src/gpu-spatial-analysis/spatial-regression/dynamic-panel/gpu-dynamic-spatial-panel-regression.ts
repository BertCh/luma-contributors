// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateGPUStatusPort, type GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateGPUSpatialWeights, type GPUSpatialWeights} from '../../spatial-weights/index';
import {snapshotWeightsDescription} from '../../spatial-weights/weights-construction-snapshot';
import {
  getRegressionLossFoldCount,
  getRegressionWeightsLossNodes
} from '../regression-weights-completeness';
import {getDynamicPanelAssemblyWGSL, getDynamicPanelFitWGSL} from './dynamic-panel-kernels';
import {
  DYNAMIC_PANEL_ID,
  DYNAMIC_PANEL_MAXIMUM_EDGE_CAPACITY,
  DYNAMIC_PANEL_MAXIMUM_ROW_COUNT,
  DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS,
  validateDynamicPanelOptions,
  type DynamicPanelOptions
} from './dynamic-panel-parameters';

export const DYNAMIC_PANEL_OUTPUT_STATUS_FIELDS = ['code', 'validity'] as const;

export type GPUDynamicSpatialPanelRegressionOutput = {
  /** float32 [temporal lag, spatial lag, ...predictors]. NaN coefficients on any failure. */
  coefficients: GraphDataView<'float32'>;
  /** One uint32. Eligible equation count after completeness and input checks, including range failures. */
  rowCount: GPUStatusScalar;
  /** Optional CR0 with one cluster per entity, without a degrees-of-freedom correction. */
  clusteredCovariance?: {
    /** Row-major float32 square matrix in coefficient order. All NaN when covariance is unusable. */
    matrix: GraphDataView<'float32'>;
    /** One uint32. One when a usable fit produced covariance within the GPU precision and range limits. */
    validity: GPUStatusScalar;
  };
  status: {
    /** One uint32 from DYNAMIC_PANEL_STATUS. */
    code: GPUStatusScalar;
    /** One uint32. One only when usable coefficients were published. */
    validity: GPUStatusScalar;
  };
};

export type GPUDynamicSpatialPanelRegressionProps = DynamicPanelOptions & {
  id?: string;
  /** Square, time-invariant entity CSR. Its offset count defines entityCount. */
  weights: GPUSpatialWeights;
  /** Packed float32 at period * entityCount + entity. */
  response: GraphDataView<'float32'>;
  /** Packed levels in period, entity, predictor order. Supply when predictorCount is positive. */
  predictors?: GraphDataView<'float32'>;
  /** Complete float32 instrument matrix in period, entity, instrument order, aligned to equation time. */
  instruments: GraphDataView<'float32'>;
  output: GPUDynamicSpatialPanelRegressionOutput;
};

/**
 * Reference-tier first-difference spatial panel 2SLS, without a differenced intercept.
 * Fits Δy(t) on Δy(t-1), WΔy(t) and ΔX(t), starting at zero-based period 2. The supplied
 * instrument rows are used as-is, starting at the same period. The caller establishes exogeneity.
 * Malformed CSR or nonfinite consumed values invalidate the entire fit. The supplied W is used
 * at its original scale, with zero spatial lag for islands. Fit validity certifies numerical
 * usability, without testing instrument exogeneity. Prefer the CPU twin for panel data on the host.
 * Optional entity-clustered CR0 uses projected regressors and structural differenced residuals.
 * Covariance validity is separate from fit validity. Singular covariance is possible.
 * The GPU withholds covariance when residual cancellation can dominate a coefficient's standard
 * error or any cluster influence exceeds 2^63 / sqrt(entityCount) in original coefficient units.
 *
 * Compile-time: all dimensions, port identities and optional bindings. Per-frame: view contents.
 * Limits: 512 level rows, 16 periods, 2,048 CSR slots, 4 predictors and 8 instrument columns.
 * The GPU accepts consumed input magnitudes up to 65,536. Column scales have a 2^-32 floor.
 * Without covariance, each GPU equation reports its first failing check. With covariance,
 * detected invalid input takes precedence over finite values outside the GPU range.
 */
export class GPUDynamicSpatialPanelRegression implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUDynamicSpatialPanelRegressionProps;
  private readonly entityCount: number;
  private readonly equationCount: number;
  private readonly coefficientCount: number;
  private readonly equationStride: number;

  constructor(input: GPUDynamicSpatialPanelRegressionProps) {
    const props = captureConstructionFields(input, [
      'id',
      'periodCount',
      'predictorCount',
      'instrumentCount',
      'weights',
      'response',
      'predictors',
      'instruments',
      'output'
    ]);
    this.id = props.id ?? DYNAMIC_PANEL_ID;
    const id = this.id;
    const identity = {id, contributor: 'GPUDynamicSpatialPanelRegression'};
    validateRequirement(
      id,
      Boolean(props.weights) && typeof props.weights === 'object',
      'weights must contain the three packed CSR views'
    );
    validateRequirement(id, !('chunks' in props.weights), 'weights must be one packed entity CSR');
    validateRequirement(
      id,
      Boolean(props.output) && typeof props.output === 'object',
      'output must contain coefficients, rowCount and status views'
    );
    const {coefficients, rowCount, status, clusteredCovariance} = captureConstructionFields(
      props.output,
      ['coefficients', 'rowCount', 'status', 'clusteredCovariance']
    );
    validateRequirement(
      id,
      Boolean(status) && typeof status === 'object',
      'output.status must contain code and validity views'
    );
    validateRequirement(
      id,
      clusteredCovariance === undefined ||
        (clusteredCovariance !== null && typeof clusteredCovariance === 'object'),
      'output.clusteredCovariance must be omitted or contain matrix and validity views'
    );
    const covariance =
      clusteredCovariance === undefined
        ? undefined
        : captureConstructionFields(clusteredCovariance, ['matrix', 'validity']);
    const output = Object.freeze({
      coefficients,
      rowCount,
      clusteredCovariance: covariance,
      status: captureWritableStatusFields(id, status, DYNAMIC_PANEL_OUTPUT_STATUS_FIELDS)
    });
    const weights = snapshotWeightsDescription(props.weights);
    this.props = Object.freeze({...props, weights, output});
    validateDynamicPanelOptions(id, props);
    for (const [field, view] of Object.entries(weights.status ?? {})) {
      validateRequirement(
        id,
        view === undefined || DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS.some(name => name === field),
        `weights.status.${field} must be omitted; supported fields: ${DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS.join(', ')}`
      );
    }
    if (weights.neighbors?.length === 0) {
      // An all-island CSR has a zero-capacity representation as well as a padded one.
      validateSinglePackedView(weights.offsets, ['uint32'], identity, 'weights.offsets');
      validateCapacity(id, 'weights.offsets length', weights.offsets.length, 2);
      validateSinglePackedView(weights.neighbors, ['uint32'], identity, 'weights.neighbors');
      validateSinglePackedView(weights.weights, ['float32'], identity, 'weights.weights');
      validateViewLength(id, 'weights.weights', weights.weights, 0);
      if (weights.distances) {
        validateSinglePackedView(weights.distances, ['float32'], identity, 'weights.distances');
        validateViewLength(id, 'weights.distances', weights.distances, 0);
      }
      if (weights.status) validateGPUStatusPort(`${id} weights.status`, weights.status);
      this.entityCount = weights.offsets.length - 1;
      if (weights.information) {
        validateRequirement(
          id,
          weights.information.rowCount === this.entityCount,
          `weights.information.rowCount must equal ${this.entityCount}`
        );
      }
    } else {
      this.entityCount = validateGPUSpatialWeights(id, weights);
    }
    validateMaximumCount(
      id,
      'weights.neighbors length',
      weights.neighbors.length,
      DYNAMIC_PANEL_MAXIMUM_EDGE_CAPACITY
    );
    const levelRowCount = this.entityCount * props.periodCount;
    validateMaximumCount(
      id,
      'entityCount * periodCount',
      levelRowCount,
      DYNAMIC_PANEL_MAXIMUM_ROW_COUNT
    );
    for (const field of DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS) {
      const view = weights.status?.[field];
      if (view) validateSinglePackedView(view, ['uint32'], identity, `weights.status.${field}`);
    }
    validateRequirement(
      id,
      Boolean(props.predictors) === props.predictorCount > 0,
      'predictors must be supplied exactly when predictorCount is positive'
    );
    validateSinglePackedView(props.response, ['float32'], identity, 'response');
    validateViewLength(id, 'response', props.response, levelRowCount);
    validateSinglePackedView(props.instruments, ['float32'], identity, 'instruments');
    validateViewLength(id, 'instruments', props.instruments, levelRowCount * props.instrumentCount);
    if (props.predictors) {
      validateSinglePackedView(props.predictors, ['float32'], identity, 'predictors');
      validateViewLength(id, 'predictors', props.predictors, levelRowCount * props.predictorCount);
    }
    this.coefficientCount = props.predictorCount + 2;
    validateSinglePackedView(output.coefficients, ['float32'], identity, 'output.coefficients');
    validateViewLength(id, 'output.coefficients', output.coefficients, this.coefficientCount);
    if (covariance) {
      validateSinglePackedView(
        covariance.matrix,
        ['float32'],
        identity,
        'output.clusteredCovariance.matrix'
      );
      validateViewLength(
        id,
        'output.clusteredCovariance.matrix',
        covariance.matrix,
        this.coefficientCount ** 2
      );
      validateSinglePackedView(
        covariance.validity,
        ['uint32'],
        identity,
        'output.clusteredCovariance.validity'
      );
      validateViewLength(id, 'output.clusteredCovariance.validity', covariance.validity, 1);
    }
    for (const [name, view] of Object.entries({
      'output.rowCount': output.rowCount,
      'output.status.code': output.status.code,
      'output.status.validity': output.status.validity
    })) {
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, 1);
    }
    const outputViews = this.getOutputViews();
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.getInputViews());
    validateDisjointWritableViews(id, outputViews, {strictAlignedBindings: true});
    this.equationCount = this.entityCount * Math.max(0, props.periodCount - 2);
    this.equationStride = this.coefficientCount + props.instrumentCount + 2;
    const lossFoldCount = getRegressionLossFoldCount(weights);
    this.estimatedCommandNodeCount =
      (this.equationCount > 0 ? 2 : 1) +
      (lossFoldCount > 0 ? lossFoldCount + 1 : 0) +
      Number(Boolean(weights.status?.count || weights.status?.invalidCount));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, props, entityCount, equationCount, coefficientCount} = this;
    const {weights, predictors, instruments, response, output, instrumentCount, predictorCount} =
      props;
    const inputViews = this.getInputViews();
    const outputViews = this.getOutputViews();
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(inputViews),
      ...Object.values(outputViews)
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      ...inputViews,
      'weights.distances': undefined,
      'weights.neighbors': weights.neighbors.length > 0 ? weights.neighbors : undefined,
      'weights.weights': weights.weights.length > 0 ? weights.weights : undefined,
      ...outputViews
    });
    const covariance = output.clusteredCovariance;
    // Preserve the fit's original interleaved prefix. Covariance adds normalized original
    // and projected regressors in an equally sized pair of columns per coefficient.
    const equationLength =
      equationCount * (this.equationStride + (covariance ? 2 * coefficientCount : 0));
    if (equationLength > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'first-difference equations',
        equationLength * Float32Array.BYTES_PER_ELEMENT,
        'reduce entityCount, periodCount or column counts'
      );
    }
    const {nodes, loss: inheritedLoss} = getRegressionWeightsLossNodes(graph, id, weights);
    let loss = inheritedLoss;
    const {count, invalidCount} = weights.status ?? {};
    if (count || invalidCount) {
      loss ??= createTransientView(graph, `${id}-weights-diagnostics`, 'uint32', 1);
      const bindings: WGSLKernelBinding[] = [
        {name: 'loss', view: loss, type: 'u32', access: 'read_write'}
      ];
      const conditions = [];
      if (inheritedLoss) conditions.push('loss[lossOffset] != 0u');
      if (count) {
        bindings.push(
          {name: 'retainedCount', view: count, type: 'u32', access: 'read'},
          {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'}
        );
        conditions.push(
          `retainedCount[retainedCountOffset] != offsets[offsetsOffset + ${entityCount}u]`
        );
      }
      if (invalidCount) {
        bindings.push({name: 'invalidCount', view: invalidCount, type: 'u32', access: 'read'});
        conditions.push('invalidCount[invalidCountOffset] != 0u');
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-check-weights-diagnostics`,
          operation: 'GPUDynamicSpatialPanelRegression',
          invocationCount: 1,
          bindings,
          body: `loss[lossOffset] = select(0u, 1u, ${conditions.join(' || ')});`
        })
      );
    }
    const equations =
      equationLength > 0
        ? createTransientView(graph, `${id}-equations`, 'float32', equationLength)
        : undefined;
    if (equations) {
      const bindings: WGSLKernelBinding[] = [
        {name: 'response', view: response, type: 'u32', access: 'read'},
        {name: 'instruments', view: instruments, type: 'u32', access: 'read'},
        {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
        {name: 'equations', view: equations, type: 'f32', access: 'read_write'}
      ];
      if (predictors)
        bindings.push({name: 'predictors', view: predictors, type: 'u32', access: 'read'});
      if (weights.neighbors.length > 0) {
        bindings.push(
          {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: weights.weights, type: 'u32', access: 'read'}
        );
      }
      if (loss) bindings.push({name: 'weightsLoss', view: loss, type: 'u32', access: 'read'});
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-assemble`,
          operation: 'GPUDynamicSpatialPanelRegression',
          variant: 'first-difference-equations',
          invocationCount: equationCount,
          bindings,
          declarations: getDynamicPanelAssemblyWGSL(
            entityCount,
            predictorCount,
            instrumentCount,
            weights.neighbors.length,
            Boolean(covariance)
          ),
          body: `${loss ? 'if (weightsLoss[weightsLossOffset] != 0u) { return; }' : ''}
recordEquation(index);`
        })
      );
    }
    const bindings: WGSLKernelBinding[] = [
      {name: 'coefficients', view: output.coefficients, type: 'f32', access: 'read_write'},
      {name: 'rowCount', view: output.rowCount, type: 'u32', access: 'read_write'},
      {name: 'code', view: output.status.code, type: 'u32', access: 'read_write'},
      {name: 'validity', view: output.status.validity, type: 'u32', access: 'read_write'}
    ];
    if (equations)
      bindings.push({name: 'equations', view: equations, type: 'f32', access: 'read_write'});
    if (loss) bindings.push({name: 'weightsLoss', view: loss, type: 'u32', access: 'read'});
    if (covariance) {
      bindings.push(
        {name: 'covariance', view: covariance.matrix, type: 'f32', access: 'read_write'},
        {name: 'covarianceValidity', view: covariance.validity, type: 'u32', access: 'read_write'}
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-fit`,
        operation: 'GPUDynamicSpatialPanelRegression',
        variant: 'first-difference-2sls',
        // contract-allow: single-invocation reference-tier pivoted QR and optional entity CR0 of at most DYNAMIC_PANEL_MAXIMUM_ROW_COUNT = 512 equations. The constructor caps all level rows at that bound.
        invocationCount: 1,
        // The dispatch planner requires at least two lanes. The index guard leaves one active.
        workgroupSize: 2,
        bindings,
        declarations: getDynamicPanelFitWGSL(
          coefficientCount,
          instrumentCount,
          equationCount,
          Boolean(loss),
          covariance ? entityCount : undefined
        ),
        body: 'publishFit();'
      })
    );
    return nodes;
  }

  private getInputViews() {
    const {response, instruments, predictors, weights} = this.props;
    return {
      response,
      instruments,
      predictors,
      'weights.offsets': weights.offsets,
      'weights.neighbors': weights.neighbors,
      'weights.weights': weights.weights,
      'weights.distances': weights.distances,
      ...Object.fromEntries(
        DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS.map(name => [
          `weights.status.${name}`,
          weights.status?.[name]
        ])
      )
    };
  }

  private getOutputViews() {
    const {output} = this.props;
    return {
      'output.coefficients': output.coefficients,
      'output.clusteredCovariance.matrix': output.clusteredCovariance?.matrix,
      'output.clusteredCovariance.validity': output.clusteredCovariance?.validity,
      'output.rowCount': output.rowCount,
      'output.status.code': output.status.code,
      'output.status.validity': output.status.validity
    };
  }
}
