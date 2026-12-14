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
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  DEFAULT_COLUMN_PCA_ITERATIONS,
  MAXIMUM_COLUMN_PCA_ITERATIONS,
  getColumnComponentsTileCounts
} from './column-components-parameters';
import {
  createColumnMomentNodes,
  validateColumnComponentView,
  validateColumnMomentInputs
} from './column-moment-nodes';
import {
  COLUMN_PCA_MODEL_STATUS_FIELDS,
  getColumnPCAFitWGSL,
  getColumnPCAModelLength,
  getColumnPCAScoresWGSL
} from './column-pca-wgsl';

/** One uint32 row per requested status. */
export type GPUColumnPCAStatus = Required<GPUCompletenessStatusPort & GPUIterationStatusPort> & {
  /** One when the fit produced a finite eigensystem, including a finite uncertified iterate. */
  validity: GPUStatusScalar;
};

type ColumnPCAScoresFormat = 'float32' | 'float32x2' | 'float32x3' | 'float32x4';

export type GPUColumnPCAOutput = {
  /** Complete-case sample covariance, symmetric row-major, `columnCount²` entries. */
  covariance: GraphDataView<'float32'>;
  /** Complete-case column means, `columnCount` entries. */
  mean: GraphDataView<'float32'>;
  /** Descending component variances, `componentCount` entries. */
  eigenvalues: GraphDataView<'float32'>;
  /** Unit loading vectors, `component * columnCount + column`. */
  loadings: GraphDataView<'float32'>;
  /** Component eigenvalue divided by total variance. Zero for a constant table. */
  explainedVarianceRatio: GraphDataView<'float32'>;
  /**
   * Row-major projection, `row * componentCount + component`. Use a scalar view of
   * `rowCount * componentCount` entries or, for 2–4 components, a matching packed
   * vector view of `rowCount` entries. Invalid rows contain NaN in every component.
   */
  scores: GraphDataView<ColumnPCAScoresFormat>;
  /** One for a complete row with a usable fit, zero otherwise. Length `rowCount`. */
  validity: GraphDataView<'uint32'>;
  /** Input row index at every output row, including excluded rows. Length `rowCount`. */
  sourceRows: GraphDataView<'uint32'>;
  /** One uint32 row containing the number of complete cases, also written for a failed fit. */
  validCount: GraphDataView<'uint32'>;
  /** `complete` certifies a usable, converged PCA over all complete cases. */
  status: GPUColumnPCAStatus;
};

export type GPUColumnPCAProps = {
  /** Prefix for graph nodes and scratch. Defaults to 'column-pca'. */
  id?: string;
  /** Packed observations, row-major `row * columnCount + column`. */
  values: GraphDataView<'float32'>;
  /** Number of columns, from 1 to 16. */
  columnCount: number;
  /** Number of leading components, from 1 to `columnCount`. */
  componentCount: number;
  /** Optional uint32 cell mask, same shape as values. Zero in any column excludes the row. */
  mask?: GraphDataView<'uint32'>;
  /** Cyclic Jacobi sweep budget, 0–32. Defaults to 24. */
  maximumIterations?: number;
  output: GPUColumnPCAOutput;
};

const STATUS_FIELDS = [
  'validity',
  'complete',
  'converged',
  'iterationLimitReached',
  'iterationCount'
] as const;

/**
 * Fits covariance PCA on complete cases. A row participates only if every column is finite
 * and every supplied mask cell is nonzero. The covariance divides centered scatter by
 * `validCount - 1`. Shifted fixed-point column totals supply the means for publication
 * and scoring. Scores retain the scale of the original columns.
 *
 * Eigenvectors are signed so a largest-magnitude loading is positive (first exact tie).
 * Repeated eigenvalues identify a subspace. A partial selection through a tied eigenspace
 * can choose any orthonormal directions in that space. Float32 rounding can perturb very
 * small eigenvalues; negative computed variances are clipped to zero.
 *
 * With fewer than two complete rows or unrepresentable covariance, the covariance is NaN.
 * The mean remains available for at least one complete row. A failed eigensystem writes
 * NaN loadings, eigenvalues, ratios and scores. A finite iterate is published with
 * `complete = 1` when the row-scaled covariance residuals certify the full eigensystem.
 * An uncertified iterate has `converged = complete = 0` and `iterationLimitReached = 1`
 * when all allowed sweeps ran. Extreme variance ratios can make the shared sweep test
 * stop before the certificate holds. A column-constant table with two or more complete
 * rows is a valid, converged fit with zero component variances and scores.
 *
 * Use a `float32x2` scores view as planar positions for `GPUSpatialKMeans`. Its noise rows
 * correspond to the NaN score rows. Regionalization should use `validity` to prepare the
 * eligible attribute and adjacency rows, retaining `sourceRows` for mapping back.
 *
 * Per-frame: view contents. Compile-time: counts, iteration budget, score layout and mask
 * presence. Supports up to 1,048,576 rows. The local eigensolve is bounded by 16 columns.
 * Subnormal precision is device-dependent. Outputs must be disjoint from inputs and have
 * disjoint aligned bindings from one another.
 */
export class GPUColumnPCA implements GPUCommandNodeProducer {
  readonly id: string;
  readonly rowCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly maximumIterations: number;
  private readonly props: Readonly<GPUColumnPCAProps>;
  private readonly tileCounts: readonly number[];

  constructor(props: GPUColumnPCAProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'values',
      'columnCount',
      'componentCount',
      'mask',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'column-pca';
    const fields =
      captured.output &&
      captureConstructionFields(captured.output, [
        'covariance',
        'mean',
        'eigenvalues',
        'loadings',
        'explainedVarianceRatio',
        'scores',
        'validity',
        'sourceRows',
        'validCount',
        'status'
      ]);
    const status = fields?.status && captureWritableStatusFields(id, fields.status, STATUS_FIELDS);
    const output = Object.freeze({...fields, status});
    this.id = id;
    this.props = Object.freeze({...captured, output});
    this.rowCount = validateColumnMomentInputs(id, this.props);
    const {columnCount, componentCount} = captured;
    validateCapacity(id, 'componentCount', componentCount, 1, columnCount);
    this.maximumIterations = captured.maximumIterations ?? DEFAULT_COLUMN_PCA_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      MAXIMUM_COLUMN_PCA_ITERATIONS
    );

    const floatOutputs = {
      covariance: columnCount ** 2,
      mean: columnCount,
      eigenvalues: componentCount,
      loadings: componentCount * columnCount,
      explainedVarianceRatio: componentCount
    } as const;
    for (const name of Object.keys(floatOutputs) as (keyof typeof floatOutputs)[]) {
      validateColumnComponentView(
        id,
        `output.${name}`,
        output[name],
        ['float32'],
        floatOutputs[name]
      );
    }
    const vectorFormat = (['float32x2', 'float32x3', 'float32x4'] as const)[componentCount - 2];
    const formats: readonly ColumnPCAScoresFormat[] = vectorFormat
      ? ['float32', vectorFormat]
      : ['float32'];
    const scoreLength =
      vectorFormat && output.scores?.format === vectorFormat
        ? this.rowCount
        : this.rowCount * componentCount;
    validateColumnComponentView(id, 'output.scores', output.scores, formats, scoreLength);
    validateColumnComponentView(id, 'output.validity', output.validity, ['uint32'], this.rowCount);
    validateColumnComponentView(
      id,
      'output.sourceRows',
      output.sourceRows,
      ['uint32'],
      this.rowCount
    );
    validateColumnComponentView(id, 'output.validCount', output.validCount, ['uint32'], 1);
    for (const name of STATUS_FIELDS) {
      validateColumnComponentView(id, `output.status.${name}`, status?.[name], ['uint32'], 1);
    }

    const outputViews = this.getWritableOutputViews();
    validateDisjointWritableViews(id, outputViews);
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      values: captured.values,
      mask: captured.mask
    });
    this.tileCounts = this.rowCount === 0 ? [] : getColumnComponentsTileCounts(this.rowCount);
    this.estimatedCommandNodeCount = this.rowCount === 0 ? 2 : 2 * this.tileCounts.length + 4;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  private getWritableOutputViews() {
    const {status, scores, validity, sourceRows, ...output} = this.props.output;
    return {
      ...output,
      ...(this.rowCount > 0 ? {scores, validity, sourceRows} : {}),
      'output.status.validity': status.validity,
      'output.status.complete': status.complete,
      'output.status.converged': status.converged,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.iterationCount': status.iterationCount
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount, tileCounts, maximumIterations} = this;
    const {values, mask, columnCount, componentCount, output} = props;
    if (rowCount === 0) {
      validateGraphViewsBelongToGraph(id, graph, [
        values,
        mask,
        output.scores,
        output.validity,
        output.sourceRows
      ]);
      validateGraphChunkBindingRanges(graph, id, this.getWritableOutputViews());
    } else {
      validateGraphChunkBindingRanges(graph, id, {values, mask, ...this.getWritableOutputViews()});
    }

    const operation = 'GPUColumnPCA';
    const fitViews = Object.entries({
      covariance: output.covariance,
      mean: output.mean,
      eigenvalues: output.eigenvalues,
      loadings: output.loadings,
      explainedVarianceRatio: output.explainedVarianceRatio
    });
    const {status, validCount} = output;
    const statusViews = Object.entries({
      validity: status.validity,
      converged: status.converged,
      iterationLimitReached: status.iterationLimitReached,
      iterationCount: status.iterationCount,
      validCount,
      complete: status.complete
    });
    const fitBindings = fitViews.map(([name, view]) =>
      getWGSLKernelBinding(name, view, 'read_write')
    );
    const statusBindings = statusViews.map(([name, view]) =>
      getWGSLKernelBinding(name, view, 'read_write')
    );
    if (rowCount === 0) {
      return [
        createWGSLKernelNode(graph, {
          id: `${id}-fit`,
          operation,
          invocationCount: output.covariance.length,
          bindings: fitBindings,
          declarations: GET_NAN_WGSL,
          body: `let missing = getNaN();
${fitViews
  .map(
    ([name, view]) => `if (index < ${view.length}u) { ${name}[${name}Offset + index] = missing; }`
  )
  .join('\n')}`
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-status`,
          operation,
          invocationCount: 1,
          bindings: statusBindings,
          body: statusViews.map(([name]) => `${name}[${name}Offset] = 0u;`).join('\n')
        })
      ];
    }

    const modelLength = getColumnPCAModelLength(columnCount, componentCount);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'column PCA model scratch',
      modelLength * Float32Array.BYTES_PER_ELEMENT,
      'reduce columnCount or componentCount'
    );
    const {nodes, extents, moments, completeRows} = createColumnMomentNodes(
      graph,
      id,
      operation,
      props,
      rowCount,
      tileCounts,
      true
    );
    const model = createContributorTransientView(
      graph,
      `${id}-internal-model`,
      'float32',
      modelLength
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-fit`,
        operation,
        // The fit reads a reduced matrix of at most MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT = 16.
        // contract-allow: single-invocation The solve uses at most MAXIMUM_COLUMN_PCA_ITERATIONS = 32 sweeps.
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('extents', extents),
          getWGSLKernelBinding('moments', moments),
          getWGSLKernelBinding('model', model, 'read_write'),
          ...fitBindings
        ],
        ...getColumnPCAFitWGSL(columnCount, componentCount),
        constants: {MAXIMUM_ITERATIONS: maximumIterations}
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-status`,
        operation,
        invocationCount: 1,
        bindings: [getWGSLKernelBinding('model', model), ...statusBindings],
        body: `${COLUMN_PCA_MODEL_STATUS_FIELDS.map(
          (name, index) => `${name}[${name}Offset] = u32(model[modelOffset + ${index}u]);`
        ).join('\n')}
complete[completeOffset] = converged[convergedOffset];`
      })
    );
    if (completeRows) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-scores`,
          operation,
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('values', values),
            getWGSLKernelBinding('completeRows', completeRows),
            getWGSLKernelBinding('model', model),
            getWGSLKernelBinding('scores', output.scores, 'read_write'),
            getWGSLKernelBinding('validity', output.validity, 'read_write'),
            getWGSLKernelBinding('sourceRows', output.sourceRows, 'read_write')
          ],
          ...getColumnPCAScoresWGSL(columnCount, componentCount)
        })
      );
    }
    return nodes;
  }
}
