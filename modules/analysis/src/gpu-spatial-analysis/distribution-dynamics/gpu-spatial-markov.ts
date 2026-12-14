// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {GPUClassBreaks} from '../../dataframe-analysis/column-classification/gpu-class-breaks';
import type {GPUClassBreaksMethod} from '../../dataframe-analysis/column-classification/class-breaks-parameters';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateRequirement,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  getGraphOutputViews
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUSpatialLag} from '../spatial-weights/gpu-spatial-lag';
import {validateWeightsOverflowEvidence} from '../spatial-weights/spatial-weights-loss';
import {createSpatialWeightsSuppressionNodes} from '../spatial-weights/spatial-weights-suppression';
import {
  getGPUSpatialWeightsViews,
  type GPUSpatialWeights,
  validateGPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import type {GPUInferenceMetadata} from '../../analysis-core/contracts/index';
import {GPUClassAssignment, type GPUClassIntervalClosure} from './gpu-class-assignment';
import {
  GPUTransitionMatrix,
  validateTransitionMatrixOutput,
  validateTransitionMatrixSettings,
  type GPUTransitionMatrixOutput
} from './gpu-transition-matrix';
import {
  createPeriodPackNode,
  createPeriodUnpackNode,
  getPaddedPeriodStride,
  getPeriodView
} from './period-views';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getLoadBalancedTileCount} from '../../analysis-core/kernels/load-balanced-for-each';
import {validateMarkovClassBreakScratch} from './markov-binding-preflight';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {getGPUSpatialWeightsLossViews} from '../spatial-weights/gpu-chunked-spatial-weights';
import {snapshotWeightsPort} from '../spatial-weights/weights-construction-snapshot';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {GPU_TRANSITION_HOMOGENEITY_LENGTH} from './gpu-transition-diagnostics';

/** Caller-owned outputs of {@link GPUSpatialMarkov}. */
export type GPUSpatialMarkovOutput = GPUTransitionMatrixOutput & {
  /**
   * Pooled class edges of the spatial lag, `maximumLagClassCount + 1` rows (see
   * `GPUClassBreaks.output.breaks`). One legend for every period.
   */
  lagBreaks: GraphDataView<'float32'>;
  /** One row receiving the produced lag class count (`GPUClassBreaks.output.classCount`). */
  lagClassCount: GraphDataView<'uint32'>;
  /** Optional spatial lag per row and period, period-major (`rowCount * periodCount` entries). */
  lagValues?: GraphDataView<'float32'>;
  /** Optional lag class per row and period, period-major (`rowCount * periodCount` entries). */
  lagClasses?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPUSpatialMarkov}.
 *
 * Topology: `rows`, `periods`, `classCount`, `maximumLagClassCount`, `lagMethods`, `periodLag`,
 * `normalize` and which optional views exist. Per-frame: every view's contents, including
 * `lagParameters` (lag classification method and class count).
 */
export type GPUSpatialMarkovProps = {
  /** Prefix for generated node IDs. Defaults to `'spatial-markov'`. */
  id?: string;
  /** Analysis values per row and period, period-major (`rowCount * periodCount` entries). */
  values: GraphDataView<'float32'>;
  /** Class of `values` per row and period, same layout, for example from {@link GPUClassAssignment}. */
  classes: GraphDataView<'uint32'>;
  /** Number of classes `K` of `classes`, 1 to 64. */
  classCount: number;
  /** Square self-join weights over the `rowCount` locations, constant across periods. */
  weights: GPUSpatialWeights;
  /** Number of periods. */
  periodCount: number;
  /** Periods between the two ends of a transition. Defaults to 1. */
  periodLag?: number;
  /**
   * When true (default), the lag is the weighted mean of the neighbors (row-standardized weights,
   * giddy's default); otherwise the weighted sum.
   */
  normalize?: boolean;
  /** Compile-time class capacity of the lag classification, 1 to 64. Also the condition count. */
  maximumLagClassCount: number;
  /** `GPUClassBreaks` per-frame parameters for the lag (`getGPUClassBreaksParameterValues`). */
  lagParameters: GraphDataView<'float32'>;
  /** Methods compiled into the lag classification. Defaults to `['quantile']`. */
  lagMethods?: readonly GPUClassBreaksMethod[];
  /**
   * Compile-time side on which the lag class intervals are closed, passed to the internal
   * {@link GPUClassAssignment}. Defaults to `'left'`: a lag equal to a lag edge goes to the upper
   * lag class. giddy classifies the lag with mapclassify, whose bins are right-closed: pass
   * `'right'` to condition on giddy's lag classes when lags can equal a quantile edge (tied or
   * rounded data). The two differ only for such rows.
   */
  lagIntervalClosure?: GPUClassIntervalClosure;
  /** Optional row selection (`rowCount` entries) applied to every period. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Compile-time. A `(lag class, from)` state with fewer transitions than this is counted in
   * `output.stateSparsity`. Defaults to 5.
   */
  minimumTransitions?: number;
  /** Caller-owned outputs. */
  output: GPUSpatialMarkovOutput;
};

function snapshotSpatialMarkovProps(inputProps: GPUSpatialMarkovProps) {
  const construction = captureConstructionFields(inputProps, [
    'id',
    'values',
    'classes',
    'classCount',
    'weights',
    'periodCount',
    'periodLag',
    'normalize',
    'maximumLagClassCount',
    'lagParameters',
    'lagMethods',
    'lagIntervalClosure',
    'mask',
    'minimumTransitions',
    'output'
  ]);
  const output = captureConstructionFields(construction.output, [
    'counts',
    'probabilities',
    'rowTotals',
    'ignored',
    'lagBreaks',
    'lagClassCount',
    'lagValues',
    'lagClasses',
    'homogeneity',
    'steadyStates',
    'stateSparsity',
    'status'
  ]);
  return {
    ...construction,
    weights: snapshotWeightsPort(construction.weights),
    lagMethods: construction.lagMethods ? [...construction.lagMethods] : undefined,
    output: {
      ...output,
      status: output.status
        ? captureWritableStatusFields(construction.id ?? 'spatial-markov', output.status, [
            'converged'
          ])
        : undefined
    }
  };
}

/**
 * Spatial Markov (Rey 2001, giddy `Spatial_Markov`): transition counts of a variable's classes
 * conditioned on the class of the spatial lag at the start of each transition.
 *
 * Chain: a pack kernel into a 64-aligned period stride, one `GPUSpatialLag` per period, an unpack kernel back to the contiguous lag column, then a single `GPUClassBreaks` over the pooled lag column
 * of all periods (so the lag legend is one set of edges), a `GPUClassAssignment` of the lag, and a
 * `GPUTransitionMatrix` with the lag class as condition. The counts tensor is
 * `maximumLagClassCount * classCount * classCount`; condition `c` is the `c`th lag class, so slices
 * past the produced `lagClassCount` stay zero. Counts are exact integers. The lag values and edges
 * are f32 (fixed-order sums), so a lag within f32 rounding of an edge may fall in the neighboring
 * lag class compared with a double-precision evaluation. A lag exactly equal to a lag edge goes
 * to the upper lag class by default and to the lower one, as in giddy (mapclassify bins are
 * right-closed), with `lagIntervalClosure: 'right'`.
 *
 * Diagnostics, on request through `output` (see {@link GPUTransitionDiagnostics}):
 * - `homogeneity`: giddy's `Q`, `Q_p_value`, `LR`, `LR_p_value`, `dof_hom`, the chi-square and
 *   likelihood-ratio tests that the conditional matrices equal the pooled matrix. A small p-value
 *   says the spatial lag matters; a large one says the conditional matrices cannot be told apart
 *   from the pooled one, so do not read differences between them. Asymptotic and unreliable with
 *   sparse rows: check `stateSparsity` and `rowTotals`. Lag classes that were not produced (past
 *   `lagClassCount`) have zero counts and do not enter the test.
 * - `steadyStates`: ergodic distribution of the pooled chain (rows `0..K-1`) and of each lag
 *   class (rows `(1 + c) * K ..`), NaN where a chain is not ergodic. The pooled chain sums the
 *   counted transitions over the lag classes, so unlike giddy's `s` it excludes rows without a
 *   lag class (masked rows).
 * - `stateSparsity`: how many `(lag class, from)` states have fewer than `minimumTransitions`
 *   (default 5) transitions, and how many have none.
 *
 * Incomplete weights: when `weights.status.overflow` or `weights.status.candidateOverflow` is
 * nonzero, the lag and lag edges are NaN, `counts`, `rowTotals`, `lagClassCount` and
 * `status.converged` are 0 and the probabilities, homogeneity and steady states are NaN.
 * `stateSparsity` describes the resulting empty counts; `ignored` counts rejected transitions.
 *
 * Not included: giddy's `relative` rescaling by the period mean (divide the values per period
 * before classification), mean first passage times and the permutation test `x2_rpvalue`.
 */
export class GPUSpatialMarkov implements GPUCommandNodeProducer {
  private readonly lagClassifier: GPUClassBreaks;
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: ReturnType<typeof snapshotSpatialMarkovProps>;
  /** Rows per period. */
  readonly rowCount: number;

  constructor(inputProps: GPUSpatialMarkovProps) {
    const props = snapshotSpatialMarkovProps(inputProps);
    const id = props.id ?? 'spatial-markov';
    this.id = id;
    this.props = props;
    this.rowCount = validateGPUSpatialWeights(id, props.weights);
    validateWeightsOverflowEvidence(id, props.weights);
    const total = this.rowCount * props.periodCount;
    validateTransitionMatrixSettings(
      id,
      {...props, conditionCount: props.maximumLagClassCount},
      this.rowCount
    );
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    validateAnalysisIndexView(props.classes, `${id} classes`);
    validateCapacity(id, 'periodCount', props.periodCount, 2);
    const lagIntervalClosure = props.lagIntervalClosure ?? 'left';
    validateRequirement(
      id,
      lagIntervalClosure === 'left' || lagIntervalClosure === 'right',
      "lagIntervalClosure must be 'left' or 'right'"
    );
    if (props.values.length !== total || props.classes.length !== total) {
      throw new Error(`${id} values and classes length must equal rowCount * periodCount`);
    }
    if (props.mask) {
      validateAnalysisIndexView(props.mask, `${id} mask`);
      if (props.mask.length !== this.rowCount) {
        throw new Error(`${id} mask length must equal the weights row count`);
      }
    }
    if (props.output.lagValues)
      validateSinglePackedView(props.output.lagValues, ['float32'], `${id} output.lagValues`);
    if (props.output.lagClasses)
      validateSinglePackedView(props.output.lagClasses, ['uint32'], `${id} output.lagClasses`);
    if (props.output.lagValues && props.output.lagValues.length !== total) {
      throw new Error(`${id} output.lagValues length must equal rowCount * periodCount`);
    }
    if (props.output.lagClasses && props.output.lagClasses.length !== total) {
      throw new Error(`${id} output.lagClasses length must equal rowCount * periodCount`);
    }
    validateTransitionMatrixOutput(
      id,
      props.output,
      props.classCount,
      props.maximumLagClassCount,
      props.minimumTransitions
    );
    const outputs = getGraphOutputViews(props.output);
    validateGraphOutputsDisjointFromInputs(id, outputs, [
      props.values,
      props.classes,
      props.lagParameters,
      props.mask,
      ...getGPUSpatialWeightsViews(props.weights),
      ...Object.values(props.weights.status ?? {}),
      // The loss-only collector also rejects completeness certificates at construction.
      ...getGPUSpatialWeightsLossViews(props.weights)
    ]);
    validateSpatialOutputViews(
      id,
      Object.fromEntries(outputs.map((view, index) => [`output[${index}]`, view])),
      [
        {
          read: [props.output.lagValues],
          write: [props.output.lagBreaks, props.output.lagClassCount]
        },
        {
          read: [props.output.lagValues, props.output.lagBreaks, props.output.lagClassCount],
          write: [props.output.lagClasses]
        },
        {read: [props.output.lagClasses], write: [props.output.counts, props.output.ignored]}
      ]
    );
    // Only topology is consumed here; the real classifier later reads the computed lag column.
    this.lagClassifier = new GPUClassBreaks({
      id: `${id}-lag-breaks`,
      values: props.values,
      parameters: props.lagParameters,
      maximumClassCount: props.maximumLagClassCount,
      methods: props.lagMethods ?? ['quantile'],
      output: {breaks: props.output.lagBreaks, classCount: props.output.lagClassCount}
    });
  }

  /**
   * Describes the homogeneity tests of `output.homogeneity` for a legend: one analytic
   * chi-square test (upper tail, `'greater'`) of the transition probabilities across lag classes
   * for Q and for LR, with no multiple-testing correction.
   */
  getInferenceMetadata(): GPUInferenceMetadata {
    return {
      alternative: 'greater',
      permutationCount: 0,
      multipleTesting: 'none',
      testedRowsDefinition:
        'one homogeneity test per statistic (Q, LR) of the conditional transition matrices against the pooled matrix, over all counted transitions of unmasked rows with a valid class and lag class'
    };
  }

  /** Returns the pack, per-period lag, unpack, pooled-breaks, assignment and transition nodes in order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount: rows} = this;
    const {output, periodCount: periods, mask} = props;
    // The lag consumes the CSR, transform metadata and loss flags, not distances: with
    // incomplete weights (status.overflow or status.candidateOverflow) the lag is NaN.
    const weights: GPUSpatialWeights = {
      offsets: props.weights.offsets,
      neighbors: props.weights.neighbors,
      weights: props.weights.weights,
      information: props.weights.information,
      status: props.weights.status
    };
    const weightsStatus = weights.status ?? {};
    validateGraphViewsBelongToGraph(id, graph, [
      props.values,
      props.classes,
      props.lagParameters,
      mask,
      weights.offsets,
      weights.neighbors,
      weights.weights,
      ...Object.values(weightsStatus),
      output.counts,
      output.probabilities,
      output.rowTotals,
      output.ignored,
      output.lagBreaks,
      output.lagClassCount,
      output.lagValues,
      output.lagClasses,
      output.homogeneity,
      output.steadyStates,
      output.stateSparsity,
      output.status?.converged
    ]);
    const total = rows * periods;
    validateGraphChunkBindingRanges(graph, id, {
      values: props.values,
      classes: props.classes,
      lagParameters: props.lagParameters,
      mask,
      offsets: weights.offsets,
      neighbors: weights.neighbors,
      weights: weights.weights,
      ...Object.fromEntries(
        Object.entries(weightsStatus).map(([name, view]) => [`weights.status.${name}`, view])
      ),
      ...Object.fromEntries(
        getGraphOutputViews({...output, status: {converged: output.status?.converged}}).map(
          (view, index) => [`output[${index}]`, view]
        )
      )
    });
    for (const [name, byteLength] of [
      ['panel scratch', total * 4],
      ['padded period scratch', getPaddedPeriodStride(rows) * periods * 4],
      ['lag reduction carries', getLoadBalancedTileCount(rows, weights.neighbors.length) * 8],
      [
        'diagnostic chainWork',
        output.steadyStates
          ? (props.maximumLagClassCount > 1 ? props.maximumLagClassCount + 1 : 1) *
            props.classCount ** 2 *
            4
          : 0
      ]
    ] as const)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce rows, periods or class counts'
      );
    validateMarkovClassBreakScratch(graph, id, this.lagClassifier);
    const lagValues =
      output.lagValues ?? createTransientView(graph, `${id}-lag-values`, 'float32', total);
    const lagClasses =
      output.lagClasses ?? createTransientView(graph, `${id}-lag-classes`, 'uint32', total);
    // Padded transients give every period the same binding offset residue. Packing also
    // snapshots the input panel before any lag pass, and unpacking publishes the lag panel after
    // all period writes.
    const stride = getPaddedPeriodStride(rows);
    const paddedValues = createTransientView(
      graph,
      `${id}-padded-values`,
      'float32',
      stride * periods
    );
    const paddedLagValues = createTransientView(
      graph,
      `${id}-padded-lag-values`,
      'float32',
      stride * periods
    );
    const nodes: GPUCommandNode<Parameters>[] = [
      createPeriodPackNode<Parameters>(graph, {
        id: `${id}-pack-values`,
        operation: 'GPUSpatialMarkov',
        source: props.values,
        padded: paddedValues,
        rows,
        periods
      })
    ];
    for (let period = 0; period < periods; period++) {
      nodes.push(
        ...new GPUSpatialLag({
          id: `${id}-lag-${period}`,
          values: getPeriodView(graph, paddedValues, period, rows, stride),
          weights,
          mask,
          normalize: props.normalize ?? true,
          output: getPeriodView(graph, paddedLagValues, period, rows, stride)
        }).getCommandNodes(graph)
      );
    }
    nodes.push(
      createPeriodUnpackNode<Parameters>(graph, {
        id: `${id}-unpack-lag-values`,
        operation: 'GPUSpatialMarkov',
        padded: paddedLagValues,
        output: lagValues,
        rows,
        periods
      })
    );
    let pooledMask: GraphDataView<'uint32'> | undefined;
    if (mask) {
      pooledMask = createTransientView(graph, `${id}-pooled-mask`, 'uint32', total);
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-pooled-mask`,
          operation: 'GPUSpatialMarkov',
          variant: 'pooled-mask',
          bindings: [
            {name: 'mask', view: mask, type: 'u32', access: 'read'},
            {name: 'pooled', view: pooledMask, type: 'u32', access: 'read_write'}
          ],
          invocationCount: total,
          body: `pooled[pooledOffset + index] = mask[maskOffset + index % ${rows}u];`
        })
      );
    }
    nodes.push(
      ...new GPUClassBreaks({
        id: `${id}-lag-breaks`,
        values: lagValues,
        mask: pooledMask,
        parameters: props.lagParameters,
        maximumClassCount: props.maximumLagClassCount,
        methods: props.lagMethods ?? ['quantile'],
        output: {breaks: output.lagBreaks, classCount: output.lagClassCount}
      }).getCommandNodes(graph),
      ...new GPUClassAssignment({
        id: `${id}-lag-classes`,
        values: lagValues,
        breaks: output.lagBreaks,
        classCount: output.lagClassCount,
        mask: pooledMask,
        intervalClosure: props.lagIntervalClosure,
        output: lagClasses
      }).getCommandNodes(graph),
      ...new GPUTransitionMatrix({
        id: `${id}-transitions`,
        classes: props.classes,
        periodCount: periods,
        classCount: props.classCount,
        periodLag: props.periodLag,
        conditionClasses: lagClasses,
        conditionCount: props.maximumLagClassCount,
        mask,
        minimumTransitions: props.minimumTransitions,
        output: {
          counts: output.counts,
          probabilities: output.probabilities,
          rowTotals: output.rowTotals,
          ignored: output.ignored,
          homogeneity: output.homogeneity,
          steadyStates: output.steadyStates,
          stateSparsity: output.stateSparsity,
          status: output.status
        }
      }).getCommandNodes(graph)
    );
    // Incomplete weights: zero counts and class count, NaN probabilities, edges and diagnostics,
    // converged 0. The ordinary writers restore every value on the next complete submission.
    const cellCount = props.maximumLagClassCount * props.classCount * props.classCount;
    const logicalLengths = {
      counts: cellCount,
      probabilities: cellCount,
      rowTotals: props.maximumLagClassCount * props.classCount,
      lagBreaks: props.maximumLagClassCount + 1,
      lagClassCount: 1,
      homogeneity: GPU_TRANSITION_HOMOGENEITY_LENGTH,
      steadyStates:
        (props.maximumLagClassCount > 1 ? props.maximumLagClassCount + 1 : 1) * props.classCount,
      converged: 1
    };
    for (const [name, view] of Object.entries({
      counts: output.counts,
      probabilities: output.probabilities,
      rowTotals: output.rowTotals,
      lagBreaks: output.lagBreaks,
      lagClassCount: output.lagClassCount,
      homogeneity: output.homogeneity,
      steadyStates: output.steadyStates,
      converged: output.status?.converged
    })) {
      if (view) {
        nodes.push(
          ...createSpatialWeightsSuppressionNodes(
            graph,
            `${id}-${name}`,
            'GPUSpatialMarkov',
            props.weights,
            {output: view},
            {output: logicalLengths[name as keyof typeof logicalLengths]}
          )
        );
      }
    }
    return nodes;
  }
}
