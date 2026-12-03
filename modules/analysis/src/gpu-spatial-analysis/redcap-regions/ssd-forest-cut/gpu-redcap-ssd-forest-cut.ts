// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPUBoundedResultStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getListRankingRoundCount} from '../../line-merge/list-ranking';
import {GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS} from '../../spatial-regionalization/gpu-spatial-weights-minimum-spanning-tree';
import {validateSpatialStatisticsBindings} from '../../spatial-weights/spatial-statistics-bindings';
import {createRedcapSSDForestCutNodes} from './redcap-ssd-forest-cut-nodes';
import {
  GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS,
  GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH,
  REDCAP_SSD_FOREST_CUT_ID
} from './redcap-ssd-forest-cut-parameters';
import {REDCAP_SSD_TILE_ROWS} from './redcap-ssd-forest-cut-wgsl';

/** Published GPUReduction consumes up to 256 rows per partial. */
const REDUCTION_ROWS_PER_GROUP = 256;
/** Initialize, validate, find extent, normalize, form leaf tiles, score, tie-break, select, label twice. */
const BASE_NODE_COUNT = 10;
const OUTPUT_STATUS_FIELDS = [
  'complete',
  'inputIncomplete',
  'invalidCount',
  'unresolvedCount'
] as const;
const FOREST_STATUS_FIELDS = [
  'complete',
  'overflow',
  'candidateOverflow',
  'inputIncomplete',
  'unresolvedCount'
] as const;

export type GPURedcapSSDForestCutOutput = {
  /** Smallest original row in each region, or 0xffffffff when the request is unavailable. */
  labels: GraphDataView<'uint32'>;
  /** Exact requested region count, or 0 when unavailable. */
  regionCount?: GraphDataView<'uint32'>;
  /** Total within-region SSD in the supplied scale, or NaN when unavailable. May overflow. */
  objective?: GraphDataView<'float32'>;
  status?: Pick<GPUBoundedResultStatusPort, 'complete' | 'invalidCount' | 'unresolvedCount'> & {
    /** One for malformed forest data or upstream loss. */
    inputIncomplete?: GraphDataView<'uint32'>;
  };
};

export type GPURedcapSSDForestCutProps = {
  id?: string;
  forest: {
    /** Permutation of original attribute rows in depth-first preorder, across all components. */
    rowOrder: GraphDataView<'uint32'>;
    /** Preorder index of each row's parent. A root points to itself. */
    parentPositions: GraphDataView<'uint32'>;
    /** Exclusive preorder end of each subtree, including the full interval at a root. */
    subtreeEnds: GraphDataView<'uint32'>;
    /** A zero certificate, nonzero loss word or unresolved work withholds the cut. */
    status?: Pick<
      GPUBoundedResultStatusPort, 'complete' | 'overflow' | 'candidateOverflow' | 'unresolvedCount'
    > & {
      inputIncomplete?: GraphDataView<'uint32'>;
    };
  };
  /** Packed row-major scoring attributes in original row order, already in the desired scale. */
  values: GraphDataView<'float32'>;
  /** Number of attributes per row (1–32, default 1). */
  columnCount?: number;
  /** Packed uint32 [regionCount, minimumRegionSize], both positive and at most the row count. */
  parameters: GraphDataView<'uint32'>;
  output: GPURedcapSSDForestCutOutput;
};

/**
 * Scores zero or one first-order REDCAP SSD cut on a caller-supplied forest. Supply a contiguity
 * spanning forest (e.g. a single-linkage minimum spanning forest) and the attributes used to score
 * it. Every candidate removes one tree edge. Its split must satisfy the row floor on both sides,
 * and the floor also applies to every uncut component. A disconnected forest stays disconnected.
 *
 * Sixteen-row tiles of centered float32 moments support a subtree and its complementary interval
 * pair. The winning split maximizes the between-side sum of squares, which minimizes within-region
 * SSD over every eligible single edge in the forest. Exact float32 gain ties choose the first
 * child in the supplied preorder. Near-ties can change with rounding. Normalized nonzero
 * deviations from each component's root below 2^-60 withhold the result and are counted by
 * `status.unresolvedCount`, which also counts eligible candidates with nonzero scaled mean gaps
 * whose squares could be subnormal. `status.invalidCount` counts non-finite input cells.
 *
 * Compile-time: column count, view shapes and which optional status/results are supplied.
 * Per-frame: forest, attributes, parameters and upstream status contents. Outputs are rewritten
 * on every encoding. A nonzero `status.complete` certifies a feasible zero- or one-edge result
 * at the exact requested count under the float32 scoring rule.
 */
export class GPURedcapSSDForestCut implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPURedcapSSDForestCutProps;
  readonly estimatedCommandNodeCount: number;
  private readonly rowCount: number;
  private readonly tileLevels: number;

  constructor(input: GPURedcapSSDForestCutProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'forest',
      'values',
      'columnCount',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? REDCAP_SSD_FOREST_CUT_ID;
    validateRequirement(
      id, Boolean(captured.forest && typeof captured.forest === 'object'), 'forest must be a port map'
    );
    validateRequirement(
      id, Boolean(captured.output && typeof captured.output === 'object'), 'output must be a port map'
    );
    const forest = captureConstructionFields(captured.forest, [
      'rowOrder',
      'parentPositions',
      'subtreeEnds',
      'status'
    ]);
    const output = captureConstructionFields(captured.output, [
      'labels',
      'regionCount',
      'objective',
      'status'
    ]);
    const props = Object.freeze({
      ...captured,
      forest: Object.freeze({
        ...forest,
        status: forest.status
          ? captureWritableStatusFields(id, forest.status, FOREST_STATUS_FIELDS, 'forest.status')
          : undefined
      }),
      output: Object.freeze({
        ...output,
        status: output.status
          ? captureWritableStatusFields(id, output.status, OUTPUT_STATUS_FIELDS)
          : undefined
      })
    });
    this.id = id;
    this.props = props;
    const identity = {id, contributor: REDCAP_SSD_FOREST_CUT_ID};
    validateSinglePackedView(props.forest.rowOrder, ['uint32'], identity, 'forest.rowOrder');
    const rowCount = props.forest.rowOrder.length;
    const columnCount = props.columnCount ?? 1;
    validateCapacity(
      id,
      'forest.rowOrder length',
      rowCount,
      1,
      GPU_REDCAP_SSD_FOREST_CUT_MAXIMUM_ROWS
    );
    validateCapacity(id, 'columnCount', columnCount, 1, GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS);
    this.rowCount = rowCount;
    this.tileLevels = Math.ceil(Math.log2(Math.ceil(rowCount / REDCAP_SSD_TILE_ROWS)));
    for (const [name, view, format, length] of [
      ['forest.parentPositions', props.forest.parentPositions, 'uint32', rowCount],
      ['forest.subtreeEnds', props.forest.subtreeEnds, 'uint32', rowCount],
      ['values', props.values, 'float32', rowCount * columnCount],
      ['parameters', props.parameters, 'uint32', GPU_REDCAP_SSD_FOREST_CUT_PARAMETER_LENGTH],
      ['output.labels', props.output.labels, 'uint32', rowCount]
    ] as const) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, length);
    }
    const outputs = this.getOutputViews();
    const inputs = this.getInputViews();
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      if (
        !view ||
        name === 'output.labels' ||
        name === 'values' ||
        name === 'parameters' ||
        name === 'forest.rowOrder' ||
        name === 'forest.parentPositions' ||
        name === 'forest.subtreeEnds'
      ) {
        continue;
      }
      validateSinglePackedView(
        view,
        [name === 'output.objective' ? 'float32' : 'uint32'],
        identity,
        name
      );
      validateViewLength(id, name, view, 1);
    }
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);

    const reductionNodes =
      1 + Math.max(1, Math.ceil(Math.log2(rowCount) / Math.log2(REDUCTION_ROWS_PER_GROUP)));
    const scalarNodes = Object.values(outputs).filter(Boolean).length - 1;
    this.estimatedCommandNodeCount =
      BASE_NODE_COUNT +
      getListRankingRoundCount(rowCount) +
      this.tileLevels +
      scalarNodes +
      Number(Boolean(props.forest.status?.unresolvedCount)) +
      2 * reductionNodes +
      (props.output.objective ? 4 + this.tileLevels + reductionNodes : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  private getInputViews() {
    const {forest, parameters, values} = this.props;
    return {
      'forest.rowOrder': forest.rowOrder,
      'forest.parentPositions': forest.parentPositions,
      'forest.subtreeEnds': forest.subtreeEnds,
      'forest.status.complete': forest.status?.complete,
      'forest.status.overflow': forest.status?.overflow,
      'forest.status.candidateOverflow': forest.status?.candidateOverflow,
      'forest.status.inputIncomplete': forest.status?.inputIncomplete,
      'forest.status.unresolvedCount': forest.status?.unresolvedCount,
      parameters,
      values
    };
  }

  private getOutputViews() {
    const {output} = this.props;
    return {
      'output.labels': output.labels,
      'output.regionCount': output.regionCount,
      'output.objective': output.objective,
      'output.status.complete': output.status?.complete,
      'output.status.inputIncomplete': output.status?.inputIncomplete,
      'output.status.invalidCount': output.status?.invalidCount,
      'output.status.unresolvedCount': output.status?.unresolvedCount
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount, tileLevels} = this;
    const columnCount = props.columnCount ?? 1;
    validateSpatialStatisticsBindings(graph, id, props, {
      'row scratch': 4 * rowCount,
      'normalized attributes': 4 * rowCount * columnCount,
      'tile moments': 16 * 2 ** tileLevels * columnCount
    });
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(this.getInputViews()),
      ...Object.values(this.getOutputViews())
    ]);
    return createRedcapSSDForestCutNodes(graph, id, props, rowCount, columnCount, tileLevels);
  }
}
