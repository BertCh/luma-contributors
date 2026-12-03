// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  getGPUSphereRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGPUMultimodalAnalogueSearchParameterLength,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COLUMN_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_QUERY_COUNT,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_RESULT_CAPACITY,
  GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_ROW_COUNT,
  MINIMUM_NORMAL_FLOAT32
} from './analogue-search-parameters';
import {
  ANALOGUE_SEARCH_OPERATION,
  getAnalogueSearchNodes,
  type AnalogueSearchShape
} from './analogue-search-kernels';

/** How a contiguous block of feature columns contributes to a geographic match. */
export type GPUMultimodalAnalogueSearchBlock = {
  /** Number of contiguous columns occupied by this block. */
  columnCount: number;
  /** Cosine for embeddings, population-standardized Euclidean for numeric indicators. */
  metric: 'cosine' | 'euclidean';
};

/** Caller-owned, packed destinations of an analogue search. */
export type GPUMultimodalAnalogueSearchOutput = {
  /** Source row indices in query-major rank order. Unused slots hold 0xffffffff. */
  topIds: GraphDataView<'uint32'>;
  /** Combined distances in the same order as topIds. Unused slots hold NaN. */
  distances: GraphDataView<'float32'>;
  /** One for each filled result slot, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Number of filled result slots per query, capped at resultCapacity. */
  counts: GraphDataView<'uint32'>;
  /**
   * Weighted distance terms, indexed by (query, rank, block). Finite terms sum to the
   * reported distance up to float32 rounding. Missing or disabled terms and unused slots are NaN.
   */
  contributions: GraphDataView<'float32'>;
  /** Zero for unusable parameters or possible Euclidean squared-norm underflow. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

/** Inputs and output destinations for an exhaustive multimodal search over one table of places. */
export type GPUMultimodalAnalogueSearchProps = {
  /** Prefix for graph nodes and scratch. Defaults to 'multimodal-analogue-search'. */
  id?: string;
  /** Row-major feature matrix, with contiguous feature blocks in the declared order. */
  values: GraphDataView<'float32'>;
  blocks: readonly GPUMultimodalAnalogueSearchBlock[];
  /** Source row index for each query. Out-of-range IDs yield empty results. */
  queryIds: GraphDataView<'uint32'>;
  /** Optional nonzero block presence flags in (row, block) order. */
  blockMask?: GraphDataView<'uint32'>;
  /** Optional nonzero candidate selection mask, one element per place. */
  mask?: GraphDataView<'uint32'>;
  /** Optional nonzero candidate selection mask in (query, place) order. */
  regionMask?: GraphDataView<'uint32'>;
  /** Optional place positions. Required to use a positive exclusion radius. */
  positions?: GraphDataView<'float32x2'>;
  /** Planar/native by default. Also accepts longitude/latitude with great-circle distance. */
  spatialContext?: GPUSpatialContext;
  /** Float32 radius and block weights written by getGPUMultimodalAnalogueSearchParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Fixed number of result slots per query. */
  resultCapacity: number;
  /** Explicit ceiling for the exhaustive query-by-place scan. */
  maximumPairCount: number;
  output: GPUMultimodalAnalogueSearchOutput;
};

const SPATIAL_CONTEXT_SUPPORT = {
  ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  metricsByCoordinateSpace: {planar: ['native'], 'longitude-latitude': ['great-circle']},
  measure: 'distance'
} as const;
/** Leaves room for multiplying a rounded central angle by the rounded sphere radius. */
const MAXIMUM_SPHERE_RADIUS = 2 ** 126;
/** Each radix sort has at most eight digits, with a histogram, scan and scatter per digit. */
const SORT_COMMAND_NODE_ALLOWANCE = 128;
/** Includes mask preparation, column statistics and result publication. */
const LOCAL_COMMAND_NODE_ALLOWANCE = 17;

function validatePort<Format extends 'float32' | 'float32x2' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: ANALOGUE_SEARCH_OPERATION}, name);
  validateViewLength(id, name, view, length);
}

/**
 * Reference-tier exhaustive geographic analogue search. Each query refers to a place in the
 * feature table.
 * A pair uses the weighted mean distance over positive-weight blocks present on both sides.
 * Embeddings are L2-normalized, with cosine distance zero for two zero vectors and one for a
 * single zero vector. Euclidean columns use the population deviation of the complete rows in
 * their own block. Constant columns contribute zero. Candidate masks and geographic exclusion
 * do not change the standardization population. The query's own row is always excluded.
 *
 * Lower distances rank first. Equal computed distances rank by ascending source row index.
 * Invalid query IDs, no shared positive-weight blocks and candidates with unusable positions
 * during radius filtering yield empty slots as appropriate. They are defined missing-data cases.
 * Malformed parameter values or a positive radius without positions produce empty results and
 * clear status.complete. Zero weights across all blocks intentionally produce complete empty results.
 * An eligible, positive-weight Euclidean block with a nonzero computed standardized difference
 * and all difference magnitudes below 2^-63 also clears status.complete. Each square can
 * underflow in float32. Results and explanations remain available in computed-score order.
 *
 * Per-frame props are the contents of values, queryIds, blockMask, mask, regionMask, positions
 * and parameters. Compile-time props are id, all view shapes and identities, the presence of
 * optional views, blocks, spatialContext, resultCapacity and maximumPairCount.
 *
 * Search scans all pairs up to the explicit caller budget and uses global stable sorts. Pair
 * scratch grows with query count times place count. Standardization and pair scores use float32,
 * and subnormal input values and intermediate results can flush to zero on the device.
 */
export class GPUMultimodalAnalogueSearch implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUMultimodalAnalogueSearchProps;
  private readonly shape: AnalogueSearchShape;

  constructor(inputProps: GPUMultimodalAnalogueSearchProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'values',
      'blocks',
      'queryIds',
      'blockMask',
      'mask',
      'regionMask',
      'positions',
      'spatialContext',
      'parameters',
      'resultCapacity',
      'maximumPairCount',
      'output'
    ]);
    const id = props.id ?? 'multimodal-analogue-search';
    const identity = {id, contributor: ANALOGUE_SEARCH_OPERATION};
    this.id = id;
    validateRequirement(id, Array.isArray(props.blocks), 'blocks must be an array');
    const blockCount = props.blocks.length;
    validateCapacity(
      id,
      'blocks length',
      blockCount,
      1,
      GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_BLOCK_COUNT
    );
    let columnCount = 0;
    const standardizedColumns: {column: number; block: number}[] = [];
    const blocks = Array.from({length: blockCount}, (_, blockIndex) => {
      const inputBlock = props.blocks[blockIndex];
      const name = `blocks[${blockIndex}]`;
      validateRequirement(
        id,
        inputBlock !== null && typeof inputBlock === 'object',
        `${name} must be a block descriptor`
      );
      const block = captureConstructionFields(inputBlock, ['columnCount', 'metric']);
      validateCapacity(
        id,
        `${name}.columnCount`,
        block.columnCount,
        1,
        GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT
      );
      validateRequirement(
        id,
        block.metric === 'cosine' || block.metric === 'euclidean',
        `${name}.metric must be 'cosine' or 'euclidean'`
      );
      const firstColumn = columnCount;
      const firstStandardizedColumn = standardizedColumns.length;
      columnCount += block.columnCount;
      if (block.metric === 'euclidean') {
        for (let column = firstColumn; column < columnCount; column++) {
          standardizedColumns.push({column, block: blockIndex});
        }
      }
      return {...block, firstColumn, endColumn: columnCount, firstStandardizedColumn};
    });
    validateMaximumCount(
      id,
      'total blocks columnCount',
      columnCount,
      GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_COLUMN_COUNT
    );

    validateSinglePackedView(props.values, ['float32'], identity, 'values');
    const rowCount = props.values.length / columnCount;
    validateRequirement(
      id,
      Number.isInteger(rowCount),
      `values length must be a multiple of the total columnCount (${columnCount})`
    );
    validateCapacity(
      id,
      'values rowCount',
      rowCount,
      1,
      GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_ROW_COUNT
    );
    validateSinglePackedView(props.queryIds, ['uint32'], identity, 'queryIds');
    const queryCount = props.queryIds.length;
    validateCapacity(
      id,
      'queryIds length',
      queryCount,
      1,
      GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_QUERY_COUNT
    );
    const pairCount = rowCount * queryCount;
    validateCapacity(
      id,
      'maximumPairCount',
      props.maximumPairCount,
      1,
      GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COUNT
    );
    validateMaximumCount(
      id,
      'values rowCount times queryIds length (maximumPairCount)',
      pairCount,
      props.maximumPairCount
    );
    validateMaximumCount(
      id,
      'values rowCount times queryIds length times total columnCount',
      pairCount * columnCount,
      GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_PAIR_COLUMN_COUNT
    );
    validateCapacity(
      id,
      'resultCapacity',
      props.resultCapacity,
      1,
      Math.min(rowCount, GPU_MULTIMODAL_ANALOGUE_SEARCH_MAXIMUM_RESULT_CAPACITY)
    );

    if (props.blockMask !== undefined) {
      validatePort(id, 'blockMask', props.blockMask, 'uint32', rowCount * blockCount);
    }
    if (props.mask !== undefined) {
      validatePort(id, 'mask', props.mask, 'uint32', rowCount);
    }
    if (props.regionMask !== undefined) {
      validatePort(id, 'regionMask', props.regionMask, 'uint32', pairCount);
    }
    if (props.positions !== undefined) {
      validatePort(id, 'positions', props.positions, 'float32x2', rowCount);
    }
    validatePort(
      id,
      'parameters',
      props.parameters,
      'float32',
      getGPUMultimodalAnalogueSearchParameterLength(blockCount)
    );
    const spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      props.spatialContext,
      SPATIAL_CONTEXT_SUPPORT
    );
    const sphereRadius =
      spatialContext.coordinateSpace === 'longitude-latitude'
        ? getGPUSphereRadius(spatialContext)
        : undefined;
    if (sphereRadius !== undefined) {
      validateFiniteNumber(
        id,
        'spatialContext.sphereRadius',
        sphereRadius,
        MINIMUM_NORMAL_FLOAT32,
        MAXIMUM_SPHERE_RADIUS
      );
    }

    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must be a port map'
    );
    const outputFields = captureConstructionFields(props.output, [
      'topIds',
      'distances',
      'validity',
      'counts',
      'contributions',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must declare complete'
    );
    const output = {
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, ['complete'])
    };
    const resultLength = queryCount * props.resultCapacity;
    validatePort(id, 'output.topIds', output.topIds, 'uint32', resultLength);
    validatePort(id, 'output.distances', output.distances, 'float32', resultLength);
    validatePort(id, 'output.validity', output.validity, 'uint32', resultLength);
    validatePort(id, 'output.counts', output.counts, 'uint32', queryCount);
    validatePort(
      id,
      'output.contributions',
      output.contributions,
      'float32',
      resultLength * blockCount
    );
    validatePort(id, 'output.status.complete', output.status.complete, 'uint32', 1);
    const resultViews = {
      'output.topIds': output.topIds,
      'output.distances': output.distances,
      'output.validity': output.validity,
      'output.counts': output.counts,
      'output.contributions': output.contributions,
      'output.status.complete': output.status.complete
    };
    const inputViews = {
      values: props.values,
      queryIds: props.queryIds,
      blockMask: props.blockMask,
      mask: props.mask,
      regionMask: props.regionMask,
      positions: props.positions,
      parameters: props.parameters
    };
    validateDisjointWritableViews(id, resultViews, {separateDispatches: true});
    validateDisjointWritableViews(
      id,
      {
        'output.topIds': output.topIds,
        'output.distances': output.distances,
        'output.validity': output.validity,
        'output.counts': output.counts
      },
      {strictAlignedBindings: true}
    );
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.contributions': output.contributions},
      {'output.topIds': output.topIds}
    );
    validateGraphOutputsDisjointFromInputs(id, resultViews, inputViews);
    validateWritableImportHandles(id, resultViews, inputViews);
    this.props = {...props, output, spatialContext, blocks};
    this.shape = {
      rowCount,
      queryCount,
      pairCount,
      columnCount,
      blocks,
      standardizedColumns,
      sphereRadius
    };
    this.estimatedCommandNodeCount =
      LOCAL_COMMAND_NODE_ALLOWANCE + (queryCount > 1 ? 2 : 1) * SORT_COMMAND_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares graph-owned scratch and ordered GPU work. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, shape} = this;
    const filterBindingCount =
      4 +
      Number(Boolean(props.mask)) +
      Number(Boolean(props.regionMask)) +
      (props.positions ? 2 : 0);
    // The explanation's six or seven bindings also bound scoring and publication.
    const explanationBindingCount = shape.standardizedColumns.length ? 7 : 6;
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      Math.max(filterBindingCount, explanationBindingCount),
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateGraphChunkBindingRanges(graph, id, {
      values: props.values,
      queryIds: props.queryIds,
      mask: props.mask,
      regionMask: props.regionMask,
      blockMask: props.blockMask,
      positions: props.positions,
      parameters: props.parameters,
      'output.topIds': props.output.topIds,
      'output.distances': props.output.distances,
      'output.validity': props.output.validity,
      'output.counts': props.output.counts,
      'output.contributions': props.output.contributions,
      'output.status.complete': props.output.status.complete
    });
    // Every individual transient is bounded by the largest of these scalar planes.
    for (const [name, length, hint] of [
      [
        'feature scratch',
        shape.rowCount * shape.columnCount,
        'reduce values rowCount or blocks columnCount'
      ],
      ['pair and sort scratch', shape.pairCount, 'reduce values rowCount or queryIds length'],
      [
        'statistics scratch',
        Math.max(shape.standardizedColumns.length * 2, shape.blocks.length + 1),
        'reduce blocks columnCount or length'
      ]
    ] as const) {
      const byteLength = length * 4;
      validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, hint);
      validateMaximumCount(id, `${name} byteLength`, byteLength, graph.device.limits.maxBufferSize);
    }
    return getAnalogueSearchNodes(graph, id, props, shape);
  }
}
