// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompactPairPort} from '../../analysis-core/contracts/ports';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {CELL_ENTRIES_PER_BOX} from './label-conflict-graph-kernels';
import {getLabelConflictGraphNodes} from './label-conflict-graph-nodes';
import {
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS,
  GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH,
  LABEL_CONFLICT_GRAPH_OPERATION
} from './label-conflict-graph-parameters';

const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'] as const;
const OUTPUT_FIELDS = [
  'leftRows',
  'rightRows',
  'degrees',
  'offsets',
  'neighbors',
  'status'
] as const;

// Two packed radix sorts of at most 32 bits and three single-view scans, including their scratch
// passes, fit within this allowance at the maximum supported shape.
const SORT_AND_SCAN_NODE_ALLOWANCE = 512;
const LOCAL_NODE_ALLOWANCE = 24;

/**
 * Caller-owned one-row uint32 views. requiredCount counts all conflicts between eligible rows.
 * count is the number retained; overflow is one if count is smaller than requiredCount.
 * invalidCount counts malformed or ownerless rows. Invalid cell parameters reject
 * every row. complete is one only when the parameters and all rows are usable and no pairs were lost.
 */
export type GPULabelConflictGraphStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>
>;

/** Caller-owned compact pair and symmetric CSR outputs. Each view is packed uint32. */
export type GPULabelConflictGraphOutput = Omit<GPUCompactPairPort, 'status'> & {
  /** Degree of each candidate in the retained graph. */
  degrees: GraphDataView<'uint32'>;
  /** One CSR offset per candidate plus a sentinel at 2 * status.count. */
  offsets: GraphDataView<'uint32'>;
  /** Ascending neighbor rows per candidate; only [0, 2 * status.count) is written. */
  neighbors: GraphDataView<'uint32'>;
  status: GPULabelConflictGraphStatus;
};

/** Properties for {@link GPULabelConflictGraph}. */
export type GPULabelConflictGraphProps = {
  id?: string;
  /** Planar box coordinates; defaults to native planar units such as screen pixels. */
  spatialContext?: GPUSpatialContext;
  /** One [minX, minY, maxX, maxY] row per candidate. */
  boxes: GraphDataView<'float32x4'>;
  /** One owner feature ID per candidate. The missing ID 0xffffffff excludes the row. */
  featureIds: GraphDataView<'uint32'>;
  /** Packed values from getGPULabelConflictGraphParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Pair capacity, including zero. The CSR neighbor capacity is twice this value. */
  maximumPairs: number;
  output: GPULabelConflictGraphOutput;
};

type InputViews = Pick<GPULabelConflictGraphProps, 'boxes' | 'featureIds' | 'parameters'>;

/**
 * Builds a conflict graph from strict interior overlaps of axis-aligned planar boxes. Touching
 * boxes and same-feature pairs do not conflict. Each retained pair is (left, right) with left <
 * right, and pairs are in lexicographic order. On overflow the retained graph is the prefix of
 * that order, and every degree and CSR row describes precisely the same retained graph.
 *
 * The spatial hash indexes up to four cells per box axis in [-16384, 16383]. Any valid box
 * outside safe hash coverage takes an exact GPU fallback against the other candidates.
 * Non-finite, empty, inverted and ownerless boxes have degree zero. Dense cells or many
 * fallback rows can produce quadratic work, even when maximumPairs is small.
 *
 * Per-frame: contents of boxes, featureIds and parameters.
 * Compile-time: id, spatialContext, maximumPairs, view identities and lengths.
 */
export class GPULabelConflictGraph implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount = LOCAL_NODE_ALLOWANCE + SORT_AND_SCAN_NODE_ALLOWANCE;
  private readonly inputs: Readonly<InputViews>;
  private readonly output: Readonly<GPULabelConflictGraphOutput>;
  private readonly maximumPairs: number;

  constructor(props: GPULabelConflictGraphProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'maximumPairs',
      'output'
    ]);
    const id = snapshot.id ?? 'label-conflict-graph';
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, snapshot.spatialContext);
    this.maximumPairs = snapshot.maximumPairs;
    validateCapacity(
      id,
      'maximumPairs',
      this.maximumPairs,
      0,
      GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS
    );

    this.inputs = captureConstructionFields(props, ['boxes', 'featureIds', 'parameters']);
    const {boxes, featureIds, parameters} = this.inputs;
    const identity = {id, contributor: LABEL_CONFLICT_GRAPH_OPERATION};
    validateSinglePackedView(boxes, ['float32x4'], identity, 'boxes');
    const rowCount = boxes.length;
    validateCapacity(
      id,
      'boxes length',
      rowCount,
      0,
      GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT
    );
    validateSinglePackedView(featureIds, ['uint32'], identity, 'featureIds');
    validateViewLength(id, 'featureIds', featureIds, rowCount);
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH);

    validateRequirement(
      id,
      snapshot.output != null && typeof snapshot.output === 'object',
      'output must contain the pair, CSR and status views'
    );
    const output = captureConstructionFields(snapshot.output, OUTPUT_FIELDS);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must contain the named uint32 scalar views'
    );
    validateStatusFields(
      id,
      output.status,
      STATUS_FIELDS,
      name =>
        `output.status.${String(name)} is unsupported; accepted fields are ${STATUS_FIELDS.join(', ')}`
    );
    this.output = Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, STATUS_FIELDS)
    });
    const expectedLengths = {
      leftRows: this.maximumPairs,
      rightRows: this.maximumPairs,
      degrees: rowCount,
      offsets: rowCount + 1,
      neighbors: 2 * this.maximumPairs
    };
    const outputViews = this.getOutputViews();
    for (const [name, view] of Object.entries(outputViews)) {
      validateSinglePackedView(view, ['uint32'], identity, name);
    }
    for (const name of ['leftRows', 'rightRows', 'degrees', 'offsets', 'neighbors'] as const) {
      validateViewLength(id, `output.${name}`, this.output[name], expectedLengths[name]);
    }
    for (const name of STATUS_FIELDS) {
      validateViewLength(id, `output.status.${name}`, this.output.status[name], 1);
    }
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.inputs);
    const outputBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      const buffer = getGraphViewBufferIdentity(view);
      validateRequirement(
        id,
        !outputBuffers.has(buffer),
        `${name} must use a distinct output buffer from ${outputBuffers.get(buffer)}`
      );
      outputBuffers.set(buffer, name);
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, inputs, output, maximumPairs} = this;
    validateGraphChunkBindingRanges(graph, id, {...inputs, ...this.getOutputViews()});
    const rowCount = inputs.boxes.length;
    const possiblePairCount = (rowCount * (rowCount - 1)) / 2;
    const storedCapacity = Math.min(maximumPairs, possiblePairCount);
    const scratchLengths = {
      'cell visit offsets': rowCount * (CELL_ENTRIES_PER_BOX + 1) + 1,
      'pair and partial row offsets': rowCount + 1,
      'directed edge sort keys': Math.max(1, 2 * storedCapacity)
    };
    for (const [name, length] of Object.entries(scratchLengths)) {
      const byteLength = length * Uint32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce boxes length or maximumPairs'
      );
      validateCapacity(
        id,
        `${name} buffer byteLength`,
        byteLength,
        0,
        graph.device.limits.maxBufferSize
      );
    }
    return getLabelConflictGraphNodes(graph, {
      id,
      inputs,
      output,
      storedCapacity
    });
  }

  private getOutputViews(): Record<string, GraphDataView<'uint32'>> {
    const {leftRows, rightRows, degrees, offsets, neighbors, status} = this.output;
    return {
      'output.leftRows': leftRows,
      'output.rightRows': rightRows,
      'output.degrees': degrees,
      'output.offsets': offsets,
      'output.neighbors': neighbors,
      ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]]))
    };
  }
}
