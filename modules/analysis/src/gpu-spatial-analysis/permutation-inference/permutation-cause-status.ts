// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {isRootObjectPrototype} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  createWeightsLossNodes,
  getWeightsLossSources
} from '../spatial-weights/spatial-weights-loss';
import {
  getGPUSpatialWeightsChunks,
  type GPUChunkedSpatialWeights
} from '../spatial-weights/gpu-chunked-spatial-weights';
import {
  getGPUSpatialWeightsNeighborLoopWGSL,
  type GPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import {createSpatialStatisticsRowNode} from '../spatial-weights/spatial-statistics-row-dispatch';
import {getPermutationParameterWGSL} from './permutation-inference-kernels';

/** Scalar status shared by local and global permutation inference. */
export type GPUPermutationCauseStatus = Partial<
  Pick<GPUBoundedResultStatusPort, 'overflow' | 'candidateOverflow' | 'complete' | 'invalidCount'>
> & {
  /** Final weights capacity failed upstream, separately from the test's own `overflow`. */
  weightsOverflow?: GraphDataView<'uint32'>;
  /** Requested draws outside [1, maximumPermutations], or a local cutoff outside float32 (0,1). */
  invalidInput?: GraphDataView<'uint32'>;
  /**
   * Local inference only. One uint32 row counting analysis rows untested by design: kept
   * islands, rows with no surviving neighbor, local join counts with zero observed joins,
   * rows with undefined normalization (esda NaN), and rows that cannot draw the required
   * number of distinct others.
   */
  ineligibleCount?: GraphDataView<'uint32'>;
};

/** Supported scalar output keys, shared with construction snapshots. @internal */
export const GLOBAL_PERMUTATION_STATUS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'complete',
  'invalidCount',
  'weightsOverflow',
  'invalidInput'
] as const satisfies readonly (keyof GPUPermutationCauseStatus)[];

/** Scalar output keys including local-only design exclusions. @internal */
export const PERMUTATION_STATUS_FIELDS = [
  ...GLOBAL_PERMUTATION_STATUS_FIELDS,
  'ineligibleCount'
] as const;

/** Reject unsupported output requests before snapshotting. @internal */
export function validatePermutationStatusKeys(
  id: string,
  status: object,
  local: boolean,
  path = 'output.status'
) {
  const fields: readonly PropertyKey[] = local
    ? [...PERMUTATION_STATUS_FIELDS, 'neighborOverflow']
    : GLOBAL_PERMUTATION_STATUS_FIELDS;
  for (
    let port: object | null = status;
    port && !isRootObjectPrototype(port);
    port = Object.getPrototypeOf(port)
  ) {
    for (const name of Reflect.ownKeys(port)) {
      if (name === 'constructor' && port !== status) continue;
      validateRequirement(id, fields.includes(name), `${path}.${String(name)} has no writer`);
    }
  }
}

/** @internal */
export function validatePermutationCauseStatus(
  id: string,
  status: GPUPermutationCauseStatus & {neighborOverflow?: GraphDataView<'uint32'>} = {}
) {
  for (const name of [...PERMUTATION_STATUS_FIELDS, 'neighborOverflow'] as const) {
    const view = status[name];
    if (view) {
      validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`);
      validateCapacity(id, `output.status.${name} length`, view.length, 1, 1);
    }
  }
}

/** Clears the test's own capacity flag before any local neighbor loss is recorded. @internal */
export function createPermutationOverflowResetNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    overflow: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${props.id}-count-validity`,
    operation: props.operation,
    variant: 'count-validity',
    bindings: [{name: 'overflow', view: props.overflow, type: 'u32', access: 'read_write'}],
    invocationCount: 1,
    body: 'overflow[overflowOffset] = 0u;'
  });
}

/** Separate kernels publish input causes within the baseline binding budget. @internal */
export function getPermutationCauseStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
    parameters: GraphDataView<'uint32'>;
    maximumPermutations: number;
    status?: GPUPermutationCauseStatus & {neighborOverflow?: GraphDataView<'uint32'>};
    rowPositions?: GraphDataView<'uint32'>;
    maximumNeighbors?: number;
    usesSignificanceLevel?: boolean;
  }
): GPUCommandNode<Parameters>[] {
  const {id, operation, status} = props;
  const sources = getWeightsLossSources([props.weights], id, true);
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (status?.weightsOverflow)
    nodes.push(
      ...createWeightsLossNodes(
        graph,
        `${id}-cause-weights`,
        sources.overflow,
        status.weightsOverflow
      )
    );
  if (status?.candidateOverflow)
    nodes.push(
      ...createWeightsLossNodes(
        graph,
        `${id}-cause-candidates`,
        sources.candidateOverflow,
        status.candidateOverflow
      )
    );
  if (status?.invalidInput)
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-cause-settings`,
        operation,
        invocationCount: 1,
        bindings: [
          {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
          {name: 'invalidInput', view: status.invalidInput, type: 'u32', access: 'read_write'}
        ],
        declarations: getPermutationParameterWGSL(props.maximumPermutations),
        body: `invalidInput[invalidInputOffset] = u32(!isPermutationCountValid()${props.usesSignificanceLevel ? ' || !isPermutationSignificanceValid()' : ''});`
      })
    );
  const neighborOverflow = status?.neighborOverflow;
  if (neighborOverflow && props.rowPositions) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-cause-neighbors-clear`,
        operation,
        view: neighborOverflow,
        type: 'u32',
        value: '0u',
        componentCount: 1
      })
    );
    const rows = props.rowPositions.length - 1;
    for (const [chunkIndex, chunk] of getGPUSpatialWeightsChunks(props.weights).entries())
      nodes.push(
        createSpatialStatisticsRowNode(graph, {
          id: `${id}-cause-neighbors-${chunkIndex}`,
          operation,
          rowBase: chunk.rowStart,
          invocationCount: chunk.rowCount,
          bindings: [
            {name: 'offsets', view: chunk.weights.offsets, type: 'u32', access: 'read'},
            {name: 'neighbors', view: chunk.weights.neighbors, type: 'u32', access: 'read'},
            {name: 'weights', view: chunk.weights.weights, type: 'f32', access: 'read'},
            {name: 'positions', view: props.rowPositions, type: 'u32', access: 'read'},
            {
              name: 'neighborOverflow',
              view: neighborOverflow,
              type: 'atomic<u32>',
              access: 'read_write'
            }
          ],
          declarations: `const ROWS: u32 = ${rows}u;`,
          body: `if (positions[positionsOffset + index] != 0xffffffffu) {
  var count = 0u;
  ${getGPUSpatialWeightsNeighborLoopWGSL('positions[positionsOffset + neighbor] != 0xffffffffu', 'count++;', 'index', 'WEIGHTS_ROW_START')}
  if (count > ${props.maximumNeighbors ?? 32}u) { atomicMax(&neighborOverflow[neighborOverflowOffset], 1u); }
}`
        })
      );
  }
  return nodes;
}
