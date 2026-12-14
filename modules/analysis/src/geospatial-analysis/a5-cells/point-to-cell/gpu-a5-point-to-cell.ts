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
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {dggs, fp64} from '@luma.gl/shaders';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../../analysis-core/contracts/status';
import {
  validateCellDispatchBindings,
  validateCellDispatchOutputs,
  validateCellReadWriteDispatch
} from '../../../analysis-core/graph-support/cell-dispatch-validation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {A5_MAXIMUM_RESOLUTION} from '../a5-key-layout';
import type {A5PointToCellOptions} from '../cpu-a5-point-to-cell-operation';
import {A5_POINT_TO_CELL_CURVE_WGSL} from './a5-point-to-cell-curve-wgsl';
import {
  getA5PointToCellParametersWGSL,
  resolveA5LookupSpatialContext
} from './a5-point-to-cell-parameters';
import {A5_POINT_TO_CELL_PROJECTION_WGSL} from './a5-point-to-cell-projection-wgsl';

const OPERATION = 'a5-point-to-cell';
/** Caps each packed input and output binding at 8 MiB, matching A5 aggregation's input cap. */
export const MAXIMUM_A5_POINT_ROWS = 1_048_576;
/** Three 256-way reduction levels and a final publish per counter at the maximum row count. */
const REDUCTION_NODE_ALLOWANCE = 4;
const STATUS_FIELDS = ['invalidCount', 'unresolvedCount', 'complete'] as const;

export type GPUA5PointToCellOutput = {
  /** Little-endian (low, high) A5 0.8 words. An excluded row has two 0xffffffff words. */
  cells: GraphDataView<'uint32x2'>;
  /** One for a resolved key. Pass as GPUA5CellAggregation's mask for nonempty batches. */
  validity: GraphDataView<'uint32'>;
  /** Exact row flags: bit 0 masked, bit 1 invalid coordinate, bit 2 unresolved, zero resolved. */
  flags: GraphDataView<'uint32'>;
  /**
   * invalidCount counts selected rows outside the supported coordinate domain.
   * unresolvedCount counts selected in-domain rows for which no key could be certified.
   * complete is one if every selected, in-domain point has a key.
   */
  status: Required<
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> &
      GPUInvalidStatusPort &
      GPUCompletenessStatusPort
  >;
};

export type GPUA5PointToCellProps = A5PointToCellOptions & {
  id?: string;
  /** Packed WGS84 longitude/latitude in degrees in [-180, 180] × [-90, 90]. */
  positions: GraphDataView<'float32x2'>;
  /** Optional selection flags, one per point. Nonzero selects a row. */
  mask?: GraphDataView<'uint32'>;
  output: GPUA5PointToCellOutput;
};

/**
 * Looks up A5 0.8 cells in GPU-resident WGS84 positions. Face and sector ties and points
 * without a strictly interior pentagon candidate are reported as unresolved.
 * Per-frame inputs are positions and mask contents. Resolution, spatial context, row count,
 * view layouts, and port presence are compile-time. Destinations are caller-owned.
 */
export class GPUA5PointToCell implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<
    Pick<GPUA5PointToCellProps, 'positions' | 'mask' | 'resolution' | 'output'>
  >;

  constructor(props: GPUA5PointToCellProps) {
    const construction = captureConstructionFields(props, [
      'id',
      'positions',
      'mask',
      'resolution',
      'spatialContext',
      'output'
    ]);
    const {id = OPERATION, positions, mask, resolution, spatialContext} = construction;
    validateRequirement(
      id,
      typeof construction.output === 'object' && construction.output !== null,
      'output must contain caller-owned views'
    );
    const fields = captureConstructionFields(construction.output, [
      'cells',
      'validity',
      'flags',
      'status'
    ]);
    validateRequirement(
      id,
      typeof fields.status === 'object' && fields.status !== null,
      'output.status must contain invalidCount, unresolvedCount and complete scalar views'
    );
    const status = captureWritableStatusFields(id, fields.status, STATUS_FIELDS);
    const output = Object.freeze({...fields, status});
    resolveA5LookupSpatialContext(id, spatialContext);
    const identity = {id, contributor: 'GPUA5PointToCell'};
    validateCapacity(id, 'resolution', resolution, 0, A5_MAXIMUM_RESOLUTION);
    validateSinglePackedView(positions, ['float32x2'], identity, 'positions');
    validateCapacity(id, 'positions.length', positions.length, 0, MAXIMUM_A5_POINT_ROWS);
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', mask, positions.length);
    }
    validateSinglePackedView(output.cells, ['uint32x2'], identity, 'output.cells');
    validateViewLength(id, 'output.cells', output.cells, positions.length);
    const rowOutputs = {
      'output.cells': output.cells,
      'output.validity': output.validity,
      'output.flags': output.flags
    };
    for (const name of ['validity', 'flags'] as const) {
      validateSinglePackedView(output[name], ['uint32'], identity, `output.${name}`);
      validateViewLength(id, `output.${name}`, output[name], positions.length);
    }
    const statusOutputs = {
      'output.status.invalidCount': status.invalidCount,
      'output.status.unresolvedCount': status.unresolvedCount,
      'output.status.complete': status.complete
    };
    for (const name of STATUS_FIELDS) {
      validateSinglePackedView(status[name], ['uint32'], identity, `output.status.${name}`);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }
    const destinations = {...rowOutputs, ...statusOutputs};
    validateCellDispatchOutputs(id, destinations, [
      positions.length === 0 ? statusOutputs : rowOutputs
    ]);
    validateGraphOutputsDisjointFromInputs(id, destinations, {positions, mask});
    if (positions.length !== 0) {
      validateCellReadWriteDispatch(
        id,
        {'output.status.unresolvedCount': status.unresolvedCount},
        {'output.status.complete': status.complete}
      );
    }
    this.id = id;
    this.props = Object.freeze({positions, mask, resolution, output});
    this.estimatedCommandNodeCount = positions.length === 0 ? 1 : 2 + 2 * REDUCTION_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {positions, mask, resolution, output} = props;
    const {cells, validity, flags, status} = output;
    const rowCount = positions.length;
    const statusFields = {
      'output.status.invalidCount': status.invalidCount,
      'output.status.unresolvedCount': status.unresolvedCount,
      'output.status.complete': status.complete
    };
    const fields = {
      positions,
      mask,
      'output.cells': cells,
      'output.validity': validity,
      'output.flags': flags,
      ...statusFields
    };
    validateGraphViewsBelongToGraph(id, graph, Object.values(fields));
    validateCapacity(
      id,
      'storage bindings',
      rowCount === 0 ? 3 : 6 + Number(mask !== undefined),
      0,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateCellDispatchBindings(
      graph,
      id,
      rowCount === 0 ? statusFields : fields,
      rowCount === 0 ? [] : [['row-count scratch planes', 4 * rowCount]]
    );
    const completeBinding = {
      name: 'complete',
      view: status.complete,
      type: 'u32',
      access: 'read_write'
    } as const;
    if (rowCount === 0) {
      return [
        createWGSLKernelNode(graph, {
          id: `${id}-empty`,
          operation: OPERATION,
          variant: 'empty-status',
          invocationCount: 1,
          bindings: [
            {name: 'invalidCount', view: status.invalidCount, type: 'u32', access: 'read_write'},
            {
              name: 'unresolvedCount',
              view: status.unresolvedCount,
              type: 'u32',
              access: 'read_write'
            },
            completeBinding
          ],
          body: `invalidCount[invalidCountOffset] = 0u;
  unresolvedCount[unresolvedCountOffset] = 0u;
  complete[completeOffset] = 1u;`
        })
      ];
    }

    const invalidRows = createTransientView(graph, `${id}-invalid-rows`, 'uint32', rowCount);
    const unresolvedRows = createTransientView(graph, `${id}-unresolved-rows`, 'uint32', rowCount);
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-lookup`,
        operation: OPERATION,
        variant: 'a5-0.8',
        invocationCount: rowCount,
        workgroupSize: 64,
        modules: [dggs, fp64],
        declarations: [
          getA5PointToCellParametersWGSL(resolution),
          IS_FINITE_BITS_WGSL,
          A5_POINT_TO_CELL_PROJECTION_WGSL,
          A5_POINT_TO_CELL_CURVE_WGSL
        ].join('\n'),
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          ...(mask ? [{name: 'rowMask', view: mask, type: 'u32', access: 'read'} as const] : []),
          {name: 'cells', view: cells, type: 'u32', access: 'read_write'},
          {name: 'validity', view: validity, type: 'u32', access: 'read_write'},
          {name: 'flags', view: flags, type: 'u32', access: 'read_write'},
          {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'},
          {name: 'unresolvedRows', view: unresolvedRows, type: 'u32', access: 'read_write'}
        ],
        body: `
  var key = A5_MISSING_KEY;
  var rowFlag = 0u;
  if (${mask ? 'rowMask[rowMaskOffset + index] == 0u' : 'false'}) {
    rowFlag = 1u;
  } else {
    let start = positionsOffset + index * 2u;
    let coordinates = vec2f(positions[start], positions[start + 1u]);
    if (!isFiniteBits(coordinates.x) || !isFiniteBits(coordinates.y) ||
        abs(coordinates.x) > 180.0 || abs(coordinates.y) > 90.0) {
      rowFlag = 2u;
    } else {
      key = a5Lookup(coordinates);
      rowFlag = select(0u, 4u, all(key == A5_MISSING_KEY));
    }
  }
  let destination = cellsOffset + index * 2u;
  cells[destination] = key.y;
  cells[destination + 1u] = key.x;
  validity[validityOffset + index] = select(0u, 1u, rowFlag == 0u);
  flags[flagsOffset + index] = rowFlag;
  invalidRows[invalidRowsOffset + index] = select(0u, 1u, rowFlag == 2u);
  unresolvedRows[unresolvedRowsOffset + index] = select(0u, 1u, rowFlag == 4u);`
      }),
      ...new GPUReduction({
        id: `${id}-invalid-count`,
        input: invalidRows,
        output: status.invalidCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-unresolved-count`,
        input: unresolvedRows,
        output: status.unresolvedCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-complete`,
        operation: OPERATION,
        variant: 'complete',
        invocationCount: 1,
        bindings: [
          {name: 'unresolvedCount', view: status.unresolvedCount, type: 'u32', access: 'read'},
          completeBinding
        ],
        body: `
  let allResolved = unresolvedCount[unresolvedCountOffset] == 0u;
  complete[completeOffset] = select(0u, 1u, allResolved);`
      })
    ];
  }
}
