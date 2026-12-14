// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {resolveCellPrecision, type CellPrecision} from '../cell-indexing/cell-precision';
import {snapshotCellConstruction} from '../cell-indexing/cell-construction-snapshot';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {dggs, fp64arithmetic} from '@luma.gl/shaders';
import {
  createGraphChunkDispatchParameters,
  planGraphChunkDispatch,
  validateDisjointWritableViews,
  validateGraphChunkDispatchBindings,
  type GraphChunkDispatchPlan
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateMaximumCount,
  validateCapacity,
  validateSinglePackedView,
  validateGraphOutputsDisjointFromInputs
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createCellRowKernelNode,
  getCellRowDispatchLayouts,
  type CellRowKernelSource
} from '../cell-aggregation/cell-row-kernel';

import {S2_CELL_MEASURES_WGSL} from '../cell-indexing/s2-cell-measures-wgsl';
import {CELL_MEASURES_FP64_WGSL} from '../cell-indexing/cell-measures-fp64-wgsl';
import {S2_CELL_MEASURES_FP64_WGSL} from '../cell-indexing/s2-cell-measures-fp64-wgsl';

/** Storage component indices of whole fixed-stride records cannot wrap uint32. */
const MAXIMUM_CHUNK_COMPONENT_COUNT = 0xffffffff;

/** Status of one cell: the measures are valid. */
export const GPU_S2_CELL_MEASURES_STATUS_VALID = 0;
/** Status of one cell: the input is not a valid S2 cell ID, so its measures are NaN. */
export const GPU_S2_CELL_MEASURES_STATUS_INVALID = 1;
export type GPUS2CellMeasuresProps = {
  id?: string;
  cells: GraphDataView<'uint32x2'> | GraphVectorView<'uint32x2'>;
  /** Compile-time arithmetic choice; defaults to 'float32'. Outputs stay float32. */
  precision?: CellPrecision;
  output: {
    /** Spherical area (steradians), perimeter (radians). Multiply by radius squared/radius externally. */
    measures: GraphDataView<'float32x2'> | GraphVectorView<'float32x2'>;
    /**
     * Per cell: {@link GPU_S2_CELL_MEASURES_STATUS_VALID} (0) or
     * {@link GPU_S2_CELL_MEASURES_STATUS_INVALID} (1, invalid cell ID).
     */
    status: GraphDataView<'uint32'> | GraphVectorView<'uint32'>;
  };
};
/**
 * S2 spherical cell measurements at levels 0–30 using cancellation-free local increments.
 * Per-frame: cells contents. Compile-time: precision, row count and view layouts.
 * With precision 'double-single', uses the published double-single module for projection and local increments.
 *
 * Accepts packed or chunked row inputs; output chunks mirror inputs and keep whole fixed-stride records.
 */
export class GPUS2CellMeasures implements GPUCommandNodeProducer {
  readonly id: string;
  /** Upload plus one dispatch per nonempty chunk. */
  readonly estimatedCommandNodeCount: number;
  private readonly chunkPlan: GraphChunkDispatchPlan;

  private readonly precision: 'float32' | 'double-single';

  constructor(readonly props: GPUS2CellMeasuresProps) {
    props = snapshotCellConstruction(props, [
      'id',
      'cells',
      'precision',
      ['output', ['measures', 'status']]
    ]);
    this.props = props;
    this.id = props.id ?? 's2-cell-measures';
    this.precision = resolveCellPrecision(this.id, props.precision);
    const id = this.id;
    this.chunkPlan = planGraphChunkDispatch(id, {
      cells: props.cells,
      measures: props.output.measures,
      status: props.output.status
    });
    validateCapacity(id, 'cells row count', this.chunkPlan.totalLength, 0);
    for (const chunk of this.chunkPlan.chunks) {
      if (chunk.views['cells'])
        validateSinglePackedView(
          chunk.views['cells'],
          ['uint32x2'],
          `${id} cells chunk ${chunk.chunkIndex}`
        );
      validateMaximumCount(
        id,
        'cells chunk components',
        chunk.length * 2,
        MAXIMUM_CHUNK_COMPONENT_COUNT
      );
      if (chunk.views['measures'])
        validateSinglePackedView(
          chunk.views['measures'],
          ['float32x2'],
          `${id} measures chunk ${chunk.chunkIndex}`
        );
      validateMaximumCount(
        id,
        'measures chunk components',
        chunk.length * 2,
        MAXIMUM_CHUNK_COMPONENT_COUNT
      );
      if (chunk.views['status'])
        validateSinglePackedView(
          chunk.views['status'],
          ['uint32'],
          `${id} status chunk ${chunk.chunkIndex}`
        );
      validateMaximumCount(
        id,
        'status chunk components',
        chunk.length,
        MAXIMUM_CHUNK_COMPONENT_COUNT
      );
    }
    validateDisjointWritableViews(id, props.output);
    this.estimatedCommandNodeCount =
      (this.chunkPlan.chunks.length > 0 ? 1 : 0) + this.chunkPlan.nonemptyChunkCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateGraphOutputsDisjointFromInputs(this.id, Object.values(props.output), [props.cells]);
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    validateMaximumCount(
      id,
      'storage bindings',
      4,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateGraphChunkDispatchBindings(graph, id, this.chunkPlan);
    const layouts = getCellRowDispatchLayouts(graph, id, this.chunkPlan.chunks);
    const {slots, nodes} = createGraphChunkDispatchParameters(graph, {
      id: `${id}-chunks`,
      plan: this.chunkPlan
    });
    const usesFP64 = this.precision === 'double-single';
    const preparedSource: CellRowKernelSource = {
      fp64Module: usesFP64 ? fp64arithmetic : undefined
    };
    const declarations = `${dggs.source}\n${usesFP64 ? `${CELL_MEASURES_FP64_WGSL}\n${S2_CELL_MEASURES_FP64_WGSL}` : S2_CELL_MEASURES_WGSL}`;
    const chunkNodes = this.chunkPlan.chunks
      .filter(chunk => chunk.length > 0)
      .map(chunk =>
        createCellRowKernelNode(graph, {
          id: `${id}-${chunk.chunkIndex}`,
          kernelId: 'GPUS2CellMeasures',
          operation: 'GPUS2CellMeasures',
          variant: usesFP64 ? 'unit-sphere-fp64' : 'unit-sphere',
          length: chunk.length,
          layout: layouts[chunk.chunkIndex],
          parameters: slots[chunk.chunkIndex],
          bindings: [
            {name: 'cells', view: chunk.views['cells'], type: 'u32', access: 'read', components: 2},
            {
              name: 'measures',
              view: chunk.views['measures'],
              type: 'f32',
              access: 'read_write',
              components: 2
            },
            {
              name: 'status',
              view: chunk.views['status'],
              type: 'u32',
              access: 'read_write',
              components: 1
            }
          ],
          preparedSource,
          recordKernel: false,
          declarations,
          body: `let cell = vec2u(cells[cellsOffset + index * 2u + 1u], cells[cellsOffset + index * 2u]);
var failure = select(1u, 0u, dggs_s2_is_valid_cell_id(cell));
var area = bitcast<f32>(0x7fc00000u | (index & 0u)); var perimeter = area;
if (failure == 0u) {
  let measured = cellMeasuresGetS2(cell);
  area = measured.area; perimeter = measured.perimeter;
}
measures[measuresOffset + index * 2u] = area; measures[measuresOffset + index * 2u + 1u] = perimeter; status[statusOffset + index] = failure;`
        })
      );
    return [...nodes, ...chunkNodes];
  }
}
