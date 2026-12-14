// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUPolygonRasterization} from '../../raster-analysis/polygon-rasterization/gpu-polygon-rasterization';
import {validateRasterWritableBuffers} from '../../raster-analysis/raster-algebra/raster-algebra-utils';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import {
  EXCHANGE_GEOMETRY_NODE_ALLOWANCE,
  getExchangePolygonNodes
} from './raster-cell-exchange-geometry';
import {createRasterWinnerPublicationNode} from './publish-raster-winner-rows';
import {
  createExchangeScratchFactory,
  getExchangeInputViews,
  getExchangePixelGrid,
  snapshotExchangeCells,
  snapshotExchangeGrid,
  validateExchangeCells,
  validateExchangeGrid,
  validateExchangeStatus,
  validateExchangeView,
  type GPUH3RasterExchangeCells
} from './raster-cell-exchange-layout';

const OPERATION = 'GPUH3ToRaster';
/** Bounds each of the scanline crossing scratch planes to 16 MiB. */
const MAXIMUM_CROSSING_CAPACITY = 4194304;
/** Two packed radix sorts (128 nodes each), scan hierarchies, rasterization and both publishers. */
const RASTERIZATION_NODE_ALLOWANCE = 384;

export type GPUH3ToRasterOutput = {
  /** Target-ordered float32 band with NaN for unassigned pixels. */
  values: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  /** Original H3 row at each target pixel, or 0xffffffff if unassigned. */
  cellRows: GraphDataView<'uint32'>;
  /**
   * candidateOverflow reports insufficient scanline crossing capacity. Optional unresolvedCount
   * counts eligible rings lost during conversion to pixel coordinates.
   */
  status: Required<GPUCompletenessStatusPort & GPUCandidateStatusPort> &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>;
};

export type GPUH3ToRasterProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Projected planar native frame whose CRS matches grid.coordinateReferenceSystem.authority. */
  spatialContext: GPUSpatialContext;
  geometry: GPUH3RasterExchangeCells;
  /** Float32 affine packet from getGPURasterCellExchangeParameterValues. */
  parameters: GraphDataView<'float32'>;
  values: GraphDataView<'float32'>;
  /** Optional filter over original H3 rows. Zero or a nonfinite value excludes the row. */
  mask?: GraphDataView<'uint32'>;
  /** Optional upstream complete certificate. A supplied zero suppresses the burn. */
  inputComplete?: GraphDataView<'uint32'>;
  /** Maximum edge/target row crossings, 2 to 4194304. */
  crossingCapacity: number;
  output: GPUH3ToRasterOutput;
};

const STATUS_FIELDS = ['complete', 'candidateOverflow', 'unresolvedCount'] as const;

/**
 * Burns intensive cell values into the target raster at pixel centers. Rasterization uses
 * even-odd fill with [lower, upper) scanlines and [left, right) spans in edge-origin pixel
 * coordinates. If multiple eligible polygons contain the center, the first input row wins.
 * Missing or masked values do not compete. Small cells may miss every target pixel center.
 *
 * complete certifies evaluation without affine, upstream, pixel-space ring or crossing-capacity
 * loss. On such loss the burn emits an entirely missing raster. An ordinary miss also emits NaN, validity
 * zero and the original-row sentinel. The output remains in the target affine's row order.
 *
 * Reference tier: the inherited rasterizer fills each scanline span in one invocation, with up
 * to grid.width columns per invocation. crossingCapacity bounds the crossing table separately.
 *
 * Per-frame: contents of the affine, keys, supplied geometry, values, mask and inputComplete.
 * Compile-time: grid shape and pixel convention, spatial frame, word order, boundary stride,
 * view lengths, crossing capacity and optional port presence.
 */
export class GPUH3ToRaster implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUH3ToRasterProps;
  readonly estimatedCommandNodeCount: number;
  private readonly boundaryStride: number;
  private readonly pixelCount: number;

  constructor(inputProps: GPUH3ToRasterProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'spatialContext',
      'geometry',
      'parameters',
      'values',
      'mask',
      'inputComplete',
      'crossingCapacity',
      'output'
    ]);
    this.id = captured.id ?? 'h3-to-raster';
    const label = this.id;
    validateRequirement(
      label,
      Boolean(captured.spatialContext),
      'spatialContext must declare a projected planar frame'
    );
    validateRequirement(
      label,
      Boolean(captured.geometry),
      'geometry must supply H3 cells and projected boundaries'
    );
    validateRequirement(label, Boolean(captured.output), 'output must supply caller-owned views');
    const capturedOutput = captureConstructionFields(captured.output, [
      'values',
      'validity',
      'cellRows',
      'status'
    ]);
    validateExchangeStatus(label, 'output.status', capturedOutput.status, STATUS_FIELDS);
    const props = Object.freeze({
      ...captured,
      grid: snapshotExchangeGrid(label, captured.grid),
      spatialContext: snapshotConstructionSpatialContext(captured.spatialContext),
      geometry: snapshotExchangeCells(captured.geometry),
      output: Object.freeze({
        ...capturedOutput,
        status: captureConstructionFields(capturedOutput.status, STATUS_FIELDS)
      })
    });
    this.props = props;
    this.pixelCount = validateExchangeGrid(
      label,
      props.grid,
      props.spatialContext,
      props.parameters
    );
    this.boundaryStride = validateExchangeCells(label, props.geometry);
    validateMaximumCount(
      label,
      'grid.height * (grid.width + 1)',
      props.grid.height * (props.grid.width + 1),
      0xffffffff
    );
    validateCapacity(
      label,
      'crossingCapacity',
      props.crossingCapacity,
      2,
      MAXIMUM_CROSSING_CAPACITY
    );

    const rowCount = props.geometry.cells.length;
    const {output} = props;
    validateExchangeView(label, 'values', props.values, 'float32', rowCount);
    if (props.mask) validateExchangeView(label, 'mask', props.mask, 'uint32', rowCount);
    if (props.inputComplete)
      validateExchangeView(label, 'inputComplete', props.inputComplete, 'uint32', 1);
    validateExchangeView(label, 'output.values', output.values, 'float32', this.pixelCount);
    validateExchangeView(label, 'output.validity', output.validity, 'uint32', this.pixelCount);
    validateExchangeView(label, 'output.cellRows', output.cellRows, 'uint32', this.pixelCount);
    validateExchangeView(label, 'output.status.complete', output.status.complete, 'uint32', 1);
    validateExchangeView(
      label,
      'output.status.candidateOverflow',
      output.status.candidateOverflow,
      'uint32',
      1
    );
    if (output.status.unresolvedCount !== undefined) {
      validateExchangeView(
        label,
        'output.status.unresolvedCount',
        output.status.unresolvedCount,
        'uint32',
        1
      );
    }
    const {status, ...columns} = output;
    const writable = {...columns, ...status};
    validateRasterWritableBuffers(label, writable);
    validateGraphOutputsDisjointFromInputs(label, writable, {
      ...getExchangeInputViews(props.geometry),
      parameters: props.parameters,
      values: props.values,
      mask: props.mask,
      inputComplete: props.inputComplete
    });
    this.estimatedCommandNodeCount =
      EXCHANGE_GEOMETRY_NODE_ALLOWANCE + RASTERIZATION_NODE_ALLOWANCE;
    validateCommandNodeBudget(label, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output, inputComplete} = props;
    const {status, ...columns} = output;
    const rowCount = props.geometry.cells.length;
    const views = [
      ...Object.values(getExchangeInputViews(props.geometry)),
      props.parameters,
      props.values,
      props.mask,
      inputComplete,
      ...Object.values(columns),
      ...Object.values(status)
    ];
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views, {
      'projected ring planes': props.geometry.boundaries.length * 8,
      'polygon offset planes': (rowCount + 1) * 4,
      'crossing and sort planes': props.crossingCapacity * 4,
      'unresolved ring count': status.unresolvedCount ? 0 : 4
    });

    const unresolvedCount =
      status.unresolvedCount ??
      createExchangeScratchFactory(graph, id)('unresolved-ring-count', 'uint32', 1);
    const layout = getExchangePolygonNodes(graph, {
      id,
      operation: OPERATION,
      direction: 'burn',
      geometry: props.geometry,
      boundaryStride: this.boundaryStride,
      parameters: props.parameters,
      grid: props.grid,
      values: props.values,
      mask: props.mask,
      inputComplete,
      unresolvedCount
    });
    return [
      ...layout.nodes,
      ...new GPUPolygonRasterization({
        id: `${id}-internal-rasterize`,
        grid: getExchangePixelGrid(props.grid),
        positions: layout.positions,
        featureOffsets: layout.featureOffsets,
        polygonOffsets: layout.polygonOffsets,
        ringOffsets: layout.ringOffsets,
        crossingCapacity: props.crossingCapacity,
        parameters: layout.identityParameters,
        output: {zones: output.cellRows, status: {overflow: status.candidateOverflow}}
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-complete`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          {name: 'affineValid', view: layout.affineValid, type: 'u32', access: 'read'},
          {name: 'candidateOverflow', view: status.candidateOverflow, type: 'u32', access: 'read'},
          {name: 'unresolvedCount', view: unresolvedCount, type: 'u32', access: 'read'},
          {name: 'complete', view: status.complete, type: 'u32', access: 'read_write'},
          ...(inputComplete
            ? [
                {
                  name: 'inputComplete',
                  view: inputComplete,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : [])
        ],
        body: /* wgsl */ `
complete[completeOffset] = u32(affineValid[affineValidOffset] != 0u &&
  candidateOverflow[candidateOverflowOffset] == 0u && unresolvedCount[unresolvedCountOffset] == 0u
  ${inputComplete ? '&& inputComplete[inputCompleteOffset] == 1u' : ''});
`
      }),
      createRasterWinnerPublicationNode(graph, {
        id: `${id}-gather-values`,
        operation: OPERATION,
        winnerRows: output.cellRows,
        attributes: props.values,
        complete: status.complete,
        values: output.values,
        validity: output.validity,
        missingValue: 'nan',
        invalidateWinnerRows: true
      })
    ];
  }
}
