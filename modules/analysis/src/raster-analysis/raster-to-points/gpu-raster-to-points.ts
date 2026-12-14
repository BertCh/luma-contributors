// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getNamedRasterAlgebraInputViews,
  validateRasterAlgebraInput
} from '../raster-algebra/raster-algebra-input';
import {validateRasterWritableBuffers} from '../raster-algebra/raster-algebra-utils';
import {snapshotRasterBand, snapshotRasterGrid} from '../raster-band-utils';
import {resolveRasterToPointsFrame} from './raster-to-points-frame';
import {getRasterToPointsCommandNodes} from './raster-to-points-kernels';
import {
  GPU_RASTER_TO_POINTS_PARAMETER_LENGTH,
  MAXIMUM_RASTER_TO_POINTS_ROWS,
  packRasterToPointsParameters,
  RASTER_TO_POINTS_ID
} from './raster-to-points-parameters';

const STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
// Four scan levels and three offset passes cover a uint32 row count at 256 rows per workgroup.
const SCAN_COMMAND_NODE_ALLOWANCE = 7;

/** Caller-owned columns for one stable compact list. Only `[0, status.count)` is live. */
export type GPURasterToPointsOutput = Omit<GPUCompactOutput, 'status'> & {
  /** Linear source cell rows (`row * grid.width + column`), relative to this grid. Sets capacity. */
  ids: GraphDataView<'uint32'>;
  /** Packed XY in the contributor's `spatialContext`, one row per ID of capacity. */
  positions: GraphDataView<'float32x2'>;
  /** Calibrated float32 band values, one row per ID of capacity. */
  values: GraphDataView<'float32'>;
  /** Three one-row uint32 views. `requiredCount` is exact, even when capacity is zero. */
  status: Required<Pick<GPUCompactOutput['status'], (typeof STATUS_FIELDS)[number]>>;
};

/** Source band, placement and caller-owned destinations for {@link GPURasterToPoints}. */
export type GPURasterToPointsProps = {
  /** Prefix for graph resources. Defaults to `'raster-to-points'`. */
  id?: string;
  /** Raster dimensions, initial affine, pixel registration and CRS. */
  grid: GPURasterMetadata;
  /** One scalar band. Zero validity, the native nodata sentinel and nonfinite values are excluded. */
  values: GPURasterBand;
  /** Coordinate context of the output. A relative planar frame subtracts `frame.origin`. */
  spatialContext?: GPUSpatialContext;
  /** Float32 view packed by `getGPURasterToPointsParameterValues`. */
  parameters: GraphDataView<'float32'>;
  output: GPURasterToPointsOutput;
};

/**
 * Emits the center of each valid raster cell in row-major order, with its calibrated value and
 * original cell row. Area pixels are placed at half-integer indices and point pixels at integer
 * indices. The affine can rotate, shear or reflect the grid. XY is native to the grid CRS and
 * stored relative to `localOrigin`. The affine already places the supplied grid or tile.
 *
 * Compile-time: grid dimensions, CRS and frame, band metadata and ports, parameter view and
 * output capacity. Per-frame: band data, band validity and packed affine placement. The caller
 * retains the current frame grid metadata if it updates the affine or pixel registration on replay.
 * Positions use float32 arithmetic, so very small cell steps relative to the coordinate magnitude
 * may be indistinguishable. Values use the published raster float32 calibration path.
 */
export class GPURasterToPoints implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPURasterToPointsProps>;
  /** Resolved coordinate context, with inherited grid identity for planar positions. */
  readonly spatialContext: GPUSpatialContext;
  /** Grid CRS metadata to carry with the point columns, including geographic CRS definitions. */
  readonly coordinateReferenceSystem: Readonly<GPURasterMetadata['coordinateReferenceSystem']>;
  /** Add this origin in binary64 to restore full grid-CRS XY. */
  readonly localOrigin: readonly [number, number];
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPURasterToPointsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'values',
      'spatialContext',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? RASTER_TO_POINTS_ID;
    const gridFields =
      captured.grid &&
      captureConstructionFields(captured.grid, [
        'width',
        'height',
        'affine',
        'pixelInterpretation',
        'coordinateReferenceSystem',
        'level',
        'levelZeroOrigin'
      ]);
    validateRequirement(
      id,
      Array.isArray(gridFields?.affine) && gridFields.affine.length === 6,
      'grid.affine must be six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const {spatialContext, localOrigin} = resolveRasterToPointsFrame(
      id,
      grid,
      captured.spatialContext
    );
    const cellCount = packRasterToPointsParameters(id, grid, localOrigin);

    const band =
      captured.values &&
      captureConstructionFields(captured.values, [
        'id',
        'format',
        'storage',
        'validity',
        'noDataValue',
        'scale',
        'offset'
      ]);
    validateRequirement(
      id,
      typeof band?.storage === 'object' && band.storage !== null,
      'values.storage must be a published raster buffer or texture band'
    );
    // These are all published band fields. Packed-view validation checks the format/storage pairing.
    const values = Object.freeze(snapshotRasterBand(band as GPURasterBand));
    const storage = values.storage;
    validateRequirement(
      id,
      storage.kind === 'buffer' || storage.kind === 'texture',
      'values.storage.kind must be buffer or texture'
    );
    validateRequirement(
      id,
      storage.kind === 'buffer' ? Boolean(storage.values) : Boolean(storage.view),
      'values.storage must supply a buffer values view or a texture view'
    );
    validateRasterAlgebraInput(id, 'values', values, grid, cellCount);
    if (storage.kind === 'texture') {
      validateRequirement(
        id,
        (storage.view.texture.usage & Texture.SAMPLE) !== 0,
        'values.storage.view.texture.usage must include Texture.SAMPLE'
      );
    }
    const {parameters} = captured;
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(id, 'parameters', parameters, GPU_RASTER_TO_POINTS_PARAMETER_LENGTH);

    const outputFields =
      captured.output &&
      captureConstructionFields(captured.output, ['ids', 'positions', 'values', 'status']);
    validateRequirement(
      id,
      typeof outputFields?.status === 'object' && outputFields.status !== null,
      'output.status must supply count, requiredCount and overflow uint32 views'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    validateCompactOutput(id, output);
    validateMaximumCount(
      id,
      'output.ids capacity',
      output.ids.length,
      MAXIMUM_RASTER_TO_POINTS_ROWS
    );
    validateViewLength(id, 'output.status.requiredCount', status.requiredCount, 1);
    validateSinglePackedView(output.positions, ['float32x2'], `${id} output.positions`, id);
    validateSinglePackedView(output.values, ['float32'], `${id} output.values`, id);
    validateViewLength(id, 'output.positions', output.positions, output.ids.length);
    validateViewLength(id, 'output.values', output.values, output.ids.length);

    const destinations = {
      'output.ids': output.ids,
      'output.positions': output.positions,
      'output.values': output.values,
      'output.status.count': status.count,
      'output.status.requiredCount': status.requiredCount,
      'output.status.overflow': status.overflow
    };
    validateRasterWritableBuffers(id, destinations);
    validateGraphOutputsDisjointFromInputs(id, destinations, {
      ...getNamedRasterAlgebraInputViews(values, 'values'),
      parameters
    });

    // One canonicalization, one finite-word check, one status publication and an optional scatter.
    const estimatedCommandNodeCount = SCAN_COMMAND_NODE_ALLOWANCE + (output.ids.length > 0 ? 4 : 3);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.cellCount = cellCount;
    this.localOrigin = localOrigin;
    this.spatialContext = spatialContext;
    this.coordinateReferenceSystem = grid.coordinateReferenceSystem;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.props = Object.freeze({...captured, grid, spatialContext, values, parameters, output});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getRasterToPointsCommandNodes(graph, this.id, this.props, this.cellCount);
  }
}
