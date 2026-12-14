// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {lonLatToCell, type Degrees} from 'a5-js';
import {
  getGPUDatumKey,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {A5_MAXIMUM_RESOLUTION} from './a5-key-layout';

const OPERATION = 'a5-point-to-cell';
/** Bound per-execution key memory and binary64 reference lookup work on the host. */
const MAXIMUM_POINT_ROWS = 1_048_576;

export type A5PointToCellOptions = {
  /** Resolution of the A5 0.8 key, from 0 through 29. */
  resolution: number;
  /** WGS84 longitude and geodetic latitude in degrees. Omit the datum to use WGS84. */
  spatialContext?: GPUSpatialContext;
};

export type CPUA5PointToCellOutput = {
  /** One uint64 A5 0.8 key per row, in little-endian (low, high) words. */
  cells: Uint32Array;
  /** One for an indexed point, zero for a masked or invalid row (whose key is zero). */
  validity: Uint32Array;
};

/**
 * Indexes packed lon/lat rows with the same A5 0.8 binary64 lookup as the decoder's reference.
 * Finite coordinates must lie in [-180,180] × [-90,90]. The reference handles face/edge choices.
 * Float64 inputs retain their host precision; use Float32Array for parity with graph inputs.
 */
export function computeA5PointToCellOnCPU(
  positions: Float32Array | Float64Array,
  options: A5PointToCellOptions & {mask?: Uint32Array}
): CPUA5PointToCellOutput {
  validateA5PointOptions(OPERATION, options, positions.length / 2);
  return indexA5Rows(OPERATION, positions, positions.length / 2, options.resolution, options.mask);
}

export type CPUA5PointToCellOperationProps = A5PointToCellOptions & {
  id?: string;
  /** Declared number of input positions and output keys. */
  rowCount: number;
  /** Graph value with packed float32x2 longitude/latitude. */
  positions: string;
  /** Optional graph value with uint32 selection flags. Nonzero selects a point. */
  mask?: string;
  /** Names for the caller-sized output graph values. */
  output: {cells: string; validity: string};
};

/**
 * Exact A5 0.8 reference indexing as a CPU stage of a mixed graph. The executor materializes
 * GPU-resident input for this stage and uploads its key words for downstream GPU consumers.
 * Positions and mask contents vary per execution. Resolution, row count and ports are fixed.
 */
export class CPUA5PointToCellOperation extends CPUAnalysisOperation {
  constructor(props: CPUA5PointToCellOperationProps) {
    const construction = captureConstructionFields(props, [
      'id',
      'rowCount',
      'positions',
      'mask',
      'resolution',
      'spatialContext',
      'output'
    ]);
    const {id = OPERATION, rowCount, positions, mask, resolution} = construction;
    validateRequirement(
      id,
      typeof construction.output === 'object' && construction.output !== null,
      'output must name cells and validity'
    );
    const output = captureConstructionFields(construction.output, ['cells', 'validity']);
    const inputs = {positions, ...(mask === undefined ? {} : {mask})};
    validateA5PointOptions(id, construction, rowCount);
    validateOperationGraphNames(id, inputs, output);
    super({
      id,
      inputs,
      outputs: {
        [output.cells]: {type: 'vector', format: 'uint32x2', length: rowCount},
        [output.validity]: {type: 'vector', format: 'uint32', length: rowCount}
      },
      execute({inputs: inputRows}) {
        const result = indexA5Rows(
          id,
          getCPUOperationFloat32Rows(id, inputRows, 'positions', 'float32x2'),
          rowCount,
          resolution,
          mask === undefined ? undefined : getCPUOperationUint32Rows(id, inputRows, 'mask')
        );
        return {[output.cells]: result.cells, [output.validity]: result.validity};
      }
    });
  }
}

function validateA5PointOptions(id: string, options: A5PointToCellOptions, rowCount: number): void {
  const {datum} = resolveGPUSpatialContext(
    id,
    options.spatialContext ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
    GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
  );
  validateRequirement(
    id,
    datum === undefined || getGPUDatumKey(datum) === 'EPSG:4326',
    'spatialContext.datum must identify WGS84 (EPSG:4326) when supplied'
  );
  validateCapacity(id, 'resolution', options.resolution, 0, A5_MAXIMUM_RESOLUTION);
  validateCapacity(id, 'rowCount', rowCount, 0, MAXIMUM_POINT_ROWS);
}

function indexA5Rows(
  id: string,
  positions: Float32Array | Float64Array,
  rowCount: number,
  resolution: number,
  mask: Uint32Array | undefined
): CPUA5PointToCellOutput {
  validateRequirement(
    id,
    positions.length === rowCount * 2,
    `positions must have ${rowCount} pairs`
  );
  validateRequirement(id, !mask || mask.length === rowCount, `mask must have ${rowCount} rows`);
  const cells = new Uint32Array(rowCount * 2);
  const validity = new Uint32Array(rowCount);
  for (let row = 0; row < rowCount; row++) {
    const longitude = positions[2 * row];
    const latitude = positions[2 * row + 1];
    // The comparisons also reject NaN and infinities.
    if (mask?.[row] === 0 || !(Math.abs(longitude) <= 180 && Math.abs(latitude) <= 90)) continue;
    // A5 0.8 exposes the tuple brand through the lookup signature.
    const coordinates = [longitude as Degrees, latitude as Degrees] as Parameters<
      typeof lonLatToCell
    >[0];
    const cell = lonLatToCell(coordinates, resolution);
    cells[2 * row] = Number(cell & 0xffffffffn);
    cells[2 * row + 1] = Number(cell >> 32n);
    validity[row] = 1;
  }
  return {cells, validity};
}
