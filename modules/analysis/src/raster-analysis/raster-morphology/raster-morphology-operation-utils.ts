// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';
import {
  snapshotRasterOperationBand,
  type RasterOperationBand
} from '../raster-grid/raster-operation-band';
import type {RasterFillHolesOperationProps} from './gpu-raster-fill-holes-operation';
import type {RasterReconstructionOperationProps} from './gpu-raster-reconstruction-operation';

type RasterMorphologyOperationProps =
  | RasterReconstructionOperationProps
  | RasterFillHolesOperationProps;
type RasterMorphologyOperation = 'reconstruction' | 'fill-holes';

const STATUS_FIELDS = ['converged', 'iterationLimitReached', 'iterationCount'] as const;

/** Captures documented operation fields, including inherited getters. @internal */
export function captureRasterMorphologyOperationProps(
  props: RasterReconstructionOperationProps,
  operation: 'reconstruction'
): Readonly<RasterReconstructionOperationProps>;
export function captureRasterMorphologyOperationProps(
  props: RasterFillHolesOperationProps,
  operation?: 'fill-holes'
): Readonly<RasterFillHolesOperationProps>;
export function captureRasterMorphologyOperationProps(
  props: RasterMorphologyOperationProps,
  operation: RasterMorphologyOperation = 'fill-holes'
) {
  if (isReconstructionOperation(props, operation)) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'marker',
      'mask',
      'method',
      'connectivity',
      'maximumIterations',
      'output'
    ]);
    validateRequirement(
      captured.id ?? 'raster-reconstruction',
      captured.method === undefined ||
        captured.method === 'dilation' ||
        captured.method === 'erosion',
      'method must be dilation or erosion'
    );
    const output = captureConstructionFields(captured.output, ['values', 'validity', 'status']);
    return Object.freeze({
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      ...(captured.marker !== undefined ? {marker: captureOperationBand(captured.marker)} : {}),
      ...(captured.mask !== undefined ? {mask: captureOperationBand(captured.mask)} : {}),
      output: Object.freeze({
        ...output,
        status: captureConstructionFields(output.status, STATUS_FIELDS)
      })
    });
  }
  const captured = captureConstructionFields(props, [
    'id',
    'grid',
    'input',
    'connectivity',
    'maximumIterations',
    'output'
  ]);
  const output = captureConstructionFields(captured.output, ['values', 'status']);
  return Object.freeze({
    ...captured,
    grid: snapshotRasterGrid(captured.grid),
    output: Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, STATUS_FIELDS)
    })
  });
}

/** The overloads pair the operation name with its props without reading either branch's fields. */
function isReconstructionOperation(
  props: RasterMorphologyOperationProps,
  operation: RasterMorphologyOperation
): props is RasterReconstructionOperationProps {
  return operation === 'reconstruction';
}

function captureOperationBand(input: string | RasterOperationBand): string | RasterOperationBand {
  return typeof input === 'string' ? input : snapshotRasterOperationBand(input);
}
/** Validates scalar morphology options at construction and at the pure-function boundary. @internal */
export function validateRasterMorphologyOptions(
  id: string,
  options: {grid: GPURasterMetadata; connectivity?: 4 | 8; maximumIterations?: number}
): void {
  validateCapacity(id, 'grid.width', options.grid.width);
  validateCapacity(id, 'grid.height', options.grid.height);
  validateCapacity(id, 'grid cells', options.grid.width * options.grid.height);
  validateRequirement(
    id,
    options.grid.affine.length === 6 && options.grid.affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  validateRequirement(
    id,
    options.connectivity === undefined || options.connectivity === 4 || options.connectivity === 8,
    'connectivity must be 4 or 8'
  );
  // The command-node budget is GPU-only. The round count still uses a uint32 output word.
  if (options.maximumIterations !== undefined)
    validateCapacity(id, 'maximumIterations', options.maximumIterations);
}

/** Visits the selected immediate neighbors in raster order, excluding the cell itself. @internal */
export function visitRasterMorphologyNeighbors(
  cell: number,
  width: number,
  height: number,
  connectivity: 4 | 8,
  visit: (neighbor: number) => void
): void {
  const row = Math.floor(cell / width);
  const column = cell % width;
  for (let rowOffset = -1; rowOffset <= 1; rowOffset++) {
    for (let columnOffset = -1; columnOffset <= 1; columnOffset++) {
      if (
        (rowOffset === 0 && columnOffset === 0) ||
        (connectivity === 4 && Math.abs(rowOffset) + Math.abs(columnOffset) > 1)
      )
        continue;
      const neighborRow = row + rowOffset;
      const neighborColumn = column + columnOffset;
      if (neighborRow >= 0 && neighborRow < height && neighborColumn >= 0 && neighborColumn < width)
        visit(neighborRow * width + neighborColumn);
    }
  }
}
