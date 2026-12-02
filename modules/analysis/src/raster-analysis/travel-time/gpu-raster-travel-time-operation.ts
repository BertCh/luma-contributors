// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {GPUContributorOperation} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {
  resolveRasterOperationBand,
  snapshotRasterOperationBand
} from '../raster-grid/raster-operation-band';
import {
  GPURasterTravelTime,
  validateTravelTimeStatusFields,
  type GPURasterTravelTimeProps
} from './gpu-raster-travel-time';
import {RASTER_TRAVEL_TIME_ID} from './travel-time-parameters';

/** Logical graph values for the buffer-backed travel-time operation. */
export type RasterTravelTimeOperationProps = Pick<
  GPURasterTravelTimeProps,
  'id' | 'grid' | 'mediumKind' | 'cellSizeMode' | 'maximumIterations'
> & {
  medium: Pick<GPURasterBand, 'id' | 'format' | 'scale' | 'offset' | 'noDataValue'> & {
    storage: {kind: 'buffer'; values: string};
    validity?: string;
  };
  seedMask: string;
  parameters: string;
  output: {
    travelTimes: string;
    validity: string;
    status: {converged: string; iterationLimitReached: string; iterationCount?: string};
  };
};

/** Isotropic raster travel time as a buffer-backed GPUGraph operation. */
export class GPURasterTravelTimeOperation extends GPUContributorOperation {
  constructor(props: RasterTravelTimeOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'mediumKind',
      'cellSizeMode',
      'maximumIterations',
      'medium',
      'seedMask',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? RASTER_TRAVEL_TIME_ID;
    const grid = snapshotRasterGrid(captured.grid);
    const length = validateRasterGrid(id, grid);
    const medium = snapshotRasterOperationBand(captured.medium);
    const output = captureConstructionFields(captured.output, [
      'travelTimes',
      'validity',
      'status'
    ]);
    validateTravelTimeStatusFields(id, output.status);
    const status = captureConstructionFields(output.status, [
      'converged',
      'iterationLimitReached',
      'iterationCount'
    ]);
    super({
      id,
      inputs: {
        values: medium.storage.values,
        ...(medium.validity === undefined ? {} : {validity: medium.validity}),
        seedMask: captured.seedMask,
        parameters: captured.parameters
      },
      outputs: {
        travelTimes: {value: output.travelTimes, format: 'float32', length},
        outputValidity: {value: output.validity, format: 'uint32', length},
        converged: {value: status.converged, format: 'uint32', length: 1},
        iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1},
        ...(status.iterationCount === undefined
          ? {}
          : {iterationCount: {value: status.iterationCount, format: 'uint32' as const, length: 1}})
      },
      createContributor: getView =>
        new GPURasterTravelTime({
          id,
          grid,
          cellSizeMode: captured.cellSizeMode,
          maximumIterations: captured.maximumIterations,
          mediumKind: captured.mediumKind,
          medium: resolveRasterOperationBand(medium, getView),
          seedMask: getView('seedMask', 'uint32'),
          parameters: getView('parameters', 'float32'),
          output: {
            travelTimes: getView<'float32'>('travelTimes'),
            validity: getView<'uint32'>('outputValidity'),
            status: {
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              iterationCount:
                status.iterationCount === undefined
                  ? undefined
                  : getView('iterationCount', 'uint32')
            }
          }
        })
    });
  }
}
