// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata, GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {
  resolveRasterOperationBand,
  snapshotRasterOperationBand
} from '../raster-grid/raster-operation-band';
import {
  GPURasterTopographicCorrection,
  RASTER_TOPOGRAPHIC_CORRECTION_ID
} from './gpu-raster-topographic-correction';

/** Logical buffer value names for GPURasterTopographicCorrection in a published GPUGraph. */
export type RasterTopographicCorrectionOperationProps = {
  id?: string;
  grid: GPURasterMetadata;
  input: {
    id: string;
    format: GPURasterScalarFormat;
    storage: {kind: 'buffer'; values: string};
    validity?: string;
    scale?: number;
    offset?: number;
    noDataValue?: number;
  };
  terrain: {slope: string; aspect: string; validity?: string};
  sun: {azimuth: string; altitude: string};
  parameters: string;
  output: {incidenceCosine: string; values: string; validity: string; status: string};
};

/** Buffer-only command operation form of the topographic correction. */
export class GPURasterTopographicCorrectionOperation extends GPUContributorOperation {
  constructor(props: RasterTopographicCorrectionOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'terrain',
      'sun',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? RASTER_TOPOGRAPHIC_CORRECTION_ID;
    const grid = snapshotRasterGrid(fields.grid);
    const cellCount = validateRasterGrid(id, grid);
    const input = snapshotRasterOperationBand(fields.input);
    validateRequirement(id, input.storage.kind === 'buffer', 'input.storage.kind must be buffer');
    validateRequirement(
      id,
      ['float32', 'sint32', 'uint32'].includes(input.format),
      'input.format must be float32, sint32 or uint32'
    );
    const terrain = captureConstructionFields(fields.terrain, ['slope', 'aspect', 'validity']);
    const sun = captureConstructionFields(fields.sun, ['azimuth', 'altitude']);
    const output = captureConstructionFields(fields.output, [
      'incidenceCosine',
      'values',
      'validity',
      'status'
    ]);

    super({
      id,
      inputs: {
        inputValues: input.storage.values,
        ...(input.validity === undefined ? {} : {inputValidity: input.validity}),
        slope: terrain.slope,
        aspect: terrain.aspect,
        ...(terrain.validity === undefined ? {} : {terrainValidity: terrain.validity}),
        azimuth: sun.azimuth,
        altitude: sun.altitude,
        parameters: fields.parameters
      },
      outputs: {
        incidenceCosine: {value: output.incidenceCosine, format: 'float32', length: cellCount},
        values: {value: output.values, format: 'float32', length: cellCount},
        validity: {value: output.validity, format: 'uint32', length: cellCount},
        status: {value: output.status, format: 'uint32', length: cellCount}
      },
      createContributor: getView =>
        new GPURasterTopographicCorrection({
          id,
          grid,
          input: resolveRasterOperationBand(input, (port, format) =>
            getView(port === 'values' ? 'inputValues' : 'inputValidity', format)
          ),
          terrain: {
            slope: getView('slope', 'float32'),
            aspect: getView('aspect', 'float32'),
            validity:
              terrain.validity === undefined ? undefined : getView('terrainValidity', 'uint32')
          },
          sun: {
            azimuth: getView('azimuth', 'float32'),
            altitude: getView('altitude', 'float32')
          },
          parameters: getView('parameters', 'float32'),
          output: {
            incidenceCosine: getView<'float32'>('incidenceCosine'),
            values: getView<'float32'>('values'),
            validity: getView<'uint32'>('validity'),
            status: getView<'uint32'>('status')
          }
        })
    });
  }
}
