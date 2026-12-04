// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUPointCloudSurfaces,
  type GPUPointCloudSurfacesProps,
  validatePointCloudGrid
} from '../operations/gpu-pointcloud-surfaces';

/** Named GPUGraph values for classified point-cloud surface rasters. */
export type PointCloudSurfacesOperationProps = Pick<
  GPUPointCloudSurfacesProps,
  'id' | 'grid' | 'groundClass'
> & {
  /** One packed float32x3 row per point in the same local frame as the grid. */
  positions: string;
  /** One packed uint32 classification per position. */
  classifications: string;
  /** Optional single uint32 ground class, packed by getGPUPointCloudSurfacesParameterValues. */
  parameters?: string;
  /** Optional four float32 grid words, packed by getGPUPointCloudGridParameterValues. */
  gridParameters?: string;
  output: {
    terrain: string;
    surface: string;
    canopy: string;
    /** uint32 flags: mask 1 for any finite point, mask 2 for ground and mask 4 for canopy overflow. */
    coverage: string;
    /** Optional uint32 raster validity destinations, available with a fixed grid. */
    validity?: {terrain: string; surface: string; canopy: string};
  };
};

/**
 * Cell-min terrain, cell-max surface and their canopy difference as named packed vectors.
 * Each output has grid.width * grid.height rows in the grid's row order. Use coverage or
 * validity to distinguish missing cells from valid zero elevations and heights.
 * Compile-time: graph value names, grid, output selection and fallback groundClass.
 * Per-frame: the point columns and any runtime parameter vectors.
 */
export class GPUPointCloudSurfacesOperation extends GPUContributorOperation {
  constructor(inputProps: PointCloudSurfacesOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'groundClass',
      'positions',
      'classifications',
      'parameters',
      'gridParameters',
      'output'
    ]);
    const identifier = props.id ?? 'gpu-pointcloud-surfaces';
    validateRequirement(
      identifier,
      props.grid !== null && typeof props.grid === 'object',
      'grid must be given'
    );
    validateRequirement(
      identifier,
      props.output !== null && typeof props.output === 'object',
      'output must be given'
    );

    const gridFields = captureConstructionFields(props.grid, [
      'origin',
      'cellSize',
      'width',
      'height',
      'rowDirection',
      'cellMembership'
    ]);
    const {origin} = gridFields;
    validateRequirement(
      identifier,
      origin?.length === 2,
      'grid.origin must hold exactly two finite float32 coordinates'
    );
    const grid = Object.freeze({
      ...gridFields,
      origin: Object.freeze([origin[0], origin[1]] as const)
    });
    validatePointCloudGrid(grid, identifier);
    validateCapacity(identifier, 'groundClass', props.groundClass ?? 2, 0);

    const output = captureConstructionFields(props.output, [
      'terrain',
      'surface',
      'canopy',
      'coverage',
      'validity'
    ]);
    const validity = output.validity;
    if (validity !== undefined) {
      validateRequirement(
        identifier,
        validity !== null && typeof validity === 'object',
        'output.validity must name three outputs'
      );
      validateRequirement(
        identifier,
        props.gridParameters === undefined,
        'output.validity requires a fixed grid without gridParameters'
      );
    }
    const validityNames =
      validity && captureConstructionFields(validity, ['terrain', 'surface', 'canopy']);
    const length = grid.width * grid.height;

    super({
      id: identifier,
      inputs: {
        positions: props.positions,
        classifications: props.classifications,
        ...(props.parameters === undefined ? {} : {parameters: props.parameters}),
        ...(props.gridParameters === undefined ? {} : {gridParameters: props.gridParameters})
      },
      outputs: {
        terrain: {value: output.terrain, format: 'float32', length},
        surface: {value: output.surface, format: 'float32', length},
        canopy: {value: output.canopy, format: 'float32', length},
        coverage: {value: output.coverage, format: 'uint32', length},
        ...(validityNames
          ? {
              terrainValidity: {value: validityNames.terrain, format: 'uint32', length},
              surfaceValidity: {value: validityNames.surface, format: 'uint32', length},
              canopyValidity: {value: validityNames.canopy, format: 'uint32', length}
            }
          : {})
      },
      createContributor: getView =>
        new GPUPointCloudSurfaces({
          id: identifier,
          grid,
          groundClass: props.groundClass,
          positions: getView('positions', 'float32x3'),
          classifications: getView('classifications', 'uint32'),
          parameters: props.parameters === undefined ? undefined : getView('parameters', 'uint32'),
          gridParameters:
            props.gridParameters === undefined ? undefined : getView('gridParameters', 'float32'),
          output: {
            terrain: getView<'float32'>('terrain'),
            surface: getView<'float32'>('surface'),
            canopy: getView<'float32'>('canopy'),
            coverage: getView<'uint32'>('coverage')
          },
          elevationRaster: validityNames
            ? {
                coverageValidity: {
                  output: {
                    terrainValidity: getView('terrainValidity', 'uint32'),
                    surfaceValidity: getView('surfaceValidity', 'uint32'),
                    canopyValidity: getView('canopyValidity', 'uint32')
                  }
                }
              }
            : undefined
        })
    });
  }
}
