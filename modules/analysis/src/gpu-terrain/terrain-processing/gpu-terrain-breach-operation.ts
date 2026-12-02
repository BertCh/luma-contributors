// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {GPUTerrainBreach, type GPUTerrainBreachProps} from './gpu-terrain-breach';

/** Graph-value names with the pit count made explicit; path rows remain pit-major scalar uint32. */
export type TerrainBreachOperationProps = Omit<
  GPUTerrainBreachProps,
  'elevation' | 'validity' | 'pitCells' | 'burnDepth' | 'output'
> & {
  elevation: string;
  validity?: string;
  pitCells: string;
  pitCount: number;
  burnDepth?: string;
  output: {
    elevation: string;
    cutDepth: string;
    modificationMask: string;
    pathCells: string;
    pathLengths: string;
    pitStatus: string;
    unresolvedCount: string;
  };
};

/** Captures the settings and graph ports shared by both breach operation forms. @internal */
export function getTerrainBreachOperationPorts(inputProps: TerrainBreachOperationProps) {
  const captured = captureConstructionFields(inputProps, [
    'id',
    'grid',
    'elevation',
    'pitCells',
    'pitCount',
    'validity',
    'burnDepth',
    'maximumSteps',
    'maximumCutDepth',
    'elevationDecrement',
    'output'
  ]);
  const props = Object.freeze({
    ...captured,
    grid: snapshotRasterGrid(captured.grid),
    output: captureConstructionFields(captured.output, [
      'elevation',
      'cutDepth',
      'modificationMask',
      'pathCells',
      'pathLengths',
      'pitStatus',
      'unresolvedCount'
    ])
  });
  const count = props.grid.width * props.grid.height;
  const inputs = {
    elevation: props.elevation,
    pitCells: props.pitCells,
    ...(props.validity !== undefined ? {validity: props.validity} : {}),
    ...(props.burnDepth !== undefined ? {burnDepth: props.burnDepth} : {})
  };
  const outputs = {
    elevationOutput: {value: props.output.elevation, format: 'float32', length: count},
    cutDepth: {value: props.output.cutDepth, format: 'float32', length: count},
    modificationMask: {value: props.output.modificationMask, format: 'uint32', length: count},
    pathCells: {
      value: props.output.pathCells,
      format: 'uint32',
      length: props.pitCount * (props.maximumSteps + 1)
    },
    pathLengths: {value: props.output.pathLengths, format: 'uint32', length: props.pitCount},
    pitStatus: {value: props.output.pitStatus, format: 'uint32', length: props.pitCount},
    unresolvedCount: {value: props.output.unresolvedCount, format: 'uint32', length: 1}
  } satisfies Record<string, GPUContributorOperationOutput>;
  return {id: props.id ?? 'terrain-breach', inputs, outputs, props};
}

/** Vector breach operation. Grid, limits and graph port names are captured at construction. */
export class GPUTerrainBreachOperation extends GPUContributorOperation {
  constructor(inputProps: TerrainBreachOperationProps) {
    const {id, inputs, outputs, props} = getTerrainBreachOperationPorts(inputProps);
    super({
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUTerrainBreach({
          id,
          grid: props.grid,
          maximumSteps: props.maximumSteps,
          maximumCutDepth: props.maximumCutDepth,
          elevationDecrement: props.elevationDecrement,
          elevation: getView('elevation', 'float32'),
          pitCells: getView('pitCells', 'uint32'),
          validity: props.validity !== undefined ? getView('validity', 'uint32') : undefined,
          burnDepth: props.burnDepth !== undefined ? getView('burnDepth', 'float32') : undefined,
          output: {
            elevation: getView<'float32'>('elevationOutput'),
            cutDepth: getView<'float32'>('cutDepth'),
            modificationMask: getView<'uint32'>('modificationMask'),
            pathCells: getView<'uint32'>('pathCells'),
            pathLengths: getView<'uint32'>('pathLengths'),
            pitStatus: getView<'uint32'>('pitStatus'),
            unresolvedCount: getView<'uint32'>('unresolvedCount')
          }
        })
    });
  }
}
