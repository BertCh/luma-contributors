// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RasterGridAffine} from '../../analysis-core/contracts/raster-grid';
import {
  snapshotConstructionSpatialContext,
  captureConstructionFields
} from '../../analysis-core/kernels/construction-snapshot';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUSignedDistanceField,
  type GPUSignedDistanceFieldProps
} from './gpu-signed-distance-field';
import {
  captureSignedDistanceFieldStatus,
  resolveSignedDistanceFieldRasterContext
} from './signed-distance-field-parameters';

export type SignedDistanceFieldOperationProps = Omit<
  GPUSignedDistanceFieldProps,
  'parameters' | 'positions' | 'ringOffsets' | 'output'
> & {
  parameters: string;
  positions: string;
  ringOffsets: string;
  output: {
    distances: string;
    validity: string;
    status: {complete: string};
  };
};

/** Signed distance field with graph value names in place of GPU views. */
export class GPUSignedDistanceFieldOperation extends GPUContributorOperation {
  constructor(props: SignedDistanceFieldOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'cellSizeMode',
      'localOrigin',
      'spatialContext',
      'parameters',
      'positions',
      'ringOffsets',
      'output'
    ]);
    const id = captured.id ?? 'signed-distance-field';
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    const grid: RasterGridAffine = {
      ...gridFields,
      affine: Object.freeze([...gridFields.affine]) as RasterGridAffine['affine']
    };
    const localOrigin = captured.localOrigin && Object.freeze([...captured.localOrigin] as const);
    const spatialContext =
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext);
    const {cellCount} = resolveSignedDistanceFieldRasterContext(id, grid, {
      cellSizeMode: captured.cellSizeMode,
      localOrigin
    });
    const output = captureConstructionFields(captured.output, ['distances', 'validity', 'status']);
    const status = captureSignedDistanceFieldStatus(id, output.status);
    super({
      id,
      inputs: {
        parameters: captured.parameters,
        positions: captured.positions,
        ringOffsets: captured.ringOffsets
      },
      outputs: {
        distances: {value: output.distances, format: 'float32', length: cellCount},
        validity: {value: output.validity, format: 'uint32', length: cellCount},
        complete: {value: status.complete, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPUSignedDistanceField({
          id,
          grid,
          cellSizeMode: captured.cellSizeMode,
          localOrigin,
          spatialContext,
          parameters: getView('parameters', 'float32'),
          positions: getView('positions', 'float32x2'),
          ringOffsets: getView('ringOffsets', 'uint32'),
          output: {
            distances: getView<'float32'>('distances'),
            validity: getView<'uint32'>('validity'),
            status: {complete: getView<'uint32'>('complete')}
          }
        })
    });
  }
}
