// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotRasterGrid} from '../../../analysis-core/graph-support/raster-grid-metadata';
import {resolveGPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {validateReactionDiffusionGridUnits} from '../../reaction-diffusion/reaction-diffusion-grid';
import {
  GPUMPPIController,
  MPPI_STATUS_FIELDS,
  type GPUMPPIControllerProps
} from './gpu-mppi-controller';
import {MPPI_CONTROLLER_ID, validateMPPICounts} from './mppi-controller-parameters';

/** Graph-value form of GPUMPPIController. All vector ports resolve to one packed chunk. */
export type MPPIControllerOperationProps = Pick<
  GPUMPPIControllerProps,
  'id' | 'grid' | 'spatialContext' | 'fieldMode' | 'stepCount' | 'rolloutCount'
> & {
  field: Omit<GPUMPPIControllerProps['field'], 'storage' | 'validity'> & {
    storage: {kind: 'buffer'; values: string};
    validity?: string;
  };
  controls: string;
  parameters: string;
  output: {
    controls: string;
    weights: string;
    effectiveSupport: string;
    trajectories?: string;
    status: {complete: string; invalidCount: string; approximation: string};
  };
};

/** Runs one bounded planar MPPI update as a named-value GPUGraph operation. */
export class GPUMPPIControllerOperation extends GPUContributorOperation {
  constructor(suppliedProps: MPPIControllerOperationProps) {
    const captured = captureConstructionFields(suppliedProps, [
      'id',
      'grid',
      'spatialContext',
      'field',
      'fieldMode',
      'stepCount',
      'rolloutCount',
      'controls',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? MPPI_CONTROLLER_ID;
    const grid = snapshotRasterGrid(captured.grid);
    const spatialContext = resolveGPUSpatialContext(id, captured.spatialContext);
    validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, spatialContext);
    const field = captureConstructionFields(captured.field, [
      'id',
      'format',
      'storage',
      'scale',
      'offset',
      'noDataValue',
      'validity'
    ]);
    const storage = captureConstructionFields(field.storage, ['kind', 'values']);
    const output = captureConstructionFields(captured.output, [
      'controls',
      'weights',
      'effectiveSupport',
      'trajectories',
      'status'
    ]);
    const status = captureWritableStatusFields(
      id,
      output.status,
      MPPI_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    const {rolloutCount, stepCount, fieldMode} = captured;
    validateMPPICounts(id, stepCount, rolloutCount);
    super({
      id,
      inputs: {
        controls: captured.controls,
        parameters: captured.parameters,
        fieldValues: storage.values,
        ...(field.validity !== undefined ? {fieldValidity: field.validity} : {})
      },
      outputs: {
        updatedControls: {value: output.controls, format: 'float32x2', length: stepCount},
        weights: {value: output.weights, format: 'float32', length: rolloutCount},
        effectiveSupport: {value: output.effectiveSupport, format: 'float32', length: 1},
        complete: {value: status.complete, format: 'uint32', length: 1},
        invalidCount: {value: status.invalidCount, format: 'uint32', length: 1},
        approximation: {value: status.approximation, format: 'uint32', length: 1},
        ...(output.trajectories !== undefined
          ? {
              trajectories: {
                value: output.trajectories,
                format: 'float32x2' as const,
                length: rolloutCount * (stepCount + 1)
              }
            }
          : {})
      },
      createContributor: getView =>
        new GPUMPPIController({
          id,
          grid,
          spatialContext,
          fieldMode,
          rolloutCount,
          stepCount,
          field: {
            ...field,
            storage: {kind: storage.kind, values: getView('fieldValues', 'float32')},
            validity: field.validity !== undefined ? getView('fieldValidity', 'uint32') : undefined
          },
          controls: getView('controls', 'float32x2'),
          parameters: getView('parameters', 'uint32'),
          output: {
            controls: getView('updatedControls', 'float32x2'),
            weights: getView('weights', 'float32'),
            effectiveSupport: getView('effectiveSupport', 'float32'),
            trajectories:
              output.trajectories !== undefined ? getView('trajectories', 'float32x2') : undefined,
            status: {
              complete: getView('complete', 'uint32'),
              invalidCount: getView('invalidCount', 'uint32'),
              approximation: getView('approximation', 'uint32')
            }
          }
        })
    });
  }
}
