// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  resolveRasterOperationBand,
  snapshotRasterOperationBand,
  validateRasterOperationBand
} from '../raster-grid/raster-operation-band';
import {
  GPUScalarFieldPersistence,
  snapshotPersistenceGrid,
  validatePersistenceBandMetadata,
  validatePersistenceStatusKeys,
  type GPUScalarFieldPersistenceProps,
  type GPUScalarFieldPersistenceStatus
} from './gpu-scalar-field-persistence';
import {
  GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT,
  SCALAR_FIELD_PERSISTENCE_ID
} from './scalar-field-persistence-parameters';

/** Buffer-backed raster operation with logical GPU graph value names. */
export type GPUScalarFieldPersistenceOperationProps = Pick<
  GPUScalarFieldPersistenceProps,
  'id' | 'grid' | 'connectivity' | 'filtration'
> & {
  scalarField: Omit<GPURasterBufferBand, 'storage' | 'validity'> & {
    storage: {kind: 'buffer'; values: string};
    validity?: string;
  };
  parameters: string;
  pairCapacity: number;
  output: {
    pairs: {
      ids: string;
      deathCells: string;
      values: string;
      status: Record<keyof GPUScalarFieldPersistenceStatus, string>;
    };
    labels: string;
  };
};

/** GPU graph operation form of {@link GPUScalarFieldPersistence} for buffer raster bands. */
export class GPUScalarFieldPersistenceOperation extends GPUContributorOperation {
  constructor(inputProps: GPUScalarFieldPersistenceOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'connectivity',
      'filtration',
      'scalarField',
      'parameters',
      'pairCapacity',
      'output'
    ]);
    const id = props.id ?? SCALAR_FIELD_PERSISTENCE_ID;
    const {grid, cellCount, connectivity, filtration} = snapshotPersistenceGrid(
      id,
      props.grid,
      props.connectivity,
      props.filtration
    );
    const {pairCapacity} = props;
    validateCapacity(
      id,
      'pairCapacity',
      pairCapacity,
      0,
      GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT
    );
    validateRequirement(
      id,
      props.scalarField !== null && typeof props.scalarField === 'object',
      'scalarField must be a raster band'
    );
    const band = captureConstructionFields(props.scalarField, [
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
      band.storage !== null && typeof band.storage === 'object',
      'scalarField.storage must be a buffer'
    );
    const scalarField = snapshotRasterOperationBand(band);
    validateRequirement(
      id,
      scalarField.storage.kind === 'buffer',
      'scalarField.storage.kind must be buffer'
    );
    validateRasterOperationBand(id, scalarField, grid, 'scalarField');
    validatePersistenceBandMetadata(id, scalarField);
    validateRequirement(
      id,
      props.output !== null && typeof props.output === 'object',
      'output must provide pairs and labels'
    );
    const output = captureConstructionFields(props.output, ['pairs', 'labels']);
    validateRequirement(
      id,
      output.pairs !== null && typeof output.pairs === 'object',
      'output.pairs must provide ids, deathCells, values and status'
    );
    const pairs = captureConstructionFields(output.pairs, [
      'ids',
      'deathCells',
      'values',
      'status'
    ]);
    validatePersistenceStatusKeys(id, pairs.status);
    const status = captureConstructionFields(pairs.status, [
      'count',
      'requiredCount',
      'overflow',
      'complete'
    ]);

    super({
      id,
      inputs: {
        values: scalarField.storage.values,
        ...(scalarField.validity === undefined ? {} : {validity: scalarField.validity}),
        parameters: props.parameters
      },
      outputs: {
        labels: {value: output.labels, format: 'uint32', length: cellCount},
        birthCells: {value: pairs.ids, format: 'uint32', length: pairCapacity},
        deathCells: {value: pairs.deathCells, format: 'uint32', length: pairCapacity},
        pairValues: {value: pairs.values, format: 'float32x2', length: pairCapacity},
        count: {value: status.count, format: 'uint32', length: 1},
        requiredCount: {value: status.requiredCount, format: 'uint32', length: 1},
        overflow: {value: status.overflow, format: 'uint32', length: 1},
        complete: {value: status.complete, format: 'uint32', length: 1}
      },
      emptyOutputPorts: ['birthCells', 'deathCells', 'pairValues'],
      createContributor: getView =>
        new GPUScalarFieldPersistence({
          id,
          grid,
          connectivity,
          filtration,
          scalarField: resolveRasterOperationBand(scalarField, getView),
          parameters: getView('parameters', 'float32'),
          output: {
            labels: getView('labels'),
            pairs: {
              ids: getView('birthCells'),
              deathCells: getView('deathCells'),
              values: getView('pairValues'),
              status: {
                count: getView('count'),
                requiredCount: getView('requiredCount'),
                overflow: getView('overflow'),
                complete: getView('complete')
              }
            }
          }
        })
    });
  }
}
