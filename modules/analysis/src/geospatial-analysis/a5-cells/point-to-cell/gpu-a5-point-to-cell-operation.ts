// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {A5_MAXIMUM_RESOLUTION} from '../a5-key-layout';
import type {A5PointToCellOptions} from '../cpu-a5-point-to-cell-operation';
import {resolveA5LookupSpatialContext} from './a5-point-to-cell-parameters';
import {GPUA5PointToCell, MAXIMUM_A5_POINT_ROWS} from './gpu-a5-point-to-cell';

export type GPUA5PointToCellOperationProps = A5PointToCellOptions & {
  id?: string;
  /** Declared number of positions and output key rows. */
  rowCount: number;
  positions: string;
  mask?: string;
  output: {
    cells: string;
    validity: string;
    flags: string;
    status: {invalidCount: string; unresolvedCount: string; complete: string};
  };
};

/** Names views for a GPU-resident point lookup, including when lowered before A5 aggregation. */
export class GPUA5PointToCellOperation extends GPUContributorOperation {
  constructor(props: GPUA5PointToCellOperationProps) {
    const construction = captureConstructionFields(props, [
      'id',
      'rowCount',
      'positions',
      'mask',
      'resolution',
      'spatialContext',
      'output'
    ]);
    const {id = 'a5-point-to-cell', rowCount, positions, mask, resolution} = construction;
    validateRequirement(
      id,
      typeof construction.output === 'object' && construction.output !== null,
      'output must name cells, validity, flags and status'
    );
    const output = captureConstructionFields(construction.output, [
      'cells',
      'validity',
      'flags',
      'status'
    ]);
    validateRequirement(
      id,
      typeof output.status === 'object' && output.status !== null,
      'output.status must name invalidCount, unresolvedCount and complete'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      ['invalidCount', 'unresolvedCount', 'complete'],
      'output.status',
      'resource-names'
    );
    validateCapacity(id, 'rowCount', rowCount, 0, MAXIMUM_A5_POINT_ROWS);
    validateCapacity(id, 'resolution', resolution, 0, A5_MAXIMUM_RESOLUTION);
    const spatialContext = resolveA5LookupSpatialContext(id, construction.spatialContext);
    const scalar = (value: string) => ({value, format: 'uint32' as const, length: 1});
    super({
      id,
      inputs: {positions, ...(mask === undefined ? {} : {mask})},
      emptyOutputPorts: ['cells', 'validity', 'flags'],
      outputs: {
        cells: {value: output.cells, format: 'uint32x2', length: rowCount},
        validity: {value: output.validity, format: 'uint32', length: rowCount},
        flags: {value: output.flags, format: 'uint32', length: rowCount},
        invalidCount: scalar(status.invalidCount),
        unresolvedCount: scalar(status.unresolvedCount),
        complete: scalar(status.complete)
      },
      createContributor: getView => {
        const positionView = getView('positions', 'float32x2');
        validateRequirement(
          id,
          positionView.length === rowCount,
          `positions must have ${rowCount} rows`
        );
        return new GPUA5PointToCell({
          id,
          resolution,
          spatialContext,
          positions: positionView,
          mask: mask === undefined ? undefined : getView('mask', 'uint32'),
          output: {
            cells: getView('cells'),
            validity: getView('validity'),
            flags: getView('flags'),
            status: {
              invalidCount: getView('invalidCount'),
              unresolvedCount: getView('unresolvedCount'),
              complete: getView('complete')
            }
          }
        });
      }
    });
  }
}
