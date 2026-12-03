// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {A5_MAXIMUM_RESOLUTION} from './a5-key-layout';
import {GPUA5CellAggregation, MAXIMUM_A5_AGGREGATION_ROWS} from './gpu-a5-cell-aggregation';

export type GPUA5CellAggregationOperationProps = {
  id?: string;
  resolution: number;
  cells: string;
  mask?: string;
  values?: string;
  cellCapacity: number;
  output: {
    cells: string;
    rowCount: string;
    sum?: string;
    minimum?: string;
    maximum?: string;
    status: {
      count: string;
      requiredCount: string;
      overflow: string;
      invalidCount: string;
      complete: string;
    };
  };
};

/** Names inputs and outputs for composing the reference lookup and GPU aggregation in one graph. */
export class GPUA5CellAggregationOperation extends GPUContributorOperation {
  constructor(props: GPUA5CellAggregationOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'resolution',
      'cells',
      'mask',
      'values',
      'cellCapacity',
      'output'
    ]);
    const {id = 'a5-cell-aggregation', resolution, cells, mask, values, cellCapacity} = captured;
    validateRequirement(
      id,
      typeof captured.output === 'object' && captured.output !== null,
      'output must name the graph destinations'
    );
    const output = captureConstructionFields(captured.output, [
      'cells',
      'rowCount',
      'sum',
      'minimum',
      'maximum',
      'status'
    ]);
    validateRequirement(
      id,
      typeof output.status === 'object' && output.status !== null,
      'output.status must name the five scalar destinations'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      ['count', 'requiredCount', 'overflow', 'invalidCount', 'complete'],
      'output.status',
      'resource-names'
    );
    validateCapacity(id, 'resolution', resolution, 0, A5_MAXIMUM_RESOLUTION);
    validateCapacity(id, 'cellCapacity', cellCapacity, 1, MAXIMUM_A5_AGGREGATION_ROWS);
    for (const name of ['sum', 'minimum', 'maximum'] as const) {
      validateRequirement(
        id,
        output[name] === undefined || values !== undefined,
        `output.${name} requires values`
      );
    }
    const optionalStatistic = (value: string) => ({
      value,
      format: 'float32' as const,
      length: cellCapacity
    });
    const scalar = (value: string) => ({value, format: 'uint32' as const, length: 1});
    super({
      id,
      inputs: {
        inputCells: cells,
        ...(mask === undefined ? {} : {mask}),
        ...(values === undefined ? {} : {values})
      },
      outputs: {
        cells: {value: output.cells, format: 'uint32x2', length: cellCapacity},
        rowCount: {value: output.rowCount, format: 'uint32', length: cellCapacity},
        ...(output.sum === undefined ? {} : {sum: optionalStatistic(output.sum)}),
        ...(output.minimum === undefined ? {} : {minimum: optionalStatistic(output.minimum)}),
        ...(output.maximum === undefined ? {} : {maximum: optionalStatistic(output.maximum)}),
        count: scalar(status.count),
        requiredCount: scalar(status.requiredCount),
        overflow: scalar(status.overflow),
        invalidCount: scalar(status.invalidCount),
        complete: scalar(status.complete)
      },
      createContributor: getView =>
        new GPUA5CellAggregation({
          id,
          resolution,
          cellCapacity,
          cells: getView('inputCells', 'uint32x2'),
          mask: mask === undefined ? undefined : getView('mask', 'uint32'),
          values: values === undefined ? undefined : getView('values', 'float32'),
          output: {
            cells: getView('cells'),
            rowCount: getView('rowCount'),
            sum: output.sum === undefined ? undefined : getView('sum', 'float32'),
            minimum: output.minimum === undefined ? undefined : getView('minimum', 'float32'),
            maximum: output.maximum === undefined ? undefined : getView('maximum', 'float32'),
            status: {
              count: getView('count'),
              requiredCount: getView('requiredCount'),
              overflow: getView('overflow'),
              invalidCount: getView('invalidCount'),
              complete: getView('complete')
            }
          }
        })
    });
  }
}
