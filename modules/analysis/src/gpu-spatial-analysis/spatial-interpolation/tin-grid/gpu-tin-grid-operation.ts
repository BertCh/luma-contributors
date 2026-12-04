// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../../analysis-core/kernels/construction-snapshot';
import {GPUContributorOperation} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  captureTinGridInputStatus,
  captureTinGridOutput,
  captureTinGridTriangulation,
  GPUTINGrid,
  type GPUTINGridProps
} from './gpu-tin-grid';
import {
  resolveTinGrid,
  TIN_GRID_OPERATION,
  TIN_GRID_OPTIONAL_STATUS_FIELDS,
  TIN_GRID_OUTPUT_STATUS_FIELDS
} from './tin-grid-parameters';

export type TinGridOperationProps = Omit<
  GPUTINGridProps,
  'parameters' | 'positions' | 'values' | 'triangulation' | 'output'
> & {
  parameters: string;
  positions: string;
  values: string;
  triangulation: {
    triangles: string;
    groups?: never;
    status: {
      count: string;
      requiredCount: string;
      overflow: string;
    } & Partial<Record<(typeof TIN_GRID_OPTIONAL_STATUS_FIELDS)[number], string>>;
  };
  output: {
    values: string;
    validity: string;
    status: Record<(typeof TIN_GRID_OUTPUT_STATUS_FIELDS)[number], string>;
  };
};

/** Graph-value operation form of GPUTINGrid. Uses the same resident ports and statuses. */
export class GPUTINGridOperation extends GPUContributorOperation {
  constructor(props: TinGridOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'spatialContext',
      'parameters',
      'positions',
      'values',
      'triangulation',
      'output'
    ]);
    const id = captured.id ?? TIN_GRID_OPERATION;
    const {cellCount, grid} = resolveTinGrid(id, captured.grid);
    const spatialContext =
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext);
    const triangulation = captureTinGridTriangulation(id, captured.triangulation);
    const status = captureTinGridInputStatus(id, triangulation.status);
    const optionalInputs = TIN_GRID_OPTIONAL_STATUS_FIELDS.flatMap(name => {
      const value = status[name];
      const port = name === 'complete' ? 'sourceComplete' : name;
      return value === undefined ? [] : [{name, port, value}];
    });
    const output = captureTinGridOutput(id, captured.output);
    const outputStatus = output.status;
    super({
      id,
      inputs: {
        parameters: captured.parameters,
        positions: captured.positions,
        sourceValues: captured.values,
        triangles: triangulation.triangles,
        count: status.count,
        requiredCount: status.requiredCount,
        overflow: status.overflow,
        ...Object.fromEntries(optionalInputs.map(({port, value}) => [port, value]))
      },
      outputs: {
        values: {value: output.values, format: 'float32', length: cellCount},
        validity: {value: output.validity, format: 'uint32', length: cellCount},
        complete: {value: outputStatus.complete, format: 'uint32', length: 1},
        inputIncomplete: {value: outputStatus.inputIncomplete, format: 'uint32', length: 1},
        invalidCountOut: {value: outputStatus.invalidCount, format: 'uint32', length: 1},
        unresolvedCountOut: {value: outputStatus.unresolvedCount, format: 'uint32', length: 1}
      },
      createContributor: getView =>
        new GPUTINGrid({
          id,
          grid,
          spatialContext,
          parameters: getView('parameters', 'float32'),
          positions: getView('positions', 'float32x2'),
          values: getView('sourceValues', 'float32'),
          triangulation: {
            triangles: getView('triangles', 'uint32x3'),
            status: {
              count: getView('count', 'uint32'),
              requiredCount: getView('requiredCount', 'uint32'),
              overflow: getView('overflow', 'uint32'),
              ...Object.fromEntries(
                optionalInputs.map(({name, port}) => [name, getView(port, 'uint32')])
              )
            }
          },
          output: {
            values: getView<'float32'>('values'),
            validity: getView<'uint32'>('validity'),
            status: {
              complete: getView<'uint32'>('complete'),
              inputIncomplete: getView<'uint32'>('inputIncomplete'),
              invalidCount: getView<'uint32'>('invalidCountOut'),
              unresolvedCount: getView<'uint32'>('unresolvedCountOut')
            }
          }
        })
    });
  }
}
