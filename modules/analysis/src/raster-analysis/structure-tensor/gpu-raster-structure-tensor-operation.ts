// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {snapshotRasterGrid} from '../raster-band-utils';
import {
  GPURasterStructureTensor,
  type GPURasterStructureTensorProps
} from './gpu-raster-structure-tensor';
import {getStructureTensorCellCount} from './structure-tensor-parameters';

/** Logical packed vector names for the single-band structure tensor. */
export type RasterStructureTensorOperationProps = Omit<
  GPURasterStructureTensorProps,
  'input' | 'parameters' | 'output'
> & {
  input: Pick<GPURasterBufferBand, 'id' | 'format' | 'noDataValue' | 'scale' | 'offset'> & {
    values: string;
    validity?: string;
  };
  parameters: string;
  output: {
    tensor: string;
    eigenvalues: string;
    coherence: string;
    orientation: string;
    harrisResponse: string;
    validity: string;
    corners?: {
      ids: string;
      capacity: number;
      status: {count: string; requiredCount: string; overflow: string};
    };
  };
};

/** GPUGraph operation for packed buffer bands. Use the direct contributor for texture bands. */
export class GPURasterStructureTensorOperation extends GPUContributorOperation {
  constructor(inputProps: RasterStructureTensorOperationProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'input',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'gradientOperator',
      'integrationSigma',
      'boundaryMode',
      'cornerSuppressionRadius',
      'cornerResponse',
      'parameters',
      'output'
    ]);
    const id = props.id ?? 'GPURasterStructureTensor';
    const grid = snapshotRasterGrid(props.grid);
    const spatialContext =
      props.spatialContext && snapshotConstructionSpatialContext(props.spatialContext);
    const input = captureConstructionFields(props.input, [
      'id',
      'format',
      'values',
      'validity',
      'noDataValue',
      'scale',
      'offset'
    ]);
    const output = captureConstructionFields(props.output, [
      'tensor',
      'eigenvalues',
      'coherence',
      'orientation',
      'harrisResponse',
      'validity',
      'corners'
    ]);
    const corners =
      output.corners && captureConstructionFields(output.corners, ['ids', 'capacity', 'status']);
    if (corners) {
      validateRequirement(
        id,
        corners.status !== null && typeof corners.status === 'object',
        'output.corners.status must contain count, requiredCount and overflow graph value names'
      );
    }
    const status =
      corners &&
      captureWritableStatusFields(
        id,
        corners.status,
        ['count', 'requiredCount', 'overflow'],
        'output.corners.status',
        'resource-names'
      );
    validateRequirement(
      id,
      ['float32', 'sint32', 'uint32'].includes(input.format),
      'input.format must be float32, sint32 or uint32'
    );
    const length = getStructureTensorCellCount(id, grid);
    if (corners) validateCapacity(id, 'output.corners.capacity', corners.capacity, 0, length);
    super({
      id,
      inputs: {
        values: input.values,
        parameters: props.parameters,
        ...(input.validity === undefined ? {} : {inputValidity: input.validity})
      },
      outputs: {
        tensor: {value: output.tensor, format: 'float32x3', length},
        eigenvalues: {value: output.eigenvalues, format: 'float32x2', length},
        coherence: {value: output.coherence, format: 'float32', length},
        orientation: {value: output.orientation, format: 'float32', length},
        harrisResponse: {value: output.harrisResponse, format: 'float32', length},
        validity: {value: output.validity, format: 'uint32', length},
        ...(corners && status
          ? {
              cornerIds: {value: corners.ids, format: 'uint32' as const, length: corners.capacity},
              count: {value: status.count, format: 'uint32' as const, length: 1},
              requiredCount: {value: status.requiredCount, format: 'uint32' as const, length: 1},
              overflow: {value: status.overflow, format: 'uint32' as const, length: 1}
            }
          : {})
      },
      emptyOutputPorts: ['cornerIds'],
      createContributor: getView => {
        const bandMetadata = {
          id: input.id,
          validity: input.validity === undefined ? undefined : getView('inputValidity', 'uint32'),
          noDataValue: input.noDataValue,
          scale: input.scale,
          offset: input.offset
        };
        // Keep the scalar format and its packed view correlated in the published band union.
        const getBand = <Format extends GPURasterBufferBand['format']>(format: Format) => ({
          ...bandMetadata,
          format,
          storage: {kind: 'buffer' as const, values: getView('values', format)}
        });
        const band =
          input.format === 'float32'
            ? getBand('float32')
            : input.format === 'sint32'
              ? getBand('sint32')
              : getBand('uint32');
        return new GPURasterStructureTensor({
          ...props,
          id,
          grid,
          spatialContext,
          input: band,
          parameters: getView('parameters', 'float32'),
          output: {
            tensor: getView<'float32x3'>('tensor'),
            eigenvalues: getView<'float32x2'>('eigenvalues'),
            coherence: getView<'float32'>('coherence'),
            orientation: getView<'float32'>('orientation'),
            harrisResponse: getView<'float32'>('harrisResponse'),
            validity: getView<'uint32'>('validity'),
            corners: corners
              ? {
                  ids: getView('cornerIds', 'uint32'),
                  status: {
                    count: getView('count', 'uint32'),
                    requiredCount: getView('requiredCount', 'uint32'),
                    overflow: getView('overflow', 'uint32')
                  }
                }
              : undefined
          }
        });
      }
    });
  }
}
