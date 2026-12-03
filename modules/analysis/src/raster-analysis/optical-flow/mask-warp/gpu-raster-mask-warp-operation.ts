// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput,
  validateRequirement
} from '../../../analysis-core/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {GPURasterMaskWarp, type GPURasterMaskWarpProps} from './gpu-raster-mask-warp';
import {
  RASTER_MASK_WARP_ID,
  RASTER_MASK_WARP_STATUS_FIELDS,
  resolveRasterMaskWarpGrid,
  validateRasterMaskWarpSampling,
  type RasterMaskWarpFormat
} from './raster-mask-warp-parameters';

/** Logical graph value names for the ports of {@link GPURasterMaskWarp}. */
export type RasterMaskWarpOperationProps = Pick<
  GPURasterMaskWarpProps,
  'id' | 'grid' | 'sampling'
> & {
  input: {format: RasterMaskWarpFormat; values: string; validity?: string};
  flow: {u: string; v: string};
  flowValidity?: string;
  visibility: string;
  inputComplete?: string;
  flowComplete?: string;
  output: {
    values: string;
    validity: string;
    coverage: string;
    status?: {complete?: string; unresolvedCount?: string};
  };
};

/** Inverse mask propagation as a command operation in a published GPUGraph. */
export class GPURasterMaskWarpOperation extends GPUContributorOperation {
  constructor(props: RasterMaskWarpOperationProps) {
    validateRequirement(
      RASTER_MASK_WARP_ID,
      props !== null && typeof props === 'object',
      'props must supply grid, input, flow, visibility, sampling and output'
    );
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'flow',
      'flowValidity',
      'visibility',
      'inputComplete',
      'flowComplete',
      'sampling',
      'output'
    ]);
    const id = fields.id ?? RASTER_MASK_WARP_ID;
    const {width, height, pixelCount} = resolveRasterMaskWarpGrid(id, fields.grid);
    validateRequirement(
      id,
      fields.input !== null && typeof fields.input === 'object',
      'input must supply a format and value name'
    );
    const input = captureConstructionFields(fields.input, ['format', 'values', 'validity']);
    const {format} = input;
    validateRasterMaskWarpSampling(id, format, fields.sampling);
    validateRequirement(
      id,
      fields.flow !== null && typeof fields.flow === 'object',
      'flow must supply u and v names'
    );
    const flow = captureConstructionFields(fields.flow, ['u', 'v']);
    validateRequirement(
      id,
      fields.output !== null && typeof fields.output === 'object',
      'output must supply values, validity and coverage'
    );
    const output = captureConstructionFields(fields.output, [
      'values',
      'validity',
      'coverage',
      'status'
    ]);
    const rawStatus = output.status;
    validateRequirement(
      id,
      rawStatus === undefined || (rawStatus !== null && typeof rawStatus === 'object'),
      'output.status must map complete and unresolvedCount to graph value names'
    );
    const status = rawStatus && captureWritableStatusFields(
      id,
      rawStatus,
      RASTER_MASK_WARP_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    const inputs: Record<string, string> = {
      inputValues: input.values,
      horizontalFlow: flow.u,
      verticalFlow: flow.v,
      visibility: fields.visibility
    };
    const optionalInputs = {
      inputValidity: input.validity,
      flowValidity: fields.flowValidity,
      inputComplete: fields.inputComplete,
      flowComplete: fields.flowComplete
    };
    for (const [name, value] of Object.entries(optionalInputs)) {
      if (value !== undefined) inputs[name] = value;
    }
    const outputs: Record<string, GPUContributorOperationOutput> = {
      values: {value: output.values, format, length: pixelCount},
      validity: {value: output.validity, format: 'uint32', length: pixelCount},
      coverage: {value: output.coverage, format: 'uint32', length: pixelCount}
    };
    for (const name of RASTER_MASK_WARP_STATUS_FIELDS) {
      const value = status?.[name];
      if (value !== undefined) outputs[name] = {value, format: 'uint32', length: 1};
    }
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const getOptionalInput = (name: keyof typeof optionalInputs) =>
          optionalInputs[name] === undefined ? undefined : getView(name, 'uint32');
        const metadata = {id: input.values, validity: getOptionalInput('inputValidity')};
        const band: GPURasterBufferBand<RasterMaskWarpFormat> =
          format === 'uint32'
            ? {
                ...metadata,
                format: 'uint32',
                storage: {kind: 'buffer', values: getView('inputValues', 'uint32')}
              }
            : {
                ...metadata,
                format: 'float32',
                storage: {kind: 'buffer', values: getView('inputValues', 'float32')}
              };
        return new GPURasterMaskWarp({
          id,
          grid: {width, height},
          sampling: fields.sampling,
          input: band,
          flow: {u: getView('horizontalFlow', 'float32'), v: getView('verticalFlow', 'float32')},
          visibility: getView('visibility', 'uint32'),
          flowValidity: getOptionalInput('flowValidity'),
          inputComplete: getOptionalInput('inputComplete'),
          flowComplete: getOptionalInput('flowComplete'),
          output: {
            values: getView('values', format),
            validity: getView('validity', 'uint32'),
            coverage: getView('coverage', 'uint32'),
            status: {
              complete: status?.complete === undefined ? undefined : getView('complete', 'uint32'),
              unresolvedCount:
                status?.unresolvedCount === undefined
                  ? undefined
                  : getView('unresolvedCount', 'uint32')
            }
          }
        });
      }
    });
  }
}
