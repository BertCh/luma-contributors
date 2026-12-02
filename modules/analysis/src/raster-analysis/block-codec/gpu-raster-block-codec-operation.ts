// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  type GPUContributorOperationProps
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  getRasterBlockCodecId,
  RASTER_BLOCK_CODEC_ID,
  resolveRasterBlockCodecLayout
} from './block-codec-parameters';
import {
  getRasterBlockCodecApproximation,
  GPURasterBlockCodec,
  type GPURasterBlockCodecDecodeProps,
  type GPURasterBlockCodecEncodeProps,
  validateRasterBlockCodecDecodeOutput
} from './gpu-raster-block-codec';

/** Encode ports expressed as logical graph value names. */
export type GPURasterBlockCodecEncodeOperationProps = Omit<
  GPURasterBlockCodecEncodeProps,
  'band' | 'parameters' | 'output'
> & {
  band: Omit<GPURasterBufferBand<'float32'>, 'storage' | 'validity'> & {
    storage: {kind: 'buffer'; values: string};
    validity?: string;
  };
  parameters?: string;
  output: {
    compressed: string;
    maximumError: string;
    status?: {approximation?: string};
  };
};

/** Decode ports expressed as logical graph value names. */
export type GPURasterBlockCodecDecodeOperationProps = Omit<
  GPURasterBlockCodecDecodeProps,
  'compressed' | 'output'
> & {
  compressed: string;
  output: {values: string; validity: string};
};

export type GPURasterBlockCodecOperationProps =
  | GPURasterBlockCodecEncodeOperationProps
  | GPURasterBlockCodecDecodeOperationProps;

/** Named-value form of the block codec for a luma.gl GPUGraph. */
export class GPURasterBlockCodecOperation extends GPUContributorOperation {
  constructor(props: GPURasterBlockCodecOperationProps) {
    super(getRasterBlockCodecOperationProps(props));
  }
}

function getRasterBlockCodecOperationProps(
  props: GPURasterBlockCodecOperationProps
): GPUContributorOperationProps {
  const {id: providedId, mode} = props;
  validateRequirement(
    providedId ?? RASTER_BLOCK_CODEC_ID,
    mode === 'encode' || mode === 'decode',
    'mode must be encode or decode'
  );
  const id = getRasterBlockCodecId(providedId, mode);
  const grid = captureConstructionFields(props.grid, ['width', 'height']);
  const layout = resolveRasterBlockCodecLayout(id, grid.width, grid.height);
  if (mode === 'decode') {
    const {compressed, output} = props;
    validateRasterBlockCodecDecodeOutput(id, output);
    const {values, validity} = output;
    return {
      id,
      inputs: {compressed},
      outputs: {
        values: {value: values, format: 'float32', length: layout.cellCount},
        validity: {value: validity, format: 'uint32', length: layout.cellCount}
      },
      createContributor: getView =>
        new GPURasterBlockCodec({
          id,
          mode,
          grid,
          compressed: getView('compressed', 'uint32'),
          output: {values: getView('values', 'float32'), validity: getView('validity', 'uint32')}
        })
    };
  }

  const {band: sourceBand, parameters, output} = props;
  const band = captureConstructionFields(sourceBand, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  const {kind, values} = band.storage;
  const {compressed, maximumError, status} = output;
  const approximation = getRasterBlockCodecApproximation(id, status);
  return {
    id,
    inputs: {
      values,
      ...(band.validity === undefined ? {} : {inputValidity: band.validity}),
      ...(parameters === undefined ? {} : {parameters})
    },
    outputs: {
      compressed: {value: compressed, format: 'uint32', length: layout.compressedWordCount},
      maximumError: {value: maximumError, format: 'float32', length: layout.blockCount},
      ...(approximation === undefined
        ? {}
        : {approximation: {value: approximation, format: 'uint32', length: 1}})
    },
    createContributor: getView =>
      new GPURasterBlockCodec({
        id,
        mode,
        grid,
        band: {
          id: band.id,
          format: band.format,
          scale: band.scale,
          offset: band.offset,
          noDataValue: band.noDataValue,
          storage: {kind, values: getView('values', 'float32')},
          validity: band.validity === undefined ? undefined : getView('inputValidity', 'uint32')
        },
        parameters: parameters === undefined ? undefined : getView('parameters', 'uint32'),
        output: {
          compressed: getView('compressed', 'uint32'),
          maximumError: getView('maximumError', 'float32'),
          status:
            approximation === undefined
              ? undefined
              : {approximation: getView('approximation', 'uint32')}
        }
      })
  };
}
