// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBlockCodecEncodeWGSL, RASTER_BLOCK_CODEC_DECODE_WGSL} from './block-codec-kernels';
import {
  getRasterBlockCodecId,
  GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH,
  type GPURasterBlockCodecGrid,
  RASTER_BLOCK_CODEC_ID,
  resolveRasterBlockCodecLayout
} from './block-codec-parameters';

/** Caller-owned encoded blocks and diagnostics. */
export type GPURasterBlockCodecEncodeOutput = {
  /** Four uint32 words per 4×4 block, in block-row-major order. */
  compressed: GraphDataView<'uint32'>;
  /** One float32 per block. Maximum absolute error among valid cells, rounded up, or zero if none. */
  maximumError: GraphDataView<'float32'>;
  /** If supplied, approximation is a one-row uint32 written to 1 on every encoding. */
  status?: GPUApproximationStatusPort;
};

/** Caller-owned decoded float band. Both views follow the supplied grid's row order. */
export type GPURasterBlockCodecDecodeOutput = {
  /** One value per cell. Nodata is a quiet NaN. */
  values: GraphDataView<'float32'>;
  /** One uint32 per cell. Nodata is zero and a decoded finite value is one. */
  validity: GraphDataView<'uint32'>;
};

export type GPURasterBlockCodecOutput =
  | GPURasterBlockCodecEncodeOutput
  | GPURasterBlockCodecDecodeOutput;

type RasterBlockCodecGridProps = {
  /** Graph node ID. Defaults to 'raster-block-codec-encode' or 'raster-block-codec-decode'. */
  id?: string;
  /** Source raster dimensions. Keep the source metadata with the compressed words. */
  grid: GPURasterBlockCodecGrid;
};

/** Encode a packed float32 buffer band containing values in the units to preserve. */
export type GPURasterBlockCodecEncodeProps = RasterBlockCodecGridProps & {
  mode: 'encode';
  band: GPURasterBand<'float32'>;
  /** One uint32 from the parameter packer. Required to honor a finite band.noDataValue. */
  parameters?: GraphDataView<'uint32'>;
  output: GPURasterBlockCodecEncodeOutput;
};

/** Decode a codec-produced word stream using the original raster grid. */
export type GPURasterBlockCodecDecodeProps = RasterBlockCodecGridProps & {
  mode: 'decode';
  compressed: GraphDataView<'uint32'>;
  output: GPURasterBlockCodecDecodeOutput;
};

export type GPURasterBlockCodecProps =
  | GPURasterBlockCodecEncodeProps
  | GPURasterBlockCodecDecodeProps;

type RasterBlockCodecPlan = {
  variant: GPURasterBlockCodecProps['mode'];
  invocationCount: number;
  constants: Record<string, number>;
  inputs: Record<string, GraphDataView | undefined>;
  outputs: Record<string, GraphDataView | undefined>;
  bindings: WGSLKernelBinding[];
  declarations: string;
  body: string;
};

/**
 * Encodes or decodes one float32 raster through a 16-byte, BC4-style storage-buffer format.
 * Two binary32 words store the source extrema. Sixteen 3-bit codes and a mode/refinement
 * field follow. Full-validity blocks use eight interpolated levels. Blocks containing nodata
 * use six interpolated levels, an explicit displaced extremum and a reserved nodata code.
 * Blocks are independent. A fixed minimax search tries the extrema and two one-sided trims.
 * For an all-nodata block, both extrema and the reported error are zero.
 *
 * Nonfinite input, zero band validity and the raw sentinel in parameters mark nodata. Supply an
 * identity-calibrated band. Partial blocks are padded without changing mode or error. The
 * codec reads dimensions and keeps cell order. Retain the original grid metadata for the output.
 * All views must fit the device's individual storage-binding and allocation limits. Encode
 * and decode each take one dispatch and use no scratch. Extra view capacity is untouched.
 *
 * Per-frame: buffer contents. Compile-time: mode, grid dimensions, view formats and lengths,
 * optional view presence and the input band's metadata. No GPU texture features are required.
 */
export class GPURasterBlockCodec implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly plan: RasterBlockCodecPlan;

  constructor(props: GPURasterBlockCodecProps) {
    const {id, grid, mode} = props;
    validateRequirement(
      id ?? RASTER_BLOCK_CODEC_ID,
      mode === 'encode' || mode === 'decode',
      'mode must be encode or decode'
    );
    this.id = getRasterBlockCodecId(id, mode);
    const {width, height} = grid;
    const layout = resolveRasterBlockCodecLayout(this.id, width, height);
    const constants = {RASTER_WIDTH: width, BLOCK_COLUMNS: layout.blockColumns};
    if (mode === 'encode') {
      const {band, output, parameters} = props;
      const {storage, validity, scale, offset, noDataValue} = band;
      const {compressed, maximumError, status} = output;
      const approximation = getRasterBlockCodecApproximation(this.id, status);
      validateRequirement(this.id, band.format === 'float32', 'band.format must be float32');
      validateRequirement(this.id, storage.kind === 'buffer', 'band.storage.kind must be buffer');
      validateRequirement(
        this.id,
        scale === undefined || scale === 1,
        'band.scale must be 1 when supplied'
      );
      validateRequirement(
        this.id,
        offset === undefined || offset === 0,
        'band.offset must be 0 when supplied'
      );
      if (noDataValue !== undefined && !Number.isNaN(noDataValue)) {
        validateFiniteNumber(this.id, 'band.noDataValue', noDataValue);
        validateRequirement(
          this.id,
          parameters !== undefined,
          'parameters must supply one uint32 sentinel word for a finite band.noDataValue'
        );
      }
      if (parameters !== undefined) {
        validateCodecScalar(
          this.id,
          'parameters',
          parameters,
          GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH
        );
      }
      const {values} = storage;
      validateCodecView(this.id, 'band.storage.values', values, 'float32', layout.cellCount);
      if (validity !== undefined) {
        validateCodecView(this.id, 'band.validity', validity, 'uint32', layout.cellCount);
      }
      validateCodecView(
        this.id,
        'output.compressed',
        compressed,
        'uint32',
        layout.compressedWordCount
      );
      validateCodecView(this.id, 'output.maximumError', maximumError, 'float32', layout.blockCount);
      if (approximation !== undefined) {
        validateCodecScalar(this.id, 'output.status.approximation', approximation, 1);
      }

      this.plan = {
        variant: mode,
        invocationCount: layout.blockCount,
        constants: {...constants, RASTER_HEIGHT: height},
        inputs: {'band.storage.values': values, 'band.validity': validity, parameters},
        outputs: {
          'output.compressed': compressed,
          'output.maximumError': maximumError,
          'output.status.approximation': approximation
        },
        // Read and write float32 views as raw words to preserve all binary32 bits in storage.
        bindings: [
          {name: 'inputValues', view: values, type: 'u32', access: 'read'},
          ...(validity
            ? [{name: 'inputValidity', view: validity, type: 'u32', access: 'read'} as const]
            : []),
          ...(parameters
            ? [{name: 'parameters', view: parameters, type: 'u32', access: 'read'} as const]
            : []),
          {name: 'compressed', view: compressed, type: 'u32', access: 'read_write'},
          {name: 'maximumError', view: maximumError, type: 'u32', access: 'read_write'},
          ...(approximation
            ? [
                {
                  name: 'approximation',
                  view: approximation,
                  type: 'u32',
                  access: 'read_write'
                } as const
              ]
            : [])
        ],
        ...getRasterBlockCodecEncodeWGSL(
          Boolean(validity),
          Boolean(approximation),
          Boolean(parameters)
        )
      };
    } else {
      const {compressed, output} = props;
      validateRasterBlockCodecDecodeOutput(this.id, output);
      const {values, validity} = output;
      validateCodecView(this.id, 'compressed', compressed, 'uint32', layout.compressedWordCount);
      validateCodecView(this.id, 'output.values', values, 'float32', layout.cellCount);
      validateCodecView(this.id, 'output.validity', validity, 'uint32', layout.cellCount);
      this.plan = {
        variant: mode,
        invocationCount: layout.cellCount,
        constants,
        inputs: {compressed},
        outputs: {'output.values': values, 'output.validity': validity},
        bindings: [
          {name: 'compressed', view: compressed, type: 'u32', access: 'read'},
          {name: 'outputValues', view: values, type: 'u32', access: 'read_write'},
          {name: 'outputValidity', view: validity, type: 'u32', access: 'read_write'}
        ],
        ...RASTER_BLOCK_CODEC_DECODE_WGSL
      };
    }
    validateGraphOutputsDisjointFromInputs(this.id, this.plan.outputs, this.plan.inputs);
    validateDisjointWritableViews(this.id, this.plan.outputs, {strictAlignedBindings: true});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {inputs, outputs, ...kernel} = this.plan;
    validateGraphChunkBindingRanges(graph, this.id, {...inputs, ...outputs});
    return [
      createWGSLKernelNode(graph, {
        ...kernel,
        id: this.id,
        operation: 'GPURasterBlockCodec'
      })
    ];
  }
}

function validateCodecView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  minimumLength: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: 'GPURasterBlockCodec'}, name);
  validateCapacity(id, `${name} length`, view.length, minimumLength);
}

/** @internal */
export function getRasterBlockCodecApproximation<View>(
  id: string,
  status: {approximation?: View} | undefined
): View | undefined {
  if (status === undefined) return undefined;
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must be an approximation status map'
  );
  validateStatusFields(
    id,
    status,
    ['approximation'],
    name => `output.status.${String(name)} is unsupported; only approximation is writable`
  );
  return status.approximation;
}

/** @internal */
export function validateRasterBlockCodecDecodeOutput(id: string, output: object): void {
  validateRequirement(id, !('status' in output), 'output.status is unsupported in decode mode');
}

function validateCodecScalar(
  id: string,
  name: string,
  view: GraphDataView<'uint32'>,
  length: number
): void {
  validateSinglePackedView(view, ['uint32'], {id, contributor: 'GPURasterBlockCodec'}, name);
  validateViewLength(id, name, view, length);
}
