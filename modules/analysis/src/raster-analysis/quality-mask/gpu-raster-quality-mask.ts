// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphBufferHandle,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPURaster,
  GPURasterTextureToBuffer,
  type GPURasterBand,
  type GPURasterMetadata,
  type GPURasterTextureBand
} from '@luma.gl/graph/gpu-raster';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  captureGraphCommandNodes,
  isGraphDataView,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotRasterBand, snapshotRasterGrid, validateRasterGrid} from '../raster-band-utils';
import {createRasterQualityMaskNode} from './raster-quality-mask-kernels';
import {
  GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH,
  MAXIMUM_RASTER_QUALITY_FLAG_WORD,
  MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT,
  RASTER_QUALITY_MASK_ID
} from './raster-quality-mask-parameters';

/** The inclusive bounds of the signed source's raw integer representation. */
const MINIMUM_SIGNED_FLAG_VALUE = -0x80000000;
const MAXIMUM_SIGNED_FLAG_VALUE = 0x7fffffff;
/** The published GPURasterTextureToBuffer kernel dispatches 8 × 8 tiles. */
const TEXTURE_GATHER_WORKGROUP_SIDE = 8;

type QualityFlagFormat = 'uint32' | 'sint32';

export type GPURasterQualityMaskOutput = {
  /** Caller-owned row-major keep flags. One for a valid cell that passes the bit policy. */
  outputMask: GraphDataView<'uint32'>;
  /** Caller-owned row-major source validity. One for a present, non-nodata cell. */
  validity: GraphDataView<'uint32'>;
  status?: {
    /** One when the uploaded masks overlap and make the policy unsatisfiable. */
    invalidInput?: GPUStatusScalar;
  };
};

export type GPURasterQualityMaskProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Native integer flags. Signed samples are decoded as their two's-complement bits. */
  input: GPURasterBand<QualityFlagFormat>;
  /** Two packed uint32 words from getGPURasterQualityMaskParameterValues. */
  parameters: GraphDataView<'uint32'>;
  output: GPURasterQualityMaskOutput;
};

/**
 * Decodes raw quality flags into a composable keep mask on the input grid. All required bits
 * must be set, all rejected bits must be clear, and the source sample must be valid. A zero
 * in the source validity or a match to the native nodata value invalidates the cell.
 *
 * The grid, input storage, band metadata and view layouts are compile-time. The source words,
 * source validity flags and the two masks in `parameters` can change per frame. Output rows
 * follow the input grid. Each output column writes exactly the raster prefix to its own buffer.
 * A valid rejection has mask zero and validity one. If raw parameter writes create overlapping
 * masks, every mask cell is zero and validity still describes the source. When supplied,
 * `status.invalidInput` is written on every submission.
 */
export class GPURasterQualityMask implements GPUCommandNodeProducer {
  readonly id: string;
  readonly output: Readonly<GPURasterQualityMaskOutput>;
  readonly estimatedCommandNodeCount: number;
  private readonly input: Readonly<GPURasterBand<QualityFlagFormat>>;
  private readonly cellCount: number;
  private readonly parameters: GraphDataView<'uint32'>;
  private readonly owner: GPURaster['graph'];
  private textureWordsBuffer?: GraphBufferHandle;
  private textureValidityBuffer?: GraphBufferHandle;
  private textureNodes?: readonly GPUCommandNode[];

  constructor(props: GPURasterQualityMaskProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? RASTER_QUALITY_MASK_ID;
    this.id = id;
    validateRequirement(
      id,
      captured.grid !== null && typeof captured.grid === 'object',
      'grid must provide raster metadata'
    );
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(id, Array.isArray(gridFields.affine), 'grid.affine must be six finite values');
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT);
    this.cellCount = cellCount;

    validateRequirement(
      id,
      captured.input !== null && typeof captured.input === 'object',
      'input must provide a raster band'
    );
    const band = captureConstructionFields(captured.input, [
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
      Boolean(band.storage) && typeof band.storage === 'object',
      'input.storage must be a buffer or texture descriptor'
    );
    // The field capture preserves both parts of the band; GPURaster validates that they agree.
    const input = Object.freeze(snapshotRasterBand(band as GPURasterBand));
    validateRequirement(
      id,
      input.format === 'uint32' || input.format === 'sint32',
      'input.format must be uint32 or sint32'
    );
    validateRequirement(id, (input.scale ?? 1) === 1, 'input.scale must be 1 for raw flag words');
    validateRequirement(id, (input.offset ?? 0) === 0, 'input.offset must be 0 for raw flag words');
    if (input.noDataValue !== undefined) {
      validateCapacity(
        id,
        'input.noDataValue',
        input.noDataValue,
        input.format === 'uint32' ? 0 : MINIMUM_SIGNED_FLAG_VALUE,
        input.format === 'uint32' ? MAXIMUM_RASTER_QUALITY_FLAG_WORD : MAXIMUM_SIGNED_FLAG_VALUE
      );
    }
    if (input.storage.kind === 'texture') {
      const {view} = input.storage;
      validateRequirement(
        id,
        view != null &&
          typeof view === 'object' &&
          view.texture != null &&
          typeof view.texture === 'object',
        'input.storage.view must be a graph texture view'
      );
      validateRequirement(
        id,
        (view.texture.usage & Texture.SAMPLE) !== 0,
        'input.storage.view.texture.usage must include Texture.SAMPLE'
      );
    } else if (input.storage.kind === 'buffer') {
      validateRequirement(
        id,
        isGraphDataView(input.storage.values),
        'input.storage.values must be a graph data view'
      );
    }
    const raster = new GPURaster({id: `${id} input`, metadata: grid, bands: [input]});
    this.input = input;
    this.owner = raster.graph;
    this.parameters = captured.parameters;

    validateRequirement(
      id,
      captured.output !== null && typeof captured.output === 'object',
      'output must provide caller-owned views'
    );
    const destinations = captureConstructionFields(captured.output, [
      'outputMask',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      destinations.status === undefined ||
        (destinations.status !== null && typeof destinations.status === 'object'),
      'output.status must be a record of named scalar views'
    );
    const status =
      destinations.status === undefined
        ? undefined
        : captureWritableStatusFields(id, destinations.status, ['invalidInput']);
    this.output = Object.freeze({...destinations, status});

    validateSinglePackedView(this.parameters, ['uint32'], `${id} parameters`);
    validateViewLength(id, 'parameters', this.parameters, GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH);
    for (const [name, view] of Object.entries({
      'output.outputMask': destinations.outputMask,
      'output.validity': destinations.validity
    })) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateRequirement(
        id,
        view.length >= cellCount,
        `${name} must hold at least ${cellCount} rows`
      );
    }
    const invalidInput = status?.invalidInput;
    if (invalidInput !== undefined) {
      validateSinglePackedView(invalidInput, ['uint32'], `${id} output.status.invalidInput`);
      validateViewLength(id, 'output.status.invalidInput', invalidInput, 1);
    }
    const inputs = this.getInputViews();
    const outputs = this.getOutputViews();
    for (const [name, view] of Object.entries({...inputs, ...outputs})) {
      if (!view) continue;
      validateRequirement(
        id,
        view.buffer.graph === this.owner,
        `${name} must belong to the input graph`
      );
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${name} must use Buffer.STORAGE`
      );
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.outputMask': destinations.outputMask},
      {'output.validity': destinations.validity, 'output.status.invalidInput': invalidInput}
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.validity': destinations.validity},
      {'output.status.invalidInput': invalidInput}
    );

    this.estimatedCommandNodeCount = input.storage.kind === 'texture' ? 2 : 1;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, cellCount, parameters, output} = this;
    validateRequirement(
      id,
      graph === this.owner,
      'input and output must belong to the target graph'
    );
    if (this.textureNodes) return this.textureNodes as readonly GPUCommandNode<Parameters>[];
    validateGraphChunkBindingRanges(graph, id, {...this.getInputViews(), ...this.getOutputViews()});
    const storage = input.storage;
    if (storage.kind === 'buffer') {
      return [
        createRasterQualityMaskNode(graph, {
          id,
          cellCount,
          values: storage.values,
          validity: input.validity,
          noDataValue: input.noDataValue,
          parameters,
          output
        })
      ];
    }

    const scratchByteLength = cellCount * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'texture gather scratch',
      scratchByteLength,
      'reduce grid width or height'
    );
    validateMaximumCount(
      id,
      'texture gather scratch byteLength',
      scratchByteLength,
      graph.device.limits.maxBufferSize
    );
    const {limits} = graph.device;
    // The decoder always binds the gathered words, gathered validity, policy and two outputs.
    validateMaximumCount(
      id,
      'texture route decoder storage bindings per shader stage',
      output.status?.invalidInput ? 6 : 5,
      limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(
      id,
      'texture gather sampled textures per shader stage',
      1,
      limits.maxSampledTexturesPerShaderStage
    );
    const {workgroupSize} = preflightWGSLKernelNode(graph, {
      id,
      operation: `${id} grid cell count`,
      bindings: [],
      invocationCount: cellCount
    });
    validateRequirement(
      id,
      limits.maxComputeWorkgroupSizeX >= Math.max(workgroupSize, TEXTURE_GATHER_WORKGROUP_SIDE) &&
        limits.maxComputeWorkgroupSizeY >= TEXTURE_GATHER_WORKGROUP_SIDE &&
        limits.maxComputeInvocationsPerWorkgroup >=
          Math.max(workgroupSize, TEXTURE_GATHER_WORKGROUP_SIDE ** 2),
      `texture route requires an 8 × 8 gather and a ${workgroupSize}-thread decoder workgroup`
    );
    const maximumGatherDimension =
      limits.maxComputeWorkgroupsPerDimension * TEXTURE_GATHER_WORKGROUP_SIDE;
    validateMaximumCount(id, 'texture gather width', storage.view.width, maximumGatherDimension);
    validateMaximumCount(id, 'texture gather height', storage.view.height, maximumGatherDimension);

    // Retain each handle before another registration or view creation can fail.
    this.textureWordsBuffer ??= createQualityTextureScratch(
      graph,
      `${id}-texture-words`,
      scratchByteLength
    );
    this.textureValidityBuffer ??= createQualityTextureScratch(
      graph,
      `${id}-texture-validity`,
      scratchByteLength
    );
    const values = graph.createDataView(this.textureWordsBuffer, {
      format: input.format,
      length: cellCount
    });
    const validity = graph.createDataView(this.textureValidityBuffer, {
      format: 'uint32',
      length: cellCount
    });
    const gather = new GPURasterTextureToBuffer<QualityFlagFormat, QualityFlagFormat>({
      id: `${id}-texture-gather`,
      input: input as GPURasterTextureBand<QualityFlagFormat>,
      output: values,
      outputValidity: validity,
      applyCalibration: false
    });
    const nodes = captureGraphCommandNodes(graph, () => gather.addToGraph(graph));
    nodes.push(
      createRasterQualityMaskNode(graph, {
        id,
        cellCount,
        values,
        validity,
        noDataValue: undefined,
        parameters,
        output
      })
    );
    this.textureNodes = Object.freeze(nodes) as readonly GPUCommandNode[];
    return nodes;
  }

  private getInputViews() {
    return {
      'input.storage.values':
        this.input.storage.kind === 'buffer' ? this.input.storage.values : undefined,
      'input.validity': this.input.validity,
      parameters: this.parameters
    };
  }

  private getOutputViews() {
    return {
      'output.outputMask': this.output.outputMask,
      'output.validity': this.output.validity,
      'output.status.invalidInput': this.output.status?.invalidInput
    };
  }
}

/** Registers scratch without claiming a caller's graph resource ID. */
function createQualityTextureScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  label: string,
  byteLength: number
): GraphBufferHandle {
  for (let suffix = 0; ; suffix++) {
    const id = suffix === 0 ? label : `${label}-${suffix}`;
    try {
      return graph.createTransientBuffer({id, byteLength, usage: Buffer.STORAGE});
    } catch (error) {
      // The published creation method checks duplicate IDs before registering a resource.
      if (
        !(error instanceof Error) ||
        error.message !== `GPUCommandGraph resource id "${id}" is already in use`
      ) {
        throw error;
      }
    }
  }
}
