// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  isRootObjectPrototype
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createRasterWaveletAxisNode,
  createRasterWaveletCopyNode,
  createRasterWaveletStatusNode,
  getRasterWaveletPairGrid,
  preflightRasterWaveletDispatch
} from './wavelet-transform-kernels';
import {
  buildRasterWaveletLayout,
  captureRasterWaveletGrid,
  getRasterWaveletReconstructionGrid,
  type GPURasterWaveletLayout,
  WAVELET_TRANSFORM_ID
} from './wavelet-transform-parameters';

/** Caller-owned destinations for the coefficients or reconstructed samples and their status. */
export type GPURasterWaveletTransformOutput = {
  /** Packed sint32. Full atlas for forward, dense top-left level shape for inverse. */
  values: GraphDataView<'sint32'>;
  status: {
    /** One if the requested transform completed exactly and supplied input status certified it. */
    complete: GPUStatusScalar;
    /** One if a lifting result exceeded sint32 range or a supplied input overflowed. */
    overflow: GPUStatusScalar;
  };
};

/** Construction-time configuration and borrowed views for a reversible raster transform. */
export type GPURasterWaveletTransformProps = {
  /** Prefix for graph nodes and transient IDs. Defaults to 'raster-wavelet-transform'. */
  id?: string;
  /**
   * Full-resolution source grid in either direction. Source and reconstructed affines must be
   * invertible with finite determinants, and overview levels must fit nonnegative safe integers.
   */
  grid: GPURasterMetadata;
  /** Uncalibrated, dense sint32 band. In inverse mode its values are the full coefficient atlas. */
  input: GPURasterBufferBand<'sint32'>;
  /** Optional upstream certificate. Supply the forward status when reconstructing its atlas. */
  inputStatus?: GPURasterWaveletTransformOutput['status'];
  /** Number of decompositions in the atlas, from zero through the first 1 × 1 low-low band. */
  levelCount: number;
  output: GPURasterWaveletTransformOutput;
} & (
  | {direction: 'forward'; reconstructionLevel?: never}
  | {
      direction: 'inverse';
      /** Zero (default) restores the full raster. levelCount extracts the coarsest approximation. */
      reconstructionLevel?: number;
    }
);

const STATUS_FIELDS = ['complete', 'overflow'] as const;

function captureWaveletStatus(
  id: string,
  name: string,
  status: GPURasterWaveletTransformOutput['status']
): GPURasterWaveletTransformOutput['status'] {
  validateRequirement(
    id,
    status && typeof status === 'object',
    `${name} must supply complete and overflow`
  );
  for (
    let owner: object | null = status;
    owner !== null && !isRootObjectPrototype(owner);
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const key of Reflect.ownKeys(owner)) {
      if (
        owner !== status &&
        key === 'constructor' &&
        typeof Object.getOwnPropertyDescriptor(owner, key)?.value === 'function'
      ) {
        continue;
      }
      validateRequirement(
        id,
        key === 'complete' || key === 'overflow',
        `${name}.${String(key)} is unsupported; expected complete and overflow`
      );
    }
  }
  const captured = captureConstructionFields(status, STATUS_FIELDS);
  for (const field of STATUS_FIELDS) {
    const path = `${name}.${field}`;
    validateSinglePackedView(captured[field], ['uint32'], `${id} ${path}`, id);
    validateViewLength(id, path, captured[field], 1);
  }
  return captured;
}

function captureRasterWaveletBandValues(id: string, inputBand: GPURasterBufferBand<'sint32'>) {
  validateRequirement(
    id,
    inputBand !== null && typeof inputBand === 'object',
    'input must be a sint32 raster band object'
  );
  const input = captureConstructionFields(inputBand, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateOption(id, 'input.format', input.format, ['sint32']);
  validateRequirement(
    id,
    input.storage !== null && typeof input.storage === 'object',
    'input.storage must be a buffer storage object'
  );
  const storage = captureConstructionFields(input.storage, ['kind', 'values']);
  validateOption(id, 'input.storage.kind', storage.kind, ['buffer']);
  validateRequirement(
    id,
    input.validity === undefined,
    'input.validity must be omitted for a dense band'
  );
  validateRequirement(
    id,
    input.noDataValue === undefined,
    'input.noDataValue must be omitted for a dense band'
  );
  validateRequirement(
    id,
    input.scale === undefined || input.scale === 1,
    'input.scale must be 1 or omitted'
  );
  validateRequirement(
    id,
    input.offset === undefined || input.offset === 0,
    'input.offset must be 0 or omitted'
  );
  return storage.values;
}

/** Captures packed values and the shared status contract for spatial and temporal lifting. @internal */
export function captureRasterWaveletPorts(
  id: string,
  source: GraphDataView<'sint32'>,
  sourcePath: 'input' | 'input.storage.values',
  inputStatusViews: GPURasterWaveletTransformOutput['status'] | undefined,
  outputPort: GPURasterWaveletTransformOutput,
  inputLength: number,
  outputLength: number
) {
  validateRequirement(
    id,
    outputPort !== null && typeof outputPort === 'object',
    'output must be an object with values and status'
  );
  const {values: destination, status} = captureConstructionFields(outputPort, ['values', 'status']);
  validateSinglePackedView(source, ['sint32'], `${id} ${sourcePath}`, id);
  validateViewLength(id, sourcePath, source, inputLength);
  validateSinglePackedView(destination, ['sint32'], `${id} output.values`, id);
  validateViewLength(id, 'output.values', destination, outputLength);
  const inputStatus =
    inputStatusViews === undefined
      ? undefined
      : captureWaveletStatus(id, 'inputStatus', inputStatusViews);
  const outputStatus = captureWaveletStatus(id, 'output.status', status);
  const outputViews = {
    'output.values': destination,
    'output.status.complete': outputStatus.complete,
    'output.status.overflow': outputStatus.overflow
  };
  validateGraphOutputsDisjointFromInputs(id, outputViews, {
    [sourcePath]: source,
    'inputStatus.complete': inputStatus?.complete,
    'inputStatus.overflow': inputStatus?.overflow
  });
  validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
  validateDisjointWritableViews(
    id,
    {
      'output.status.complete': outputStatus.complete,
      'output.status.overflow': outputStatus.overflow
    },
    {strictAlignedBindings: true}
  );
  return {source, destination, inputStatus, outputStatus};
}

/**
 * Separable, integer-reversible two-dimensional CDF 5/3 lifting with whole-sample symmetric
 * extension and even phase at the local raster origin. Forward lifts columns then rows; inverse
 * lifts rows then columns. A pass gathers bounded neighbors from a separate buffer.
 *
 * Compile-time: all props, including grid, shapes, direction and view identities.
 * Per-frame: contents of the input and any supplied status views. Read output values when
 * complete is one. On arithmetic overflow, coefficients or samples may contain wrapped
 * intermediate values.
 */
export class GPURasterWaveletTransform implements GPUCommandNodeProducer {
  readonly id: string;
  readonly layout: GPURasterWaveletLayout;
  readonly estimatedCommandNodeCount: number;
  /** Inverse result grid. Coarse pixel centers are anchored to the corresponding even source samples. */
  readonly reconstructionGrid?: Readonly<GPURasterMetadata>;

  private readonly direction: GPURasterWaveletTransformProps['direction'];
  private readonly levelCount: number;
  private readonly reconstructionLevel: number;
  private readonly source: GraphDataView<'sint32'>;
  private readonly destination: GraphDataView<'sint32'>;
  private readonly inputStatus?: GPURasterWaveletTransformOutput['status'];
  private readonly outputStatus: GPURasterWaveletTransformOutput['status'];

  constructor(props: GPURasterWaveletTransformProps) {
    validateRequirement(
      WAVELET_TRANSFORM_ID,
      props !== null && typeof props === 'object',
      'props must be a wavelet transform configuration object'
    );
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'inputStatus',
      'direction',
      'levelCount',
      'reconstructionLevel',
      'output'
    ]);
    const id = captured.id ?? WAVELET_TRANSFORM_ID;
    const {direction, levelCount} = captured;
    validateOption(id, 'direction', direction, ['forward', 'inverse']);
    validateRequirement(
      id,
      direction === 'inverse' || captured.reconstructionLevel === undefined,
      'reconstructionLevel must be omitted for forward transforms'
    );
    const grid = captureRasterWaveletGrid(id, captured.grid);
    const layout = buildRasterWaveletLayout(id, grid, levelCount);
    const reconstructionLevel =
      captured.reconstructionLevel === undefined ? 0 : captured.reconstructionLevel;
    validateCapacity(id, 'reconstructionLevel', reconstructionLevel, 0, levelCount);
    const outputShape = layout.levels[reconstructionLevel];
    if (direction === 'inverse') {
      this.reconstructionGrid = getRasterWaveletReconstructionGrid(id, grid, outputShape);
    }

    const {source, destination, inputStatus, outputStatus} = captureRasterWaveletPorts(
      id,
      captureRasterWaveletBandValues(id, captured.input),
      'input.storage.values',
      captured.inputStatus,
      captured.output,
      layout.length,
      outputShape.width * outputShape.height
    );

    const needsCopy = direction === 'inverse' || levelCount === 0;
    const estimatedCommandNodeCount =
      2 + Number(needsCopy) + 2 * (levelCount - reconstructionLevel);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.layout = layout;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.direction = direction;
    this.levelCount = levelCount;
    this.reconstructionLevel = reconstructionLevel;
    this.source = source;
    this.destination = destination;
    this.inputStatus = inputStatus;
    this.outputStatus = outputStatus;
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {
      id,
      layout,
      direction,
      levelCount,
      reconstructionLevel,
      source,
      destination,
      inputStatus,
      outputStatus
    } = this;
    const inverse = direction === 'inverse';
    const passLevelCount = levelCount - reconstructionLevel;
    const rowStride = layout.levels[reconstructionLevel].width;
    validateGraphChunkBindingRanges(graph, id, {
      'input.storage.values': source,
      'inputStatus.complete': inputStatus?.complete,
      'inputStatus.overflow': inputStatus?.overflow,
      'output.values': destination,
      'output.status.complete': outputStatus.complete,
      'output.status.overflow': outputStatus.overflow
    });
    const wordByteLength = Int32Array.BYTES_PER_ELEMENT;
    const scratchLength = passLevelCount > 0 ? destination.length : 1;
    const scratchByteLength = scratchLength * wordByteLength;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'wavelet scratch',
      scratchByteLength,
      'reduce the raster dimensions'
    );
    validateCapacity(
      id,
      'wavelet scratch byteLength',
      scratchByteLength,
      wordByteLength,
      graph.device.limits.maxBufferSize
    );
    validateCapacity(
      id,
      'status storage bindings',
      inputStatus ? 5 : 3,
      1,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    if (inverse || levelCount === 0) {
      // The copy has at least as many invocations as any inverse lifting pass.
      preflightRasterWaveletDispatch(graph, id, destination.length);
    } else {
      // Each subsequent approximation rectangle is no larger than the first level.
      const columnPairs = getRasterWaveletPairGrid(layout.levels[0], 'column');
      const rowPairs = getRasterWaveletPairGrid(layout.levels[0], 'row');
      preflightRasterWaveletDispatch(
        graph,
        id,
        Math.max(columnPairs.width * columnPairs.height, rowPairs.width * rowPairs.height)
      );
    }

    const overflow = createTransientView(graph, `${id}-arithmetic-overflow`, 'uint32', 1);
    const nodes = [
      createFillNode(graph, {
        id: `${id}-clear-overflow`,
        operation: 'GPURasterWaveletTransform',
        view: overflow,
        type: 'u32',
        value: '0u'
      })
    ];
    if (inverse || levelCount === 0) {
      nodes.push(
        createRasterWaveletCopyNode(
          graph,
          `${id}-copy-rectangle`,
          source,
          destination,
          layout.rowStride,
          rowStride
        )
      );
    }
    if (passLevelCount > 0) {
      const scratch = createTransientView(graph, `${id}-scratch`, 'sint32', scratchLength);
      const firstAxis = inverse ? 'row' : 'column';
      const secondAxis = inverse ? 'column' : 'row';
      for (let passLevel = 0; passLevel < passLevelCount; passLevel++) {
        const level = inverse ? levelCount - 1 - passLevel : passLevel;
        const shape = layout.levels[level];
        nodes.push(
          createRasterWaveletAxisNode(graph, {
            id: `${id}-level-${level + 1}-${firstAxis}`,
            shape,
            rowStride,
            axis: firstAxis,
            direction,
            source: !inverse && passLevel === 0 ? source : destination,
            destination: scratch,
            overflow
          }),
          createRasterWaveletAxisNode(graph, {
            id: `${id}-level-${level + 1}-${secondAxis}`,
            shape,
            rowStride,
            axis: secondAxis,
            direction,
            source: scratch,
            destination,
            overflow
          })
        );
      }
    }
    nodes.push(
      createRasterWaveletStatusNode(
        graph,
        `${id}-publish-status`,
        overflow,
        outputStatus,
        inputStatus
      )
    );
    return nodes;
  }
}
