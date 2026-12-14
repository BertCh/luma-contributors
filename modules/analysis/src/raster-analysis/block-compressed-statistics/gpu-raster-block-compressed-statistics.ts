// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterBlockCodecLayout} from '../block-codec/block-codec-parameters';
import {
  BLOCK_COMPRESSED_BILINEAR_BODY,
  BLOCK_COMPRESSED_BILINEAR_DECLARATIONS,
  BLOCK_COMPRESSED_FOCAL_BODY,
  BLOCK_COMPRESSED_FOCAL_DECLARATIONS
} from './block-compressed-statistics-kernels';
import {
  BLOCK_COMPRESSED_STATISTICS_ID,
  BLOCK_COMPRESSED_STATISTICS_OPERATION,
  GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT,
  GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS,
  GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_PARAMETER_LENGTH,
  resolveBlockCompressedStatisticsGrid,
  resolveBlockCompressedStatisticsParameters
} from './block-compressed-statistics-parameters';
import {
  getBlockCompressedZoneLayout,
  getBlockCompressedZoneNodes,
  type BlockCompressedZoneLayout
} from './block-compressed-zone-nodes';

type CompressedResultEvidence = {
  /** Maximum codec error among contributing cells, bounding compression error only. */
  maximumError: GraphDataView<'float32'>;
  /** One for a defined result and zero otherwise, per row. */
  validity: GraphDataView<'uint32'>;
  /** When requested, approximation is a single word set to 1 each submission. */
  status?: GPUApproximationStatusPort;
};

/** Caller-owned statistics for each zone or focal cell. Float outputs are NaN for empty rows. */
export type GPURasterBlockCompressedSummaryOutput = CompressedResultEvidence & {
  minimum: GraphDataView<'float32'>;
  maximum: GraphDataView<'float32'>;
  mean: GraphDataView<'float32'>;
  validCount: GraphDataView<'uint32'>;
};

/** Caller-owned sampled values and their bounds, one row per query. Invalid floats are NaN. */
export type GPURasterBlockCompressedBilinearOutput = CompressedResultEvidence & {
  values: GraphDataView<'float32'>;
};

export type GPURasterBlockCompressedStatisticsOutput =
  | GPURasterBlockCompressedSummaryOutput
  | GPURasterBlockCompressedBilinearOutput;

/** The caller retains the original grid alongside the two views written by the codec. */
type BlockCompressedInputs = {
  id?: string;
  grid: GPURasterMetadata;
  /** Four words per 4×4 block from GPURasterBlockCodec. */
  compressed: GraphDataView<'uint32'>;
  /** The codec's maximumError view from the same encoding, one float32 per block. */
  maximumError: GraphDataView<'float32'>;
};

export type GPURasterBlockCompressedZonalProps = BlockCompressedInputs & {
  mode: 'zonal';
  /** One CSR boundary per zone plus a final boundary, relative to cellIndices. */
  zoneOffsets: GraphDataView<'uint32'>;
  /** Row-major raster cell indices. Repeated cells count repeatedly. Out-of-grid indices are missing. */
  cellIndices: GraphDataView<'uint32'>;
  output: GPURasterBlockCompressedSummaryOutput;
};

export type GPURasterBlockCompressedFocalProps = BlockCompressedInputs & {
  mode: 'focal';
  /** Square radius in source pixels, 0–8. The radius is also the required source halo. */
  radius: number;
  output: GPURasterBlockCompressedSummaryOutput;
};

export type GPURasterBlockCompressedBilinearProps = BlockCompressedInputs & {
  mode: 'bilinear';
  /** Packed query positions in the grid's planar coordinate space, using its declared frame. */
  positions: GraphDataView<'float32x2'>;
  spatialContext?: GPUSpatialContext;
  /** Optional eight-word affine parameter view. Omit to upload the supplied grid's affine. */
  parameters?: GraphDataView<'float32'>;
  output: GPURasterBlockCompressedBilinearOutput;
};

export type GPURasterBlockCompressedStatisticsProps =
  | GPURasterBlockCompressedZonalProps
  | GPURasterBlockCompressedFocalProps
  | GPURasterBlockCompressedBilinearProps;

type CompressedPlan =
  | {mode: 'focal'; radius: number}
  | {
      mode: 'zonal';
      zoneOffsets: GraphDataView<'uint32'>;
      cellIndices: GraphDataView<'uint32'>;
      zoneLayout: BlockCompressedZoneLayout;
    }
  | {
      mode: 'bilinear';
      positions: GraphDataView<'float32x2'>;
      parameters: GraphDataView<'float32'> | Float32Array;
      pixelCenterShift: number;
    };

/**
 * Reduces or samples a GPURasterBlockCodec raster by decoding individual cells on demand.
 *
 * Zonal uses caller-supplied CSR memberships. A zone with a reversed or out-of-range offset pair is
 * invalid. Focal clips the square window at grid edges. Both skip NoData and return the decoded
 * minimum, maximum, arithmetic mean and valid count. Use a halo-expanded grid for tiled focal
 * work and keep its core outputs. Bilinear rejects nonfinite positions and positions outside the
 * closed raster footprint. Inside it, taps clamp to the edge cells. A NoData tap invalidates the
 * result if it has positive weight. Bilinear affine inversion is limited to transforms whose
 * intermediate magnitudes are bounded by 2^127 over the footprint.
 *
 * For each valid output, the largest codec bound of its participating cells also bounds the
 * compression error in each exact statistic or exact bilinear value. Min/max preserve the decoded
 * bits. Means accumulate a scaled compensated sum in a fixed order and divide at publication.
 * Mean and interpolation have binary32 arithmetic roundoff in addition to codec error.
 * The bound assumes the same membership/footprint, weights and validity on the uncompressed
 * source. It excludes coordinate-transform roundoff.
 *
 * Per-frame: view contents, including optional affine parameters from the packer. Compile-time:
 * mode, grid dimensions and pixel interpretation, spatial context, radius, view layouts and
 * optional presence. All outputs are caller-owned and only the result prefix is written.
 */
export class GPURasterBlockCompressedStatistics implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: CompressedPlan;
  private readonly grid: GPURasterMetadata;
  private readonly layout: GPURasterBlockCodecLayout;
  private readonly codecBindings: readonly WGSLKernelBinding[];
  private readonly outputBindings: readonly WGSLKernelBinding[];
  private readonly approximation: GPUApproximationStatusPort['approximation'];
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPURasterBlockCompressedStatisticsProps) {
    const common = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'compressed',
      'maximumError'
    ]);
    const mode = inputProps.mode;
    const id = common.id ?? BLOCK_COMPRESSED_STATISTICS_ID;
    this.id = id;
    validateRequirement(
      id,
      mode === 'zonal' || mode === 'focal' || mode === 'bilinear',
      'mode must be zonal, focal or bilinear'
    );
    const {grid, layout} = resolveBlockCompressedStatisticsGrid(id, common.grid);
    this.grid = grid;
    this.layout = layout;
    validateView(id, 'compressed', common.compressed, 'uint32', layout.compressedWordCount);
    validateView(id, 'maximumError', common.maximumError, 'float32', layout.blockCount);

    const inputs: Record<string, GraphDataView | undefined> = {
      compressed: common.compressed,
      maximumError: common.maximumError
    };
    this.codecBindings = [
      {name: 'compressed', view: common.compressed, type: 'u32', access: 'read'},
      {name: 'blockError', view: common.maximumError, type: 'u32', access: 'read'}
    ];

    const output = inputProps.output;
    validateRequirement(
      id,
      output !== null && typeof output === 'object',
      'output must be a view map'
    );
    const evidence = captureConstructionFields(output, ['maximumError', 'validity', 'status']);
    let approximation: GraphDataView<'uint32'> | undefined;
    if (evidence.status !== undefined) {
      validateRequirement(
        id,
        evidence.status !== null && typeof evidence.status === 'object',
        'output.status must be an approximation status map'
      );
      ({approximation} = captureWritableStatusFields(id, evidence.status, ['approximation']));
      if (approximation !== undefined) {
        validatePackedView(id, 'output.status.approximation', approximation, 'uint32');
        validateViewLength(id, 'output.status.approximation', approximation, 1);
      }
    }
    this.approximation = approximation;

    let count: number;
    let commandCount: number;
    let outputs: Record<string, GraphDataView>;
    if (mode === 'bilinear') {
      const {positions, spatialContext, parameters} = captureConstructionFields(inputProps, [
        'positions',
        'spatialContext',
        'parameters'
      ]);
      const {values} = captureConstructionFields(output as GPURasterBlockCompressedBilinearOutput, [
        'values'
      ]);
      const maximumCount = GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT;
      validatePackedView(id, 'positions', positions, 'float32x2');
      validateCapacity(id, 'positions length', positions.length, 1, maximumCount);
      if (parameters !== undefined) {
        validatePackedView(id, 'parameters', parameters, 'float32');
        validateViewLength(
          id,
          'parameters',
          parameters,
          GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_PARAMETER_LENGTH
        );
      }
      const defaults = resolveBlockCompressedStatisticsParameters(id, grid, spatialContext);
      inputs['positions'] = positions;
      inputs['parameters'] = parameters;
      this.plan = {
        mode,
        positions,
        parameters: parameters ?? defaults,
        pixelCenterShift: grid.pixelInterpretation === 'area' ? 0.5 : 0
      };
      count = positions.length;
      commandCount = parameters === undefined ? 2 : 1;
      outputs = {values, maximumError: evidence.maximumError, validity: evidence.validity};
    } else {
      const {minimum, maximum, mean, validCount} = captureConstructionFields(
        output as GPURasterBlockCompressedSummaryOutput,
        ['minimum', 'maximum', 'mean', 'validCount']
      );
      outputs = {
        minimum,
        maximum,
        mean,
        validCount,
        maximumError: evidence.maximumError,
        validity: evidence.validity
      };
      if (mode === 'focal') {
        const {radius} = captureConstructionFields(inputProps, ['radius']);
        validateCapacity(
          id,
          'radius',
          radius,
          0,
          GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS
        );
        this.plan = {mode, radius};
        count = layout.cellCount;
        commandCount = 1;
      } else {
        const {zoneOffsets, cellIndices} = captureConstructionFields(inputProps, [
          'zoneOffsets',
          'cellIndices'
        ]);
        validatePackedView(id, 'zoneOffsets', zoneOffsets, 'uint32');
        validatePackedView(id, 'cellIndices', cellIndices, 'uint32');
        const maximumCount = GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT;
        validateCapacity(id, 'zoneOffsets length', zoneOffsets.length, 2, maximumCount + 1);
        validateCapacity(id, 'cellIndices length', cellIndices.length, 0, maximumCount);
        count = zoneOffsets.length - 1;
        const zoneLayout = getBlockCompressedZoneLayout(cellIndices.length, count);
        inputs['zoneOffsets'] = zoneOffsets;
        if (cellIndices.length > 0) inputs['cellIndices'] = cellIndices;
        this.plan = {mode, zoneOffsets, cellIndices, zoneLayout};
        commandCount = zoneLayout.levels.length + 2;
      }
    }
    this.outputBindings = Object.entries(outputs).map(([name, view]) => {
      const format = name === 'validCount' || name === 'validity' ? 'uint32' : 'float32';
      validateView(id, `output.${name}`, view, format, count);
      // Raw word writes preserve decoded extrema, point samples and subnormal codec bounds.
      return {name, view, type: 'u32', access: 'read_write'};
    });
    const namedOutputs = {
      ...Object.fromEntries(
        Object.entries(outputs).map(([name, view]) => [`output.${name}`, view])
      ),
      'output.status.approximation': approximation
    };
    validateGraphOutputsDisjointFromInputs(id, namedOutputs, inputs);
    validateDisjointWritableViews(id, namedOutputs, {strictAlignedBindings: true});
    this.views = {...inputs, ...namedOutputs};
    this.estimatedCommandNodeCount = commandCount + Number(approximation !== undefined);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan, grid, layout, codecBindings, outputBindings, approximation} = this;
    const operation = BLOCK_COMPRESSED_STATISTICS_OPERATION;
    validateGraphChunkBindingRanges(graph, id, this.views);
    if (plan.mode === 'zonal') {
      if (plan.zoneLayout.summaryWordCount > 0) {
        validateScratch(graph, id, 'zonal summaries', plan.zoneLayout.summaryWordCount * 4);
      }
      validateScratch(graph, id, 'zonal results', plan.zoneLayout.resultWordCount * 4);
    } else if (plan.mode === 'bilinear' && plan.parameters instanceof Float32Array) {
      validateScratch(graph, id, 'affine parameters', plan.parameters.byteLength);
    }
    const gridConstants = {
      RASTER_WIDTH: grid.width,
      RASTER_HEIGHT: grid.height,
      BLOCK_COLUMNS: layout.blockColumns
    };
    let nodes: GPUCommandNode<Parameters>[];
    if (plan.mode === 'zonal') {
      nodes = getBlockCompressedZoneNodes(graph, {
        id,
        layout: plan.zoneLayout,
        width: grid.width,
        cellCount: layout.cellCount,
        blockColumns: layout.blockColumns,
        zoneOffsets: plan.zoneOffsets,
        cellIndices: plan.cellIndices,
        codecBindings,
        outputBindings
      });
    } else if (plan.mode === 'focal') {
      nodes = [
        createWGSLKernelNode(graph, {
          id,
          operation,
          variant: 'focal',
          invocationCount: layout.cellCount,
          bindings: [...codecBindings, ...outputBindings],
          constants: {...gridConstants, RADIUS: plan.radius},
          declarations: BLOCK_COMPRESSED_FOCAL_DECLARATIONS,
          body: BLOCK_COMPRESSED_FOCAL_BODY
        })
      ];
    } else {
      const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
        graph,
        `${id}-affine`,
        plan.parameters
      );
      nodes = [
        ...parameterNodes,
        createWGSLKernelNode(graph, {
          id,
          operation,
          variant: 'bilinear',
          invocationCount: plan.positions.length,
          bindings: [
            ...codecBindings,
            {name: 'positions', view: plan.positions, type: 'f32', access: 'read'},
            {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
            ...outputBindings
          ],
          constants: {...gridConstants, PIXEL_CENTER_SHIFT: plan.pixelCenterShift},
          declarations: BLOCK_COMPRESSED_BILINEAR_DECLARATIONS,
          body: BLOCK_COMPRESSED_BILINEAR_BODY
        })
      ];
    }
    if (approximation !== undefined) {
      nodes.push(
        createFillNode(graph, {
          id: `${id}-approximation`,
          operation,
          type: 'u32',
          value: '1u',
          view: approximation
        })
      );
    }
    return nodes;
  }
}

function validatePackedView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32' | 'float32x2'
): void {
  validateSinglePackedView(
    view,
    [format],
    {id, contributor: BLOCK_COMPRESSED_STATISTICS_OPERATION},
    name
  );
}

function validateView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  minimumLength: number
): void {
  validatePackedView(id, name, view, format);
  validateCapacity(id, `${name} length`, view.length, minimumLength);
}

function validateScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  byteLength: number
): void {
  validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, 'reduce the input sizes');
  validateCapacity(id, `${name} byteLength`, byteLength, 1, graph.device.limits.maxBufferSize);
}
