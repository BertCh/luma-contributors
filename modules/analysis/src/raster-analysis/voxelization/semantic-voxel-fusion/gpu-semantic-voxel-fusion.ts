// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {getFixedPointMagnitudeUnitExponent} from '../../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatCameraKind} from '../../../splat-analysis/operations/splat-camera';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS
} from '../../../splat-analysis/operations/splat-limits';
import {
  GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS,
  type GPUVolumeVoxelizationGrid
} from '../voxelization-parameters';
import {
  getSemanticVoxelFusionNodes,
  getSemanticVoxelFusionScratchLayout,
  type SemanticVoxelFusionPlan
} from './semantic-voxel-fusion-kernels';
import {
  GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_ABSOLUTE_FEATURE,
  GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES,
  GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT,
  GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_PIXEL_COUNT,
  GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_WEIGHT,
  GPU_SEMANTIC_VOXEL_FUSION_PARAMETER_LENGTH,
  SEMANTIC_VOXEL_FUSION_ID
} from './semantic-voxel-fusion-parameters';
import {captureSemanticVoxelPointQuery} from './semantic-voxel-point-query-parameters';

const STATUS_FIELDS = ['invalidCount', 'inputIncomplete', 'approximation', 'complete'] as const;

export type GPUSemanticVoxelFusionStatus = Required<
  Pick<GPUBoundedResultStatusPort, 'invalidCount' | 'approximation' | 'complete'>
> & {
  /** One if any supplied input certificate differs from one. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUSemanticVoxelFusionOutput = {
  /** Voxel-major float32 means on imported storage. Unseen voxels have NaN after reset. */
  mean: GraphDataView<'float32'>;
  /** Accumulated float32 observation weight per voxel on imported storage. Zero marks unseen. */
  weightSum: GraphDataView<'float32'>;
  /** Imported uint32 state. One for a voxel with current or earlier semantic evidence. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 row per field. Each field is rewritten on every submission. */
  status: GPUSemanticVoxelFusionStatus;
};

export type GPUSemanticVoxelFusionPointQueryOutput = {
  /** Point-major float32 features, with featureCount contiguous components per point. */
  attributes: GraphDataView<'float32'>;
  /** One caller-supplied identity per input row, including rows with no semantic support. */
  sourceIds: GraphDataView<'uint32'>;
  /** One uint32 per point. One for a sample and zero for no semantic support. */
  validity: GraphDataView<'uint32'>;
};

export type GPUSemanticVoxelFusionPointQuery = {
  /** Packed XYZ positions in the semantic grid's local Cartesian frame. */
  positions: GraphDataView<'float32x3'>;
  /** One uint32 per point. Repeated IDs are allowed and row order is preserved. */
  sourceIds: GraphDataView<'uint32'>;
  /** Caller-owned, exactly sized result views. */
  output: GPUSemanticVoxelFusionPointQueryOutput;
};

export type GPUSemanticVoxelFusionProps = {
  /** Use a distinct ID for each instance in a graph. */
  id?: string;
  /** Local Cartesian scene coordinates in linear units. */
  spatialContext?: GPUSpatialContext;
  /** Fixed placement and dimensions of the persistent semantic state. */
  grid: GPUVolumeVoxelizationGrid;
  /** Top-left row-major depth and feature raster dimensions. */
  imageGrid: Pick<GPURasterMetadata, 'width' | 'height'>;
  cameraKind: Exclude<GPUSplatCameraKind, 'slice'>;
  /**
   * Live splat camera record in column-major scene-to-camera format, with half-integer centers.
   * Use getGPUSplatPerspectiveCameraFromCalibration before packing an integer-centered pinhole.
   * Scales and the perspective near plane must be positive normal float32 values.
   */
  splatCameraParameters: GraphDataView<'float32'>;
  /** Packed axial depth (camera Z) in scene units. Encode source no-data in the band's validity. */
  depth: GPURasterBufferBand<'float32'>;
  /** Components per pixel and voxel. Use the same feature basis or class order across submissions. */
  featureCount: number;
  /** Row-major pixels with contiguous float32 features or class probabilities. */
  values: GraphDataView<'float32'>;
  /** Optional uint32 visibility or semantic mask. Nonzero admits the pixel. */
  mask?: GraphDataView<'uint32'>;
  /** Optional observation confidence per pixel. Omit for unit weights. Zero excludes a pixel. */
  pixelWeights?: GraphDataView<'float32'>;
  /** Optional completeness certificate for the aligned frame inputs. */
  inputComplete?: GPUStatusScalar;
  /** Optional read-only packed occupancy on the same grid, low bit first. */
  occupancy?: GraphDataView<'uint32'>;
  /** Optional upstream completeness certificate for occupancy. */
  occupancyComplete?: GPUStatusScalar;
  /** Optional frame settings from getGPUSemanticVoxelFusionParameterValues. */
  parameters?: GraphDataView<'float32'>;
  /** Optional point-row lookup of persistent semantic evidence after this submission. */
  pointQuery?: GPUSemanticVoxelFusionPointQuery;
  /** Caller-owned persistent state and submission diagnostics. */
  output: GPUSemanticVoxelFusionOutput;
};

/**
 * Fuses first-visible camera-z samples into dense, half-open cubic voxels. Each usable pixel
 * contributes to the unique voxel containing its unprojected pixel-centre hit. A single ray
 * deposits no evidence into the cells before or behind that hit. A supplied occupancy bitset
 * further restricts deposition to occupied voxels. Geometry is read-only.
 *
 * The result is the componentwise arithmetic weighted mean. Probability inputs should already
 * be normalized. Feature vectors retain their scale and signs. The first accepted observation
 * in an empty voxel copies all component words verbatim, including signed zeros and subnormals.
 * Within each submission, fixed-point integer sums are independent of pixel scheduling. When
 * multiple pixels hit a voxel, the rounded products and their recovered rounding errors are
 * quantized before summation. Approximation reports detected loss in those terms. Temporal
 * updates use float32 in submission order. A positive update whose stored weight rounds back to
 * the previous weight sets approximation. Rounded-away weight does not carry into later frames.
 *
 * Initialize fresh state by submitting with reset=1; use reset=0 for accumulation. A caller
 * may also initialize all weights and validity to zero and every mean to NaN before its first
 * accumulation. Mean, weightSum and validity require imported nontransient storage. Reuse the
 * same voxel affine and component basis with ordered submissions. Grid layout is
 * x + width * (y + height * z).
 *
 * Bad global grid, pose, camera or reset settings, or a supplied certificate other than 1,
 * suppress both reset and integration. complete certifies this submission's integration of
 * usable visible hits. Depth outside the camera clip range, zero masks/weights, hits outside
 * the grid, and unoccupied cells are ordinary exclusions. invalidCount counts bad admitted
 * depth or unrepresentable positions, and bad weights or whole feature vectors at eligible hits,
 * at most once per pixel. An invalid pixel or detected approximation leaves the available
 * partial result and clears complete. Per-voxel validity records the coverage of the semantic state.
 * Clipping includes near and far. A nadir endpoint must also be at or above the encoded bottom
 * elevation after unprojection. A rounded far endpoint below that elevation is excluded.
 *
 * The optional point query uses the same half-open grid and current occupancy bits. It reads
 * the post-integration state, including voxels observed in prior submissions. Each row with
 * finite XYZ in an occupied (if occupancy is supplied), semantically valid cell copies that
 * cell's mean words verbatim. Other rows receive NaN attributes and zero validity. A frame
 * that suppresses integration invalidates every query row, while a usable partial frame may
 * still be sampled. All rows retain their caller-supplied source IDs. Fusion status continues
 * to describe integration only.
 *
 * Per-frame inputs are the contents of every bound view. The same grid affine must be used for
 * persistent state until reset. Compile-time settings are ID, spatial context, dimensions, feature
 * count, camera kind, optional port selection and view identities/layouts. Operates on packed
 * scalar views. Depth values are already calibrated, and the camera maps image pixels to rays
 * using both axes at pixel centres.
 */
export class GPUSemanticVoxelFusion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly cellCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: SemanticVoxelFusionPlan;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly emptyQueryViews: readonly GraphDataView[];

  constructor(sourceProps: GPUSemanticVoxelFusionProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'spatialContext',
      'grid',
      'imageGrid',
      'cameraKind',
      'splatCameraParameters',
      'depth',
      'featureCount',
      'values',
      'mask',
      'pixelWeights',
      'inputComplete',
      'occupancy',
      'occupancyComplete',
      'parameters',
      'pointQuery',
      'output'
    ]);
    const id = props.id ?? SEMANTIC_VOXEL_FUSION_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(
      id,
      this.spatialContext.frame?.unit?.degreesPerUnit === undefined,
      'spatialContext.frame units must be linear'
    );
    validateRequirement(
      id,
      props.grid != null && typeof props.grid === 'object',
      'grid must be given as an object'
    );
    const grid = captureConstructionFields(props.grid, ['dimensions', 'parameters']);
    const {dimensions} = grid;
    validateRequirement(id, dimensions?.length === 3, 'grid.dimensions must have exactly 3 axes');
    const gridDimensions = [dimensions[0], dimensions[1], dimensions[2]] as const;
    for (const [axis, size] of gridDimensions.entries()) {
      validateCapacity(
        id,
        `grid.dimensions[${axis}]`,
        size,
        1,
        GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS,
        'GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS'
      );
    }
    const cellCount = gridDimensions[0] * gridDimensions[1] * gridDimensions[2];
    this.cellCount = cellCount;
    validateRequirement(
      id,
      props.imageGrid != null && typeof props.imageGrid === 'object',
      'imageGrid must be given as an object'
    );
    const {width, height} = captureConstructionFields(props.imageGrid, ['width', 'height']);
    validateCapacity(id, 'imageGrid.width', width, 1, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS);
    validateCapacity(id, 'imageGrid.height', height, 1, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS);
    const pixelCount = width * height;
    validateMaximumCount(
      id,
      'imageGrid.width * imageGrid.height',
      pixelCount,
      GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_PIXEL_COUNT,
      'GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_PIXEL_COUNT'
    );
    const {featureCount} = props;
    validateCapacity(
      id,
      'featureCount',
      featureCount,
      1,
      GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT,
      'GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT'
    );
    validateRequirement(
      id,
      props.cameraKind === 'perspective' || props.cameraKind === 'orthographic',
      "cameraKind must be 'perspective' or 'orthographic'"
    );
    const scratch = getSemanticVoxelFusionScratchLayout(cellCount, featureCount);
    for (const [name, bytes] of [
      ['values byte length', pixelCount * featureCount * 4],
      ['grid.dimensions accumulation byte length', scratch.wordCount * 4]
    ] as const) {
      validateMaximumCount(
        id,
        name,
        bytes,
        GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES,
        'GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES'
      );
    }

    validateRequirement(
      id,
      props.depth != null && typeof props.depth === 'object',
      'depth must be given as an object'
    );
    const depth = captureConstructionFields(props.depth, [
      'format',
      'storage',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(id, depth.format === 'float32', "depth.format must be 'float32'");
    validateRequirement(
      id,
      depth.storage != null && typeof depth.storage === 'object',
      "depth.storage.kind must be 'buffer'"
    );
    const storage = captureConstructionFields(depth.storage, ['kind', 'values']);
    validateRequirement(id, storage.kind === 'buffer', "depth.storage.kind must be 'buffer'");
    const depthValues = storage.values;
    validateRequirement(
      id,
      depth.scale === undefined || depth.scale === 1,
      'depth.scale must be omitted or 1'
    );
    validateRequirement(
      id,
      depth.offset === undefined || depth.offset === 0,
      'depth.offset must be omitted or 0'
    );
    validateRequirement(
      id,
      depth.noDataValue === undefined,
      'depth.noDataValue must be encoded in depth.validity'
    );
    validateRequirement(
      id,
      props.occupancyComplete === undefined || props.occupancy !== undefined,
      'occupancyComplete requires occupancy'
    );
    validateRequirement(
      id,
      props.output != null && typeof props.output === 'object',
      'output must be given as an object'
    );
    const outputFields = captureConstructionFields(props.output, [
      'mean',
      'weightSum',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must be given as an object'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};

    const requiredViews = [
      ['grid.parameters', grid.parameters, 'float32', 4],
      [
        'splatCameraParameters',
        props.splatCameraParameters,
        'float32',
        GPU_SPLAT_CAMERA_PARAMETER_LENGTH
      ],
      ['depth.storage.values', depthValues, 'float32', pixelCount],
      ['values', props.values, 'float32', pixelCount * featureCount]
    ] as const;
    const optionalViews = [
      ['depth.validity', depth.validity, 'uint32', pixelCount],
      ['mask', props.mask, 'uint32', pixelCount],
      ['pixelWeights', props.pixelWeights, 'float32', pixelCount],
      ['inputComplete', props.inputComplete, 'uint32', 1],
      ['occupancy', props.occupancy, 'uint32', Math.ceil(cellCount / 32)],
      ['occupancyComplete', props.occupancyComplete, 'uint32', 1],
      ['parameters', props.parameters, 'float32', GPU_SEMANTIC_VOXEL_FUSION_PARAMETER_LENGTH]
    ] as const;
    const stateViews = [
      ['output.mean', output.mean, 'float32', cellCount * featureCount],
      ['output.weightSum', output.weightSum, 'float32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount]
    ] as const;
    const statusViews = STATUS_FIELDS.map(
      name => [`output.status.${name}`, status[name], 'uint32', 1] as const
    );

    const inputViews = [
      ...requiredViews,
      ...optionalViews.filter(([, view]) => view !== undefined)
    ];
    for (const [name, view, format, length] of [...inputViews, ...stateViews, ...statusViews]) {
      validateRequirement(id, view != null, `${name} must be one packed ${format} view`);
      validateSinglePackedView(view, [format], {id, contributor: 'GPUSemanticVoxelFusion'}, name);
      validateViewLength(id, name, view, length);
    }
    for (const [name, view] of stateViews) {
      validateRequirement(
        id,
        !view.buffer.transient,
        `${name} must use an imported nontransient buffer for replay`
      );
    }
    const pointQuery =
      props.pointQuery === undefined
        ? undefined
        : captureSemanticVoxelPointQuery(id, props.pointQuery, featureCount);
    const hasPointRows = (pointQuery?.positions.length ?? 0) > 0;
    const queryInputs = pointQuery && {
      'pointQuery.positions': pointQuery.positions,
      'pointQuery.sourceIds': pointQuery.sourceIds
    };
    const querySampleOutputs = pointQuery
      ? {
          'pointQuery.output.attributes': pointQuery.output.attributes,
          'pointQuery.output.validity': pointQuery.output.validity
        }
      : {};
    const queryOutputs = {
      ...querySampleOutputs,
      ...(pointQuery && {'pointQuery.output.sourceIds': pointQuery.output.sourceIds})
    };
    const inputs = {
      ...Object.fromEntries(inputViews.map(([name, view]) => [name, view])),
      ...(hasPointRows && queryInputs)
    };
    const state = Object.fromEntries(stateViews.map(([name, view]) => [name, view]));
    const statuses = Object.fromEntries(statusViews.map(([name, view]) => [name, view]));
    const outputs = {...state, ...statuses, ...(hasPointRows && queryOutputs)};
    if (hasPointRows) {
      validateDisjointWritableViews(id, querySampleOutputs, {strictAlignedBindings: true});
      validateWritableBuffersDisjointFromReadOnly(id, querySampleOutputs, {
        'output.mean': output.mean,
        'output.validity': output.validity
      });
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, state, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, statuses, {strictAlignedBindings: true});
    this.views = {...inputs, ...outputs};
    this.emptyQueryViews =
      pointQuery && !hasPointRows
        ? [
            pointQuery.positions,
            pointQuery.sourceIds,
            pointQuery.output.attributes,
            pointQuery.output.sourceIds,
            pointQuery.output.validity
          ]
        : [];

    this.plan = {
      id,
      spatialContext: this.spatialContext,
      grid: {dimensions: gridDimensions, parameters: grid.parameters},
      width,
      height,
      featureCount,
      cameraKind: props.cameraKind,
      splatCameraParameters: props.splatCameraParameters,
      depthValues,
      depthValidity: depth.validity,
      values: props.values,
      pixelWeights: props.pixelWeights,
      mask: props.mask,
      inputComplete: props.inputComplete,
      occupancy: props.occupancy,
      occupancyComplete: props.occupancyComplete,
      parameters: props.parameters,
      pointQuery,
      output,
      pixelCount,
      cellCount,
      scratch,
      weightUnit: getFixedPointMagnitudeUnitExponent(
        GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_WEIGHT,
        pixelCount
      ),
      featureUnit: getFixedPointMagnitudeUnitExponent(
        GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_WEIGHT *
          GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_ABSOLUTE_FEATURE,
        pixelCount
      )
    };
    // Six fusion dispatches, up to six unprojection nodes, and two for a nonempty point query.
    this.estimatedCommandNodeCount = 12 + (hasPointRows ? 2 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    // An empty query may end at its buffer boundary because it never binds a backing row.
    validateGraphViewsBelongToGraph(this.id, graph, this.emptyQueryViews);
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    const {pixelCount, scratch} = this.plan;
    for (const [name, bytes] of [
      ['fusion scratch', scratch.wordCount * 4],
      ['unprojected point scratch', pixelCount * 12],
      ['pixel validity scratch', pixelCount * 4]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        name,
        bytes,
        'reduce dimensions or featureCount'
      );
      validateMaximumCount(
        this.id,
        `${name} byte length`,
        bytes,
        graph.device.limits.maxBufferSize,
        'maxBufferSize'
      );
    }
    const bindingCount =
      6 + Number(this.plan.occupancy !== undefined) + Number(this.plan.pixelWeights !== undefined);
    validateMaximumCount(
      this.id,
      'accumulation storage bindings',
      bindingCount,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    if (this.plan.pointQuery && this.plan.pointQuery.positions.length > 0) {
      validateMaximumCount(
        this.id,
        'pointQuery storage bindings',
        7 + Number(this.plan.occupancy !== undefined),
        graph.device.limits.maxStorageBuffersPerShaderStage,
        'maxStorageBuffersPerShaderStage'
      );
    }
    return getSemanticVoxelFusionNodes(graph, this.plan);
  }
}
