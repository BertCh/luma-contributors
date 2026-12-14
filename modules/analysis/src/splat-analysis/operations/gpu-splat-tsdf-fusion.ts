// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatDepthRasterPort} from './gpu-splat-depth';
import {
  getSplatTSDFFusionNodes,
  SPLAT_TSDF_MINIMUM_NORMAL,
  SPLAT_TSDF_PARAMETER_WORDS,
  SPLAT_TSDF_PREPARED_PARAMETER_WORDS,
  type SplatTSDFFusionNodeProps
} from './gpu-splat-tsdf-fusion-nodes';
import {
  getGPUSplatCameraParameterValues,
  validateSplatImageSize,
  type GPUSplatCamera
} from './splat-camera';
import {createSplatInputStatusReader} from './splat-frame-port';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from './splat-limits';
import {validateSplatWritableStatus} from './splat-scene';
import {validateSplatVoxelGrid, type GPUSplatVoxelGrid} from './splat-voxel-grid';

const IDENTIFIER = 'gpu-splat-tsdf-fusion';
const STATUS_FIELDS = [
  'count',
  'nonfiniteDepthCount',
  'candidateOverflow',
  'invalidParameters',
  'precisionCullCount',
  'complete'
] as const;
const OBSERVATION_STATUS_FIELDS = ['overflow', 'candidateOverflow', 'complete'] as const;
const OBSERVATION_LOSS_FIELDS = [...OBSERVATION_STATUS_FIELDS, 'precisionCullCount'] as const;

/** Float32 words in a TSDF settings view. The shared camera uses a separate view. */
export const GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH = SPLAT_TSDF_PARAMETER_WORDS;

/** Per-view values to encode with {@link getGPUSplatTSDFFusionParameterValues}. */
export type GPUSplatTSDFFusionSettings = {
  /** Signed-distance truncation band, in scene units. Positive normal float32. */
  truncation: number;
  /** Upper bound on the stored accumulated weight. Positive normal float32. */
  maximumWeight: number;
};

/**
 * Packs truncation, maximumWeight, grid origin xyz and cellSize for a float32 GPUParameterBuffer.
 * Keep the grid affine fixed while accumulating.
 */
export function getGPUSplatTSDFFusionParameterValues(
  settings: GPUSplatTSDFFusionSettings,
  grid: GPUSplatVoxelGrid
): Float32Array {
  validateSplatVoxelGrid(IDENTIFIER, grid);
  return packParameters(IDENTIFIER, settings, grid);
}

function packParameters(
  id: string,
  {truncation, maximumWeight}: GPUSplatTSDFFusionSettings,
  grid: GPUSplatVoxelGrid
): Float32Array {
  validateFiniteNumber(id, 'truncation', truncation, SPLAT_TSDF_MINIMUM_NORMAL);
  validateFiniteNumber(id, 'maximumWeight', maximumWeight, SPLAT_TSDF_MINIMUM_NORMAL);
  return new Float32Array([truncation, maximumWeight, ...grid.origin, grid.cellSize]);
}

/** Raster loss evidence. Every supplied status map must carry its projection precision count. */
export type GPUSplatTSDFFusionObservationStatus = Partial<
  Pick<GPUBoundedResultStatusPort, (typeof OBSERVATION_STATUS_FIELDS)[number]>
> & {precisionCullCount: GPUStatusScalar};

/**
 * TSDF diagnostics, one packed uint32 word per view. A nonzero `overflow` or
 * `candidateOverflow` from the depth or weight producer sets `candidateOverflow`.
 * `precisionCullCount` separately reports the sum of distinct depth and weight precision counts.
 * `complete` certifies this submission's integration only.
 */
export type GPUSplatTSDFFusionStatus = Required<
  Pick<GPUBoundedResultStatusPort, 'candidateOverflow' | 'complete'>
> & {
  /** Number of voxels integrated in this submission. */
  count: GPUStatusScalar;
  /** Number of voxel lookups that found a nonfinite depth under nonzero validity. */
  nonfiniteDepthCount: GPUStatusScalar;
  /** One when invalid live fusion settings suppress both reset and integration. */
  invalidParameters: GPUStatusScalar;
  /** Optional sum of upstream precision counts, saturated at the uint32 maximum. */
  precisionCullCount?: GPUStatusScalar;
};

/** In-place voxel fields and diagnostics owned by the caller. */
export type GPUSplatTSDFFusionOutput = {
  /** Normalized signed distances in [-1, 1], packed x first, then y, then z. */
  distances: GraphDataView<'float32'>;
  /** Accumulated observation weights, packed in the same order. Zero means unobserved. */
  weights: GraphDataView<'float32'>;
  /** Diagnostics overwritten on every submission. */
  status: GPUSplatTSDFFusionStatus;
};

/** One depth raster and the in-place volume it updates. */
export type GPUSplatTSDFFusionProps = GPUSplatTSDFFusionSettings & {
  /** Optional node and resource ID prefix. Use a distinct ID for each instance in a graph. */
  id?: string;
  /** Optional packed float32 observation weight per pixel. Omit for unit weights. */
  pixelWeights?: GraphDataView<'float32'>;
  /** Upstream status of pixelWeights. Pass GPUSplatCoverage.status for coverage weights. */
  weightStatus?: GPUSplatTSDFFusionObservationStatus;
  /** Local Cartesian voxel grid, whose origin is the minimum corner. */
  grid: GPUSplatVoxelGrid;
  /** Optional runtime settings packed by getGPUSplatTSDFFusionParameterValues. */
  parameters?: GraphDataView<'float32'>;
  /** Local Cartesian coordinates in native scene units. */
  spatialContext?: GPUSpatialContext;
  /** With valid fusion settings, clear distances to 1 and weights to 0 before fusion. */
  reset?: boolean;
  /** The caller-owned grid and status to write. */
  output: GPUSplatTSDFFusionOutput;
} & (
    | {
        /** A GPUSplatDepth product, including camera, dimensions, validity and loss evidence. */
        depthRaster: GPUSplatDepthRasterPort;
        depth?: never;
        validity?: never;
        depthKind?: never;
        depthStatus?: never;
        width?: never;
        height?: never;
        camera?: never;
        cameraKind?: never;
        cameraParameters?: never;
      }
    | ({
        depthRaster?: never;
        /** Raster columns. */
        width: number;
        /** Raster rows, with row zero at the top. */
        height: number;
        /** Packed row-major float32 camera-z samples. */
        depth: GraphDataView<'float32'>;
        /** Packed row-major uint32 raster. Nonzero permits the corresponding depth sample. */
        validity: GraphDataView<'uint32'>;
        /** Depth convention. Fusion accepts camera z. Range is rejected at construction. */
        depthKind: 'z' | 'range';
        /** Optional upstream loss evidence for the raw depth raster. */
        depthStatus?: GPUSplatTSDFFusionObservationStatus;
      } & (
        | {
            /** World-to-camera transform and intrinsics, packed into a graph-owned view. */
            camera: GPUSplatCamera;
            cameraKind?: never;
            cameraParameters?: never;
          }
        | {
            camera?: never;
            /** Projection used by the shared camera view. */
            cameraKind: 'perspective' | 'orthographic';
            /** Shared live 24-word camera view from getGPUSplatCameraParameterValues. */
            cameraParameters: GraphDataView<'float32'>;
          }
      ))
  );

/**
 * Fuses one camera-z depth raster into a float32 truncated signed distance field. Each voxel centre
 * projects to the nearest pixel centre (floor of the pixel coordinates, ties toward larger
 * indices). For signed distance sdf = depth - voxelCameraZ, skip sdf < -truncation. Otherwise
 * set sample = clamp(sdf / truncation, -1, 1), D = (W * D + w * sample) / (W + w) and
 * W = min(W + w, maximumWeight). Positive distance is toward the camera. The cap applies after
 * averaging, so observations can still influence saturated voxels.
 *
 * Per-frame: cameraParameters and the six settings words in parameters, the depth and validity
 * rasters, pixelWeights, depth and weight producer status, and both voxel fields. Omitted
 * parameter views use graph-owned uploads of the respective literals. Keep the grid affine
 * fixed while accumulating a volume. Compile-time: id, camera kind, depth convention, width,
 * height, grid.dimensions, spatialContext, reset and which views are bound. Reset clears the
 * grid with valid fusion settings, including runs where an incomplete raster skips fusion.
 * Initialize a persistent volume once and disable reset during accumulation.
 *
 * GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds image coordinates and addressing.
 * GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS (8192) keeps voxel-centre indices exact in float32.
 * GPU_SPLAT_MAXIMUM_VOXEL_CELLS (33,554,432) keeps each voxel field and flag buffer within
 * 128 MiB. Every bound view and scratch buffer must also fit the device's storage-binding limit.
 *
 * Zero validity masks the pixel before reading depth. Nonfinite depths under nonzero validity
 * increment nonfiniteDepthCount per voxel lookup, including repeated lookups of the same pixel.
 * Nonpositive measured perspective z is skipped even when the raster marks it valid. Signed
 * orthographic depths are accepted. Range depth rasters are rejected at construction. Pixels
 * outside the image and nonpositive, subnormal or nonfinite observation weights make no
 * contribution. Zero-weight voxels ignore their old distances. Negative or nonfinite accumulated
 * weights and occupied voxels with distances outside [-1, 1] or nonfinite distances are skipped.
 * Count records the number of integrated voxels. Depth descriptors carry producer loss by
 * identity. Supply depthStatus for raw views and weightStatus for upstream pixelWeights.
 * Either incomplete input skips pixel reads and writes zero counts. candidateOverflow is one
 * for a reported upstream capacity loss. A nonzero upstream precisionCullCount or a zero
 * upstream complete also rejects integration. invalidParameters is one when a live truncation,
 * maximumWeight or cell size is outside the positive normal float32 range, or when a live
 * grid origin is nonfinite. Invalid settings leave both voxel fields untouched.
 * complete is one when this submission processes its observation under the documented skip
 * rules without upstream loss, invalid settings or nonfinite depths under nonzero validity.
 * All status words are rewritten every run. complete certifies only this submission.
 *
 * Use a local origin and GPUSplatTransform to keep large scene offsets out of float32 arithmetic.
 * This is projective distance, with no Euclidean distance correction, interpolation, colour
 * fusion, chunked raster input or mesh generation. Perspective voxels require positive normal
 * camera z. Perspective recovery is limited to an exact float32 scene centre when the split
 * depth cancels to zero. Rebase near the camera if rounding loses voxels at the camera plane.
 * Camera near/far constrain depth rendering and do not clip voxel integration.
 */
export class GPUSplatTSDFFusion implements GPUCommandNodeProducer {
  /** Node and resource ID prefix. */
  readonly id: string;
  /** Effective native planar spatial context. */
  readonly spatialContext: GPUSpatialContext;
  /** Upper bound on command nodes, including two hierarchical flag reductions. */
  readonly estimatedCommandNodeCount: number;

  private readonly configuration: SplatTSDFFusionNodeProps;
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly statusViews: readonly (GraphDataView | undefined)[];

  /** Validates and captures the grid, raster shape, frame defaults and port identities. */
  constructor(sourceProps: GPUSplatTSDFFusionProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'depthRaster',
      'width',
      'height',
      'grid',
      'camera',
      'cameraKind',
      'cameraParameters',
      'truncation',
      'maximumWeight',
      'parameters',
      'depth',
      'validity',
      'depthKind',
      'depthStatus',
      'pixelWeights',
      'weightStatus',
      'spatialContext',
      'reset',
      'output'
    ]);
    const {id = IDENTIFIER, pixelWeights, weightStatus, parameters, reset} = props;
    validateRequirement(
      id,
      props.depthRaster === undefined || props.depthStatus === undefined,
      'depthStatus cannot be supplied with depthRaster; use depthRaster.status'
    );
    this.id = id;
    this.spatialContext = snapshotConstructionSpatialContext(
      resolveGPUSpatialContext(id, props.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native']
      })
    );
    type RasterFields =
      | 'width'
      | 'height'
      | 'depth'
      | 'validity'
      | 'depthKind'
      | 'cameraKind'
      | 'cameraParameters';
    type RawDepthFields = Readonly<
      Pick<
        Extract<GPUSplatTSDFFusionProps, {depthRaster?: never}>,
        keyof Pick<typeof props, RasterFields>
      >
    >;
    // The raw branch of the input requires dimensions and views that are optional on the port branch.
    const raster =
      props.depthRaster === undefined
        ? {...(props as RawDepthFields), status: props.depthStatus}
        : captureConstructionFields(props.depthRaster, [
            'width',
            'height',
            'depth',
            'validity',
            'depthKind',
            'cameraKind',
            'cameraParameters',
            'status'
          ]);
    const {width, height, depth, validity, depthKind, cameraParameters} = raster;
    validateSplatImageSize(id, width, height);
    validateRequirement(id, depthKind === 'z', "depthKind must be 'z' for TSDF fusion");
    const cameraKind = props.camera?.kind ?? raster.cameraKind;
    validateRequirement(
      id,
      cameraKind === 'perspective' || cameraKind === 'orthographic',
      props.camera
        ? "camera.kind must be 'perspective' or 'orthographic'"
        : "cameraKind must be 'perspective' or 'orthographic'"
    );
    const initialCamera = props.camera && getGPUSplatCameraParameterValues(props.camera, id);
    if (initialCamera) {
      validateRequirement(
        id,
        cameraParameters === undefined,
        'supply either camera or cameraParameters'
      );
    } else {
      validateRequirement(id, cameraParameters != null, 'cameraParameters must be given');
      validateSinglePackedView(cameraParameters, ['float32'], `${id} cameraParameters`);
      validateViewLength(
        id,
        'cameraParameters',
        cameraParameters,
        GPU_SPLAT_CAMERA_PARAMETER_LENGTH
      );
    }
    const cameraSource = initialCamera ?? cameraParameters;
    validateRequirement(id, cameraSource != null, 'camera or cameraParameters must be given');
    validateRequirement(
      id,
      !weightStatus || pixelWeights !== undefined,
      'weightStatus requires pixelWeights'
    );
    const depthStatusPath = props.depthRaster === undefined ? 'depthStatus' : 'depthRaster.status';
    const readStatus = createSplatInputStatusReader(id);
    const depthStatus = readStatus(depthStatusPath, raster.status, OBSERVATION_LOSS_FIELDS);
    const weightStatusSnapshot = readStatus('weightStatus', weightStatus, OBSERVATION_LOSS_FIELDS);
    validateRequirement(
      id,
      (props.depthRaster === undefined && raster.status === undefined) ||
        depthStatus.precisionCullCount !== undefined,
      `${depthStatusPath}.precisionCullCount must be given`
    );
    validateRequirement(
      id,
      weightStatus === undefined || weightStatusSnapshot.precisionCullCount !== undefined,
      'weightStatus.precisionCullCount must be given'
    );
    const upstreamStatus = [
      [depthStatusPath, depthStatus],
      ['weightStatus', weightStatusSnapshot]
    ] as const;
    const observationStatus = upstreamStatus.flatMap(([name, snapshot]) =>
      OBSERVATION_STATUS_FIELDS.flatMap(field => {
        const view = snapshot[field];
        return view === undefined
          ? []
          : [{path: `${name}.${field}`, view, capacityLoss: field !== 'complete'}];
      })
    );
    const precisionStatus = upstreamStatus.flatMap(([path, {precisionCullCount}]) =>
      precisionCullCount ? [{path: `${path}.precisionCullCount`, view: precisionCullCount}] : []
    );
    const precisionCounts = [...new Set(precisionStatus.map(({view}) => view))];
    const statusViews = Object.fromEntries(
      upstreamStatus.flatMap(([path, snapshot]) =>
        Object.entries(snapshot).map(([field, view]) => [`${path}.${field}`, view] as const)
      )
    );
    validateRequirement(
      id,
      props.depthRaster === undefined || depthStatus.candidateOverflow !== undefined,
      'depthRaster.status.candidateOverflow must be given'
    );
    validateRequirement(id, props.grid != null, 'grid must be given');
    const gridFields = captureConstructionFields(props.grid, ['origin', 'cellSize', 'dimensions']);
    const grid: GPUSplatVoxelGrid = {
      ...gridFields,
      origin: gridFields.origin && [...gridFields.origin],
      dimensions: gridFields.dimensions && [...gridFields.dimensions]
    };
    const cellCount = validateSplatVoxelGrid(id, grid);
    const initialValues = packParameters(id, props, grid);
    validateRequirement(
      id,
      reset === undefined || typeof reset === 'boolean',
      'reset must be a boolean'
    );

    validateRequirement(id, props.output != null, 'output must be given');
    const {
      distances,
      weights,
      status: suppliedStatus
    } = captureConstructionFields(props.output, ['distances', 'weights', 'status']);
    validateSplatWritableStatus(id, suppliedStatus, STATUS_FIELDS);
    const status = captureConstructionFields(suppliedStatus, STATUS_FIELDS);
    const inputs = {depth, validity, pixelWeights, parameters, cameraParameters};
    const lossViews = Object.fromEntries(
      [...observationStatus, ...precisionStatus].map(({path, view}) => [path, view])
    );
    const statusOutputs = Object.fromEntries(
      STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]])
    );
    const outputs = {
      'output.distances': distances,
      'output.weights': weights,
      ...statusOutputs
    };
    const pixelCount = width * height;
    for (const [name, view, format, length] of [
      ['depth', depth, 'float32', pixelCount],
      ['validity', validity, 'uint32', pixelCount],
      ['output.distances', distances, 'float32', cellCount],
      ['output.weights', weights, 'float32', cellCount],
      ...(pixelWeights === undefined
        ? []
        : ([['pixelWeights', pixelWeights, 'float32', pixelCount]] as const)),
      ...(parameters === undefined
        ? []
        : ([
            ['parameters', parameters, 'float32', GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH]
          ] as const))
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    for (const [name, view] of Object.entries(statusOutputs)) {
      if (name === 'output.status.precisionCullCount' && view === undefined) continue;
      validateRequirement(id, view != null, `${name} must be given`);
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateViewLength(id, name, view, 1);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, {...inputs, ...statusViews});
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.distances': distances,
      'output.weights': weights
    });
    validateDisjointWritableViews(id, {
      'output.status.nonfiniteDepthCount': status.nonfiniteDepthCount,
      'output.status.complete': status.complete
    });
    this.bindingViews = {...inputs, ...lossViews, ...outputs};
    this.statusViews = Object.values(statusViews);
    this.configuration = {
      ...inputs,
      id,
      width,
      height,
      dimensions: grid.dimensions,
      cameraKind,
      cameraSource,
      observationStatus,
      precisionCounts,
      reset,
      cellCount,
      initialValues,
      output: {distances, weights, status}
    };

    // GPUReduction emits at least one 256-row level and a final publish node for each flag.
    const reductionNodes = Math.max(1, Math.ceil(Math.log2(cellCount) / 8)) + 1;
    this.estimatedCommandNodeCount =
      4 +
      2 * reductionNodes +
      (reset ? 2 : 0) +
      (parameters ? 0 : 1) +
      (initialCamera ? 1 : 0) +
      Number(precisionCounts.length > 0 || status.precisionCullCount !== undefined);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Preflights storage, then declares parameter preparation, optional reset, fusion and status. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration} = this;
    validateGraphViewsBelongToGraph(id, graph, this.statusViews);
    validateGraphChunkBindingRanges(graph, id, this.bindingViews);
    validateMaximumCount(
      id,
      'integration storage binding count',
      configuration.pixelWeights ? 8 : 7,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'device maxStorageBuffersPerShaderStage'
    );
    for (const [name, bytes] of [
      ['voxel flag scratch', configuration.cellCount * Uint32Array.BYTES_PER_ELEMENT],
      [
        'prepared parameter scratch',
        SPLAT_TSDF_PREPARED_PARAMETER_WORDS * Float32Array.BYTES_PER_ELEMENT
      ],
      ...(configuration.cameraSource instanceof Float32Array
        ? ([['camera parameter scratch', configuration.cameraSource.byteLength]] as const)
        : []),
      ...(configuration.parameters
        ? []
        : ([['parameter scratch', configuration.initialValues.byteLength]] as const))
    ] as const) {
      validateCapacity(
        id,
        `${name} allocation byteLength`,
        bytes,
        1,
        graph.device.limits.maxBufferSize
      );
      validateGPUStorageBindingByteLength(graph.device, id, name, bytes, 'reduce grid.dimensions');
    }
    return getSplatTSDFFusionNodes(graph, configuration);
  }
}
