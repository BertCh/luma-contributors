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
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../../analysis-core/contracts/camera-geometry';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  isGraphDataView,
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import type {GPUVolumeVoxelizationGrid} from '../voxelization-parameters';
import {
  captureDepthTSDFGrid,
  DEPTH_TSDF_ID,
  GPU_DEPTH_TSDF_FUSION_PARAMETER_LENGTH,
  GPU_DEPTH_TSDF_MAXIMUM_PIXELS,
  MAXIMUM_IMAGE_AXIS,
  packDepthTSDFIntrinsics,
  packDepthTSDFPose,
  packDepthTSDFSettings,
  resolveDepthTSDFSpatialContext,
  validateDepthTSDFView,
  type GPUDepthTSDFFusionSettings
} from './depth-tsdf-fusion-parameters';
import {
  createDepthTSDFFusionNodes,
  DEPTH_TSDF_COUNTER_COUNT,
  DEPTH_TSDF_PREPARED_LENGTH,
  type DepthTSDFFusionConfiguration
} from './depth-tsdf-fusion-kernels';

const STATUS_FIELDS = [
  'count',
  'invalidCount',
  'invalidParameters',
  'inputIncomplete',
  'complete'
] as const;

export type GPUDepthTSDFFusionStatus = Pick<GPUCardinalityPort, 'count'> &
  Required<GPUCompletenessStatusPort & GPUInvalidStatusPort> & {
    /** One when the live pose, intrinsics, grid placement or fusion settings are unusable. */
    invalidParameters: GPUStatusScalar;
    /** One when the optional upstream depth certificate contains any value other than one. */
    inputIncomplete: GPUStatusScalar;
  };

export type GPUDepthTSDFFusionOutput = {
  /** Persistent normalized float32 TSDF in [-1, 1], packed X, then Y, then Z. */
  distances: GraphDataView<'float32'>;
  /** Persistent geometric weights. Zero marks unobserved cells. */
  weights: GraphDataView<'float32'>;
  /** Fully rewritten each run. One for a usable observed distance and weight. */
  validity: GraphDataView<'uint32'>;
  /** Optional persistent float32x4 rows [linear red, green, blue, colour weight]. */
  color?: GraphDataView<'float32x4'>;
  /** Five one-row uint32 destinations, rewritten each run. */
  status: GPUDepthTSDFFusionStatus;
};

export type GPUDepthTSDFFusionProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  /** The same cubic, minimum-corner placement and x-fastest packing used by volume voxelization. */
  grid: GPUVolumeVoxelizationGrid;
  /** Shape of the calibrated sensor image, with row zero at the top. */
  image: Pick<GPURasterMetadata, 'width' | 'height'>;
  /** Shared camera-to-world row-major [R | t], supplied as 12 float32 GPU or host words. */
  cameraToWorld: GraphDataView<'float32'> | ArrayLike<number>;
  /**
   * Shared zero-skew [fx, fy, cx, cy] record, supplied as four float32 GPU or host words.
   * The top-left pixel centre is (0, 0).
   */
  intrinsics: GraphDataView<'float32'> | ArrayLike<number>;
  /** Packed linear RGB in [0, 1], aligned to the depth or range image. Supply with output.color. */
  color?: GraphDataView<'float32x3'>;
  /** Optional one-row uint32 upstream certificate. A supplied word must equal one to integrate or reset. */
  inputComplete?: GPUStatusScalar;
  /** Clear persistent state before integrating a usable frame. Defaults to false. */
  reset?: boolean;
  output: GPUDepthTSDFFusionOutput;
} & (
  | (GPUDepthTSDFFusionSettings & {parameters?: never})
  | {parameters: GraphDataView<'float32'>; truncation?: never; maximumWeight?: never}
) &
  (
    | {
        /** Axial camera Z in metres after band calibration. */
        depth: GPURasterBufferBand<'float32'>;
        range?: never;
      }
    | {
        /** Euclidean camera range in metres after band calibration. */
        range: GPURasterBufferBand<'float32'>;
        depth?: never;
      }
  );

/**
 * Fuses one pinhole observation per submission in a local Cartesian metre frame. Each invocation
 * owns one voxel and samples the nearest pixel, with ties toward larger pixel indices.
 * Range input is converted to camera Z on the ray through that pixel's centre. A voxel at z
 * contributes clamp((measuredZ - z) / truncation, -1, 1) unless it is more than truncation behind
 * the measurement. Positives face the camera. The new sample gets unit weight. The average uses
 * the prior weight and then caps the stored sum, so a saturated voxel still responds to new data.
 * Colour uses its own running weight and integrates only inside the inclusive truncation band.
 * Missing or out-of-range RGB leaves the colour state untouched.
 *
 * Initialize imported weights and colour weights to zero, or run a reset submission. Reset sets
 * distances to +1 and both weights and RGB to zero before the frame update. Use a local origin
 * for float32 precision. Keep grid placement and truncation fixed while accumulating. Skipped
 * voxels retain their persistent data. Zero depth validity, raw NaN and the raw nodata sentinel
 * mean missing evidence.
 *
 * count records accepted voxel updates. invalidCount counts rejected voxel lookups with malformed
 * unmasked depth, or invalid prior geometry on a would-be update. Multiple lookups of one pixel
 * are counted independently. An out-of-frame, behind-camera or occluded voxel is an ordinary skip.
 * complete certifies a clean update for this submission. Unusable live parameters or a supplied
 * certificate other than one leave persistent state untouched and clear complete. Validity is always
 * regenerated from persistent geometry. Unknown parts of the volume have zero validity.
 *
 * The axial update overlaps GPUSplatTSDFFusion. This contributor uses camera-to-world,
 * integer-centred pinholes, GPU voxel placement, and unit observation weights. It adds band
 * calibration, range and colour fusion. GPUSplatTSDFFusion uses world-to-camera and edge-origin
 * pinholes and accepts splat raster products, orthographic cameras and per-pixel weights.
 * On reset with an incomplete observation, raster fusion preserves state and splat fusion clears it.
 *
 * Per-frame: all view contents, including separate pose, pinhole, grid and fusion-settings
 * records. Host records and settings are uploaded as construction defaults.
 * Compile-time: id, spatialContext, dimensions, raster shape and metadata, depth or range port, reset,
 * presence of colour and other optional ports, and view identities and shapes.
 */
export class GPUDepthTSDFFusion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly cellCount: number;
  private readonly configuration: DepthTSDFFusionConfiguration;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(sourceProps: GPUDepthTSDFFusionProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'spatialContext',
      'grid',
      'image',
      'depth',
      'range',
      'color',
      'inputComplete',
      'reset',
      'output',
      'parameters',
      'cameraToWorld',
      'intrinsics',
      'truncation',
      'maximumWeight'
    ]);
    const {id = DEPTH_TSDF_ID, image, color, inputComplete, reset = false} = props;
    this.id = id;
    this.spatialContext = resolveDepthTSDFSpatialContext(id, props.spatialContext);
    const {grid, cellCount} = captureDepthTSDFGrid(id, props.grid);
    this.cellCount = cellCount;
    validateRequirement(id, image != null, 'image must declare width and height');
    const {width, height} = captureConstructionFields(image, ['width', 'height']);
    validateCapacity(id, 'image.width', width, 1, MAXIMUM_IMAGE_AXIS);
    validateCapacity(id, 'image.height', height, 1, MAXIMUM_IMAGE_AXIS);
    const pixelCount = width * height;
    validateMaximumCount(
      id,
      'image.width * image.height',
      pixelCount,
      GPU_DEPTH_TSDF_MAXIMUM_PIXELS
    );
    validateRequirement(id, typeof reset === 'boolean', 'reset must be a boolean');

    validateRequirement(
      id,
      !('depthKind' in sourceProps),
      'depthKind is unsupported; use the depth port for axial Z or the range port for ray length'
    );
    validateRequirement(
      id,
      (props.depth != null) !== (props.range != null),
      'exactly one of depth or range must be a packed float32 raster buffer band'
    );
    const rangeInput = props.range != null;
    const bandName = rangeInput ? 'range' : 'depth';
    const band = captureConstructionFields(props.range ?? props.depth!, [
      'id',
      'format',
      'storage',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(id, band.format === 'float32', `${bandName}.format must be float32`);
    validateRequirement(
      id,
      typeof band.id === 'string' && band.id.length > 0,
      `${bandName}.id must be nonempty`
    );
    validateRequirement(
      id,
      band.storage?.kind === 'buffer',
      `${bandName}.storage.kind must be buffer`
    );
    const {values: depthValues} = captureConstructionFields(band.storage, ['values']);
    const {validity: depthValidity, scale = 1, offset = 0, noDataValue} = band;
    validateDepthTSDFView(id, `${bandName}.storage.values`, depthValues, 'float32', pixelCount);
    if (depthValidity !== undefined) {
      validateDepthTSDFView(id, `${bandName}.validity`, depthValidity, 'uint32', pixelCount);
    }
    validateFiniteNumber(id, `${bandName}.scale`, scale);
    validateFiniteNumber(id, `${bandName}.offset`, offset);
    if (noDataValue !== undefined && !Number.isNaN(noDataValue)) {
      validateFiniteNumber(id, `${bandName}.noDataValue`, noDataValue);
    }
    const hasFiniteNoData = noDataValue !== undefined && !Number.isNaN(noDataValue);
    const bandParameters = new Float32Array([
      scale,
      offset,
      Number(hasFiniteNoData),
      hasFiniteNoData ? noDataValue : 0
    ]);
    if (color !== undefined) validateDepthTSDFView(id, 'color', color, 'float32x3', pixelCount);
    if (inputComplete !== undefined) {
      validateDepthTSDFView(id, 'inputComplete', inputComplete, 'uint32', 1);
    }

    const {cameraToWorld, intrinsics, parameters, truncation, maximumWeight} = props;
    if (parameters !== undefined) {
      validateRequirement(
        id,
        truncation === undefined && maximumWeight === undefined,
        'parameters must be supplied without truncation or maximumWeight'
      );
      validateDepthTSDFView(
        id,
        'parameters',
        parameters,
        'float32',
        GPU_DEPTH_TSDF_FUSION_PARAMETER_LENGTH
      );
    }
    const pose = isGraphDataView(cameraToWorld)
      ? cameraToWorld
      : packDepthTSDFPose(id, cameraToWorld);
    const pinhole = isGraphDataView(intrinsics)
      ? intrinsics
      : packDepthTSDFIntrinsics(id, intrinsics);
    if (isGraphDataView(pose)) {
      validateDepthTSDFView(id, 'cameraToWorld', pose, 'float32', GPU_POSE_RECORD_LAYOUT.wordCount);
    }
    if (isGraphDataView(pinhole)) {
      validateDepthTSDFView(
        id,
        'intrinsics',
        pinhole,
        'float32',
        GPU_PINHOLE_RECORD_LAYOUT.wordCount
      );
    }
    const frame = {
      cameraToWorld: pose,
      intrinsics: pinhole,
      settings:
        parameters ??
        packDepthTSDFSettings(id, {truncation: truncation!, maximumWeight: maximumWeight!})
    };

    validateRequirement(id, props.output != null, 'output must be given');
    const {
      distances,
      weights,
      validity,
      color: colorState,
      status
    } = captureConstructionFields(props.output, [
      'distances',
      'weights',
      'validity',
      'color',
      'status'
    ]);
    validateDepthTSDFView(id, 'output.distances', distances, 'float32', cellCount);
    validateDepthTSDFView(id, 'output.weights', weights, 'float32', cellCount);
    validateDepthTSDFView(id, 'output.validity', validity, 'uint32', cellCount);
    validateRequirement(
      id,
      (color !== undefined) === (colorState !== undefined),
      'color and output.color must be supplied together'
    );
    if (colorState !== undefined)
      validateDepthTSDFView(id, 'output.color', colorState, 'float32x4', cellCount);
    const state = {
      'output.distances': distances,
      'output.weights': weights,
      'output.color': colorState
    };
    for (const [path, view] of Object.entries(state)) {
      validateRequirement(
        id,
        !view?.buffer.transient,
        `${path} must use an imported nontransient buffer for replay`
      );
    }

    validateRequirement(id, status != null, 'output.status must provide five one-row uint32 views');
    const outputStatus = captureWritableStatusFields(id, status, STATUS_FIELDS);
    const statusOutputs = Object.fromEntries(
      STATUS_FIELDS.map(name => [`output.status.${name}`, outputStatus[name]])
    );
    for (const [path, view] of Object.entries(statusOutputs)) {
      validateDepthTSDFView(id, path, view, 'uint32', 1);
    }
    const inputs = {
      'grid.parameters': grid.parameters,
      [`${bandName}.storage.values`]: depthValues,
      [`${bandName}.validity`]: depthValidity,
      color,
      inputComplete,
      cameraToWorld: isGraphDataView(frame.cameraToWorld) ? frame.cameraToWorld : undefined,
      intrinsics: isGraphDataView(frame.intrinsics) ? frame.intrinsics : undefined,
      parameters
    };
    const outputs = {...state, 'output.validity': validity, ...statusOutputs};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, state);
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.validity': validity},
      {
        'output.distances': distances,
        'output.weights': weights
      }
    );
    validateDisjointWritableViews(id, statusOutputs);
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {
        'output.status.invalidParameters': outputStatus.invalidParameters,
        'output.status.inputIncomplete': outputStatus.inputIncomplete,
        'output.status.complete': outputStatus.complete
      },
      {'output.status.invalidCount': outputStatus.invalidCount}
    );
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.configuration = {
      width,
      height,
      cellCount,
      grid,
      depthValues,
      depthValidity,
      rangeInput,
      color,
      inputComplete,
      reset,
      frame,
      bandParameters,
      output: {distances, weights, validity, color: colorState, status: outputStatus}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration} = this;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRasterStorageBindings(graph, id, this.views, {
      'frame settings': GPU_DEPTH_TSDF_FUSION_PARAMETER_LENGTH * 4,
      'pinhole defaults': GPU_PINHOLE_RECORD_LAYOUT.wordCount * 4,
      'pose defaults': GPU_POSE_RECORD_LAYOUT.wordCount * 4,
      'band metadata': 16,
      'prepared settings': DEPTH_TSDF_PREPARED_LENGTH * 4,
      'update and invalid counts': DEPTH_TSDF_COUNTER_COUNT * 4
    });
    validateMaximumCount(
      id,
      'fusion storage bindings',
      Math.max(
        6 + Number(Boolean(configuration.inputComplete)),
        5 + Number(Boolean(configuration.depthValidity)) + (configuration.color ? 2 : 0)
      ),
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'device maxStorageBuffersPerShaderStage'
    );
    return createDepthTSDFFusionNodes(graph, id, configuration);
  }
}
