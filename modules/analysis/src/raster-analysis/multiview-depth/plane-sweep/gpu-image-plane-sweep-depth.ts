// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createPlaneSweepNodes, getPlaneSweepScratchLayout} from './plane-sweep-nodes';
import {
  PLANE_SWEEP_EXTRINSIC_WORDS,
  PLANE_SWEEP_ID,
  PLANE_SWEEP_INTRINSIC_WORDS,
  PLANE_SWEEP_MAXIMUM_AXIS_LENGTH,
  PLANE_SWEEP_MAXIMUM_HYPOTHESIS_COUNT,
  PLANE_SWEEP_MAXIMUM_PLANE_COUNT,
  PLANE_SWEEP_MAXIMUM_SOURCE_PIXEL_COUNT,
  PLANE_SWEEP_MAXIMUM_VIEW_COUNT,
  PLANE_SWEEP_PARAMETER_WORDS,
  PLANE_SWEEP_POSITION_WORDS,
  PLANE_SWEEP_SOURCE_PIXEL_ORIGIN_WORDS,
  PLANE_SWEEP_WORD_BYTES
} from './plane-sweep-parameters';

export type GPUImagePlaneSweepDepthStatus = Required<
  GPUCompletenessStatusPort & GPUApproximationStatusPort
>;

/** Dense point rows in reference-grid order, with one row for every pixel. */
export type GPUImagePlaneSweepDepthPointsOutput = {
  /** Scene-frame XYZ in camera-translation units, or three NaNs when invalid. */
  positions: GraphDataView<'float32x3'>;
  /** Original row-major indices, including invalid points. 0xffffffff when the crop is out of bounds. */
  pixelRows: GraphDataView<'uint32'>;
  /** One for a selected depth inside the point numeric limits with in-bounds original lineage. */
  validity: GraphDataView<'uint32'>;
};

type PlaneSweepReferenceImageWindow<Origin> = {
  sourceWidth: number;
  sourceHeight: number;
  /** The per-frame crop origin [column, row], packed into two uint32 words. */
  sourcePixelOrigin: Origin;
};

export type GPUImagePlaneSweepDepthOutput = {
  /** Reference-camera Z in camera-translation units, or NaN for an unresolved pixel. */
  depth: GraphDataView<'float32'>;
  /** Zero-based depth hypothesis, or 0xffffffff for an unresolved pixel. */
  selectedPlane: GraphDataView<'uint32'>;
  /** Source views whose patch errors pass the threshold at the selected plane, or zero. */
  support: GraphDataView<'uint32'>;
  /** One minus the cost gap to the best eligible plane more than one index away. Zero without a rival, NaN when unresolved. */
  ambiguity: GraphDataView<'float32'>;
  /** One where a plane has enough photometric support, including ambiguous selections. */
  validity: GraphDataView<'uint32'>;
  /** Optional caller-owned scene points and source-pixel lineage from the same selected depths. */
  points?: GPUImagePlaneSweepDepthPointsOutput;
  /**
   * complete certifies the discrete sweep, including per-pixel no-data results. It is zero for
   * invalid parameters, indistinct float32 planes, unsupported camera numerics, insufficient
   * camera baselines or a failed input certificate. approximation is one on a complete sweep
   * because depth is discretized.
   */
  status: GPUImagePlaneSweepDepthStatus;
};

export type GPUImagePlaneSweepDepthProps = {
  id?: string;
  device: Device;
  /** Native planar coordinates in a local Cartesian camera frame. Defaults to planar/native. */
  spatialContext?: GPUSpatialContext;
  /** All views share these dimensions, with pixel centers at integer (column, row). */
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  /**
   * Original reference image and the grid's upper-left pixel in it, for point lineage.
   * When omitted, the reference grid is the original image. Intrinsics always describe the
   * supplied views in grid-local pixels. For a crop, subtract the crop origin from each principal point.
   */
  referenceImageWindow?: PlaneSweepReferenceImageWindow<GraphDataView<'uint32'>>;
  /** Includes the reference image at view zero. */
  viewCount: number;
  /** Number of uniformly spaced reference-camera Z hypotheses, including both endpoints. */
  planeCount: number;
  /** Minimum agreeing source views. Defaults to two when available, otherwise one. */
  minimumSupport?: number;
  /** One normalized luminance band, packed view-major then row-major. validity is the image mask. */
  image: GPURasterBufferBand<'float32'>;
  /** Packed row-major [viewCount, 3, 3] pinhole calibration matrices with optional skew. */
  intrinsics: GraphDataView<'float32'>;
  /** Packed row-major [viewCount, 3, 4] world-to-camera rigid transforms (OpenCV axes). */
  extrinsics: GraphDataView<'float32'>;
  /** Three words from getGPUImagePlaneSweepDepthParameterValues. The range must yield distinct float32 planes. */
  parameters: GraphDataView<'float32'>;
  /** Optional reference-grid axial depth in the same units as the sweep. Used only for score/support ties. */
  prior?: GPURasterBufferBand<'float32'>;
  /** If present, the input certificate must be one for the sweep to publish a result. */
  inputStatus?: GPUCompletenessStatusPort;
  /** Caller-owned, reference-grid output views. */
  output: GPUImagePlaneSweepDepthOutput;
};

/**
 * Calibrated plane-sweep stereo on undistorted pinhole images. Camera-local depth is measured
 * along the reference camera's positive Z axis. A cropped 3×3 patch and bilinear reprojection
 * support each hypothesis. The lowest-cost agreeing source views determine its score.
 * Source coordinates within four scaled float32 epsilons of a pixel center snap before masking.
 *
 * The point pass accepts focal lengths in [2^-20, 2^24] pixels. It bounds principal point,
 * skew, pose translation components and axial depth in magnitude by 2^24. Outside this range
 * it publishes invalid points and retains available pixel lineage.
 *
 * Compile-time: device, spatialContext, grid, original image dimensions, viewCount, planeCount,
 * minimumSupport and view topology, including whether points are requested.
 * Per-frame: camera matrices, crop origin, image and prior samples and masks, parameters and input certificate.
 */
export class GPUImagePlaneSweepDepth implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: ReturnType<typeof resolvePlaneSweepProps>;

  constructor(props: GPUImagePlaneSweepDepthProps) {
    this.plan = resolvePlaneSweepProps(props);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.points ? 5 : 4;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const scratchLayout = getPlaneSweepScratchLayout(graph, this.plan);
    return createPlaneSweepNodes(graph, this.plan, scratchLayout);
  }
}

export function resolvePlaneSweepShape<Origin>(
  props: Pick<
    GPUImagePlaneSweepDepthProps,
    'id' | 'device' | 'grid' | 'viewCount' | 'planeCount' | 'minimumSupport' | 'spatialContext'
  > & {referenceImageWindow?: PlaneSweepReferenceImageWindow<Origin>}
) {
  const {
    id = PLANE_SWEEP_ID,
    device,
    grid,
    referenceImageWindow,
    viewCount,
    planeCount,
    spatialContext,
    minimumSupport = Math.min(2, viewCount - 1)
  } = captureConstructionFields(props, [
    'id',
    'device',
    'grid',
    'referenceImageWindow',
    'viewCount',
    'planeCount',
    'minimumSupport',
    'spatialContext'
  ]);
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU compute');
  validateRequirement(id, Boolean(grid), 'grid must supply width and height');
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, PLANE_SWEEP_MAXIMUM_AXIS_LENGTH);
  validateCapacity(id, 'grid.height', height, 1, PLANE_SWEEP_MAXIMUM_AXIS_LENGTH);
  validateCapacity(id, 'viewCount', viewCount, 2, PLANE_SWEEP_MAXIMUM_VIEW_COUNT);
  validateCapacity(id, 'planeCount', planeCount, 2, PLANE_SWEEP_MAXIMUM_PLANE_COUNT);
  validateCapacity(id, 'minimumSupport', minimumSupport, 1, viewCount - 1);
  const pixelCount = width * height;
  const hypothesisCount = pixelCount * planeCount;
  validateMaximumCount(
    id,
    'grid.width × grid.height × planeCount',
    hypothesisCount,
    PLANE_SWEEP_MAXIMUM_HYPOTHESIS_COUNT
  );
  return {
    id,
    device,
    width,
    height,
    viewCount,
    planeCount,
    minimumSupport,
    pixelCount,
    hypothesisCount,
    referenceImageWindow: resolveReferenceImageWindow(id, width, height, referenceImageWindow),
    spatialContext: resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    })
  };
}

function resolveReferenceImageWindow<Origin>(
  id: string,
  width: number,
  height: number,
  window: PlaneSweepReferenceImageWindow<Origin> | undefined
) {
  if (window === undefined) return undefined;
  validateRequirement(
    id,
    window !== null && typeof window === 'object',
    'referenceImageWindow must be an object with sourceWidth, sourceHeight and sourcePixelOrigin'
  );
  const {sourceWidth, sourceHeight, sourcePixelOrigin} = captureConstructionFields(window, [
    'sourceWidth',
    'sourceHeight',
    'sourcePixelOrigin'
  ]);
  validateCapacity(id, 'referenceImageWindow.sourceWidth', sourceWidth, width);
  validateCapacity(id, 'referenceImageWindow.sourceHeight', sourceHeight, height);
  validateMaximumCount(
    id,
    'referenceImageWindow.sourceWidth × sourceHeight',
    sourceWidth * sourceHeight,
    PLANE_SWEEP_MAXIMUM_SOURCE_PIXEL_COUNT
  );
  return {sourceWidth, sourceHeight, sourcePixelOrigin};
}

export function capturePlaneSweepOutputStatus<
  Status extends {complete: unknown; approximation: unknown}
>(id: string, status: Status, destinations: 'views' | 'resource-names' = 'views') {
  validateRequirement(id, Boolean(status), 'output.status must supply complete and approximation');
  return captureWritableStatusFields(
    id,
    status,
    ['complete', 'approximation'],
    'output.status',
    destinations
  );
}

export function resolvePlaneSweepProps(props: GPUImagePlaneSweepDepthProps) {
  const shape = resolvePlaneSweepShape(props);
  const {id, device, pixelCount, viewCount, referenceImageWindow} = shape;
  const {image, intrinsics, extrinsics, parameters, prior, inputStatus, output} =
    captureConstructionFields(props, [
      'image',
      'intrinsics',
      'extrinsics',
      'parameters',
      'prior',
      'inputStatus',
      'output'
    ]);
  const imageBand = validatePlaneSweepBand(id, device, 'image', image, pixelCount * viewCount);
  const priorBand =
    prior === undefined
      ? undefined
      : validatePlaneSweepBand(id, device, 'prior', prior, pixelCount);
  const inputComplete =
    inputStatus && captureConstructionFields(inputStatus, ['complete']).complete;
  const inputs = {
    imageValues: imageBand.values,
    imageMask: imageBand.validity,
    intrinsics: validatePlaneSweepView(
      id,
      device,
      'intrinsics',
      intrinsics,
      'float32',
      viewCount * PLANE_SWEEP_INTRINSIC_WORDS
    ),
    extrinsics: validatePlaneSweepView(
      id,
      device,
      'extrinsics',
      extrinsics,
      'float32',
      viewCount * PLANE_SWEEP_EXTRINSIC_WORDS
    ),
    parameters: validatePlaneSweepView(
      id,
      device,
      'parameters',
      parameters,
      'float32',
      PLANE_SWEEP_PARAMETER_WORDS
    ),
    sourcePixelOrigin:
      referenceImageWindow &&
      validatePlaneSweepView(
        id,
        device,
        'referenceImageWindow.sourcePixelOrigin',
        referenceImageWindow.sourcePixelOrigin,
        'uint32',
        PLANE_SWEEP_SOURCE_PIXEL_ORIGIN_WORDS
      ),
    priorValues: priorBand?.values,
    priorMask: priorBand?.validity,
    inputComplete:
      inputComplete === undefined
        ? undefined
        : validatePlaneSweepView(id, device, 'inputStatus.complete', inputComplete, 'uint32', 1)
  };
  validateRequirement(
    id,
    Boolean(output),
    'output must supply depth, selectedPlane, support, ambiguity, validity and status'
  );
  const {depth, selectedPlane, support, ambiguity, validity, points, status} =
    captureConstructionFields(output, [
      'depth',
      'selectedPlane',
      'support',
      'ambiguity',
      'validity',
      'points',
      'status'
    ]);
  const {complete, approximation} = capturePlaneSweepOutputStatus(id, status);
  const outputs = {
    depth: validatePlaneSweepView(id, device, 'output.depth', depth, 'float32', pixelCount),
    selectedPlane: validatePlaneSweepView(
      id,
      device,
      'output.selectedPlane',
      selectedPlane,
      'uint32',
      pixelCount
    ),
    support: validatePlaneSweepView(id, device, 'output.support', support, 'uint32', pixelCount),
    ambiguity: validatePlaneSweepView(
      id,
      device,
      'output.ambiguity',
      ambiguity,
      'float32',
      pixelCount
    ),
    validity: validatePlaneSweepView(id, device, 'output.validity', validity, 'uint32', pixelCount),
    complete: validatePlaneSweepView(id, device, 'output.status.complete', complete, 'uint32', 1),
    approximation: validatePlaneSweepView(
      id,
      device,
      'output.status.approximation',
      approximation,
      'uint32',
      1
    )
  };
  const pointOutputs =
    points === undefined ? undefined : validatePlaneSweepPoints(id, device, points, pixelCount);
  const namedOutputs = {
    'output.depth': outputs.depth,
    'output.selectedPlane': outputs.selectedPlane,
    'output.support': outputs.support,
    'output.ambiguity': outputs.ambiguity,
    'output.validity': outputs.validity,
    'output.points.positions': pointOutputs?.positions,
    'output.points.pixelRows': pointOutputs?.pixelRows,
    'output.points.validity': pointOutputs?.validity,
    'output.status.complete': outputs.complete,
    'output.status.approximation': outputs.approximation
  };
  validateDisjointWritableViews(id, namedOutputs, {strictAlignedBindings: true});
  validateGraphOutputsDisjointFromInputs(id, namedOutputs, {
    'image.storage.values': inputs.imageValues,
    'image.validity': inputs.imageMask,
    intrinsics: inputs.intrinsics,
    extrinsics: inputs.extrinsics,
    parameters: inputs.parameters,
    'referenceImageWindow.sourcePixelOrigin': inputs.sourcePixelOrigin,
    'prior.storage.values': inputs.priorValues,
    'prior.validity': inputs.priorMask,
    'inputStatus.complete': inputs.inputComplete
  });
  return {...shape, inputs, outputs, points: pointOutputs};
}

function validatePlaneSweepPoints(
  id: string,
  device: Device,
  points: GPUImagePlaneSweepDepthPointsOutput,
  length: number
): GPUImagePlaneSweepDepthPointsOutput {
  validateRequirement(
    id,
    points !== null && typeof points === 'object',
    'output.points must be an object with positions, pixelRows and validity'
  );
  const {positions, pixelRows, validity} = captureConstructionFields(points, [
    'positions',
    'pixelRows',
    'validity'
  ]);
  return {
    positions: validatePlaneSweepView(
      id,
      device,
      'output.points.positions',
      positions,
      'float32x3',
      length
    ),
    pixelRows: validatePlaneSweepView(
      id,
      device,
      'output.points.pixelRows',
      pixelRows,
      'uint32',
      length
    ),
    validity: validatePlaneSweepView(
      id,
      device,
      'output.points.validity',
      validity,
      'uint32',
      length
    )
  };
}

function validatePlaneSweepBand(
  id: string,
  device: Device,
  name: string,
  band: GPURasterBufferBand<'float32'>,
  length: number
) {
  validateRequirement(id, Boolean(band), `${name} must be a float32 buffer band`);
  const {format, storage, scale, offset, noDataValue, validity} = captureConstructionFields(band, [
    'format',
    'storage',
    'scale',
    'offset',
    'noDataValue',
    'validity'
  ]);
  validateRequirement(
    id,
    format === 'float32' && storage?.kind === 'buffer',
    `${name} must be a float32 buffer band`
  );
  validateRequirement(
    id,
    noDataValue === undefined,
    `${name}.noDataValue must be undefined; use validity`
  );
  validateRequirement(
    id,
    (scale === undefined || scale === 1) && (offset === undefined || offset === 0),
    `${name}.scale and offset must be identity (1 and 0)`
  );
  return {
    values: validatePlaneSweepView(
      id,
      device,
      `${name}.storage.values`,
      storage.values,
      'float32',
      length
    ),
    validity:
      validity === undefined
        ? undefined
        : validatePlaneSweepView(id, device, `${name}.validity`, validity, 'uint32', length)
  };
}

function validatePlaneSweepView<Format extends 'float32' | 'uint32' | 'float32x3'>(
  id: string,
  device: Device,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  validateRequirement(
    id,
    (view.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
  const wordsPerRow = format === 'float32x3' ? PLANE_SWEEP_POSITION_WORDS : 1;
  const lengthBytes = length * wordsPerRow * PLANE_SWEEP_WORD_BYTES;
  const prefixBytes = getViewElementOffset(view) * PLANE_SWEEP_WORD_BYTES;
  const alignment = device.limits.minStorageBufferOffsetAlignment;
  validateRequirement(
    id,
    (view.byteOffset - prefixBytes) % alignment === 0,
    `${name} binding offset must be a multiple of ${alignment}`
  );
  validateMaximumCount(
    id,
    `${name} byte range end`,
    view.byteOffset + lengthBytes,
    view.buffer.byteLength,
    'buffer byteLength'
  );
  validateMaximumCount(
    id,
    `${name} buffer byteLength`,
    view.buffer.byteLength,
    device.limits.maxBufferSize,
    'maxBufferSize'
  );
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    prefixBytes + lengthBytes,
    'reduce the grid or use a separate aligned buffer'
  );
  return view;
}
