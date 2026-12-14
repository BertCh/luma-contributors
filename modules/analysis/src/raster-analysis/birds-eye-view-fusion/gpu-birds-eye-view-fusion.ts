// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getViewBinding,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  GPU_FRAME_STAMP_LAYOUT,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUApproximationStatusPort,
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  type GPUSpatialContext,
  type GPUStatusScalar
} from '../../analysis-core/contracts/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getCoreDefaultBuffer,
  getGraphViewPhysicalBufferIdentity
} from '../../analysis-core/graph-support/buffer-identity';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  createBirdsEyeViewFusionNodes,
  getBirdsEyeViewFusionScratchLayout
} from './birds-eye-view-fusion-kernels';
import {
  BIRDS_EYE_VIEW_FUSION_ID,
  GPU_BIRDS_EYE_VIEW_FUSION_CAMERA_PARAMETER_LENGTH,
  GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH,
  MAXIMUM_BIRDS_EYE_VIEW_CAMERAS,
  MAXIMUM_BIRDS_EYE_VIEW_CELL_VISITS,
  MAXIMUM_BIRDS_EYE_VIEW_CLASSES,
  MAXIMUM_BIRDS_EYE_VIEW_IMAGE_AXIS,
  MAXIMUM_BIRDS_EYE_VIEW_PIXELS,
  captureBirdsEyeViewFusionGrid,
  type GPUBirdsEyeViewFusionGrid
} from './birds-eye-view-fusion-parameters';

const STATUS_FIELDS = [
  'invalidCount',
  'invalidParameters',
  'inputIncomplete',
  'approximation',
  'complete'
] as const;

export type GPUBirdsEyeViewFusionStatus = Required<
  GPUInvalidStatusPort & GPUCompletenessStatusPort & GPUApproximationStatusPort
> & {
  /** One for invalid placement, frame settings, rig pose or an admitted camera calibration. */
  invalidParameters: GPUStatusScalar;
  /** One if an admitted camera's supplied inputComplete certificate differs from one. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUBirdsEyeViewFusionCamera = {
  /** Dimensions of the rectified input images. Pixels are row-major. */
  imageGrid: GPUBirdsEyeViewFusionGrid;
  /** Axial camera-Z depths in metres. Encode no-data in the band's validity. */
  depth: GPURasterBufferBand<'float32'>;
  /** Optional pixel-major probabilities with classCount contiguous components per pixel. */
  classProbabilities?: GraphDataView<'float32'>;
  /** Shared one-word availability. One admits the camera. Other values skip the slot neutrally. */
  availability?: GraphDataView<'uint32'>;
  /** Optional one-word certificate for an admitted camera's depth and class probabilities. */
  inputComplete?: GPUStatusScalar;
} & (
  | {
      /** Shared zero-skew pinhole record in integer pixel-centre coordinates. */
      intrinsics: GraphDataView<'float32'>;
      /** Shared row-major [R | t] record from this camera to the rig. */
      cameraToRig: GraphDataView<'float32'>;
      cameraParameters?: never;
    }
  | {
      /** Legacy combined pinhole and camera-to-rig record. */
      cameraParameters: GraphDataView<'float32'>;
      intrinsics?: never;
      cameraToRig?: never;
    }
);

export type GPUBirdsEyeViewFusionOutput = {
  /** Current-frame signed log odds in natural log units scaled by 1024. */
  logOdds: GraphDataView<'sint32'>;
  /** One for a cell with current-frame hit or free-space occupancy evidence. */
  validity: GraphDataView<'uint32'>;
  /** Maximum world Z in metres among projected returns, or NaN where there was no return. */
  maximumHeight: GraphDataView<'float32'>;
  /** One bit per camera array slot with a projected return or a free-space observation. */
  coverageMask: GraphDataView<'uint32'>;
  /** The number of distinct cameras represented in coverageMask. */
  coverageCount: GraphDataView<'uint32'>;
  /** Legacy imported history. Latest covered uint32 frame ordinal, or 0xffffffff if unseen. */
  lastSeenFrame?: GraphDataView<'uint32'>;
  /** Imported cell-major shared frame stamps, four uint32 words per cell. */
  lastSeenFrameStamp?: GraphDataView<'uint32'>;
  /** Imported uint32 validity per stored stamp. Required with lastSeenFrameStamp. */
  lastSeenValidity?: GraphDataView<'uint32'>;
  /** Required with probability inputs. Cell-major normalized class mass, or NaN for no support. */
  classProbabilities?: GraphDataView<'float32'>;
  /** Optional cost per metre for GPUCostDistance. One for free-only cells, NaN for barriers. */
  friction?: GraphDataView<'float32'>;
  /** One uint32 row per field, rewritten on every submission. */
  status: GPUBirdsEyeViewFusionStatus;
};

export type GPUBirdsEyeViewFusionProps = {
  /** Distinct ID for each producer in a graph. */
  id?: string;
  /** Local Cartesian frame in metres. Declared axes must describe horizontal XY and up Z. */
  spatialContext?: GPUSpatialContext;
  /** Fixed ground-plane grid shape. Placement and square cell size are live parameters. */
  grid: GPUBirdsEyeViewFusionGrid;
  /** One to 32 fixed camera slots. Contents of camera views may change per submission. */
  cameras: readonly GPUBirdsEyeViewFusionCamera[];
  /** Class vocabulary size shared by all probability inputs. Omit for geometry-only fusion. */
  classCount?: number;
  /** Shared row-major [R | t] transform from rig to world. */
  rigToWorld?: GraphDataView<'float32'>;
  /** Legacy name for a row-major rig-to-world transform. */
  rigPose?: GraphDataView<'float32'>;
  /** Shared four-word stamp for the rig submission. Required with lastSeenFrameStamp. */
  frameStamp?: GraphDataView<'uint32'>;
  /** Packed grid affine, height band, frame ordinal and reset. */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned dense output views in row-major grid order. */
  output: GPUBirdsEyeViewFusionOutput;
};

/**
 * Fuses depth from a synchronized, calibrated pinhole rig into a half-open world XY lattice.
 * Unprojection uses axial depth and integer pixel centres. The ray starts at the camera origin
 * in world coordinates. Its displacement goes through both rotations before adding that origin.
 * A return in the closed obstacle height band deposits +1 log odds in its cell. The segment
 * before the return deposits -0.5 in each
 * distinct cell it traverses for a positive interval inside the height band, except the hit cell.
 * The sum is clamped once per cell to [-4, 4]. Unknown and balanced cells are distinguished by
 * validity. Cells touched only at a corner receive no free-space vote.
 *
 * Every in-grid return can contribute height and semantic evidence, including floor and overhead
 * returns. Semantic fusion quantizes each component to 1/1024 mass units, sums integer mass over
 * pixels and normalizes once per cell. Distributions must be finite, within [0, 1] componentwise
 * and their float32 values must sum to within 0.01 of one. Half units round up. Bad distributions
 * are dropped while their geometric evidence stands.
 * approximation reports when rounding or normalization changes an accepted input distribution.
 * The independent height, occupancy and camera coverage products may therefore differ in support.
 * The optional friction band admits a free vote only when the cell has no obstacle hits and
 * the entire submission is complete. History orders shared stamps by unsigned frame index.
 *
 * Only history persists. Start with reset=1, zero stamp validity, or the legacy unseen sentinel.
 * Reset when switching grid placement or restarting frame indices. Successful coverage keeps
 * the greatest frame index since reset and retains the first stamp seen at that index.
 * All other products are replaced each submission.
 * Invalid frame-global settings or rig pose leave history unchanged and produce an empty snapshot.
 * An availability word other than one skips a camera before checking its certificate or calibration.
 * An omitted availability view admits that camera on every submission. A bad calibration
 * or incomplete certificate on an admitted camera skips that camera and clears completeness.
 * invalidCount counts rejected depth/unprojection or semantic records, once per admitted pixel.
 * Masked pixels, clipped rays and returns outside the grid are ordinary exclusions. complete
 * certifies fusion of the admitted cameras with no rejected records, invalid parameters or
 * incomplete camera inputs. If all cameras are unavailable, the complete snapshot has no
 * current coverage and friction remains impassable everywhere.
 * It certifies the documented quantized semantic result when approximation is one.
 *
 * Per-frame inputs are the contents of all bound views. Compile-time inputs are ID, spatial
 * context, grid and image dimensions, camera count/order, class count, optional port presence,
 * and all view identities and layouts. The caller owns the GPU buffers and submission lifetime.
 */
export class GPUBirdsEyeViewFusion implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly cellCount: number;
  readonly maximumCellVisitsPerRay: number;
  readonly estimatedCommandNodeCount: number;
  private readonly configuration: Pick<
    GPUBirdsEyeViewFusionProps,
    'grid' | 'cameras' | 'frameStamp' | 'parameters' | 'output'
  > & {
    classCount: number;
    rigToWorld: GraphDataView<'float32'>;
    sharedRigPose: boolean;
  };
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(sourceProps: GPUBirdsEyeViewFusionProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'spatialContext',
      'grid',
      'cameras',
      'classCount',
      'rigToWorld',
      'rigPose',
      'frameStamp',
      'parameters',
      'output'
    ]);
    const id = props.id ?? BIRDS_EYE_VIEW_FUSION_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['meters', 'native']
    });
    const unit = this.spatialContext.frame?.unit;
    validateRequirement(
      id,
      unit?.degreesPerUnit === undefined &&
        (unit?.metersPerUnit === undefined || unit.metersPerUnit === 1),
      'spatialContext.frame units must be metres'
    );
    const axisOrder = this.spatialContext.frame?.axisOrder;
    validateRequirement(
      id,
      axisOrder === undefined || /^(?:[ew][ns]|[ns][ew])u?$/i.test(axisOrder),
      'spatialContext.frame.axisOrder must declare two horizontal axes and, if present, an up axis third'
    );

    const grid = captureBirdsEyeViewFusionGrid(id, props.grid);
    this.cellCount = grid.width * grid.height;
    this.maximumCellVisitsPerRay = grid.width + grid.height - 1;
    validateRequirement(id, Array.isArray(props.cameras), 'cameras must be an array');
    const cameraCount = props.cameras.length;
    validateCapacity(id, 'cameras.length', cameraCount, 1, MAXIMUM_BIRDS_EYE_VIEW_CAMERAS);
    // Take a fixed-length copy of the references before reading any caller-owned camera fields.
    const cameraReferences = Array.from({length: cameraCount}, (_, index) => props.cameras[index]);
    const classCount = props.classCount ?? 0;
    validateCapacity(id, 'classCount', classCount, 0, MAXIMUM_BIRDS_EYE_VIEW_CLASSES);
    const cameras = cameraReferences.map((camera, cameraIndex) =>
      captureCamera(id, camera, cameraIndex, classCount)
    );
    const pixelCount = cameras.reduce(
      (total, {imageGrid}) => total + imageGrid.width * imageGrid.height,
      0
    );
    validateMaximumCount(
      id,
      'cameras total pixel count',
      pixelCount,
      MAXIMUM_BIRDS_EYE_VIEW_PIXELS
    );
    validateMaximumCount(
      id,
      'cameras total pixels * (grid.width + grid.height - 1)',
      pixelCount * this.maximumCellVisitsPerRay,
      MAXIMUM_BIRDS_EYE_VIEW_CELL_VISITS
    );
    validateRequirement(
      id,
      classCount > 0 === cameras.some(camera => camera.classProbabilities !== undefined),
      'classCount must be positive exactly when a camera supplies classProbabilities'
    );

    const {rigPose, rigToWorld: sharedRigToWorld, frameStamp, parameters} = props;
    validateRequirement(
      id,
      (rigPose === undefined) !== (sharedRigToWorld === undefined),
      'supply exactly one of rigToWorld and rigPose'
    );
    const rigToWorld = sharedRigToWorld ?? rigPose;
    validateRequirement(id, rigToWorld != null, 'rigToWorld must be given');
    validateFusionView(
      id,
      sharedRigToWorld === undefined ? 'rigPose' : 'rigToWorld',
      rigToWorld,
      'float32',
      GPU_POSE_RECORD_LAYOUT.wordCount
    );
    if (frameStamp !== undefined) {
      validateFusionView(id, 'frameStamp', frameStamp, 'uint32', GPU_FRAME_STAMP_LAYOUT.wordCount);
    }
    validateFusionView(
      id,
      'parameters',
      parameters,
      'uint32',
      GPU_BIRDS_EYE_VIEW_FUSION_PARAMETER_LENGTH
    );
    const output = captureOutput(id, props.output, this.cellCount, classCount);
    validateRequirement(
      id,
      (frameStamp !== undefined) === (output.lastSeenFrameStamp !== undefined),
      'frameStamp and output.lastSeenFrameStamp must be supplied together'
    );
    const inputs: Record<string, GraphDataView | undefined> = {
      [sharedRigToWorld === undefined ? 'rigPose' : 'rigToWorld']: rigToWorld,
      frameStamp,
      parameters
    };
    for (const [cameraIndex, camera] of cameras.entries()) {
      const path = `cameras[${cameraIndex}]`;
      inputs[`${path}.cameraParameters`] = camera.cameraParameters;
      inputs[`${path}.intrinsics`] = camera.intrinsics;
      inputs[`${path}.cameraToRig`] = camera.cameraToRig;
      inputs[`${path}.depth.storage.values`] = camera.depth.storage.values;
      inputs[`${path}.depth.validity`] = camera.depth.validity;
      inputs[`${path}.classProbabilities`] = camera.classProbabilities;
      inputs[`${path}.availability`] = camera.availability;
      inputs[`${path}.inputComplete`] = camera.inputComplete;
    }
    const outputs = {
      'output.logOdds': output.logOdds,
      'output.validity': output.validity,
      'output.maximumHeight': output.maximumHeight,
      'output.coverageMask': output.coverageMask,
      'output.coverageCount': output.coverageCount,
      'output.lastSeenFrame': output.lastSeenFrame,
      'output.lastSeenFrameStamp': output.lastSeenFrameStamp,
      'output.lastSeenValidity': output.lastSeenValidity,
      'output.classProbabilities': output.classProbabilities,
      'output.friction': output.friction,
      'output.status.invalidCount': output.status.invalidCount,
      'output.status.invalidParameters': output.status.invalidParameters,
      'output.status.inputIncomplete': output.status.inputIncomplete,
      'output.status.approximation': output.status.approximation,
      'output.status.complete': output.status.complete
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    const physicalRanges = new Map<object, {name: string; offset: number; size: number}[]>();
    for (const [name, view] of Object.entries(outputs)) {
      // Views without a default import have only a graph handle at construction.
      // The graph-handle check above already covers their ranges.
      const defaultBuffer = view?.buffer.defaultBuffer;
      if (!view || !defaultBuffer) continue;
      const identity = getGraphViewPhysicalBufferIdentity(view);
      const ranges = physicalRanges.get(identity) ?? [];
      const {offset, size} = getViewBinding(view, () => getCoreDefaultBuffer(defaultBuffer));
      for (const previous of ranges) {
        validateRequirement(
          id,
          offset >= previous.offset + previous.size || offset + size <= previous.offset,
          `${name} and ${previous.name} aligned binding byte ranges must not overlap`
        );
      }
      ranges.push({name, offset, size});
      physicalRanges.set(identity, ranges);
    }
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.configuration = {
      grid,
      cameras,
      rigToWorld,
      sharedRigPose: sharedRigToWorld !== undefined,
      frameStamp,
      parameters,
      output,
      classCount
    };
    this.estimatedCommandNodeCount = 5 + cameras.length * 2 + Number(classCount > 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, configuration, cellCount, maximumCellVisitsPerRay} = this;
    const {classCount, cameras} = configuration;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    const scratch = getBirdsEyeViewFusionScratchLayout(cellCount, classCount);
    validateRasterStorageBindings(graph, id, this.views, {
      evidence: scratch.evidenceLength * 4,
      diagnostics: scratch.diagnosticsLength * 4,
      ...(cameras.some(camera => camera.intrinsics !== undefined)
        ? {cameraRecord: scratch.cameraRecordLength * 4}
        : {})
    });
    validateMaximumCount(
      id,
      'fusion storage binding count',
      Math.max(
        4 +
          Number(configuration.output.friction !== undefined) +
          2 * Number(configuration.frameStamp !== undefined),
        ...cameras.map(
          camera =>
            6 +
            Number(camera.depth.validity !== undefined) +
            Number(camera.classProbabilities !== undefined)
        )
      ),
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'device maxStorageBuffersPerShaderStage'
    );
    return createBirdsEyeViewFusionNodes(
      graph,
      id,
      configuration,
      cellCount,
      maximumCellVisitsPerRay
    );
  }
}

function validateFusionView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32' | 'sint32',
  length: number
): void {
  validateSinglePackedView(view, [format], {id, contributor: 'GPUBirdsEyeViewFusion'}, name);
  validateViewLength(id, name, view, length);
}

function captureCamera(
  id: string,
  source: GPUBirdsEyeViewFusionCamera,
  cameraIndex: number,
  classCount: number
): GPUBirdsEyeViewFusionCamera {
  const path = `cameras[${cameraIndex}]`;
  validateRequirement(id, source != null && typeof source === 'object', `${path} must be given`);
  const camera = captureConstructionFields(source, [
    'imageGrid',
    'cameraParameters',
    'intrinsics',
    'cameraToRig',
    'depth',
    'classProbabilities',
    'availability',
    'inputComplete'
  ]);
  validateRequirement(
    id,
    camera.imageGrid != null && typeof camera.imageGrid === 'object',
    `${path}.imageGrid must be given`
  );
  const imageGrid = captureConstructionFields(camera.imageGrid, ['width', 'height']);
  validateCapacity(
    id,
    `${path}.imageGrid.width`,
    imageGrid.width,
    1,
    MAXIMUM_BIRDS_EYE_VIEW_IMAGE_AXIS
  );
  validateCapacity(
    id,
    `${path}.imageGrid.height`,
    imageGrid.height,
    1,
    MAXIMUM_BIRDS_EYE_VIEW_IMAGE_AXIS
  );
  const pixelCount = imageGrid.width * imageGrid.height;
  validateMaximumCount(
    id,
    `${path}.imageGrid pixel count`,
    pixelCount,
    MAXIMUM_BIRDS_EYE_VIEW_PIXELS
  );
  validateRequirement(
    id,
    camera.depth != null && typeof camera.depth === 'object',
    `${path}.depth must be given`
  );
  const depth = captureConstructionFields(camera.depth, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(id, depth.format === 'float32', `${path}.depth.format must be float32`);
  validateRequirement(
    id,
    depth.storage?.kind === 'buffer',
    `${path}.depth.storage.kind must be buffer`
  );
  const storage = captureConstructionFields(depth.storage, ['kind', 'values']);
  validateRequirement(
    id,
    depth.scale === undefined || depth.scale === 1,
    `${path}.depth.scale must be omitted or 1`
  );
  validateRequirement(
    id,
    depth.offset === undefined || depth.offset === 0,
    `${path}.depth.offset must be omitted or 0`
  );
  validateRequirement(
    id,
    depth.noDataValue === undefined,
    `${path}.depth.noDataValue must be encoded in depth.validity`
  );
  validateFusionView(id, `${path}.depth.storage.values`, storage.values, 'float32', pixelCount);
  if (depth.validity !== undefined) {
    validateFusionView(id, `${path}.depth.validity`, depth.validity, 'uint32', pixelCount);
  }
  if (camera.classProbabilities !== undefined) {
    validateRequirement(
      id,
      classCount > 0,
      `${path}.classProbabilities requires a positive classCount`
    );
    validateFusionView(
      id,
      `${path}.classProbabilities`,
      camera.classProbabilities,
      'float32',
      pixelCount * classCount
    );
  }
  if (camera.availability !== undefined) {
    validateFusionView(id, `${path}.availability`, camera.availability, 'uint32', 1);
  }
  if (camera.inputComplete !== undefined) {
    validateFusionView(id, `${path}.inputComplete`, camera.inputComplete, 'uint32', 1);
  }
  const base = {...camera, imageGrid, depth: {...depth, storage}};
  const {cameraParameters, intrinsics, cameraToRig} = camera;
  if (cameraParameters !== undefined) {
    validateRequirement(
      id,
      intrinsics === undefined && cameraToRig === undefined,
      `${path}.cameraParameters must be supplied without intrinsics and cameraToRig`
    );
    validateFusionView(
      id,
      `${path}.cameraParameters`,
      cameraParameters,
      'float32',
      GPU_BIRDS_EYE_VIEW_FUSION_CAMERA_PARAMETER_LENGTH
    );
    return {...base, cameraParameters, intrinsics: undefined, cameraToRig: undefined};
  }
  validateRequirement(id, intrinsics != null, `${path}.intrinsics must be given`);
  validateRequirement(id, cameraToRig != null, `${path}.cameraToRig must be given`);
  validateFusionView(
    id,
    `${path}.intrinsics`,
    intrinsics,
    'float32',
    GPU_PINHOLE_RECORD_LAYOUT.wordCount
  );
  validateFusionView(
    id,
    `${path}.cameraToRig`,
    cameraToRig,
    'float32',
    GPU_POSE_RECORD_LAYOUT.wordCount
  );
  return {...base, cameraParameters: undefined, intrinsics, cameraToRig};
}

function captureOutput(
  id: string,
  source: GPUBirdsEyeViewFusionOutput,
  cellCount: number,
  classCount: number
): GPUBirdsEyeViewFusionOutput {
  validateRequirement(id, source != null && typeof source === 'object', 'output must be given');
  const output = captureConstructionFields(source, [
    'logOdds',
    'validity',
    'maximumHeight',
    'coverageMask',
    'coverageCount',
    'lastSeenFrame',
    'lastSeenFrameStamp',
    'lastSeenValidity',
    'classProbabilities',
    'friction',
    'status'
  ]);
  const {
    logOdds,
    validity,
    maximumHeight,
    coverageMask,
    coverageCount,
    lastSeenFrame,
    classProbabilities,
    friction
  } = output;
  validateFusionView(id, 'output.logOdds', logOdds, 'sint32', cellCount);
  validateFusionView(id, 'output.validity', validity, 'uint32', cellCount);
  validateFusionView(id, 'output.maximumHeight', maximumHeight, 'float32', cellCount);
  validateFusionView(id, 'output.coverageMask', coverageMask, 'uint32', cellCount);
  validateFusionView(id, 'output.coverageCount', coverageCount, 'uint32', cellCount);
  const {lastSeenFrameStamp, lastSeenValidity} = output;
  validateRequirement(
    id,
    (lastSeenFrame === undefined) !== (lastSeenFrameStamp === undefined),
    'supply exactly one of output.lastSeenFrame and output.lastSeenFrameStamp'
  );
  validateRequirement(
    id,
    (lastSeenFrameStamp === undefined) === (lastSeenValidity === undefined),
    'output.lastSeenFrameStamp and output.lastSeenValidity must be supplied together'
  );
  for (const [name, view, length] of [
    ['lastSeenFrame', lastSeenFrame, cellCount],
    ['lastSeenFrameStamp', lastSeenFrameStamp, cellCount * GPU_FRAME_STAMP_LAYOUT.wordCount],
    ['lastSeenValidity', lastSeenValidity, cellCount]
  ] as const) {
    if (view !== undefined) {
      validateFusionView(id, `output.${name}`, view, 'uint32', length);
      validateRequirement(
        id,
        !view.buffer.transient,
        `output.${name} must use an imported nontransient buffer for replay`
      );
    }
  }
  validateRequirement(
    id,
    classCount > 0 === (classProbabilities !== undefined),
    'output.classProbabilities must be supplied exactly when classCount is positive'
  );
  if (classProbabilities !== undefined) {
    validateFusionView(
      id,
      'output.classProbabilities',
      classProbabilities,
      'float32',
      cellCount * classCount
    );
  }
  if (friction !== undefined)
    validateFusionView(id, 'output.friction', friction, 'float32', cellCount);
  validateRequirement(
    id,
    output.status != null && typeof output.status === 'object',
    'output.status must be given'
  );
  const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
  for (const name of STATUS_FIELDS) {
    validateFusionView(id, `output.status.${name}`, status[name], 'uint32', 1);
  }
  return {...output, status};
}
