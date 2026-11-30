// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {getCoreDefaultBuffer} from '../../analysis-core/contracts/network-topology';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUCandidateStatusPort
} from '../../analysis-core/contracts/status';
import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatDepthRasterPort} from './gpu-splat-depth';
import {validateSplatImageSize, type GPUSplatCameraKind} from './splat-camera';
import {
  snapshotSplatFrameStatus,
  snapshotSplatInputStatus,
  validateSplatFramePort,
  type GPUSplatFramePort
} from './splat-frame-port';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from './splat-limits';
import {
  getCovarianceNormalNodes,
  getDepthNormalNodes,
  type ResolvedDepthNormalProps
} from './splat-normals-nodes';
import {
  snapshotSplatScene,
  validateSplatScene,
  validateSplatWritableStatus,
  type GPUSplatScene
} from './splat-scene';

const IDENTIFIER = 'gpu-splat-normals';
const STATUS_FIELDS = ['candidateOverflow'] as const;
const DEPTH_LOSS_FIELDS = ['overflow', 'candidateOverflow', 'complete'] as const;
const DEPTH_RASTER_FIELDS = [
  'width',
  'height',
  'depth',
  'depthKind',
  'validity',
  'cameraKind',
  'cameraParameters'
] as const;
type CandidateStatus = Required<Pick<GPUCandidateStatusPort, (typeof STATUS_FIELDS)[number]>>;
type DepthInputStatus = Partial<
  Pick<GPUBoundedResultStatusPort, (typeof DEPTH_LOSS_FIELDS)[number]>
>;

/** Float32 words in the shared normal settings layout. */
export const GPU_SPLAT_NORMALS_PARAMETER_LENGTH = 4;

/** Numeric normal settings that can be updated between graph submissions. */
export type GPUSplatNormalsSettings = {
  /** Covariance: smallest contributing alpha in [0, 1]. Default 1 / 255. */
  minimumAlpha?: number;
  /** Covariance: smallest valid accumulated opacity in [0, 1]. Default 1 / 255. */
  minimumOpacity?: number;
  /** Covariance: largest eligible shortest-to-longest scale ratio in [0, 1]. Default 1. */
  maximumSphericity?: number;
  /** Depth: maximum absolute depth change divided by the centre's absolute depth. Omit to disable. */
  discontinuityThreshold?: number;
};

/**
 * Packs [minimumAlpha, minimumOpacity, maximumSphericity, discontinuityThreshold] into a
 * float32 GPUParameterBuffer. The fourth word is -1 when discontinuity filtering is disabled.
 */
export function getGPUSplatNormalsParameterValues(
  settings: GPUSplatNormalsSettings = {},
  id: string = IDENTIFIER
): Float32Array {
  const {
    minimumAlpha = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    minimumOpacity = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    maximumSphericity = 1,
    discontinuityThreshold
  } = settings;
  validateFiniteNumber(id, 'minimumAlpha', minimumAlpha, 0, 1);
  validateFiniteNumber(id, 'minimumOpacity', minimumOpacity, 0, 1);
  validateFiniteNumber(id, 'maximumSphericity', maximumSphericity, 0, 1);
  if (discontinuityThreshold !== undefined) {
    validateFiniteNumber(id, 'discontinuityThreshold', discontinuityThreshold, 0);
  }
  return new Float32Array([
    minimumAlpha,
    minimumOpacity,
    maximumSphericity,
    discontinuityThreshold ?? -1
  ]);
}

/** Caller-owned, packed pixel normals and validity, row-major from the top row. */
export type GPUSplatNormalsOutput = {
  /** Unit XYZ vectors in the requested space. Invalid pixels contain (0, 0, 0). */
  normals: GraphDataView<'float32x3'>;
  /** One for a valid normal, otherwise zero. */
  validity: GraphDataView<'uint32'>;
  /** Required for covariance or upstream depth loss. Rewritten on every run when supplied. */
  status?: CandidateStatus;
};

type CommonProps = {
  /** Graph node and validation message prefix. */
  id?: string;
  /** Local Cartesian scene context. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Coordinate space of output vectors. Camera axes are right, down and forward. */
  space: 'camera' | 'scene';
  /** Packed settings from getGPUSplatNormalsParameterValues. Overrides literal settings. */
  parameters?: GraphDataView<'float32'>;
};

type CovarianceProps = CommonProps &
  Pick<GPUSplatNormalsSettings, 'minimumAlpha' | 'minimumOpacity' | 'maximumSphericity'> & {
    /** Blend oriented shortest axes of contributing splats. */
    method: 'covariance';
    /** Perspective or orthographic frame produced from scene. */
    frame: GPUSplatFramePort;
    /** The same packed scene, in the same row order, used to build the frame. */
    scene: GPUSplatScene;
    /** Compile-time limit on listed rows inspected per pixel. Defaults to 4096. */
    maximumTileSplats?: number;
    /** Normal and validity rasters, with the required candidate loss scalar. */
    output: GPUSplatNormalsOutput & {status: CandidateStatus};
  };

type DepthMethodProps = CommonProps &
  Pick<GPUSplatNormalsSettings, 'discontinuityThreshold'> & {
    /** Surface orientation from a depth raster's local finite differences. */
    method: 'depth';
    /** Caller-owned destination rasters and optional status. */
    output: GPUSplatNormalsOutput;
  };

type RawDepthInputs = {
  /** Perspective or orthographic projection used to produce the raster. */
  cameraKind: Exclude<GPUSplatCameraKind, 'slice'>;
  /** Camera for the depth raster, from getGPUSplatCameraParameterValues. */
  cameraParameters: GraphDataView<'float32'>;
  /** Raster columns. */
  width: number;
  /** Raster rows. */
  height: number;
  /** Packed row-major camera z values. */
  depth: GraphDataView<'float32'>;
  /** Explicit units. Only camera z is accepted. */
  depthKind: GPUSplatDepthRasterPort['depthKind'];
  /** Packed row-major input mask. Nonzero marks a usable depth sample. */
  validity: GraphDataView<'uint32'>;
  /** Optional upstream loss views. Nonzero overflow or zero complete requires reporting loss. */
  depthStatus?: DepthInputStatus;
};

type DepthProps = DepthMethodProps &
  (
    | (RawDepthInputs & {depthRaster?: never})
    | ({
        /** A Depth product carrying the camera, raster shape, units, validity and loss. */
        depthRaster: GPUSplatDepthRasterPort & {readonly status: DepthInputStatus};
        /** Candidate loss destination for the supplied depth raster. */
        output: GPUSplatNormalsOutput & {status: CandidateStatus};
      } & {[Field in keyof RawDepthInputs]?: never})
  );

/** Selects the inputs and per-frame settings for one normal estimator. */
export type GPUSplatNormalsProps = CovarianceProps | DepthProps;

function validatePackedView(
  id: string,
  name: string,
  view: GraphDataView,
  format: 'float32' | 'float32x3' | 'uint32',
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`);
  validateViewLength(id, name, view, length);
}

function validateOutput(
  id: string,
  output: GPUSplatNormalsOutput,
  pixelCount: number,
  inputs: Readonly<Record<string, GraphDataView | undefined>>
): void {
  const outputs = {
    'output.normals': output.normals,
    'output.validity': output.validity,
    'output.status.candidateOverflow': output.status?.candidateOverflow
  };
  validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
  validatePackedView(id, 'output.normals', output.normals, 'float32x3', pixelCount);
  validatePackedView(id, 'output.validity', output.validity, 'uint32', pixelCount);
  if (output.status) {
    validatePackedView(
      id,
      'output.status.candidateOverflow',
      output.status.candidateOverflow,
      'uint32',
      1
    );
  }
  const writableBuffers = new Map<unknown, string>();
  for (const [name, view] of Object.entries(outputs)) {
    if (!view) continue;
    const buffer = view.buffer.defaultBuffer
      ? getCoreDefaultBuffer(view.buffer.defaultBuffer)
      : view.buffer;
    const previous = writableBuffers.get(buffer);
    validateRequirement(
      id,
      previous === undefined,
      `${name} must use a different buffer from ${previous}`
    );
    writableBuffers.set(buffer, name);
  }
}

function snapshotFrame(id: string, frame: GPUSplatFramePort): GPUSplatFramePort {
  validateRequirement(id, frame != null, 'frame must be given');
  const fields = snapshotConstructionFields(frame, [
    'cameraKind',
    'width',
    'height',
    'tileSize',
    'rowCount',
    'cameraParameters',
    'records',
    'tileOffsets',
    'pairRows',
    'status'
  ]);
  const snapshot = {...fields, status: snapshotSplatFrameStatus(id, fields.status)};
  validateSplatFramePort(id, snapshot);
  validateRequirement(
    id,
    snapshot.cameraKind !== 'slice',
    'frame.cameraKind must be perspective or orthographic'
  );
  return snapshot;
}

function snapshotOutput(id: string, output: GPUSplatNormalsOutput): GPUSplatNormalsOutput {
  validateRequirement(id, output != null, 'output must be given');
  const fields = snapshotConstructionFields(output, ['normals', 'validity', 'status']);
  if (fields.status === undefined) return fields;
  validateSplatWritableStatus(id, fields.status, STATUS_FIELDS);
  return {...fields, status: snapshotConstructionFields(fields.status, STATUS_FIELDS)};
}

/**
 * Estimates float32 surface orientation at each pixel centre of a projected local Cartesian
 * scene. Covariance takes each splat's shortest axis, faces it toward the camera using the
 * centre ray (perspective) or forward direction (orthographic), and returns
 * `normalize(sum(weight * axis))`, with weight = transmittance * alpha. Equal shortest scales
 * resolve in local axis order. At a grazing dot product of exactly zero the axis sign is retained.
 * The blend needs positive weight, accumulated opacity >= minimumOpacity (default 1 / 255),
 * and length > 1e-6. Splats with scale ratio
 * above maximumSphericity still affect opacity and transmittance, while adding zero to the blend.
 * For oblique perspective cameras, covariance facing is reliable when the splat's tangent
 * plane is clear of rounding in the reconstructed camera eye. Within that rounding error,
 * a nearly tangent normal can point in the opposite direction.
 *
 * Depth accepts a GPUSplatDepth raster port or raw views with explicit depthKind 'z'. It
 * rejects range. A valid mathematical ray maximum at nonpositive perspective z is not a
 * forward surface observation. Signed orthographic z is accepted. Depth unprojects camera z
 * at the centre and four axial neighbours and computes
 * `normalize(cross(right - left, down - up))`. With one usable neighbour on an axis the
 * centre supplies the other endpoint. Filtering rejects a neighbour when the absolute depth
 * change exceeds discontinuityThreshold times the absolute centre depth. The signed normal
 * faces the camera along the centre pixel ray or orthographic forward axis. Scene normals use
 * the transpose of the camera rotation.
 *
 * Per-frame: packed scene, frame, camera, depth, validity, depth status and parameters
 * contents. The parameters view controls minimumAlpha, minimumOpacity, maximumSphericity and
 * discontinuityThreshold. Compile-time: id, method, space, spatialContext, view identities,
 * dimensions, depth kind, camera kind, tile size, maximumTileSplats and output selection. Constructor
 * literals initialize a graph-owned settings view when the caller's parameters view is omitted.
 *
 * GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS (8192) bounds both axes to keep pixel centres representable.
 * GPU_SPLAT_MAXIMUM_TILE_SIZE (64) bounds the tile edge; GPU_SPLAT_MAXIMUM_TILE_SPLATS (65536)
 * bounds serial work per pixel. GPU_MAXIMUM_COMMAND_NODE_COUNT (32768) bounds graph creation.
 * Packed views and the covariance scratch must fit the device's aligned storage binding limit.
 *
 * The frame excludes masked, invalid and culled scene rows. At depth pixels, zero validity,
 * nonfinite or unusable unprojections, or nonpositive perspective z exclude samples. A missing
 * centre, an axis with no usable neighbours, a degenerate cross product or a cancelling
 * blend yields zero normal and zero validity. Optional sphericity rejection has no count.
 * candidateOverflow is rewritten each run and reports frame overflow or tile-cap loss for covariance,
 * or reports depth loss when a supplied overflow or candidateOverflow is nonzero or complete is
 * zero. The depth raster port supplies its status automatically. Supply the destination whenever
 * depth loss views are present. Diagnostic tallies do not affect the result. Truncated inputs can
 * still produce locally valid normals. Scope is single-layer orientation on a raster from one
 * camera; use a projected frame and recenter distant scenes for float32 precision.
 */
export class GPUSplatNormals implements GPUCommandNodeProducer {
  /** Contributor ID and graph node prefix. */
  readonly id: string;
  /** Exact number of nodes for the validated shape. */
  readonly estimatedCommandNodeCount: number;
  /** Resolved planar context for the scene coordinates. */
  readonly spatialContext: GPUSpatialContext;

  private readonly props: CovarianceProps | ResolvedDepthNormalProps;
  private readonly literals: Float32Array;

  /** Validates compile-time shapes and snapshots the supplied view maps. */
  constructor(props: GPUSplatNormalsProps) {
    const hasRetiredDepthLoss = 'depthCandidateOverflow' in props;
    const common = snapshotConstructionFields(props, [
      'id',
      'method',
      'space',
      'spatialContext',
      'parameters',
      'output'
    ]);
    const id = common.id ?? IDENTIFIER;
    this.id = id;
    validateRequirement(
      id,
      !hasRetiredDepthLoss,
      'depthCandidateOverflow is retired. Use depthStatus.candidateOverflow.'
    );
    validateRequirement(
      id,
      common.method === 'covariance' || common.method === 'depth',
      'method must be covariance or depth'
    );
    validateRequirement(
      id,
      common.space === 'camera' || common.space === 'scene',
      'space must be camera or scene'
    );
    this.spatialContext = resolveGPUSpatialContext(id, common.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    if (common.parameters !== undefined) {
      validatePackedView(
        id,
        'parameters',
        common.parameters,
        'float32',
        GPU_SPLAT_NORMALS_PARAMETER_LENGTH
      );
    }
    const base = {
      id,
      space: common.space,
      spatialContext: this.spatialContext,
      parameters: common.parameters
    };
    const output = snapshotOutput(id, common.output);
    if (common.method === 'covariance') {
      const fields = snapshotConstructionFields(props as CovarianceProps, [
        'frame',
        'scene',
        'maximumTileSplats',
        'minimumAlpha',
        'minimumOpacity',
        'maximumSphericity'
      ]);
      const frame = snapshotFrame(id, fields.frame);
      validateRequirement(id, fields.scene != null, 'scene must be given');
      const scene = snapshotSplatScene(fields.scene);
      validateViewLength(id, 'scene.positions', scene.positions, frame.rowCount);
      validateSplatScene(id, scene);
      const maximumTileSplats = fields.maximumTileSplats ?? GPU_SPLAT_DEFAULT_MAXIMUM_TILE_SPLATS;
      validateCapacity(
        id,
        'maximumTileSplats',
        maximumTileSplats,
        1,
        GPU_SPLAT_MAXIMUM_TILE_SPLATS,
        'GPU_SPLAT_MAXIMUM_TILE_SPLATS'
      );
      validateRequirement(
        id,
        output.status !== undefined,
        'output.status.candidateOverflow must be given'
      );
      validateOutput(id, output, frame.width * frame.height, {
        'scene.positions': scene.positions,
        'scene.scales': scene.scales,
        'scene.rotations': scene.rotations,
        'scene.opacities': scene.opacities,
        'scene.mask': scene.mask,
        'scene.colors': scene.colors,
        'scene.semanticIds': scene.semanticIds,
        'frame.records': frame.records,
        'frame.tileOffsets': frame.tileOffsets,
        'frame.pairRows': frame.pairRows,
        'frame.cameraParameters': frame.cameraParameters,
        ...Object.fromEntries(
          Object.entries(frame.status).map(([field, view]) => [`frame.status.${field}`, view])
        ),
        parameters: base.parameters
      });
      const hasCandidates = frame.rowCount > 0 && frame.pairRows.length > 0;
      this.estimatedCommandNodeCount =
        2 +
        Number(base.parameters === undefined) +
        Number(hasCandidates) +
        Number(hasCandidates && frame.pairRows.length > maximumTileSplats);
      this.props = {
        ...fields,
        ...base,
        method: 'covariance',
        frame,
        scene,
        maximumTileSplats,
        output: {...output, status: output.status}
      };
      this.literals = getGPUSplatNormalsParameterValues(base.parameters ? {} : fields, id);
    } else {
      const fields = snapshotConstructionFields(props as DepthProps, [
        'depthRaster',
        ...DEPTH_RASTER_FIELDS,
        'depthStatus',
        'discontinuityThreshold'
      ]);
      const {depthRaster} = fields;
      if (depthRaster !== undefined) {
        validateRequirement(
          id,
          depthRaster !== null && typeof depthRaster === 'object',
          'depthRaster must be an object'
        );
        validateRequirement(
          id,
          fields.depthStatus === undefined &&
            DEPTH_RASTER_FIELDS.every(name => fields[name] === undefined),
          'supply either depthRaster or raw depth views and metadata'
        );
      }
      const port =
        depthRaster && snapshotConstructionFields(depthRaster, [...DEPTH_RASTER_FIELDS, 'status']);
      const raster = port ?? (fields as RawDepthInputs);
      const {width, height, depth, depthKind, validity, cameraKind, cameraParameters} = raster;
      validateSplatImageSize(id, width, height);
      validateRequirement(id, depthKind === 'z', "depthKind must be 'z' for depth normals");
      validateRequirement(
        id,
        cameraKind === 'perspective' || cameraKind === 'orthographic',
        'cameraKind must be perspective or orthographic'
      );
      validatePackedView(
        id,
        'cameraParameters',
        cameraParameters,
        'float32',
        GPU_SPLAT_CAMERA_PARAMETER_LENGTH
      );
      validatePackedView(id, 'depth', depth, 'float32', width * height);
      validatePackedView(id, 'validity', validity, 'uint32', width * height);
      const statusPath = port ? 'depthRaster.status' : 'depthStatus';
      const depthStatus = snapshotSplatInputStatus(
        id,
        statusPath,
        port ? port.status : fields.depthStatus,
        DEPTH_LOSS_FIELDS
      );
      validateRequirement(
        id,
        !port || depthStatus.candidateOverflow !== undefined,
        'depthRaster.status.candidateOverflow must be given'
      );
      const depthLoss = DEPTH_LOSS_FIELDS.flatMap(field => {
        const view = depthStatus[field];
        return view === undefined
          ? []
          : [{path: `${statusPath}.${field}`, view, lossWhenZero: field === 'complete'}];
      });
      validateRequirement(
        id,
        depthLoss.length === 0 || output.status !== undefined,
        `output.status.candidateOverflow is required with ${statusPath}`
      );
      const depthStatusViews = Object.fromEntries(
        Object.entries(depthStatus).map(([field, view]) => [`${statusPath}.${field}`, view])
      );
      validateOutput(id, output, width * height, {
        depth,
        validity,
        cameraParameters,
        ...depthStatusViews,
        parameters: base.parameters
      });
      this.props = {
        ...base,
        method: 'depth',
        width,
        height,
        depth,
        validity,
        cameraKind,
        cameraParameters,
        depthLoss,
        depthStatusViews,
        output
      };
      this.estimatedCommandNodeCount =
        1 + Number(base.parameters === undefined) + Number(depthLoss.length > 1);
      this.literals = getGPUSplatNormalsParameterValues(base.parameters ? {} : fields, id);
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the normal calculation and all raster and status writers. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, literals} = this;
    return props.method === 'covariance'
      ? getCovarianceNormalNodes(graph, id, props, literals)
      : getDepthNormalNodes(graph, id, props, literals);
  }
}
