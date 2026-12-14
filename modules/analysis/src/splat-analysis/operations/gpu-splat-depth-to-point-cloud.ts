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
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatDepthRasterPort} from './gpu-splat-depth';
import {
  getDepthToPointCloudNodes,
  MAXIMUM_LOSS_VIEWS_PER_PASS,
  type DepthToPointCloudInputs
} from './gpu-splat-depth-to-point-cloud-nodes';
import {validateSplatImageSize, type GPUSplatCameraKind} from './splat-camera';
import {createSplatInputStatusReader, validateSplatDepthStatus} from './splat-frame-port';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS
} from './splat-limits';
import {validateSplatWritableStatus} from './splat-scene';

const IDENTIFIER = 'gpu-splat-depth-to-point-cloud';

// At most 8192² rows: four 256-way levels, then one reduction publish or three scan offsets.
const MAXIMUM_REDUCTION_NODES = 5;
const MAXIMUM_SCAN_NODES = 7;

type PointColumns = {
  /** Packed scene-frame xyz. Fixed holes and unused compact rows contain NaN. */
  positions: GraphDataView<'float32x3'>;
  /** Optional packed scene-frame xyz normals. Missing rows contain zeros. */
  normals?: GraphDataView<'float32x3'>;
  /** Optional gathered normal availability. Missing rows contain zero. */
  normalValidity?: GraphDataView<'uint32'>;
  /** Optional packed RGBA. Missing rows contain zeros. */
  colors?: GraphDataView<'float32x4'>;
  /** Optional gathered colour availability. Missing rows contain zero. */
  colorValidity?: GraphDataView<'uint32'>;
};

type DepthStatus = {
  /** Number of unmasked pixels with bad depth over the entire input raster, before striding. */
  invalidDepthCount: GPUStatusScalar;
  /** One when an upstream depth, normal or colour source reports candidate loss. */
  candidateOverflow?: GPUStatusScalar;
};

type FixedOutput = PointColumns & {
  /** One per sampled pixel. One marks a usable point and zero marks a hole. */
  validity: GraphDataView<'uint32'>;
  /** Depth and upstream loss diagnostics, rewritten on each run. */
  status: DepthStatus;
  ids?: never;
};

type CompactOutput = PointColumns & {
  /** Original raster indices for the live points, in row-major order. */
  ids: GPUCompactOutput['ids'];
  /** Compact counts, overflow and diagnostics, rewritten on each run. */
  status: Required<Pick<GPUCompactOutput['status'], 'count' | 'requiredCount' | 'overflow'>> &
    DepthStatus;
  validity?: never;
};

/** Caller-owned packed point columns and status for one of the two output layouts. */
export type GPUSplatDepthToPointCloudOutput = FixedOutput | CompactOutput;

/** Optional raster loss evidence, including projection precision culls and a completeness certificate. */
export type GPUSplatDepthToPointCloudRasterStatus = Partial<
  Pick<GPUBoundedResultStatusPort, (typeof SHARED_LOSS_FIELDS)[number]>
> & {precisionCullCount?: GPUStatusScalar};

type RawDepthInputs = {
  /** Camera projection kind. */
  cameraKind: Exclude<GPUSplatCameraKind, 'slice'>;
  /** Packed float32 camera from getGPUSplatCameraParameterValues. */
  cameraParameters: GraphDataView<'float32'>;
  /** Raster columns. */
  width: number;
  /** Raster rows, starting at the top. */
  height: number;
  /** Packed depths in row-major order. */
  depth: GraphDataView<'float32'>;
  /** Input validity. Nonzero keeps a pixel. */
  validity: GraphDataView<'uint32'>;
  /** Explicit depth convention. Range is rejected at construction. */
  depthKind: 'z' | 'range';
  /** Optional upstream status for the raw depth raster. */
  depthStatus?: GPUSplatDepthToPointCloudRasterStatus;
};

const DEPTH_FIELDS = [
  'cameraKind',
  'cameraParameters',
  'width',
  'height',
  'depth',
  'validity',
  'depthKind'
] as const;
const SHARED_LOSS_FIELDS = ['overflow', 'candidateOverflow', 'complete'] as const;
const LOSS_FIELDS = [...SHARED_LOSS_FIELDS, 'precisionCullCount'] as const;
const FIXED_STATUS_FIELDS = ['invalidDepthCount', 'candidateOverflow'] as const;
const COMPACT_STATUS_FIELDS = [
  ...FIXED_STATUS_FIELDS,
  'count',
  'requiredCount',
  'overflow'
] as const;

/** Inputs and caller-owned destinations for unprojecting one depth raster. */
export type GPUSplatDepthToPointCloudProps = {
  /** Graph node and validation message prefix. */
  id?: string;
  /** Local Cartesian coordinates in a linear unit. Defaults to the native planar context. */
  spatialContext?: GPUSpatialContext;
  /** Sample rows and columns divisible by this integer. Defaults to one. */
  stride?: number;
  /** Optional xyz normal raster, supplied together with output.normals. */
  normals?: GraphDataView<'float32x3'>;
  /** Space of the input normals. Defaults to scene. */
  normalSpace?: 'camera' | 'scene';
  /** Optional normal-raster validity. Requires normals and output.normalValidity. */
  normalValidity?: GraphDataView<'uint32'>;
  /** Optional upstream loss evidence for normals. */
  normalStatus?: GPUSplatDepthToPointCloudRasterStatus;
  /** Optional RGBA raster, supplied together with output.colors. */
  colors?: GraphDataView<'float32x4'>;
  /** Optional colour-raster validity. Requires colors and output.colorValidity. */
  colorValidity?: GraphDataView<'uint32'>;
  /** Optional upstream loss evidence for colors. */
  colorStatus?: GPUSplatDepthToPointCloudRasterStatus;
} & (
  | (RawDepthInputs & {depthRaster?: never})
  | ({
      /** A z product from GPUSplatDepth with its camera, validity and loss evidence. */
      depthRaster: GPUSplatDepthRasterPort & {
        readonly status: GPUSplatDepthToPointCloudRasterStatus;
      };
    } & {[Field in keyof RawDepthInputs]?: never})
) &
  (
    | {
        /** Keep one output row per sampled pixel. The default. */ compact?: false;
        output: FixedOutput;
      }
    | {
        /** Gather usable sampled points into a capacity-bounded prefix. */ compact: true;
        output: CompactOutput;
      }
  );

function snapshotOutput(
  id: string,
  output: GPUSplatDepthToPointCloudOutput,
  compact: boolean
): GPUSplatDepthToPointCloudOutput {
  validateRequirement(id, output != null, 'output must be given');
  const fields = captureConstructionFields(output, [
    'positions',
    'normals',
    'normalValidity',
    'colors',
    'colorValidity',
    'validity',
    'ids',
    'status'
  ]);
  const {status: suppliedStatus} = fields;
  validateSplatWritableStatus(
    id,
    suppliedStatus,
    compact ? COMPACT_STATUS_FIELDS : FIXED_STATUS_FIELDS
  );
  if (compact) {
    validateRequirement(
      id,
      fields.validity === undefined,
      'output.validity is only for fixed output'
    );
    validateRequirement(id, fields.ids !== undefined, 'output.ids is required for compact output');
    const status = captureConstructionFields(
      suppliedStatus as CompactOutput['status'],
      COMPACT_STATUS_FIELDS
    );
    return {...fields, validity: undefined, ids: fields.ids, status};
  }
  validateRequirement(id, fields.ids === undefined, 'output.ids is only for compact output');
  validateRequirement(
    id,
    fields.validity !== undefined,
    'output.validity is required for fixed output'
  );
  return {
    ...fields,
    ids: undefined,
    validity: fields.validity,
    status: captureConstructionFields(suppliedStatus, FIXED_STATUS_FIELDS)
  };
}

/**
 * Turns the surface observed in a depth raster into local scene-frame points. At pixel centre
 * `(u, v) = (column + 0.5, row + 0.5)`, perspective camera xyz is
 * `((u - cx) d / fx, (v - cy) d / fy, d)`; orthographic xyz is
 * `((u - cx) sx, (v - cy) sy, d)`. For the rigid scene-to-camera transform `[R | t]`,
 * scene xyz is `Rᵀ (cameraXYZ - t)`. Camera-space normals use `Rᵀ normal`.
 *
 * Per-frame: the contents of the camera, depth, validity, normal and colour views and any
 * supplied upstream status scalars. Compile-time: id, spatialContext, raw camera kind and shape
 * or depthRaster metadata, stride, compact, normalSpace, and all view identities and lengths.
 * Pass a GPUSplatDepth product descriptor or supply raw views with explicit depthKind 'z'.
 * Range is rejected. The live camera uses GPU_SPLAT_CAMERA_PARAMETER_LENGTH = 24 packed words.
 * Width, height and stride are integers in [1, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS = 8192],
 * bounding pixel coordinates and addressing. Active views and scratch must fit the device's
 * storage binding limit. Compact capacity ranges from zero to the sampled pixel count.
 *
 * Zero input validity masks the sample. Entire-raster invalidDepthCount counts nonzero validity
 * with nonfinite depth or nonpositive perspective camera z, before striding. Signed ray extrema
 * may be valid Depth products but only positive perspective z is a forward observation.
 * Orthographic depths can be signed. Unprojection requires finite float32 camera coordinates
 * and inverse-transform intermediates. Unrepresentable positions are omitted.
 * Small camera offsets can disappear when subtracting a large translation before rotation.
 * Rebase the scene and camera with GPUSplatTransform to keep the transpose basis error well
 * below a pixel, using the orthographic estimate `3 * 2^-23 * ||cameraPoint - translation||₂ /
 * min(sx, sy)` or the local perspective projection scale including depth sensitivity.
 *
 * Attribute validity is independent of geometry. Missing attributes are zero-filled and their
 * supplied output flags are cleared. Without an input attribute validity view, the attribute
 * is present wherever the point is usable. Normals preserve magnitude and colours are copied.
 * Fixed holes and compact tails have NaN xyz. Compact count is the live prefix, requiredCount
 * is the number of usable sampled points before truncation, and overflow reports cloud capacity loss.
 * candidateOverflow flags nonzero upstream overflow, candidateOverflow or precisionCullCount,
 * or zero complete from depth, normals and colours. The bounded results are still written.
 * The flag is required when any loss view participates and receives zero if requested without
 * evidence. All accepted status and validity words are rewritten on every run.
 *
 * Calculations and positions use float32 in a local linear Cartesian frame. Use GPUSplatTransform
 * to keep a distant scene near its origin for precision. This operation handles one packed
 * raster per column and performs no rendering, reprojection or camera near/far clipping.
 */
export class GPUSplatDepthToPointCloud implements GPUCommandNodeProducer {
  /** Graph node and validation message prefix. */
  readonly id: string;
  /** Resolved local linear Cartesian scene context. */
  readonly spatialContext: GPUSpatialContext;
  /** Conservative node count, including the published scan and reduction. */
  readonly estimatedCommandNodeCount: number;
  private readonly inputs: DepthToPointCloudInputs;
  private readonly sampledWidth: number;
  private readonly sampledCount: number;

  /** Snapshots all view identities and compile-time options, then validates the layouts. */
  constructor(props: GPUSplatDepthToPointCloudProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'spatialContext',
      ...DEPTH_FIELDS,
      'depthRaster',
      'depthStatus',
      'stride',
      'compact',
      'normals',
      'normalSpace',
      'normalValidity',
      'normalStatus',
      'colors',
      'colorValidity',
      'colorStatus',
      'output'
    ]);
    const id = fields.id ?? IDENTIFIER;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(
      id,
      this.spatialContext.frame?.unit?.degreesPerUnit === undefined,
      'spatialContext.frame units must be linear'
    );
    const {
      depthRaster,
      depthStatus,
      normals,
      normalValidity,
      normalStatus,
      colors,
      colorValidity,
      colorStatus,
      stride = 1,
      compact = false,
      normalSpace = 'scene'
    } = fields;
    if (depthRaster !== undefined) {
      validateRequirement(
        id,
        depthRaster !== null && typeof depthRaster === 'object',
        'depthRaster must be an object'
      );
      validateRequirement(
        id,
        DEPTH_FIELDS.every(name => fields[name] === undefined) && depthStatus === undefined,
        'supply either depthRaster or raw depth views and metadata'
      );
    }
    const port = depthRaster && captureConstructionFields(depthRaster, [...DEPTH_FIELDS, 'status']);
    const depthInputs = port ?? (fields as RawDepthInputs);
    const {width, height, cameraKind, cameraParameters, depth, validity, depthKind} = depthInputs;
    validateRequirement(
      id,
      depthKind === 'z',
      `${port ? 'depthRaster.depthKind' : 'depthKind'} must be 'z'; range is unsupported`
    );
    validateSplatImageSize(id, width, height);
    validateCapacity(
      id,
      'stride',
      stride,
      1,
      GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
      'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS'
    );
    validateRequirement(
      id,
      cameraKind === 'perspective' || cameraKind === 'orthographic',
      "cameraKind must be 'perspective' or 'orthographic'"
    );
    validateRequirement(
      id,
      normalSpace === 'camera' || normalSpace === 'scene',
      "normalSpace must be 'camera' or 'scene'"
    );
    validateRequirement(id, typeof compact === 'boolean', 'compact must be a boolean');

    const pixelCount = width * height;
    this.sampledWidth = Math.ceil(width / stride);
    this.sampledCount = this.sampledWidth * Math.ceil(height / stride);
    const output = snapshotOutput(id, fields.output, compact);
    validateSinglePackedView(output.positions, ['float32x3'], `${id} output.positions`);
    const capacity = output.positions.length;
    if (compact) {
      validateCapacity(
        id,
        'output.positions.length',
        capacity,
        0,
        this.sampledCount,
        'sampled pixel count'
      );
    } else {
      validateViewLength(id, 'output.positions', output.positions, this.sampledCount);
    }
    for (const [name, raster, destination, inputValidity, outputValidity, status] of [
      ['normals', normals, output.normals, normalValidity, output.normalValidity, normalStatus],
      ['colors', colors, output.colors, colorValidity, output.colorValidity, colorStatus]
    ] as const) {
      validateRequirement(
        id,
        (raster === undefined) === (destination === undefined),
        `${name} and output.${name} must be supplied together`
      );
      const prefix = name === 'normals' ? 'normal' : 'color';
      validateRequirement(
        id,
        raster !== undefined ||
          (inputValidity === undefined && outputValidity === undefined && status === undefined),
        `${prefix}Validity, output.${prefix}Validity and ${prefix}Status require ${name}`
      );
      validateRequirement(
        id,
        inputValidity === undefined || outputValidity !== undefined,
        `output.${prefix}Validity is required with ${prefix}Validity`
      );
    }
    const readStatus = createSplatInputStatusReader(id);
    const depthStatusPath = port ? 'depthRaster.status' : 'depthStatus';
    const depthStatusSnapshot = readStatus(
      depthStatusPath,
      port ? port.status : depthStatus,
      LOSS_FIELDS
    );
    if (port) validateSplatDepthStatus(id, depthStatusPath, depthStatusSnapshot);
    const upstreamStatus = [
      [depthStatusPath, depthStatusSnapshot],
      ['normalStatus', readStatus('normalStatus', normalStatus, LOSS_FIELDS)],
      ['colorStatus', readStatus('colorStatus', colorStatus, LOSS_FIELDS)]
    ] as const;
    const lossEvidence = upstreamStatus.flatMap(([name, snapshot]) =>
      LOSS_FIELDS.flatMap(field => {
        const view = snapshot[field];
        return view === undefined
          ? []
          : [{path: `${name}.${field}`, view, lossWhenZero: field === 'complete'}];
      })
    );
    const upstreamStatusViews = Object.fromEntries(
      upstreamStatus.flatMap(([path, snapshot]) =>
        Object.entries(snapshot).map(([field, view]) => [`${path}.${field}`, view] as const)
      )
    );
    const {candidateOverflow} = output.status;
    validateRequirement(
      id,
      lossEvidence.length === 0 || candidateOverflow !== undefined,
      'output.status.candidateOverflow is required with upstream raster loss evidence'
    );

    const lossViews = Object.fromEntries(lossEvidence.map(({path, view}) => [path, view]));
    const inputViews = {
      cameraParameters,
      depth,
      validity,
      normals,
      normalValidity,
      colors,
      colorValidity
    };
    const outputColumns = {
      'output.ids': output.ids,
      'output.validity': output.validity,
      'output.normals': output.normals,
      'output.normalValidity': output.normalValidity,
      'output.colors': output.colors,
      'output.colorValidity': output.colorValidity
    };
    const compactStatus =
      output.ids !== undefined
        ? {
            'output.status.count': output.status.count,
            'output.status.requiredCount': output.status.requiredCount,
            'output.status.overflow': output.status.overflow
          }
        : {};
    const outputStatus = {
      ...compactStatus,
      'output.status.invalidDepthCount': output.status.invalidDepthCount,
      ...(candidateOverflow === undefined
        ? {}
        : {'output.status.candidateOverflow': candidateOverflow})
    };
    const viewChecks = [
      ['cameraParameters', cameraParameters, 'float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH],
      ['depth', depth, 'float32', pixelCount],
      ['validity', validity, 'uint32', pixelCount],
      ...(normalValidity === undefined
        ? []
        : [['normalValidity', normalValidity, 'uint32', pixelCount] as const]),
      ...(colorValidity === undefined
        ? []
        : [['colorValidity', colorValidity, 'uint32', pixelCount] as const]),
      ...(output.normalValidity === undefined
        ? []
        : [['output.normalValidity', output.normalValidity, 'uint32', capacity] as const]),
      ...(output.colorValidity === undefined
        ? []
        : [['output.colorValidity', output.colorValidity, 'uint32', capacity] as const]),
      ...(normals === undefined ? [] : [['normals', normals, 'float32x3', pixelCount] as const]),
      ...(colors === undefined ? [] : [['colors', colors, 'float32x4', pixelCount] as const]),
      ...(output.ids === undefined
        ? [['output.validity', output.validity, 'uint32', capacity] as const]
        : [['output.ids', output.ids, 'uint32', capacity] as const]),
      ...(output.normals === undefined
        ? []
        : [['output.normals', output.normals, 'float32x3', capacity] as const]),
      ...(output.colors === undefined
        ? []
        : [['output.colors', output.colors, 'float32x4', capacity] as const]),
      ...Object.entries(outputStatus).map(([name, view]) => [name, view, 'uint32', 1] as const)
    ] as const;
    for (const [name, view, format, length] of viewChecks) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    const outputViews = {'output.positions': output.positions, ...outputColumns, ...outputStatus};
    const allInputViews = {...inputViews, ...upstreamStatusViews};
    validateGraphOutputsDisjointFromInputs(id, outputViews, allInputViews);
    validateDisjointWritableViews(id, outputViews, {separateDispatches: true});
    // Aligned bindings may share a prefix when different passes write disjoint words.
    validateDisjointWritableViews(id, compactStatus, {strictAlignedBindings: true});
    if (capacity > 0) {
      validateDisjointWritableViews(
        id,
        {
          'output.positions': output.positions,
          'output.ids': output.ids,
          'output.validity': output.validity
        },
        {strictAlignedBindings: true}
      );
    }
    if (capacity > 0) {
      for (const attributeOutputs of [
        {'output.normals': output.normals, 'output.normalValidity': output.normalValidity},
        {'output.colors': output.colors, 'output.colorValidity': output.colorValidity}
      ]) {
        validateDisjointWritableViews(id, attributeOutputs, {strictAlignedBindings: true});
        validateGraphOutputsDisjointFromInputs(id, attributeOutputs, {
          'output.validity': output.validity,
          'output.ids': output.ids,
          'output.status.count': output.ids === undefined ? undefined : output.status.count
        });
      }
    }
    const namedViews = {...allInputViews, ...outputViews};
    const boundViews: Record<string, GraphDataView | undefined> = {
      ...inputViews,
      ...lossViews,
      ...outputViews
    };
    if (capacity === 0) {
      for (const name of [
        'normals',
        'normalValidity',
        'colors',
        'colorValidity',
        'output.positions',
        'output.ids',
        'output.normals',
        'output.normalValidity',
        'output.colors',
        'output.colorValidity'
      ]) {
        delete boundViews[name];
      }
    }
    this.inputs = {
      cameraParameters,
      depth,
      validity,
      normals,
      normalValidity,
      colors,
      colorValidity,
      width,
      height,
      cameraKind,
      stride,
      normalSpace,
      output,
      lossEvidence,
      namedViews,
      boundViews
    };
    this.estimatedCommandNodeCount =
      1 +
      MAXIMUM_REDUCTION_NODES +
      (compact ? MAXIMUM_SCAN_NODES + 1 + Number(capacity > 0) : 0) +
      (capacity > 0 ? Number(normals !== undefined) + Number(colors !== undefined) : 0) +
      Number(candidateOverflow !== undefined) +
      Number(lossEvidence.length > MAXIMUM_LOSS_VIEWS_PER_PASS);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares parallel unprojection, optional stable compaction, and status publication. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getDepthToPointCloudNodes(graph, {
      ...this.inputs,
      id: this.id,
      sampledWidth: this.sampledWidth,
      sampledCount: this.sampledCount
    });
  }
}
