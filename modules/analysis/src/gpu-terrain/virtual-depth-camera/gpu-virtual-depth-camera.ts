// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUVerticalDatumMetadata} from '../../analysis-core/contracts/vertical-datum';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRasterBufferBandNodes,
  validateRasterBandBelongsToGraph
} from '../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  getVirtualDepthCameraSurfaceBody,
  getVirtualDepthCameraTraceDeclarations,
  VIRTUAL_DEPTH_CAMERA_STATUS_BODY,
  VIRTUAL_DEPTH_CAMERA_SURFACE_DECLARATIONS,
  VIRTUAL_DEPTH_CAMERA_TRACE_BODY
} from './virtual-depth-camera-kernels';
import {
  DEFAULT_RAY_ITERATIONS,
  getVirtualDepthCameraGridInverse,
  GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH,
  MAXIMUM_IMAGE_DIMENSION,
  MAXIMUM_IMAGE_PIXEL_COUNT,
  MAXIMUM_RAY_ITERATIONS,
  VIRTUAL_DEPTH_CAMERA_ID
} from './virtual-depth-camera-parameters';

const OPERATION = 'GPUVirtualDepthCamera';
const STATUS_FIELDS = ['complete', 'iterationCount', 'converged', 'iterationLimitReached'] as const;
/** A radius-zero stencil or texture gather uses one published dispatch per band. */
const RASTER_CANONICALIZATION_NODE_ALLOWANCE = 1;
// At 2^22 pixels, a packed unmasked uint32 max takes at most three hierarchical
// reduction levels (256 lanes each) plus result publication. See the published GPUReduction.
const STATUS_REDUCTION_NODE_ALLOWANCE = 4;

/** Each field is a caller-owned one-row uint32 view. */
export type GPUVirtualDepthCameraStatus = Required<
  GPUCompletenessStatusPort & GPUIterationStatusPort
>;

/** Caller-owned, row-major image columns with `imageWidth * imageHeight` rows each. */
export type GPUVirtualDepthCameraOutput = {
  /** Noisy optical-axis depth in native units. NaN when validity is zero. */
  depth: GraphDataView<'float32'>;
  /** Clean acute incidence angle in radians, measured from the facet normal. NaN when invalid. */
  incidenceAngle: GraphDataView<'float32'>;
  /** One for a measured return and zero for a miss, dropout, unresolved ray, or invalid camera. */
  validity: GraphDataView<'uint32'>;
  /**
   * `iterationCount` is the largest number of traversal steps taken by any one ray.
   * `iterationLimitReached` is one if a ray still had steps to take at its budget.
   * `complete` and `converged` are one when all rays are resolved with usable camera words.
   * Holes in the defined surface, clipping and sensor dropout are resolved outcomes.
   */
  status: GPUVirtualDepthCameraStatus;
};

/** Construction-time topology and borrowed inputs/outputs for a virtual depth image. */
export type GPUVirtualDepthCameraProps = {
  id?: string;
  /** Defaults to planar native distances. The world axes and height use the same linear unit. */
  spatialContext?: GPUSpatialContext;
  /** Source raster grid. Its affine determines the actual column and row directions. */
  grid: GPURasterMetadata;
  /** Defaults to uniform. The perspective model requires a single Cartesian metric. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Terrain elevation band, including optional validity and calibration. */
  elevation: GPURasterBand;
  /** Relative height above terrain on the same grid. Use valid zero samples outside buildings. */
  buildingHeights?: GPURasterBand;
  imageWidth: number;
  imageHeight: number;
  /** Maximum traversal steps per ray, in [0, 4096]. Defaults to 1024. Corner checks share the step. */
  maximumIterations?: number;
  /** Words from getGPUVirtualDepthCameraParameterValues, normally backed by a GPUParameterBuffer. */
  parameters: GraphDataView<'uint32'>;
  output: GPUVirtualDepthCameraOutput;
};

function snapshotCameraBand(
  id: string,
  name: string,
  band: GPURasterBand & GPUVerticalDatumMetadata,
  grid: GPURasterMetadata
): GPURasterBand {
  validateRequirement(
    id,
    band !== null && typeof band === 'object',
    `${name} must be a raster band`
  );
  const {storage, ...fields} = captureConstructionFields(band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset',
    'verticalDatum'
  ]);
  validateRequirement(
    id,
    storage !== undefined && storage !== null,
    `${name}.storage must be a buffer or texture`
  );
  const kind = storage.kind;
  validateRequirement(
    id,
    kind === 'buffer' || kind === 'texture',
    `${name}.storage must be a buffer or texture`
  );
  const capturedStorage =
    kind === 'buffer'
      ? {kind, ...captureConstructionFields(storage, ['values'])}
      : {kind, ...captureConstructionFields(storage, ['view', 'channel'])};
  // GPURaster checks the format and storage correspondence of this captured band.
  const captured = {...fields, storage: capturedStorage} as GPURasterBand;
  validateRequirement(id, captured.id?.length > 0, `${name}.id must be nonempty`);
  if (captured.scale !== undefined) validateFiniteNumber(id, `${name}.scale`, captured.scale);
  if (captured.offset !== undefined) validateFiniteNumber(id, `${name}.offset`, captured.offset);
  if (captured.storage.kind === 'texture') {
    const texture = captured.storage.view?.texture;
    validateRequirement(
      id,
      texture !== undefined && (texture.usage & Texture.SAMPLE) !== 0,
      `${name}.storage.view.texture.usage must include Texture.SAMPLE`
    );
  } else {
    validateSinglePackedView(
      captured.storage.values,
      [captured.format],
      `${id} ${name}.storage.values`,
      id
    );
    validateViewLength(
      id,
      `${name}.storage.values`,
      captured.storage.values,
      grid.width * grid.height
    );
  }
  if (captured.validity !== undefined) {
    validateSinglePackedView(captured.validity, ['uint32'], `${id} ${name}.validity`, id);
    validateViewLength(id, `${name}.validity`, captured.validity, grid.width * grid.height);
  }
  // The published raster validates sample format/count, texture extent/channel, nodata and ownership.
  new GPURaster({id, metadata: grid, bands: [{...captured, id: name}]});
  return captured;
}

/**
 * Traces one pinhole ray per image pixel through a planar raster of terrain plus optional
 * relative building height. Pixel centers are vertices of a piecewise planar heightfield.
 * Each square joins (column, row) to (column+1, row+1) along its diagonal. Only triangles
 * with three valid vertices participate. The scene ends at the outer line of pixel centers.
 * This 2.5D model represents building roofs and interpolated height transitions.
 *
 * The bounded grid walk tests both facets in each visited cell and returns the nearest
 * noncoplanar intersection inside the axial depth interval. Along a shared cell edge, the
 * walk uses its increasing-index side, clamped at the outer edge. At simultaneous column
 * and row crossings it checks all incident facets as part of that step. Corner ties prefer
 * the current cell, column neighbor, row neighbor and diagonal neighbor in traversal order,
 * and the column facet within each cell. At an entry corner the outgoing cell is current.
 *
 * Compile-time fields include grid and image dimensions, spatialContext, cellSizeMode,
 * band metadata, maximumIterations and view identities. Per-frame data includes terrain and
 * building samples and validity plus the packed camera, affine and sensor calibration.
 */
export class GPUVirtualDepthCamera implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly grid: GPURasterMetadata;
  private readonly elevation: GPURasterBand;
  private readonly buildingHeights?: GPURasterBand;
  private readonly parameters: GraphDataView<'uint32'>;
  private readonly output: GPUVirtualDepthCameraOutput;
  private readonly imageWidth: number;
  private readonly imagePixelCount: number;
  private readonly maximumIterations: number;

  constructor(props: GPUVirtualDepthCameraProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'grid',
      'cellSizeMode',
      'elevation',
      'buildingHeights',
      'imageWidth',
      'imageHeight',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? VIRTUAL_DEPTH_CAMERA_ID;
    this.id = id;
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateRequirement(
      id,
      fields.cellSizeMode === undefined || fields.cellSizeMode === 'uniform',
      'cellSizeMode must be uniform'
    );
    validateRequirement(id, Boolean(fields.grid), 'grid must specify raster dimensions and affine');
    const gridFields = captureConstructionFields(fields.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    const {affine} = gridFields;
    validateRequirement(id, affine?.length === 6, 'grid.affine must contain six finite values');
    const grid = {...gridFields, affine: Object.freeze([...affine] as GPURasterMetadata['affine'])};
    getVirtualDepthCameraGridInverse(id, grid);
    this.grid = grid;
    this.elevation = snapshotCameraBand(id, 'elevation', fields.elevation, grid);
    this.buildingHeights =
      fields.buildingHeights === undefined
        ? undefined
        : snapshotCameraBand(id, 'buildingHeights', fields.buildingHeights, grid);

    validateCapacity(id, 'imageWidth', fields.imageWidth, 1, MAXIMUM_IMAGE_DIMENSION);
    validateCapacity(id, 'imageHeight', fields.imageHeight, 1, MAXIMUM_IMAGE_DIMENSION);
    const imagePixelCount = fields.imageWidth * fields.imageHeight;
    validateMaximumCount(
      id,
      'imageWidth * imageHeight',
      imagePixelCount,
      MAXIMUM_IMAGE_PIXEL_COUNT
    );
    this.imageWidth = fields.imageWidth;
    this.imagePixelCount = imagePixelCount;

    this.maximumIterations = fields.maximumIterations ?? DEFAULT_RAY_ITERATIONS;
    validateCapacity(id, 'maximumIterations', this.maximumIterations, 0, MAXIMUM_RAY_ITERATIONS);
    validateSinglePackedView(fields.parameters, ['uint32'], `${id} parameters`, id);
    validateViewLength(
      id,
      'parameters',
      fields.parameters,
      GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH
    );
    this.parameters = fields.parameters;

    validateRequirement(
      id,
      Boolean(fields.output),
      'output must contain packed image and status views'
    );
    const output = captureConstructionFields(fields.output, [
      'depth',
      'incidenceAngle',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must contain four named one-row uint32 views'
    );
    validateStatusFields(
      id,
      output.status,
      STATUS_FIELDS,
      name => `output.status.${String(name)} must be one of ${STATUS_FIELDS.join(', ')}`
    );
    const status = captureConstructionFields(output.status, STATUS_FIELDS);
    const imageViews = {
      'output.depth': output.depth,
      'output.incidenceAngle': output.incidenceAngle,
      'output.validity': output.validity
    };
    for (const [name, view] of Object.entries(imageViews)) {
      validateSinglePackedView(
        view,
        [name === 'output.validity' ? 'uint32' : 'float32'],
        `${id} ${name}`,
        id
      );
      validateViewLength(id, name, view, imagePixelCount);
    }
    const statusViews = {
      'output.status.complete': status.complete,
      'output.status.converged': status.converged,
      'output.status.iterationCount': status.iterationCount,
      'output.status.iterationLimitReached': status.iterationLimitReached
    };
    for (const [name, view] of Object.entries(statusViews)) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`, id);
      validateViewLength(id, name, view, 1);
    }
    const bandInputs = {
      'elevation.storage.values':
        this.elevation.storage.kind === 'buffer' ? this.elevation.storage.values : undefined,
      'elevation.validity': this.elevation.validity,
      'buildingHeights.storage.values':
        this.buildingHeights?.storage.kind === 'buffer'
          ? this.buildingHeights.storage.values
          : undefined,
      'buildingHeights.validity': this.buildingHeights?.validity
    };
    validateGraphOutputsDisjointFromInputs(
      id,
      {...imageViews, ...statusViews},
      {
        parameters: fields.parameters,
        ...bandInputs
      }
    );
    validateDisjointWritableViews(id, {...imageViews, ...statusViews}, {separateDispatches: true});
    validateDisjointWritableViews(id, imageViews, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
    this.output = {...output, status};
    this.estimatedCommandNodeCount =
      3 +
      STATUS_REDUCTION_NODE_ALLOWANCE +
      RASTER_CANONICALIZATION_NODE_ALLOWANCE * (this.buildingHeights ? 2 : 1);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares band calibration, surface assembly, per-pixel tracing and status publication. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, grid, elevation, buildingHeights, imagePixelCount, output, parameters} = this;
    const cellCount = grid.width * grid.height;
    validateTerrainBindings(
      graph,
      id,
      {elevation, buildingHeights, parameters, output},
      {
        'canonical raster plane': cellCount * Float32Array.BYTES_PER_ELEMENT,
        'ray evidence': imagePixelCount * Uint32Array.BYTES_PER_ELEMENT
      }
    );
    validateRasterBandBelongsToGraph(id, graph, elevation, []);
    if (buildingHeights) validateRasterBandBelongsToGraph(id, graph, buildingHeights, []);
    const canonicalElevation = getRasterBufferBandNodes(
      graph,
      `${id}-terrain`,
      elevation,
      grid,
      'reuse-canonical'
    );
    const canonicalBuildings = buildingHeights
      ? getRasterBufferBandNodes(graph, `${id}-buildings`, buildingHeights, grid, 'reuse-canonical')
      : undefined;
    const surfaceHeights = createTransientView(
      graph,
      `${id}-surface-heights`,
      'float32',
      cellCount
    );
    const rayEvidence = createTransientView(graph, `${id}-ray-evidence`, 'uint32', imagePixelCount);
    const maximumEvidence = createTransientView(graph, `${id}-maximum-evidence`, 'uint32', 1);
    const surfaceNode = createWGSLKernelNode(graph, {
      id: `${id}-assemble-surface`,
      operation: OPERATION,
      variant: canonicalBuildings ? 'terrain-and-buildings' : 'terrain',
      invocationCount: cellCount,
      bindings: [
        {
          name: 'elevationValues',
          view: canonicalElevation.band.storage.values,
          type: 'f32',
          access: 'read'
        },
        {
          name: 'elevationValidity',
          view: canonicalElevation.band.validity!,
          type: 'u32',
          access: 'read'
        },
        ...(canonicalBuildings
          ? [
              {
                name: 'buildingValues',
                view: canonicalBuildings.band.storage.values,
                type: 'f32',
                access: 'read'
              } as const,
              {
                name: 'buildingValidity',
                view: canonicalBuildings.band.validity!,
                type: 'u32',
                access: 'read'
              } as const
            ]
          : []),
        {name: 'surfaceHeights', view: surfaceHeights, type: 'f32', access: 'read_write'}
      ],
      declarations: VIRTUAL_DEPTH_CAMERA_SURFACE_DECLARATIONS,
      body: getVirtualDepthCameraSurfaceBody(Boolean(canonicalBuildings))
    });
    const traceNode = createWGSLKernelNode(graph, {
      id: `${id}-trace`,
      operation: OPERATION,
      variant: 'trace',
      invocationCount: imagePixelCount,
      workgroupSize: 64,
      bindings: [
        {name: 'surfaceHeights', view: surfaceHeights, type: 'f32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'depthOutput', view: output.depth, type: 'f32', access: 'read_write'},
        {name: 'angleOutput', view: output.incidenceAngle, type: 'f32', access: 'read_write'},
        {name: 'validityOutput', view: output.validity, type: 'u32', access: 'read_write'},
        {name: 'rayEvidence', view: rayEvidence, type: 'u32', access: 'read_write'}
      ],
      declarations: getVirtualDepthCameraTraceDeclarations(
        grid.width,
        grid.height,
        this.imageWidth,
        this.maximumIterations
      ),
      body: VIRTUAL_DEPTH_CAMERA_TRACE_BODY
    });
    // Every exhausted ray has already taken maximumIterations steps. Invalid parameter
    // evidence is frame-wide. An unsigned max therefore preserves the count and exhaustion.
    const reduction = new GPUReduction({
      id: `${id}-reduce-evidence`,
      input: rayEvidence,
      output: maximumEvidence,
      operation: 'max'
    });
    const statusNode = createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'publish-status',
      invocationCount: 1,
      bindings: [
        {name: 'maximumEvidence', view: maximumEvidence, type: 'u32', access: 'read'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {name: 'converged', view: output.status.converged, type: 'u32', access: 'read_write'},
        {
          name: 'iterationCount',
          view: output.status.iterationCount,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'iterationLimitReached',
          view: output.status.iterationLimitReached,
          type: 'u32',
          access: 'read_write'
        }
      ],
      body: VIRTUAL_DEPTH_CAMERA_STATUS_BODY
    });
    return [
      ...canonicalElevation.nodes,
      ...(canonicalBuildings?.nodes ?? []),
      surfaceNode,
      traceNode,
      ...reduction.getCommandNodes(graph),
      statusNode
    ];
  }
}
