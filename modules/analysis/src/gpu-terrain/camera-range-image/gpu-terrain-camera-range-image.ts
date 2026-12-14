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
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  type GPUSpatialContext,
  resolveGPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRasterBandViews,
  getRasterBufferBandNodes,
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterBuffersDistinct,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {
  createRasterExtremaPyramidNodes,
  getGPURasterExtremaPyramidLayout,
  type GPURasterExtremaPyramidLayout
} from '../../raster-analysis/raster-pyramid/gpu-raster-extrema-pyramid';
import {
  getTerrainPyramidParameterScratch,
  validateTerrainBindings
} from '../terrain-processing/terrain-binding-preflight';
import {
  CAMERA_RANGE_IMAGE_PUBLISH_BODY,
  CAMERA_RANGE_IMAGE_PUBLISH_WGSL,
  CAMERA_RANGE_IMAGE_TRACE_BODY,
  getCameraRangeImageTraceWGSL
} from './camera-range-image-kernels';
import {
  CAMERA_RANGE_IMAGE_MAXIMUM_ITERATIONS,
  CAMERA_RANGE_IMAGE_OPERATION,
  getCameraRangeImageShape,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH,
  validateCameraRangeImageGrid
} from './camera-range-image-parameters';

const IMAGE_FLOAT_OUTPUT_KEYS = ['range', 'zDepth', 'hitEast', 'hitNorth', 'hitUp'] as const;
const IMAGE_OUTPUT_KEYS = [...IMAGE_FLOAT_OUTPUT_KEYS, 'sky', 'status'] as const;
const STATUS_KEYS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'unresolvedCount'
] as const;

/** Maximum nodes outside the pyramid levels: canonicalization, counter reset, trace and two publications. */
const FIXED_NODE_ALLOWANCE = 5;
/** Maximum auxiliary upload nodes of the fused pyramid reduction. */
const PYRAMID_UPLOAD_NODE_ALLOWANCE = 2;
/** The ray trace binds settings, DEM, max pyramid, summary, and four output bands. */
const TRACE_STORAGE_BINDING_COUNT = 8;
/** Side of the published raster canonicalization compute tile. */
const CANONICAL_RASTER_WORKGROUP_EDGE = 8;
/** The shared fused mip reduction assigns one lane to each cell of a 16 × 16 tile. */
const PYRAMID_WORKGROUP_SIZE = 256;
const LOCAL_METRIC_CONTEXT: GPUSpatialContext = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters'
};

/** Scalar status words, each a caller-owned packed uint32 view of length one. */
export type GPUTerrainCameraRangeImageStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_KEYS)[number]>
>;

/** Caller-owned destinations. Image bands have exactly width × height rows after stride. */
export type GPUTerrainCameraRangeImageOutput = {
  /** Straight-line range from the eye, in meters. No hit writes positive infinity. */
  range: GraphDataView<'float32'>;
  /** Projection of the eye-relative hit on the camera optical axis, in meters. No hit writes NaN. */
  zDepth: GraphDataView<'float32'>;
  /** Hit east of the eye in meters. No hit writes NaN. */
  hitEast: GraphDataView<'float32'>;
  /** Hit north of the eye in meters. No hit writes NaN. */
  hitNorth: GraphDataView<'float32'>;
  /** Hit above the eye in meters. No hit writes NaN. */
  hitUp: GraphDataView<'float32'>;
  /** 0 for a published hit, 1 when there is no hit to publish. Consult status for completeness. */
  sky: GraphDataView<'uint32'>;
  /**
   * complete and converged are both 1 when every ray resolved a first hit or miss in the supplied
   * DEM. iterationCount is the maximum node visits plus parent returns for any one ray.
   * iterationLimitReached is 1 if any ray used its whole budget without resolving. Such rays
   * publish the nearest hit found so far. unresolvedCount includes exhausted rays and rays whose
   * packed parameters or hit coordinates could not be evaluated.
   */
  status: GPUTerrainCameraRangeImageStatus;
};

/** Shape, inputs and destinations of a camera range image. */
export type GPUTerrainCameraRangeImageProps = {
  /** Graph resource ID prefix. */
  id?: string;
  /** Local ENU grid, including its authoritative pixel-to-meter affine. */
  grid: GPURasterMetadata;
  /** Only planar local ENU meters with the native metric are supported. */
  spatialContext?: GPUSpatialContext;
  /** Only uniform ground meters are supported. */
  cellSizeMode?: 'uniform';
  /** Elevations in meters in the eye's vertical datum. Band validity, calibration and no-data are honored. */
  elevation: GPURasterBand;
  /** Camera width before striding. */
  imageWidth: number;
  /** Camera height before striding. */
  imageHeight: number;
  /**
   * Defaults to 1. Uses the pixel at floor(stride / 2) in each complete block of stride × stride.
   * Drops incomplete edge blocks.
   */
  stride?: number;
  /** Per-ray budget for block visits and parent returns. Defaults to 16384. */
  maximumIterations?: number;
  /** Packed per-frame camera and affine parameters from getGPUTerrainCameraRangeImageParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUTerrainCameraRangeImageOutput;
};

/**
 * Continuous first contact with the solid at or below a bilinear DEM. The supplied DEM footprint
 * spans its sample centers, and cells with any invalid corner are holes. Rays may enter the
 * footprint from outside. Casting includes both ends of the ground distance interval.
 *
 * Compile-time: grid, spatial context, cell-size mode, band metadata, image dimensions, stride,
 * maximumIterations and bound views. Per-frame: DEM and validity contents and the packed camera,
 * curvature, affine and distance values. Elevation must have the same vertical datum as the eye.
 */
export class GPUTerrainCameraRangeImage<Parameters = void>
  implements GPUCommandNodeProducer<Parameters>
{
  readonly id: string;
  readonly width: number;
  readonly height: number;
  readonly estimatedCommandNodeCount: number;
  private readonly graph: GPUCommandGraph<Parameters>;
  private readonly props: Pick<
    GPUTerrainCameraRangeImageProps,
    'grid' | 'elevation' | 'parameters' | 'output'
  >;
  private readonly stride: number;
  private readonly pixelCount: number;
  private readonly maximumIterations: number;
  private readonly layout: GPURasterExtremaPyramidLayout;

  constructor(graph: GPUCommandGraph<Parameters>, input: GPUTerrainCameraRangeImageProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'elevation',
      'imageWidth',
      'imageHeight',
      'stride',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? CAMERA_RANGE_IMAGE_OPERATION;
    const grid = snapshotRasterGrid(captured.grid);
    const elevation = snapshotRasterBand(captured.elevation);
    const parameters = captured.parameters;
    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must contain the caller-owned image bands and status'
    );
    const selectedOutput = captureConstructionFields(captured.output, IMAGE_OUTPUT_KEYS);
    validateRequirement(
      id,
      selectedOutput.status && typeof selectedOutput.status === 'object',
      'output.status must contain the five scalar status views'
    );
    validateStatusFields(
      id,
      selectedOutput.status,
      STATUS_KEYS,
      key => `output.status.${String(key)} is unsupported; use ${STATUS_KEYS.join(', ')}`
    );
    const status = captureConstructionFields(selectedOutput.status, STATUS_KEYS);
    const output = {...selectedOutput, status};

    const spatialContext = captured.spatialContext
      ? snapshotConstructionSpatialContext(captured.spatialContext)
      : LOCAL_METRIC_CONTEXT;
    resolveGPUSpatialContext(
      `${id} spatialContext`,
      {...spatialContext, units: spatialContext.units ?? 'meters'},
      {coordinateSpaces: ['planar'], units: ['meters'], measure: 'distance'}
    );
    validateRequirement(
      id,
      captured.cellSizeMode === undefined || captured.cellSizeMode === 'uniform',
      'cellSizeMode must be uniform for a local ENU grid'
    );
    validateCameraRangeImageGrid(id, grid);
    const stride = captured.stride ?? 1;
    const {width, height, pixelCount} = getCameraRangeImageShape(
      id,
      captured.imageWidth,
      captured.imageHeight,
      stride
    );
    const maximumIterations =
      captured.maximumIterations ?? GPU_TERRAIN_CAMERA_RANGE_IMAGE_DEFAULT_MAXIMUM_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      1,
      CAMERA_RANGE_IMAGE_MAXIMUM_ITERATIONS
    );

    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateViewLength(
      id,
      'parameters',
      parameters,
      GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH
    );
    for (const name of IMAGE_FLOAT_OUTPUT_KEYS) {
      validateSinglePackedView(output[name], ['float32'], `${id} output.${name}`, id);
      validateViewLength(id, `output.${name}`, output[name], pixelCount);
    }
    validateSinglePackedView(output.sky, ['uint32'], `${id} output.sky`, id);
    validateViewLength(id, 'output.sky', output.sky, pixelCount);
    for (const name of STATUS_KEYS) {
      validateSinglePackedView(status[name], ['uint32'], `${id} output.status.${name}`, id);
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    }
    if (elevation.scale !== undefined) validateFiniteNumber(id, 'elevation.scale', elevation.scale);
    if (elevation.offset !== undefined)
      validateFiniteNumber(id, 'elevation.offset', elevation.offset);
    if (elevation.storage.kind === 'texture') {
      validateRasterTextureBand(`${id} elevation`, elevation, grid);
    } else {
      new GPURaster({id: `${id} elevation`, metadata: grid, bands: [elevation]});
    }
    validateRasterBandBelongsToGraph(id, graph, elevation, []);
    const outputViews = [
      ...IMAGE_FLOAT_OUTPUT_KEYS.map(name => output[name]),
      output.sky,
      ...Object.values(status)
    ];
    validateGraphViewsBelongToGraph(id, graph, [parameters, ...outputViews]);
    validateRasterBuffersDistinct(id, outputViews, [parameters, ...getRasterBandViews(elevation)]);

    const layout = getGPURasterExtremaPyramidLayout(grid, {
      firstBlockSize: 1,
      footprint: 'bilinear'
    });
    const estimatedCommandNodeCount =
      layout.levels.length + PYRAMID_UPLOAD_NODE_ALLOWANCE + FIXED_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    const limits = graph.device.limits;
    validateCapacity(
      id,
      'device.limits.maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      TRACE_STORAGE_BINDING_COUNT
    );
    for (const limit of [
      'maxComputeInvocationsPerWorkgroup',
      'maxComputeWorkgroupSizeX'
    ] as const) {
      validateCapacity(id, `device.limits.${limit}`, limits[limit], PYRAMID_WORKGROUP_SIZE);
    }
    validateCapacity(
      id,
      'device.limits.maxComputeWorkgroupSizeY',
      limits.maxComputeWorkgroupSizeY,
      CANONICAL_RASTER_WORKGROUP_EDGE
    );
    for (const dimension of ['width', 'height'] as const) {
      validateMaximumCount(
        id,
        `grid.${dimension} canonicalization workgroups`,
        Math.ceil(grid[dimension] / CANONICAL_RASTER_WORKGROUP_EDGE),
        limits.maxComputeWorkgroupsPerDimension
      );
    }
    const props = {grid, elevation, parameters, output};
    validateTerrainBindings(graph, id, props, {
      'canonical elevation': Float32Array.BYTES_PER_ELEMENT * grid.width * grid.height,
      'max pyramid': Float32Array.BYTES_PER_ELEMENT * layout.length,
      'pyramid fused parameters': getTerrainPyramidParameterScratch(layout),
      'ray summary': Uint32Array.BYTES_PER_ELEMENT * 3,
      'output image band': Float32Array.BYTES_PER_ELEMENT * pixelCount,
      parameters: Float32Array.BYTES_PER_ELEMENT * GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH
    });

    this.id = id;
    this.graph = graph;
    this.props = props;
    this.width = width;
    this.height = height;
    this.pixelCount = pixelCount;
    this.stride = stride;
    this.maximumIterations = maximumIterations;
    this.layout = layout;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
  }

  /** Declares graph-owned scratch and writes every caller output on each execution. */
  getCommandNodes(graph: GPUCommandGraph<Parameters>): readonly GPUCommandNode<Parameters>[] {
    const {id, props, layout, pixelCount} = this;
    validateRequirement(
      id,
      graph === this.graph,
      'graph must match the graph supplied at construction'
    );
    validateTerrainBindings(graph, id, props);
    const {grid, elevation, parameters, output} = props;
    const {status} = output;
    const source = getRasterBufferBandNodes(graph, id, elevation, grid, true);
    const pyramid = createTransientView(graph, `${id}-max-pyramid`, 'float32', layout.length);
    const summary = createTransientView(graph, `${id}-ray-summary`, 'uint32', 3);
    const operation = CAMERA_RANGE_IMAGE_OPERATION;
    const settingsBinding = getWGSLKernelBinding('settings', parameters);
    const rayOutputBindings = [
      getWGSLKernelBinding('rangeOutput', output.range, 'read_write'),
      getWGSLKernelBinding('eastOutput', output.hitEast, 'read_write'),
      getWGSLKernelBinding('northOutput', output.hitNorth, 'read_write'),
      getWGSLKernelBinding('upOutput', output.hitUp, 'read_write')
    ];
    return [
      ...source.nodes,
      ...createRasterExtremaPyramidNodes(graph, {
        id: `${id}-max-pyramid`,
        layout,
        values: source.band.storage.values as GraphDataView<'float32'>,
        validity: source.band.validity as GraphDataView<'uint32'>,
        maximum: pyramid
      }),
      createFillNode(graph, {
        id: `${id}-reset-summary`,
        operation,
        view: summary,
        type: 'u32',
        value: '0u'
      }),
      // contract-allow: single-invocation bounded by CAMERA_RANGE_IMAGE_MAXIMUM_ITERATIONS = 4294967295 block visits or returns, one per iteration. Each clear block skips all its descendants.
      createWGSLKernelNode(graph, {
        id: `${id}-trace`,
        operation,
        variant: 'trace',
        invocationCount: pixelCount,
        bindings: [
          settingsBinding,
          getWGSLKernelBinding('elevationValues', source.band.storage.values),
          getWGSLKernelBinding('pyramid', pyramid),
          getWGSLKernelBinding('summary', summary, 'atomic'),
          ...rayOutputBindings
        ],
        declarations: getCameraRangeImageTraceWGSL(layout),
        constants: {
          IMAGE_WIDTH: this.width,
          STRIDE: this.stride,
          MAXIMUM_ITERATIONS: this.maximumIterations
        },
        body: CAMERA_RANGE_IMAGE_TRACE_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-image`,
        operation,
        variant: 'publish-image',
        invocationCount: pixelCount,
        bindings: [
          settingsBinding,
          ...rayOutputBindings.map(binding => ({...binding, access: 'read' as const})),
          getWGSLKernelBinding('depthOutput', output.zDepth, 'read_write'),
          getWGSLKernelBinding('skyOutput', output.sky, 'read_write')
        ],
        declarations: CAMERA_RANGE_IMAGE_PUBLISH_WGSL,
        body: CAMERA_RANGE_IMAGE_PUBLISH_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-status`,
        operation,
        variant: 'publish-status',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('summary', summary),
          ...STATUS_KEYS.map(name => getWGSLKernelBinding(name, status[name], 'read_write'))
        ],
        body: /* wgsl */ `
          let unresolved = summary[summaryOffset + 1u];
          let finished = select(0u, 1u, unresolved == 0u);
          complete[completeOffset] = finished;
          converged[convergedOffset] = finished;
          iterationCount[iterationCountOffset] = summary[summaryOffset];
          iterationLimitReached[iterationLimitReachedOffset] = summary[summaryOffset + 2u];
          unresolvedCount[unresolvedCountOffset] = unresolved;`
      })
    ];
  }
}
