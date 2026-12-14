// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterBand, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  type GPUSpatialContext,
  resolveGPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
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
import {preflightWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRasterBandViews,
  snapshotRasterBand,
  validateRasterBandBelongsToGraph,
  validateRasterBuffersDistinct,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {
  getCameraRangeImageShape,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH
} from '../camera-range-image/camera-range-image-parameters';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {createPhotoTerrainDrapeNodes} from './photo-terrain-drape-nodes';
import {
  GAIN_FIT_ROUNDS,
  GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH,
  PHOTO_TERRAIN_DRAPE_OPERATION,
  PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE,
  validatePhotoTerrainDrapeAffine
} from './photo-terrain-drape-parameters';

// Upstream GPUReduction consumes at most 256 scalar inputs per pass per workgroup.
const REDUCTION_WORKGROUP_SIZE = 256;
// Row-wise kernels and packed components are indexed by uint32.
const MAXIMUM_SHADER_WORD_COUNT = 0xffffffff;
const CANONICAL_RASTER_WORKGROUP_EDGE = 8;
// Canonical DEM, normals, two resets, unit gains, and two publication nodes.
const FIXED_NODE_ALLOWANCE = 7;
// The published stable radix sort handles at most 2^31 packed rows and 4 bits per digit.
const MAXIMUM_SORT_ROWS = 2 ** 31;
const MAXIMUM_RADIX_BUCKETS = 16;
const REDUCTION_WORKGROUP_BYTES = 3 * REDUCTION_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;
// The buffer DEM path stages one value word and one validity word for each 8 × 8 workgroup.
const CANONICAL_RASTER_WORKGROUP_BYTES =
  2 * CANONICAL_RASTER_WORKGROUP_EDGE ** 2 * Uint32Array.BYTES_PER_ELEMENT;

function getReductionLevels(elementCount: number): number {
  let levels = 1;
  for (
    let rows = Math.ceil(elementCount / REDUCTION_WORKGROUP_SIZE);
    rows > 1;
    rows = Math.ceil(rows / REDUCTION_WORKGROUP_SIZE)
  ) {
    levels++;
  }
  return levels;
}
const STATUS_KEYS = ['complete', 'approximation'] as const;
const OUTPUT_KEYS = [
  'color',
  'photoIndex',
  'viewAngle',
  'groundSamplingDistance',
  'validity',
  'exposureGain',
  'whiteBalanceGain',
  'status'
] as const;
const PHOTO_KEYS = [
  'imageWidth',
  'imageHeight',
  'rangeStride',
  'pixels',
  'range',
  'cameraParameters',
  'rangeComplete'
] as const;
const LOCAL_METRIC_CONTEXT: GPUSpatialContext = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters'
};

export type GPUPhotoTerrainDrapePhoto = {
  /** Full-resolution image dimensions, including any incomplete range blocks along the edges. */
  imageWidth: number;
  imageHeight: number;
  /** GN-RIGI-03 stride. Default 1. Only complete stride blocks are covered. */
  rangeStride?: number;
  /** Top-down, row-major linear RGBA in [0, 1]. Alpha is a sample weight and zero excludes a texel. */
  pixels: GraphDataView<'float32x4'>;
  /** GN-RIGI-03 output.range or a matching packed slant-range image in meters. Nonpositive and nonfinite values have no hit. */
  range: GraphDataView<'float32'>;
  /** Packed output of getGPUTerrainCameraRangeImageParameterValues for the same photo and DEM. */
  cameraParameters: GraphDataView<'float32'>;
  /** Optional GN-RIGI-03 output.status.complete. A supplied value other than 1 excludes the photo. */
  rangeComplete?: GraphDataView<'uint32'>;
};

export type GPUPhotoTerrainDrapeStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_KEYS)[number]>
>;

export type GPUPhotoTerrainDrapeOutput = {
  /** Gain-corrected linear RGBA. RGB can exceed one. Uncovered cells contain zeros in all channels. */
  color: GraphDataView<'float32x4'>;
  /** Index into photos, or 0xffffffff for an uncovered cell. */
  photoIndex: GraphDataView<'uint32'>;
  /** Radians from the local upward surface normal toward the camera ray. NaN when uncovered. */
  viewAngle: GraphDataView<'float32'>;
  /** Area-equivalent meters per photo pixel on the local DEM tangent plane. NaN when uncovered. */
  groundSamplingDistance: GraphDataView<'float32'>;
  /** One when there is a contributing photo, zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /** Per-photo scalar exposure correction, the geometric mean of its combined RGB gains. */
  exposureGain: GraphDataView<'float32'>;
  /** Per-photo RGB chromatic correction with geometric mean one. Multiply by exposureGain. */
  whiteBalanceGain: GraphDataView<'float32x3'>;
  /**
   * complete is 1 when drape and fit were evaluated over the accepted inputs, supplied range
   * certificates were 1, and the fit succeeded. A solve failure uses unit gains and sets complete
   * to 0. approximation is always 1 because visibility is sampled and ground resolution is local.
   */
  status: GPUPhotoTerrainDrapeStatus;
};

export type GPUPhotoTerrainDrapeProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Only planar native local ENU meters are supported. */
  spatialContext?: GPUSpatialContext;
  /** Only uniform ground meters are supported. */
  cellSizeMode?: 'uniform';
  /** Elevation in meters, with the same vertical datum as the camera eyes. */
  elevation: GPURasterBand;
  /** At least one photo. Photo order breaks equal quality ties. */
  photos: readonly GPUPhotoTerrainDrapePhoto[];
  /** Explicit candidate pairs (ascending unique photo indices per pair), or 'all' within the command budget. */
  overlapPairs: 'all' | readonly (readonly [number, number])[];
  /** Default 'nearest'. Percentage-closer filtering compares each texel before interpolating votes. */
  visibility?: 'nearest' | 'percentage-closer';
  parameters: GraphDataView<'float32'>;
  output: GPUPhotoTerrainDrapeOutput;
};

/** @internal */
export type PhotoTerrainDrapeBuildProps = {
  id: string;
  grid: GPURasterMetadata;
  elevation: GPURasterBand;
  photos: readonly (GPUPhotoTerrainDrapePhoto & {
    rangeWidth: number;
    rangeHeight: number;
    rangeStride: number;
  })[];
  pairs: readonly (readonly [number, number])[];
  filterVisibility: boolean;
  parameters: GraphDataView<'float32'>;
  output: GPUPhotoTerrainDrapeOutput;
  cellCount: number;
  matrixLength: number;
  fitPhotos: readonly number[];
  overlapRows: number;
  pairKeyBits: number;
};

function validateDrapeStorage<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PhotoTerrainDrapeBuildProps
): void {
  const {id, elevation, photos, parameters, output, cellCount, matrixLength, pairs, overlapRows} =
    props;
  validateTerrainBindings(
    graph,
    id,
    {elevation, photos, parameters, output},
    {
      'canonical elevation': 4 * cellCount,
      'terrain surface': 16 * cellCount,
      'projected samples': 32 * cellCount,
      'winner RGB and quality': 16 * cellCount,
      'overlap sort plane': 4 * overlapRows,
      'overlap sort histogram': overlapRows
        ? 4 * MAXIMUM_RADIX_BUCKETS * Math.ceil(overlapRows / REDUCTION_WORKGROUP_SIZE)
        : 0,
      'overlap edge summaries': 16 * pairs.length,
      'augmented overlap matrix': 16 * matrixLength,
      'gain iteration gate': pairs.length ? 36 : 0,
      'status summary': 4
    }
  );
}

function validateView<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView,
  format: Format,
  length: number
): void {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
}

function getOverlapPairs(
  id: string,
  pairs: GPUPhotoTerrainDrapeProps['overlapPairs'],
  photoCount: number
): readonly (readonly [number, number])[] {
  if (pairs === 'all') {
    const result: [number, number][] = [];
    for (let first = 0; first < photoCount; first++) {
      for (let second = first + 1; second < photoCount; second++) result.push([first, second]);
    }
    return result;
  }
  const seen = new Set<string>();
  return Array.from(pairs, (pair, index) => {
    const name = `overlapPairs[${index}]`;
    validateRequirement(
      id,
      Array.isArray(pair) && pair.length === 2,
      `${name} must contain two photo indices`
    );
    const [first, second] = pair;
    validateCapacity(id, `${name}[0]`, first, 0, photoCount - 1);
    validateCapacity(id, `${name}[1]`, second, first + 1, photoCount - 1);
    const key = `${first}:${second}`;
    validateRequirement(id, !seen.has(key), `${name} must be a unique photo pair`);
    seen.add(key);
    return [first, second] as const;
  });
}

/**
 * Projects posed photos onto DEM cell centers, chooses the visible photo with the greatest
 * visibility × alpha / ground sampling distance, and fits RGB corrections over shared cells.
 * The robust fit uses five reweighted solves, each with one parallel elimination pass per
 * photo present in the candidate pairs. Empty support skips the solves.
 *
 * Compile-time: graph, grid, spatial context, raster metadata, photo count, image dimensions,
 * range stride, visibility mode, candidate pairs, and input/output view layouts.
 * Per-frame: DEM samples and validity, photo pixels, camera settings, drape settings,
 * range samples, and any range completeness certificate.
 */
export class GPUPhotoTerrainDrape<Parameters = unknown>
  implements GPUCommandNodeProducer<Parameters>
{
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly graph: GPUCommandGraph<Parameters>;
  private readonly props: PhotoTerrainDrapeBuildProps;

  constructor(graph: GPUCommandGraph<Parameters>, props: GPUPhotoTerrainDrapeProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'spatialContext',
      'cellSizeMode',
      'elevation',
      'photos',
      'overlapPairs',
      'visibility',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? PHOTO_TERRAIN_DRAPE_OPERATION;
    validateRequirement(
      id,
      captured.grid && Array.isArray(captured.grid.affine),
      'grid must contain a raster affine'
    );
    const grid = snapshotRasterGrid(captured.grid);
    validatePhotoTerrainDrapeAffine(id, grid);
    const cellCount = grid.width * grid.height;
    validateMaximumCount(
      id,
      'grid projected sample word count',
      8 * cellCount,
      MAXIMUM_SHADER_WORD_COUNT
    );
    const context = resolveGPUSpatialContext(
      `${id} spatialContext`,
      captured.spatialContext ?? LOCAL_METRIC_CONTEXT
    );
    validateRequirement(
      id,
      context.coordinateSpace === 'planar' &&
        context.metric === 'native' &&
        (context.units === undefined || context.units === 'meters'),
      'spatialContext must be planar with the native metric in local ENU meters'
    );
    validateRequirement(
      id,
      captured.cellSizeMode === undefined || captured.cellSizeMode === 'uniform',
      'cellSizeMode must be uniform for a local ENU grid'
    );
    const filterVisibility = captured.visibility === 'percentage-closer';
    validateRequirement(
      id,
      captured.visibility === undefined || captured.visibility === 'nearest' || filterVisibility,
      'visibility must be nearest or percentage-closer'
    );
    validateRequirement(
      id,
      Array.isArray(captured.photos) && captured.photos.length > 0,
      'photos must contain at least one photo'
    );
    const photoCount = captured.photos.length;
    validateRequirement(
      id,
      captured.overlapPairs === 'all' || Array.isArray(captured.overlapPairs),
      'overlapPairs must be all or an array of candidate photo pairs'
    );
    const pairCount =
      captured.overlapPairs === 'all'
        ? (photoCount * (photoCount - 1)) / 2
        : captured.overlapPairs.length;
    const baseNodeCount = FIXED_NODE_ALLOWANCE + 2 * photoCount;
    // Refuse oversized exhaustive candidate sets before generating their pair lists.
    validateCommandNodeBudget(id, baseNodeCount + pairCount * (1 + GAIN_FIT_ROUNDS));
    const pairs = getOverlapPairs(id, captured.overlapPairs, photoCount);
    const fitPhotos = [...new Set(pairs.flat())].sort((first, second) => first - second);
    const fitCount = fitPhotos.length;
    const overlapRows = pairCount * cellCount;
    validateMaximumCount(id, 'overlap sort rows', overlapRows, MAXIMUM_SORT_ROWS);
    const pairKeyBits = Math.max(1, Math.ceil(Math.log2(Math.max(1, pairCount))));
    const sortHistogramRows =
      MAXIMUM_RADIX_BUCKETS * Math.ceil(overlapRows / REDUCTION_WORKGROUP_SIZE);
    // A radix digit dispatches a histogram and scatter around the published 256-way scan
    // tree. Each scan level contributes at most two nodes, including offset propagation.
    const digitNodeAllowance = 2 + 2 * getReductionLevels(sortHistogramRows);
    const sortNodeAllowance = (8 + Math.ceil(pairKeyBits / 4)) * digitNodeAllowance;
    // The weight reduction uses one node per published 256-way level, then one finalization.
    const weightReductionNodes = getReductionLevels(pairCount) + 1;
    const estimatedCommandNodeCount =
      baseNodeCount +
      (pairCount
        ? pairCount +
          3 * (sortNodeAllowance + 1) +
          weightReductionNodes +
          fitCount +
          GAIN_FIT_ROUNDS * (3 + pairCount + fitCount)
        : 0);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);

    const photos = Array.from(captured.photos, (photo: GPUPhotoTerrainDrapePhoto, index) => {
      const name = `photos[${index}]`;
      validateRequirement(
        id,
        photo && typeof photo === 'object',
        `${name} must be a photo descriptor`
      );
      const selected = captureConstructionFields(photo, PHOTO_KEYS);
      const {imageWidth, imageHeight, cameraParameters, pixels, range, rangeComplete} = selected;
      const rangeStride = selected.rangeStride ?? 1;
      const {
        width: rangeWidth,
        height: rangeHeight,
        pixelCount
      } = getCameraRangeImageShape(`${id} ${name}`, imageWidth, imageHeight, rangeStride);
      validateMaximumCount(
        id,
        `${name}.pixels word count`,
        4 * imageWidth * imageHeight,
        MAXIMUM_SHADER_WORD_COUNT
      );
      validateView(id, `${name}.pixels`, pixels, 'float32x4', imageWidth * imageHeight);
      validateView(id, `${name}.range`, range, 'float32', pixelCount);
      validateView(
        id,
        `${name}.cameraParameters`,
        cameraParameters,
        'float32',
        GPU_TERRAIN_CAMERA_RANGE_IMAGE_PARAMETER_LENGTH
      );
      if (rangeComplete !== undefined) {
        validateView(id, `${name}.rangeComplete`, rangeComplete, 'uint32', 1);
      }
      return {...selected, rangeStride, rangeWidth, rangeHeight};
    });

    validateRequirement(
      id,
      captured.elevation &&
        typeof captured.elevation === 'object' &&
        Boolean(captured.elevation.storage),
      'elevation must be a raster band with storage'
    );
    const elevation = snapshotRasterBand(captured.elevation);
    if (elevation.scale !== undefined) validateFiniteNumber(id, 'elevation.scale', elevation.scale);
    if (elevation.offset !== undefined)
      validateFiniteNumber(id, 'elevation.offset', elevation.offset);
    if (elevation.storage.kind === 'texture')
      validateRasterTextureBand(`${id} elevation`, elevation, grid);
    else new GPURaster({id: `${id} elevation`, metadata: grid, bands: [elevation]});
    validateRasterBandBelongsToGraph(id, graph, elevation, []);
    const parameters = captured.parameters;
    validateView(id, 'parameters', parameters, 'float32', GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH);
    validateRequirement(
      id,
      captured.output && typeof captured.output === 'object',
      'output must contain caller-owned cell, gain and status views'
    );
    const selectedOutput = captureConstructionFields(captured.output, OUTPUT_KEYS);
    validateRequirement(
      id,
      selectedOutput.status && typeof selectedOutput.status === 'object',
      'output.status must contain the complete and approximation scalar views'
    );
    validateStatusFields(
      id,
      selectedOutput.status,
      STATUS_KEYS,
      key => `output.status.${String(key)} is unsupported; use complete or approximation`
    );
    const status = captureConstructionFields(selectedOutput.status, STATUS_KEYS);
    const output = {...selectedOutput, status};
    validateView(id, 'output.color', output.color, 'float32x4', cellCount);
    validateView(id, 'output.photoIndex', output.photoIndex, 'uint32', cellCount);
    validateView(id, 'output.viewAngle', output.viewAngle, 'float32', cellCount);
    validateView(
      id,
      'output.groundSamplingDistance',
      output.groundSamplingDistance,
      'float32',
      cellCount
    );
    validateView(id, 'output.validity', output.validity, 'uint32', cellCount);
    validateView(id, 'output.exposureGain', output.exposureGain, 'float32', photoCount);
    validateView(id, 'output.whiteBalanceGain', output.whiteBalanceGain, 'float32x3', photoCount);
    for (const key of STATUS_KEYS)
      validateView(id, `output.status.${key}`, status[key], 'uint32', 1);
    const outputs = [
      output.color,
      output.photoIndex,
      output.viewAngle,
      output.groundSamplingDistance,
      output.validity,
      output.exposureGain,
      output.whiteBalanceGain,
      ...Object.values(status)
    ];
    const inputs = [
      parameters,
      ...photos.flatMap(photo => [
        photo.pixels,
        photo.range,
        photo.cameraParameters,
        photo.rangeComplete
      ])
    ];
    validateGraphViewsBelongToGraph(id, graph, [...inputs, ...outputs]);
    validateRasterBuffersDistinct(id, outputs, [...inputs, ...getRasterBandViews(elevation)]);

    const limits = graph.device.limits;
    const maximumStageBindings = photos.some(photo => photo.rangeComplete) ? 8 : 7;
    validateCapacity(
      id,
      'device.limits.maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      maximumStageBindings
    );
    const requiredWorkgroupSize = pairCount
      ? REDUCTION_WORKGROUP_SIZE
      : PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE;
    for (const limit of [
      'maxComputeInvocationsPerWorkgroup',
      'maxComputeWorkgroupSizeX'
    ] as const) {
      validateCapacity(id, `device.limits.${limit}`, limits[limit], requiredWorkgroupSize);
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
    const matrixLength = fitCount * (fitCount + 1);
    validateMaximumCount(
      id,
      'overlap matrix word count',
      4 * matrixLength,
      MAXIMUM_SHADER_WORD_COUNT
    );
    for (const [label, invocationCount, workgroupSize] of [
      ['grid cells', cellCount, PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE],
      ['photos', photoCount, PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE],
      ['overlap matrix words', matrixLength, PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE],
      ['overlap reduction rows', pairCount, REDUCTION_WORKGROUP_SIZE],
      ['overlap sort rows', overlapRows, REDUCTION_WORKGROUP_SIZE],
      ['overlap sort histogram rows', sortHistogramRows, REDUCTION_WORKGROUP_SIZE]
    ] as const) {
      if (invocationCount) {
        // The shared kernel preflight uses the same bounded dispatch as node declaration.
        const dispatchLabel = `${id} ${label}`;
        preflightWGSLKernelNode(graph, {
          id: dispatchLabel,
          operation: dispatchLabel,
          invocationCount,
          workgroupSize,
          bindings: []
        });
      }
    }
    const requiredWorkgroupBytes = Math.max(
      elevation.storage.kind === 'buffer' ? CANONICAL_RASTER_WORKGROUP_BYTES : 0,
      pairCount ? REDUCTION_WORKGROUP_BYTES : 0
    );
    validateCapacity(
      id,
      'device.limits.maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      requiredWorkgroupBytes
    );
    const buildProps = {
      id,
      grid,
      elevation,
      photos,
      pairs,
      filterVisibility,
      parameters,
      output,
      cellCount,
      matrixLength,
      fitPhotos,
      overlapRows,
      pairKeyBits
    };
    validateDrapeStorage(graph, buildProps);
    this.id = id;
    this.graph = graph;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.props = buildProps;
  }

  /** Declares graph-owned scratch and writes the caller's destinations on each execution. */
  getCommandNodes(graph: GPUCommandGraph<Parameters>): readonly GPUCommandNode<Parameters>[] {
    validateRequirement(
      this.id,
      graph === this.graph,
      'graph must match the graph supplied at construction'
    );
    validateDrapeStorage(graph, this.props);
    return createPhotoTerrainDrapeNodes(graph, this.props);
  }
}
