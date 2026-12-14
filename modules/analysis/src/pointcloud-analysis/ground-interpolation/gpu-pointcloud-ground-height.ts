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
import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getNextPowerOfTwo,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getDelaunayMaximumTriangleCount,
  getDelaunayParallelStepCount,
  MAXIMUM_DELAUNAY_SERIAL_SITE_COUNT,
  validateDelaunayScratch
} from '../../analysis-core/delaunay-tessellation/gpu-delaunay-tessellation';
import {validateSegmentBVHScratch} from '../../analysis-core/graph-support/segment-storage-validation';
import {validatePointCloudScratchBindings} from '../operations/pointcloud-kernel-nodes';
import {getPointCloudGroundHeightNodes} from './ground-interpolation-nodes';
import {
  GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_GROUND_HEIGHT_ID,
  packPointCloudGeoidParameters,
  validatePointCloudGeoidGrid
} from './ground-interpolation-parameters';

/** Keeps each nearest Morton BVH column below 16 MiB and heap indices inside 21 bits. */
export const GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT = 1 << 20;
/** Keeps topology work in the existing tessellator's bounded-continuation lane. */
export const GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT =
  MAXIMUM_DELAUNAY_SERIAL_SITE_COUNT;
/** Default per-query traversal budget. A smaller tree uses its full node count. */
export const GPU_POINT_CLOUD_GROUND_HEIGHT_DEFAULT_MAXIMUM_NODE_VISITS = 4096;

// Query positions use three scalar words per row. Leave room for an aligned binding prefix.
const MAXIMUM_POSITION_COUNT = Math.floor((0xffffffff - 64) / 3);
// Morton sort (radix passes, scans and the bounds reduction) plus BVH setup. Tree depth is
// counted separately. This upper bound is exercised by the graph declaration spec.
const INDEX_FIXED_NODE_ALLOWANCE = 256;
// The tessellator's per-round node count and fixed allowance, including its sorts and continuation.
const DELAUNAY_NODES_PER_ROUND = 9;
const DELAUNAY_FIXED_NODE_ALLOWANCE = 512;

export type GPUPointCloudGeoid = {
  /** Caller-owned undulations N = ellipsoidal height - orthometric height, in Z units. */
  band: GPURasterBufferBand<'float32'>;
  /** Affine and pixel interpretation define the sample centers, including row direction. */
  grid: GPURasterMetadata;
  /** Pack with getGPUPointCloudGeoidParameterValues, passing the band's numeric calibration. */
  parameters: GraphDataView<'float32'>;
  /**
   * Optional geoid-CRS coordinates aligned with query positions. Otherwise query XY is used.
   * Supply this view when the ground and geoid use different horizontal frames. A declared
   * CRS conflict when reusing query XY is rejected at construction. The geoid
   * coordinates are relative to the localOrigin used by the geoid parameter packer.
   */
  positions?: GraphDataView<'float32x2'>;
  /** Direction for converting query Z into the datum of ground Z. */
  direction: 'ellipsoidal-to-orthometric' | 'orthometric-to-ellipsoidal';
};

export type GPUPointCloudGroundHeightOutput = {
  /** Signed height per query. Invalid rows write zero. */
  heights: GraphDataView<'float32'>;
  /** One for a usable height; zero otherwise. */
  validity: GraphDataView<'uint32'>;
  /**
   * One code per query from GPU_POINT_CLOUD_GROUND_HEIGHT_STATUS. In order of precedence:
   * invalid XYZ, incomplete triangulation, unresolved or unsupported ground, unsupported geoid,
   * and a refused or nonfinite calculation. Only valid rows have status 0.
   */
  pointStatus: GraphDataView<'uint32'>;
};

export type GPUPointCloudGroundHeightProps = {
  id?: string;
  /** Both XYZ views share this native planar XY frame. */
  spatialContext?: GPUSpatialContext;
  /** Query XYZ, one row per output row. */
  positions: GraphDataView<'float32x3'>;
  /** Scattered ground XYZ in source row order. Nonfinite rows are excluded. */
  groundPositions: GraphDataView<'float32x3'>;
  /** Optional ground row filter. Nonzero includes the row if XYZ is finite. */
  mask?: GraphDataView<'uint32'>;
  method: 'nearest' | 'delaunay';
  /**
   * Maximum BVH nodes visited per query. Default is the smaller of the full tree and 4,096.
   * Accepted range is 1 through the full tree node count (one for an empty tree).
   * An unfinished search writes zero height, zero validity and searchLimitReached.
   */
  maximumNodeVisits?: number;
  /** Omit when query and ground Z already use the same datum. */
  geoid?: GPUPointCloudGeoid;
  /** Caller-owned packed results with exactly positions.length rows each. */
  output: GPUPointCloudGroundHeightOutput;
};

/**
 * Signed height over scattered ground points in a common planar XY frame. Nearest uses the
 * smallest original ground row on equal XY distance. Delaunay uses linear interpolation inside
 * the closed triangulated hull, with first-row ownership of duplicate XY sites. Empty and
 * collinear triangulations have no support. An unfinished tessellation withholds its heights.
 *
 * Geoid conversion samples N bilinearly at the query and applies its sign to the height
 * difference. Only queries within the rectangle of sample centers with finite, valid nonzero-
 * weight taps are supported. The sampler checks candidates against the forward affine before
 * selecting taps. Calibrated values and both Z inputs must use the same vertical units.
 *
 * Intermediate signed sums must fit in finite float32, including the ground difference before
 * datum conversion. Nonvertex Delaunay relative heights are bounded in magnitude by 2^126.
 * When the geoid scale magnitude exceeds one, the scaled undulation is bounded by 2^127.
 * Refused arithmetic reports arithmeticLimitReached.
 *
 * Per-frame: all view contents, including geoid affine, calibration and nodata parameters.
 * Compile-time: row counts,
 * output and optional port layouts, method, traversal budget, spatial context, geoid grid shape,
 * pixel interpretation, grid CRS and conversion direction.
 */
export class GPUPointCloudGroundHeight implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUPointCloudGroundHeightProps>;
  private readonly indexPlan: Readonly<{
    length: number;
    leafCapacity: number;
    maximumNodeVisits: number;
  }>;

  constructor(inputProps: GPUPointCloudGroundHeightProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'positions',
      'groundPositions',
      'mask',
      'method',
      'maximumNodeVisits',
      'geoid',
      'output'
    ]);
    this.id = captured.id ?? GPU_POINT_CLOUD_GROUND_HEIGHT_ID;
    const {id} = this;
    validateRequirement(id, Boolean(captured.output), 'output must provide three packed views');
    const output = captureConstructionFields(captured.output, [
      'heights',
      'validity',
      'pointStatus'
    ]);
    const geoid = captured.geoid ? snapshotGeoid(id, captured.geoid) : undefined;
    const props = Object.freeze({...captured, output, geoid});
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });
    validateRequirement(
      id,
      props.method === 'nearest' || props.method === 'delaunay',
      'method must be nearest or delaunay'
    );
    validateSinglePackedView(props.positions, ['float32x3'], `${id} positions`);
    validateSinglePackedView(props.groundPositions, ['float32x3'], `${id} groundPositions`);
    validateCapacity(id, 'positions row count', props.positions.length, 0, MAXIMUM_POSITION_COUNT);
    const maximumSiteCount =
      props.method === 'nearest'
        ? GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT
        : GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT;
    const siteCount = props.groundPositions.length;
    validateCapacity(id, 'groundPositions row count', siteCount, 0, maximumSiteCount);
    if (props.mask) {
      validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
      validateViewLength(id, 'mask', props.mask, siteCount);
    }
    if (geoid?.positions) {
      validateSinglePackedView(geoid.positions, ['float32x2'], `${id} geoid.positions`);
      validateViewLength(id, 'geoid.positions', geoid.positions, props.positions.length);
    } else if (geoid) {
      validateGeoidQueryCRS(
        id,
        this.spatialContext.frame?.crs,
        geoid.grid.coordinateReferenceSystem
      );
    }
    for (const [name, view, format] of [
      ['output.heights', output.heights, 'float32'],
      ['output.validity', output.validity, 'uint32'],
      ['output.pointStatus', output.pointStatus, 'uint32']
    ] as const) {
      validateViewLength(id, name, view, props.positions.length);
      validateSinglePackedView(view, [format], `${id} ${name}`);
    }
    const outputs = this.getOutputViews();
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, this.getInputViews());

    const delaunay = props.method === 'delaunay';
    const length = delaunay ? getDelaunayMaximumTriangleCount(siteCount) : siteCount;
    const leafCapacity = getNextPowerOfTwo(Math.max(1, length));
    const depth = Math.log2(leafCapacity);
    const nodeCount = 2 * leafCapacity - 1;
    const maximumNodeVisits =
      props.maximumNodeVisits ??
      Math.min(nodeCount, GPU_POINT_CLOUD_GROUND_HEIGHT_DEFAULT_MAXIMUM_NODE_VISITS);
    validateCapacity(id, 'maximumNodeVisits', maximumNodeVisits, 1, nodeCount);
    this.indexPlan = Object.freeze({length, leafCapacity, maximumNodeVisits});
    this.estimatedCommandNodeCount = props.positions.length === 0 ? 0 : 1;
    if (props.positions.length > 0 && length > 0) {
      this.estimatedCommandNodeCount +=
        INDEX_FIXED_NODE_ALLOWANCE + depth + 2 + Number(Boolean(geoid));
      if (delaunay) {
        this.estimatedCommandNodeCount +=
          1 +
          DELAUNAY_FIXED_NODE_ALLOWANCE +
          DELAUNAY_NODES_PER_ROUND * getDelaunayParallelStepCount(siteCount, 1);
      }
    }
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, indexPlan} = this;
    validateGraphChunkBindingRanges(graph, id, {...this.getInputViews(), ...this.getOutputViews()});
    if (!props.positions.length) return [];
    if (indexPlan.length > 0) {
      const delaunay = props.method === 'delaunay';
      validatePointCloudScratchBindings(graph, id, {
        'ground bounds': indexPlan.length * 8,
        'ground samples': props.positions.length * 8,
        ...(props.geoid ? {'geoid undulations and codes': props.positions.length * 8} : {}),
        ...(delaunay
          ? {
              'Delaunay sites': props.groundPositions.length * 8,
              'Delaunay triangles': indexPlan.length * 12
            }
          : {})
      });
      validateSegmentBVHScratch(graph, id, indexPlan.length, indexPlan.leafCapacity);
      if (delaunay) validateDelaunayScratch(graph.device, id, props.groundPositions.length, 1);
    }
    return getPointCloudGroundHeightNodes(graph, id, props, this.spatialContext, indexPlan);
  }

  private getInputViews() {
    const {positions, groundPositions, mask, geoid} = this.props;
    return {
      positions,
      groundPositions,
      mask,
      'geoid.band.storage.values': geoid?.band.storage.values,
      'geoid.band.validity': geoid?.band.validity,
      'geoid.positions': geoid?.positions,
      'geoid.parameters': geoid?.parameters
    };
  }

  private getOutputViews() {
    const {heights, validity, pointStatus} = this.props.output;
    return {
      'output.heights': heights,
      'output.validity': validity,
      'output.pointStatus': pointStatus
    };
  }
}

function snapshotGeoid(id: string, input: GPUPointCloudGeoid): Readonly<GPUPointCloudGeoid> {
  const geoid = captureConstructionFields(input, [
    'grid',
    'band',
    'parameters',
    'positions',
    'direction'
  ]);
  validateRequirement(
    id,
    geoid.direction === 'ellipsoidal-to-orthometric' ||
      geoid.direction === 'orthometric-to-ellipsoidal',
    'geoid.direction must be ellipsoidal-to-orthometric or orthometric-to-ellipsoidal'
  );
  validateRequirement(id, Boolean(geoid.grid), 'geoid.grid must be a raster grid');
  const gridFields = captureConstructionFields(geoid.grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem'
  ]);
  validateRequirement(
    id,
    Array.isArray(gridFields.affine) && gridFields.affine.length === 6,
    'geoid.grid.affine must contain six finite values'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = gridFields.affine;
  const grid = Object.freeze({
    ...gridFields,
    affine: Object.freeze([columnX, rowX, originX, columnY, rowY, originY] as const),
    coordinateReferenceSystem:
      gridFields.coordinateReferenceSystem &&
      captureConstructionFields(gridFields.coordinateReferenceSystem, [
        'authority',
        'wellKnownText',
        'projectionJson'
      ])
  });
  const cellCount = validatePointCloudGeoidGrid(id, grid);
  validateRequirement(id, Boolean(geoid.band), 'geoid.band must be a float32 buffer raster band');
  const fields = captureConstructionFields(geoid.band, [
    'id',
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    Boolean(fields.storage),
    'geoid.band must be a float32 buffer raster band'
  );
  const storage = captureConstructionFields(fields.storage, ['kind', 'values']);
  validateRequirement(
    id,
    fields.format === 'float32' && storage.kind === 'buffer',
    'geoid.band must be a float32 buffer raster band'
  );
  const band = Object.freeze({...fields, storage});
  validateSinglePackedView(band.storage.values, ['float32'], `${id} geoid.band.storage.values`);
  validateViewLength(id, 'geoid.band.storage.values', band.storage.values, cellCount);
  if (band.validity) {
    validateSinglePackedView(band.validity, ['uint32'], `${id} geoid.band.validity`);
    validateViewLength(id, 'geoid.band.validity', band.validity, cellCount);
  }
  packPointCloudGeoidParameters(id, grid, [originX, originY], band);
  validateSinglePackedView(geoid.parameters, ['float32'], `${id} geoid.parameters`);
  validateViewLength(
    id,
    'geoid.parameters',
    geoid.parameters,
    GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH
  );
  return Object.freeze({...geoid, band, grid});
}

function validateGeoidQueryCRS(
  id: string,
  frameCRS: string | undefined,
  gridCRS: GPURasterMetadata['coordinateReferenceSystem']
): void {
  if (frameCRS === undefined || gridCRS === undefined) return;
  const frameIdentifier = normalizeCRSIdentifier(frameCRS);
  const {authority, wellKnownText, projectionJson} = gridCRS;
  const jsonIdentifier = projectionJson?.['id'];
  let wktIdentifier: ReturnType<typeof parseWKTCRS>['root']['values'][number] | undefined;
  if (wellKnownText !== undefined) {
    try {
      wktIdentifier = parseWKTCRS(wellKnownText).root.values.find(
        value => value.type === 'node' && (value.keyword === 'ID' || value.keyword === 'AUTHORITY')
      );
    } catch {
      validateRequirement(
        id,
        false,
        'geoid.grid.coordinateReferenceSystem.wellKnownText must be valid WKT when geoid.positions is omitted'
      );
    }
  }
  const [wktAuthority, wktCode] = wktIdentifier?.type === 'node' ? wktIdentifier.values : [];
  const identifiers = [
    authority,
    jsonIdentifier &&
    typeof jsonIdentifier === 'object' &&
    'authority' in jsonIdentifier &&
    'code' in jsonIdentifier
      ? getGeoidAuthorityIdentifier(jsonIdentifier.authority, jsonIdentifier.code)
      : undefined,
    getGeoidAuthorityIdentifier(
      wktAuthority?.type === 'string' ? wktAuthority.value : undefined,
      wktCode?.type === 'string' || wktCode?.type === 'number' ? wktCode.value : undefined
    )
  ];
  for (const identifier of identifiers) {
    validateRequirement(
      id,
      identifier === undefined || normalizeCRSIdentifier(identifier) === frameIdentifier,
      `geoid.grid.coordinateReferenceSystem (${identifier}) must match spatialContext.frame.crs (${frameCRS}) when geoid.positions is omitted`
    );
  }
}

function getGeoidAuthorityIdentifier(authority: unknown, code: unknown): string | undefined {
  return typeof authority === 'string' && (typeof code === 'string' || typeof code === 'number')
    ? `${authority}:${code}`
    : undefined;
}
