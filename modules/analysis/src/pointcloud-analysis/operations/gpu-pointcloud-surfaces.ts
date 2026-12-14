// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {GPURaster, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  validateSinglePackedView,
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS,
  GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS
} from './pointcloud-limits';
import {
  createPointCloudGridIndex,
  getPointCloudRowDirection,
  validatePointCloudGridIndexBindings
} from './pointcloud-grid-index';
import {
  getPointCloudKernelNodes,
  validatePointCloudPackedViews,
  validatePointCloudScratchBindings
} from './pointcloud-kernel-nodes';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validatePointCloudGridParameters} from './pointcloud-grid-parameters';
import {
  makeGPURasterBand,
  type GPUElevationRaster
} from '../../analysis-core/contracts/raster-band';
import {
  GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW,
  GPUPointCloudCoverageValidity,
  type GPUPointCloudCoverageValidityProps
} from './gpu-pointcloud-coverage-validity';

// One exact uint32 classification, read each encoding rather than specialized into the pipeline.
export const GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH = 1;

export type GPUPointCloudSurfacesSettings = {groundClass?: number};

/** Pack the per-frame ground classification. */
export function getGPUPointCloudSurfacesParameterValues(
  settings: GPUPointCloudSurfacesSettings = {}
): Uint32Array {
  validateCapacity('gpu-pointcloud-surfaces', 'groundClass', settings.groundClass ?? 2, 0);
  return new Uint32Array([settings.groundClass ?? 2]);
}

/**
 * Raster grid of the point-cloud contributors. `origin` is the lower-left corner (minimum x and y)
 * and column `c`, row `r` is cell `r * width + c`.
 */
export type PointCloudRasterGrid = {
  origin: readonly [number, number];
  cellSize: number;
  width: number;
  height: number;
  /**
   * Which way row indices run. `'south'` (default): row 0 is the top row at the maximum y and rows
   * run toward decreasing y, the convention of the raster and terrain families (GDAL and image
   * order, and the one `GPURasterMetadata` and the D8 flow codes assume), so these rasters feed
   * `GPUTerrainFlow`, the derivatives or the illumination contributors without flipping rows.
   * `'north'`: row 0 is the bottom row at the minimum y and rows run toward increasing y.
   *
   * Unlike the terrain classes, this grid has no affine or signed cell height, so the direction
   * cannot be read from it and no contradiction can be detected: every contributor that takes the
   * same grid must be given the same direction.
   */
  rowDirection?: 'north' | 'south';
  /** Use the same membership on every stage sharing the grid. Defaults to the rounded quotient. */
  cellMembership?: 'rounded' | 'exact';
};

/**
 * Throws unless a raster grid has positive integer dimensions with the inclusive total
 * width * height <= GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS = 4,294,967,294 cells, a positive
 * float32 cell size and a finite origin. Each axis is independently limited to
 * GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS = 16,777,216; actual GPU bindings impose a separate limit.
 *
 * @param grid Grid to check.
 * @param id Contributor ID, for the message.
 * @internal
 */
export function validatePointCloudGrid(grid: PointCloudRasterGrid, id = 'pointcloud'): void {
  validateCapacity(id, 'grid.width', grid.width, 1, GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS);
  validateCapacity(id, 'grid.height', grid.height, 1, GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS);
  validateMaximumCount(
    id,
    'grid cell count',
    grid.width * grid.height,
    GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS
  );
  validateFiniteNumber(id, 'grid.cellSize', grid.cellSize);
  validateRequirement(
    id,
    Math.fround(grid.cellSize) > 0,
    'grid.cellSize must be positive in float32'
  );
  validateRequirement(
    id,
    grid.origin.length === 2 &&
      Number.isFinite(grid.origin[0]) &&
      Number.isFinite(Math.fround(grid.origin[0])) &&
      Number.isFinite(grid.origin[1]) &&
      Number.isFinite(Math.fround(grid.origin[1])),
    `grid.origin must hold exactly two finite float32 coordinates; received ${String(grid.origin)}`
  );
  validateRequirement(
    id,
    grid.rowDirection === undefined ||
      grid.rowDirection === 'north' ||
      grid.rowDirection === 'south',
    "grid.rowDirection must be 'north' or 'south'"
  );
  validateRequirement(
    id,
    grid.cellMembership === undefined ||
      grid.cellMembership === 'rounded' ||
      grid.cellMembership === 'exact',
    "grid.cellMembership must be 'rounded' or 'exact'"
  );
}

/**
 * Align a point-cloud raster array with its world footprint using the producer's float32-rounded origin and cell size. Southward rows start at
 * [originX, originY + height * cellSize] with a negative Y step; northward rows start at origin.
 * This aligns cell areas, not edge snapping: point-cloud points on an interior Y edge go into
 * the cell north of that edge, even when a southward raster snap chooses the southern cell.
 */
export function getRasterMetadataFromPointCloudGrid(grid: PointCloudRasterGrid): GPURasterMetadata {
  validatePointCloudGrid(grid, 'getRasterMetadataFromPointCloudGrid');
  const south = getPointCloudRowDirection(grid) === 'south';
  const [originX, originY] = grid.origin.map(Math.fround);
  const cellSize = Math.fround(grid.cellSize);
  return {
    width: grid.width,
    height: grid.height,
    affine: [
      cellSize,
      0,
      originX,
      0,
      south ? -cellSize : cellSize,
      originY + (south ? grid.height * cellSize : 0)
    ],
    pixelInterpretation: 'area'
  };
}

/** @internal Packed raster coordinates for contributors that also need fractional cell offsets. */
export function getPointCloudCellSource(
  grid: PointCloudRasterGrid,
  point = 'position',
  runtimeGrid = false
): string {
  const origin = runtimeGrid
    ? 'vec2f(readGridParameters(0u),readGridParameters(1u))'
    : `vec2f(${grid.origin.map(getWGSLFloatLiteral).join(',')})`;
  const cellSize = runtimeGrid ? 'readGridParameters(3u)' : getWGSLFloatLiteral(grid.cellSize);
  const south = getPointCloudRowDirection(grid) === 'south';
  if (grid.cellMembership === 'exact') {
    return `let exactCell = getExactPointCloudRasterCell(${point}.xy, ${origin}, ${cellSize},
  vec2u(${grid.width}u, ${grid.height}u), ${south});
let inside = exactCell.x != POINT_CLOUD_RASTER_OUTSIDE;
let cell = select(vec2u(0u), exactCell, vec2<bool>(inside));
let cellIndex = cell.y * ${grid.width}u + cell.x;
let northOffset = getPointCloudQuotient2(${point}.xy - ${origin}, ${cellSize});
let coordinate = ${south ? `vec2f(northOffset.x, ${grid.height}.0 - northOffset.y)` : 'northOffset'};`;
  }
  // `coordinate` is in cell units with y in row units: for 'south' rows count down from the top edge.
  // Membership is decided on the offset from the origin, exactly as in the north case, so a point
  // on a cell boundary belongs to the cell above it (half-open) in both directions: the south row
  // is height - 1 - floor(offset.y) in integers. `height - offset.y` is only the continuous row
  // coordinate for interpolation; it rounds in float32 (up, when offset.y is just below a small
  // integer), so it must not decide the row or the edges.
  if (south) {
    return `let southOffset = getPointCloudQuotient2(${point}.xy - ${origin}, ${cellSize});
let coordinate = vec2f(southOffset.x, ${grid.height}.0 - southOffset.y);
let inside = all(southOffset >= vec2f(0.0)) && all(southOffset < vec2f(${grid.width}.0, ${grid.height}.0));
let northCell = vec2u(clamp(floor(southOffset), vec2f(0.0), vec2f(${grid.width - 1}.0, ${grid.height - 1}.0)));
let cell = vec2u(northCell.x, ${grid.height - 1}u - northCell.y);
let cellIndex = cell.y * ${grid.width}u + cell.x;`;
  }
  return `let coordinate = getPointCloudQuotient2(${point}.xy - ${origin}, ${cellSize});
let inside = all(coordinate >= vec2f(0.0)) && all(coordinate < vec2f(${grid.width}.0, ${grid.height}.0));
let cell = vec2u(clamp(floor(coordinate), vec2f(0.0), vec2f(${grid.width - 1}.0, ${grid.height - 1}.0)));
let cellIndex = cell.y * ${grid.width}u + cell.x;`;
}

export type GPUPointCloudSurfacesOutput = {
  /** Minimum classified-ground elevation per cell; zero if not covered. */
  terrain: GraphDataView<'float32'>;
  /** Maximum elevation of all finite points per cell. */
  surface: GraphDataView<'float32'>;
  /** Surface minus terrain, or zero if ground is missing or the difference overflows float32. */
  canopy: GraphDataView<'float32'>;
  /**
   * Per-cell coverage bits: `GPU_POINT_CLOUD_COVERAGE_ANY_POINT` (1) the cell holds a finite point,
   * `GPU_POINT_CLOUD_COVERAGE_GROUND` (2) it holds a point of the ground class, and
   * `GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW` (4) its canopy height overflows float32.
   * Other bits are zero.
   */
  coverage: GraphDataView<'uint32'>;
};

export type GPUPointCloudSurfacesProps = {
  /** Runtime origin/cellSize, packed by getGPUPointCloudGridParameterValues; grid dimensions stay fixed. */
  gridParameters?: GraphDataView<'float32'>;
  /** Runtime groundClass, packed by getGPUPointCloudSurfacesParameterValues. */
  parameters?: GraphDataView<'uint32'>;
  id?: string;
  positions: GraphDataView<'float32x3'>;
  classifications: GraphDataView<'uint32'>;
  groundClass?: number;
  grid: PointCloudRasterGrid;
  /**
   * Publish a borrowed ground elevation raster using the caller-owned validity destinations.
   * Requires a fixed grid. If the origin or cell size changes, rebuild the producer and consumers
   * with the new grid. Runtime grid parameters can change the affine on replay and are incompatible
   * with this output.
   */
  elevationRaster?: {
    /** Coverage-to-validity outputs, written after the surface rasters. */
    coverageValidity: Omit<GPUPointCloudCoverageValidityProps, 'coverage'>;
    /** Optional identifier for the band. Defaults to the contributor ID with an elevation suffix. */
    bandId?: string;
    /** Optional datum of the point elevations. */
    verticalDatum?: string;
  };
  /** Caller-owned result views; their contents are written by the graph. */
  output: GPUPointCloudSurfacesOutput;
};

/** `GPUPointCloudSurfaces` coverage bit: the cell holds at least one finite point. */
export const GPU_POINT_CLOUD_COVERAGE_ANY_POINT = 1;

/** `GPUPointCloudSurfaces` coverage bit: the cell holds at least one point of the ground class. */
export const GPU_POINT_CLOUD_COVERAGE_GROUND = 2;

const CONSTRUCTION_FIELDS = [
  'gridParameters',
  'parameters',
  'id',
  'positions',
  'classifications',
  'groundClass',
  'grid',
  'elevationRaster',
  'output'
] as const satisfies readonly (keyof GPUPointCloudSurfacesProps)[];
const OUTPUT_FIELDS = [
  'terrain',
  'surface',
  'canopy',
  'coverage'
] as const satisfies readonly (keyof GPUPointCloudSurfacesProps['output'])[];

const GRID_FIELDS = [
  'origin',
  'cellSize',
  'width',
  'height',
  'rowDirection',
  'cellMembership'
] as const satisfies readonly (keyof PointCloudRasterGrid)[];
const ELEVATION_RASTER_FIELDS = [
  'coverageValidity',
  'bandId',
  'verticalDatum'
] as const satisfies readonly (keyof NonNullable<GPUPointCloudSurfacesProps['elevationRaster']>)[];
const COVERAGE_VALIDITY_FIELDS = ['id', 'output'] as const satisfies readonly (keyof NonNullable<
  GPUPointCloudSurfacesProps['elevationRaster']
>['coverageValidity'])[];
type ElevationRasterSnapshot = Readonly<
  Pick<
    NonNullable<GPUPointCloudSurfacesProps['elevationRaster']>,
    Exclude<(typeof ELEVATION_RASTER_FIELDS)[number], 'coverageValidity'>
  > & {
    coverageValidity: Readonly<
      Pick<GPUPointCloudCoverageValidity['props'], (typeof COVERAGE_VALIDITY_FIELDS)[number]>
    >;
  }
>;

type GPUPointCloudSurfacesSnapshot = Readonly<
  Pick<
    GPUPointCloudSurfacesProps,
    Exclude<(typeof CONSTRUCTION_FIELDS)[number], 'output' | 'grid' | 'elevationRaster'>
  > & {
    grid: Readonly<Pick<PointCloudRasterGrid, (typeof GRID_FIELDS)[number]>>;
    elevationRaster?: ElevationRasterSnapshot;
    output: Readonly<Pick<GPUPointCloudSurfacesProps['output'], (typeof OUTPUT_FIELDS)[number]>>;
  }
>;

/**
 * Explicit cell-min DTM and cell-max DSM, with no interpolation or implicit datum conversion.
 * Total width * height <= GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS = 4,294,967,294 cells; each axis
 * <= GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS = 16,777,216. Device binding limits apply separately.
 * Uses a parallel min/max over each cell's sorted point segment. Cell membership uses the rounded
 * float32 quotient by default, with an exact world-space face option for a shared raster grid.
 * Per-frame: input contents, parameters (groundClass), and gridParameters (origin/cellSize).
 * Compile-time: grid dimensions/row direction, elevationRaster selection and view shapes.
 * Without parameters, groundClass retains its constructor-time behavior.
 */
export class GPUPointCloudSurfaces implements GPUCommandNodeProducer {
  readonly props: GPUPointCloudSurfacesSnapshot;
  readonly id: string;
  private readonly coverageValidity?: GPUPointCloudCoverageValidity;
  private readonly elevationRaster?: GPUElevationRaster<{
    /** Original per-cell any-point and ground-coverage bits. */
    coverage: GraphDataView<'uint32'>;
  }>;

  constructor(inputProps: GPUPointCloudSurfacesProps) {
    this.props = inputProps;
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    this.id = captured.id ?? 'gpu-pointcloud-surfaces';
    validateRequirement(
      this.id,
      captured.output !== undefined && captured.output !== null,
      'output must be given'
    );
    const grid = captureConstructionFields(captured.grid, GRID_FIELDS);
    validatePointCloudGrid(grid, this.id);
    const output = captureConstructionFields(captured.output, OUTPUT_FIELDS);
    const elevationRaster = captured.elevationRaster
      ? captureConstructionFields(captured.elevationRaster, ELEVATION_RASTER_FIELDS)
      : undefined;
    if (elevationRaster) {
      validateRequirement(
        this.id,
        !captured.gridParameters,
        'elevationRaster requires a fixed grid without gridParameters'
      );
      validateRequirement(
        this.id,
        elevationRaster.coverageValidity != null,
        'elevationRaster.coverageValidity must be given'
      );
      const coverageValidity = captureConstructionFields(
        elevationRaster.coverageValidity,
        COVERAGE_VALIDITY_FIELDS
      );
      this.coverageValidity = new GPUPointCloudCoverageValidity({
        ...coverageValidity,
        id: coverageValidity.id ?? `${this.id}-coverage-validity`,
        coverage: output.coverage
      });
    }
    const props = Object.freeze({
      ...captured,
      grid: Object.freeze({
        ...grid,
        origin: Object.freeze([grid.origin[0], grid.origin[1]] as const)
      }),
      ...(elevationRaster && this.coverageValidity
        ? {
            elevationRaster: Object.freeze({
              ...elevationRaster,
              coverageValidity: captureConstructionFields(
                this.coverageValidity.props,
                COVERAGE_VALIDITY_FIELDS
              )
            })
          }
        : {}),
      output
    });
    this.props = props;
    validatePointCloudGridParameters(this.id, props.gridParameters);
    for (const [name, view, format] of [
      ['positions', props.positions, 'float32x3'],
      ['classifications', props.classifications, 'uint32'],
      ['terrain', props.output.terrain, 'float32'],
      ['surface', props.output.surface, 'float32'],
      ['canopy', props.output.canopy, 'float32'],
      ['coverage', props.output.coverage, 'uint32'],
      ['parameters', props.parameters, 'uint32']
    ] as const)
      if (view) validateSinglePackedView(view, [format], `${this.id} ${name}`);
    if (props.parameters)
      validateViewLength(
        this.id,
        'parameters',
        props.parameters,
        GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH
      );
    validateViewLength(this.id, 'classifications', props.classifications, props.positions.length);
    validateCapacity(this.id, 'groundClass', props.groundClass ?? 2, 0);
    const cells = props.grid.width * props.grid.height;
    validateViewLength(this.id, 'terrain', props.output.terrain, cells);
    validateViewLength(this.id, 'surface', props.output.surface, cells);
    validateViewLength(this.id, 'canopy', props.output.canopy, cells);
    validateViewLength(this.id, 'coverage', props.output.coverage, cells);
    const inputs = {
      positions: props.positions,
      classifications: props.classifications,
      parameters: props.parameters,
      gridParameters: props.gridParameters
    };
    const outputs = {
      terrain: props.output.terrain,
      surface: props.output.surface,
      canopy: props.output.canopy,
      coverage: props.output.coverage
    };
    validatePointCloudPackedViews(
      this.id,
      inputs,
      {...outputs, ...this.coverageValidity?.props.output},
      [{outputs}]
    );
    if (elevationRaster && this.coverageValidity) {
      const {bandId, verticalDatum} = elevationRaster;
      const elevationBandId = bandId ?? `${this.id}-elevation`;
      validateRequirement(
        this.id,
        typeof elevationBandId === 'string' && elevationBandId.length > 0,
        'elevationRaster.bandId must be a non-empty string'
      );
      const rasterGrid = getRasterMetadataFromPointCloudGrid(props.grid);
      const band = makeGPURasterBand(props.output.terrain, rasterGrid, {
        id: elevationBandId,
        validity: this.coverageValidity.props.output.terrainValidity,
        verticalDatum
      });
      const raster = new GPURaster({
        id: `${this.id} elevationRaster`,
        metadata: rasterGrid,
        bands: [band]
      });
      this.elevationRaster = Object.freeze({
        grid: Object.freeze(raster.metadata),
        band: Object.freeze(band),
        ...(verticalDatum !== undefined ? {verticalDatum} : {}),
        status: Object.freeze({coverage: props.output.coverage})
      });
    }
  }

  /**
   * Borrowed ground elevation with ground-only raster validity and the original coverage bits
   * in `status.coverage`. Available when `elevationRaster` is configured.
   */
  get outputElevation() {
    return this.elevationRaster;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {
      positions,
      classifications,
      grid,
      output: {terrain, surface, canopy, coverage}
    } = this.props;
    validateGraphChunkBindingRanges(graph, this.id, {
      positions,
      classifications,
      terrain,
      surface,
      canopy,
      coverage,
      ...this.coverageValidity?.props.output,
      parameters: this.props.parameters,
      gridParameters: this.props.gridParameters
    });
    validatePointCloudGridIndexBindings(
      graph,
      this.id,
      positions,
      [grid.width, grid.height, 1],
      this.props.gridParameters
    );
    validatePointCloudScratchBindings(graph, this.id, {
      'terrain extrema': terrain.length * 4,
      'surface extrema': surface.length * 4
    });
    const internal = `${this.id}-internal`;
    const indexed = createPointCloudGridIndex(
      graph,
      `${internal}-index`,
      positions,
      {
        origin: [...grid.origin, 0],
        dimensions: [grid.width, grid.height, 1],
        cellSize: grid.cellSize
      },
      true,
      getPointCloudRowDirection(grid),
      this.props.gridParameters,
      grid.cellMembership === 'exact'
    );
    const terrainKeys = createTransientView(
      graph,
      `${internal}-terrain-keys`,
      'uint32',
      terrain.length
    );
    const surfaceKeys = createTransientView(
      graph,
      `${internal}-surface-keys`,
      'uint32',
      surface.length
    );
    const parameters = this.props.parameters;
    const groundClass = parameters
      ? 'parameters[parametersOffset]'
      : `${this.props.groundClass ?? 2}u`;
    return [
      ...indexed.nodes,
      ...getPointCloudKernelNodes(graph, {
        id: `${this.id}-initialize-extrema`,
        length: terrain.length,
        inputs: {},
        outputs: {terrainKeys, surfaceKeys},
        body: 'writeTerrainKeys(index, 0xffffffffu); writeSurfaceKeys(index, 0u);'
      }),
      // Every sorted slot contributes once to its segment. Cell placement comes only from the
      // index, so a second rounded quotient cannot reject a point the index admitted.
      ...(positions.length
        ? [
            createWGSLKernelNode(graph, {
              id: `${this.id}-reduce-extrema`,
              operation: 'GPUPointCloud',
              invocationCount: positions.length,
              bindings: [
                getWGSLKernelBinding('positions', positions),
                getWGSLKernelBinding('classifications', classifications),
                getWGSLKernelBinding('sortedKeys', indexed.sortedKeys),
                getWGSLKernelBinding('sortedIndices', indexed.sortedIndices),
                ...(parameters ? [getWGSLKernelBinding('parameters', parameters)] : []),
                getWGSLKernelBinding('terrainKeys', terrainKeys, 'atomic'),
                getWGSLKernelBinding('surfaceKeys', surfaceKeys, 'atomic')
              ],
              declarations: GET_ORDERED_KEY_WGSL,
              body: `let cell = sortedKeys[sortedKeysOffset + index];
if (cell == 0xffffffffu) { return; }
let point = sortedIndices[sortedIndicesOffset + index];
let elevationKey = getOrderedKey(positions[positionsOffset + 3u * point + 2u]);
atomicMax(&surfaceKeys[surfaceKeysOffset + cell], elevationKey);
if (classifications[classificationsOffset + point] == ${groundClass}) {
  atomicMin(&terrainKeys[terrainKeysOffset + cell], elevationKey);
}`
            })
          ]
        : []),
      ...getPointCloudKernelNodes(graph, {
        id: this.id,
        length: terrain.length,
        inputs: {terrainKeys, surfaceKeys, offsets: indexed.offsets},
        outputs: {terrain, surface, canopy, coverage},
        declarations: DECODE_ORDERED_KEY_WGSL,
        body: `let minimumKey = readTerrainKeys(index);
let hasGround = minimumKey != 0xffffffffu;
let hasPoint = readOffsets(index) < readOffsets(index + 1u);
let minimum = decodeOrderedKey(select(0x80000000u, minimumKey, hasGround));
let maximum = decodeOrderedKey(select(0x80000000u, readSurfaceKeys(index), hasPoint));
// Halving first keeps the guard finite even for opposite-sign float32 endpoints.
let canopyOverflow = hasGround && hasPoint && (maximum * 0.5 - minimum * 0.5) > bitcast<f32>(0x7effffffu);
var height = 0.0;
if (hasGround && hasPoint && !canopyOverflow) { height = maximum - minimum; }
writeTerrain(index, minimum);
writeSurface(index, maximum);
writeCanopy(index, height);
writeCoverage(index, (u32(hasPoint) * ${GPU_POINT_CLOUD_COVERAGE_ANY_POINT}u) |
  (u32(hasGround) * ${GPU_POINT_CLOUD_COVERAGE_GROUND}u) |
  (u32(canopyOverflow) * ${GPU_POINT_CLOUD_COVERAGE_CANOPY_OVERFLOW}u));`
      }),
      ...(this.coverageValidity?.getCommandNodes(graph) ?? [])
    ];
  }
}
