// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeArrowVectorFromArray} from '@luma.gl/graph/arrow';
import {GPU_POINT_CLOUD_OCTREE_NODE_STRIDE} from '@luma.gl/graph/gpu-pointcloud';
import * as arrow from 'apache-arrow';

import {
  createGPUParquetEncodedPageBatchInputBuffer,
  planGPUParquetEncodedPageBatch
} from '@luma.gl/graph/gpu-parse';

import {
  GPUAdaptiveS2PredicateFilter,
  MAXIMUM_S2_PREDICATE_ROWS,
  GPUA5CellAggregation,
  GPUA5PointToCell,
  GPUDatumGridTransform,
  GPUGeoParquetTable,
  GPUPointBuffer,
  GPUS2CoveringMinimization,
  MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY,
  GPU_POINT_BUFFER_PARAMETER_LENGTH
} from '../../../src/geospatial-analysis/index';
import {
  GPULidarNoiseModel,
  COPC_MAXIMUM_BATCH_SIZE,
  GPUCOPCPageOctree,
  LASPointCloud,
  GPU_LIDAR_NOISE_MAXIMUM_RETURNS,
  GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT,
  GPU_LIDAR_NOISE_MAXIMUM_SUB_RAYS,
  GPU_LIDAR_NOISE_PARAMETER_LENGTH,
  GPUPointCloudChange,
  GPUPointCloudClothGround,
  GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH,
  GPUPointCloudCoordinateViews,
  GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT,
  type GPUPointCloudCoordinateViewsProps,
  GPUPointCloudCoverageValidity,
  GPUPointCloudNormalScale,
  GPUPointCloudFeatures,
  GPUPointCloudGround,
  GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT,
  GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT,
  GPUPointCloudGroundHeight,
  GPUPointCloudHeight,
  GPUPointCloudICP,
  GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH,
  GPU_POINT_CLOUD_MAXIMUM_WIDE_NEIGHBOR_CAPACITY,
  GPU_POINT_CLOUD_NEIGHBORHOODS_PARAMETER_LENGTH,
  GPUPointCloudNeighborhoods,
  GPUPointCloudNormalOrientation,
  GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS,
  GPUPointCloudPlotMetrics,
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT,
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT,
  GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT,
  GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT,
  type GPUPointCloudPlotMembership,
  GPUPointCloudPlaneSegmentation,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH,
  GPUPointCloudRasterize,
  GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS,
  GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS,
  GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH,
  type GPUPointCloudRasterizeSettings,
  addPointCloudRuleClassificationRecipe,
  GPUPointCloudRuleClassification,
  type GPUPointCloudRuleClassificationProps,
  GPU_POINT_CLOUD_RULE_CLASSIFICATION_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH,
  GPUPointCloudSMRF,
  GPUPointCloudStatisticalFilter,
  GPUPointCloudSurfaces,
  GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH,
  GPUPointCloudVoxelCentroids,
  GPU_POINT_CLOUD_VOXEL_CENTROIDS_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH,
  GPUPointCloudVoxelMerge,
  GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK
} from '../../../src/pointcloud-analysis/index';
import {
  addPointCloudTreeCrownsRecipe,
  GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT,
  GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/index';
import {
  GPUPointCloudSection,
  GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/index';
import {createVectorView} from '../../utils/gpu-contributor-test-utils';
import {
  nativePolygonFixture,
  pointFixture,
  polygonFixture
} from '../../geospatial/geoparquet-table/geoparquet-table-reference';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const TREE_CROWNS_AUDIT_SIDE = Math.sqrt(GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT);

function buildPointCloudTreeCrowns(
  context: KernelAuditContext,
  {
    width = TREE_CROWNS_AUDIT_SIDE,
    height = TREE_CROWNS_AUDIT_SIDE,
    pointCount = context.maximumRows(12),
    maximumSteps = width * height,
    parameterLength = GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH
  }: {
    width?: number;
    height?: number;
    pointCount?: number;
    maximumSteps?: number;
    parameterLength?: number;
  } = {}
) {
  const {graph, view} = context;
  const cellCount = width * height;
  const unsigned = (length: number) => view('uint32', length);
  context.declare(addPointCloudTreeCrownsRecipe, graph, {
    positions: view('float32x3', pointCount),
    classifications: unsigned(pointCount),
    groundClass: unsigned(1),
    grid: {origin: [0, 0], cellSize: 1, width, height},
    parameters: view('float32', parameterLength),
    maximumRadiusPixels: 64,
    maximumSteps,
    output: {
      crowns: {labels: unsigned(cellCount), validity: unsigned(cellCount)},
      points: {labels: unsigned(pointCount), validity: unsigned(pointCount)},
      trees: {
        ids: unsigned(cellCount),
        positions: view('float32x3', cellCount),
        cellCount: unsigned(cellCount),
        pointCount: unsigned(cellCount),
        maximum: view('float32', cellCount),
        status: {count: unsigned(1), requiredCount: unsigned(1), overflow: unsigned(1)}
      },
      status: {
        code: unsigned(1),
        radiusClamped: unsigned(1),
        converged: unsigned(1),
        iterationLimitReached: unsigned(1),
        complete: unsigned(1)
      }
    }
  });
}

function buildPlaneSegmentation(
  {graph, view, buffer, construct}: KernelAuditContext,
  pointCount: number,
  sourceRowCapacity: number,
  maximumIterations: number
) {
  const positions =
    pointCount === 0
      ? graph.createDataView(buffer(12), {format: 'float32x3', length: 0, byteOffset: 12})
      : view('float32x3', pointCount);
  const sourceRows =
    sourceRowCapacity === 0
      ? graph.createDataView(buffer(4), {format: 'uint32', length: 0, byteOffset: 4})
      : view('uint32', sourceRowCapacity);
  const statusWord = () => view('uint32', 1);
  graph.add(
    construct(GPUPointCloudPlaneSegmentation, {
      positions,
      distanceThreshold: GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD,
      maximumIterations,
      ...(pointCount === 0
        ? {}
        : {
            mask: view('uint32', pointCount),
            normals: view('float32x3', pointCount),
            normalStatus: view('uint32', pointCount),
            parameters: view('uint32', GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH)
          }),
      output: {
        sourceRows,
        coefficients: view('float32x4', 1),
        anchor: view('float32x3', 1),
        rootMeanSquareError: view('float32', 1),
        validity: statusWord(),
        status: {
          count: statusWord(),
          requiredCount: statusWord(),
          overflow: statusWord(),
          iterationCount: statusWord(),
          converged: statusWord(),
          iterationLimitReached: statusWord(),
          approximation: statusWord(),
          code: statusWord()
        }
      }
    })
  );
}

function buildPointCloudCoordinateViews(
  {graph, view, construct}: KernelAuditContext,
  pointCapacity: number
) {
  const props = {
    positions: view('float32x3', pointCapacity),
    mask: view('uint32', pointCapacity),
    pointCount: view('uint32', 1),
    output: {
      positions: view('float32x2', pointCapacity),
      elevations: view('float32', pointCapacity),
      sourceRows: view('uint32', pointCapacity),
      validity: view('uint32', pointCapacity),
      elevationValidity: view('uint32', pointCapacity),
      status: {complete: view('uint32', 1)}
    }
  } satisfies GPUPointCloudCoordinateViewsProps;
  graph.add(construct(GPUPointCloudCoordinateViews, props));
}

function buildClothGround(
  {graph, view, construct}: KernelAuditContext,
  maximumIterations: number,
  parameterRows = GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH
) {
  const grid = {width: 257, height: 2, rowDirection: 'south'} as const;
  const pointCount = grid.width * grid.height;
  const statusWord = () => view('uint32', 1);
  graph.add(
    construct(GPUPointCloudClothGround, {
      grid,
      maximumIterations,
      gridParameters: view('float32', GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH),
      parameters: view('float32', parameterRows),
      positions: view('float32x3', pointCount),
      mask: view('uint32', pointCount),
      output: {
        groundSurface: view('float32', grid.width * grid.height),
        groundMask: view('uint32', pointCount),
        validity: view('uint32', pointCount),
        status: {
          complete: statusWord(),
          converged: statusWord(),
          iterationCount: statusWord(),
          iterationLimitReached: statusWord(),
          approximation: statusWord()
        }
      }
    })
  );
}

function createRuleClassificationPorts(
  view: KernelAuditContext['view'],
  pointCount: number,
  planeCapacity: number
): GPUPointCloudRuleClassificationProps {
  const statusWord = () => view('uint32', 1);
  return {
    returnNumber: view('uint32', pointCount),
    mask: view('uint32', pointCount),
    features: {shapes: view('float32x3', pointCount), status: view('uint32', pointCount)},
    height: {heights: view('float32', pointCount), status: view('uint32', pointCount)},
    ground: {
      kind: 'cloth',
      groundMask: view('uint32', pointCount),
      validity: view('uint32', pointCount),
      status: {complete: statusWord()}
    },
    plane: {
      sourceRows: view('uint32', planeCapacity),
      validity: statusWord(),
      status: {
        count: statusWord(),
        requiredCount: statusWord(),
        overflow: statusWord(),
        code: statusWord(),
        iterationCount: statusWord(),
        converged: statusWord(),
        iterationLimitReached: statusWord(),
        approximation: statusWord()
      }
    },
    parameters: view('float32', GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH),
    output: {
      classifications: view('uint32', pointCount),
      validity: view('uint32', pointCount),
      status: {complete: statusWord(), invalidCount: statusWord(), inputIncomplete: statusWord()}
    }
  };
}

function buildRuleClassification(
  {graph, view, construct}: KernelAuditContext,
  pointCount: number,
  planeCapacity: number
) {
  graph.add(
    construct(
      GPUPointCloudRuleClassification,
      createRuleClassificationPorts(view, pointCount, planeCapacity)
    )
  );
}

function buildRuleClassificationRecipe({graph, view}: KernelAuditContext, pointCount: number) {
  const statusWord = () => view('uint32', 1);
  const classCount = 4;
  const classScores = () => view('float32', classCount);
  addPointCloudRuleClassificationRecipe(graph, {
    classification: createRuleClassificationPorts(view, pointCount, 4),
    referenceLabels: {values: view('uint32', pointCount)},
    agreement: {
      confusionMatrix: view('float32', classCount * classCount),
      support: classScores(),
      precision: classScores(),
      recall: classScores(),
      f1: classScores(),
      intersectionOverUnion: classScores(),
      validity: view('uint32', classCount),
      overallAccuracy: view('float32', 1),
      kappa: view('float32', 1),
      status: {
        validCount: statusWord(),
        invalidCount: statusWord(),
        complete: statusWord(),
        code: statusWord()
      }
    }
  });
}

function buildPointCloudRasterize(
  context: KernelAuditContext,
  settings: GPUPointCloudRasterizeSettings,
  pointRows = 6,
  useBorrowedParameters = false,
  outputRows = settings.grid.width * settings.grid.height
) {
  const {graph, view, construct} = context;
  graph.add(
    construct(GPUPointCloudRasterize, {
      ...settings,
      positions: view('float32x3', pointRows),
      values: view('float32', pointRows),
      mask: view('uint32', pointRows),
      ...(useBorrowedParameters
        ? {parameters: view('float32', GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH)}
        : {}),
      output: {
        pointCount: view('uint32', outputRows),
        minimum: view('float32', outputRows),
        maximum: view('float32', outputRows),
        mean: view('float32', outputRows),
        standardDeviation: view('float32', outputRows),
        idw: view('float32', outputRows),
        validity: view('uint32', outputRows),
        ...(settings.mode === 'bin' ? {cellRows: view('uint32', pointRows)} : {}),
        status: {complete: view('uint32', 1)}
      }
    })
  );
}

const POINT_CLOUD_RASTERIZE_AUDIT_GRID = {
  width: 8,
  height: 6,
  affine: [1, 0, -4, 0, -1, 3],
  pixelInterpretation: 'area'
} as const;

/** Largest square raster whose float32 or uint32 cells fit one storage binding (5792 x 5792). */
function getRasterGrid(context: KernelAuditContext) {
  const side = Math.floor(Math.sqrt(context.maximumRows(4)));
  return {
    grid: {origin: [0, 0] as const, cellSize: 1, width: side, height: side},
    cells: side * side
  };
}
/** Neighbor, feature and statistical-filter capacity maximum. */
const NEIGHBOR_CAPACITY = 64;
/** Rotation about Z by 30 degrees plus a translation, column-major. */
const ROTATION_TRANSFORM = [0.8660254, 0.5, 0, 0, -0.5, 0.8660254, 0, 0, 0, 0, 1, 0, 10, -20, 3, 1];
const SYMMETRIC_COVARIANCE = [1, 0.1, 0, 1, 0, 1] as const;

function buildPointCloudPlotMetrics(
  {graph, view, construct}: KernelAuditContext,
  kind: 'cells' | 'polygons',
  pointRows: number,
  groupRows: number,
  parameterRows = GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT + 1
) {
  const statusWord = () => view('uint32', 1);
  const status = {complete: statusWord(), unresolvedCount: statusWord(), overflow: statusWord()};
  const membership: GPUPointCloudPlotMembership =
    kind === 'cells'
      ? {
          kind,
          grid: POINT_CLOUD_RASTERIZE_AUDIT_GRID,
          cellRows: view('uint32', pointRows),
          status: {...status, candidateOverflow: statusWord()}
        }
      : {
          kind,
          featurePolygonMembership: view('uint32', pointRows * groupRows),
          status: {
            ...status,
            candidateOverflow: statusWord(),
            uncertainCount: statusWord(),
            antimeridianUncertainCount: statusWord(),
            poleUncertainCount: statusWord()
          }
        };
  graph.add(
    construct(GPUPointCloudPlotMetrics, {
      membership,
      elevations: view('float32', pointRows),
      sourceRows: view('uint32', pointRows),
      sourceStatus: {complete: statusWord()},
      mask: view('uint32', pointRows),
      returnNumber: view('uint32', pointRows),
      areas: view('float32', groupRows),
      parameters: view('float32', parameterRows),
      output: {
        pointCount: view('uint32', groupRows),
        validity: view('uint32', groupRows),
        canopyCover: view('float32', groupRows),
        pointDensity: view('float32', groupRows),
        heightPercentile: view('float32', groupRows * (parameterRows - 1)),
        returnRatio: view('float32', groupRows * GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT),
        status: {complete: statusWord()}
      }
    })
  );
}

/** Builds the point-cloud neighborhoods case with `positions` points and `queries` query rows. */
function buildNeighborhoods(
  context: KernelAuditContext,
  positions: number,
  queries: number,
  extra: {
    capacity?: number;
    grid?: {
      origin: [number, number, number];
      cellSize: number;
      dimensions: [number, number, number];
    };
  }
) {
  const {graph, view} = context;
  const capacity = extra.capacity ?? 4;
  graph.add(
    context.construct(GPUPointCloudNeighborhoods, {
      positions: view('float32x3', positions),
      queryRows: view('uint32', queries),
      radius: 1,
      capacity,
      ...(extra.grid ? {grid: extra.grid} : {}),
      output: {
        indices: view('uint32', queries * capacity),
        squaredDistances: view('float32', queries * capacity),
        counts: view('uint32', queries)
      }
    })
  );
}

/** Builds a Ground case whose radii are the given list. */
function buildGround(context: KernelAuditContext, radii: readonly number[]) {
  const {graph, view} = context;
  const grid = {origin: [0, 0] as const, cellSize: 1, width: 64, height: 64};
  graph.add(
    context.construct(GPUPointCloudGround, {
      positions: view('float32x3', 16),
      classifications: view('uint32', 16),
      grid,
      radii,
      initialThreshold: 0.25,
      slope: 0.15,
      maximumThreshold: 3,
      minimumSurface: view('float32', 4096),
      coverage: view('uint32', 4096),
      output: {
        groundMask: view('uint32', 16),
        outputClassifications: view('uint32', 16),
        status: view('uint32', 16)
      }
    })
  );
}

/** Builds an SMRF case with a window and cut of the given physical sizes (cell size one). */
function buildSMRF(context: KernelAuditContext, window: number, cut: number) {
  const {graph, view} = context;
  graph.add(
    context.construct(GPUPointCloudSMRF, {
      positions: view('float32x3', 16),
      classifications: view('uint32', 16),
      grid: {origin: [0, 0], cellSize: 1, width: 8, height: 8},
      window,
      cut,
      output: {
        groundSurface: view('float32', 64),
        groundMask: view('uint32', 16),
        outputClassifications: view('uint32', 16),
        status: view('uint32', 16)
      }
    })
  );
}

/** Builds an ICP case with the given iteration count and source and target sizes. */
function buildICP(context: KernelAuditContext, iterations: number, source: number, target: number) {
  const {graph, view} = context;
  graph.add(
    context.construct(GPUPointCloudICP, {
      source: view('float32x3', source),
      target: view('float32x3', target),
      maximumDistance: 1,
      maximumIterations: iterations,
      output: {
        transform: view('float32', 16),
        history: view('float32x3', iterations),
        inlierMask: view('uint32', source),
        status: view('uint32', 1)
      }
    })
  );
}

/** Builds a grid-indexed change case with the given cylinder radius and half depth on a 1-unit grid. */
function buildIndexedChange(context: KernelAuditContext, radius: number, halfDepth: number) {
  const {graph, view} = context;
  const cores = 16;
  graph.add(
    context.construct(GPUPointCloudChange, {
      reference: view('float32x3', 64),
      comparison: view('float32x3', 64),
      cores: view('float32x3', cores),
      normals: view('float32x3', cores),
      alignment: 'already-aligned',
      grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [8, 8, 8]},
      radius,
      halfDepth,
      output: {
        changes: view('float32x3', cores),
        roughness: view('float32x3', cores),
        counts: view('uint32', cores * 2),
        status: view('uint32', cores)
      }
    })
  );
}

/** Cases at and one step above the capacity, iteration, window and unindexed-work limits. */
function getPointCloudLimitCases(): KernelAuditCase[] {
  return [
    {
      exportName: 'GPUPointCloudNormalScale',
      name: '32 scales with indexed nearest-64 support and parameter orientation',
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUPointCloudNormalScale, {
            parameters: view('float32', 5),
            positions: view('float32x3', 128),
            queryRows: view('uint32', 16),
            radii: Array.from({length: 32}, (_, index) => 0.1 + index * 0.1),
            capacity: 64,
            grid: {origin: [-4, -4, -4], cellSize: 1, dimensions: [8, 8, 8]},
            output: {
              normals: view('float32x3', 16),
              normalScales: view('float32', 16),
              normalVariances: view('float32', 16),
              status: view('uint32', 16)
            }
          })
        )
    },
    {
      exportName: 'GPUPointCloudNormalScale',
      name: 'scale count one above 32',
      build: ({graph, view, construct}) =>
        graph.add(
          construct(GPUPointCloudNormalScale, {
            positions: view('float32x3', 16),
            parameters: view('float32', 5),
            radii: Array.from({length: 33}, (_, index) => index + 1),
            capacity: 64,
            output: {
              normals: view('float32x3', 16),
              normalScales: view('float32', 16),
              normalVariances: view('float32', 16),
              status: view('uint32', 16)
            }
          })
        )
    },
    {
      exportName: 'GPUPointCloudNeighborhoods',
      name: 'capacity one above 64',
      build: context => buildNeighborhoods(context, 64, 64, {capacity: NEIGHBOR_CAPACITY + 1})
    },
    {
      exportName: 'GPUPointCloudNeighborhoods',
      name: 'unindexed search at the work limit',
      build: context => buildNeighborhoods(context, 65536, 2048, {})
    },
    {
      exportName: 'GPUPointCloudNeighborhoods',
      name: 'unindexed search one query above the work limit',
      build: context => buildNeighborhoods(context, 65536, 2049, {})
    },
    {
      exportName: 'GPUPointCloudNeighborhoods',
      name: 'grid axis of 16777216 cells',
      build: context =>
        buildNeighborhoods(context, 64, 64, {
          grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [16777216, 1, 1]}
        })
    },
    {
      exportName: 'GPUPointCloudNeighborhoods',
      name: 'grid axis one above 16777216 cells',
      build: context =>
        buildNeighborhoods(context, 64, 64, {
          grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [16777217, 1, 1]}
        })
    },
    {
      exportName: 'GPUPointCloudFeatures',
      name: 'capacity one above 64',
      build: context => {
        const {graph, view} = context;
        const rows = 16;
        const capacity = NEIGHBOR_CAPACITY + 1;
        graph.add(
          context.construct(GPUPointCloudFeatures, {
            positions: view('float32x3', rows),
            indices: view('uint32', rows * capacity),
            counts: view('uint32', rows),
            capacity,
            output: {
              normals: view('float32x3', rows),
              eigenvalues: view('float32x3', rows),
              shapes: view('float32x3', rows),
              status: view('uint32', rows)
            }
          })
        );
      }
    },
    {
      exportName: 'GPUPointCloudStatisticalFilter',
      name: 'capacity one above 64',
      build: context => {
        const {graph, view} = context;
        const rows = 16;
        const capacity = NEIGHBOR_CAPACITY + 1;
        graph.add(
          context.construct(GPUPointCloudStatisticalFilter, {
            squaredDistances: view('float32', rows * capacity),
            counts: view('uint32', rows),
            capacity,
            output: {meanDistances: view('float32', rows), validity: view('uint32', rows)}
          })
        );
      }
    },
    {
      exportName: 'GPUPointCloudGround',
      name: 'thirty-three radii',
      build: context =>
        buildGround(
          context,
          Array.from({length: 33}, (_, index) => index + 1)
        )
    },
    {
      exportName: 'GPUPointCloudGround',
      name: 'radius one above 32 cells',
      build: context => buildGround(context, [33])
    },
    {
      exportName: 'GPUPointCloudSMRF',
      name: 'window one above 64 cells',
      build: context => buildSMRF(context, 65, 0)
    },
    {
      exportName: 'GPUPointCloudSMRF',
      name: 'cut one above 32 cells',
      build: context => buildSMRF(context, 18, 33)
    },
    {
      exportName: 'GPUPointCloudICP',
      name: 'maximumIterations one above 100',
      build: context => buildICP(context, 101, 16, 16)
    },
    {
      exportName: 'GPUPointCloudICP',
      name: 'unindexed search one source point above the work limit',
      build: context =>
        buildICP(context, 2, Math.floor(GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK / 8192) + 1, 8192)
    },
    {
      exportName: 'GPUPointCloudHeight',
      name: 'inverse-distance reach one above 64 cells',
      build: context => {
        const {graph, view} = context;
        graph.add(
          context.construct(GPUPointCloudHeight, {
            positions: view('float32x3', 16),
            grid: {origin: [0, 0], cellSize: 1, width: 8, height: 8},
            terrain: view('float32', 64),
            coverage: view('uint32', 64),
            interpolation: {method: 'idw', radius: 65},
            output: {heights: view('float32', 16), status: view('uint32', 16)}
          })
        );
      }
    },
    {
      exportName: 'GPUPointCloudHeight',
      name: 'inverse-distance power one above 8',
      build: context => {
        const {graph, view} = context;
        graph.add(
          context.construct(GPUPointCloudHeight, {
            positions: view('float32x3', 16),
            grid: {origin: [0, 0], cellSize: 1, width: 8, height: 8},
            terrain: view('float32', 64),
            coverage: view('uint32', 64),
            interpolation: {method: 'idw', radius: 4, power: 9},
            output: {heights: view('float32', 16), status: view('uint32', 16)}
          })
        );
      }
    },
    {
      exportName: 'GPUPointCloudChange',
      name: 'indexed cylinder visiting 101 cells per axis',
      // (ceil(2 * hypot(7, 48)) + 3)^3 = 101^3 cells, below the 2^20 limit.
      build: context => buildIndexedChange(context, 48, 7)
    },
    {
      exportName: 'GPUPointCloudChange',
      name: 'indexed cylinder visiting 102 cells per axis',
      // (ceil(2 * hypot(7, 49)) + 3)^3 = 102^3 cells, one axis step above the 2^20 limit.
      build: context => buildIndexedChange(context, 49, 7)
    },
    {
      exportName: 'GPUPointCloudNeighborhoods',
      name: 'grid of more than 4294967294 cells',
      build: context =>
        buildNeighborhoods(context, 64, 64, {
          grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [16777216, 256, 1]}
        })
    }
  ];
}

/** Kernel-audit cases for point clouds and datum grids. */
export const POINTCLOUD_AND_DATUM_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUCOPCPageOctree',
    name: 'maximum page and cube depth with all six status outputs',
    build: ({graph, view, construct}) => {
      const pointCount = COPC_MAXIMUM_BATCH_SIZE;
      const coordinates = new Float64Array(pointCount * 3);
      coordinates[coordinates.length - 1] = 1;
      const positions = makeArrowVectorFromArray(coordinates, new arrow.Float64(), 3);
      const cloud = new LASPointCloud(
        {data: {numRows: pointCount, getChild: name => (name === 'POSITION' ? positions : null)}},
        {
          spatialContext: {
            coordinateSpace: 'planar',
            metric: 'native',
            units: 'meters',
            axisMetersPerUnit: [1, 1, 1]
          }
        }
      );
      graph.add(
        construct(GPUCOPCPageOctree, {
          page: {nodeId: '0-0-0-0', nodeRowOffset: 0, cloud, approximation: 1},
          positions: view('float32x3', pointCount, 'positions'),
          maximumDepth: 10,
          nodePointLimit: pointCount,
          samplingLevels: 10,
          output: {
            pointIndices: view('uint32', pointCount, 'point-indices'),
            nodes: view('uint32', pointCount * GPU_POINT_CLOUD_OCTREE_NODE_STRIDE, 'nodes'),
            status: {
              count: view('uint32', 1, 'count'),
              requiredCount: view('uint32', 1, 'required-count'),
              overflow: view('uint32', 1, 'overflow'),
              invalidCount: view('uint32', 1, 'invalid-count'),
              complete: view('uint32', 1, 'complete'),
              approximation: view('uint32', 1, 'approximation')
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPULidarNoiseModel',
    name: 'maximum sub-rays and returns with all optional bindings',
    build: ({graph, view, construct}) => {
      const subRayCount = GPU_LIDAR_NOISE_MAXIMUM_SUB_RAYS;
      const maximumReturns = GPU_LIDAR_NOISE_MAXIMUM_RETURNS;
      const pulseCount = Math.floor(GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT / subRayCount);
      const sampleCount = pulseCount * subRayCount;
      const capacity = pulseCount * maximumReturns;
      const statusWord = () => view('uint32', 1);
      graph.add(
        construct(GPULidarNoiseModel, {
          pulseIds: view('uint32', pulseCount),
          directions: view('float32x3', pulseCount),
          ranges: view('float32', sampleCount),
          sampleAttributes: view('float32x3', sampleCount),
          mask: view('uint32', sampleCount),
          inputStatus: {
            candidateOverflow: statusWord(),
            overflow: statusWord(),
            unresolvedCount: statusWord(),
            complete: statusWord()
          },
          parameters: view('uint32', GPU_LIDAR_NOISE_PARAMETER_LENGTH),
          subRayCount,
          maximumReturns,
          output: {
            ids: view('uint32', capacity),
            positions: view('float32x3', capacity),
            ranges: view('float32', capacity),
            intensities: view('float32', capacity),
            sourcePulseRows: view('uint32', capacity),
            returnNumbers: view('uint32', capacity),
            status: {
              count: statusWord(),
              requiredCount: statusWord(),
              overflow: statusWord(),
              candidateOverflow: statusWord(),
              complete: statusWord(),
              approximation: statusWord(),
              inputIncomplete: statusWord()
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudChange',
    name: 'transform alignment, full uncertainty at the unindexed work limit',
    build: context => {
      const {graph, view} = context;
      const cores = 16384;
      const points = Math.floor(GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK / cores / 2);
      graph.add(
        context.construct(GPUPointCloudChange, {
          reference: view('float32x3', points),
          comparison: view('float32x3', points),
          cores: view('float32x3', cores),
          normals: view('float32x3', cores),
          alignment: {transform: view('float32', 16)},
          radius: 2,
          halfDepth: 4,
          minimumSupport: 5,
          registrationError: 0.01,
          registrationCovariance: SYMMETRIC_COVARIANCE,
          uncertaintyCombination: 'quadrature',
          confidenceMultiplier: 2.58,
          output: {
            changes: view('float32x3', cores),
            roughness: view('float32x3', cores),
            counts: view('uint32', cores * 2),
            status: view('uint32', cores)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudChange',
    name: 'unindexed scan one core above the work limit',
    build: context => {
      const {graph, view} = context;
      const points = 8192;
      const cores = Math.floor(GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK / (2 * points)) + 1;
      graph.add(
        context.construct(GPUPointCloudChange, {
          reference: view('float32x3', points),
          comparison: view('float32x3', points),
          cores: view('float32x3', cores),
          normals: view('float32x3', cores),
          alignment: 'already-aligned',
          radius: 2,
          halfDepth: 4,
          output: {
            changes: view('float32x3', cores),
            roughness: view('float32x3', cores),
            counts: view('uint32', cores * 2),
            status: view('uint32', cores)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudChange',
    name: 'grid, transform alignment and full uncertainty with clouds and cores at the binding limit',
    build: context => {
      const {graph, view, maximumRows} = context;
      const points = maximumRows(12);
      const cores = maximumRows(12);
      graph.add(
        context.construct(GPUPointCloudChange, {
          reference: view('float32x3', points),
          comparison: view('float32x3', points),
          cores: view('float32x3', cores),
          normals: view('float32x3', cores),
          alignment: {transform: view('float32', 16)},
          grid: {origin: [-100, -100, -100], dimensions: [1024, 1024, 31], cellSize: 0.5},
          radius: 2,
          halfDepth: 4,
          minimumSupport: 5,
          registrationError: 0.01,
          registrationCovariance: SYMMETRIC_COVARIANCE,
          uncertaintyCombination: 'quadrature',
          confidenceMultiplier: 2.58,
          output: {
            changes: view('float32x3', cores),
            roughness: view('float32x3', cores),
            counts: view('uint32', cores * 2),
            status: view('uint32', cores)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudChange',
    name: 'sampling covariance at 32768 points per cloud',
    build: context => {
      const {graph, view} = context;
      const cores = 2048;
      graph.add(
        context.construct(GPUPointCloudChange, {
          reference: view('float32x3', 32768),
          comparison: view('float32x3', 32768),
          cores: view('float32x3', cores),
          normals: view('float32x3', cores),
          alignment: 'already-aligned',
          radius: 2,
          halfDepth: 4,
          samplingCovariance: {
            referenceVariance: 0.01,
            comparisonVariance: 0.02,
            correlationLength: 1
          },
          output: {
            changes: view('float32x3', cores),
            roughness: view('float32x3', cores),
            counts: view('uint32', cores * 2),
            status: view('uint32', cores)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudChange',
    name: 'sampling covariance one point above 32768 per cloud',
    build: context => {
      const {graph, view} = context;
      const cores = 64;
      graph.add(
        context.construct(GPUPointCloudChange, {
          reference: view('float32x3', 32769),
          comparison: view('float32x3', 32768),
          cores: view('float32x3', cores),
          normals: view('float32x3', cores),
          alignment: 'already-aligned',
          radius: 2,
          halfDepth: 4,
          samplingCovariance: {
            referenceVariance: 0.01,
            comparisonVariance: 0.02,
            correlationLength: 1
          },
          output: {
            changes: view('float32x3', cores),
            roughness: view('float32x3', cores),
            counts: view('uint32', cores * 2),
            status: view('uint32', cores)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudFeatures',
    name: 'capacity 64 with covariance and viewpoint at the binding limit',
    build: context => {
      const {graph, view, maximumRows} = context;
      const rows = maximumRows(NEIGHBOR_CAPACITY * 4);
      graph.add(
        context.construct(GPUPointCloudFeatures, {
          positions: view('float32x3', maximumRows(12)),
          indices: view('uint32', rows * NEIGHBOR_CAPACITY),
          counts: view('uint32', rows),
          capacity: NEIGHBOR_CAPACITY,
          viewpoint: [0, 0, 100],
          output: {
            normals: view('float32x3', rows),
            eigenvalues: view('float32x3', rows),
            covariance: view('float32', rows * 6),
            shapes: view('float32x3', rows),
            status: view('uint32', rows)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudNormalOrientation',
    name: 'capacity 64, Euclidean tree and both optional input statuses near the binding limit',
    build: ({graph, view, construct, maximumRows}) => {
      const rows = Math.floor((maximumRows(4) + 1) / (NEIGHBOR_CAPACITY + 1));
      const statusWord = () => view('uint32', 1);
      graph.add(
        construct(GPUPointCloudNormalOrientation, {
          normals: view('float32x3', rows),
          neighbors: {
            indices: view('uint32', rows * NEIGHBOR_CAPACITY),
            counts: view('uint32', rows),
            capacity: NEIGHBOR_CAPACITY,
            status: view('uint32', rows)
          },
          euclideanTreeEdges: view('uint32x2', rows - 1),
          featureStatus: view('uint32', rows),
          maximumIterations: GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS,
          output: {
            normals: view('float32x3', rows),
            validity: view('uint32', rows),
            componentRows: view('uint32', rows),
            status: {
              complete: statusWord(),
              converged: statusWord(),
              iterationCount: statusWord(),
              iterationLimitReached: statusWord(),
              candidateOverflow: statusWord(),
              inputIncomplete: statusWord()
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudPlaneSegmentation',
    name: 'maximum rows and proposals with mask, normals, status and parameter words',
    build: context =>
      buildPlaneSegmentation(
        context,
        GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
        GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
        GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS
      )
  },
  {
    exportName: 'GPUPointCloudPlaneSegmentation',
    name: 'empty cloud and empty destination at their buffer boundaries',
    build: context => buildPlaneSegmentation(context, 0, 0, 1)
  },
  {
    exportName: 'GPUPointCloudPlaneSegmentation',
    name: 'nonempty cloud with support-only output at the buffer boundary',
    build: context => buildPlaneSegmentation(context, 4097, 0, 4)
  },
  {
    exportName: 'GPUPointCloudGround',
    name: 'thirty-two radii on a binding-limit square grid',
    build: context => {
      const {graph, view, maximumRows} = context;
      const points = maximumRows(12);
      const {grid, cells} = getRasterGrid(context);
      graph.add(
        context.construct(GPUPointCloudGround, {
          positions: view('float32x3', points),
          classifications: view('uint32', points),
          grid,
          radii: Array.from({length: 32}, (_, index) => index + 1),
          initialThreshold: 0.25,
          slope: 0.15,
          maximumThreshold: 3,
          minimumSurface: view('float32', cells),
          coverage: view('uint32', cells),
          output: {
            groundMask: view('uint32', points),
            outputClassifications: view('uint32', points),
            status: view('uint32', points)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudICP',
    name: 'unweighted point-to-plane, 100 iterations, origin and target grid',
    build: context => {
      const {graph, view, maximumRows} = context;
      const points = maximumRows(12);
      graph.add(
        context.construct(GPUPointCloudICP, {
          source: view('float32x3', points),
          target: view('float32x3', points),
          origin: [500000, 4000000, 100],
          initialTransform: ROTATION_TRANSFORM,
          maximumDistance: 5,
          targetGrid: {origin: [-100, -100, -100], dimensions: [1024, 1024, 31], cellSize: 0.5},
          metric: 'point-to-plane',
          targetNormals: view('float32x3', points),
          maximumIterations: 100,
          translationTolerance: 1e-6,
          rotationTolerance: 1e-6,
          output: {
            transform: view('float32', 16),
            history: view('float32x3', 100),
            inlierMask: view('uint32', points),
            status: view('uint32', 1)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudICP',
    name: 'point-to-point Huber at the unindexed work limit',
    build: context => {
      const {graph, view} = context;
      const source = 16384;
      graph.add(
        context.construct(GPUPointCloudICP, {
          source: view('float32x3', source),
          target: view('float32x3', GPU_POINT_CLOUD_MAXIMUM_UNINDEXED_WORK / source),
          maximumDistance: 5,
          robust: {method: 'huber', scale: 1},
          maximumIterations: 100,
          output: {
            transform: view('float32', 16),
            history: view('float32x3', 100),
            inlierMask: view('uint32', source),
            status: view('uint32', 1)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudICP',
    name: 'generalized Huber with packed covariances and an exact target grid',
    build: ({graph, view, construct}) => {
      const sourceCount = 4096;
      const targetCount = 8192;
      const maximumIterations = 100;
      graph.add(
        construct(GPUPointCloudICP, {
          source: view('float32x3', sourceCount),
          target: view('float32x3', targetCount),
          sourceCovariance: view('float32', 6 * sourceCount),
          targetCovariance: view('float32', 6 * targetCount),
          metric: 'generalized',
          maximumDistance: 5,
          targetGrid: {origin: [-100, -100, -100], dimensions: [64, 64, 64], cellSize: 0.5},
          robust: {method: 'huber', scale: 1},
          maximumIterations,
          output: {
            transform: view('float32', 16),
            history: view('float32x3', maximumIterations),
            inlierMask: view('uint32', sourceCount),
            status: view('uint32', 1)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudICP',
    name: 'trimmed point-to-point with full coarse search, target grid and live parameters',
    build: context => {
      const {graph, view} = context;
      const sourceCount = 513;
      const maximumIterations = 2;
      graph.add(
        context.construct(GPUPointCloudICP, {
          source: view('float32x3', sourceCount),
          target: view('float32x3', 16),
          targetGrid: {origin: [-8, -8, -8], dimensions: [16, 16, 16], cellSize: 1},
          parameters: view('float32', GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH),
          maximumDistance: 1,
          maximumIterations,
          overlapRatio: 0.75,
          globalAlignment: true,
          output: {
            transform: view('float32', 16),
            history: view('float32x3', maximumIterations),
            inlierMask: view('uint32', sourceCount),
            status: view('uint32', 1),
            globalAlignment: {status: {approximation: view('uint32', 1)}}
          }
        })
      );
    }
  },
  ...(['serial', 'cooperative'] as const).map(
    (strategy): KernelAuditCase => ({
      exportName: 'GPUPointCloudNeighborhoods',
      name: `${strategy} capacity 64 with query rows, support bounds and grid`,
      build: context => {
        const {graph, view, maximumRows} = context;
        const queries = maximumRows(NEIGHBOR_CAPACITY * 4);
        graph.add(
          context.construct(GPUPointCloudNeighborhoods, {
            positions: view('float32x3', maximumRows(12)),
            queryRows: view('uint32', queries),
            supportBounds: {minimum: [-100, -100, -100], maximum: [100, 100, 100]},
            radius: 2,
            capacity: NEIGHBOR_CAPACITY,
            strategy,
            grid: {origin: [-100, -100, -100], cellSize: 2, dimensions: [1024, 1024, 31]},
            output: {
              indices: view('uint32', queries * NEIGHBOR_CAPACITY),
              squaredDistances: view('float32', queries * NEIGHBOR_CAPACITY),
              counts: view('uint32', queries),
              status: view('uint32', queries)
            }
          })
        );
      }
    })
  ),
  ...(['serial', 'cooperative'] as const).map(
    (strategy): KernelAuditCase => ({
      exportName: 'GPUPointCloudNeighborhoods',
      name: `${strategy} all-pairs capacity 64 without grid`,
      build: context => {
        const {graph, view} = context;
        const queries = 4096;
        graph.add(
          context.construct(GPUPointCloudNeighborhoods, {
            positions: view('float32x3', queries),
            radius: 1,
            capacity: NEIGHBOR_CAPACITY,
            strategy,
            output: {
              indices: view('uint32', queries * NEIGHBOR_CAPACITY),
              squaredDistances: view('float32', queries * NEIGHBOR_CAPACITY),
              counts: view('uint32', queries)
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUPointCloudNeighborhoods',
    name: 'cooperative-wide at 256 slots with borrowed grid and radius parameters',
    build: context => {
      const {graph, view, maximumRows} = context;
      const capacity = GPU_POINT_CLOUD_MAXIMUM_WIDE_NEIGHBOR_CAPACITY;
      const queries = maximumRows((2 * capacity + 1) * 4);
      graph.add(
        context.construct(GPUPointCloudNeighborhoods, {
          positions: view('float32x3', queries),
          queryRows: view('uint32', queries),
          radius: 2,
          capacity,
          strategy: 'cooperative-wide',
          grid: {origin: [-100, -100, -100], cellSize: 2, dimensions: [64, 64, 64]},
          gridParameters: view('float32', GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH),
          parameters: view('float32', GPU_POINT_CLOUD_NEIGHBORHOODS_PARAMETER_LENGTH),
          output: {
            indices: view('uint32', queries * capacity),
            squaredDistances: view('float32', queries * capacity),
            counts: view('uint32', queries),
            status: view('uint32', queries)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudSMRF',
    name: '64-cell window, 32-cell cut, mask and all outputs on binding-limit square',
    build: context => {
      const {graph, view, maximumRows} = context;
      const points = maximumRows(12);
      const {grid, cells} = getRasterGrid(context);
      graph.add(
        context.construct(GPUPointCloudSMRF, {
          positions: view('float32x3', points),
          classifications: view('uint32', points),
          mask: view('uint32', points),
          grid,
          slope: 0.2,
          scalar: 1.5,
          threshold: 0.6,
          window: 64,
          cut: 32,
          groundClass: 2,
          otherClass: 1,
          onlyGround: true,
          output: {
            groundSurface: view('float32', cells),
            groundMask: view('uint32', points),
            outputClassifications: view('uint32', points),
            status: view('uint32', points)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudClothGround',
    name: 'maximum sweep budget and hierarchical reduction with mask and packed parameters',
    build: context => buildClothGround(context, GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS)
  },
  {
    exportName: 'GPUPointCloudClothGround',
    name: 'sweep budget one above the maximum',
    build: context => buildClothGround(context, GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS + 1)
  },
  {
    exportName: 'GPUPointCloudClothGround',
    name: 'cloth settings view one row short',
    build: context =>
      buildClothGround(
        context,
        GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS,
        GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH - 1
      )
  },
  {
    exportName: 'GPUPointCloudRuleClassification',
    name: 'binding-limited source with maximum plane capacity, mask and cloth certificate',
    build: context =>
      buildRuleClassification(
        context,
        Math.min(GPU_POINT_CLOUD_RULE_CLASSIFICATION_MAXIMUM_POINT_COUNT, context.maximumRows(12)),
        GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS
      )
  },
  {
    exportName: 'GPUPointCloudRuleClassification',
    name: 'zero point and plane rows',
    build: context => buildRuleClassification(context, 0, 0)
  },
  {
    exportName: 'GPUPointCloudRuleClassification',
    name: 'plane source-row capacity one above the maximum',
    build: context =>
      buildRuleClassification(context, 3, GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS + 1)
  },
  {
    exportName: 'addPointCloudRuleClassificationRecipe',
    name: 'classification, reference normalization and agreement',
    build: context => buildRuleClassificationRecipe(context, 16)
  },
  {
    exportName: 'GPUPointCloudCoordinateViews',
    name: 'device-sized packed split with point count and mask',
    build: context =>
      buildPointCloudCoordinateViews(
        context,
        Math.min(context.maximumRows(12), GPU_POINT_CLOUD_COORDINATE_VIEWS_MAXIMUM_POINT_COUNT)
      )
  },
  {
    exportName: 'GPUPointCloudCoordinateViews',
    name: 'empty source with scalar completeness publication',
    build: context => buildPointCloudCoordinateViews(context, 0)
  },
  {
    exportName: 'GPUPointCloudStatisticalFilter',
    name: 'capacity 64 at the binding limit',
    build: context => {
      const {graph, view, maximumRows} = context;
      const rows = maximumRows(NEIGHBOR_CAPACITY * 4);
      graph.add(
        context.construct(GPUPointCloudStatisticalFilter, {
          squaredDistances: view('float32', rows * NEIGHBOR_CAPACITY),
          counts: view('uint32', rows),
          capacity: NEIGHBOR_CAPACITY,
          standardDeviations: 3,
          output: {meanDistances: view('float32', rows), validity: view('uint32', rows)}
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudStatisticalFilter',
    name: 'partitioned threshold and support status at capacity 64 and the binding limit',
    build: context => {
      const {graph, view, maximumRows} = context;
      const rows = maximumRows(NEIGHBOR_CAPACITY * 4);
      graph.add(
        context.construct(GPUPointCloudStatisticalFilter, {
          squaredDistances: view('float32', rows * NEIGHBOR_CAPACITY),
          counts: view('uint32', rows),
          capacity: NEIGHBOR_CAPACITY,
          neighborhoodStatus: view('uint32', rows),
          partitionedThreshold: {
            threshold: view('float32', 1),
            status: {complete: view('uint32', 1)}
          },
          output: {
            meanDistances: view('float32', rows),
            validity: view('uint32', rows),
            thresholdComplete: view('uint32', 1)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudSurfaces',
    name: 'ground class on a binding-limit square grid',
    build: context => {
      const {graph, view, maximumRows} = context;
      const points = maximumRows(12);
      const {grid, cells} = getRasterGrid(context);
      graph.add(
        new GPUPointCloudSurfaces({
          positions: view('float32x3', points),
          classifications: view('uint32', points),
          groundClass: 2,
          grid,
          output: {
            terrain: view('float32', cells),
            surface: view('float32', cells),
            canopy: view('float32', cells),
            coverage: view('uint32', cells)
          }
        })
      );
    }
  },
  ...(['fixed grid and validity', 'runtime grid'] as const).map(
    (configuration): KernelAuditCase => ({
      exportName: 'GPUPointCloudSurfaces',
      name: `exact membership with ${configuration}`,
      build: ({graph, view}) => {
        const grid = {
          origin: [10, -2],
          width: 17,
          height: 3,
          cellSize: 0.5,
          cellMembership: 'exact'
        } as const;
        const cellCount = grid.width * grid.height;
        graph.add(
          new GPUPointCloudSurfaces({
            positions: view('float32x3', 257),
            classifications: view('uint32', 257),
            parameters: view('uint32', GPU_POINT_CLOUD_SURFACES_PARAMETER_LENGTH),
            grid,
            output: {
              terrain: view('float32', cellCount),
              surface: view('float32', cellCount),
              canopy: view('float32', cellCount),
              coverage: view('uint32', cellCount)
            },
            ...(configuration === 'runtime grid'
              ? {gridParameters: view('float32', GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH)}
              : {
                  elevationRaster: {
                    coverageValidity: {
                      output: {
                        terrainValidity: view('uint32', cellCount),
                        surfaceValidity: view('uint32', cellCount),
                        canopyValidity: view('uint32', cellCount)
                      }
                    }
                  }
                })
          })
        );
      }
    })
  ),
  {
    exportName: 'addPointCloudTreeCrownsRecipe',
    name: 'maximum FIFO grid, summit radius and packed points with all outputs',
    build: context => buildPointCloudTreeCrowns(context)
  },
  {
    exportName: 'addPointCloudTreeCrownsRecipe',
    name: 'FIFO grid cell count one above the maximum',
    build: context =>
      buildPointCloudTreeCrowns(context, {
        width: GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT + 1,
        height: 1,
        pointCount: 1
      })
  },
  {
    exportName: 'addPointCloudTreeCrownsRecipe',
    name: 'FIFO pop budget one above the cell count',
    build: context =>
      buildPointCloudTreeCrowns(context, {
        pointCount: 1,
        maximumSteps: GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT + 1
      })
  },
  {
    exportName: 'addPointCloudTreeCrownsRecipe',
    name: 'point count one above the packed position limit',
    build: context => buildPointCloudTreeCrowns(context, {pointCount: context.maximumRows(12) + 1})
  },
  {
    exportName: 'addPointCloudTreeCrownsRecipe',
    name: 'settings view one row short',
    build: context =>
      buildPointCloudTreeCrowns(context, {
        pointCount: 1,
        parameterLength: GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH - 1
      })
  },
  ...(
    [{method: 'idw', radius: 64, power: 8, minimumSupport: 4}, {method: 'bilinear'}] as const
  ).map(
    (interpolation): KernelAuditCase => ({
      exportName: 'GPUPointCloudHeight',
      name: `${interpolation.method} interpolation with Surfaces coverage bit`,
      build: context => {
        const {graph, view, maximumRows} = context;
        const points = maximumRows(12);
        const {grid, cells} = getRasterGrid(context);
        graph.add(
          context.construct(GPUPointCloudHeight, {
            positions: view('float32x3', points),
            grid,
            terrain: view('float32', cells),
            coverage: view('uint32', cells),
            coverageBit: 2,
            interpolation,
            output: {heights: view('float32', points), status: view('uint32', points)}
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUPointCloudGroundHeight',
    name: 'Delaunay site capacity with ground mask and geoid validity',
    build: ({graph, view, construct, maximumRows}) => {
      const siteCount = GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_DELAUNAY_SITE_COUNT;
      const queryCount = maximumRows(12);
      graph.add(
        construct(GPUPointCloudGroundHeight, {
          method: 'delaunay',
          positions: view('float32x3', queryCount),
          groundPositions: view('float32x3', siteCount),
          mask: view('uint32', siteCount),
          geoid: {
            direction: 'ellipsoidal-to-orthometric',
            grid: {width: 2, height: 2, affine: [1, 0, 0, 0, -1, 1], pixelInterpretation: 'point'},
            parameters: view('float32', GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH),
            positions: view('float32x2', queryCount),
            band: {
              id: 'undulation',
              format: 'float32',
              storage: {kind: 'buffer', values: view('float32', 4)},
              validity: view('uint32', 4)
            }
          },
          output: {
            heights: view('float32', queryCount),
            validity: view('uint32', queryCount),
            pointStatus: view('uint32', queryCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudGroundHeight',
    name: 'nearest site capacity with ground mask and full tree visit budget',
    build: ({graph, view, construct, maximumRows}) => {
      const siteCount = GPU_POINT_CLOUD_GROUND_HEIGHT_MAXIMUM_NEAREST_SITE_COUNT;
      const queryCount = maximumRows(12);
      graph.add(
        construct(GPUPointCloudGroundHeight, {
          method: 'nearest',
          positions: view('float32x3', queryCount),
          groundPositions: view('float32x3', siteCount),
          mask: view('uint32', siteCount),
          maximumNodeVisits: 2 * siteCount - 1,
          output: {
            heights: view('float32', queryCount),
            validity: view('uint32', queryCount),
            pointStatus: view('uint32', queryCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'radius mode with replay parameters, selected values, mask and all outputs',
    build: context =>
      buildPointCloudRasterize(context, {grid: POINT_CLOUD_RASTERIZE_AUDIT_GRID}, 6, true)
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'radius mode at maximum radius, points and grid cell count',
    build: context =>
      buildPointCloudRasterize(
        context,
        {
          grid: {...POINT_CLOUD_RASTERIZE_AUDIT_GRID, width: 531, height: 2179},
          radius: GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS
        },
        GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT
      )
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'bin mode at maximum axis length and affine condition number',
    build: context =>
      buildPointCloudRasterize(context, {
        grid: {
          ...POINT_CLOUD_RASTERIZE_AUDIT_GRID,
          width: GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS,
          height: 1,
          affine: [1, 0, -4, 0, -1 / 32, 3]
        },
        mode: 'bin'
      })
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'projected radius one above the cell limit',
    build: context =>
      buildPointCloudRasterize(context, {grid: POINT_CLOUD_RASTERIZE_AUDIT_GRID, radius: 17})
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'affine condition number above the maximum',
    build: context =>
      buildPointCloudRasterize(context, {
        grid: {...POINT_CLOUD_RASTERIZE_AUDIT_GRID, affine: [1, 0, -4, 0, -1 / 64, 3]}
      })
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'grid axis one above the maximum',
    build: context =>
      buildPointCloudRasterize(
        context,
        {grid: {...POINT_CLOUD_RASTERIZE_AUDIT_GRID, width: 131073, height: 1}},
        6,
        false,
        1
      )
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'grid cell count one above the maximum',
    build: context =>
      buildPointCloudRasterize(
        context,
        {grid: {...POINT_CLOUD_RASTERIZE_AUDIT_GRID, width: 50, height: 23141}},
        6,
        false,
        1
      )
  },
  {
    exportName: 'GPUPointCloudRasterize',
    name: 'point count one above the maximum',
    build: context =>
      buildPointCloudRasterize(
        context,
        {grid: POINT_CLOUD_RASTERIZE_AUDIT_GRID},
        GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT + 1
      )
  },
  {
    exportName: 'GPUPointCloudSection',
    name: 'bent alignment fixture shape with mask and both compact row passes',
    build: ({graph, view, construct}) => {
      const pointCount = 14;
      const vertexCount = 5;
      const outputCapacity = 11;
      const statusWord = () => view('uint32', 1);
      graph.add(
        construct(GPUPointCloudSection, {
          positions: view('float32x3', pointCount),
          alignment: view('float32x2', vertexCount),
          mask: view('uint32', pointCount),
          parameters: view('float32', GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH),
          candidateCapacity: 64,
          output: {
            ids: view('uint32', outputCapacity),
            chainage: view('float32', outputCapacity),
            signedOffsets: view('float32', outputCapacity),
            elevations: view('float32', outputCapacity),
            validity: statusWord(),
            status: {
              count: statusWord(),
              requiredCount: statusWord(),
              overflow: statusWord(),
              candidateOverflow: statusWord(),
              complete: statusWord()
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudPlotMetrics',
    name: 'cell radix sort with maximum source rows and all source attributes',
    build: context =>
      buildPointCloudPlotMetrics(
        context,
        'cells',
        GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT,
        POINT_CLOUD_RASTERIZE_AUDIT_GRID.width * POINT_CLOUD_RASTERIZE_AUDIT_GRID.height
      )
  },
  {
    exportName: 'GPUPointCloudPlotMetrics',
    name: 'maximum dense polygon matrix and group tables with geographic status',
    build: context =>
      buildPointCloudPlotMetrics(
        context,
        'polygons',
        GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT /
          GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT,
        GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT
      )
  },
  {
    exportName: 'GPUPointCloudPlotMetrics',
    name: 'empty plot populations and dense destinations',
    build: context => buildPointCloudPlotMetrics(context, 'polygons', 0, 3, 2)
  },
  {
    exportName: 'GPUPointCloudPlotMetrics',
    name: 'zero plots and completeness only',
    build: context => buildPointCloudPlotMetrics(context, 'polygons', 3, 0, 2)
  },
  {
    exportName: 'GPUPointCloudPlotMetrics',
    name: 'dense polygon membership one row above the maximum',
    build: context => buildPointCloudPlotMetrics(context, 'polygons', 5, 838861, 2)
  },
  {
    exportName: 'GPUPointCloudPlotMetrics',
    name: 'group count one above the maximum',
    build: context =>
      buildPointCloudPlotMetrics(
        context,
        'polygons',
        1,
        GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT + 1,
        2
      )
  },
  {
    exportName: 'GPUPointCloudPlotMetrics',
    name: 'parameter view one row above the maximum',
    build: context =>
      buildPointCloudPlotMetrics(
        context,
        'polygons',
        1,
        1,
        GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT + 2
      )
  },
  {
    exportName: 'GPUPointCloudVoxelCentroids',
    name: 'binding-bounded mean tree with mask and dense voxel outputs',
    build: context => {
      const {graph, view, maximumRows} = context;
      const pointCount = Math.min(
        GPU_POINT_CLOUD_VOXEL_CENTROIDS_MAXIMUM_POINT_COUNT,
        maximumRows(24)
      );
      const gridSize = [512, 512, 32] as const;
      const voxelCount = gridSize[0] * gridSize[1] * gridSize[2];
      graph.add(
        context.construct(GPUPointCloudVoxelCentroids, {
          positions: view('float32x3', pointCount),
          mask: view('uint32', pointCount),
          parameters: view('float32', GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH),
          gridSize,
          output: {
            counts: view('uint32', voxelCount),
            centroids: view('float32x3', voxelCount),
            representatives: view('uint32', voxelCount),
            status: {complete: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudVoxelMerge',
    name: 'four parts with float32x4 attribute at the binding limit',
    build: context => {
      const {graph, view, maximumRows} = context;
      const voxels = maximumRows(16);
      const part = (sourceRowOffset: number) => ({
        counts: view('uint32', voxels),
        centroids: view('float32x3', voxels),
        representatives: view('uint32', voxels),
        sourceRowOffset,
        status: {complete: view('uint32', 1)},
        attribute: {means: view('float32x4', voxels), counts: view('uint32', voxels)}
      });
      graph.add(
        new GPUPointCloudVoxelMerge({
          partitionPolicy: 'disjoint-owned-rows',
          parts: [part(0), part(1_000_000), part(2_000_000_000), part(0xfffffffe)],
          output: {
            counts: view('uint32', voxels),
            centroids: view('float32x3', voxels),
            representatives: view('uint32', voxels),
            attribute: {means: view('float32x4', voxels), counts: view('uint32', voxels)},
            status: view('uint32', voxels)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUPointCloudVoxelMerge',
    name: 'two parts without attribute',
    build: context => {
      const {graph, view, maximumRows} = context;
      const voxels = maximumRows(12);
      const part = (sourceRowOffset: number) => ({
        counts: view('uint32', voxels),
        centroids: view('float32x3', voxels),
        representatives: view('uint32', voxels),
        sourceRowOffset
      });
      graph.add(
        new GPUPointCloudVoxelMerge({
          partitionPolicy: 'disjoint-owned-rows',
          parts: [part(0), part(1000)],
          output: {
            counts: view('uint32', voxels),
            centroids: view('float32x3', voxels),
            representatives: view('uint32', voxels),
            status: view('uint32', voxels)
          }
        })
      );
    }
  },
  ...(['257 cells', 'cells at the binding limit'] as const).map(
    (name): KernelAuditCase => ({
      exportName: 'GPUPointCloudCoverageValidity',
      name,
      build: context => {
        const {graph, view, maximumRows} = context;
        const count = name === '257 cells' ? 257 : maximumRows(4);
        graph.add(
          context.construct(GPUPointCloudCoverageValidity, {
            id: 'coverage-validity-audit',
            coverage: view('uint32', count, 'coverage'),
            output: {
              surfaceValidity: view('uint32', count, 'surface-validity'),
              terrainValidity: view('uint32', count, 'terrain-validity'),
              canopyValidity: view('uint32', count, 'canopy-validity')
            }
          })
        );
      }
    })
  ),
  ...getPointCloudLimitCases(),
  {
    exportName: 'GPUAdaptiveS2PredicateFilter',
    name: 'crossing at the maximum packed row count',
    build: context => {
      const {graph, view} = context;
      const rowCount = MAXIMUM_S2_PREDICATE_ROWS;
      graph.add(
        new GPUAdaptiveS2PredicateFilter({
          predicate: 'crossing',
          first: view('float32x3', rowCount),
          second: view('float32x3', rowCount),
          third: view('float32x3', rowCount),
          fourth: view('float32x3', rowCount),
          output: view('sint32', rowCount)
        })
      );
    }
  },
  {
    exportName: 'GPUAdaptiveS2PredicateFilter',
    name: 'crossing row count above the maximum',
    build: context => {
      const {view} = context;
      const rowCount = MAXIMUM_S2_PREDICATE_ROWS + 1;
      context.construct(GPUAdaptiveS2PredicateFilter, {
        predicate: 'crossing',
        first: view('float32x3', rowCount),
        second: view('float32x3', rowCount),
        third: view('float32x3', rowCount),
        fourth: view('float32x3', rowCount),
        output: view('sint32', rowCount)
      });
    }
  },
  ...([40, 36] as const).map(
    (bindingLimit): KernelAuditCase => ({
      exportName: 'GPUAdaptiveS2PredicateFilter',
      name:
        bindingLimit === 40
          ? 'aligned fourth binding at the device limit'
          : 'aligned fourth binding above the device limit',
      build: context => {
        const {device, graph, view, buffer} = context;
        const fourth = graph.createDataView(buffer(40), {
          format: 'float32x3',
          length: 3,
          byteOffset: 4
        });
        const contributor = new GPUAdaptiveS2PredicateFilter({
          predicate: 'crossing',
          first: view('float32x3', 3),
          second: view('float32x3', 3),
          third: view('float32x3', 3),
          fourth,
          output: view('sint32', 3)
        });
        Object.assign(device.limits, {maxStorageBufferBindingSize: bindingLimit});
        graph.add(contributor);
      }
    })
  ),
  {
    exportName: 'GPUS2CoveringMinimization',
    name: 'maximum packed input and output with all status bindings',
    build: context => {
      const {graph, view} = context;
      const inputCapacity = MAXIMUM_GPU_S2_COVERING_MINIMIZATION_INPUT_CAPACITY;
      const maximumCellCount = 65536;
      graph.add(
        new GPUS2CoveringMinimization({
          inputCapacity,
          maximumCellCount,
          minimumLevel: 0,
          mode: 'exterior',
          input: {
            cells: view('uint32x2', inputCapacity, 'input-cells'),
            counts: view('uint32x2', 1, 'input-counts'),
            status: view('uint32', 1, 'producer-status')
          },
          output: {
            cells: view('uint32x2', maximumCellCount, 'output-cells'),
            status: {
              count: view('uint32', 1, 'count'),
              requiredCount: view('uint32', 1, 'required-count'),
              overflow: view('uint32', 1, 'overflow'),
              complete: view('uint32', 1, 'complete'),
              approximation: view('uint32', 1, 'approximation'),
              inputIncomplete: view('uint32', 1, 'input-incomplete'),
              invalidCount: view('uint32', 1, 'invalid-count')
            }
          }
        })
      );
    }
  },
  ...(
    [
      ['nullable WKB', polygonFixture],
      ['native XY', nativePolygonFixture]
    ] as const
  ).map(
    ([encoding, makeFixture]): KernelAuditCase => ({
      exportName: 'GPUGeoParquetTable',
      name: `${encoding} polygon and ring offset publication`,
      build: context => {
        const {device, graph, view, construct} = context;
        const {batch, geo, expected} = makeFixture();
        const rowCount = expected.validity.length;
        const pageBatch = planGPUParquetEncodedPageBatch(batch, {requireGPU: true});
        const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
        graph.add(
          construct(GPUGeoParquetTable, {
            pageBatch,
            inputBuffer,
            geo,
            rowCount,
            output: {
              geometry: {
                kind: 'polygons',
                positions: view('float32x2', 128),
                featureOffsets: view('uint32', rowCount + 1),
                polygonOffsets: view('uint32', 128),
                ringOffsets: view('uint32', 128)
              },
              sourceFeatureRows: view('uint32', rowCount),
              validity: view('uint32', rowCount),
              status: {
                complete: view('uint32', 1),
                invalidCount: view('uint32', 1),
                layoutInvalid: view('uint32', 1),
                vertexCount: view('uint32', 1),
                polygonCount: view('uint32', 1),
                ringCount: view('uint32', 1)
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUGeoParquetTable',
    name: 'nullable WKB points with independently paged nullable INT32',
    build: context => {
      const {device, graph, view, construct} = context;
      const {batch, geo, expected} = pointFixture();
      const rowCount = expected.validity.length;
      const pageBatch = planGPUParquetEncodedPageBatch(batch, {requireGPU: true});
      const inputBuffer = createGPUParquetEncodedPageBatchInputBuffer(device, pageBatch);
      graph.add(
        construct(GPUGeoParquetTable, {
          pageBatch,
          inputBuffer,
          geo,
          rowCount,
          output: {
            geometry: {
              kind: 'points',
              positionCapacity: view('float32x2', 128),
              featureOffsets: view('uint32', rowCount + 1)
            },
            sourceFeatureRows: view('uint32', rowCount),
            validity: view('uint32', rowCount),
            attributes: {
              population: {
                values: view('sint32', rowCount),
                validity: view('uint32', rowCount),
                complete: view('uint32', 1)
              }
            },
            status: {
              complete: view('uint32', 1),
              invalidCount: view('uint32', 1),
              layoutInvalid: view('uint32', 1),
              vertexCount: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  ...(['combined', 'horizontal', 'vertical'] as const).map(
    (operation): KernelAuditCase => ({
      exportName: 'GPUDatumGridTransform',
      name: `${operation} inverse with low words, eight grids and 1024 iterations`,
      build: context => {
        const {graph, view, maximumRows} = context;
        const points = maximumRows(12);
        const samples = maximumRows(12);
        // The source documents no maximum grid count; eight is representative.
        const gridCells = Math.floor(samples / 8);
        graph.add(
          new GPUDatumGridTransform({
            positions: view('float32x3', points),
            positionsLow: view('float32x3', points),
            samples: view('float32x3', samples),
            mask: view('uint32', samples),
            grids: Array.from({length: 8}, (_, index) => ({
              width: 2,
              height: Math.floor(gridCells / 2),
              sampleOffset: index * gridCells,
              origin: [index * 10, -45] as const,
              spacing: [0.01, 0.01] as const
            })),
            operation,
            direction: 'inverse',
            sourceVerticalReference: 'source-reference',
            targetVerticalReference: 'target-reference',
            heightUnitMeters: 0.3048,
            maximumIterations: 1024,
            tolerance: 1e-7,
            output: {
              positions: view('float32x3', points),
              positionsLow: view('float32x3', points),
              status: view('uint32', points)
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUDatumGridTransform',
    name: 'combined forward without low words',
    build: context => {
      const {graph, view, maximumRows} = context;
      const points = maximumRows(12);
      const samples = maximumRows(12);
      graph.add(
        new GPUDatumGridTransform({
          positions: view('float32x3', points),
          samples: view('float32x3', samples),
          mask: view('uint32', samples),
          grids: [
            {
              width: 2,
              height: Math.floor(samples / 2),
              sampleOffset: 0,
              origin: [0, -45],
              spacing: [0.01, 0.01]
            }
          ],
          operation: 'combined',
          direction: 'forward',
          sourceVerticalReference: 'source-reference',
          targetVerticalReference: 'target-reference',
          output: {positions: view('float32x3', points), status: view('uint32', points)}
        })
      );
    }
  },
  {
    exportName: 'GPUDatumGridTransform',
    name: 'paged epoch inverse with low words and aligned chunks',
    build: context => {
      const {graph, view, maximumRows} = context;
      const rows = <Format extends 'float32x3' | 'uint32'>(name: string, format: Format) =>
        createVectorView(name, format, [view(format, 1), view(format, maximumRows(12))]);
      graph.add(
        new GPUDatumGridTransform({
          positions: rows('positions', 'float32x3'),
          positionsLow: rows('positions-low', 'float32x3'),
          samples: view('float32x3', 12),
          mask: view('uint32', 12),
          epochParameters: view('float32', 2),
          grids: [
            {
              width: 2,
              height: 2,
              origin: [0, 0],
              spacing: [1, 1],
              sampleOffset: 0,
              velocity: {sampleOffset: 4, referenceEpoch: 2010},
              resident: true
            },
            {
              width: 2,
              height: 2,
              origin: [1, 0],
              spacing: [1, 1],
              sampleOffset: 8,
              resident: true
            },
            {
              width: 2,
              height: 2,
              origin: [2, 0],
              spacing: [1, 1],
              sampleOffset: 0,
              resident: false
            }
          ],
          operation: 'combined',
          direction: 'inverse',
          sourceVerticalReference: 'source-reference',
          targetVerticalReference: 'target-reference',
          maximumIterations: 1024,
          output: {
            positions: rows('shifted-positions', 'float32x3'),
            positionsLow: rows('shifted-positions-low', 'float32x3'),
            status: rows('status', 'uint32')
          }
        })
      );
    }
  },
  {
    exportName: 'GPUA5CellAggregation',
    name: 'full-width keys and all reductions at the packed row and cell limit',
    build: ({graph, view, maximumRows}) => {
      const rows = Math.min(1_048_576, maximumRows(8));
      graph.add(
        new GPUA5CellAggregation({
          resolution: 29,
          cells: view('uint32x2', rows),
          mask: view('uint32', rows),
          values: view('float32', rows),
          cellCapacity: rows,
          output: {
            cells: view('uint32x2', rows),
            rowCount: view('uint32', rows),
            sum: view('float32', rows),
            minimum: view('float32', rows),
            maximum: view('float32', rows),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1),
              invalidCount: view('uint32', 1),
              complete: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUA5PointToCell',
    name: 'masked packed positions and all outputs at A5 resolution 29',
    build: ({graph, view, maximumRows}) => {
      const rows = Math.min(1_048_576, maximumRows(8));
      graph.add(
        new GPUA5PointToCell({
          resolution: 29,
          positions: view('float32x2', rows),
          mask: view('uint32', rows),
          output: {
            cells: view('uint32x2', rows),
            validity: view('uint32', rows),
            flags: view('uint32', rows),
            status: {
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              complete: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  ...(['geographic', 'planar'] as const).map(
    (coordinateSystem): KernelAuditCase => ({
      exportName: 'GPUPointBuffer',
      name: `${coordinateSystem} 256-vertex rings at the binding limit`,
      build: context => {
        const {graph, view, maximumRows} = context;
        // The source documents no maximum ring size; 256 vertices is representative.
        const verticesPerRing = 256;
        const points = Math.floor(maximumRows(8) / verticesPerRing);
        graph.add(
          new GPUPointBuffer({
            points: view('float32x2', points),
            parameters: view('float32', GPU_POINT_BUFFER_PARAMETER_LENGTH),
            offsets: view('float32x2', points * verticesPerRing),
            verticesPerRing,
            spatialContext:
              coordinateSystem === 'geographic'
                ? {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
                : {coordinateSpace: 'planar', metric: 'native'}
          })
        );
      }
    })
  )
];
