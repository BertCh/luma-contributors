// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPointCloudGround,
  GPUPointCloudHeight,
  GPUPointCloudPlotMetrics,
  GPUPointCloudSurfaces,
  GPU_POINT_CLOUD_COVERAGE_GROUND,
  GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT,
  createGroundSeedCoverageNode,
  getGPUPointCloudPlotMetricsParameterValues,
  getRasterMetadataFromPointCloudGrid
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  gpuPointCloudTreeCrownsRecipe,
  getGPUPointCloudTreeCrownsParameterValues
} from '@luma-contributors/analysis/gpu-terrain';
import type {Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {createSupportedGroundClassesNode} from '../terrain/point-cloud-ground-support';
import {createLidarJourneyGraph} from './lidar-journey-graph';
import {
  LIDAR_HEIGHT_THRESHOLD,
  LIDAR_PERCENTILES,
  type LidarJourneyInput
} from './lidar-journey-input';

export const LIDAR_NATIVE_METRES = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters'
} as const;

export async function computeLidarJourneyCanopy(
  device: Device,
  input: LidarJourneyInput,
  signal?: AbortSignal
) {
  const {grid, classifications, rasterPositions, returnNumber} = input;
  const pointCount = classifications.length;
  const cellCount = grid.width * grid.height;
  const {graph, upload, destination, submit, destroy} = createLidarJourneyGraph(
    device,
    'lidar-journey-canopy',
    signal
  );
  try {
    // These operators only use XY to address a cell. Every position already lies at the centre
    // of its authoritative cell, including returns whose original XY was close to a face.
    const positionView = upload('raster-positions', 'float32x3', rasterPositions);
    const sourceClasses = upload('original-classes', 'uint32', classifications);
    const temporary = <Format extends 'uint32' | 'float32'>(
      name: string,
      format: Format,
      length = cellCount
    ) => createTransientView(graph, `lidar-journey-${name}`, format, length);
    const seedTerrain = temporary('seed-terrain', 'float32');
    const seedCoverage = temporary('seed-coverage', 'uint32');
    const groundSeed = temporary('ground-seed', 'uint32');
    graph.add(
      new GPUPointCloudSurfaces({
        id: 'lidar-journey-seed-surface',
        positions: positionView,
        classifications: sourceClasses,
        grid,
        output: {
          terrain: seedTerrain,
          surface: temporary('seed-surface', 'float32'),
          canopy: temporary('seed-canopy', 'float32'),
          coverage: seedCoverage
        }
      })
    );
    graph.add(createGroundSeedCoverageNode(graph, seedCoverage, groundSeed));

    const groundMask = temporary('ground-mask', 'uint32', pointCount);
    const progressiveClasses = temporary('progressive-classes', 'uint32', pointCount);
    const groundStatus = destination('ground-status', 'uint32', pointCount);
    const supportedClasses = destination('supported-classes', 'uint32', pointCount);
    graph.add(
      new GPUPointCloudGround({
        id: 'lidar-journey-progressive-ground',
        positions: positionView,
        classifications: sourceClasses,
        grid,
        minimumSurface: seedTerrain,
        coverage: groundSeed,
        // One 3×3 window uses Zhang et al.'s first-stage 0.3 m threshold for every cell size.
        radii: [1],
        initialThreshold: 0.3,
        slope: 0,
        maximumThreshold: 0.3,
        output: {groundMask, outputClassifications: progressiveClasses, status: groundStatus.view}
      })
    );
    graph.add(
      createSupportedGroundClassesNode(
        graph,
        progressiveClasses,
        groundStatus.view,
        supportedClasses.view
      )
    );

    // A known building is excluded from the canopy population. Keep the original row order so
    // crowns, point heights, return numbers, and source identities can share one row domain.
    const canopyPositions = rasterPositions.slice();
    for (let row = 0; row < pointCount; row++) {
      if (classifications[row] === 6) canopyPositions[row * 3 + 2] = NaN;
    }
    const canopyPositionView = upload('canopy-positions', 'float32x3', canopyPositions);
    const terrain = destination('terrain', 'float32', cellCount);
    const surface = destination('surface', 'float32', cellCount);
    const canopy = destination('canopy', 'float32', cellCount);
    const coverage = destination('coverage', 'uint32', cellCount);
    graph.add(
      new GPUPointCloudSurfaces({
        id: 'lidar-journey-classified-surfaces',
        positions: canopyPositionView,
        classifications: supportedClasses.view,
        grid,
        output: {
          terrain: terrain.view,
          surface: surface.view,
          canopy: canopy.view,
          coverage: coverage.view
        }
      })
    );

    const heights = destination('heights', 'float32', pointCount);
    const heightStatus = destination('height-status', 'uint32', pointCount);
    graph.add(
      new GPUPointCloudHeight({
        id: 'lidar-journey-normalize',
        positions: positionView,
        grid,
        terrain: terrain.view,
        coverage: coverage.view,
        coverageBit: GPU_POINT_CLOUD_COVERAGE_GROUND,
        output: {heights: heights.view, status: heightStatus.view}
      })
    );

    const authoritativeCellRows = upload('authoritative-cell-rows', 'uint32', input.cellRows);
    const metricCellRowsOutput = destination('metric-cell-rows', 'uint32', pointCount);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'lidar-journey-metrics-population',
        operation: 'LidarJourneyMetricsPopulation',
        invocationCount: pointCount,
        bindings: [
          {name: 'classes', view: sourceClasses, type: 'u32', access: 'read'},
          {name: 'heightStatus', view: heightStatus.view, type: 'u32', access: 'read'},
          {name: 'cellRows', view: authoritativeCellRows, type: 'u32', access: 'read'},
          {name: 'metricRows', view: metricCellRowsOutput.view, type: 'u32', access: 'read_write'}
        ],
        body: `let admitted = classes[classesOffset + index] != 6u && heightStatus[heightStatusOffset + index] == 0u;
metricRows[metricRowsOffset + index] = select(0xffffffffu, cellRows[cellRowsOffset + index], admitted);`
      })
    );

    const rasterGrid = getRasterMetadataFromPointCloudGrid(grid);
    const metricCount = destination('metric-count', 'uint32', cellCount);
    const metricValidity = destination('metric-validity', 'uint32', cellCount);
    const canopyCover = destination('canopy-cover', 'float32', cellCount);
    const pointDensity = destination('point-density', 'float32', cellCount);
    const heightPercentile = destination(
      'height-percentile',
      'float32',
      cellCount * LIDAR_PERCENTILES.length
    );
    const returnRatio = destination(
      'return-ratio',
      'float32',
      cellCount * GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT
    );
    const metricsComplete = destination('metrics-complete', 'uint32');
    graph.add(
      new GPUPointCloudPlotMetrics({
        id: 'lidar-journey-plot-metrics',
        membership: {kind: 'cells', grid: rasterGrid, cellRows: metricCellRowsOutput.view},
        elevations: heights.view,
        returnNumber: returnNumber && upload('return-number', 'uint32', returnNumber),
        areas: upload(
          'cell-areas',
          'float32',
          new Float32Array(cellCount).fill(grid.cellSize ** 2)
        ),
        parameters: upload(
          'metrics-parameters',
          'float32',
          getGPUPointCloudPlotMetricsParameterValues({
            heightThreshold: LIDAR_HEIGHT_THRESHOLD,
            percentileProbabilities: LIDAR_PERCENTILES
          })
        ),
        output: {
          pointCount: metricCount.view,
          validity: metricValidity.view,
          canopyCover: canopyCover.view,
          pointDensity: pointDensity.view,
          heightPercentile: heightPercentile.view,
          returnRatio: returnRatio.view,
          status: {complete: metricsComplete.view}
        }
      })
    );

    const crownLabels = destination('crown-labels', 'uint32', cellCount);
    const crownValidity = destination('crown-validity', 'uint32', cellCount);
    const pointLabels = destination('point-labels', 'uint32', pointCount);
    const pointValidity = destination('point-validity', 'uint32', pointCount);
    const markerIds = destination('marker-ids', 'uint32', cellCount);
    const markerPositions = destination('marker-positions', 'float32x3', cellCount);
    const crownCellCount = destination('crown-cell-count', 'uint32', cellCount);
    const crownPointCount = destination('crown-point-count', 'uint32', cellCount);
    const crownMaximum = destination('crown-maximum', 'float32', cellCount);
    const treeCount = destination('tree-count', 'uint32');
    const requiredCount = destination('tree-required-count', 'uint32');
    const overflow = destination('tree-overflow', 'uint32');
    const code = destination('crown-code', 'uint32');
    const radiusClamped = destination('crown-radius-clamped', 'uint32');
    const converged = destination('crown-converged', 'uint32');
    const iterationLimitReached = destination('crown-iteration-limit-reached', 'uint32');
    const crownsComplete = destination('crowns-complete', 'uint32');
    graph.add(gpuPointCloudTreeCrownsRecipe, {
      id: 'lidar-journey-tree-crowns',
      positions: canopyPositionView,
      classifications: supportedClasses.view,
      groundClass: upload('ground-class', 'uint32', Uint32Array.of(2)),
      grid,
      spatialContext: LIDAR_NATIVE_METRES,
      parameters: upload(
        'crown-parameters',
        'float32',
        getGPUPointCloudTreeCrownsParameterValues({
          minimumHeight: LIDAR_HEIGHT_THRESHOLD,
          radius: grid.cellSize
        })
      ),
      maximumRadiusPixels: 2,
      output: {
        crowns: {labels: crownLabels.view, validity: crownValidity.view},
        points: {labels: pointLabels.view, validity: pointValidity.view},
        trees: {
          ids: markerIds.view,
          positions: markerPositions.view,
          cellCount: crownCellCount.view,
          pointCount: crownPointCount.view,
          maximum: crownMaximum.view,
          status: {
            count: treeCount.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view
          }
        },
        status: {
          code: code.view,
          radiusClamped: radiusClamped.view,
          converged: converged.view,
          iterationLimitReached: iterationLimitReached.view,
          complete: crownsComplete.view
        }
      }
    });

    await submit();
    const [count] = await treeCount.read();
    signal?.throwIfAborted();
    const floats = await Promise.all([
      terrain.read(),
      surface.read(),
      canopy.read(),
      heights.read(),
      canopyCover.read(),
      pointDensity.read(),
      heightPercentile.read(),
      returnRatio.read(),
      markerPositions.read(count),
      crownMaximum.read(count)
    ]);
    const [
      terrainValues,
      surfaceValues,
      canopyValues,
      heightValues,
      coverValues,
      densityValues,
      percentileValues,
      returnValues,
      treePositions,
      maximum
    ] = floats;
    const [
      coverageValues,
      groundStatusValues,
      heightStatusValues,
      supportedClassValues,
      metricCellRows,
      pointCountValues,
      metricValidityValues,
      crownLabelValues,
      crownValidityValues,
      pointLabelValues,
      pointValidityValues,
      treeIds,
      treeCellCounts,
      treePointCounts
    ] = await Promise.all([
      coverage.read(),
      groundStatus.read(),
      heightStatus.read(),
      supportedClasses.read(),
      metricCellRowsOutput.read(),
      metricCount.read(),
      metricValidity.read(),
      crownLabels.read(),
      crownValidity.read(),
      pointLabels.read(),
      pointValidity.read(),
      markerIds.read(count),
      crownCellCount.read(count),
      crownPointCount.read(count)
    ]);
    const [
      [metricsAreComplete],
      [crownsAreComplete],
      [treeRequiredCount],
      [treeOverflow],
      [crownCode],
      [crownRadiusClamped],
      [crownConverged],
      [crownIterationLimitReached]
    ] = await Promise.all([
      metricsComplete.read(),
      crownsComplete.read(),
      requiredCount.read(),
      overflow.read(),
      code.read(),
      radiusClamped.read(),
      converged.read(),
      iterationLimitReached.read()
    ]);
    signal?.throwIfAborted();
    return {
      raster: {
        terrain: terrainValues,
        surface: surfaceValues,
        canopy: canopyValues,
        coverage: coverageValues
      },
      points: {
        classifications: supportedClassValues,
        groundStatus: groundStatusValues,
        heights: heightValues,
        heightStatus: heightStatusValues,
        metricCellRows,
        crownLabels: pointLabelValues,
        crownValidity: pointValidityValues
      },
      metrics: {
        pointCount: pointCountValues,
        validity: metricValidityValues,
        canopyCover: coverValues,
        pointDensity: densityValues,
        heightPercentile: percentileValues,
        returnRatio: returnValues,
        status: {complete: metricsAreComplete}
      },
      crowns: {
        labels: crownLabelValues,
        validity: crownValidityValues,
        trees: {
          ids: treeIds,
          positions: treePositions,
          cellCount: treeCellCounts,
          pointCount: treePointCounts,
          maximum,
          status: {count, requiredCount: treeRequiredCount, overflow: treeOverflow}
        },
        status: {
          complete: crownsAreComplete,
          code: crownCode,
          radiusClamped: crownRadiusClamped,
          converged: crownConverged,
          iterationLimitReached: crownIterationLimitReached
        }
      }
    };
  } finally {
    destroy();
  }
}
