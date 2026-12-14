// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSpatialPredicateJoin,
  type GPUSpatialJoinGeometry
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  GPURasterMaskPolygons,
  getGPURasterMaskPolygonsParameterValues,
  makeGPURasterBand
} from '@luma-contributors/analysis/raster-analysis';
import type {Buffer} from '@luma.gl/core/api';
import {GPURasterThreshold} from '@luma.gl/graph/gpu-raster';
import type {SpatialAnalysisResources} from '../../engine/resources';
import {
  FLOOD_CELL_COUNT,
  FLOOD_FIXTURE,
  FLOOD_GRID,
  FLOOD_JOURNEY_ID,
  getBuildingRing
} from './flood-journey-data';
import {createFloodJourneyGraph, type FloodJourneyGraph} from './flood-journey-graph';

export type FloodMaskSource =
  | {kind: 'runoff'; statistics: Buffer; validity: Buffer}
  | {kind: 'hand'; wetExtent: Buffer; validity: Buffer; cellValidity: Uint32Array};

type ExposurePair = {sourceRow: number; polygonRow: number};

/** Every cell of this fixed fixture must be assessed before absent wet pairs can mean dry. */
export function validateFloodHandCoverage(validity: Uint32Array) {
  validateRequirement(
    FLOOD_JOURNEY_ID,
    validity.length === FLOOD_CELL_COUNT && validity.every(word => word === 1),
    'HAND validity must certify all cells of the assessed grid before exposure joins'
  );
}

/** Both readers can enqueue more copies after their first await, including on a peer failure. */
export async function readFloodExposurePairs(
  readBuildings: () => Promise<ExposurePair[]>,
  readRoads: () => Promise<ExposurePair[]>
) {
  const [buildings, roads] = await Promise.allSettled([readBuildings(), readRoads()]);
  if (buildings.status === 'rejected') throw buildings.reason;
  if (roads.status === 'rejected') throw roads.reason;
  return {buildingPairs: buildings.value, roadPairs: roads.value};
}

function addExposureJoin(
  stage: FloodJourneyGraph,
  name: string,
  left: GPUSpatialJoinGeometry,
  right: GPUSpatialJoinGeometry,
  capacity: number
) {
  const count = stage.output(`${name}-count`, 'uint32');
  const requiredCount = stage.output(`${name}-required-count`, 'uint32');
  const overflow = stage.output(`${name}-overflow`, 'uint32');
  const candidateOverflow = stage.output(`${name}-candidate-overflow`, 'uint32');
  const uncertainCount = stage.output(`${name}-uncertain-count`, 'uint32');
  const leftRows = stage.output(`${name}-left-rows`, 'uint32', capacity);
  const rightRows = stage.output(`${name}-right-rows`, 'uint32', capacity);
  stage.graph.add(
    new GPUSpatialPredicateJoin({
      id: `flood-${name}-join`,
      left,
      right,
      predicate: 'intersects',
      engine: 'fast',
      spatialContext: {coordinateSpace: 'planar', metric: 'native'},
      candidateCapacity: capacity,
      output: {
        pairs: {
          leftRows: leftRows.view,
          rightRows: rightRows.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            candidateOverflow: candidateOverflow.view
          }
        },
        status: {uncertainCount: uncertainCount.view}
      }
    })
  );
  return async () => {
    const [retained, required, dropped, lostCandidates, uncertain] = await Promise.all([
      count.read(),
      requiredCount.read(),
      overflow.read(),
      candidateOverflow.read(),
      uncertainCount.read()
    ]);
    validateRequirement(
      FLOOD_JOURNEY_ID,
      retained[0] === required[0] &&
        dropped[0] === 0 &&
        lostCandidates[0] === 0 &&
        uncertain[0] === 0,
      `${name} join must retain all certified pairs within capacity ${capacity}`
    );
    const [sources, polygons] = await Promise.all([
      leftRows.read(retained[0]),
      rightRows.read(retained[0])
    ]);
    return Array.from(sources, (sourceRow, row) => ({sourceRow, polygonRow: polygons[row]}));
  };
}

export async function runFloodExposure(
  resources: SpatialAnalysisResources,
  source: FloodMaskSource,
  signal?: AbortSignal
) {
  if (source.kind === 'hand') validateFloodHandCoverage(source.cellValidity);
  const stage = createFloodJourneyGraph(resources, `${source.kind}-polygons`, signal);
  const mask =
    source.kind === 'hand'
      ? source.wetExtent
      : stage.createBuffer('wet-mask', FLOOD_CELL_COUNT * 4);
  const maskView = stage.borrow(mask, 'uint32', FLOOD_CELL_COUNT);
  if (source.kind === 'runoff') {
    // Maximum depth is plane zero of the record. The host certified each sample as it arrived.
    new GPURasterThreshold({
      id: 'flood-record-wet-mask',
      width: FLOOD_GRID.width,
      height: FLOOD_GRID.height,
      input: makeGPURasterBand(
        stage.borrow(source.statistics, 'float32', FLOOD_CELL_COUNT),
        FLOOD_GRID,
        {
          validity: stage.borrow(source.validity, 'uint32', FLOOD_CELL_COUNT)
        }
      ),
      output: maskView,
      operation: 'above',
      threshold: FLOOD_FIXTURE.wetDepthThreshold,
      inclusive: false
    }).addToGraph(stage.graph);
  }
  // There are at most four exposed sides per cell and one closing vertex per ring.
  const positions = stage.createBuffer('positions', FLOOD_CELL_COUNT * 5 * 8);
  const ringOffsets = stage.output('ring-offsets', 'uint32', FLOOD_CELL_COUNT + 1);
  const polygonOffsets = stage.output('polygon-offsets', 'uint32', FLOOD_CELL_COUNT + 1);
  const area = stage.output('area', 'float32', FLOOD_CELL_COUNT);
  const status = {
    count: stage.output('count', 'uint32'),
    requiredCount: stage.output('required-count', 'uint32'),
    ringCount: stage.output('ring-count', 'uint32'),
    requiredRingCount: stage.output('required-ring-count', 'uint32'),
    vertexCount: stage.output('vertex-count', 'uint32'),
    requiredVertexCount: stage.output('required-vertex-count', 'uint32'),
    overflow: stage.output('overflow', 'uint32'),
    complete: stage.output('complete', 'uint32')
  };
  stage.graph.add(
    new GPURasterMaskPolygons({
      grid: FLOOD_GRID,
      input: makeGPURasterBand(
        maskView,
        FLOOD_GRID,
        source.kind === 'hand'
          ? {validity: stage.borrow(source.validity, 'uint32', FLOOD_CELL_COUNT)}
          : {}
      ),
      connectivity: 4,
      parameters: stage.input(
        'settings',
        getGPURasterMaskPolygonsParameterValues(
          {
            noDataValue: 0
          },
          FLOOD_GRID
        ),
        'float32'
      ),
      output: {
        positions: stage.borrow(positions, 'float32x2'),
        ringOffsets: ringOffsets.view,
        polygonOffsets: polygonOffsets.view,
        polygonArea: area.view,
        polygonClassValue: stage.output('classes', 'uint32', FLOOD_CELL_COUNT).view,
        sourceFeatureRows: stage.output('source-cells', 'uint32', FLOOD_CELL_COUNT).view,
        status: {
          count: status.count.view,
          requiredCount: status.requiredCount.view,
          ringCount: status.ringCount.view,
          requiredRingCount: status.requiredRingCount.view,
          vertexCount: status.vertexCount.view,
          requiredVertexCount: status.requiredVertexCount.view,
          overflow: status.overflow.view,
          complete: status.complete.view
        }
      }
    })
  );
  const submitPolygons = await stage.compile();
  submitPolygons();
  const [polygons, rings, vertices, overflow, complete, wetExtent] = await Promise.all([
    status.count.read(),
    status.ringCount.read(),
    status.vertexCount.read(),
    status.overflow.read(),
    status.complete.read(),
    readPackedBuffer(mask, 0, 'uint32', FLOOD_CELL_COUNT)
  ]);
  signal?.throwIfAborted();
  validateRequirement(
    FLOOD_JOURNEY_ID,
    complete[0] === 1 && overflow[0] === 0,
    'polygons must be complete within the fixed grid capacities'
  );
  const [count, ringCount, vertexCount] = [polygons[0], rings[0], vertices[0]];
  const geometry = {
    positions: await readPackedBuffer(positions, 0, 'float32', vertexCount * 2),
    ringOffsets: await ringOffsets.read(ringCount + 1),
    polygonOffsets: await polygonOffsets.read(count + 1),
    area: await area.read(count),
    status: {complete: complete[0], overflow: overflow[0], count, ringCount, vertexCount}
  };
  if (count === 0) return {wetExtent, geometry, buildingPairs: [], roadPairs: []};

  // Use the host-read live counts to describe the resident polygon prefix. The coordinates
  // and offsets go straight from the polygonizer's buffers to both GPU joins.
  const join = createFloodJourneyGraph(resources, `${source.kind}-joins`, signal);
  const featureOffsets = (length: number) =>
    Uint32Array.from({length: length + 1}, (_, row) => row);
  const wetPolygons: GPUSpatialJoinGeometry = {
    kind: 'polygons',
    positions: join.borrow(positions, 'float32x2', vertexCount),
    ringOffsets: join.borrow(ringOffsets.buffer, 'uint32', ringCount + 1),
    polygonOffsets: join.borrow(polygonOffsets.buffer, 'uint32', count + 1),
    featureOffsets: join.input('wet-feature-offsets', featureOffsets(count), 'uint32')
  };
  const buildingCount = FLOOD_FIXTURE.buildings.length;
  const roadCount = FLOOD_FIXTURE.roads.length;
  const buildings: GPUSpatialJoinGeometry = {
    kind: 'polygons',
    positions: join.input(
      'building-positions',
      Float32Array.from(
        FLOOD_FIXTURE.buildings.flatMap(({bounds}) => getBuildingRing(bounds).flat())
      ),
      'float32x2'
    ),
    ringOffsets: join.input(
      'building-ring-offsets',
      Uint32Array.from({length: buildingCount + 1}, (_, row) => 4 * row),
      'uint32'
    ),
    polygonOffsets: join.input('building-polygon-offsets', featureOffsets(buildingCount), 'uint32'),
    featureOffsets: join.input('building-feature-offsets', featureOffsets(buildingCount), 'uint32')
  };
  const roads: GPUSpatialJoinGeometry = {
    kind: 'lines',
    positions: join.input(
      'road-positions',
      Float32Array.from(
        FLOOD_FIXTURE.roads.flatMap(({from, to}) => [
          ...FLOOD_FIXTURE.nodes[from],
          ...FLOOD_FIXTURE.nodes[to]
        ])
      ),
      'float32x2'
    ),
    lineOffsets: join.input(
      'road-line-offsets',
      Uint32Array.from({length: roadCount + 1}, (_, row) => 2 * row),
      'uint32'
    )
  };
  const readBuildings = addExposureJoin(
    join,
    'building',
    buildings,
    wetPolygons,
    buildingCount * count
  );
  const readRoads = addExposureJoin(join, 'road', roads, wetPolygons, roadCount * count);
  const submitJoins = await join.compile();
  submitJoins();
  const pairs = await readFloodExposurePairs(readBuildings, readRoads);
  signal?.throwIfAborted();
  return {wetExtent, geometry, ...pairs};
}
