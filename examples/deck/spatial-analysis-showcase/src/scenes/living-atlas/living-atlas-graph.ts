// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  GPUEdgeBundling,
  GPU_EDGE_BUNDLING_PARAMETER_LENGTH,
  getGPUEdgeBundlingParameterValues
} from '@luma-contributors/analysis/gpu-network';
import {
  GPUMapGeneralization,
  GPUTemporalLabelPlacement,
  GPU_MAP_GENERALIZATION_PARAMETER_LENGTH,
  GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH,
  getGPUMapGeneralizationParameterValues,
  getGPUTemporalLabelPlacementParameterValues,
  type GPUMapGeneralizationStatus,
  type GPUTemporalLabelPlacementStatus
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {Buffer, type CommandEncoder} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createGraphBufferImporter} from '../../engine/graph-buffers';
import type {SpatialAnalysisResources} from '../../engine/resources';
import {
  createLivingAtlasObstacleBoxes,
  isSameLivingAtlasFrame,
  LIVING_ATLAS_BUILDINGS,
  LIVING_ATLAS_FLOW_NODES,
  LIVING_ATLAS_LABEL_GAP,
  LIVING_ATLAS_LABEL_HEIGHT,
  LIVING_ATLAS_LABEL_WIDTH,
  LIVING_ATLAS_LABELS,
  LIVING_ATLAS_OVERVIEW_COUNT,
  LIVING_ATLAS_ROUTES,
  type LivingAtlasFrame
} from './living-atlas-data';

const LABEL_COUNT = LIVING_ATLAS_LABELS.length;
const HISTORY_BYTE_LENGTH = LABEL_COUNT * 4 * Uint32Array.BYTES_PER_ELEMENT;
const BUILDING_COUNT = LIVING_ATLAS_BUILDINGS.length;
const ROUTE_COUNT = LIVING_ATLAS_ROUTES.length;

const LABEL_STATUS_FIELDS = [
  'count',
  'unresolvedCount',
  'invalidCount',
  'candidateOverflow',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'complete',
  'validity',
  'appearanceCount',
  'disappearanceCount'
] as const satisfies readonly (keyof GPUTemporalLabelPlacementStatus)[];

const BUILDING_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'unresolvedCount',
  'approximation',
  'complete'
] as const satisfies readonly (keyof GPUMapGeneralizationStatus)[];

export const LIVING_ATLAS_POINTS_PER_EDGE = 8;
export const LIVING_ATLAS_BUNDLING_ITERATIONS = 1;
export const LIVING_ATLAS_DENSITY_RESOLUTION = 32;
export const LIVING_ATLAS_BUNDLING_SETTINGS = {activeIterations: 1, kernelRadius: 0.16} as const;

const LABEL_PARAMETERS = getGPUTemporalLabelPlacementParameterValues({
  cellSize: 256,
  gap: LIVING_ATLAS_LABEL_GAP,
  opacityIncrease: 1,
  opacityDecrease: 1
});

const BUILDING_PARAMETERS = {
  [LIVING_ATLAS_OVERVIEW_COUNT]: getGPUMapGeneralizationParameterValues({
    targetScale: 1,
    targetFeatureCount: LIVING_ATLAS_OVERVIEW_COUNT
  }),
  [BUILDING_COUNT]: getGPUMapGeneralizationParameterValues({
    targetScale: 1,
    targetFeatureCount: BUILDING_COUNT
  })
};

function mapStatus<Field extends string, Value>(
  fields: readonly Field[],
  create: (field: Field) => Value
): Record<Field, Value> {
  return Object.fromEntries(fields.map(field => [field, create(field)])) as Record<Field, Value>;
}

/** The owner must zero the imported storage before the first frame and retain it across frames. */
function validateLivingAtlasHistory(history: Buffer): void {
  validateRequirement(
    'living-atlas',
    history.byteLength === HISTORY_BYTE_LENGTH,
    `history byteLength must be ${HISTORY_BYTE_LENGTH} bytes (four uint32 words per label)`
  );
  validateRequirement(
    'living-atlas',
    (history.usage & Buffer.STORAGE) !== 0,
    'history usage must include Buffer.STORAGE'
  );
}

/** Declare the same three independent stages together or on separate command graphs. */
export function createLivingAtlasStages(resources: SpatialAnalysisResources, history: Buffer) {
  validateLivingAtlasHistory(history);
  const anchors = resources.createBuffer('label-anchors', LABEL_COUNT * 8);
  const mask = resources.createBuffer('label-mask', LABEL_COUNT * 4);
  const obstacles = resources.createBuffer('label-obstacles', createLivingAtlasObstacleBoxes());
  const sizes = resources.createBuffer(
    'label-sizes',
    Float32Array.from(
      LIVING_ATLAS_LABELS.flatMap(() => [LIVING_ATLAS_LABEL_WIDTH, LIVING_ATLAS_LABEL_HEIGHT])
    )
  );
  const priorities = resources.createBuffer(
    'label-priorities',
    Uint32Array.from(LIVING_ATLAS_LABELS, label => label.priority)
  );
  const labelParameters = resources.createParameterBuffer(
    'label-parameters',
    'float32',
    GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH,
    LABEL_PARAMETERS
  );
  const labels = {
    chosenPositions: resources.createBuffer('label-positions', LABEL_COUNT * 4),
    boxes: resources.createBuffer('label-boxes', LABEL_COUNT * 16),
    opacity: resources.createBuffer('label-opacity', LABEL_COUNT * 4),
    validity: resources.createBuffer('label-validity', LABEL_COUNT * 4),
    status: mapStatus(LABEL_STATUS_FIELDS, field => resources.createBuffer(`labels-${field}`, 4))
  };

  const ringOffsets = new Uint32Array(BUILDING_COUNT + 1);
  const buildingPositions = Float32Array.from(
    LIVING_ATLAS_BUILDINGS.flatMap(({ring}, row) => {
      ringOffsets[row + 1] = ringOffsets[row] + ring.length;
      return ring.flat();
    })
  );
  const rings = resources.createBuffer('building-rings', buildingPositions);
  const offsets = resources.createBuffer('building-ring-offsets', ringOffsets);
  const buildingParameters = resources.createParameterBuffer(
    'building-parameters',
    'float32',
    GPU_MAP_GENERALIZATION_PARAMETER_LENGTH,
    BUILDING_PARAMETERS[LIVING_ATLAS_OVERVIEW_COUNT]
  );
  const buildings = {
    positions: resources.createBuffer('building-positions', buildingPositions.byteLength),
    geometryOffsets: resources.createBuffer('building-geometry-offsets', (BUILDING_COUNT + 1) * 4),
    geometryTypes: resources.createBuffer('building-geometry-types', BUILDING_COUNT * 4),
    sourceFeatureRows: resources.createBuffer('building-source-rows', BUILDING_COUNT * 4),
    representativeRows: resources.createBuffer('building-representative-rows', BUILDING_COUNT * 4),
    status: mapStatus(BUILDING_STATUS_FIELDS, field =>
      resources.createBuffer(`buildings-${field}`, 4)
    )
  };

  const nodes = resources.createBuffer(
    'flow-nodes',
    Float32Array.from(LIVING_ATLAS_FLOW_NODES.flat())
  );
  const sources = resources.createBuffer(
    'flow-sources',
    Uint32Array.from(LIVING_ATLAS_ROUTES, route => route.source)
  );
  const destinations = resources.createBuffer(
    'flow-destinations',
    Uint32Array.from(LIVING_ATLAS_ROUTES, route => route.destination)
  );
  const flowParameters = resources.createParameterBuffer(
    'flow-parameters',
    'uint32',
    GPU_EDGE_BUNDLING_PARAMETER_LENGTH,
    getGPUEdgeBundlingParameterValues(LIVING_ATLAS_BUNDLING_SETTINGS, 'uint32')
  );
  const flows = {
    paths: resources.createBuffer('flow-paths', ROUTE_COUNT * LIVING_ATLAS_POINTS_PER_EDGE * 8),
    lineOffsets: resources.createBuffer('flow-line-offsets', (ROUTE_COUNT + 1) * 4)
  };

  const spatialContext = {coordinateSpace: 'planar', metric: 'native', units: 'native'} as const;
  return {
    outputs: {labels, buildings, flows},
    writeFrame(frame: LivingAtlasFrame) {
      anchors.write(frame.anchors);
      mask.write(frame.mask);
      obstacles.write(frame.obstacleBoxes);
      buildingParameters.write(BUILDING_PARAMETERS[frame.targetFeatureCount]);
    },
    addLabels(graph: GPUCommandGraph<void>) {
      const view = createGraphBufferImporter(graph);
      graph.add(
        new GPUTemporalLabelPlacement({
          anchors: view(anchors, 'float32x2'),
          mask: view(mask, 'uint32'),
          obstacleBoxes: view(obstacles, 'float32x4'),
          labelSizes: view(sizes, 'float32x2'),
          priorityTiers: view(priorities, 'uint32'),
          parameters: labelParameters.importToGraph(graph),
          state: view(history, 'uint32x4'),
          spatialContext,
          candidatePositions: ['right', 'left'],
          gridSize: 64,
          maximumCellOccupancy: 16,
          maximumIterations: 4,
          output: {
            chosenPositions: view(labels.chosenPositions, 'uint32'),
            boxes: view(labels.boxes, 'float32x4'),
            opacity: view(labels.opacity, 'float32'),
            validity: view(labels.validity, 'uint32'),
            status: mapStatus(LABEL_STATUS_FIELDS, field => view(labels.status[field], 'uint32'))
          }
        })
      );
    },
    addBuildings(graph: GPUCommandGraph<void>) {
      const view = createGraphBufferImporter(graph);
      graph.add(
        new GPUMapGeneralization({
          mode: 'typification',
          spatialContext,
          positions: view(rings, 'float32x2'),
          ringOffsets: view(offsets, 'uint32'),
          parameters: buildingParameters.importToGraph(graph),
          output: {
            positions: view(buildings.positions, 'float32x2'),
            geometryOffsets: view(buildings.geometryOffsets, 'uint32'),
            geometryTypes: view(buildings.geometryTypes, 'uint32'),
            sourceFeatureRows: view(buildings.sourceFeatureRows, 'uint32'),
            representativeRows: view(buildings.representativeRows, 'uint32'),
            status: mapStatus(BUILDING_STATUS_FIELDS, field =>
              view(buildings.status[field], 'uint32')
            )
          }
        })
      );
    },
    addFlows(graph: GPUCommandGraph<void>) {
      const view = createGraphBufferImporter(graph);
      graph.add(
        new GPUEdgeBundling({
          spatialContext,
          nodePositions: view(nodes, 'float32x2'),
          sourceNodes: view(sources, 'uint32'),
          targetNodes: view(destinations, 'uint32'),
          parameters: flowParameters.importToGraph(graph),
          pointsPerEdge: LIVING_ATLAS_POINTS_PER_EDGE,
          maximumIterations: LIVING_ATLAS_BUNDLING_ITERATIONS,
          densityResolution: LIVING_ATLAS_DENSITY_RESOLUTION,
          output: {
            paths: view(flows.paths, 'float32x2'),
            lineOffsets: view(flows.lineOffsets, 'uint32')
          }
        })
      );
    }
  };
}

export type LivingAtlasOutputs = ReturnType<typeof createLivingAtlasStages>['outputs'];

/** Encode into the caller's frame. An unchanged effective input leaves all outputs and state intact. */
export async function createLivingAtlasGraph(
  resources: SpatialAnalysisResources,
  history: Buffer,
  id = 'living-atlas'
) {
  const stages = createLivingAtlasStages(resources, history);
  const graph = new GPUCommandGraph<void>(resources.device, {id});
  stages.addLabels(graph);
  stages.addBuildings(graph);
  stages.addFlows(graph);
  const compiled = resources.track(await graph.compileAsync());
  let previous: LivingAtlasFrame | undefined;
  return {
    compiled,
    outputs: stages.outputs,
    writeFrame: stages.writeFrame,
    encode(commandEncoder: CommandEncoder, frame: LivingAtlasFrame): boolean {
      if (isSameLivingAtlasFrame(previous, frame)) return false;
      stages.writeFrame(frame);
      compiled.encode(commandEncoder, {parameters: undefined});
      previous = {
        anchors: frame.anchors.slice(),
        mask: frame.mask.slice(),
        obstacleBoxes: frame.obstacleBoxes.slice(),
        targetFeatureCount: frame.targetFeatureCount
      };
      return true;
    }
  };
}
