// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUCommandOperation, GPUGraph, GPUGraphCompiler, gpuGraph} from '@luma.gl/graph/gpu-core';
import {recordWGSLKernelNodes} from '@luma-contributors/analysis/analysis-core';
import {
  getRasterMetadataFromPointCloudGrid,
  type PointCloudSurfacesOperationProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import type {
  GPUComputationCaptureGeometry,
  GPUComputationKeySpace
} from '@luma-contributors/analysis/computation-record';
import type {LensScenarioRunOptions} from '../../types';
import {runSeamLens, type SeamLensGraph, type SeamLensSession} from '../seam-lens-session';
import {
  POINT_CLOUD_COMPUTATION_PACK_ID,
  POINT_CLOUD_SURFACES_DATASET,
  POINT_CLOUD_SURFACES_ELEMENT,
  POINT_CLOUD_SURFACES_FORMULA,
  POINT_CLOUD_SURFACES_SCENARIO_ID
} from './pack';
import {runExample} from './point-cloud-surfaces-operation.example';

export const SURFACE_OPERATION_PROPS = {
  positions: 'cloudPositions',
  classifications: 'cloudClassifications',
  grid: {width: 3, height: 2, origin: [10, 20], cellSize: 2, rowDirection: 'south'},
  groundClass: 2,
  output: {
    terrain: 'terrain',
    surface: 'surface',
    canopy: 'canopy',
    coverage: 'coverage',
    validity: {terrain: 'terrainValidity', surface: 'surfaceValidity', canopy: 'canopyValidity'}
  }
} as const satisfies PointCloudSurfacesOperationProps;

const {grid: GRID, output: OUTPUT} = SURFACE_OPERATION_PROPS;
const CELL_COUNT = GRID.width * GRID.height;
const POINT_COUNT = 8;
const CELLS = {
  id: 'cells',
  label: 'Raster cells, north row first',
  size: CELL_COUNT,
  indexSpace: '2d',
  shape: [GRID.width, GRID.height]
} as const satisfies GPUComputationKeySpace;
const POINTS = {
  id: 'points',
  label: 'Source point row',
  size: POINT_COUNT,
  indexSpace: '1d'
} as const satisfies GPUComputationKeySpace;
const RASTER_METADATA = getRasterMetadataFromPointCloudGrid(GRID);

function getRasterGeometry(validityCapture: string): GPUComputationCaptureGeometry {
  return {
    kind: 'raster',
    shape: CELLS.shape,
    affine: RASTER_METADATA.affine,
    pixelInterpretation: RASTER_METADATA.pixelInterpretation,
    coordinateModel: 'projected',
    unit: 'm',
    valueUnit: 'm',
    validityCapture,
    frameId: POINT_CLOUD_SURFACES_DATASET.id
  };
}

export async function buildPointCloudSurfaceGraph(
  session: SeamLensSession,
  {observe = true}: {observe?: boolean} = {}
): Promise<SeamLensGraph> {
  const program = new GPUGraph({id: POINT_CLOUD_SURFACES_SCENARIO_ID});
  const positions = session.input(
    SURFACE_OPERATION_PROPS.positions,
    'float32x3',
    Float32Array.of(
      10.5,
      22.5,
      8,
      12.5,
      22.5,
      -3,
      11.5,
      23.5,
      4,
      10.5,
      23.5,
      -2,
      10.5,
      20.5,
      5,
      12,
      21,
      0,
      13.5,
      21.5,
      7,
      16,
      23,
      99
    ),
    {
      keySpace: POINTS.id,
      geometry: {kind: 'points', coordinateModel: 'projected', unit: 'm'},
      meaning: 'Local XYZ in metres. The last point lies on the excluded east face.'
    }
  );
  const classifications = session.input(
    SURFACE_OPERATION_PROPS.classifications,
    'uint32',
    Uint32Array.of(5, 5, 2, 2, 2, 2, 5, 2),
    {keySpace: POINTS.id, meaning: 'Class 2 marks ground. Class 5 marks vegetation.'}
  );
  const outputs = {
    [OUTPUT.terrain]: session.output(OUTPUT.terrain, 'float32', CELL_COUNT, {
      keySpace: CELLS.id,
      geometry: getRasterGeometry(OUTPUT.validity.terrain),
      meaning: 'Lowest ground elevation in metres. Read with terrainValidity.'
    }),
    [OUTPUT.surface]: session.output(OUTPUT.surface, 'float32', CELL_COUNT, {
      keySpace: CELLS.id,
      geometry: getRasterGeometry(OUTPUT.validity.surface),
      meaning: 'Highest point elevation in metres. Read with surfaceValidity.'
    }),
    [OUTPUT.canopy]: session.output(OUTPUT.canopy, 'float32', CELL_COUNT, {
      keySpace: CELLS.id,
      geometry: getRasterGeometry(OUTPUT.validity.canopy),
      meaning: 'Surface minus terrain in metres. Read with canopyValidity.'
    }),
    [OUTPUT.coverage]: session.output(OUTPUT.coverage, 'uint32', CELL_COUNT, {
      keySpace: CELLS.id,
      meaning: 'Mask 1 marks a finite point, mask 2 marks ground and mask 4 marks canopy overflow.'
    }),
    [OUTPUT.validity.terrain]: session.output(OUTPUT.validity.terrain, 'uint32', CELL_COUNT, {
      keySpace: CELLS.id,
      meaning: 'One where terrain exists.'
    }),
    [OUTPUT.validity.surface]: session.output(OUTPUT.validity.surface, 'uint32', CELL_COUNT, {
      keySpace: CELLS.id,
      meaning: 'One where surface exists.'
    }),
    [OUTPUT.validity.canopy]: session.output(OUTPUT.validity.canopy, 'uint32', CELL_COUNT, {
      keySpace: CELLS.id,
      meaning: 'One where canopy height exists and fits float32.'
    })
  };
  const inputs = {
    [SURFACE_OPERATION_PROPS.positions]: positions,
    [SURFACE_OPERATION_PROPS.classifications]: classifications
  };
  for (const [name, {format, vector}] of Object.entries(inputs)) {
    program.addInput(name, gpuGraph.vector(format, {length: vector.length}));
  }
  for (const [name, {format, vector}] of Object.entries(outputs)) {
    program.vector(name, format, {length: vector.length, external: true});
  }
  if (observe) {
    // The compiler owns the command graph. Enable recording before it declares the surface nodes.
    program.add(
      new GPUCommandOperation<undefined>({
        id: 'record-surface-kernels',
        ports: {},
        contract: {values: []},
        createNodes: ({graph}) => {
          recordWGSLKernelNodes(graph);
          return [];
        }
      })
    );
  }
  const operation = await runExample(program, SURFACE_OPERATION_PROPS);
  session.own(operation);
  const bindings = Object.fromEntries(
    Object.entries({...inputs, ...outputs}).map(([name, {vector}]) => [name, vector])
  );
  const {graph, vectors, lowering} = new GPUGraphCompiler<undefined>(session.device).compile(
    program,
    {vectors: bindings}
  );
  const views = Object.fromEntries([...vectors].map(([name, vector]) => [name, vector.data[0]]));
  return {
    graph,
    views,
    formulaNodeId: operation.id,
    operator: {
      element: POINT_CLOUD_SURFACES_ELEMENT,
      kernelOperation: 'GPUPointCloud',
      nodeIds: new Set(
        lowering.nodes
          .filter(node => node.operationPath[0] === operation.id)
          .map(node => node.nodeId)
      )
    }
  };
}

export function run(device: Device, options?: LensScenarioRunOptions) {
  return runSeamLens(
    device,
    {
      id: POINT_CLOUD_SURFACES_SCENARIO_ID,
      domain: POINT_CLOUD_COMPUTATION_PACK_ID,
      datasetVersion: `${POINT_CLOUD_SURFACES_DATASET.id}:1`,
      formula: POINT_CLOUD_SURFACES_FORMULA,
      keySpaces: [CELLS, POINTS],
      datum: CELLS,
      choices: [
        {stage: 'support', name: 'cellSize', value: GRID.cellSize, unit: 'm', sweepable: false},
        {stage: 'support', name: 'rowDirection', value: GRID.rowDirection, sweepable: false},
        {
          stage: 'operator',
          name: 'groundClass',
          value: SURFACE_OPERATION_PROPS.groundClass,
          sweepable: false
        }
      ]
    },
    buildPointCloudSurfaceGraph,
    options
  );
}
