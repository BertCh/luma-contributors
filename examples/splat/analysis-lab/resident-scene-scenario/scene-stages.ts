// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  getGPUVirtualDepthCameraParameterValues,
  GPUTerrainSurfaceRunoff,
  GPUVirtualDepthCamera
} from '@luma-contributors/analysis/gpu-terrain';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatFrameParameterValues,
  getGPUSplatToDSMParameterValues,
  getSplatNadirCamera,
  getSplatTileLayout,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPUSplatFrame,
  GPUSplatToDSM
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {LabBuffers} from '../src/lab-buffers';
import {
  CELL_COUNT,
  INITIAL_DEPTH,
  makeSceneSplats,
  SCENE_GRID,
  SCENE_SCENARIO_ID,
  SPLAT_COUNT,
  TERRAIN_GRID,
  TILE_SIZE,
  TIME_STEP
} from './scene-parameters';

export function addSceneFrame(buffers: LabBuffers, pairCapacity: number) {
  const {width, height} = SCENE_GRID;
  const {tileCount} = getSplatTileLayout(width, height, TILE_SIZE);
  const {positions, scales, rotations, opacities} = makeSceneSplats();
  const camera = getSplatNadirCamera(SCENE_GRID, {topElevation: 8, bottomElevation: 0});
  const cameraWords = getGPUSplatCameraParameterValues(camera);
  const frameWords = getGPUSplatFrameParameterValues({lowPassVariance: 0, supportSigma: 3});
  const output = {
    records: buffers.view('float32', SPLAT_COUNT * GPU_SPLAT_FRAME_RECORD_STRIDE),
    tileOffsets: buffers.view('uint32', tileCount + 1),
    sceneRows: buffers.view('uint32', pairCapacity),
    status: buffers.status(
      'count',
      'requiredCount',
      'overflow',
      'invalidCount',
      'precisionCullCount'
    )
  };
  const frame = new GPUSplatFrame({
    scene: {
      positions: buffers.view('float32x3', SPLAT_COUNT, positions),
      scales: buffers.view('float32x3', SPLAT_COUNT, scales),
      rotations: buffers.view('float32x4', SPLAT_COUNT, rotations),
      opacities: buffers.view('float32', SPLAT_COUNT, opacities)
    },
    cameraKind: 'orthographic',
    cameraParameters: buffers.view('float32', cameraWords.length, cameraWords),
    parameters: buffers.view('float32', frameWords.length, frameWords),
    width,
    height,
    tileSize: TILE_SIZE,
    output
  });
  buffers.graph.add(frame);
  return {...frame.port, status: output.status};
}

export function addSceneSurfaces(buffers: LabBuffers, frame: ReturnType<typeof addSceneFrame>) {
  const graph = buffers.graph;
  const surfaceWords = getGPUSplatToDSMParameterValues();
  const parameters = buffers.view('float32', surfaceWords.length, surfaceWords);

  function addSurface(id: string, surface: 'first-surface' | 'last-surface') {
    const output = {
      elevations: buffers.view('float32', CELL_COUNT),
      validity: buffers.view('uint32', CELL_COUNT),
      status: buffers.status('validCount', 'candidateOverflow')
    };
    graph.add(
      new GPUSplatToDSM({
        id,
        frame,
        parameters,
        surface,
        splatDepth: 'center',
        maximumTileSplats: SPLAT_COUNT,
        output
      })
    );
    return output;
  }

  const ground = addSurface('scene-ground', 'last-surface');
  const exposed = addSurface('scene-exposed', 'first-surface');
  const validity = buffers.view('uint32', CELL_COUNT);
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'scene-terrain-validity',
      operation: SCENE_SCENARIO_ID,
      invocationCount: CELL_COUNT,
      constants: {CELL_COUNT},
      declarations: 'override CELL_COUNT: u32;',
      bindings: [
        {name: 'groundValid', view: ground.validity, type: 'u32', access: 'read'},
        {name: 'exposedValid', view: exposed.validity, type: 'u32', access: 'read'},
        {name: 'groundCount', view: ground.status.validCount, type: 'u32', access: 'read'},
        {name: 'exposedCount', view: exposed.status.validCount, type: 'u32', access: 'read'},
        {name: 'groundLoss', view: ground.status.candidateOverflow, type: 'u32', access: 'read'},
        {name: 'exposedLoss', view: exposed.status.candidateOverflow, type: 'u32', access: 'read'},
        {name: 'invalidSplats', view: frame.status.invalidCount, type: 'u32', access: 'read'},
        {name: 'terrainValid', view: validity, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let sceneComplete = groundCount[groundCountOffset] == CELL_COUNT &&
    exposedCount[exposedCountOffset] == CELL_COUNT && groundLoss[groundLossOffset] == 0u &&
    exposedLoss[exposedLossOffset] == 0u && invalidSplats[invalidSplatsOffset] == 0u;
  terrainValid[terrainValidOffset + index] = u32(sceneComplete &&
    groundValid[groundValidOffset + index] != 0u && exposedValid[exposedValidOffset + index] != 0u);
`
    })
  );
  return {ground, exposed, terrain: {elevations: ground.elevations, validity}};
}

type SceneTerrain = {elevations: GraphDataView<'float32'>; validity: GraphDataView<'uint32'>};

function makeTerrainBand(terrain: SceneTerrain) {
  return {
    id: 'scene-terrain',
    format: 'float32',
    storage: {kind: 'buffer', values: terrain.elevations},
    validity: terrain.validity
  } as const;
}

export function addSceneRunoff(
  buffers: LabBuffers,
  name: string,
  terrain: SceneTerrain,
  rainfallRate: number
) {
  const state = {
    depth: buffers.view('float32', CELL_COUNT, new Float32Array(CELL_COUNT).fill(INITIAL_DEPTH)),
    depthRemainder: buffers.view('float32', CELL_COUNT),
    faceDischarge: buffers.view(
      'float32',
      getGPUTerrainSurfaceRunoffFaceCount(TERRAIN_GRID.width, TERRAIN_GRID.height)
    ),
    maximumDepth: buffers.view('float32', CELL_COUNT)
  };
  const output = {
    velocityMagnitude: buffers.view('float32', CELL_COUNT),
    validity: buffers.view('uint32', CELL_COUNT),
    status: {
      ...buffers.status('complete', 'approximation', 'iterationCount', 'validity', 'cflExceeded'),
      simulatedTime: buffers.view('float32', 1),
      lastTimeStep: buffers.view('float32', 1),
      massBalance: {
        initialStorage: buffers.view('float32', 1),
        rainIn: buffers.view('float32', 1),
        infiltrationLoss: buffers.view('float32', 1),
        outflow: buffers.view('float32', 1),
        stored: buffers.view('float32', 1),
        residual: buffers.view('float32', 1)
      }
    }
  };
  const runoffWords = getGPUTerrainSurfaceRunoffParameterValues(
    {rainfallRate, timeStep: TIME_STEP},
    TERRAIN_GRID
  );
  buffers.graph.add(
    new GPUTerrainSurfaceRunoff({
      id: `${name}-runoff`,
      grid: TERRAIN_GRID,
      elevation: makeTerrainBand(terrain),
      parameters: buffers.view('float32', runoffWords.length, runoffWords),
      state,
      output,
      timeStepping: 'fixed',
      boundary: 'closed',
      stepCount: 1
    })
  );
  return {state, output};
}

type SensorRunoff = {
  depth: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  complete: GraphDataView<'uint32'>;
};

export function addSceneSensor(
  buffers: LabBuffers,
  name: string,
  terrain: SceneTerrain,
  exposed: GraphDataView<'float32'>,
  runoff: SensorRunoff,
  maximumIterations: number
) {
  const graph = buffers.graph;
  const surfaceHeightOffset = buffers.view('float32', CELL_COUNT);
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${name}-observation-surface`,
      operation: SCENE_SCENARIO_ID,
      invocationCount: CELL_COUNT,
      bindings: [
        {name: 'ground', view: terrain.elevations, type: 'f32', access: 'read'},
        {name: 'groundValid', view: terrain.validity, type: 'u32', access: 'read'},
        {name: 'exposed', view: exposed, type: 'f32', access: 'read'},
        {name: 'waterDepth', view: runoff.depth, type: 'f32', access: 'read'},
        {name: 'runoffValid', view: runoff.validity, type: 'u32', access: 'read'},
        {name: 'runoffComplete', view: runoff.complete, type: 'u32', access: 'read'},
        {name: 'heightDelta', view: surfaceHeightOffset, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let valid = groundValid[groundValidOffset + index] != 0u &&
    runoffValid[runoffValidOffset + index] != 0u && runoffComplete[runoffCompleteOffset] == 1u;
  let roofAboveGround = exposed[exposedOffset + index] - ground[groundOffset + index];
  // Store the missing-value word directly. WGSL rejects a constant f32 NaN.
  heightDelta[heightDeltaOffset + index] = select(0x7fc00000u,
    bitcast<u32>(max(roofAboveGround, waterDepth[waterDepthOffset + index])), valid);
`
    })
  );

  // A noiseless vertical ray at local patch coordinates (3/4, 1/4), inside one facet.
  const cameraWords = getGPUVirtualDepthCameraParameterValues({
    grid: TERRAIN_GRID,
    focalLength: [1, 1],
    principalPoint: [0.5, 0.5],
    cameraPosition: [1.25, 1.25, 8],
    cameraForward: [0, 0, -1],
    cameraUp: [0, 1, 0],
    maximumDepth: 8
  });
  const output = {
    depth: buffers.view('float32', 1),
    incidenceAngle: buffers.view('float32', 1),
    validity: buffers.view('uint32', 1),
    status: buffers.status('complete', 'iterationCount', 'converged', 'iterationLimitReached')
  };
  graph.add(
    new GPUVirtualDepthCamera({
      id: `${name}-camera`,
      grid: TERRAIN_GRID,
      elevation: makeTerrainBand(terrain),
      // This port adds a nonnegative height to the terrain. Here that height is roof or water.
      buildingHeights: {
        id: `${name}-roof-or-water`,
        format: 'float32',
        storage: {kind: 'buffer', values: surfaceHeightOffset}
      },
      imageWidth: 1,
      imageHeight: 1,
      maximumIterations,
      parameters: buffers.view('uint32', cameraWords.length, cameraWords),
      output
    })
  );

  const validity = buffers.view('uint32', 1);
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${name}-sensor-validity`,
      operation: SCENE_SCENARIO_ID,
      invocationCount: 1,
      bindings: [
        {name: 'rayValid', view: output.validity, type: 'u32', access: 'read'},
        {name: 'cameraComplete', view: output.status.complete, type: 'u32', access: 'read'},
        {name: 'foldValid', view: validity, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  foldValid[foldValidOffset] = u32(rayValid[rayValidOffset] != 0u &&
    cameraComplete[cameraCompleteOffset] == 1u);
`
    })
  );
  return {surfaceHeightOffset, output, comparison: {depth: output.depth, validity}};
}
