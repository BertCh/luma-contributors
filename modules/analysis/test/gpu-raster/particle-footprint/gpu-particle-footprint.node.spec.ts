// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUParticleFootprintParameterValues,
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH,
  GPUParticleFootprint,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS,
  type GPUParticleFootprintProps
} from '../../../src/raster-analysis/particle-footprint/index';
import {GPU_PARTICLE_FOOTPRINT_MAXIMUM_REGION_COUNT} from '../../../src/raster-analysis/particle-footprint/particle-footprint-origin-attribution';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  computeFootprintOriginReference,
  constantFlowOriginScene,
  MISSING_ORIGIN_REGION,
  rotatingOriginScene
} from './particle-footprint-origin-reference';
import {
  computeFootprintReference,
  crossingScene,
  faceAlignedChordScene,
  footprintSettings,
  interiorBoundaryScene,
  minimumStepScene,
  missingChordSupportScene,
  overflowScene,
  translatedSlowScene,
  escapeScene,
  type FootprintScene,
  IDENTITY_AFFINE,
  rotationScene,
  roundedFaceLandingScene,
  shearedScene,
  timeSlicedScene,
  uniformScene,
  uniformSlice
} from './particle-footprint-reference';

function createProps(graph: GPUCommandGraph, scene = uniformScene()): GPUParticleFootprintProps {
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  const {width, height, release} = scene;
  const cellCount = width * height;
  const float = (name: string) => createTransientView(graph, name, 'float32', cellCount);
  const band = (
    id: string,
    {
      values: _values,
      validity,
      ...calibration
    }: FootprintScene['velocitySlices'][number]['horizontal']
  ): GPURasterBufferBand<'float32'> => ({
    id,
    format: 'float32',
    storage: {kind: 'buffer', values: float(id)},
    validity: validity
      ? createTransientView(graph, `${id}-validity`, 'uint32', cellCount)
      : undefined,
    ...calibration
  });
  return {
    id: 'footprint',
    grid: {width, height, affine: scene.affine ?? IDENTITY_AFFINE, pixelInterpretation: 'area'},
    temporalContext: {
      unit: 'second',
      epoch: 0n,
      encoding: 'float32-relative',
      axis: {kind: 'regular', step: scene.sliceSpacing ?? 1}
    },
    velocitySlices: scene.velocitySlices.map((slice, sliceIndex) => ({
      horizontal: band(`horizontal-${sliceIndex}`, slice.horizontal),
      vertical: band(`vertical-${sliceIndex}`, slice.vertical)
    })),
    release:
      release.kind === 'cells'
        ? {
            kind: 'cells',
            receptorCells: createTransientView(
              graph,
              'seeds',
              'uint32',
              release.receptorCells.length
            )
          }
        : {
            kind: 'mask',
            mask: createTransientView(graph, 'mask', 'uint32', cellCount),
            particleCount: release.particleCount
          },
    maximumSteps: scene.maximumSteps,
    parameters: createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
    ),
    output: {
      dwellTime: float('dwell'),
      visitDensity: float('density'),
      sensitivity: float('sensitivity'),
      firstArrivalTime: float('first-arrival'),
      status: {
        particleCount: scalar('particles'),
        escapedCount: scalar('escaped'),
        invalidCount: scalar('invalid'),
        stepCount: scalar('steps'),
        unresolvedCount: scalar('unresolved'),
        complete: scalar('complete'),
        approximation: scalar('approximation')
      }
    }
  };
}

type Refusal = [
  name: string,
  mutate: (props: GPUParticleFootprintProps, graph: GPUCommandGraph) => void,
  message: RegExp
];

const refusals: Refusal[] = [
  [
    'axis size',
    props => {
      props.grid.width = GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS + 1;
    },
    /grid\.width must be an integer in \[1, 1048576\]/
  ],
  [
    'nonfinite affine',
    props => {
      props.grid.affine = [1, 0, NaN, 0, 1, 0];
    },
    /grid\.affine must contain six finite values/
  ],
  [
    'singular affine',
    props => {
      props.grid.affine = [1, 2, 0, 2, 4, 0];
    },
    /grid\.affine must have a finite, nonsingular float32 inverse/
  ],
  [
    'unsupported coordinates',
    props => {
      props.spatialContext = {coordinateSpace: 'longitude-latitude', metric: 'none'};
    },
    /spatialContext does not support longitude-latitude/
  ],
  [
    'irregular time',
    props => {
      props.temporalContext.axis = {kind: 'irregular'};
    },
    /temporalContext does not support a irregular temporal axis/
  ],
  [
    'wrong time encoding',
    props => {
      props.temporalContext.encoding = 'double-single';
    },
    /temporalContext does not support double-single times/
  ],
  [
    'calendar step',
    props => {
      props.temporalContext.axis = {kind: 'regular', step: {calendarUnit: 'month'}};
    },
    /temporalContext\.axis\.step must be a fixed numeric interval/
  ],
  [
    'unrepresentable spacing',
    props => {
      props.temporalContext.axis = {kind: 'regular', step: 2 ** -150};
    },
    /temporalContext\.axis\.step must remain positive and normal/
  ],
  [
    'no slices',
    props => {
      props.velocitySlices = [];
    },
    /velocitySlices\.length must be an integer in \[1, 64\]/
  ],
  [
    'too many slices',
    props => {
      props.velocitySlices = Array.from(
        {length: GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES + 1},
        () => props.velocitySlices[0]
      );
    },
    /velocitySlices\.length must be an integer in \[1, 64\]/
  ],
  [
    'slice bank over core capacity',
    props => {
      props.grid.width = 4096;
      props.grid.height = 4097;
    },
    /grid cell count \* velocitySlices\.length must be at most 16777216/
  ],
  [
    'short velocity band',
    (props, graph) => {
      props.velocitySlices[0].horizontal.storage.values = createTransientView(
        graph,
        'short',
        'float32',
        11
      );
    },
    /velocitySlices\[0\]\.horizontal\.storage\.values must have 12 rows/
  ],
  [
    'wrong velocity format',
    (props, graph) => {
      props.velocitySlices[0].vertical.storage.values = createTransientView(
        graph,
        'integer-velocity',
        'uint32',
        12
      ) as unknown as GraphDataView<'float32'>;
    },
    /velocitySlices\[0\]\.vertical\.storage\.values must be packed, uint32-aligned float32/
  ],
  [
    'invalid calibration',
    props => {
      props.velocitySlices[0].horizontal.scale = Infinity;
    },
    /velocitySlices\[0\]\.horizontal\.scale and offset must be finite in float32/
  ],
  [
    'invalid nodata',
    props => {
      props.velocitySlices[0].horizontal.noDataValue = 2 ** 140;
    },
    /velocitySlices\[0\]\.horizontal\.noDataValue must be NaN or finite in float32/
  ],
  [
    'short validity',
    (props, graph) => {
      props.velocitySlices[0].vertical.validity = createTransientView(
        graph,
        'short-validity',
        'uint32',
        11
      );
    },
    /velocitySlices\[0\]\.vertical\.validity must have 12 rows/
  ],
  [
    'invalid release kind',
    props => {
      Object.assign(props.release, {kind: 'points'});
    },
    /release\.kind must be cells or mask/
  ],
  [
    'short mask',
    (props, graph) => {
      props.release = {
        kind: 'mask',
        mask: createTransientView(graph, 'wrong-mask', 'uint32', 11),
        particleCount: 1
      };
    },
    /release\.mask must have 12 rows/
  ],
  [
    'zero particles',
    (props, graph) => {
      props.release = {
        kind: 'mask',
        mask: createTransientView(graph, 'full-mask', 'uint32', 12),
        particleCount: 0
      };
    },
    /release\.particleCount must be an integer in \[1, 33554432\]/
  ],
  [
    'step interval',
    props => {
      props.maximumSteps = GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS + 1;
    },
    /maximumSteps must be an integer in \[0, 8192\]/
  ],
  [
    'fixed-point overflow',
    (props, graph) => {
      props.maximumSteps = GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS;
      props.release = {
        kind: 'mask',
        mask: createTransientView(graph, 'full-mask', 'uint32', 12),
        particleCount: 2 ** 19
      };
    },
    /release particle count \* \(maximumSteps \+ 1\) must be at most 4294967295/
  ],
  [
    'short parameters',
    (props, graph) => {
      props.parameters = createTransientView(graph, 'short-parameters', 'float32', 1);
    },
    /parameters must hold at least 7 float32 rows/
  ],
  [
    'short output',
    (props, graph) => {
      props.output.firstArrivalTime = createTransientView(graph, 'short-arrival', 'float32', 11);
    },
    /output.firstArrivalTime must have 12 rows/
  ],
  [
    'short status layout',
    (props, graph) => {
      props.output.status.stepCount = createTransientView(graph, 'two-steps', 'uint32', 2);
    },
    /output.status.stepCount must have 1 rows/
  ],
  [
    'unsupported writable status',
    props => {
      Object.assign(props.output.status, {overflow: props.output.status.complete});
    },
    /output.status.overflow has no writer/
  ],
  [
    'input/output aliases',
    props => {
      props.output.dwellTime = props.velocitySlices[0].horizontal.storage.values;
    },
    /outputs must not share buffers with inputs: output.dwellTime/
  ],
  [
    'output/output aliases',
    props => {
      props.output.sensitivity = props.output.dwellTime;
    },
    /output.dwellTime.*output.sensitivity.*logical byte ranges must not overlap/
  ]
];

it.each(refusals)('rejects %s at construction', (_name, mutate, message) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    mutate(props, graph);
    expect(() => new GPUParticleFootprint(props)).toThrow(
      new RegExp(`^footprint ${message.source}`)
    );
  } finally {
    device.destroy();
  }
});

it('reports the caller ID first and retains the contributor class in structured errors', () => {
  const device = createNullWebGPUDevice();
  try {
    const props = createProps(new GPUCommandGraph(device));
    props.id = 'coastal';
    props.maximumSteps = -1;
    expect(() => new GPUParticleFootprint(props)).toThrow(
      expect.objectContaining({
        message: 'coastal maximumSteps must be an integer in [0, 8192]',
        id: 'coastal',
        contributor: 'GPUParticleFootprint',
        path: 'maximumSteps'
      })
    );
  } finally {
    device.destroy();
  }
});

it('packs duration, release time, slice spacing and the inverse affine axes', () => {
  const settings = {
    ...footprintSettings(shearedScene()),
    timeStep: 0.25,
    releaseTime: 3.5,
    sliceSpacing: 2
  };
  const destination = new Float32Array(8).fill(-1);
  expect(getGPUParticleFootprintParameterValues(settings, destination)).toBe(destination);
  expect(Array.from(destination)).toEqual([0.25, 3.5, 2, 0.5, -1, 0.5, 0, -1]);
  for (const timeStep of [0, -1, NaN, Infinity, 2 ** -126, 2 ** 96]) {
    expect(() => getGPUParticleFootprintParameterValues({...settings, timeStep})).toThrow(
      /^GPUParticleFootprint timeStep must be in/
    );
  }
  expect(() =>
    getGPUParticleFootprintParameterValues({...settings, releaseTime: Infinity})
  ).toThrow(/^GPUParticleFootprint releaseTime/);
  expect(() => getGPUParticleFootprintParameterValues({...settings, sliceSpacing: 0})).toThrow(
    /^GPUParticleFootprint sliceSpacing/
  );
  expect(() => getGPUParticleFootprintParameterValues(settings, new Float32Array(1))).toThrow(
    /^GPUParticleFootprint parameters destination must hold at least 7/
  );
});

it.each([undefined, 1])('declares a 524281-column field with scale %s', scale => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const width = 524_281;
    const scene = {...crossingScene(), width, velocitySlices: [uniformSlice(width, 1, 2)]};
    const props = createProps(graph, scene);
    props.velocitySlices[0].horizontal.scale = scale;
    const footprint = new GPUParticleFootprint(props);
    graph.add(footprint);
    const pack = getWGSLKernelNodeRecord(graph, 'footprint-slice-0-pack')!;
    expect(pack.invocationCount).toBe(width);
    expect(pack.workgroups[0]).toBeLessThanOrEqual(65535);
    expect(pack.body).toContain('rawHorizontal * 1.0 + 0.0');
  } finally {
    device.destroy();
  }
});

it('samples the upstream line and separates visits from dwell and per-release sensitivity', () => {
  const result = computeFootprintReference(uniformScene());
  expect(Array.from(result.dwellTime)).toEqual([0, 1, 2.5, 3, 2, 0.5, 0, 0, 0, 0, 0, 0]);
  expect(Array.from(result.visitDensity.slice(0, 6))).toEqual(
    Array.from(Float32Array.of(0, 2 / 3, 1, 1, 1, 1 / 3))
  );
  expect(Array.from(result.sensitivity.slice(0, 6))).toEqual(
    Array.from(Float32Array.of(0, 1 / 3, 2.5 / 3, 1, 2 / 3, 0.5 / 3))
  );
  expect(Array.from(result.firstArrivalTime.slice(0, 6))).toEqual([NaN, 2.5, 1.5, 0.5, 0, 0]);
  expect(result.status).toEqual({
    particleCount: 3,
    invalidCount: 0,
    escapedCount: 0,
    stepCount: 3,
    unresolvedCount: 0,
    complete: 1,
    approximation: 1
  });
});

it('visits exactly the sampled cells of a closed-form clockwise circle', () => {
  const scene = rotationScene();
  const result = computeFootprintReference(scene);
  const analyticVisitCount = new Uint32Array(scene.width * scene.height);
  for (let step = 0; step <= scene.maximumSteps; step++) {
    const angle = -0.16 * step * scene.timeStep;
    const column = Math.floor(16.5 + 8 * Math.cos(angle));
    const row = Math.floor(16.5 + 8 * Math.sin(angle));
    analyticVisitCount[row * scene.width + column]++;
  }
  expect(result.visitDensity).toEqual(Float32Array.from(analyticVisitCount));
  expect(result.status.escapedCount).toBe(0);
  expect(result.dwellTime.reduce((sum, time) => sum + time, 0)).toBe(10);
});

it('samples descending time across two slice intervals and respects a sheared affine', () => {
  const temporal = computeFootprintReference(timeSlicedScene());
  expect(Array.from(temporal.visitDensity)).toEqual([0, 0, 0, 1, 1, 1, 0, 1, 0, 0]);
  expect(temporal.firstArrivalTime[6]).toBeCloseTo(0.5 / 1.875, 4);
  const sheared = computeFootprintReference(shearedScene());
  expect(Array.from(sheared.dwellTime)).toEqual([0, 0.5, 0, 1, 0, 0.5, 0, 0]);
  expect(Array.from(sheared.firstArrivalTime)).toEqual([NaN, 0, NaN, 0.5, NaN, 1.5, NaN, NaN]);
});

it('clips a step at the exit and counts an out-of-range seed separately', () => {
  const result = computeFootprintReference(escapeScene());
  expect(Array.from(result.dwellTime)).toEqual([1.5, 1, 0.5, 0, 0, 0]);
  expect(Array.from(result.visitDensity)).toEqual([1, 0.5, 0.5, 0, 0, 0]);
  expect(result.status).toEqual({
    particleCount: 2,
    escapedCount: 2,
    invalidCount: 1,
    stepCount: 3,
    unresolvedCount: 0,
    complete: 0,
    approximation: 1
  });
});

it('snapshots launch shapes and bindings, and describes bounded midpoint and integer atomics', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createProps(graph);
    const mask = createTransientView(graph, 'mask', 'uint32', 12);
    props.release = {kind: 'mask', mask, particleCount: 7};
    props.velocitySlices[0].vertical.noDataValue = -9999;
    const originalBand = props.velocitySlices[0].horizontal.storage.values;
    const originalComplete = props.output.status.complete;
    const footprint = new GPUParticleFootprint(props);
    props.grid.width = 100;
    props.maximumSteps = 111;
    props.release.particleCount = 55;
    props.velocitySlices[0].horizontal.storage.values = createTransientView(
      graph,
      'replacement-velocity',
      'float32',
      12
    );
    props.output.status.complete = createTransientView(graph, 'replacement-complete', 'uint32', 1);
    props.output.firstArrivalTime = undefined;
    const nodes = footprint.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(footprint.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.includes('compact-mask'))).toBe(true);
    expect(getWGSLKernelNodeRecord(graph, 'footprint-slice-0-pack')?.bindings).toContainEqual(
      expect.objectContaining({name: 'horizontal', view: originalBand})
    );
    const integration = getWGSLKernelNodeRecord(graph, 'footprint-integrate')!;
    expect(integration.invocationCount).toBe(7);
    expect(integration.constants).toMatchObject({MAXIMUM_STEPS: 3, HAS_FIRST_ARRIVAL: 1});
    expect(integration.declarations).toContain('const FIELD_WIDTH: u32 = 6u;');
    expect(integration.declarations).toContain('atomicMin(&accumulators');
    expect(integration.body).toContain('getDisplacement(midpointVelocity.xy, duration)');
    expect(integration.declarations).toContain('fn accumulateChord');
    expect(integration.body).toContain('step < MAXIMUM_STEPS');
    expect(getWGSLKernelNodeRecord(graph, 'footprint-publish-status')?.bindings).toContainEqual(
      expect.objectContaining({name: 'complete', view: originalComplete})
    );
  } finally {
    device.destroy();
  }
});

it('assigns nonzero receptor flags cyclically and releases zero particles from an empty mask', () => {
  const mask = Uint32Array.of(0, 0, 0, 0, 9, 2, 0, 0, 0, 0, 0, 0);
  const scene: FootprintScene = {
    ...uniformScene(),
    maximumSteps: 0,
    release: {kind: 'mask', mask, particleCount: 3}
  };
  const result = computeFootprintReference(scene);
  expect(result.visitDensity.slice(4, 6)).toEqual(Float32Array.of(2 / 3, 1 / 3));
  expect(result.dwellTime.every(value => value === 0)).toBe(true);
  expect(result.status).toMatchObject({particleCount: 3, stepCount: 0, complete: 1});
  mask.fill(0);
  const empty = computeFootprintReference(scene);
  expect(empty.visitDensity.every(value => value === 0)).toBe(true);
  expect(empty.firstArrivalTime.every(Number.isNaN)).toBe(true);
  expect(empty.status).toMatchObject({particleCount: 0, stepCount: 0, complete: 0});
});

it('derives residence and first entry from the analytic crossing', () => {
  const result = computeFootprintReference(crossingScene());
  expect(result.dwellTime).toEqual(Float32Array.of(0.25, 0.5, 0.25));
  expect(result.sensitivity).toEqual(Float32Array.of(0.25, 0.5, 0.25));
  expect(result.firstArrivalTime).toEqual(Float32Array.of(0.75, 0.25, 0));
  expect(result.visitDensity).toEqual(Float32Array.of(1, 0, 1));
});

it('derives the slow translated path across the float32 coordinate binade', () => {
  const scene = translatedSlowScene();
  const result = computeFootprintReference(scene);
  expect(Math.fround(32768.5 - 1 / 1024)).toBe(32768.5);
  expect(result.visitDensity.slice(32767, 32769)).toEqual(Float32Array.of(512, 513));
  expect(result.dwellTime.slice(32767, 32769)).toEqual(Float32Array.of(512, 512));
  expect(result.firstArrivalTime.slice(32767, 32769)).toEqual(Float32Array.of(512, 0));
});

it('keeps subcell motion in the interpreted shader at a large grid index', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const scene = translatedSlowScene();
    const props = createProps(graph, scene);
    const nodes = new GPUParticleFootprint(props).getCommandNodes(graph);
    const kernel = getWGSLKernelNodeRecord(graph, 'footprint-integrate')!;
    const binding = (name: string) => kernel.bindings.find(entry => entry.name === name)!.view;
    const packedVelocities = new Float32Array(scene.width * 2);
    for (let column = 0; column < scene.width; column++) {
      packedVelocities[2 * column] = 1 / 1024;
    }
    const bins = new Uint32Array(scene.width * 4);
    bins[32767 * 4 + 3] = 0xffffffff;
    bins[32768 * 4 + 3] = 0xffffffff;
    const memory = createCPUGraphMemory();
    memory.write(binding('velocities'), packedVelocities);
    memory.write(binding('accumulators'), bins);
    memory.write(binding('receptors'), Uint32Array.of(32768));
    memory.write(
      props.parameters,
      getGPUParticleFootprintParameterValues(footprintSettings(scene))
    );
    // The large-grid initialization and packing passes are exercised by the browser fixture.
    executeCommandNodesOnCPU(
      nodes.filter(node => node.id === kernel.id),
      memory
    );
    const words = memory.readUint32(binding('accumulators'));
    expect(words.slice(32767 * 4, 32769 * 4)).toEqual(
      Uint32Array.of(512, 512 * 65536, 0, 512 * 65536, 513, 512 * 65536, 0, 0)
    );
    expect(memory.readUint32(binding('counters'))).toEqual(Uint32Array.of(1, 0, 0, 1024, 0));
  } finally {
    device.destroy();
  }
});

function diagonalCrossing(): FootprintScene {
  return {
    ...crossingScene(),
    height: 3,
    velocitySlices: [uniformSlice(3, 3, 2, 2)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(8)}
  };
}

function releaseOnNewestSlice(): FootprintScene {
  return {
    ...uniformScene(),
    velocitySlices: [uniformSlice(6, 2, NaN), uniformSlice(6, 2, 1)],
    maximumSteps: 0,
    releaseTime: 1
  };
}

function stationaryScene(): FootprintScene {
  return {
    ...crossingScene(),
    width: 1,
    velocitySlices: [uniformSlice(1, 1, 0)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(0)}
  };
}

function createFootprintExecution(
  props: GPUParticleFootprintProps,
  graph: GPUCommandGraph,
  scene: FootprintScene
) {
  const memory = createCPUGraphMemory();
  for (const [sliceIndex, slice] of props.velocitySlices.entries()) {
    const input = scene.velocitySlices[sliceIndex];
    for (const key of ['horizontal', 'vertical'] as const) {
      memory.write(slice[key].storage.values, input[key].values);
      if (slice[key].validity) memory.write(slice[key].validity, input[key].validity!);
    }
  }
  if (props.release.kind !== 'cells' || scene.release.kind !== 'cells') {
    throw new Error('Expected explicit receptor cells');
  }
  memory.write(props.release.receptorCells, scene.release.receptorCells);
  const nodes = new GPUParticleFootprint(props).getCommandNodes(graph);
  return (parameters = getGPUParticleFootprintParameterValues(footprintSettings(scene))) => {
    memory.write(props.parameters, parameters);
    executeCommandNodesOnCPU(nodes, memory);
    const {output} = props;
    return {
      dwellTime: memory.readFloat32(output.dwellTime),
      visitDensity: memory.readFloat32(output.visitDensity),
      sensitivity: memory.readFloat32(output.sensitivity),
      firstArrivalTime: memory.readFloat32(output.firstArrivalTime!),
      status: Object.fromEntries(
        Object.entries(output.status).map(([field, view]) => [field, memory.readUint32(view)[0]])
      ) as ReturnType<typeof computeFootprintReference>['status']
    };
  };
}

function interpretFootprint(scene: FootprintScene) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    return createFootprintExecution(createProps(graph, scene), graph, scene)();
  } finally {
    device.destroy();
  }
}

it('stops at the first unsupported stencil even when all RK2 samples are valid', () => {
  const scene = missingChordSupportScene();
  const result = interpretFootprint(scene);
  expect(result.dwellTime).toEqual(Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 0, 1 / 16, 1 / 16, 0));
  expect(result.firstArrivalTime.slice(8, 11)).toEqual(Float32Array.of(NaN, 1 / 16, 0));
  expect(result.visitDensity.reduce((sum, visits) => sum + visits, 0)).toBe(1);
  expect(result.status).toMatchObject({invalidCount: 1, escapedCount: 0, complete: 0});
  expect(computeFootprintReference(scene)).toEqual(result);
});

it('records the valid chord up to an unsupported landing without adding a visit', () => {
  const velocity = uniformSlice(4, 1, -1);
  velocity.horizontal.validity = Uint32Array.of(1, 1, 0, 1);
  const scene: FootprintScene = {
    ...stationaryScene(),
    width: 4,
    velocitySlices: [velocity]
  };
  const result = interpretFootprint(scene);
  expect(result.dwellTime).toEqual(Float32Array.of(0.5, 0.5, 0, 0));
  expect(result.visitDensity).toEqual(Float32Array.of(1, 0, 0, 0));
  expect(result.status).toMatchObject({invalidCount: 1, escapedCount: 0, complete: 0});
  expect(computeFootprintReference(scene)).toEqual(result);
});

it('reports unsupported velocity before a predicted domain exit', () => {
  const scene = missingChordSupportScene();
  scene.velocitySlices[0].horizontal.values.fill(24);
  const result = interpretFootprint(scene);
  expect(result.dwellTime.slice(8, 11)).toEqual(Float32Array.of(0, 1366 / 65536, 1365 / 65536));
  expect(result.status).toMatchObject({invalidCount: 1, escapedCount: 0, complete: 0});
  expect(computeFootprintReference(scene)).toEqual(result);
});

it('stops at a time-slice boundary inside one spatial stencil', () => {
  const scene: FootprintScene = {
    ...stationaryScene(),
    sliceSpacing: 0.25,
    releaseTime: 1,
    velocitySlices: [0, NaN, 0, 0, 0].map(speed => uniformSlice(1, 1, speed))
  };
  const result = interpretFootprint(scene);
  expect(result.dwellTime).toEqual(Float32Array.of(0.5));
  expect(result.status).toMatchObject({invalidCount: 1, escapedCount: 0, complete: 0});
  expect(computeFootprintReference(scene)).toEqual(result);
});

it.each([
  [1, 0, 0, 2],
  [2, 2 ** -26, 0, 3],
  [2, 2 ** -25, 1, 2]
])('keeps the side of a rounded outer-face landing across %i steps (%d)', (maximumSteps, secondMovement, escapedCount, visitCount) => {
  const scene = roundedFaceLandingScene(maximumSteps, secondMovement);
  const result = interpretFootprint(scene);
  expect(result.dwellTime).toEqual(Float32Array.of(maximumSteps));
  expect(result.visitDensity).toEqual(Float32Array.of(visitCount));
  expect(result.status).toMatchObject({escapedCount, invalidCount: 0, complete: 1});
  expect(computeFootprintReference(scene)).toEqual(result);
});

it('resolves 256 positive-length cells after a face-aligned start', () => {
  const scene = faceAlignedChordScene();
  const result = interpretFootprint(scene);
  expect(result.dwellTime[289]).toBe(1 / 512);
  expect(result.dwellTime.reduce((sum, time) => sum + time, 0)).toBe(2);
  expect(result.status).toMatchObject({unresolvedCount: 0, stepCount: 2, complete: 1});
  const reference = computeFootprintReference(scene);
  expect(result.status).toEqual(reference.status);
  expect(result.visitDensity).toEqual(reference.visitDensity);
  // Float32 face-time division can place a crossing one quantum from the binary64 oracle.
  for (const [cell, dwell] of result.dwellTime.entries()) {
    expect(Math.abs(dwell - reference.dwellTime[cell])).toBeLessThanOrEqual(1 / 65536);
  }
});

it('clears replay outputs for singular inverse axes and recovers with valid axes', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const scene = stationaryScene();
    const run = createFootprintExecution(createProps(graph, scene), graph, scene);
    const baseline = run();
    expect(baseline.status).toMatchObject({particleCount: 1, complete: 1});
    for (const scale of [1, 2 ** 80, 2 ** -80]) {
      for (const axes of [
        [scale, 0, scale, 0],
        [3 * scale, 5 * scale, 6 * scale, 10 * scale]
      ]) {
        const singular = run(Float32Array.of(1, 0, 1, ...axes));
        expect(singular.status).toMatchObject({particleCount: 0, complete: 0});
        expect(singular.dwellTime).toEqual(Float32Array.of(0));
        expect(singular.sensitivity).toEqual(Float32Array.of(0));
        expect(singular.visitDensity).toEqual(Float32Array.of(0));
        expect(singular.firstArrivalTime).toEqual(Float32Array.of(NaN));
      }
      expect(run(Float32Array.of(1, 0, 1, scale, scale, scale, -scale))).toEqual(baseline);
    }
    const epsilon = 2 ** -23;
    expect(run(Float32Array.of(1, 0, 1, 1, 1 + epsilon, 1 + epsilon, 1 + 2 * epsilon))).toEqual(
      baseline
    );
    expect(run()).toEqual(baseline);
  } finally {
    device.destroy();
  }
});

it('shares a backing buffer across publishers and still rejects overlapping writes', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const scene = stationaryScene();
    const props = createProps(graph, scene);
    const buffer = graph.createTransientBuffer({
      id: 'map-and-status',
      byteLength: 8,
      usage: Buffer.STORAGE
    });
    const dwell = graph.createDataView(buffer, {format: 'float32', byteOffset: 0, length: 1});
    const disjointStatus = graph.createDataView(buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: 1
    });
    const overlappingStatus = graph.createDataView(buffer, {
      format: 'uint32',
      byteOffset: 0,
      length: 1
    });
    props.output.dwellTime = dwell;
    props.output.status.particleCount = disjointStatus;
    const result = createFootprintExecution(props, graph, scene)();
    expect(result.dwellTime).toEqual(Float32Array.of(1));
    expect(result.status.particleCount).toBe(1);
    props.output.status.particleCount = overlappingStatus;
    expect(() => new GPUParticleFootprint(props)).toThrow(/logical byte ranges must not overlap/);
    props.output.status.particleCount = createTransientView(graph, 'separate-status', 'uint32', 1);
    props.output.status.escapedCount = overlappingStatus;
    props.output.status.invalidCount = disjointStatus;
    props.output.dwellTime = createTransientView(graph, 'separate-dwell', 'float32', 1);
    expect(() => new GPUParticleFootprint(props)).toThrow(
      /aligned binding byte ranges must not overlap/
    );
    props.output.status.escapedCount = createTransientView(graph, 'separate-escaped', 'uint32', 1);
    props.output.status.invalidCount = createTransientView(graph, 'separate-invalid', 'uint32', 1);
    props.output.dwellTime = dwell;
    props.output.sensitivity = graph.createDataView(buffer, {
      format: 'float32',
      byteOffset: 4,
      length: 1
    });
    expect(() => new GPUParticleFootprint(props)).toThrow(
      /aligned binding byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it.each([
  ['steady', uniformScene()],
  ['time-sliced', timeSlicedScene()],
  ['exact interior time', interiorBoundaryScene()],
  [
    'one float32 time below the interior boundary',
    {...interiorBoundaryScene(), releaseTime: 36_000_004}
  ],
  [
    'one float32 time above the interior boundary',
    {...interiorBoundaryScene(), releaseTime: 36_000_012}
  ],
  ['across transit cells', crossingScene()],
  ['through simultaneous row and column crossings', diagonalCrossing()],
  ['with displacement above the float32 range', overflowScene()],
  ['at the minimum time step', minimumStepScene()],
  ['at an exact slice time next to missing data', releaseOnNewestSlice()],
  ['with domain exits', escapeScene()],
  ['with a sheared affine', shearedScene()]
] as const)('interprets %s shader passes on CPU and checks every output', (_name, scene) => {
  expect(interpretFootprint(scene)).toEqual(computeFootprintReference(scene));
});

function createOriginProps(graph: GPUCommandGraph): GPUParticleFootprintProps {
  const props = createProps(graph);
  const words = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  props.originAttribution = {
    regionCount: 2,
    regionLabels: {
      id: 'labels',
      format: 'uint32',
      storage: {kind: 'buffer', values: words('labels', 12)},
      validity: words('label-validity', 12)
    }
  };
  props.output.originAttribution = {
    transitionCounts: words('transitions', 4),
    originRegionId: words('origin-ids', 3),
    status: {
      complete: words('attribution-complete', 1),
      unknownCount: words('unknown', 1),
      outOfDomainCount: words('out-of-domain', 1)
    }
  };
  return props;
}

const originRefusals: Refusal[] = [
  [
    'missing attribution input',
    props => {
      props.originAttribution = undefined;
    },
    /originAttribution and output\.originAttribution must be supplied together/
  ],
  [
    'missing attribution output',
    props => {
      props.output.originAttribution = undefined;
    },
    /originAttribution and output\.originAttribution must be supplied together/
  ],
  [
    'malformed attribution input',
    props => {
      Object.assign(props, {originAttribution: null});
    },
    /originAttribution must contain regionLabels and regionCount/
  ],
  [
    'oversized region count',
    props => {
      props.originAttribution!.regionCount = GPU_PARTICLE_FOOTPRINT_MAXIMUM_REGION_COUNT + 1;
    },
    /originAttribution\.regionCount must be an integer in \[1, 5792\]/
  ],
  [
    'malformed band',
    props => {
      Object.assign(props.originAttribution!, {regionLabels: null});
    },
    /originAttribution\.regionLabels must be a named uint32 buffer raster band/
  ],
  [
    'wrong band storage',
    props => {
      Object.assign(props.originAttribution!.regionLabels.storage, {kind: 'texture'});
    },
    /originAttribution\.regionLabels\.storage\.kind must be buffer/
  ],
  [
    'scaled band',
    props => {
      props.originAttribution!.regionLabels.scale = 2;
    },
    /originAttribution\.regionLabels\.scale and offset must be 1 and 0/
  ],
  [
    'invalid label no-data value',
    props => {
      props.originAttribution!.regionLabels.noDataValue = -1;
    },
    /originAttribution\.regionLabels\.noDataValue must be an integer in \[0, 4294967295\]/
  ],
  [
    'wrong label format',
    (props, graph) => {
      Object.assign(props.originAttribution!.regionLabels.storage, {
        values: createTransientView(graph, 'float-labels', 'float32', 12)
      });
    },
    /originAttribution\.regionLabels\.storage\.values must be packed, uint32-aligned uint32/
  ],
  [
    'short label band',
    (props, graph) => {
      props.originAttribution!.regionLabels.storage.values = createTransientView(
        graph,
        'short-labels',
        'uint32',
        11
      );
    },
    /originAttribution\.regionLabels\.storage\.values must have 12 rows/
  ],
  [
    'short label validity',
    (props, graph) => {
      props.originAttribution!.regionLabels.validity = createTransientView(
        graph,
        'short-label-validity',
        'uint32',
        11
      );
    },
    /originAttribution\.regionLabels\.validity must have 12 rows/
  ],
  [
    'malformed attribution output',
    props => {
      Object.assign(props.output, {originAttribution: null});
    },
    /output\.originAttribution must contain caller-owned attribution destinations/
  ],
  [
    'missing attribution status record',
    props => {
      Object.assign(props.output.originAttribution!, {status: undefined});
    },
    /output\.originAttribution\.status must contain the named one-row uint32 destinations/
  ],
  [
    'unsupported status',
    props => {
      const status = props.output.originAttribution!.status;
      Object.assign(status, {overflow: status.complete});
    },
    /output\.originAttribution\.status\.overflow has no writer/
  ],
  [
    'short matrix',
    (props, graph) => {
      props.output.originAttribution!.transitionCounts = createTransientView(
        graph,
        'short-matrix',
        'uint32',
        3
      );
    },
    /output\.originAttribution\.transitionCounts must have 4 rows/
  ],
  [
    'short origin labels',
    (props, graph) => {
      props.output.originAttribution!.originRegionId = createTransientView(
        graph,
        'short-origin-ids',
        'uint32',
        2
      );
    },
    /output\.originAttribution\.originRegionId must have 3 rows/
  ],
  [
    'non-scalar status',
    (props, graph) => {
      props.output.originAttribution!.status.outOfDomainCount = createTransientView(
        graph,
        'wide-exits',
        'uint32',
        2
      );
    },
    /output\.originAttribution\.status\.outOfDomainCount must have 1 rows/
  ],
  [
    'overlapping input and output',
    props => {
      const output = props.output.originAttribution!;
      props.release = {kind: 'cells', receptorCells: output.originRegionId!};
    },
    /outputs must not share buffers with inputs: output\.originAttribution\.originRegionId/
  ],
  [
    'overlapping output and footprint status',
    props => {
      props.output.originAttribution!.status.unknownCount = props.output.status.particleCount;
    },
    /output\.status\.particleCount.*output\.originAttribution\.status\.unknownCount.*logical byte ranges must not overlap/
  ]
];

it.each(originRefusals)('rejects attribution with %s at construction', (_name, mutate, message) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createOriginProps(graph);
    mutate(props, graph);
    expect(() => new GPUParticleFootprint(props)).toThrow(
      new RegExp(`^footprint ${message.source}`)
    );
  } finally {
    device.destroy();
  }
});

it('rejects disjoint aligned views on a buffer read and written by attribution publication', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createOriginProps(graph);
    const buffer = graph.createTransientBuffer({
      id: 'read-write-status',
      byteLength: 260,
      usage: Buffer.STORAGE
    });
    props.output.status.complete = graph.createDataView(buffer, {
      format: 'uint32',
      byteOffset: 0,
      length: 1
    });
    props.output.originAttribution!.status.unknownCount = graph.createDataView(buffer, {
      format: 'uint32',
      byteOffset: 256,
      length: 1
    });
    expect(() => new GPUParticleFootprint(props)).toThrow(
      /^footprint output\.originAttribution\.status\.unknownCount must not share a buffer with read-only output\.status\.complete in one dispatch$/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots attribution and declares bounded single-endpoint counting and publication', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createOriginProps(graph);
    const attribution = props.originAttribution!;
    const output = props.output.originAttribution!;
    const labels = attribution.regionLabels.storage.values;
    const validity = attribution.regionLabels.validity;
    const transitionCounts = output.transitionCounts;
    const complete = output.status.complete;
    const footprint = new GPUParticleFootprint(props);
    attribution.regionCount = 3;
    attribution.regionLabels.storage.values = createTransientView(
      graph,
      'replacement-labels',
      'uint32',
      12
    );
    attribution.regionLabels.validity = undefined;
    output.transitionCounts = createTransientView(graph, 'replacement-transitions', 'uint32', 9);
    output.status.complete = createTransientView(
      graph,
      'replacement-attribution-complete',
      'uint32',
      1
    );
    props.originAttribution = undefined;
    props.output.originAttribution = undefined;
    const nodes = footprint.getCommandNodes(graph);
    expect(nodes).toHaveLength(footprint.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.startsWith('footprint-origin-histogram-'))).toHaveLength(2);
    const integration = getWGSLKernelNodeRecord(graph, 'footprint-integrate')!;
    expect(integration.body).toMatch(/ENDPOINT_NO_RELEASE;\s+if \(!parametersAreValid/);
    expect(integration.body).toMatch(
      /if \(!velocityIsUsable\(velocity\)\)[\s\S]+if \(steps == MAXIMUM_STEPS\)/
    );
    const classification = getWGSLKernelNodeRecord(graph, 'footprint-attribute-origins')!;
    expect(classification.invocationCount).toBe(3);
    expect(classification.constants).toMatchObject({REGION_COUNT: 2, MATRIX_LENGTH: 4});
    expect(classification.bindings).toEqual(
      expect.arrayContaining([
        expect.objectContaining({name: 'endpoints', access: 'read_write'}),
        expect.objectContaining({name: 'regionLabels', view: labels}),
        expect.objectContaining({name: 'labelValidity', view: validity})
      ])
    );
    expect(classification.body).toContain('releaseLabel * REGION_COUNT + label');
    expect(classification.body).toContain('endpoints[particleSlot] = binKey');
    expect(classification.body).not.toContain('atomicAdd');
    const publish = getWGSLKernelNodeRecord(graph, 'footprint-publish-origins')!;
    expect(publish.invocationCount).toBe(4);
    expect(publish.bindings).toEqual(
      expect.arrayContaining([
        expect.objectContaining({name: 'transitionCounts', view: transitionCounts}),
        expect.objectContaining({name: 'complete', view: complete})
      ])
    );
  } finally {
    device.destroy();
  }
});

it('classifies hand-derived constant-flow endpoints with row-major release-to-origin transitions', () => {
  const {scene, labels} = constantFlowOriginScene();
  const missing = MISSING_ORIGIN_REGION;
  expect(computeFootprintOriginReference(scene, labels)).toEqual({
    transitionCounts: [0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    originRegionId: [0, 0, 2, 1, missing, missing, missing, missing, missing, missing, 2, missing],
    status: {unknownCount: 5, outOfDomainCount: 2, complete: 0}
  });
});

it('uses the closed-form backward rotation endpoint cell rather than the seed or forward endpoint', () => {
  const {scene, labels} = rotatingOriginScene();
  const angle = -0.16 * scene.maximumSteps * scene.timeStep;
  expect(Math.floor(16.5 + 8 * Math.cos(angle))).toBe(16);
  expect(Math.floor(16.5 + 8 * Math.sin(angle))).toBe(8);
  expect(computeFootprintOriginReference(scene, labels)).toEqual({
    transitionCounts: [0, 0, 0, 1, 0, 0, 0, 0, 0],
    originRegionId: [0],
    status: {unknownCount: 0, outOfDomainCount: 0, complete: 1}
  });
});
