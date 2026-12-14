// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUMPPIController,
  type GPUMPPIControllerProps
} from '../../../src/raster-analysis/cost-distance/mppi-controller/gpu-mppi-controller';
import {GPUMPPIControllerOperation} from '../../../src/raster-analysis/cost-distance/mppi-controller/gpu-mppi-controller-operation';
import {
  getGPUMPPIControllerParameterValues,
  GPU_MPPI_CONTROLLER_PARAMETER_LENGTH,
  type GPUMPPIControllerSettings
} from '../../../src/raster-analysis/cost-distance/mppi-controller/mppi-controller-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeMPPIReference,
  createMPPIObstacleCourse,
  createMPPISweepCase,
  getReferencePhiloxWords
} from './mppi-reference';

function makeProps(graph: GPUCommandGraph): GPUMPPIControllerProps {
  return {
    id: 'validation',
    grid: {width: 3, height: 3, affine: [1, 0, 0, 0, -1, 3], pixelInterpretation: 'area'},
    fieldMode: 'cost',
    field: {
      id: 'cost',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'field', 'float32', 9)},
      validity: createTransientView(graph, 'validity', 'uint32', 9)
    },
    stepCount: 2,
    rolloutCount: 257,
    controls: createTransientView(graph, 'controls', 'float32x2', 2),
    parameters: createTransientView(
      graph,
      'settings',
      'uint32',
      GPU_MPPI_CONTROLLER_PARAMETER_LENGTH
    ),
    output: {
      controls: createTransientView(graph, 'next-controls', 'float32x2', 2),
      weights: createTransientView(graph, 'weights', 'float32', 257),
      effectiveSupport: createTransientView(graph, 'support', 'float32', 1),
      trajectories: createTransientView(graph, 'trajectories', 'float32x2', 257 * 3),
      status: {
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        invalidCount: createTransientView(graph, 'invalid', 'uint32', 1),
        approximation: createTransientView(graph, 'approximation', 'uint32', 1)
      }
    }
  };
}

it('packs float words at the destination offset and preserves high seed bits and surrounding words', () => {
  const store = new Uint32Array(17).fill(0xffffffff);
  const destination = store.subarray(1, 16);
  const {settings} = createMPPIObstacleCourse();
  expect(getGPUMPPIControllerParameterValues(settings, destination)).toBe(destination);
  expect(Array.from(new Float32Array(store.buffer, 4, 12))).toEqual([
    11.25, 4.375, 20.5, 5.375, 0.75, 2.5, 1.25, 4, 0.75, 0.375, 0.25, 1
  ]);
  expect(Array.from(store.subarray(13, 15))).toEqual([0xf1e2d3c4, 0x89abcdef]);
  expect([store[0], store[15], store[16]]).toEqual(Array(3).fill(0xffffffff));
  expect(() => getGPUMPPIControllerParameterValues(settings, new Uint32Array(13))).toThrow(
    /^mppi-controller destination must contain at least 14 uint32 words/
  );
});

it.each<[Partial<GPUMPPIControllerSettings>, string]>([
  [{initialPosition: [Infinity, 1]}, 'initialPosition[0]'],
  [{initialPosition: [1, NaN]}, 'initialPosition[1]'],
  [{goalPosition: [Infinity, 1]}, 'goalPosition[0]'],
  [{goalPosition: [1, NaN]}, 'goalPosition[1]'],
  [{timeStep: 0}, 'timeStep'],
  [{maximumVelocity: 1e7}, 'maximumVelocity'],
  [{noiseStandardDeviation: 1e-12}, 'noiseStandardDeviation'],
  [{temperature: 0}, 'temperature'],
  [{fieldWeight: -1}, 'fieldWeight'],
  [{goalWeight: -1}, 'goalWeight'],
  [{minimumClearance: -1}, 'minimumClearance'],
  [{preferredClearance: 0}, 'preferredClearance'],
  [{seed: 2 ** 32}, 'seed'],
  [{scenario: 0.5}, 'scenario']
])('rejects an invalid parameter setting %j (%s)', (change, name) => {
  expect(() =>
    getGPUMPPIControllerParameterValues({...createMPPIObstacleCourse().settings, ...change})
  ).toThrow(`mppi-controller ${name} must`);
});

type ConstructionChange = (props: GPUMPPIControllerProps, graph: GPUCommandGraph) => void;
it.each<[string, ConstructionChange, RegExp]>([
  [
    'step budget',
    props => {
      props.stepCount = 129;
    },
    /^validation stepCount.*128/
  ],
  [
    'rollout budget',
    props => {
      props.rolloutCount = 8193;
    },
    /^validation rolloutCount.*8192/
  ],
  [
    'grid width',
    props => {
      props.grid.width = 0;
    },
    /^validation grid.width.*1048576/
  ],
  [
    'grid height',
    props => {
      props.grid.height = 1048577;
    },
    /^validation grid.height.*1048576/
  ],
  [
    'cell count',
    props => {
      props.grid.width = 65536;
      props.grid.height = 65536;
    },
    /^validation grid cell count.*4294967295/
  ],
  [
    'point pixels',
    props => {
      props.grid.pixelInterpretation = 'point';
    },
    /^validation grid.pixelInterpretation.*area/
  ],
  [
    'geographic coordinates',
    props => {
      props.spatialContext = {coordinateSpace: 'longitude-latitude', metric: 'great-circle'};
    },
    /^validation does not support longitude-latitude coordinates/
  ],
  [
    'geographic grid',
    props => {
      props.grid.coordinateReferenceSystem = {authority: 'EPSG:4326'};
    },
    /^validation grid.coordinateReferenceSystem.*planar linear/
  ],
  [
    'contradictory projected frame',
    props => {
      props.grid.coordinateReferenceSystem = {authority: 'EPSG:3857'};
      props.spatialContext = {
        coordinateSpace: 'planar',
        metric: 'native',
        units: 'meters',
        frame: {id: 'utm', kind: 'crs', crs: 'EPSG:32633'}
      };
    },
    /^validation grid.coordinateReferenceSystem authority must match spatialContext.frame.crs/
  ],
  [
    'singular affine',
    props => {
      props.grid.affine = [1, 1, 0, 1, 1, 0];
    },
    /^validation grid.affine.*nonsingular/
  ],
  [
    'overflowed origin',
    props => {
      props.grid.affine = [1, 0, 1e45, 0, 1, 0];
    },
    /^validation grid.affine\[2\].*finite number/
  ],
  [
    'field mode',
    props => {
      props.fieldMode = 'other' as 'cost';
    },
    /^validation fieldMode.*cost.*distance/
  ],
  [
    'field format',
    props => {
      props.field.format = 'uint32' as 'float32';
    },
    /^validation field must be a float32 buffer band/
  ],
  [
    'field identifier',
    props => {
      props.field.id = '';
    },
    /^validation field.id must be a nonempty string/
  ],
  [
    'calibration scale',
    props => {
      props.field.scale = Infinity;
    },
    /^validation field.scale.*finite number/
  ],
  [
    'calibration offset',
    props => {
      props.field.offset = Infinity;
    },
    /^validation field.offset.*finite number/
  ],
  [
    'raw no-data',
    props => {
      props.field.noDataValue = 1e45;
    },
    /^validation field.noDataValue.*float32/
  ],
  [
    'runtime format',
    (props, graph) => {
      props.parameters = createTransientView(
        graph,
        'wrong-format',
        'float32',
        14
      ) as unknown as GraphDataView<'uint32'>;
    },
    /^validation parameters.*uint32 GPU data/
  ],
  [
    'control size',
    (props, graph) => {
      props.controls = createTransientView(graph, 'short', 'float32x2', 1);
    },
    /^validation controls must have 2 rows/
  ],
  [
    'trajectory size',
    (props, graph) => {
      props.output.trajectories = createTransientView(graph, 'short', 'float32x2', 5);
    },
    /^validation output.trajectories must have 771 rows/
  ],
  [
    'status size',
    (props, graph) => {
      props.output.status.complete = createTransientView(graph, 'long', 'uint32', 2);
    },
    /^validation output.status.complete must have 1 rows/
  ],
  [
    'unsupported status',
    props => {
      Object.assign(props.output.status, {converged: props.output.status.complete});
    },
    /^validation output.status.converged.*complete.*invalidCount.*approximation/
  ],
  [
    'output shares input',
    props => {
      props.output.controls = props.controls;
    },
    /^validation.*output.controls.*controls/
  ],
  [
    'overlapping outputs',
    props => {
      props.output.status.approximation = props.output.status.complete;
    },
    /^validation.*output.status.(?:approximation|complete).*overlap/
  ]
])('refuses %s during construction', (_, change, message) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    change(props, graph);
    expect(() => new GPUMPPIController(props)).toThrow(message);
  } finally {
    device.destroy();
  }
});

it('snapshots nested graph ports and bounds each recording to its declared command budget', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const controller = new GPUMPPIController(props);
    props.stepCount = 31;
    props.grid.width = 20;
    props.field.storage.values = createTransientView(graph, 'replacement-field', 'float32', 2);
    props.output.trajectories = undefined;
    props.output.status.complete = createTransientView(graph, 'replacement-status', 'uint32', 2);
    const nodes = controller.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(controller.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id === 'validation-sum-contributions')).toBe(true);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const rollout = kernels.find(kernel => kernel.id.includes('validation-integrate'))!;
    expect(rollout.constants).toMatchObject({STEP_COUNT: 2, ROLLOUT_COUNT: 257, GRID_WIDTH: 3});
    expect(getStorageBindingCount(rollout.source)).toBe(8);
    expect(rollout.source).toContain('isSweepPassable(anchor, pixel, nextPixel, minimumClearance)');
    expect(rollout.source).toContain('proposals[controlIndex] = proposed.x');
    expect(rollout.source).toContain('trajectories[positionIndex + 1u] = missing');
    expect(rollout.source).toContain(
      'counterRandomNormal(CounterRandomKey(seed, scenario, index, step, VELOCITY_Y_DRAW))'
    );
    const contributions = kernels.find(kernel =>
      kernel.id.includes('validation-weight-contributions')
    )!;
    expect(contributions.source).toContain(
      'decodeOrderedKey(minimumScore[minimumScoreOffset]) - decodeOrderedKey(scoreKey)'
    );
  } finally {
    device.destroy();
  }
});

it('declares the operation output shapes and rejects an output named like its input value', () => {
  const input = createMPPIObstacleCourse();
  const props = {
    id: 'operation',
    grid: input.grid,
    fieldMode: input.mode,
    field: {
      id: 'field',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: 'map'}
    },
    controls: 'nominal',
    parameters: 'settings',
    stepCount: 5,
    rolloutCount: 257,
    output: {
      controls: 'updated',
      weights: 'weights',
      effectiveSupport: 'support',
      trajectories: 'paths',
      status: {complete: 'complete', invalidCount: 'invalid', approximation: 'approximation'}
    }
  };
  const operation = new GPUMPPIControllerOperation(props);
  expect(operation.id).toBe('operation');
  expect(operation.outputs['updatedControls']).toEqual({
    value: 'updated',
    format: 'float32x2',
    length: 5
  });
  expect(operation.outputs['trajectories']).toEqual({
    value: 'paths',
    format: 'float32x2',
    length: 1542
  });
  expect(
    () => new GPUMPPIControllerOperation({...props, output: {...props.output, controls: 'nominal'}})
  ).toThrow(/^operation outputs.updatedControls.*nominal/);
  expect(() => new GPUMPPIControllerOperation({...props, stepCount: 129, rolloutCount: 1})).toThrow(
    /^operation stepCount.*128/
  );
  expect(() => new GPUMPPIControllerOperation({...props, rolloutCount: 8193})).toThrow(
    /^operation rolloutCount.*8192/
  );
});

it('reproduces the Philox4x32-10 zero-counter known-answer vector', () => {
  expect(getReferencePhiloxWords([0n, 0n, 0n, 0n], [0n, 0n])).toEqual([
    0x6627e8d5n,
    0xe169c58dn,
    0xbc57ac4cn,
    0x9b00dbd8n
  ]);
});

it('combines the proposal correction and running cost independently of the softmax implementation', () => {
  const input = createMPPISweepCase();
  input.controls = Float32Array.of(1, 0);
  input.values.fill(0);
  input.values[7] = 1;
  input.rolloutCount = 2;
  input.settings = {
    ...input.settings,
    timeStep: 1,
    noiseStandardDeviation: 1,
    temperature: 1,
    goalWeight: 0
  };
  const result = computeMPPIReference(input, (rollout, _step, component) =>
    component === 0 ? rollout : 0
  );
  const favored = 1 / (1 + Math.exp(-2));
  expect(result.weights[0]).toBeCloseTo(favored, 12);
  expect(result.weights[1]).toBeCloseTo(1 - favored, 12);
  expect(result.controls[0]).toBeCloseTo(2 - favored, 12);
  expect(result.effectiveSupport).toBeCloseTo(1 / (favored ** 2 + (1 - favored) ** 2), 12);
});

it('clips the mean of raw proposals after weighting and clips each command for dynamics', () => {
  const input = createMPPISweepCase();
  input.controls = Float32Array.of(0, 0);
  input.rolloutCount = 2;
  input.settings = {
    ...input.settings,
    initialPosition: [1.5, 1.5],
    timeStep: 1,
    maximumVelocity: 1,
    noiseStandardDeviation: 1,
    goalWeight: 0,
    fieldWeight: 0
  };
  const result = computeMPPIReference(input, (rollout, _step, component) =>
    rollout === 0 && component === 0 ? 2 : 0
  );
  expect(Array.from(result.weights)).toEqual([0.5, 0.5]);
  expect(Array.from(result.controls)).toEqual([1, 0]);
  expect(Array.from(result.trajectories)).toEqual([1.5, 1.5, 2.5, 1.5, 1.5, 1.5, 1.5, 1.5]);
});

it('checks clipped trajectories, large common energies and obstacles between free endpoints', () => {
  const input = createMPPISweepCase();
  const first = computeMPPIReference(input);
  expect(Array.from(first.trajectories.slice(0, 4))).toEqual([0.5, 1.5, 3.5, 1.5]);
  expect(Array.from(first.controls)).toEqual([4, 0]);
  expect(Array.from(first.weights)).toEqual([0.25, 0.25, 0.25, 0.25]);
  expect(first.effectiveSupport).toBe(4);
  input.validity[7] = 0;
  const blocked = computeMPPIReference(input);
  expect(blocked.invalidCount).toBe(4);
  expect(Array.from(blocked.weights)).toEqual([0, 0, 0, 0]);
  expect(Array.from(blocked.trajectories.slice(0, 4))).toEqual([0.5, 1.5, NaN, NaN]);
  expect(Array.from(blocked.controls)).toEqual([NaN, NaN]);
  expect(blocked.effectiveSupport).toBe(0);
});

it('rejects a segment touching a blocked pixel at a corner', () => {
  const input = createMPPISweepCase();
  input.controls = Float32Array.of(1, 1);
  input.settings = {...input.settings, initialPosition: [0.5, 0.5], timeStep: 1};
  input.validity[1] = 0;
  const result = computeMPPIReference(input);
  expect(result.invalidCount).toBe(input.rolloutCount);
  expect(Array.from(result.trajectories.slice(0, 4))).toEqual([0.5, 0.5, NaN, NaN]);
});

it('rejects a step beyond the sweep budget even if the whole segment is free', () => {
  const input = createMPPISweepCase();
  input.settings = {...input.settings, timeStep: 1.0625};
  const result = computeMPPIReference(input);
  // The clipped velocity is four, so the endpoint is x = 4.75 inside the five-column grid.
  expect(result.invalidCount).toBe(input.rolloutCount);
  expect(Array.from(result.trajectories.slice(0, 4))).toEqual([0.5, 1.5, NaN, NaN]);
});
