// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPUPhysarumNetwork,
  type GPUPhysarumNetworkProps
} from '../../../src/raster-analysis/physarum-network/gpu-physarum-network';
import {PHYSARUM_CONTROL_WORD_COUNT} from '../../../src/raster-analysis/physarum-network/physarum-network-kernels';
import {
  getGPUPhysarumNetworkParameterValues,
  getGPUPhysarumNetworkUint32ParameterValues,
  type GPUPhysarumNetworkSettings
} from '../../../src/raster-analysis/physarum-network/physarum-network-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  advancePhysarumOnCPU,
  createPhysarumNoDataScene,
  createPhysarumTestScene,
  createPhysarumTieScene,
  createPhysarumUniformAttractorScene,
  PHYSARUM_BLOCKED_HEADING,
  PHYSARUM_TEST_SETTINGS,
  type PhysarumCPUState,
  type PhysarumScene
} from './physarum-network-oracle';

let serial = 0;
function createFixture(width = 13, height = 11) {
  const cellCount = width * height;
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'physarum-test'});
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `fixture-${serial++}`, format, length);
  const props: GPUPhysarumNetworkProps = {
    grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    maximumSteps: 2,
    parameters: view('float32', 7),
    uint32Parameters: view('uint32', 2),
    mask: view('uint32', cellCount),
    attractor: {
      id: 'attractor',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    },
    state: {
      positions: view('float32x2', 5),
      headings: view('float32', 5),
      trail: {
        id: 'trail',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', cellCount)},
        validity: view('uint32', cellCount)
      },
      step: view('uint32', 1)
    },
    output: {
      validity: view('uint32', cellCount),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

describe('GPUPhysarumNetwork construction', () => {
  it('rejects invalid dimensions, count budgets and spatial contexts by name', () => {
    const {props, view} = createFixture();
    for (const [change, message] of [
      [{grid: {...props.grid, width: 0}}, 'grid.width must be an integer in [1, 65535]'],
      [{grid: {...props.grid, height: 65536}}, 'grid.height must be an integer in [1, 65535]'],
      [
        {grid: {...props.grid, width: 8192, height: 4097}},
        'grid.width * grid.height must be at most 33554432'
      ],
      [
        {grid: {...props.grid, affine: [Infinity, 0, 0, 0, 1, 0]}},
        'grid affine must be six finite values'
      ],
      [{maximumSteps: 65}, 'maximumSteps must be an integer in [0, 64]'],
      [
        {state: {...props.state, positions: view('float32x2', 0)}},
        'state.positions rows must be an integer in [1, 1000000]'
      ],
      [
        {state: {...props.state, positions: view('float32x2', 1000001)}},
        'state.positions rows must be an integer in [1, 1000000]'
      ],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        'does not support longitude-latitude coordinates'
      ]
    ] satisfies [Partial<GPUPhysarumNetworkProps>, string][]) {
      expect(() => new GPUPhysarumNetwork({...props, ...change})).toThrow(
        `physarum-network ${message}`
      );
    }
  });

  it('rejects mismatched formats, packing shapes, and band metadata by port', () => {
    const {props, view} = createFixture();
    const {state, output} = props;
    for (const [change, message] of [
      [{parameters: view('float32', 6)}, 'parameters must have 7 rows'],
      [{uint32Parameters: view('uint32', 3)}, 'uint32Parameters must have 2 rows'],
      [{mask: view('uint32', 142)}, 'mask must have 143 rows'],
      [{state: {...state, headings: view('float32', 4)}}, 'state.headings must have 5 rows'],
      [{state: {...state, step: view('uint32', 2)}}, 'state.step must have 1 rows'],
      [
        {state: {...state, trail: {...state.trail, id: ''}}},
        'state.trail band requires an identifier'
      ],
      [
        {state: {...state, trail: {...state.trail, format: 'uint32' as never}}},
        'state.trail must be a buffer-backed float32 raster band'
      ],
      [
        {state: {...state, trail: {...state.trail, offset: 1}}},
        'state.trail scale, offset and noDataValue must be omitted'
      ],
      [
        {state: {...state, trail: {...state.trail, validity: view('uint32', 1)}}},
        'state.trail.validity must have 143 rows'
      ],
      [
        {
          state: {
            ...state,
            trail: {...state.trail, storage: {kind: 'buffer', values: view('float32', 144)}}
          }
        },
        'state.trail.storage.values must have 143 rows'
      ],
      [
        {attractor: {...props.attractor!, scale: Infinity}},
        'attractor scale and offset must be finite'
      ],
      [
        {attractor: {...props.attractor!, offset: Number.MAX_VALUE}},
        'attractor.offset must fit in a finite float32'
      ],
      [
        {attractor: {...props.attractor!, noDataValue: Infinity}},
        'attractor.noDataValue must fit in a finite float32 or be NaN'
      ],
      [{output: {...output, validity: view('uint32', 1)}}, 'output.validity must have 143 rows'],
      [
        {output: {...output, status: {...output.status, invalidCount: view('uint32', 2)}}},
        'output.status.invalidCount must have 1 rows'
      ]
    ] satisfies [Partial<GPUPhysarumNetworkProps>, string][]) {
      expect(() => new GPUPhysarumNetwork({...props, ...change})).toThrow(
        `physarum-network ${message}`
      );
    }
    expect(() => new GPUPhysarumNetwork({...props, mask: view('float32', 143) as never})).toThrow(
      /physarum-network mask.*uint32/
    );
    expect(
      () =>
        new GPUPhysarumNetwork({
          ...props,
          output: {
            ...output,
            status: {...output.status, complete: view('uint32', 1)} as typeof output.status
          }
        })
    ).toThrow(/physarum-network output.status.complete must be omitted/);
    expect(
      () =>
        new GPUPhysarumNetwork({
          ...props,
          output: {...output, status: {...output.status, invalidCount: undefined as never}}
        })
    ).toThrow(/physarum-network output.status.invalidCount must contain exactly 1 uint32 rows/);
  });

  it('rejects hidden and inherited unsupported status certificates without reading them', () => {
    const {props, view} = createFixture();
    const {output} = props;
    const completeView = view('uint32', 1);
    const hidden = Object.defineProperty({...output.status}, 'complete', {value: completeView});
    let getterCalls = 0;
    const prototype = Object.defineProperty({}, 'complete', {
      get() {
        getterCalls++;
        return completeView;
      }
    });
    const inherited = Object.setPrototypeOf({...output.status}, prototype);
    for (const status of [hidden, inherited]) {
      expect(() => new GPUPhysarumNetwork({...props, output: {...output, status}})).toThrow(
        'physarum-network output.status.complete must be omitted'
      );
    }
    expect(getterCalls).toBe(0);
  });

  it('rejects missing nested props with the custom contributor ID and expected shape', () => {
    const {props} = createFixture();
    for (const [change, message] of [
      [{grid: undefined as never}, 'grid must be an object'],
      [
        {grid: {...props.grid, affine: undefined as never}},
        'grid affine must be six finite values'
      ],
      [{state: undefined as never}, 'state must be an object'],
      [{state: {...props.state, trail: undefined as never}}, 'state.trail must be an object'],
      [
        {state: {...props.state, trail: {...props.state.trail, storage: undefined as never}}},
        'state.trail.storage must be an object'
      ],
      [{output: undefined as never}, 'output must be an object'],
      [{output: {...props.output, status: undefined as never}}, 'output.status must be an object']
    ] satisfies [Partial<GPUPhysarumNetworkProps>, string][]) {
      expect(() => new GPUPhysarumNetwork({...props, ...change, id: 'review-physarum'})).toThrow(
        `review-physarum ${message}`
      );
    }
  });

  it('rejects writable aliases and foreign graph views', () => {
    const {props} = createFixture();
    expect(() => new GPUPhysarumNetwork({...props, mask: props.output.validity})).toThrow(
      /physarum-network.*output.validity conflicts with mask/
    );
    expect(
      () =>
        new GPUPhysarumNetwork({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, invalidCount: props.state.step}
          }
        })
    ).toThrow(/physarum-network.*must not overlap/);
    expect(() => new GPUPhysarumNetwork(props).getCommandNodes(createFixture().graph)).toThrow(
      /physarum-network.*target graph/
    );
  });

  it('snapshots nested props, bounds the graph and declares WGSL for the maximal binding route', () => {
    const {graph, props, view} = createFixture();
    const contributor = new GPUPhysarumNetwork(props);
    props.grid.width = 1;
    props.maximumSteps = 0;
    props.state.trail.storage.values = view('float32', 1);
    props.attractor!.validity = undefined;
    props.output.status.iterationCount = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(14);
    expect(nodes.filter(node => node.condition?.source === 'gpu')).toHaveLength(10);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const agents = kernels.find(kernel => kernel.id.endsWith('step-0-agents'))!;
    const diffuse = kernels.find(kernel => kernel.id.endsWith('step-0-diffuse'))!;
    const decay = kernels.find(kernel => kernel.id.endsWith('step-0-decay'))!;
    expect(agents.constants['WIDTH']).toBe(13);
    expect(getStorageBindingCount(agents.source)).toBe(8);
    expect(agents.source).toContain('atomicAdd(&deposits');
    expect(agents.source).toContain('philox4x32(randomCounter, randomKey)');
    expect(agents.source).toContain('clamp(reduced, -TRIGONOMETRY_LIMIT, TRIGONOMETRY_LIMIT)');
    expect(agents.source).toContain('vec2<f32>(cos(bounded), sin(bounded))');
    expect(diffuse.source).toContain('@workgroup_size(8, 8)');
    expect(decay.source).toContain('trail[trailOffset + index] = getQuietNaN(index);');
    expect(decay.source).not.toMatch(/bitcast<f32>\(0x7fc00000u\)/);
    for (const kernel of kernels) {
      expect(() => new WgslReflect(kernel.source), kernel.id).not.toThrow();
    }
    const zero = createFixture();
    const noSteps = new GPUPhysarumNetwork({...zero.props, maximumSteps: 0});
    expect(noSteps.getCommandNodes(zero.graph)).toHaveLength(noSteps.estimatedCommandNodeCount);
    expect(noSteps.estimatedCommandNodeCount).toBe(2);
  });

  it('packs and bounds each per-encoding setting', () => {
    const target = new Float32Array(8).fill(99);
    expect(
      getGPUPhysarumNetworkParameterValues(
        {
          sensorDistance: 2,
          sensorAngle: 1,
          rotationAngle: 0.5,
          stepDistance: 0.25,
          depositAmount: 0.1,
          decay: 0.5,
          attractorWeight: 10
        },
        target
      )
    ).toBe(target);
    expect([...target]).toEqual([2, 1, 0.5, 0.25, 26, 0.5, 10, 99]);
    for (const [name, value] of [
      ['sensorDistance', 129],
      ['sensorAngle', 4],
      ['rotationAngle', -1],
      ['stepDistance', 2],
      ['depositAmount', 17],
      ['decay', 1.5],
      ['attractorWeight', 1025]
    ]) {
      expect(() => getGPUPhysarumNetworkParameterValues({[name]: value})).toThrow(
        `physarum-network ${name} must be in [0,`
      );
    }
    expect(() => getGPUPhysarumNetworkParameterValues({decay: NaN})).toThrow(
      /physarum-network decay.*finite/
    );
    expect(() => getGPUPhysarumNetworkParameterValues({}, new Float32Array(6))).toThrow(
      /physarum-network target.*7 float32/
    );
    expect([
      ...getGPUPhysarumNetworkUint32ParameterValues({stepCount: 7, seed: 0xffffffff})
    ]).toEqual([7, 0xffffffff]);
    expect(() => getGPUPhysarumNetworkUint32ParameterValues({stepCount: -1})).toThrow(
      /physarum-network stepCount.*4294967295/
    );
    expect(() =>
      getGPUPhysarumNetworkUint32ParameterValues({stepCount: 1, seed: 0x100000000})
    ).toThrow(/physarum-network seed.*4294967295/);
    expect(() =>
      getGPUPhysarumNetworkUint32ParameterValues({stepCount: 1}, new Uint32Array(1))
    ).toThrow(/physarum-network target.*2 uint32/);
  });
});

/** Isolate one agent's steering and movement against a fixed trail and passable domain. */
function runAgentKernel(
  scene: Pick<PhysarumScene, 'width' | 'height' | 'attractor'>,
  initial: PhysarumCPUState,
  settings: GPUPhysarumNetworkSettings,
  stepCount = 1
): Float32Array {
  const {graph, props, view} = createFixture(scene.width, scene.height);
  props.state.positions = view('float32x2', 1);
  props.state.headings = view('float32', 1);
  if (!scene.attractor) props.attractor = undefined;
  const nodes = new GPUPhysarumNetwork(props).getCommandNodes(graph);
  const kernel = getGPUCommandNodeKernelSources(nodes).find(candidate =>
    candidate.id.endsWith('step-0-agents')
  )!;
  // WgslExec omits phony assignments used to keep the generated bindings live.
  const source = kernel.source.replace(/^\s*_ = [^;]+;$/gm, '');
  const positions = initial.positions.slice();
  const values: Record<string, Float32Array | Uint32Array> = {
    positions,
    headings: initial.headings.slice(),
    trail: initial.trail,
    domain: new Uint32Array(initial.trail.length).fill(1),
    deposits: new Uint32Array(initial.trail.length),
    parameters: getGPUPhysarumNetworkParameterValues(settings),
    control: new Uint32Array(PHYSARUM_CONTROL_WORD_COUNT)
  };
  if (scene.attractor) values['attractor'] = scene.attractor.values;
  const bindings = Object.fromEntries(
    new WgslReflect(kernel.source).storage.map(binding => [binding.binding, values[binding.name]])
  );
  const execution = new WgslExec(new WgslParser().parse(source));
  for (let step = 0; step < stepCount; step++) {
    execution.dispatchWorkgroups('main', 1, {0: bindings}, {constants: kernel.constants});
  }
  return positions;
}

it('preserves a one-unit trail difference under a uniform attractor in the agent kernel', () => {
  const {scene, initial, settings} = createPhysarumUniformAttractorScene();
  const unbiased = runAgentKernel({width: scene.width, height: scene.height}, initial, settings);
  expect(unbiased).toEqual(Float32Array.of(2.5, 3.25));
  expect(runAgentKernel(scene, initial, settings)).toEqual(unbiased);
});

it('rounds movement at the stored float32 coordinate with round-to-nearest', () => {
  const scene = {width: 32771, height: 1};
  const initial = {
    positions: Float32Array.of(32768.5, 0.5),
    headings: Float32Array.of(0),
    trail: new Float32Array(scene.width),
    step: 0
  };
  const settings = {sensorDistance: 0, rotationAngle: 0, depositAmount: 0};
  const stepCount = 4;
  const stationary = runAgentKernel(
    scene,
    initial,
    {...settings, stepDistance: 1 / 1024},
    stepCount
  );
  expect(stationary).toEqual(initial.positions);
  const moved = runAgentKernel(scene, initial, {...settings, stepDistance: 1 / 256}, stepCount);
  expect(moved).toEqual(Float32Array.of(initial.positions[0] + stepCount / 256, 0.5));
});

describe('Physarum CPU oracle', () => {
  it('adds all collocated deposits before the 3×3 mean and removes decay afterwards', () => {
    const result = advancePhysarumOnCPU(
      {width: 3, height: 3},
      {
        positions: new Float32Array(18).fill(1.5),
        headings: new Float32Array(9),
        trail: new Float32Array(9),
        step: 0
      },
      {stepDistance: 0, rotationAngle: 0, depositAmount: 0.5, decay: 0.5},
      1
    );
    expect([...result.state.trail]).toEqual(Array<number>(9).fill(0.25));
    expect(result.state.trail.reduce((sum, value) => sum + value)).toBe(2.25);
  });

  it('retains unavailable boundary shares and skips agents outside the domain', () => {
    const result = advancePhysarumOnCPU(
      {width: 3, height: 1, mask: new Uint32Array([1, 1, 0])},
      {
        positions: new Float32Array([0.5, 0.5, 2.5, 0.5]),
        headings: new Float32Array(2),
        trail: new Float32Array(3),
        step: 9
      },
      {stepDistance: 0, rotationAngle: 0, depositAmount: 9, decay: 0},
      1
    );
    expect([...result.state.trail]).toEqual([8, 1, NaN]);
    expect([...result.validity]).toEqual([1, 1, 0]);
    expect(result.invalidCount).toBe(1);
    expect(result.state.step).toBe(10);
  });

  it('turns toward a valid side sensor, rejects a corner crossing and uses seeded blocked headings', () => {
    const {scene, initial} = createPhysarumTestScene();
    const first = advancePhysarumOnCPU(scene, initial, PHYSARUM_TEST_SETTINGS, 1, 17);
    const repeat = advancePhysarumOnCPU(scene, initial, PHYSARUM_TEST_SETTINGS, 1, 17);
    const changed = advancePhysarumOnCPU(scene, initial, PHYSARUM_TEST_SETTINGS, 1, 18);
    expect([...first.state.positions]).toEqual([
      2.25, 3.25, 10.75, 8.75, 12.5, 10.5, 3.5, 3.5, 5.25, 6.5
    ]);
    expect(first.state.headings[0]).toBe(Math.fround(Math.PI / 2));
    expect(first.state.headings[1]).toBe(PHYSARUM_BLOCKED_HEADING);
    expect(first.state.headings).toEqual(repeat.state.headings);
    expect(first.state.headings[1]).not.toBe(changed.state.headings[1]);
    expect(first.invalidCount).toBe(2);
  });

  it.each([
    {blockedSensorRow: 0, expectedRow: 3, heading: Math.PI / 2},
    {blockedSensorRow: 4, expectedRow: 1, heading: (3 * Math.PI) / 2}
  ])('turns toward the side tied with forward when sensor row $blockedSensorRow is blocked', ({
    blockedSensorRow,
    expectedRow,
    heading
  }) => {
    const {scene, initial} = createPhysarumTieScene(blockedSensorRow);
    const {state} = advancePhysarumOnCPU(scene, initial, PHYSARUM_TEST_SETTINGS, 1);
    expect(Array.from(state.positions, Math.floor)).toEqual([2, expectedRow]);
    expect(state.headings[0]).toBeCloseTo(heading, 6);
  });

  it('excludes the float32 attractor sentinel before applying an offset', () => {
    const {scene, initial} = createPhysarumNoDataScene();
    const {state} = advancePhysarumOnCPU(scene, initial, PHYSARUM_TEST_SETTINGS, 1);
    expect(state.headings[0]).toBe(0);
    expect(Array.from(state.positions, Math.floor)).toEqual([3, 2]);
  });
  it('keeps the Philox schedule when steps are split across submissions', () => {
    const scene = {width: 1, height: 1};
    const initial = {
      positions: Float32Array.of(0.5, 0.5),
      headings: Float32Array.of(0),
      trail: Float32Array.of(0),
      step: 0xffffffff
    };
    const settings = {sensorDistance: 0, stepDistance: 1, decay: 0};
    const whole = advancePhysarumOnCPU(scene, initial, settings, 3, 23);
    const first = advancePhysarumOnCPU(scene, initial, settings, 1, 23);
    const remaining = advancePhysarumOnCPU(scene, first.state, settings, 2, 23);
    expect(remaining.state).toEqual(whole.state);
    expect(whole.state.trail).toEqual(Float32Array.of(3));
    expect(whole.state.positions).toEqual(initial.positions);
    expect(whole.state.step).toBe(2);
  });
});
