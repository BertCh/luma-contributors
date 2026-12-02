// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '@luma-contributors/analysis/analysis-core';
import {expect, it} from 'vitest';
import {
  GPUReactionDiffusion,
  type GPUReactionDiffusionProps
} from '../../../src/raster-analysis/reaction-diffusion/gpu-reaction-diffusion';
import {
  createGPUReactionDiffusionInitialState,
  getGPUReactionDiffusionParameterValues,
  GPU_REACTION_DIFFUSION_MAXIMUM_STEP_COUNT,
  GPU_REACTION_DIFFUSION_PARAMETER_LENGTH
} from '../../../src/raster-analysis/reaction-diffusion/reaction-diffusion-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createSpotInitialState,
  SPOT_GRID,
  SPOT_SETTINGS,
  SPOT_STEP_COUNT
} from './reaction-diffusion-fixture';
import {measureSpots, stepReactionDiffusionReference} from './reaction-diffusion-oracle';

const DEFAULT_ID = 'reaction-diffusion';

function makeProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `caller-${serial++}`, format, length);
  const rateRaster = {
    feed: {
      id: 'feed',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('float32', 6)}
    },
    kill: {
      id: 'kill',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('float32', 6)}
    }
  };
  const props = {
    grid: {
      width: 3,
      height: 2,
      affine: [1, 0, 0, 0, -1, 0] as const,
      pixelInterpretation: 'area' as const
    },
    state: view('float32x2', 6),
    parameters: view('float32', GPU_REACTION_DIFFUSION_PARAMETER_LENGTH),
    mask: view('uint32', 6),
    maximumTimeStep: 1,
    maximumDiffusivity: 0.25,
    boundary: 'periodic' as const,
    stepCount: 3,
    rateRaster,
    output: {
      alternate: view('float32x2', 6),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        iterationCount: view('uint32', 1)
      }
    }
  } satisfies GPUReactionDiffusionProps;
  return {props, graph, view};
}

it('validates grid geometry, modes, explicit stability, and the step budget at construction', () => {
  const {props} = makeProps();
  const refuse = (change: Partial<GPUReactionDiffusionProps>, message: string) => {
    expect(() => new GPUReactionDiffusion({...props, ...change})).toThrow(
      `${DEFAULT_ID} ${message}`
    );
  };
  expect(() => new GPUReactionDiffusion(props)).not.toThrow(); // Exact diffusion CFL boundary.
  refuse({grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers');
  refuse(
    {grid: {...props.grid, width: 2 ** 24}},
    'grid cell count must be an integer in [1, 16777216]'
  );
  refuse(
    {grid: {...props.grid, affine: [1, 0, Infinity, 0, 1, 0]}},
    'grid affine must be six finite values'
  );
  refuse(
    {grid: {...props.grid, affine: [1, 0.1, 0, 0, 1, 0]}},
    'grid.affine must have orthogonal pixel axes'
  );
  refuse(
    {grid: {...props.grid, affine: [0, 0, 0, 0, 1, 0]}},
    'grid.affine pixel-axis lengths must be positive'
  );
  refuse(
    {grid: {...props.grid, affine: [1e-20, 0, 0, 0, 1, 0]}},
    'grid.affine inverse squared column spacing'
  );
  refuse(
    {grid: {...props.grid, pixelInterpretation: 'bad' as 'area'}},
    'grid.pixelInterpretation must be'
  );
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
    'does not support longitude-latitude'
  );
  refuse({cellSizeMode: 'geographic' as 'uniform'}, 'cellSizeMode must be');
  refuse({boundary: 'reflect' as 'periodic'}, 'boundary must be');
  refuse({maximumTimeStep: 0}, 'maximumTimeStep must be a finite number in [');
  refuse({maximumDiffusivity: NaN}, 'maximumDiffusivity must be a finite number in [0, Infinity]');
  refuse(
    {maximumDiffusivity: 0.251},
    'maximumTimeStep and maximumDiffusivity must satisfy the explicit diffusion limit'
  );
  refuse({stepCount: -1}, 'stepCount must be an integer in [0, 2048]');
  refuse(
    {stepCount: GPU_REACTION_DIFFUSION_MAXIMUM_STEP_COUNT + 1},
    'stepCount must be an integer in [0, 2048]'
  );
  expect(
    () =>
      new GPUReactionDiffusion({
        ...props,
        grid: {...props.grid, affine: [0, -2, 0, 1, 0, 0]},
        maximumDiffusivity: 0.375
      })
  ).not.toThrow(); // Orthogonal anisotropic spacing; 0.375 × (1 + 1/4) satisfies CFL.
});

it('validates packed shapes, rate-band metadata, and disjoint caller-owned storage', () => {
  const {props, view} = makeProps();
  const {feed, kill} = props.rateRaster;
  const refuse = (change: Partial<GPUReactionDiffusionProps>, message: string) => {
    expect(() => new GPUReactionDiffusion({...props, ...change})).toThrow(
      `${DEFAULT_ID} ${message}`
    );
  };
  refuse({state: view('float32', 6) as unknown as typeof props.state}, 'state must be packed');
  refuse({state: view('float32x2', 5)}, 'state must have 6 rows');
  refuse({parameters: view('float32', 4)}, 'parameters must have 7 rows');
  refuse({mask: view('uint32', 5)}, 'mask must have 6 rows');
  refuse(
    {rateRaster: {feed: undefined as unknown as typeof feed, kill}},
    'rateRaster.feed must be a float32 buffer band'
  );
  refuse(
    {rateRaster: {feed: {...feed, id: ''}, kill}},
    'rateRaster.feed.id must be a nonempty string'
  );
  refuse(
    {rateRaster: {feed: {...feed, scale: Infinity}, kill}},
    'rateRaster.feed.scale must be a finite number'
  );
  refuse(
    {rateRaster: {feed: {...feed, offset: NaN}, kill}},
    'rateRaster.feed.offset must be a finite number'
  );
  refuse(
    {rateRaster: {feed: {...feed, noDataValue: Infinity}, kill}},
    'rateRaster.feed.noDataValue must be a finite number'
  );
  refuse(
    {rateRaster: {feed: {...feed, validity: view('uint32', 7)}, kill}},
    'rateRaster.feed.validity must have 6 rows'
  );
  refuse(
    {rateRaster: {feed, kill: {...kill, storage: {kind: 'buffer', values: view('float32', 5)}}}},
    'rateRaster.kill.storage.values must have 6 rows'
  );
  refuse(
    {output: {...props.output, alternate: props.state}},
    'output.alternate must use a distinct buffer from state'
  );
  refuse(
    {output: {...props.output, alternate: view('float32x2', 7)}},
    'output.alternate must have 6 rows'
  );
  refuse(
    {output: {...props.output, status: {...props.output.status, complete: view('uint32', 2)}}},
    'output.status.complete must have 1 rows'
  );
  const unsupportedStatus = {...props.output.status, converged: view('uint32', 1)};
  refuse(
    {output: {...props.output, status: unsupportedStatus}},
    'output.status.converged is unsupported (allowed: iterationCount, invalidCount, complete)'
  );
  refuse(
    {
      output: {
        ...props.output,
        status: {...props.output.status, complete: props.output.status.invalidCount}
      }
    },
    'output.status.complete must use a distinct buffer from output.status.invalidCount'
  );
  const {graph} = makeProps();
  const contributor = new GPUReactionDiffusion(props);
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    `${DEFAULT_ID} views must belong to the target graph`
  );
});

it('reads each rate-band storage getter exactly once', () => {
  const {props, graph} = makeProps();
  const {feed, kill} = props.rateRaster;
  let feedReads = 0;
  let killReads = 0;
  const contributor = new GPUReactionDiffusion({
    ...props,
    rateRaster: {
      feed: {
        ...feed,
        get storage() {
          if (++feedReads > 1) throw new Error('feed.storage read twice');
          return feed.storage;
        }
      },
      kill: {
        ...kill,
        get storage() {
          if (++killReads > 1) throw new Error('kill.storage read twice');
          return kill.storage;
        }
      }
    }
  });
  expect(() => contributor.getCommandNodes(graph)).not.toThrow();
  expect([feedReads, killReads]).toEqual([1, 1]);
});

it('rejects non-enumerable and inherited status words before reading their values', () => {
  const {props, view} = makeProps();
  const extra = view('uint32', 1);
  const nonEnumerable = Object.defineProperty({...props.output.status}, 'converged', {
    value: extra
  });
  const inherited = Object.assign(
    Object.create({converged: extra}),
    props.output.status
  ) as typeof props.output.status;
  for (const status of [nonEnumerable, inherited]) {
    expect(() => new GPUReactionDiffusion({...props, output: {...props.output, status}})).toThrow(
      `${DEFAULT_ID} output.status.converged is unsupported`
    );
  }
});

it('rejects finite JavaScript values outside float32 before declaring the graph', () => {
  const {props, graph} = makeProps();
  const {feed, kill} = props.rateRaster;
  for (const field of ['scale', 'offset', 'noDataValue'] as const) {
    expect(
      () =>
        new GPUReactionDiffusion({
          ...props,
          rateRaster: {feed: {...feed, [field]: 1e100}, kill}
        })
    ).toThrow(`${DEFAULT_ID} rateRaster.feed.${field} must be a finite number`);
  }
  expect(() =>
    getGPUReactionDiffusionParameterValues({
      timeStep: 1,
      diffusionU: 1e100,
      diffusionV: 0
    })
  ).toThrow(`${DEFAULT_ID} diffusionU must be a finite number`);
  const withNaNSentinel = new GPUReactionDiffusion({
    ...props,
    rateRaster: {feed: {...feed, noDataValue: NaN}, kill}
  });
  expect(() => withNaNSentinel.getCommandNodes(graph)).not.toThrow();
});

it('captures graph layout, rate metadata and status ports, and emits bounded ping-pong dispatches', () => {
  const {props, graph, view} = makeProps();
  const originalComplete = props.output.status.complete;
  const originalPrimary = props.state;
  const originalAlternate = props.output.alternate;
  const contributor = new GPUReactionDiffusion(props);
  props.stepCount = 0;
  props.grid.width = 1;
  props.rateRaster.feed.storage.values = view('float32', 100);
  props.output.status.complete = view('uint32', 1);
  props.output.alternate = view('float32x2', 6);

  recordWGSLKernelNodes(graph);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const steps = nodes.filter(node => /^reaction-diffusion-step-[0-9]+$/.test(node.id));
  expect(steps).toHaveLength(3);
  const first = getWGSLKernelNodeRecord(graph, steps[0].id);
  const second = getWGSLKernelNodeRecord(graph, steps[1].id);
  expect(first?.constants).toMatchObject({WIDTH: 3, HEIGHT: 2, PERIODIC: 1, INVOCATION_COUNT: 6});
  expect(first?.source).toContain('workgroupBarrier();');
  expect(first?.bindings.some(binding => binding.name === 'coefficients')).toBe(true);
  expect(Object.keys(first?.constants ?? {}).some(name => name.includes('SPACING'))).toBe(false);
  expect(first?.source).not.toMatch(/\b(while|for)\s*\(/);
  expect(first?.bindings.find(binding => binding.name === 'current')?.view).toBe(originalPrimary);
  expect(second?.bindings.find(binding => binding.name === 'current')?.view).toBe(
    originalAlternate
  );
  expect(
    getWGSLKernelNodeRecord(graph, `${DEFAULT_ID}-publish-status`)?.bindings.find(
      binding => binding.name === 'complete'
    )?.view
  ).toBe(originalComplete);
  const commit = getWGSLKernelNodeRecord(graph, `${DEFAULT_ID}-commit-0`);
  expect(commit?.body).toContain('dispatch[dispatchOffset + 0u] = 0u;');
});

it('packs finite frame settings and builds clipped, reproducible seed disks', () => {
  expect(
    getGPUReactionDiffusionParameterValues({timeStep: 1, diffusionU: 0.25, diffusionV: 0})
  ).toEqual(new Float32Array([1, 0.25, 0, 0.02, 0.059, 1, 1]));
  const {props} = makeProps();
  const rectangle = {...props.grid, affine: [0, 4, 200, -2, 0, 500] as const};
  expect(
    getGPUReactionDiffusionParameterValues(
      {timeStep: 1, diffusionU: 0.25, diffusionV: 0},
      rectangle
    ).slice(-2)
  ).toEqual(Float32Array.of(0.25, 0.0625));
  for (const [name, value] of [
    ['timeStep', 2],
    ['diffusionU', -1],
    ['diffusionV', NaN],
    ['feed', -1],
    ['kill', 2]
  ] as const) {
    expect(() =>
      getGPUReactionDiffusionParameterValues({
        timeStep: 1,
        diffusionU: 0.2,
        diffusionV: 0.1,
        [name]: value
      })
    ).toThrow(`${DEFAULT_ID} ${name} must be a finite number`);
  }
  for (const [seed, prop] of [
    [{column: 3, row: 0, radius: 1}, 'column'],
    [{column: 0, row: -1, radius: 1}, 'row'],
    [{column: 0, row: 0, radius: -1}, 'radius']
  ] as const) {
    expect(() => createGPUReactionDiffusionInitialState(3, 2, [seed])).toThrow(
      `${DEFAULT_ID} seed.${prop} must be an integer`
    );
  }
  expect(
    Array.from(createGPUReactionDiffusionInitialState(3, 2, [{column: 0, row: 0, radius: 1}]))
  ).toEqual([0.5, 0.25, 0.5, 0.25, 1, 0, 0.5, 0.25, 1, 0, 1, 0]);
});

it('requires matching planar horizontal units at construction and replay packing', () => {
  const {props} = makeProps();
  const settings = {timeStep: 1, diffusionU: 0.25, diffusionV: 0};
  const meters = {coordinateSpace: 'planar', metric: 'native', units: 'meters'} as const;
  const grid = {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:3857'}};
  expect(() => new GPUReactionDiffusion({...props, grid, spatialContext: meters})).not.toThrow();
  expect(getGPUReactionDiffusionParameterValues(settings, grid, meters).slice(-2)).toEqual(
    Float32Array.of(1, 1)
  );

  const geographicRasters = [
    {authority: 'EPSG:4326'},
    {authority: 'urn:ogc:def:crs:EPSG::4326'},
    {wellKnownText: 'GEOGCS["Degrees",UNIT["degree",0.0174532925199433]]'},
    {projectionJson: {type: 'GeographicCRS'}}
  ];
  const feet = {
    wellKnownText: 'LOCAL_CS["Local feet",UNIT["foot",0.3048]]'
  };
  const mixedUnits = {
    projectionJson: {
      type: 'EngineeringCRS',
      coordinate_system: {axis: [{unit: 'metre'}, {unit: 'foot'}]}
    }
  };
  for (const [coordinateReferenceSystem, message] of [
    ...geographicRasters.map(
      metadata => [metadata, 'must identify planar linear coordinates'] as const
    ),
    [feet, 'horizontal units must agree with spatialContext'],
    [mixedUnits, 'must establish the same linear unit scale for both horizontal axes']
  ] as const) {
    const frameGrid = {...grid, coordinateReferenceSystem};
    expect(
      () => new GPUReactionDiffusion({...props, grid: frameGrid, spatialContext: meters})
    ).toThrow(`grid.coordinateReferenceSystem ${message}`);
    expect(() => getGPUReactionDiffusionParameterValues(settings, frameGrid, meters)).toThrow(
      `grid.coordinateReferenceSystem ${message}`
    );
  }
  const feetGrid = {...props.grid, coordinateReferenceSystem: feet};
  expect(() => new GPUReactionDiffusion({...props, grid: feetGrid})).not.toThrow();
  expect(getGPUReactionDiffusionParameterValues(settings, feetGrid).slice(-2)).toEqual(
    Float32Array.of(1, 1)
  );

  const utm = {...meters, frame: {kind: 'crs', id: 'UTM zone 10N', crs: 'EPSG:32610'}} as const;
  expect(() => new GPUReactionDiffusion({...props, grid, spatialContext: utm})).toThrow(
    'grid.coordinateReferenceSystem authority must match spatialContext.frame.crs'
  );
  expect(() => getGPUReactionDiffusionParameterValues(settings, grid, utm)).toThrow(
    'grid.coordinateReferenceSystem authority must match spatialContext.frame.crs'
  );
});

it('validates stored concentration words before any float comparison', () => {
  const {props, graph} = makeProps();
  recordWGSLKernelNodes(graph);
  new GPUReactionDiffusion({...props, stepCount: 0}).getCommandNodes(graph);
  const validation = getWGSLKernelNodeRecord(graph, `${DEFAULT_ID}-validate-cells`);
  expect(validation?.bindings.find(binding => binding.name === 'state')?.type).toBe('u32');
  expect(validation?.body).toContain(
    'let concentration = vec2<u32>(state[stateWord], state[stateWord + 1u]);'
  );
  expect(validation?.body).toContain('isUsableState(concentration)');
  expect(validation?.source).toContain(
    'word <= bitcast<u32>(maximumConcentration) || word == 0x80000000u'
  );
});

it('reference distinguishes wrapping, closed mask faces, varying rates, and the autocatalytic term', () => {
  const initial = Float32Array.of(1, 0, 0, 0, 0, 0);
  const controls = {
    width: 3,
    height: 1,
    initial,
    timeStep: 1,
    diffusionU: 0.25,
    diffusionV: 0,
    feed: 0,
    kill: 0,
    stepCount: 1
  };
  expect(Array.from(stepReactionDiffusionReference(controls).state)).toEqual([
    0.75, 0, 0.25, 0, 0, 0
  ]);
  expect(
    Array.from(stepReactionDiffusionReference({...controls, boundary: 'periodic'}).state)
  ).toEqual([0.5, 0, 0.25, 0, 0.25, 0]);
  expect(
    Array.from(stepReactionDiffusionReference({...controls, mask: Uint32Array.of(3, 0, 1)}).state)
  ).toEqual(Array.from(initial));
  const reaction = stepReactionDiffusionReference({
    ...controls,
    initial: Float32Array.of(0.5, 0.25, 0.5, 0.25, 0.5, 0.25),
    diffusionU: 0,
    feed: Float32Array.of(0, 0.125, 0.25),
    kill: Float32Array.of(0.125, 0.125, 0.125)
  });
  expect(Array.from(reaction.state)).toEqual([0.46875, 0.25, 0.53125, 0.21875, 0.59375, 0.1875]);
  expect(
    stepReactionDiffusionReference({
      ...controls,
      width: 1,
      initial: Float32Array.of(0.5, 0.8),
      diffusionU: 0,
      stepCount: 3
    })
  ).toMatchObject({iterationCount: 1, invalidCount: 0, complete: 0});
});

it('reference distinguishes invalid scalar controls from invalid cells and raster rates', () => {
  const controls = {
    width: 1,
    height: 1,
    initial: Float32Array.of(1, 0),
    timeStep: 1,
    stepCount: 1,
    diffusionU: 0,
    diffusionV: 0,
    feed: 0,
    kill: 0
  };
  for (const change of [
    {timeStep: 0},
    {kill: NaN},
    {columnSpacing: 0.5, minimumColumnSpacing: 1}
  ]) {
    expect(stepReactionDiffusionReference({...controls, ...change})).toMatchObject({
      state: controls.initial,
      iterationCount: 0,
      invalidCount: 0,
      complete: 0
    });
  }
  expect(
    stepReactionDiffusionReference({
      ...controls,
      feed: Float32Array.of(0),
      kill: Float32Array.of(0.1),
      killValidity: Uint32Array.of(0)
    })
  ).toMatchObject({state: controls.initial, iterationCount: 0, invalidCount: 1, complete: 0});
});

it('reference resolves the CFL-limit residual and extreme reaction products', () => {
  const controls = {
    width: 3,
    height: 3,
    timeStep: 1,
    stepCount: 1,
    diffusionU: 0.25,
    diffusionV: 0,
    feed: 0,
    kill: 0
  };
  const initial = Float32Array.from({length: 18}, (_, word) => (word % 2 === 0 ? 2 ** -26 : 0));
  initial.set([1, 2 ** -14], 8);
  const result = stepReactionDiffusionReference({...controls, initial});
  expect(result).toMatchObject({iterationCount: 1, invalidCount: 0, complete: 1});
  expect(result.state[8]).toBe(3 * 2 ** -28);

  const reactionOnly = {...controls, width: 1, height: 1, diffusionU: 0};
  for (const [start, feed, kill, expected] of [
    [[2 ** 30, 2 ** -16], 1, 0, [0.75, 0.25]],
    [[1, 2 ** -30], 0, 1, [1, 2 ** -60]]
  ] as const) {
    expect(
      stepReactionDiffusionReference({
        ...reactionOnly,
        initial: Float32Array.from(start),
        feed,
        kill
      })
    ).toMatchObject({
      state: Float32Array.from(expected),
      iterationCount: 1,
      invalidCount: 0,
      complete: 1
    });
  }
  expect(
    stepReactionDiffusionReference({
      ...controls,
      width: 2,
      height: 1,
      initial: Float32Array.of(2 ** 30, 2 ** -16, 4, 0),
      feed: 0.75
    })
  ).toMatchObject({
    state: Float32Array.of(1.5, 0.25 + 2 ** -18, 2 ** 28, 0),
    iterationCount: 1,
    invalidCount: 0,
    complete: 1
  });
  const surviving = Float32Array.of(2 ** -100, 2 ** 50);
  expect(
    stepReactionDiffusionReference({...reactionOnly, timeStep: 2 ** -100, initial: surviving})
  ).toMatchObject({
    state: Float32Array.of(0, 2 ** 50),
    iterationCount: 1,
    invalidCount: 0,
    complete: 1
  });
  for (const [timeStep, rejected] of [
    [2 ** -100, Float32Array.of(2 ** -60, 2 ** 80)],
    [1, Float32Array.of(1, 2 ** 80)]
  ] as const) {
    expect(
      stepReactionDiffusionReference({...reactionOnly, timeStep, initial: rejected})
    ).toMatchObject({state: rejected, iterationCount: 0, invalidCount: 0, complete: 0});
  }
});

it('reference preserves equilibrium and develops bounded spots from a single connected perturbation', () => {
  const initial = createGPUReactionDiffusionInitialState(7, 5);
  expect(
    stepReactionDiffusionReference({
      width: 7,
      height: 5,
      initial,
      stepCount: 7,
      ...SPOT_SETTINGS
    })
  ).toMatchObject({state: initial, iterationCount: 7, complete: 1, invalidCount: 0});
  const seed = createSpotInitialState();
  expect(measureSpots(seed, SPOT_GRID.width, SPOT_GRID.height)).toHaveLength(1);
  const result = stepReactionDiffusionReference({
    ...SPOT_GRID,
    ...SPOT_SETTINGS,
    stepCount: SPOT_STEP_COUNT,
    boundary: 'periodic',
    initial: seed
  });
  expect(result.complete).toBe(1);
  const sizes = measureSpots(result.state, SPOT_GRID.width, SPOT_GRID.height);
  expect(sizes).toHaveLength(4);
  expect(sizes.every(size => size >= 20 && size <= 55)).toBe(true);
});
