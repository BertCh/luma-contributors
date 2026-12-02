// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  createGPURickerWavelet,
  getGPUAcousticWaveFieldParameterValues,
  GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS,
  GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT,
  GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT,
  GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH
} from '../../../src/raster-analysis/acoustic-wave/acoustic-wave-parameters';
import {
  GPUAcousticWaveField,
  type GPUAcousticWaveFieldProps
} from '../../../src/raster-analysis/acoustic-wave/gpu-acoustic-wave-field';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';

const ID = 'acoustic-wave-field';

function makeProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) =>
    graph.createDataView(
      graph.importBuffer({
        id: `caller-${serial++}`,
        byteLength: length * (format === 'float32x2' ? 8 : 4),
        usage: Buffer.STORAGE
      }),
      {format, length}
    );

  const props = {
    grid: {
      width: 3,
      height: 2,
      affine: [0, 1.5, 20, 1, 0, -10] as const,
      pixelInterpretation: 'area' as const
    },
    soundSpeed: {
      id: 'speed',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('float32', 6)},
      validity: view('uint32', 6)
    },
    rigidWall: view('uint32', 6),
    timeStep: 0.5,
    maximumSoundSpeed: 1.25,
    minimumSoundSpeed: 0.75,
    maximumFrequency: 0.03125,
    parameters: view('float32', GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH),
    stepCount: 3,
    state: {
      particleVelocity: view('float32x2', 6),
      elapsedStepCount: view('uint32', 1)
    },
    sources: {
      locations: [
        {column: 1, row: 0},
        {column: 0, row: 1}
      ],
      sampleCount: 4,
      samples: view('float32', 8)
    },
    output: {
      pressure: view('float32', 6),
      peakPressure: view('float32', 6),
      validity: view('uint32', 6),
      receivers: {locations: [{column: 2, row: 0}], samples: view('float32', 4)},
      status: {
        stepCount: view('uint32', 1),
        invalidCount: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        propagationLimitReached: view('uint32', 1),
        cursorLimitReached: view('uint32', 1),
        numericalFailure: view('uint32', 1)
      }
    }
  } satisfies GPUAcousticWaveFieldProps;
  const refuse = (change: Partial<GPUAcousticWaveFieldProps>, message: string) =>
    expect(() => new GPUAcousticWaveField({...props, ...change})).toThrow(`${ID} ${message}`);
  return {props, graph, view, refuse};
}

it('names the missing grid affine in a construction error and captures getters once', () => {
  const {props, refuse} = makeProps();
  const {affine, ...missingAffine} = props.grid;
  expect(affine).toBeDefined();
  refuse({grid: missingAffine as typeof props.grid}, 'grid affine must be six finite values');
  let affineReads = 0;
  expect(
    () =>
      new GPUAcousticWaveField({
        ...props,
        grid: {
          ...props.grid,
          get affine() {
            affineReads++;
            return affine;
          }
        }
      })
  ).not.toThrow();
  expect(affineReads).toBe(1);
});

it('accepts a short run whose wavelength horizon exceeds the cursor cap', () => {
  const {props} = makeProps();
  const contributor = new GPUAcousticWaveField({
    ...props,
    grid: {...props.grid, affine: [1, 0, 0, 0, -1, 0]},
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 2 ** -20,
    stepCount: 1
  });
  expect(contributor.maximumElapsedSteps).toBe(GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS);
});

it('enforces orthogonal planar grid, CFL and the two dispersion bounds', () => {
  const {props, refuse} = makeProps();
  expect(new GPUAcousticWaveField(props).maximumElapsedSteps).toBe(1024);
  refuse({grid: undefined}, 'grid must supply dimensions and an affine');
  refuse({grid: {...props.grid, width: 0}}, 'grid dimensions must be positive');
  refuse(
    {grid: {...props.grid, width: 2 ** 24}},
    'grid cell count must be an integer in [1, 16777216]'
  );
  refuse(
    {grid: {...props.grid, affine: [0, 1, Infinity, 1, 0, 0]}},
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
    {grid: {...props.grid, pixelInterpretation: 'unknown' as 'area'}},
    'grid.pixelInterpretation must be'
  );
  refuse(
    {grid: {...props.grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}},
    'grid.coordinateReferenceSystem must identify planar linear coordinates'
  );
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
    'does not support longitude-latitude'
  );
  refuse({cellSizeMode: 'geographic' as 'uniform'}, 'cellSizeMode must be');
  refuse({timeStep: 0}, 'timeStep must be a finite number in [');
  refuse(
    {timeStep: 0.7},
    'timeStep, maximumSoundSpeed and grid.affine must satisfy the 2D CFL limit'
  );
  refuse(
    {timeStep: 2 ** -126, grid: {...props.grid, affine: [2, 0, 0, 0, 1, 0]}},
    'timeStep, maximumSoundSpeed and grid.affine column Courant coefficient must be'
  );
  refuse(
    {timeStep: 2 ** -126, grid: {...props.grid, affine: [1, 0, 0, 0, 2, 0]}},
    'timeStep, maximumSoundSpeed and grid.affine row Courant coefficient must be'
  );
  refuse({minimumSoundSpeed: 0}, 'minimumSoundSpeed must be a finite number in [');
  refuse({maximumSoundSpeed: 0.5}, 'maximumSoundSpeed must be a finite number in [0.75,');
  refuse({maximumSoundSpeed: 1e6}, 'minimumSoundSpeed / maximumSoundSpeed must be at least');
  refuse({maximumFrequency: NaN}, 'maximumFrequency must be a finite number in [');
  refuse(
    {maximumFrequency: 0.05},
    'maximumFrequency, minimumSoundSpeed and grid.affine must allow at least 16 cells'
  );
  refuse(
    {maximumPropagationWavelengths: 17},
    'maximumPropagationWavelengths must be a finite number in ['
  );
  refuse(
    {maximumPropagationWavelengths: 0.0001},
    'maximumPropagationWavelengths / (maximumFrequency * timeStep) floored to steps'
  );
  refuse(
    {stepCount: GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT + 1},
    'stepCount must be an integer in [0, 1024]'
  );
  const square = {...props.grid, affine: [1, 0, 0, 0, -1, 0] as const};
  expect(
    () =>
      new GPUAcousticWaveField({
        ...props,
        grid: square,
        maximumSoundSpeed: 1,
        timeStep: 1 / Math.sqrt(2)
      })
  ).not.toThrow();
  refuse(
    {grid: square, maximumSoundSpeed: 1, timeStep: 0.708},
    'timeStep, maximumSoundSpeed and grid.affine must satisfy the 2D CFL limit'
  );
});

it('packs active affine metrics and sponge width inside the reference-grid envelope', () => {
  const {props} = makeProps();
  const pack = (frame: Parameters<typeof getGPUAcousticWaveFieldParameterValues>[2]) =>
    getGPUAcousticWaveFieldParameterValues(props, props.grid, frame);
  expect(pack({spongeWidth: 1})).toEqual(new Float32Array([0.625, 0.625 / 1.5, 1]));
  expect(pack({spongeWidth: 0, affine: [0, -1.5, 300, 1.5, 0, 450]})).toEqual(
    new Float32Array([0.625 / 1.5, 0.625 / 1.5, 0])
  );
  expect(() => pack({spongeWidth: 2})).toThrow(`${ID} spongeWidth must be an integer in [0, 1]`);
  expect(() => pack({spongeWidth: 0, affine: [0, 1.5, 0, 0.95, 0, 0]})).toThrow(
    `${ID} active grid.affine column and row spacings must be at least the declared grid spacings`
  );
  expect(() => pack({spongeWidth: 0, affine: [0, 1.75, 0, 1, 0, 0]})).toThrow(
    `${ID} maximumFrequency, minimumSoundSpeed and grid.affine must allow at least 16 cells`
  );
});

it('checks each port layout, distinct buffers, persistent state and sparse table bounds', () => {
  const {props, graph, view, refuse} = makeProps();
  const {soundSpeed, sources, output, state} = props;
  refuse({parameters: view('float32', 2)}, 'parameters must have 3 rows');

  refuse({soundSpeed: undefined}, 'soundSpeed must be a float32 buffer band');
  refuse(
    {soundSpeed: {...soundSpeed, format: 'uint32' as 'float32'}},
    'soundSpeed must be a float32 buffer band'
  );
  refuse({soundSpeed: {...soundSpeed, id: ''}}, 'soundSpeed.id must be a nonempty string');
  refuse(
    {soundSpeed: {...soundSpeed, scale: Infinity}},
    'soundSpeed.scale must be a finite number'
  );
  refuse(
    {soundSpeed: {...soundSpeed, offset: Infinity}},
    'soundSpeed.offset must be a finite number'
  );
  refuse(
    {soundSpeed: {...soundSpeed, noDataValue: Infinity}},
    'soundSpeed.noDataValue must be a finite number'
  );
  refuse(
    {soundSpeed: {...soundSpeed, storage: {...soundSpeed.storage, values: view('float32', 7)}}},
    'soundSpeed.storage.values must have 6 rows'
  );
  refuse(
    {soundSpeed: {...soundSpeed, validity: view('uint32', 5)}},
    'soundSpeed.validity must have 6 rows'
  );
  refuse({rigidWall: view('uint32', 7)}, 'rigidWall must have 6 rows');

  refuse({state: undefined}, 'state must supply particleVelocity and elapsedStepCount');
  refuse(
    {state: {...state, particleVelocity: view('float32x2', 5)}},
    'state.particleVelocity must have 6 rows'
  );
  refuse(
    {state: {...state, elapsedStepCount: view('uint32', 2)}},
    'state.elapsedStepCount must have 1 rows'
  );
  refuse(
    {
      state: {
        ...state,
        particleVelocity: createTransientView(graph, 'transient-state', 'float32x2', 6)
      }
    },
    'state.particleVelocity must use an imported nontransient buffer for replay'
  );
  refuse({output: undefined}, 'output must supply pressure, peakPressure, validity and status');
  refuse(
    {output: {...output, pressure: view('uint32', 6) as unknown as typeof output.pressure}},
    'output.pressure must be packed, uint32-aligned float32 GPU data'
  );
  refuse(
    {output: {...output, peakPressure: view('float32', 7)}},
    'output.peakPressure must have 6 rows'
  );
  refuse({output: {...output, validity: view('uint32', 7)}}, 'output.validity must have 6 rows');
  refuse(
    {output: {...output, status: undefined as unknown as typeof output.status}},
    'output.status must supply'
  );
  for (const name of [
    'stepCount',
    'invalidCount',
    'complete',
    'approximation',
    'propagationLimitReached',
    'cursorLimitReached',
    'numericalFailure'
  ] as const) {
    refuse(
      {output: {...output, status: {...output.status, [name]: view('uint32', 2)}}},
      `output.status.${name} must have 1 rows`
    );
  }
  const unsupported = Object.assign(
    Object.create({converged: view('uint32', 1)}),
    output.status
  ) as typeof output.status;
  refuse({output: {...output, status: unsupported}}, 'output.status.converged is unsupported');
  refuse(
    {output: {...output, pressure: soundSpeed.storage.values}},
    'output.pressure must use a distinct buffer from a read-only input'
  );
  refuse(
    {output: {...output, peakPressure: output.pressure}},
    'output.peakPressure must use a distinct buffer from output.pressure'
  );

  refuse(
    {sources: {...sources, locations: undefined as unknown as typeof sources.locations}},
    'sources.locations must be an array'
  );
  refuse(
    {
      sources: {...sources, locations: [undefined as unknown as (typeof sources.locations)[number]]}
    },
    'sources.locations[0] must supply column and row'
  );
  refuse(
    {sources: {...sources, locations: []}},
    'sources.locations length must be an integer in [1, 256]'
  );
  refuse(
    {
      sources: {
        ...sources,
        locations: new Array(GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT + 1).fill(sources.locations[0])
      }
    },
    'sources.locations length must be an integer in [1, 256]'
  );
  refuse(
    {sources: {...sources, locations: [{column: 3, row: 0}]}},
    'sources.locations[0].column must be an integer in [0, 2]'
  );
  refuse(
    {sources: {...sources, locations: [sources.locations[0], sources.locations[0]]}},
    'sources.locations must use distinct cells'
  );
  refuse(
    {sources: {...sources, sampleCount: 0}},
    'sources.sampleCount must be an integer in [1, 16777216]'
  );
  refuse(
    {
      sources: {
        ...sources,
        sampleCount: 2 ** 24,
        locations: [...sources.locations, {column: 2, row: 0}]
      }
    },
    'sources.samples row count must be an integer in [1, 33554432]'
  );
  refuse({sources: {...sources, samples: view('float32', 7)}}, 'sources.samples must have 8 rows');
  refuse(
    {output: {...output, receivers: {...output.receivers, locations: [{column: 0, row: -1}]}}},
    'output.receivers.locations[0].row must be an integer in [0, 1]'
  );
  refuse(
    {output: {...output, receivers: {...output.receivers, samples: view('float32', 2)}}},
    'output.receivers.samples must have at least 3 rows'
  );

  const contributor = new GPUAcousticWaveField(props);
  expect(() => contributor.getCommandNodes(makeProps().graph)).toThrow(
    `${ID} views must belong to the target graph`
  );
});

it('sizes receiver history by requested steps and receiver locations on a one-cell grid', () => {
  const {props, view, refuse} = makeProps();
  const locations = Array.from({length: GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT}, () => ({
    column: 0,
    row: 0
  }));
  const stepCount = GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT;
  const change = {
    grid: {...props.grid, width: 1, height: 1},
    stepCount,
    soundSpeed: {
      ...props.soundSpeed,
      storage: {...props.soundSpeed.storage, values: view('float32', 1)},
      validity: view('uint32', 1)
    },
    rigidWall: undefined,
    sources: undefined,
    state: {...props.state, particleVelocity: view('float32x2', 1)}
  };
  const output = {
    ...props.output,
    pressure: view('float32', 1),
    peakPressure: view('float32', 1),
    validity: view('uint32', 1)
  };
  const receiverSampleCount = stepCount * locations.length;
  expect(receiverSampleCount).toBe(262_144);
  refuse(
    {...change, output: {...output, receivers: {locations, samples: view('float32', 1)}}},
    'output.receivers.samples must have at least 262144 rows'
  );
  expect(
    () =>
      new GPUAcousticWaveField({
        ...props,
        ...change,
        output: {...output, receivers: {locations, samples: view('float32', receiverSampleCount)}}
      })
  ).not.toThrow();
});

it('captures the affine, nested bindings and point locations, and emits bounded gated WGSL', () => {
  const {props, graph, view} = makeProps();
  const contributor = new GPUAcousticWaveField(props);
  props.grid.width = 7;
  props.stepCount = 0;
  props.sources.sampleCount = 9;
  props.sources.locations[0].column = 2;
  props.output.receivers.locations[0].row = 1;
  props.output.status.complete = view('uint32', 3);
  props.soundSpeed.storage.values = view('float32', 2);
  props.parameters = view('float32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(() => graph.add(nodes)).not.toThrow();
  const parsed = getParsedKernelSources(nodes);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(parsed.constantsById.get(`${ID}-velocity-2`)).toMatchObject({
    WIDTH: 3,
    HEIGHT: 2
  });
  expect(parsed.constantsById.get(`${ID}-initialize`)).toMatchObject({
    MAXIMUM_COLUMN_COURANT: 0.625,
    MAXIMUM_ROW_COURANT: Math.fround(0.625 / 1.5),
    MAXIMUM_SPONGE_WIDTH: 1
  });
  expect(parsed.get(`${ID}-velocity-0`)).toContain('parameters[parametersOffset + 2u]');
  expect(parsed.get(`${ID}-pressure-0`)).toContain('parameters[parametersOffset + 0u]');
  expect(parsed.get(`${ID}-velocity-0`)).not.toMatch(
    /override (COLUMN_COURANT|ROW_COURANT|SPONGE_WIDTH)/
  );
  expect(parsed.get(`${ID}-velocity-0`)).toContain('workgroupBarrier()');
  expect(parsed.get(`${ID}-inject-sources-2`)).toContain('array<u32, 2>(1u, 3u)');
  expect(parsed.get(`${ID}-receivers-2`)).toContain('array<u32, 1>(2u)');
  expect(parsed.constantsById.get(`${ID}-inject-sources-2`)?.['SAMPLE_COUNT']).toBe(4);
  expect(parsed.get(`${ID}-accept-2`)).toContain('elapsed[elapsedOffset] += 1u');
  expect(parsed.get(`${ID}-initialize`)).toContain(
    'if (availableSteps > 0u) { armWaveTrial(0u); }'
  );
  expect(parsed.get(`${ID}-accept-0`)).toContain(
    'if (control[controlOffset + TRIAL_FAILED] != 0u) { return; }'
  );
  expect(parsed.get(`${ID}-accept-2`)).toContain(
    'if (completed < control[controlOffset + AVAILABLE_STEPS])'
  );
  expect(parsed.get(`${ID}-clear-dispatch`)).toContain(
    'oddDispatch[oddDispatchOffset + index] = 0u;'
  );
  for (const pass of ['velocity', 'pressure', 'inject-sources', 'accept', 'commit', 'receivers']) {
    const rounds = nodes.filter(node => node.id.includes(`-${pass}-`));
    expect(rounds).toHaveLength(3);
    const conditions = rounds.map(node => {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
      return node.condition;
    });
    expect(conditions[0]).toMatchObject({
      buffer: expect.objectContaining({id: expect.stringMatching(/dispatch-(even|odd)/)})
    });
    if (pass === 'accept') {
      for (const [index, node] of rounds.entries()) {
        const dispatchWrites = node.resources?.flatMap(resource => {
          if (!('buffer' in resource) || resource.usage !== 'storage-read-write') return [];
          const {buffer} = resource;
          const handle = 'buffer' in buffer ? buffer.buffer : buffer;
          return handle.id.includes('-dispatch-') ? [handle] : [];
        });
        expect(dispatchWrites).toEqual([
          expect.objectContaining({id: expect.stringContaining(index % 2 === 0 ? '-odd' : '-even')})
        ]);
      }
      // Rounds 0 and 2 share a buffer but have distinct slots. Round 1 uses the other buffer.
      expect(conditions[0]).toMatchObject({
        byteOffset: 24,
        buffer: expect.objectContaining({id: expect.stringContaining('-even')})
      });
      expect(conditions[1]).toMatchObject({
        byteOffset: 24,
        buffer: expect.objectContaining({id: expect.stringContaining('-odd')})
      });
      expect(conditions[2]).toMatchObject({
        byteOffset: 84,
        buffer: expect.objectContaining({id: expect.stringContaining('-even')})
      });
    }
  }
  for (const {source, operation} of parsed.configurations) {
    expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    if (operation === 'GPUAcousticWaveField')
      expect(source).not.toMatch(/\b(for|while|loop)\s*[({]/);
  }
});

it('uses the stencil launch dimensions in both tiled cell dispatch records', () => {
  const {props, graph, view} = makeProps();
  const width = 129;
  Object.defineProperty(graph.device.limits, 'maxComputeWorkgroupsPerDimension', {value: 2});
  const contributor = new GPUAcousticWaveField({
    ...props,
    grid: {...props.grid, width, height: 1},
    stepCount: 1,
    rigidWall: undefined,
    sources: undefined,
    soundSpeed: {
      ...props.soundSpeed,
      storage: {kind: 'buffer', values: view('float32', width)},
      validity: view('uint32', width)
    },
    state: {...props.state, particleVelocity: view('float32x2', width)},
    output: {
      ...props.output,
      pressure: view('float32', width),
      peakPressure: view('float32', width),
      validity: view('uint32', width),
      receivers: undefined
    }
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(() => graph.add(nodes)).not.toThrow();
  const parsed = getParsedKernelSources(nodes);
  for (const pass of ['velocity', 'pressure', 'commit']) {
    expect(parsed.constantsById.get(`${ID}-${pass}-0`)).toMatchObject({
      WGSL_KERNEL_DISPATCH_X: 2,
      WGSL_KERNEL_DISPATCH_Y: 2
    });
  }
  const initializer = parsed.get(`${ID}-clear-dispatch`);
  // Both cell roles require three workgroups, tiled as (2, 2, 1) on this device.
  for (const firstWord of [0, 9]) {
    expect(initializer).toContain(
      `dispatch[dispatchOffset + ${firstWord}u] = 2u;\n  dispatch[dispatchOffset + ${firstWord + 1}u] = 2u;\n  dispatch[dispatchOffset + ${firstWord + 2}u] = 1u;`
    );
  }
  expect(parsed.get(`${ID}-accept-0`)).toContain(
    'dispatch[destinationWord + 2u] = dispatchTemplate[templateWord + 2u];'
  );
});

it('plans a zero-step submission without trial buffers and can reuse a calibrated speed band', () => {
  const {props, graph} = makeProps();
  const contributor = new GPUAcousticWaveField({
    ...props,
    sources: undefined,
    rigidWall: undefined,
    stepCount: 0
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.map(node => node.id)).not.toEqual(
    expect.arrayContaining([expect.stringContaining('-velocity-')])
  );
  expect(nodes.some(node => node.id.includes('sound-speed'))).toBe(false);
  expect(nodes.some(node => node.id.includes('publish-status'))).toBe(true);
});

it('samples a signed Ricker wavelet at positive step times and validates its inputs', () => {
  const settings = {
    sampleCount: 5,
    timeStep: 0.25,
    peakFrequency: 1,
    peakTime: 0.75,
    amplitude: -2
  };
  const samples = createGPURickerWavelet(settings);
  expect(samples[2]).toBe(-2);
  expect(samples[1]).toBe(samples[3]);
  expect(samples[0]).toBe(samples[4]);
  expect(samples[0]).toBeGreaterThan(0);
  for (const [name, value] of [
    ['sampleCount', 0],
    ['timeStep', 0],
    ['peakFrequency', 0],
    ['peakTime', -1],
    ['amplitude', Infinity]
  ] as const) {
    expect(() => createGPURickerWavelet({...settings, [name]: value})).toThrow(
      `${ID} wavelet.${name} must be`
    );
  }
});
