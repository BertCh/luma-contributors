// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUAcousticWaveVolumeParameterValues,
  GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_CELL_COUNT
} from '../../../src/raster-analysis/acoustic-wave/acoustic-wave-parameters';
import {
  GPUAcousticWaveField,
  type GPUAcousticWaveVolumeProps
} from '../../../src/raster-analysis/acoustic-wave/gpu-acoustic-wave-field';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  advanceAcousticVolumeReference,
  getDAlembertPressure,
  getSphericalPressure,
  getVolumeCell
} from './acoustic-wave-volume-oracle';

const ID = 'acoustic-wave-volume';
const DIMENSIONS = [3, 2, 4] as const;
const CELL_COUNT = 24;
const CFL_LIMIT_MESSAGE =
  'timeStep, maximumSoundSpeed, grid.affine and volume.layerSpacing must satisfy the 3D CFL limit';

function makeVolumeProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    format: Format,
    length: number
  ) =>
    graph.createDataView(
      graph.importBuffer({
        id: `caller-${serial++}`,
        byteLength: length * (format === 'float32x3' ? 12 : format === 'float32x2' ? 8 : 4),
        usage: Buffer.STORAGE
      }),
      {format, length}
    );
  const props = {
    grid: {width: 3, height: 2, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    volume: {depth: 4, layerSpacing: 1},
    timeStep: 0.5,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 32,
    stepCount: 3,
    soundSpeed: {
      id: 'speed',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', CELL_COUNT)},
      validity: view('uint32', CELL_COUNT)
    },
    parameters: view('float32', 4),
    rigidWall: view('uint32', CELL_COUNT),
    state: {particleVelocity: view('float32x3', CELL_COUNT), elapsedStepCount: view('uint32', 1)},
    sources: {
      locations: [
        {column: 1, row: 1, layer: 2},
        {column: 1, row: 1, layer: 3}
      ],
      sampleCount: 2,
      samples: view('float32', 4)
    },
    output: {
      pressure: view('float32', CELL_COUNT),
      peakPressure: view('float32', CELL_COUNT),
      validity: view('uint32', CELL_COUNT),
      receivers: {locations: [{column: 2, row: 1, layer: 3}], samples: view('float32', 3)},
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
  } satisfies GPUAcousticWaveVolumeProps;
  const refuse = (change: Partial<GPUAcousticWaveVolumeProps>, message: string) =>
    expect(() => new GPUAcousticWaveField({...props, ...change})).toThrow(`${ID} ${message}`);
  return {props, graph, view, refuse};
}

it('admits the three-axis envelope and names volume shape, CFL and wavelength refusals', () => {
  const {props, refuse} = makeVolumeProps();
  expect(new GPUAcousticWaveField(props).maximumElapsedSteps).toBe(1024);
  const cap = GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_CELL_COUNT;
  refuse(
    {volume: null as unknown as typeof props.volume},
    'volume must supply depth and layerSpacing'
  );
  refuse({volume: {...props.volume, depth: 0}}, `volume.depth must be an integer in [1, ${cap}]`);
  refuse(
    {volume: {...props.volume, depth: cap}},
    `volume cell count must be an integer in [1, ${cap}]`
  );
  refuse(
    {volume: {...props.volume, layerSpacing: 0}},
    'volume.layerSpacing must be a finite number'
  );
  // 0.6 would pass the 2D limit where both spacings equal one.
  refuse({timeStep: 0.6}, CFL_LIMIT_MESSAGE);
  // The exact norm is just below one. Rounding the two 0.6 coefficients up makes the packet unstable.
  const timeStep = 0.6 * (1 - 1e-9);
  const layerSpacing = 0.6 / Math.sqrt(0.28);
  expect(Math.hypot(timeStep, timeStep, timeStep / layerSpacing)).toBeLessThan(1);
  const packedHorizontal = Math.fround(timeStep);
  const packedLayer = Math.fround(timeStep / layerSpacing);
  expect(Math.hypot(packedHorizontal, packedHorizontal, packedLayer)).toBeGreaterThan(1);
  refuse({timeStep, volume: {...props.volume, layerSpacing}}, CFL_LIMIT_MESSAGE);

  const requestedMaximumSoundSpeed = 1 + 2 ** -25;
  const nearLimitTimeStep = (1 - 1e-10) / Math.sqrt(3);
  const requestedCourant = requestedMaximumSoundSpeed * nearLimitTimeStep;
  const packedCourant = Math.fround(Math.fround(requestedMaximumSoundSpeed) * nearLimitTimeStep);
  expect(Math.hypot(requestedCourant, requestedCourant, requestedCourant)).toBeGreaterThan(1);
  expect(Math.hypot(packedCourant, packedCourant, packedCourant)).toBeLessThan(1);
  refuse(
    {maximumSoundSpeed: requestedMaximumSoundSpeed, timeStep: nearLimitTimeStep},
    CFL_LIMIT_MESSAGE
  );
  expect(() =>
    getGPUAcousticWaveVolumeParameterValues(
      {...props, maximumSoundSpeed: requestedMaximumSoundSpeed, timeStep: nearLimitTimeStep},
      props.grid,
      props.volume,
      {spongeWidth: 0}
    )
  ).toThrow(`${ID} ${CFL_LIMIT_MESSAGE}`);
  refuse(
    {volume: {...props.volume, layerSpacing: 2.25}},
    'maximumFrequency, minimumSoundSpeed and volume.layerSpacing must allow at least 16 cells'
  );
});

it('caps volume travel using the fastest speed and the shortest declared wavelength', () => {
  const {props, refuse} = makeVolumeProps();
  const settings = {
    timeStep: 1 / 4,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 2,
    maximumFrequency: 1 / 16
  };
  // The shortest wavelength is 16 units. At the fastest speed each step covers 1/2 unit.
  expect(new GPUAcousticWaveField({...props, ...settings}).maximumElapsedSteps).toBe(512);
  refuse(
    {...settings, maximumPropagationWavelengths: 1 / 64},
    'maximumPropagationWavelengths * (minimumSoundSpeed / maximumSoundSpeed) / (maximumFrequency * timeStep) floored to steps must be at least 1'
  );
});

it('packs active layer spacing and validates the width against all three dimensions', () => {
  const {props} = makeVolumeProps();
  const volume = {...props.volume, layerSpacing: 1.3};
  const pack = (frame: Parameters<typeof getGPUAcousticWaveVolumeParameterValues>[3]) =>
    getGPUAcousticWaveVolumeParameterValues(props, props.grid, volume, frame);
  expect([...pack({spongeWidth: 1})]).toEqual([0.5, 0.5, 1, Math.fround(0.5 / 1.3)]);
  expect([...pack({spongeWidth: 0, layerSpacing: 2})]).toEqual([0.5, 0.5, 0, 0.25]);
  expect(() => pack({spongeWidth: 0, layerSpacing: 1})).toThrow(
    `${ID} active layerSpacing must be at least volume.layerSpacing (1.3)`
  );
  expect(() => pack({spongeWidth: 0, layerSpacing: Infinity})).toThrow(
    `${ID} active layerSpacing must be a finite number`
  );
  expect(() => pack({spongeWidth: 0, layerSpacing: 3})).toThrow(
    `${ID} maximumFrequency, minimumSoundSpeed and volume.layerSpacing must allow at least 16 cells`
  );
  expect(() =>
    getGPUAcousticWaveVolumeParameterValues(
      props,
      props.grid,
      {...volume, depth: 1},
      {
        spongeWidth: 1
      }
    )
  ).toThrow(`${ID} spongeWidth must be an integer in [0, 0]`);
});

it('validates packed three-face state, full voxel counts and sparse layer coordinates', () => {
  const {props, graph, view, refuse} = makeVolumeProps();
  const {state, sources, output, soundSpeed} = props;
  refuse({parameters: view('float32', 3)}, 'parameters must have 4 rows');
  refuse(
    {state: {...state, particleVelocity: view('float32x3', 6)}},
    'state.particleVelocity must have 24 rows'
  );
  const wrongFormat = view('float32x2', CELL_COUNT) as unknown as typeof state.particleVelocity;
  refuse(
    {state: {...state, particleVelocity: wrongFormat}},
    'state.particleVelocity must be packed, uint32-aligned float32x3 GPU data'
  );
  const transient = createTransientView(graph, 'temporary', 'float32x3', CELL_COUNT);
  refuse(
    {state: {...state, particleVelocity: transient}},
    'state.particleVelocity must use an imported nontransient buffer for replay'
  );
  refuse(
    {soundSpeed: {...soundSpeed, storage: {...soundSpeed.storage, values: view('float32', 6)}}},
    'soundSpeed.storage.values must have 24 rows'
  );
  refuse({output: {...output, pressure: view('float32', 6)}}, 'output.pressure must have 24 rows');
  refuse(
    {output: {...output, peakPressure: output.pressure}},
    'output.peakPressure must use a distinct buffer from output.pressure'
  );
  refuse(
    {sources: {...sources, locations: [{...sources.locations[0], layer: -1}]}},
    'sources.locations[0].layer must be an integer in [0, 3]'
  );
  refuse(
    {sources: {...sources, locations: [sources.locations[0], sources.locations[0]]}},
    'sources.locations must use distinct cells'
  );
  const receivers = {
    ...output.receivers,
    locations: [{...output.receivers.locations[0], layer: 4}]
  };
  refuse(
    {output: {...output, receivers}},
    'output.receivers.locations[0].layer must be an integer in [0, 3]'
  );
});

it('captures depth, spacing and layer indices and declares guarded staggered kernels within the node budget', () => {
  const {props, graph} = makeVolumeProps();
  const contributor = new GPUAcousticWaveField(props);
  props.volume.depth = 6;
  props.volume.layerSpacing = 2;
  props.sources.locations[0].layer = 0;
  props.output.receivers.locations[0].layer = 0;
  const nodes = contributor.getCommandNodes(graph);
  expect(() => graph.add(nodes)).not.toThrow();
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const parsed = getParsedKernelSources(nodes);
  for (const pass of ['prepare-cells', 'velocity-2', 'pressure-2']) {
    expect(parsed.constantsById.get(`${ID}-${pass}`)).toMatchObject({
      WIDTH: 3,
      HEIGHT: 2,
      DEPTH: 4
    });
  }
  expect(parsed.constantsById.get(`${ID}-initialize`)).toMatchObject({MAXIMUM_LAYER_COURANT: 0.5});
  expect(parsed.get(`${ID}-velocity-0`)).toContain('vec3<u32>(1u, WIDTH, WIDTH * HEIGHT)');
  expect(parsed.get(`${ID}-velocity-0`)).toContain('workgroupBarrier()');
  expect(parsed.get(`${ID}-initialize`)).toContain('parameters[parametersOffset + 3u]');
  expect(parsed.get(`${ID}-pressure-0`)).toContain('faceWord - 3u * strides[axis] + axis');
  for (const pass of ['prepare-cells', 'velocity-0', 'pressure-0', 'inject-sources-0']) {
    expect(parsed.get(`${ID}-${pass}`)).toContain('0x1p40f');
  }
  expect(parsed.get(`${ID}-commit-0`)).toContain(
    'trialVelocity[trialVelocityOffset + faceWord + 2u]'
  );
  expect(parsed.get(`${ID}-inject-sources-2`)).toContain('array<u32, 2>(16u, 22u)');
  expect(parsed.get(`${ID}-receivers-2`)).toContain('array<u32, 1>(23u)');
  for (const {source} of parsed.configurations) {
    expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
  }
});

it('sends a unit impulse to three neighbors with the squared directional Courant weights', () => {
  const pressure = new Float32Array(CELL_COUNT);
  pressure[0] = 1;
  const result = advanceAcousticVolumeReference({
    dimensions: DIMENSIONS,
    spacing: [1, 2, 4],
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    pressure,
    spongeWidth: 0,
    stepCount: 1
  });
  const expected = new Float64Array(CELL_COUNT);
  expected[0] = 43 / 64;
  expected[1] = 1 / 4;
  expected[3] = 1 / 16;
  expected[6] = 1 / 64;
  expect(result.pressure).toEqual(expected);
  expect(result.particleVelocity.slice(0, 3)).toEqual(new Float64Array([0.5, 0.25, 0.125]));
});

it('damps pressure next to each of the six faces by the centered-drag factor', () => {
  const dimensions = [3, 3, 3] as const;
  const result = advanceAcousticVolumeReference({
    dimensions,
    spacing: [1, 1, 1],
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    pressure: new Float32Array(27).fill(1),
    spongeWidth: 1,
    stepCount: 1
  });
  expect(result.pressure[getVolumeCell(dimensions, 1, 1, 1)]).toBe(1);
  for (const cell of [12, 14, 10, 16, 4, 22]) expect(result.pressure[cell]).toBe(5 / 11);
  expect(result.particleVelocity.every(value => value === 0)).toBe(true);
});

it('gives opposing traveling waves and half pressure at twice the radius at equal retarded time', () => {
  expect(getDAlembertPressure(3, 0, Math.PI / 6)).toBeCloseTo(0, 14);
  expect(getDAlembertPressure(0, 2, Math.PI / 6)).toBeCloseTo(0.5, 14);
  const near = getSphericalPressure(9, 17, 32);
  expect(near).toBeCloseTo(1 / 1152, 14);
  expect(getSphericalPressure(18, 26, 32)).toBeCloseTo(near / 2, 14);
  expect(getSphericalPressure(18, 17, 32)).toBe(0);
});
