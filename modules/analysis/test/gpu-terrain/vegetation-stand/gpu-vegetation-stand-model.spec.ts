// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUVegetationStandModel} from '../../../src/gpu-terrain/vegetation-stand/gpu-vegetation-stand-model';
import {
  getGPUVegetationStandModelParameterValues,
  getGPUVegetationStandSpeciesParameterValues,
  GPU_VEGETATION_STAND_PARAMETER_LENGTH,
  GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH,
  type GPUVegetationStandModelSettings,
  type GPUVegetationStandSpeciesSettings
} from '../../../src/gpu-terrain/vegetation-stand/vegetation-stand-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  FIRST_YEAR_PRIORITIES,
  OPTIMUM_CELL,
  REFERENCE_SPECIES,
  simulateVegetationStand,
  type StandCell
} from './vegetation-stand-oracle';

const ELEVATION_NO_DATA = 65535;

function encodeFixtureElevation(value: number): number {
  if (Number.isNaN(value)) return ELEVATION_NO_DATA;
  const word = (value + 2) / 2;
  // The fixture reserves 65535 for no-data and uses only exactly representable raw words.
  if (!Number.isInteger(word) || word < 0 || word >= ELEVATION_NO_DATA || word * 2 - 2 !== value) {
    throw new Error(
      `Fixture elevation ${value} cannot be represented by the calibrated uint32 raster`
    );
  }
  return word;
}

function createStandGraph(
  device: Device,
  width: number,
  height: number,
  speciesCount: number,
  maximumIterations: number
) {
  const resources: {destroy(): void}[] = [];
  const own = <Resource extends {destroy(): void}>(resource: Resource): Resource => {
    resources.push(resource);
    return resource;
  };
  const destroy = () => {
    const failures: unknown[] = [];
    for (const resource of resources.splice(0).reverse()) {
      try {
        resource.destroy();
      } catch (error) {
        failures.push(error);
      }
    }
    if (failures.length) throw new AggregateError(failures, 'Vegetation stand test cleanup failed');
  };
  function buildGraph() {
    const graph = new GPUCommandGraph(device, {id: 'vegetation-stand-test'});
    const cellCount = width * height;
    const grid = {
      width,
      height,
      affine: [4, 2, 20, 0, -3, 40] as const,
      pixelInterpretation: 'area' as const
    };
    const createField = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const buffer = own(createOutputBuffer(device, length));
      return {
        view: importGraphBuffer(graph, name, buffer, format, length),
        write: (values: readonly number[]) =>
          buffer.write(format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values)),
        read: () => (format === 'uint32' ? readUint32(buffer, length) : readFloat32(buffer, length))
      };
    };
    // Exercise source calibration/no-data in the buffer path and the published texture gather path.
    const elevation = createField('elevation', 'uint32', cellCount);
    const insolation = createField('insolation', 'float32', cellCount);
    const insolationValidity = createField('insolation-mask', 'uint32', cellCount);
    const usage = Texture.SAMPLE | Texture.COPY_DST;
    const texture = own(
      device.createTexture({id: 'moisture', format: 'r32float', width, height, usage})
    );
    const moisture = graph.createTextureView(
      graph.importTexture(
        {
          id: 'moisture',
          format: 'r32float',
          width,
          height,
          usage
        },
        texture
      )
    );
    const controls = own(
      new GPUParameterBuffer(device, {
        id: 'controls',
        format: 'uint32',
        length: GPU_VEGETATION_STAND_PARAMETER_LENGTH
      })
    );
    const speciesParameters = own(
      new GPUParameterBuffer(device, {
        id: 'species-parameters',
        format: 'float32',
        length: GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH * speciesCount
      })
    );
    const validity = createField('validity', 'uint32', cellCount);
    const statusValidity = createField('status-validity', 'uint32', 1);
    const iterationCount = createField('iteration-count', 'uint32', 1);
    const converged = createField('converged', 'uint32', 1);
    const iterationLimitReached = createField('iteration-limit-reached', 'uint32', 1);
    const species = Array.from({length: speciesCount}, (_, index) => ({
      biomass: createField(`biomass-${index}`, 'float32', cellCount),
      cover: createField(`cover-${index}`, 'float32', cellCount)
    }));
    const producer = new GPUVegetationStandModel({
      grid,
      elevation: {
        id: 'elevation',
        format: 'uint32',
        scale: 2,
        offset: -2,
        noDataValue: ELEVATION_NO_DATA,
        storage: {kind: 'buffer', values: elevation.view}
      },
      insolation: {
        id: 'insolation',
        format: 'float32',
        validity: insolationValidity.view,
        storage: {kind: 'buffer', values: insolation.view}
      },
      moisture: {id: 'moisture', format: 'float32', storage: {kind: 'texture', view: moisture}},
      parameters: controls.importToGraph(graph),
      speciesParameters: speciesParameters.importToGraph(graph),
      maximumIterations,
      output: {
        validity: validity.view,
        species: species.map(({biomass, cover}) => ({biomass: biomass.view, cover: cover.view})),
        status: {
          validity: statusValidity.view,
          iterationCount: iterationCount.view,
          converged: converged.view,
          iterationLimitReached: iterationLimitReached.view
        }
      }
    });
    graph.add(producer);
    const compiled = own(graph.compile());
    return {
      raster: producer.raster,
      prefillSpeciesOutputs() {
        const sentinel = new Array<number>(cellCount).fill(0.75);
        for (const {cover, biomass} of species) {
          cover.write(sentinel);
          biomass.write(sentinel);
        }
      },
      async run(
        cells: readonly StandCell[],
        settings: GPUVegetationStandModelSettings,
        parameters: readonly GPUVegetationStandSpeciesSettings[] | Float32Array<ArrayBuffer>
      ) {
        elevation.write(cells.map(cell => encodeFixtureElevation(cell.elevation)));
        insolation.write(cells.map(cell => cell.insolation));
        insolationValidity.write(cells.map(cell => (cell.valid === false ? 0 : 7)));
        texture.writeData(Float32Array.from(cells.map(cell => cell.moisture)));
        controls.write(getGPUVegetationStandModelParameterValues(settings));
        speciesParameters.write(
          parameters instanceof Float32Array
            ? parameters
            : getGPUVegetationStandSpeciesParameterValues(parameters)
        );
        submitGraph(device, compiled, undefined);
        const [flags, validTable, count, convergence, limit, outputs] = await Promise.all([
          validity.read(),
          statusValidity.read(),
          iterationCount.read(),
          converged.read(),
          iterationLimitReached.read(),
          Promise.all(
            species.map(async ({cover, biomass}) => ({
              cover: await cover.read(),
              biomass: await biomass.read()
            }))
          )
        ]);
        return {
          validity: flags,
          species: outputs,
          status: {
            validity: validTable[0],
            iterationCount: count[0],
            converged: convergence[0],
            iterationLimitReached: limit[0]
          }
        };
      },
      destroy
    };
  }

  try {
    return buildGraph();
  } catch (error) {
    try {
      destroy();
    } catch (cleanupError) {
      throw new AggregateError(
        [error, cleanupError],
        'Vegetation stand test setup and cleanup failed'
      );
    }
    throw error;
  }
}

function compareWithOracle(
  actual: Awaited<ReturnType<ReturnType<typeof createStandGraph>['run']>>,
  expected: ReturnType<typeof simulateVegetationStand>
) {
  expect([...actual.validity]).toEqual(expected.validity);
  expect(actual.status).toEqual(expected.status);
  for (const [speciesIndex, stand] of actual.species.entries()) {
    for (const [field, tolerance] of [
      ['cover', 2e-6],
      ['biomass', 1e-4]
    ] as const) {
      const reference = expected.species[speciesIndex][field];
      for (const [cell, value] of stand[field].entries()) {
        if (Number.isNaN(reference[cell])) expect(value).toBeNaN();
        else {
          expect(Number.isFinite(value)).toBe(true);
          expect(Math.abs(value - reference[cell])).toBeLessThanOrEqual(tolerance);
        }
      }
    }
  }
  for (const [cell, valid] of expected.validity.entries()) {
    if (!valid) continue;
    const coverSum = actual.species.reduce((total, stand) => total + stand.cover[cell], 0);
    expect(coverSum).toBeGreaterThanOrEqual(0);
    expect(coverSum).toBeLessThanOrEqual(1 + 2e-6);
  }
}

it('rejects fixture elevations that would round or collide with raw no-data', () => {
  expect(encodeFixtureElevation(10)).toBe(6);
  expect(encodeFixtureElevation(NaN)).toBe(65535);
  expect(() => encodeFixtureElevation(11)).toThrow(/Fixture elevation 11 cannot be represented/);
  expect(() => encodeFixtureElevation(Number.MIN_VALUE)).toThrow(/cannot be represented/);
  expect(() => encodeFixtureElevation(131068)).toThrow(
    /Fixture elevation 131068 cannot be represented/
  );
});

it.each([
  'add',
  'compile'
] as const)('releases acquired resources after graph %s fails', async stage => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const allocatedBuffers = vi.spyOn(device, 'createBuffer');
  const allocatedTextures = vi.spyOn(device, 'createTexture');
  const setupError = new Error(`fixture ${stage} failure`);
  const failSetup = () => {
    throw setupError;
  };
  const setup =
    stage === 'add'
      ? vi.spyOn(GPUCommandGraph.prototype, 'add').mockImplementationOnce(failSetup)
      : vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementationOnce(failSetup);
  try {
    expect(() => createStandGraph(device, 1, 1, 1, 0)).toThrow(setupError);
    const buffers = allocatedBuffers.mock.results.flatMap(result =>
      result.type === 'return' ? [result.value] : []
    );
    const textures = allocatedTextures.mock.results.flatMap(result =>
      result.type === 'return' ? [result.value] : []
    );
    expect(buffers.length).toBeGreaterThan(2);
    expect(textures).toHaveLength(1);
    expect([...buffers, ...textures].every(resource => resource.destroyed)).toBe(true);
  } finally {
    setup.mockRestore();
    allocatedTextures.mockRestore();
    allocatedBuffers.mockRestore();
  }
});

it('matches a mixed raster stand through odd, even, capped, zero, and invalid-table replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximumIterations = 4;
  const stand = createStandGraph(device, 3, 2, 2, maximumIterations);
  const species = [
    REFERENCE_SPECIES,
    {
      ...REFERENCE_SPECIES,
      moisture: {minimum: -1, optimum: 4, maximum: 8},
      shadeSensitivity: 0.25,
      maximumBiomass: 80
    }
  ];
  const cells = [
    OPTIMUM_CELL,
    {...OPTIMUM_CELL, moisture: 4},
    {...OPTIMUM_CELL, elevation: NaN},
    {elevation: 20, insolation: 10, moisture: 4},
    {...OPTIMUM_CELL, moisture: -4},
    {...OPTIMUM_CELL, valid: false}
  ];
  const controls = {yearCount: 3, seed: 0xf00382ab, scenario: 7};
  try {
    expect(stand.raster.metadata.affine).toEqual([4, 2, 20, 0, -3, 40]);
    expect(stand.raster.bands.map(band => band.id)).toEqual([
      'biomass-0',
      'cover-0',
      'biomass-1',
      'cover-1'
    ]);
    for (const yearCount of [1, 2, 7, 0, 3]) {
      const settings = {...controls, yearCount};
      compareWithOracle(
        await stand.run(cells, settings, species),
        simulateVegetationStand(3, 2, cells, species, settings, maximumIterations)
      );
    }
    const before = await stand.run(cells, controls, species);
    const corruptTable = getGPUVegetationStandSpeciesParameterValues(species);
    corruptTable[GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH + 14] = NaN;
    const invalid = await stand.run(cells, controls, corruptTable);
    expect(invalid.status).toEqual({
      validity: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0
    });
    expect([...invalid.validity]).toEqual([0, 0, 0, 0, 0, 0]);
    for (const {cover, biomass} of invalid.species) {
      expect([...cover]).toEqual([NaN, NaN, NaN, NaN, NaN, NaN]);
      expect([...biomass]).toEqual([NaN, NaN, NaN, NaN, NaN, NaN]);
    }
    const changedCells = cells.map((cell, index) => (index === 4 ? {...cell, moisture: 2} : cell));
    const changedSpecies = [species[0], {...species[1], recruitmentCover: 0.125}];
    compareWithOracle(
      await stand.run(changedCells, controls, changedSpecies),
      simulateVegetationStand(3, 2, changedCells, changedSpecies, controls, maximumIterations)
    );
    expect(await stand.run(cells, controls, species)).toEqual(before);
  } finally {
    stand.destroy();
  }
});

it('thins competing species and neither wraps rows nor treats diagonal cells as adjacent', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stand = createStandGraph(device, 2, 2, 2, 2);
  const first = {
    ...REFERENCE_SPECIES,
    recruitmentCover: 1,
    annualGrowthRate: 0,
    annualMortalityRate: 0
  };
  const species = [first, {...first, maximumBiomass: 80}];
  const masked = {...OPTIMUM_CELL, valid: false};
  // Cells 1 and 2 share neither row nor column but touch in flattened memory.
  const cells = [masked, OPTIMUM_CELL, OPTIMUM_CELL, masked];
  try {
    const controls = {yearCount: 1, seed: 42};
    const recruited = await stand.run(cells, controls, species);
    compareWithOracle(recruited, simulateVegetationStand(2, 2, cells, species, controls, 2));
    for (const cell of [1, 2]) {
      expect(recruited.species[0].cover[cell] + recruited.species[1].cover[cell]).toBe(1);
    }
    const secondYear = {...controls, yearCount: 2};
    const thinned = await stand.run(cells, secondYear, species);
    compareWithOracle(thinned, simulateVegetationStand(2, 2, cells, species, secondYear, 2));
    expect([...thinned.species[0].biomass]).toEqual([NaN, 10, 10, NaN]);
    expect([...thinned.species[1].biomass]).toEqual([NaN, 40, 40, NaN]);
  } finally {
    stand.destroy();
  }
});

it('publishes bare ground with an explicit zero budget, including a request exceeding that budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stand = createStandGraph(device, 1, 1, 1, 0);
  const cells = [{elevation: 20, insolation: 10, moisture: 4}];
  const species = [REFERENCE_SPECIES];
  try {
    for (const yearCount of [3, 0]) {
      const controls = {yearCount, seed: 12};
      stand.prefillSpeciesOutputs();
      compareWithOracle(
        await stand.run(cells, controls, species),
        simulateVegetationStand(1, 1, cells, species, controls, 0)
      );
    }
  } finally {
    stand.destroy();
  }
});

it('uses three suitability ramps and shades from the preceding year on a masked edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stand = createStandGraph(device, 4, 1, 1, 3);
  const cells = [
    OPTIMUM_CELL,
    OPTIMUM_CELL,
    {...OPTIMUM_CELL, insolation: -1},
    {elevation: 20, insolation: 10, moisture: 4}
  ];
  const species = [REFERENCE_SPECIES];
  try {
    const firstControls = {yearCount: 1, seed: 0};
    const first = await stand.run(cells, firstControls, species);
    compareWithOracle(first, simulateVegetationStand(4, 1, cells, species, firstControls, 3));
    const firstCell = first.species[0].cover.indexOf(0.5);
    const secondCell = 1 - firstCell;
    expect(firstCell === 0 || firstCell === 1).toBe(true);
    expect(first.species[0].cover[secondCell]).toBe(0);
    expect(first.species[0].cover[3]).toBe(0.0625);
    const finalControls = {...firstControls, yearCount: 3};
    const final = await stand.run(cells, finalControls, species);
    compareWithOracle(final, simulateVegetationStand(4, 1, cells, species, finalControls, 3));
    expect(final.species[0].cover[firstCell]).toBe(0.46875);
    expect(final.species[0].cover[secondCell]).toBe(0.234375);
  } finally {
    stand.destroy();
  }
});

it('pins addressed Philox winners within and across workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 258;
  const stand = createStandGraph(device, width, 1, 1, 1);
  const candidates = new Set<number>(FIRST_YEAR_PRIORITIES.map(([cell]) => cell));
  const cells = Array.from({length: width}, (_, cell) => ({
    ...OPTIMUM_CELL,
    valid: candidates.has(cell)
  }));
  const controls = {yearCount: 1, seed: 1};
  const species = [REFERENCE_SPECIES];
  try {
    const result = await stand.run(cells, controls, species);
    compareWithOracle(result, simulateVegetationStand(width, 1, cells, species, controls, 1));
    // Independently generated priorities select 1 over 0 and 256 over 255. Constant priorities
    // would select the lower index in each pair. The second pair straddles a 256-wide workgroup.
    expect(FIRST_YEAR_PRIORITIES.map(([cell]) => result.species[0].cover[cell])).toEqual([
      0, 0.5, 0, 0.5
    ]);
    const belowCutoff = cells.map((cell, index) =>
      index === 1 ? {...cell, insolation: 20 * 2 ** -20} : cell
    );
    const replay = await stand.run(belowCutoff, controls, species);
    compareWithOracle(replay, simulateVegetationStand(width, 1, belowCutoff, species, controls, 1));
    // Cell 1 would win if its seed could enter the contest, but that seed has cover 2^-21.
    expect(replay.species[0].cover.slice(0, 2)).toEqual([0.5, 0]);
  } finally {
    stand.destroy();
  }
});

it('self-thins established single-species cover independently of background mortality', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stand = createStandGraph(device, 1, 1, 1, 3);
  const cells = [OPTIMUM_CELL];
  const species = [
    {
      ...REFERENCE_SPECIES,
      recruitmentCover: 1,
      annualGrowthRate: 0,
      annualMortalityRate: 0,
      crowdingMortalityRate: 0.5
    }
  ];
  try {
    for (const [yearCount, cover, biomass] of [
      [1, 1, 20],
      [2, 0.5, 10],
      [3, 0.375, 7.5]
    ]) {
      const controls = {yearCount, seed: 5};
      const result = await stand.run(cells, controls, species);
      compareWithOracle(result, simulateVegetationStand(1, 1, cells, species, controls, 3));
      expect(result.species[0]).toEqual({cover: [cover], biomass: [biomass]});
    }
  } finally {
    stand.destroy();
  }
});

it('retains the extinction threshold exactly, clears lower cover, and allows re-establishment', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stand = createStandGraph(device, 1, 1, 1, 8);
  const cells = [OPTIMUM_CELL];
  const species = [
    {...REFERENCE_SPECIES, recruitmentCover: 1, annualGrowthRate: 0, annualMortalityRate: 15 / 16}
  ];
  try {
    for (const [yearCount, cover] of [
      [6, 2 ** -20],
      [7, 0],
      [8, 1]
    ]) {
      const controls = {yearCount, seed: 0};
      const result = await stand.run(cells, controls, species);
      compareWithOracle(result, simulateVegetationStand(1, 1, cells, species, controls, 8));
      expect(result.species[0].cover).toEqual([cover]);
    }
    const result = await stand.run(cells, {yearCount: 1, seed: 0}, [
      {...species[0], recruitmentCover: 2 ** -21}
    ]);
    expect(result.species[0].cover).toEqual([0]);
  } finally {
    stand.destroy();
  }
});
