// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURadiositySolve,
  type GPURadiosityHits
} from '../../../src/raster-analysis/view-factor-radiosity/gpu-radiosity-solve';
import {
  GPUViewFactorHits,
  type GPUViewFactorHitsOutput
} from '../../../src/raster-analysis/view-factor-radiosity/gpu-view-factor-hits';
import {
  getGPURadiositySolveParameterValues,
  getGPUViewFactorHitsParameterValues,
  type GPUViewFactorHitsSettings
} from '../../../src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createClosedBox,
  createCoaxialDiscs,
  createConcentricSpheres,
  createNoncontractingRows,
  createRoundedStall,
  solveRadiosityOracle
} from './radiosity-oracle';
import {createHitOutput, createSolveOutput, type CreateView} from './radiosity-test-ports';
import {
  createCanyon,
  parallelStripFactor,
  traceViewFactorOracle,
  type ViewFactorScene
} from './view-factor-oracle';

function createBindings(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  const bufferOf = (view: GraphDataView) => {
    const buffer = buffers.get(view.buffer.id);
    if (!buffer) throw new Error(`Missing test buffer for ${view.buffer.id}`);
    return buffer;
  };
  function bind<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    buffer: Buffer
  ) {
    buffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  }
  const output: CreateView = (name, format, length) =>
    bind(name, format, length, createOutputBuffer(device, length));
  function input<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: readonly number[]
  ) {
    const packed = format === 'float32' ? Float32Array.from(values) : Uint32Array.from(values);
    return bind(
      name,
      format,
      values.length,
      values.length ? createInputBuffer(device, packed) : createOutputBuffer(device, 1)
    );
  }
  const read = (view: GraphDataView) =>
    view.format === 'float32'
      ? readFloat32(bufferOf(view), view.length)
      : readUint32(bufferOf(view), view.length);
  async function status<Fields extends string>(ports: Record<Fields, GraphDataView<'uint32'>>) {
    const entries = Object.entries<GraphDataView<'uint32'>>(ports);
    return Object.fromEntries(
      await Promise.all(entries.map(async ([name, view]) => [name, (await read(view))[0]]))
    );
  }
  function destroy() {
    for (const buffer of buffers.values()) buffer.destroy();
  }
  return {graph, output, input, read, status, bufferOf, destroy};
}

type Bindings = ReturnType<typeof createBindings>;

function addHits(
  bindings: Bindings,
  scene: ViewFactorScene,
  options: {
    capacity: number;
    maximumVisibilityBytes?: number;
    maximumRayCells?: number;
    includeWalls?: boolean;
  }
) {
  const {width, height, elevation, cellSizes, seed, sampleCount} = scene;
  const grid = makeGPURasterMetadata({
    width,
    height,
    origin: [1e8, 2e8],
    cellSize: cellSizes,
    rowDirection: 'south'
  });
  const values = bindings.input('height', 'float32', elevation);
  const validity = bindings.input(
    'height-validity',
    'uint32',
    elevation.map(() => 1)
  );
  const parameters = bindings.input('hit-parameters', 'uint32', [
    ...getGPUViewFactorHitsParameterValues(grid, {seed})
  ]);
  const elementCount = elevation.length * (options.includeWalls === false ? 1 : 3);
  const output = createHitOutput(bindings.output, elementCount, options.capacity);
  bindings.graph.add(
    new GPUViewFactorHits({
      grid,
      elevation: {id: 'height', format: 'float32', storage: {kind: 'buffer', values}, validity},
      parameters,
      samplesPerElement: sampleCount,
      includeWalls: options.includeWalls,
      maximumRayCells: options.maximumRayCells,
      maximumVisibilityBytes: options.maximumVisibilityBytes ?? options.capacity * 8,
      output
    })
  );
  return {output, values, validity, parameters, grid};
}

function addSolve(
  bindings: Bindings,
  hits: GPURadiosityHits,
  emission: readonly number[],
  reflectance: readonly number[],
  maximumIterations: number,
  tolerance: number
) {
  const output = createSolveOutput(
    (name, format, length) => bindings.output(`solve-${name}`, format, length),
    emission.length
  );
  const source = bindings.input('emission', 'float32', emission);
  const albedo = bindings.input('reflectance', 'float32', reflectance);
  const parameters = new GPUParameterBuffer(bindings.graph.device, {
    id: 'tolerance',
    format: 'float32',
    length: 1,
    values: getGPURadiositySolveParameterValues(tolerance)
  });
  bindings.graph.add(
    new GPURadiositySolve({
      hits,
      emission: source,
      reflectance: albedo,
      parameters: parameters.importToGraph(bindings.graph),
      maximumIterations,
      output
    })
  );
  return {output, albedo, parameters};
}

async function readHitRows(bindings: Bindings, output: GPUViewFactorHitsOutput) {
  const [
    offsets,
    targets,
    weights,
    areas,
    sky,
    belowHorizon,
    rowSum,
    reciprocity,
    validity,
    status
  ] = await Promise.all([
    bindings.read(output.offsets),
    bindings.read(output.targets),
    bindings.read(output.weights),
    bindings.read(output.area),
    bindings.read(output.skyFraction),
    bindings.read(output.belowHorizonEscapeFraction),
    bindings.read(output.rowSum),
    bindings.read(output.reciprocityError),
    bindings.read(output.validity),
    bindings.status(output.status)
  ]);
  const rows = offsets.slice(0, -1).map((first, index) => {
    const last = offsets[index + 1];
    expect(last).toBeGreaterThanOrEqual(first);
    expect(last).toBeLessThanOrEqual(status['count']);
    const ids = targets.slice(first, last);
    expect(
      ids.every(
        (target, entry) => target < offsets.length - 1 && (entry === 0 || target > ids[entry - 1])
      )
    ).toBe(true);
    return new Map(ids.map((target, entry) => [target, weights[first + entry]]));
  });
  expect(offsets[0]).toBe(0);
  expect(offsets[offsets.length - 1]).toBe(status['count']);
  return {
    offsets,
    targets,
    weights,
    areas,
    sky,
    belowHorizon,
    rowSum,
    reciprocity,
    validity,
    status,
    rows
  };
}

function expectNear(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

const STEPPED_SCENE = {
  width: 3,
  height: 2,
  elevation: [3, 0, 1, 3, 2, -1],
  cellSizes: [1.25, 0.75],
  seed: 42,
  sampleCount: 256
} satisfies ViewFactorScene;

it('matches independent rectangle intersections, area-weighted reciprocity and a chained solve', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const {output, parameters: seed, grid} = addHits(bindings, STEPPED_SCENE, {capacity: 324});
  const elementCount = output.area.length;
  const emission = Array.from({length: elementCount}, (_, element) => 1 + (element % 5));
  const reflectance = emission.map(value => value / 10);
  const solve = addSolve(bindings, output, emission, reflectance, 18, 1e-4);
  const compiled = bindings.graph.compile();
  try {
    const submit = () => submitGraph(device, compiled, undefined);
    submit();
    const result = await readHitRows(bindings, output);
    const oracle = traceViewFactorOracle(STEPPED_SCENE);
    expect(result.areas).toEqual(oracle.areas);
    expect(result.status).toMatchObject({
      complete: 1,
      overflow: 0,
      unresolvedCount: 0,
      invalidCount: 0,
      approximation: 1
    });
    expect(result.status['requiredCount']).toBe(result.status['count']);
    expect(result.rows.some((row, index) => index % 3 === 2 && row.size > 0)).toBe(true);
    const oneSample = 1 / STEPPED_SCENE.sampleCount;
    for (const [index, row] of result.rows.entries()) {
      if (oracle.areas[index] === 0) {
        expect(result.validity[index]).toBe(0);
        expect(Number.isNaN(result.sky[index])).toBe(true);
        expect(Number.isNaN(result.belowHorizon[index])).toBe(true);
        expect(Number.isNaN(result.rowSum[index])).toBe(true);
      } else {
        expect(result.validity[index]).toBe(1);
        expectNear(result.sky[index], oracle.sky[index], oneSample);
        expectNear(result.belowHorizon[index], oracle.belowHorizon[index], oneSample);
        expectNear(result.rowSum[index], 1, 0);
      }
      const targetIds = new Set([...row.keys(), ...oracle.rows[index].keys()]);
      for (const target of targetIds) {
        expectNear(row.get(target) ?? 0, oracle.rows[index].get(target) ?? 0, oneSample);
      }
      const expectedReciprocity = Math.max(
        0,
        ...Array.from(row, ([target, factor]) =>
          Math.abs(
            result.areas[index] * factor -
              result.areas[target] * (result.rows[target].get(index) ?? 0)
          )
        )
      );
      expectNear(result.reciprocity[index], expectedReciprocity, 1e-6);
    }
    expect(result.reciprocity.some(value => value > 0.02)).toBe(true);

    const factors = result.rows.map(row => emission.map((_, element) => row.get(element) ?? 0));
    const reference = solveRadiosityOracle(
      factors,
      emission.map((value, index) => (result.validity[index] ? value : 0)),
      reflectance,
      18,
      1e-4
    );
    const radiosity = await bindings.read(solve.output.radiosity);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      converged: 1,
      complete: 1,
      inputIncomplete: 0
    });
    expectNear((await bindings.read(solve.output.residual))[0], reference.residual, 2e-6);
    expect(await bindings.read(solve.output.validity)).toEqual(result.validity);
    for (const [index, value] of radiosity.entries()) {
      if (result.validity[index]) expectNear(value, reference.radiosity[index], 2e-6);
      else expect(Number.isNaN(value)).toBe(true);
    }

    bindings.bufferOf(seed).write(getGPUViewFactorHitsParameterValues(grid, {seed: 321}));
    submit();
    const replay = await readHitRows(bindings, output);
    const newOracle = traceViewFactorOracle({...STEPPED_SCENE, seed: 321});
    expect(
      replay.sky.some((value, index) => Number.isFinite(value) && value !== result.sky[index])
    ).toBe(true);
    for (const [index, flag] of replay.validity.entries()) {
      if (flag) expectNear(replay.sky[index], newOracle.sky[index], oneSample);
    }
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});

it('matches the whole canyon floor sky factor and exchange between parallel walls', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {scene, wallHeight, floorElement, westElement, eastElements} = createCanyon(1024);
  const bindings = createBindings(device);
  const {output} = addHits(bindings, scene, {capacity: 8192});
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    const result = await readHitRows(bindings, output);
    const oracle = traceViewFactorOracle(scene, [floorElement, westElement]);
    expect(result.status).toMatchObject({complete: 1, overflow: 0, unresolvedCount: 0});
    expectNear(result.sky[floorElement], parallelStripFactor(1, wallHeight), 0.05);
    expectNear(result.sky[floorElement], oracle.sky[floorElement], 2 / scene.sampleCount);
    expectNear(result.rowSum[floorElement], 1, 0);
    const sumWall = (row: Map<number, number>) =>
      eastElements.reduce((sum, element) => sum + (row.get(element) ?? 0), 0);
    expectNear(sumWall(result.rows[westElement]), parallelStripFactor(wallHeight, 1), 0.05);
    expectNear(
      sumWall(result.rows[westElement]),
      sumWall(oracle.rows[westElement]),
      2 / scene.sampleCount
    );
  } finally {
    compiled.destroy();
    bindings.destroy();
  }
});

it('clamps sparse entries without renormalizing and rewrites overflow, no-data and solve status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const {output, values, validity} = addHits(bindings, STEPPED_SCENE, {
    capacity: 8,
    maximumVisibilityBytes: 15
  });
  const solve = addSolve(bindings, output, Array(18).fill(3), Array(18).fill(0), 1, 0);
  const trailing = 0x55aa1234;
  bindings.bufferOf(output.targets).write(new Uint32Array(8).fill(trailing));
  bindings.bufferOf(output.weights).write(new Float32Array(8).fill(-123));
  const compiled = bindings.graph.compile();
  try {
    const submit = () => submitGraph(device, compiled, undefined);
    submit();
    const result = await readHitRows(bindings, output);
    const oracle = traceViewFactorOracle(STEPPED_SCENE);
    const firstRow = oracle.rows.findIndex(row => row.size > 0);
    const [firstTarget, firstWeight] = [...oracle.rows[firstRow]][0];
    const required = oracle.rows.reduce((count, row) => count + row.size, 0);
    expect(result.status).toMatchObject({
      count: 1,
      requiredCount: required,
      overflow: 1,
      complete: 0,
      unresolvedCount: 0
    });
    expect(result.targets).toEqual([firstTarget, ...Array(7).fill(trailing)]);
    expect(result.weights).toEqual([firstWeight, ...Array(7).fill(-123)]);
    expectNear(
      result.rowSum[firstRow],
      oracle.sky[firstRow] + oracle.belowHorizon[firstRow] + firstWeight,
      0
    );
    expect(await bindings.status(solve.output.status)).toMatchObject({
      inputIncomplete: 1,
      invalidCount: 0
    });
    expect((await bindings.read(solve.output.radiosity)).every(Number.isNaN)).toBe(true);

    bindings.bufferOf(values).write(new Float32Array(6));
    bindings.bufferOf(validity).write(Uint32Array.of(1, 0, 1, 1, 1, 1));
    submit();
    const missing = await readHitRows(bindings, output);
    expect(missing.status).toMatchObject({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      invalidCount: 1,
      complete: 0
    });
    expect(missing.status['unresolvedCount']).toBeGreaterThan(0);
    expect(Number.isNaN(missing.sky[3])).toBe(true);

    bindings.bufferOf(validity).write(new Uint32Array(6).fill(1));
    submit();
    const flat = await readHitRows(bindings, output);
    expect(flat.status).toMatchObject({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      invalidCount: 0,
      unresolvedCount: 0,
      complete: 1
    });
    expect(flat.targets).toEqual(result.targets);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      invalidCount: 0,
      inputIncomplete: 0,
      complete: 1
    });
    expect((await bindings.read(solve.output.radiosity)).filter(Number.isFinite)).toEqual(
      Array(6).fill(3)
    );
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});

it.each([
  {maximumRayCells: 1, includeWalls: true, elevation: [0, 0, 0, 0]},
  {maximumRayCells: 5, includeWalls: false, elevation: [9, 0, 0, 9]}
])('accounts for unresolved crossings with DDA limit $maximumRayCells and walls $includeWalls', async options => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const {output} = addHits(
    bindings,
    {
      width: 4,
      height: 1,
      elevation: options.elevation,
      cellSizes: [1, 1],
      seed: 30,
      sampleCount: 64
    },
    {...options, capacity: 1}
  );
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    const status = await bindings.status(output.status);
    expect(status).toMatchObject({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      complete: 0,
      invalidCount: 0
    });
    expect(status['unresolvedCount']).toBeGreaterThan(0);
    expect(
      (await bindings.read(output.rowSum)).some(value => Number.isFinite(value) && value < 1)
    ).toBe(true);
  } finally {
    compiled.destroy();
    bindings.destroy();
  }
});

function importFactors(
  bindings: Bindings,
  factors: readonly (readonly number[])[]
): GPURadiosityHits {
  const offsets = [0];
  const targets: number[] = [];
  const weights: number[] = [];
  for (const row of factors) {
    for (const [target, weight] of row.entries()) {
      if (weight === 0) continue;
      targets.push(target);
      weights.push(weight);
    }
    offsets.push(targets.length);
  }
  return {
    offsets: bindings.input('offsets', 'uint32', offsets),
    targets: bindings.input('targets', 'uint32', targets),
    weights: bindings.input('weights', 'float32', weights),
    validity: bindings.input(
      'hit-validity',
      'uint32',
      factors.map(() => 1)
    ),
    status: {complete: bindings.input('complete', 'uint32', [1])}
  };
}

const discs = createCoaxialDiscs();
const spheres = createConcentricSpheres();
it.each([
  {name: 'closed box', fixture: createClosedBox(), exact: undefined},
  {name: 'coaxial discs', fixture: discs, exact: discs.exact},
  {name: 'concentric spheres', fixture: spheres, exact: spheres.exact}
])('agrees with the dense reference and physical invariant for $name', async ({
  name,
  fixture,
  exact
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const {factors, emission, reflectance} = fixture;
  const hits = importFactors(bindings, factors);
  const tolerance = 1e-5;
  const solve = addSolve(bindings, hits, emission, reflectance, 40, tolerance);
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    const reference = solveRadiosityOracle(factors, emission, reflectance, 40, tolerance);
    const radiosity = await bindings.read(solve.output.radiosity);
    const status = await bindings.status(solve.output.status);
    expect(status).toMatchObject({
      converged: 1,
      iterationLimitReached: 0,
      invalidCount: 0,
      complete: 1,
      inputIncomplete: 0
    });
    expect(Math.abs(status['iterationCount'] - reference.iterationCount)).toBeLessThanOrEqual(1);
    expect((await bindings.read(solve.output.residual))[0]).toBeLessThanOrEqual(tolerance);
    for (const [index, value] of radiosity.entries())
      expectNear(value, reference.radiosity[index], 2e-5);
    if (exact) {
      for (const [index, value] of radiosity.entries()) expectNear(value, exact[index], 2e-5);
    }
    if (name === 'closed box') {
      const absorbed = factors.reduce(
        (total, row, index) =>
          total +
          (1 - reflectance[index]) *
            row.reduce((sum, factor, target) => sum + factor * radiosity[target], 0),
        0
      );
      expectNear(
        absorbed,
        emission.reduce((sum, value) => sum + value, 0),
        6e-5
      );
    }

    bindings
      .bufferOf(solve.albedo)
      .write(Float32Array.from(reflectance, (_, index) => (index === 0 ? 1 : 0)));
    submitGraph(device, compiled, undefined);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      invalidCount: 1,
      converged: 0,
      complete: 0,
      iterationCount: 0
    });
    expect(Number.isNaN((await bindings.read(solve.output.residual))[0])).toBe(true);
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});

it.each([
  0, 2
])('reports the residual of the actual iterate at budget %i', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const factors = [
    [0, 1],
    [1, 0]
  ];
  const emission = [4, 0];
  const reflectance = [0.5, 0.5];
  const expected = solveRadiosityOracle(factors, emission, reflectance, maximumIterations, 0);
  const bindings = createBindings(device);
  const hits = importFactors(bindings, factors);
  const solve = addSolve(bindings, hits, emission, reflectance, maximumIterations, 0);
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    expect(await bindings.read(solve.output.radiosity)).toEqual(expected.radiosity);
    expect(await bindings.read(solve.output.residual)).toEqual([expected.residual]);
    expect(await bindings.read(solve.output.validity)).toEqual([1, 1]);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      iterationCount: maximumIterations,
      iterationLimitReached: 1,
      approximation: 1,
      converged: 0,
      complete: 0
    });
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});

it('includes the last residual workgroup and rejects malformed CSR on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const elementCount = 257;
  const hits = {
    offsets: bindings.input(
      'offsets',
      'uint32',
      Array.from({length: elementCount + 1}, (_, index) => Number(index > 0))
    ),
    targets: bindings.input('targets', 'uint32', [elementCount - 1]),
    weights: bindings.input('weights', 'float32', [1]),
    validity: bindings.input('hit-validity', 'uint32', Array(elementCount).fill(1)),
    status: {complete: bindings.input('complete', 'uint32', [1])}
  };
  const emission = Array<number>(elementCount).fill(0);
  emission[elementCount - 1] = 7;
  const solve = addSolve(bindings, hits, emission, Array(elementCount).fill(0.5), 4, 0);
  const compiled = bindings.graph.compile();
  try {
    const submit = () => submitGraph(device, compiled, undefined);
    submit();
    const radiosity = await bindings.read(solve.output.radiosity);
    expect(radiosity[0]).toBe(3.5);
    expect(radiosity[elementCount - 1]).toBe(7);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      converged: 1,
      iterationCount: 2,
      invalidCount: 0
    });

    bindings.bufferOf(hits.targets).write(Uint32Array.of(elementCount));
    submit();
    expect(await bindings.status(solve.output.status)).toMatchObject({
      converged: 0,
      iterationCount: 0,
      invalidCount: 1
    });
    expect((await bindings.read(solve.output.radiosity)).every(Number.isNaN)).toBe(true);

    bindings.bufferOf(hits.targets).write(Uint32Array.of(elementCount - 1));
    solve.parameters.write(getGPURadiositySolveParameterValues(7));
    submit();
    expect(await bindings.status(solve.output.status)).toMatchObject({
      converged: 1,
      iterationCount: 0,
      invalidCount: 0
    });
    expect(await bindings.read(solve.output.residual)).toEqual([7]);
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});

it('keeps below-horizon escape out of the unobstructed wall sky factor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const scene = {
    width: 2,
    height: 1,
    elevation: [100, 0],
    cellSizes: [1, 1],
    seed: 212,
    sampleCount: 4096
  } satisfies ViewFactorScene;
  const {output} = addHits(bindings, scene, {capacity: 8});
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    const result = await readHitRows(bindings, output);
    const wall = 1;
    const oracle = traceViewFactorOracle(scene, [wall]);
    const oneSample = 1 / scene.sampleCount;
    expect(result.status).toMatchObject({complete: 1, overflow: 0});
    expect(result.areas[wall]).toBe(100);
    expectNear(result.sky[wall], 0.5, 0.025);
    expectNear(result.sky[wall], oracle.sky[wall], oneSample);
    expect(result.belowHorizon[wall]).toBeGreaterThan(0.45);
    expectNear(result.belowHorizon[wall], oracle.belowHorizon[wall], oneSample);
    const floorHit = result.rows[wall].get(3) ?? 0;
    expect(floorHit).toBeGreaterThan(0);
    expectNear(floorHit, oracle.rows[wall].get(3) ?? 0, oneSample);
    expectNear(result.rowSum[wall], result.sky[wall] + result.belowHorizon[wall] + floorHit, 0);
    expect(result.rowSum[wall]).toBe(1);
  } finally {
    compiled.destroy();
    bindings.destroy();
  }
});

it('preserves local relief under calibration and replays affine and raw no-data changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const scene = {
    width: 2,
    height: 1,
    elevation: [3, 4.5],
    cellSizes: [1, 1],
    seed: 85,
    sampleCount: 256
  } satisfies ViewFactorScene;
  const {output, grid, parameters, values} = addHits(bindings, scene, {capacity: 12});
  const compiled = bindings.graph.compile();
  try {
    const submit = () => submitGraph(device, compiled, undefined);
    const updateParameters = (updatedGrid: typeof grid, settings: GPUViewFactorHitsSettings = {}) =>
      bindings
        .bufferOf(parameters)
        .write(getGPUViewFactorHitsParameterValues(updatedGrid, {seed: scene.seed, ...settings}));
    submit();
    const ordinary = await readHitRows(bindings, output);
    expect(ordinary.status).toMatchObject({complete: 1, overflow: 0});
    expect(ordinary.areas).toEqual([1, 1.5, 0, 1, 0, 0]);
    expect(ordinary.rows[0].get(1)).toBeGreaterThan(0);

    bindings.bufferOf(values).write(Float32Array.of(12000002, 12000003));
    updateParameters(grid, {scale: 1.5, offset: -18000000});
    submit();
    const encoded = await readHitRows(bindings, output);
    expect(encoded.status).toEqual(ordinary.status);
    expect(encoded.areas).toEqual(ordinary.areas);
    expect(encoded.sky).toEqual(ordinary.sky);
    expect(encoded.belowHorizon).toEqual(ordinary.belowHorizon);
    expect(encoded.rows).toEqual(ordinary.rows);

    updateParameters(grid, {scale: 1.5, offset: -18000000, noDataValue: 12000002});
    submit();
    const missing = await readHitRows(bindings, output);
    expect(missing.status).toMatchObject({complete: 0, invalidCount: 1});
    expect(missing.areas.slice(0, 3)).toEqual([0, 0, 0]);
    expect(Number.isNaN(missing.sky[0])).toBe(true);

    bindings.bufferOf(values).write(Float32Array.of(0, 0));
    updateParameters(grid);
    submit();
    expect((await readHitRows(bindings, output)).areas).toEqual([1, 0, 0, 1, 0, 0]);
    const [, rowX, originX, columnY, rowY, originY] = grid.affine;
    updateParameters({...grid, affine: [2, rowX, originX, columnY, rowY, originY]});
    submit();
    const wider = await readHitRows(bindings, output);
    expect(wider.areas).toEqual([2, 0, 0, 2, 0, 0]);
    expect(wider.status).toMatchObject({complete: 1, invalidCount: 0, count: 0});
  } finally {
    compiled.destroy();
    bindings.destroy();
  }
});

it('preserves a wall whose raw height difference is subnormal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const cellSize = 2 ** -23;
  const scene = {
    width: 2,
    height: 1,
    elevation: [2 ** -126, 2 ** -126 + 2 ** -149],
    cellSizes: [cellSize, cellSize],
    seed: 85,
    sampleCount: 64
  } satisfies ViewFactorScene;
  const {output, grid, parameters} = addHits(bindings, scene, {capacity: 12});
  const compiled = bindings.graph.compile();
  try {
    bindings
      .bufferOf(parameters)
      .write(getGPUViewFactorHitsParameterValues(grid, {seed: scene.seed, scale: 2 ** 126}));
    submitGraph(device, compiled, undefined);
    const result = await readHitRows(bindings, output);
    expect(result.areas).toEqual([cellSize ** 2, cellSize ** 2, 0, cellSize ** 2, 0, 0]);
    expect(result.validity).toEqual([1, 1, 0, 1, 0, 0]);
    expect(result.status).toMatchObject({complete: 1, invalidCount: 0});
  } finally {
    compiled.destroy();
    bindings.destroy();
  }
});

it('distinguishes a subnormal no-data sentinel from either sign of zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const smallestPositiveHeight = 2 ** -149;
  const scene = {
    width: 3,
    height: 1,
    elevation: [0, -0, smallestPositiveHeight],
    cellSizes: [1, 1],
    seed: 85,
    sampleCount: 64
  } satisfies ViewFactorScene;
  const {output, grid, parameters} = addHits(bindings, scene, {capacity: 12});
  const compiled = bindings.graph.compile();
  try {
    const run = async (noDataValue: number) => {
      bindings
        .bufferOf(parameters)
        .write(getGPUViewFactorHitsParameterValues(grid, {seed: scene.seed, noDataValue}));
      submitGraph(device, compiled, undefined);
      return readHitRows(bindings, output);
    };
    const subnormal = await run(smallestPositiveHeight);
    expect(subnormal.areas).toEqual([1, 0, 0, 1, 0, 0, 0, 0, 0]);
    expect(subnormal.status).toMatchObject({complete: 0, invalidCount: 1});
    const zero = await run(-0);
    expect(zero.areas).toEqual([0, 0, 0, 0, 0, 0, 1, 0, 0]);
    expect(zero.status).toMatchObject({complete: 0, invalidCount: 2});
  } finally {
    compiled.destroy();
    bindings.destroy();
  }
});

it('reports a finite budget exit when rounding stalls above the requested tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const {factors, emission, reflectance, maximumIterations} = createRoundedStall();
  const solve = addSolve(
    bindings,
    importFactors(bindings, factors),
    emission,
    reflectance,
    maximumIterations,
    0
  );
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    expect(await bindings.read(solve.output.radiosity)).toEqual([16777216, 1]);
    expect(await bindings.read(solve.output.residual)).toEqual([0.5]);
    expect(await bindings.read(solve.output.validity)).toEqual([1, 1]);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      invalidCount: 0,
      complete: 0,
      converged: 0,
      iterationLimitReached: 1,
      approximation: 1,
      iterationCount: maximumIterations
    });
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});

it('reports the analytic normal residual when a much larger reflected term cancels the estimate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const emission = [2 ** -110, 2];
  const solve = addSolve(
    bindings,
    importFactors(bindings, [
      [0, 1],
      [0, 0]
    ]),
    emission,
    [0.5, 0],
    2,
    0
  );
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    expect(await bindings.read(solve.output.radiosity)).toEqual([1, 2]);
    expect(await bindings.read(solve.output.residual)).toEqual([2 ** -110]);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      complete: 0,
      converged: 0,
      iterationCount: 2,
      iterationLimitReached: 1
    });

    solve.parameters.write(getGPURadiositySolveParameterValues(2 ** -110));
    submitGraph(device, compiled, undefined);
    expect(await bindings.read(solve.output.residual)).toEqual([2 ** -110]);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      complete: 1,
      converged: 1,
      iterationCount: 2,
      iterationLimitReached: 0
    });
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});

it('rejects the noncontracting large-first rows and accepts them after reducing reflectance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bindings = createBindings(device);
  const {factors, emission, reflectance} = createNoncontractingRows();
  const solve = addSolve(bindings, importFactors(bindings, factors), emission, reflectance, 6, 0);
  const compiled = bindings.graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      invalidCount: 5,
      inputIncomplete: 0,
      complete: 0,
      converged: 0,
      iterationCount: 0
    });
    expect((await bindings.read(solve.output.radiosity)).every(Number.isNaN)).toBe(true);
    expect(Number.isNaN((await bindings.read(solve.output.residual))[0])).toBe(true);

    bindings.bufferOf(solve.albedo).write(Float32Array.from(reflectance, () => 0.5));
    submitGraph(device, compiled, undefined);
    expect(await bindings.status(solve.output.status)).toMatchObject({
      invalidCount: 0,
      inputIncomplete: 0,
      iterationCount: 6,
      iterationLimitReached: 1
    });
    expect(await bindings.read(solve.output.validity)).toEqual([1, 1, 1, 1, 1]);
  } finally {
    compiled.destroy();
    solve.parameters.destroy();
    bindings.destroy();
  }
});
