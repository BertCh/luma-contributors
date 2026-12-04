// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPULabelSurfaceNetsMesh} from '../../../src/gpu-spatial-analysis/indexed-mesh-handoffs/index';
import {
  getGPUMeshSamplingParameterValues,
  GPUMeshSampling,
  GPU_MESH_SAMPLING_PARAMETER_LENGTH,
  type GPUMeshSamplingOutput
} from '../../../src/gpu-spatial-analysis/mesh-sampling/index';
import {MESH_SAMPLING_INTERPOLATION_WGSL} from '../../../src/gpu-spatial-analysis/mesh-sampling/mesh-sampling-kernels';
import {
  GPULabelSurfaceNets,
  type GPULabelSurfaceNetsOutput
} from '../../../src/raster-analysis/label-surface-nets/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createPaddedQueryFixture} from '../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {
  COLLINEAR_POSITIONS,
  createMeshSamplingOutput,
  CYCLIC_TRIANGLES,
  MESH_FRAME,
  SUBNORMAL_AREA_POSITIONS,
  WEIGHTED_MESH,
  type SamplingTuple
} from './mesh-sampling-fixture';
import {createMeshSamplingReference, getMeshSamplingDraws} from './mesh-sampling-reference';

type TestFixture = ReturnType<typeof createPaddedQueryFixture>;

function createDynamicWord(
  fixture: TestFixture,
  name: string,
  initialValue: number,
  onTestFinished: (cleanup: () => void) => void
) {
  const buffer = createInputBuffer(fixture.graph.device, new Uint32Array([initialValue]));
  onTestFinished(() => buffer.destroy());
  return {
    view: importGraphBuffer(fixture.graph, name, buffer, 'uint32'),
    write: (value: number) => buffer.write(new Uint32Array([value]))
  };
}

function createMesh(
  fixture: TestFixture,
  positions: readonly SamplingTuple[],
  triangles: readonly SamplingTuple[],
  liveVertexCount: number,
  liveTriangleCount: number
) {
  const scalar = (name: string, value: number) =>
    fixture.input(name, 'uint32', new Uint32Array([value]));
  return {
    frame: MESH_FRAME,
    positions: fixture.input('mesh-positions', 'float32x3', new Float32Array(positions.flat())),
    triangles: fixture.input('mesh-triangles', 'uint32x3', new Uint32Array(triangles.flat())),
    status: {
      count: scalar('mesh-count', liveTriangleCount),
      requiredCount: scalar('mesh-required-count', liveTriangleCount),
      vertexCount: scalar('mesh-vertex-count', liveVertexCount),
      requiredVertexCount: scalar('mesh-required-vertex-count', liveVertexCount),
      overflow: scalar('mesh-overflow', 0),
      complete: scalar('mesh-complete', 1)
    }
  };
}

async function readSamples(fixture: TestFixture, output: GPUMeshSamplingOutput) {
  const [ids, positions, sourceTriangleRows, barycentricCoordinates, validity, status] =
    await Promise.all([
      fixture.read(output.ids),
      fixture.read(output.positions),
      fixture.read(output.sourceTriangleRows),
      fixture.read(output.barycentricCoordinates),
      fixture.read(output.validity),
      fixture.readRows(Object.values(output.status))
    ]);
  return {ids, positions, sourceTriangleRows, barycentricCoordinates, validity, status};
}

function expectSample(
  result: Awaited<ReturnType<typeof readSamples>>,
  row: number,
  sampleId: number,
  expected: NonNullable<ReturnType<ReturnType<typeof createMeshSamplingReference>>>
) {
  expect(result.ids[row]).toBe(sampleId);
  expect(result.validity[row]).toBe(1);
  expect(result.sourceTriangleRows[row]).toBe(expected.sourceTriangleRow);
  expect(result.barycentricCoordinates.slice(3 * row, 3 * row + 3)).toEqual(
    expected.barycentricCoordinates
  );
  for (const [axis, coordinate] of expected.positions.entries()) {
    expect(Math.abs(result.positions[3 * row + axis] - coordinate)).toBeLessThanOrEqual(3e-6);
  }
}

function expectMissingTail(result: Awaited<ReturnType<typeof readSamples>>, start: number) {
  expect(result.ids.slice(start).every(id => id === 0xffffffff)).toBe(true);
  expect(result.sourceTriangleRows.slice(start).every(triangle => triangle === 0xffffffff)).toBe(
    true
  );
  expect(result.validity.slice(start).every(value => value === 0)).toBe(true);
  expect(result.positions.slice(3 * start).every(Number.isNaN)).toBe(true);
  expect(result.barycentricCoordinates.slice(3 * start).every(Number.isNaN)).toBe(true);
}

it('matches a 3D area oracle and preserves sample IDs, barycentrics and XYZ across chunk layouts', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  onTestFinished(fixture.destroy);
  const {graph} = fixture;
  const {positions, triangles, liveTriangleCount, liveVertexCount} = WEIGHTED_MESH;
  const mesh = createMesh(fixture, positions, triangles, liveVertexCount, liveTriangleCount);
  const seed = 0xdeadbeef;
  const scenario = 0x80000001;
  const sampleCount = 4096;
  const startId = 113;
  const parameters = fixture.input(
    'parameters',
    'uint32',
    getGPUMeshSamplingParameterValues(seed, scenario, startId)
  );
  const full = createMeshSamplingOutput(fixture.output, sampleCount + 3, 'full');
  graph.add(new GPUMeshSampling({id: 'full', mesh, parameters, sampleCount, output: full}));
  let nextStart = startId;
  const chunks = [17, 1014, 3065].map((length, chunkIndex) => {
    const id = `chunk-${chunkIndex}`;
    const output = createMeshSamplingOutput(fixture.output, length, id);
    const chunkParameters = fixture.input(
      `${id}-parameters`,
      'uint32',
      getGPUMeshSamplingParameterValues(seed, scenario, nextStart)
    );
    graph.add(
      new GPUMeshSampling({id, mesh, parameters: chunkParameters, sampleCount: length, output})
    );
    nextStart += length;
    return output;
  });
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());
  const {whole, split} = await fixture.submitTwice(compiled, async () => ({
    whole: await readSamples(fixture, full),
    split: await Promise.all(chunks.map(output => readSamples(fixture, output)))
  }));
  expect(whole.status).toEqual([sampleCount, sampleCount, 0, 1, 0, 0, 1, 0]);
  for (const [chunkIndex, length] of [17, 1014, 3065].entries()) {
    expect(split[chunkIndex].status).toEqual([length, length, 0, 1, 0, 0, 1, 0]);
  }
  for (const [field, components] of [
    ['ids', 1],
    ['positions', 3],
    ['sourceTriangleRows', 1],
    ['barycentricCoordinates', 3],
    ['validity', 1]
  ] as const) {
    expect(split.flatMap(chunk => chunk[field])).toEqual(
      whole[field].slice(0, components * sampleCount)
    );
  }
  expectMissingTail(whole, sampleCount);
  const reference = createMeshSamplingReference(
    positions,
    triangles,
    liveVertexCount,
    liveTriangleCount
  );
  let verticalSamples = 0;
  const barycentricSums = [0, 0, 0];
  for (let row = 0; row < sampleCount; row++) {
    const sampleId = startId + row;
    expectSample(
      whole,
      row,
      sampleId,
      reference(...getMeshSamplingDraws(seed, scenario, sampleId))!
    );
    if (whole.sourceTriangleRows[row] === 3) verticalSamples++;
    for (let lane = 0; lane < 3; lane++) {
      barycentricSums[lane] += whole.barycentricCoordinates[3 * row + lane];
    }
  }
  // The vertical, reversed-winding face has four times the area and zero projected XY area.
  expect(Math.abs(verticalSamples / sampleCount - 4 / 5)).toBeLessThan(0.025);
  // A uniform triangle has its centroid at three equal barycentric weights.
  for (const sum of barycentricSums) {
    expect(Math.abs(sum / sampleCount - 1 / 3)).toBeLessThan(0.02);
  }
}, 60_000);

it('selects source rows across uint32 carries and the published scan block boundary', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  onTestFinished(fixture.destroy);
  const {graph} = fixture;
  // The cross product is finite, while directly squaring its magnitude would overflow float32.
  const positions = [
    [0, 0, 0],
    [2 ** 43, 0, 0],
    [0, 2 ** 42, 0]
  ] as const;
  const triangles = Array.from({length: 513}, () => [0, 1, 2] as const);
  const mesh = createMesh(fixture, positions, triangles, positions.length, triangles.length);
  const seed = 93821;
  const scenario = 41;
  const sampleCount = 512;
  const sampleIdOffset = 0xfffffdff;
  const parameters = fixture.input(
    'parameters',
    'uint32',
    getGPUMeshSamplingParameterValues(seed, scenario, sampleIdOffset)
  );
  const output = createMeshSamplingOutput(fixture.output, sampleCount);
  graph.add(new GPUMeshSampling({mesh, parameters, sampleCount, output}));
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled, undefined);
  const result = await readSamples(fixture, output);
  const reference = createMeshSamplingReference(
    positions,
    triangles,
    positions.length,
    triangles.length
  );
  for (let row = 0; row < sampleCount; row++) {
    const sampleId = sampleIdOffset + row;
    expectSample(
      result,
      row,
      sampleId,
      reference(...getMeshSamplingDraws(seed, scenario, sampleId))!
    );
  }
  expect(result.ids.at(-1)).toBe(0xfffffffe);
  expect(result.sourceTriangleRows.some(row => row >= 256)).toBe(true);
  expect(result.status).toEqual([sampleCount, sampleCount, 0, 1, 0, 0, 1, 0]);
}, 60_000);

it('rewrites compact status and clears stale data after live mesh or random parameters change', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  onTestFinished(fixture.destroy);
  const {graph} = fixture;
  const {triangles, liveTriangleCount, liveVertexCount} = WEIGHTED_MESH;
  const positions = [...WEIGHTED_MESH.positions.slice(0, 6), [NaN, 500, 500] as const];
  const mesh = createMesh(fixture, positions, triangles, liveVertexCount, liveTriangleCount);
  const setLiveStatus = (name: string, value: number) =>
    createDynamicWord(fixture, name, value, onTestFinished);
  const liveTriangles = setLiveStatus('live-triangles', liveTriangleCount);
  const requiredTriangles = setLiveStatus('required-triangles', liveTriangleCount);
  const liveVertices = setLiveStatus('live-vertices', liveVertexCount);
  const requiredVertices = setLiveStatus('required-vertices', liveVertexCount);
  const upstreamComplete = setLiveStatus('upstream-complete', 1);
  const upstreamOverflow = setLiveStatus('upstream-overflow', 0);
  const smoothingConverged = setLiveStatus('smoothing-converged', 1);
  const smoothingLimit = setLiveStatus('smoothing-limit', 0);
  const smoothingIterations = setLiveStatus('smoothing-iterations', 5);
  const liveMesh = {
    ...mesh,
    status: {
      ...mesh.status,
      count: liveTriangles.view,
      requiredCount: requiredTriangles.view,
      vertexCount: liveVertices.view,
      requiredVertexCount: requiredVertices.view,
      complete: upstreamComplete.view,
      overflow: upstreamOverflow.view,
      iterationCount: smoothingIterations.view,
      converged: smoothingConverged.view,
      iterationLimitReached: smoothingLimit.view
    }
  };
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'uint32',
    length: GPU_MESH_SAMPLING_PARAMETER_LENGTH
  });
  onTestFinished(() => parameterBuffer.destroy());
  const parameters = parameterBuffer.importToGraph(graph);
  const output = createMeshSamplingOutput(fixture.output, 8);
  const shortCapacity = createMeshSamplingOutput(fixture.output, 6, 'short');
  const zeroCapacity = createMeshSamplingOutput(fixture.output, 0, 'zero-capacity');
  const zeroRequest = createMeshSamplingOutput(fixture.output, 2, 'zero-request');
  graph.add(new GPUMeshSampling({mesh: liveMesh, parameters, sampleCount: 8, output}));
  graph.add(
    new GPUMeshSampling({
      id: 'short',
      mesh: liveMesh,
      parameters,
      sampleCount: 8,
      output: shortCapacity
    })
  );
  graph.add(
    new GPUMeshSampling({
      id: 'zero-capacity',
      mesh: liveMesh,
      parameters,
      sampleCount: 8,
      output: zeroCapacity
    })
  );
  graph.add(
    new GPUMeshSampling({
      id: 'zero-request',
      mesh: liveMesh,
      parameters,
      sampleCount: 0,
      output: zeroRequest
    })
  );
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());
  const submit = () => {
    submitGraph(device, compiled, undefined);
    return readSamples(fixture, output);
  };
  const firstSeed = 0x87654321;
  const secondSeed = 193;
  const scenario = 88;
  parameterBuffer.write(getGPUMeshSamplingParameterValues(firstSeed, scenario));
  const first = await submit();
  const certified = [8, 8, 0, 1, 0, 0, 1, 0];
  expect(first.status).toEqual(certified);
  expect(await fixture.readRows(Object.values(shortCapacity.status))).toEqual([
    6, 8, 1, 0, 0, 0, 1, 0
  ]);
  expect(await fixture.readRows(Object.values(zeroCapacity.status))).toEqual([
    0, 8, 1, 0, 0, 0, 0, 0
  ]);
  const noDraws = await readSamples(fixture, zeroRequest);
  expect(noDraws.status).toEqual([0, 0, 0, 1, 0, 0, 0, 0]);
  expectMissingTail(noDraws, 0);

  parameterBuffer.write(getGPUMeshSamplingParameterValues(secondSeed, scenario));
  const differentSeed = await submit();
  const reference = createMeshSamplingReference(
    positions,
    triangles,
    liveVertexCount,
    liveTriangleCount
  );
  const nextSampleId = 8;
  parameterBuffer.write(getGPUMeshSamplingParameterValues(secondSeed, scenario, nextSampleId));
  const nextRange = await submit();
  expect(nextRange.status).toEqual(certified);
  for (let row = 0; row < 8; row++) {
    expectSample(first, row, row, reference(...getMeshSamplingDraws(firstSeed, scenario, row))!);
    expectSample(
      differentSeed,
      row,
      row,
      reference(...getMeshSamplingDraws(secondSeed, scenario, row))!
    );
    const sampleId = nextSampleId + row;
    expectSample(
      nextRange,
      row,
      sampleId,
      reference(...getMeshSamplingDraws(secondSeed, scenario, sampleId))!
    );
  }
  expect(differentSeed.barycentricCoordinates).not.toEqual(first.barycentricCoordinates);

  // A representable base whose last requested ID would be the reserved key.
  parameterBuffer.write(getGPUMeshSamplingParameterValues(secondSeed, scenario, 0xfffffff8));
  const rejectedRange = await submit();
  expect(rejectedRange.status).toEqual([0, 0, 0, 0, 1, 0, 0, 0]);
  expectMissingTail(rejectedRange, 0);
  parameterBuffer.write(new Uint32Array([secondSeed, scenario, 0xffffffff]));
  expect((await submit()).status).toEqual(rejectedRange.status);
  parameterBuffer.write(getGPUMeshSamplingParameterValues(secondSeed, scenario));
  expect(await submit()).toEqual(differentSeed);

  for (const [signal, invalidValue, validValue] of [
    [requiredTriangles, liveTriangleCount + 1, liveTriangleCount],
    [requiredVertices, liveVertexCount + 1, liveVertexCount],
    [upstreamOverflow, 1, 0],
    [upstreamComplete, 0, 1],
    [smoothingLimit, 1, 0]
  ] as const) {
    signal.write(invalidValue);
    expect(await submit()).toEqual({...differentSeed, status: [8, 8, 0, 0, 1, 0, 1, 0]});
    signal.write(validValue);
    expect(await submit()).toEqual(differentSeed);
  }
  smoothingConverged.write(0);
  expect(await submit()).toEqual(differentSeed);
  smoothingConverged.write(1);

  liveTriangles.write(1); // Only the leading degenerate face is live.
  requiredTriangles.write(1);
  const emptyArea = await submit();
  expect(emptyArea.status).toEqual([0, 0, 0, 1, 0, 0, 0, 0]);
  expectMissingTail(emptyArea, 0);
  expect(await fixture.readRows(Object.values(zeroCapacity.status))).toEqual([
    0, 0, 0, 1, 0, 0, 0, 0
  ]);

  liveTriangles.write(7);
  requiredTriangles.write(7);
  const badIndex = await submit();
  expect(badIndex.status).toEqual([8, 8, 0, 0, 0, 1, 1, 0]);
  liveVertices.write(7); // The newly live vertex is nonfinite.
  requiredVertices.write(7);
  const badCoordinate = await submit();
  expect(badCoordinate).toEqual(badIndex);
  const survivingReference = createMeshSamplingReference(positions, triangles, 7, 7);
  for (let row = 0; row < 8; row++) {
    expectSample(
      badCoordinate,
      row,
      row,
      survivingReference(...getMeshSamplingDraws(secondSeed, scenario, row))!
    );
  }
}, 60_000);

it('samples default surface nets, reports a smoothing budget exit, and recovers on replay', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  onTestFinished(fixture.destroy);
  const {graph} = fixture;
  const grid = {nx: 2, ny: 3, nz: 3};
  // One square at X=0.5. Its four boundary vertices move inward on the first Jacobi sweep.
  const plane = Uint32Array.from({length: grid.nx * grid.ny * grid.nz}, (_, row) => row % grid.nx);
  const labelBuffer = createInputBuffer(device, plane);
  onTestFinished(() => labelBuffer.destroy());
  const labels = importGraphBuffer(graph, 'surface-labels', labelBuffer, 'uint32');
  const parameters = fixture.input('parameters', 'uint32', getGPUMeshSamplingParameterValues(7));
  const frame = {...MESH_FRAME, units: ['sample-index', 'sample-index', 'sample-index']} as const;
  const sampleCount = 8;
  const addRoute = (id: string, maximumIterations?: number) => {
    const word = (name: string) => fixture.output(`${id}-${name}`, 'uint32', 1);
    const meshOutput: GPULabelSurfaceNetsOutput = {
      positions: fixture.output(`${id}-vertices`, 'float32x3', 4),
      triangles: fixture.output(`${id}-triangles`, 'uint32x3', 2),
      labelPairs: fixture.output(`${id}-label-pairs`, 'uint32x2', 2),
      sourceCellRows: fixture.output(`${id}-source-cells`, 'uint32', 2),
      status: {
        vertexCount: word('vertex-count'),
        requiredVertexCount: word('required-vertex-count'),
        count: word('triangle-count'),
        requiredCount: word('required-triangle-count'),
        overflow: word('mesh-overflow'),
        complete: word('mesh-complete'),
        iterationCount: word('iteration-count'),
        converged: word('converged'),
        iterationLimitReached: word('iteration-limit-reached')
      }
    };
    graph.add(
      new GPULabelSurfaceNets({
        id: `${id}-net`,
        grid,
        labels,
        output: meshOutput,
        ...(maximumIterations !== undefined ? {maximumIterations} : {})
      })
    );
    const mesh = getGPULabelSurfaceNetsMesh(`${id}-mesh`, meshOutput, frame);
    const output = createMeshSamplingOutput(fixture.output, sampleCount, `${id}-samples`);
    graph.add(new GPUMeshSampling({id: `${id}-sampler`, mesh, parameters, sampleCount, output}));
    return async () => ({
      producer: await fixture.readRows([
        mesh.status.count,
        mesh.status.complete,
        meshOutput.status.iterationCount,
        meshOutput.status.converged,
        meshOutput.status.iterationLimitReached
      ]),
      samples: await readSamples(fixture, output)
    });
  };
  const readDefault = addRoute('default');
  const readLimited = addRoute('limited', 1);
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());

  submitGraph(device, compiled, undefined);
  const normal = await readDefault();
  const limited = await readLimited();
  expect(normal.producer).toEqual([2, 1, 0, 0, 0]);
  expect(normal.samples.status).toEqual([sampleCount, sampleCount, 0, 1, 0, 0, 1, 0]);
  expect(limited.producer).toEqual([2, 1, 1, 0, 1]);
  expect(limited.samples.status).toEqual([sampleCount, sampleCount, 0, 0, 1, 0, 1, 0]);
  for (const {samples} of [normal, limited]) {
    expect(samples.validity).toEqual(Array(sampleCount).fill(1));
    expect(samples.positions.filter((_, word) => word % 3 === 0)).toEqual(
      Array(sampleCount).fill(0.5)
    );
  }

  labelBuffer.write(new Uint32Array(plane.length));
  submitGraph(device, compiled, undefined);
  const recovered = await readLimited();
  expect(recovered.producer).toEqual([0, 1, 0, 1, 0]);
  expect(recovered.samples.status).toEqual([0, 0, 0, 1, 0, 0, 0, 0]);
  expectMissingTail(recovered.samples, 0);

  labelBuffer.write(plane);
  submitGraph(device, compiled, undefined);
  expect(await readDefault()).toEqual(normal);
  expect(await readLimited()).toEqual(limited);
}, 60_000);

it('certifies zero live triangles with no vertex storage and reports a later inconsistent count', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  onTestFinished(fixture.destroy);
  const {graph} = fixture;
  const mesh = createMesh(fixture, [], [[0, 0, 0]], 0, 0);
  const liveTriangles = createDynamicWord(fixture, 'live-triangles', 0, onTestFinished);
  const requiredTriangles = createDynamicWord(fixture, 'required-triangles', 0, onTestFinished);
  const parameters = fixture.input('parameters', 'uint32', getGPUMeshSamplingParameterValues(0));
  const output = createMeshSamplingOutput(fixture.output, 4);
  graph.add(
    new GPUMeshSampling({
      mesh: {
        ...mesh,
        status: {...mesh.status, count: liveTriangles.view, requiredCount: requiredTriangles.view}
      },
      parameters,
      sampleCount: 4,
      output
    })
  );
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());
  const result = await fixture.submitTwice(compiled, () => readSamples(fixture, output));
  expect(result.status).toEqual([0, 0, 0, 1, 0, 0, 0, 0]);
  expectMissingTail(result, 0);
  liveTriangles.write(1);
  requiredTriangles.write(1);
  submitGraph(device, compiled, undefined);
  const inconsistent = await readSamples(fixture, output);
  expect(inconsistent.status).toEqual([0, 0, 0, 0, 1, 1, 0, 0]);
  expectMissingTail(inconsistent, 0);
}, 60_000);

for (const scene of [
  {
    name: 'collinear in all cyclic orders',
    positions: COLLINEAR_POSITIONS,
    triangles: CYCLIC_TRIANGLES,
    unresolved: 0
  },
  {
    name: 'positive area below the normal range',
    positions: SUBNORMAL_AREA_POSITIONS,
    triangles: [[0, 1, 2]] as const,
    unresolved: 1
  }
]) {
  it(`distinguishes empty and unresolved support for a mesh with ${scene.name}`, async ({
    onTestFinished
  }) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = createPaddedQueryFixture(device);
    onTestFinished(fixture.destroy);
    const {graph} = fixture;
    const {positions, triangles, unresolved} = scene;
    const mesh = createMesh(fixture, positions, triangles, positions.length, triangles.length);
    const parameters = fixture.input('parameters', 'uint32', getGPUMeshSamplingParameterValues(0));
    const output = createMeshSamplingOutput(fixture.output, 4);
    graph.add(new GPUMeshSampling({mesh, parameters, sampleCount: 4, output}));
    const compiled = graph.compile();
    onTestFinished(() => compiled.destroy());
    const result = await fixture.submitTwice(compiled, () => readSamples(fixture, output));
    expect(result.status).toEqual([0, 0, 0, unresolved === 0 ? 1 : 0, 0, 0, 0, unresolved]);
    expectMissingTail(result, 0);
  }, 60_000);
}

it('preserves a translated constant easting and publishes disjoint status words in one buffer', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  onTestFinished(fixture.destroy);
  const {graph} = fixture;
  const easting = 10_000_000;
  const mesh = createMesh(
    fixture,
    [
      [easting, 0, 0],
      [easting, 2, 0],
      [easting, 0, 4]
    ],
    [[0, 1, 2]],
    3,
    1
  );
  const parameters = fixture.input('parameters', 'uint32', getGPUMeshSamplingParameterValues(0));
  const sampleCount = 64;
  const output = createMeshSamplingOutput(fixture.output, sampleCount);
  const combinedStatus = createOutputBuffer(device, 2);
  onTestFinished(() => combinedStatus.destroy());
  const count = importGraphBuffer(graph, 'combined-status', combinedStatus, 'uint32', 1);
  const complete = graph.createDataView(count.buffer, {format: 'uint32', length: 1, byteOffset: 4});
  graph.add(
    new GPUMeshSampling({
      mesh,
      parameters,
      sampleCount,
      output: {...output, status: {...output.status, count, complete}}
    })
  );

  // This exact draw is legal but rare. Exercise the production affine evaluation at it directly.
  const probeInputs = fixture.input(
    'fixed-weight-inputs',
    'float32',
    new Float32Array([easting, 2 ** -24])
  );
  const probe = fixture.output('fixed-weight-probe', 'float32x3', 1);
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'fixed-weight-interpolation',
      operation: 'mesh-sampling-test',
      invocationCount: 1,
      bindings: [
        {name: 'probeInputs', view: probeInputs, type: 'f32', access: 'read'},
        {name: 'result', view: probe, type: 'f32', access: 'read_write'}
      ],
      declarations: MESH_SAMPLING_INTERPOLATION_WGSL,
      body: /* wgsl */ `let easting = probeInputs[probeInputsOffset];
  let epsilon = probeInputs[probeInputsOffset + 1u];
  let position = interpolateMeshPosition(vec3f(easting, 0.0, 0.0),
    vec3f(easting, 2.0, 0.0), vec3f(easting, 0.0, 4.0), vec3f(1.0 - 2.0 * epsilon, epsilon, epsilon));
  result[resultOffset] = position.x;
  result[resultOffset + 1u] = position.y;
  result[resultOffset + 2u] = position.z;`
    })
  );
  const compiled = graph.compile();
  onTestFinished(() => compiled.destroy());
  submitGraph(device, compiled, undefined);
  expect(await readUint32(combinedStatus)).toEqual([sampleCount, 1]);
  const coordinates = await fixture.read(output.positions);
  expect(coordinates.filter((_, component) => component % 3 === 0)).toEqual(
    Array(sampleCount).fill(easting)
  );
  expect(await fixture.read(probe)).toEqual([easting, 2 ** -23, 2 ** -22]);
}, 60_000);
