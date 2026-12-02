// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUVectorFormat} from '@luma.gl/graph/gpu-data';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUWindingNumber} from '../../../src/gpu-spatial-analysis/winding-number/gpu-winding-number';
import {getGPUWindingNumberParameterValues} from '../../../src/gpu-spatial-analysis/winding-number/winding-number-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  combineCubes,
  computeWindingReference,
  getCancellingFaceWinding,
  getSlenderFaceWinding,
  getTiltedFaceQueries,
  makeBowTie,
  makeBudgetMesh,
  makeBudgetRings,
  makeCancellingFace,
  makeCube,
  makeNestedRings,
  makeSlenderFace,
  makeTiltedFace,
  makeWideRing
} from './winding-number-oracle';

type Geometry = Parameters<typeof computeWindingReference>[0];
const OUTPUT_TAIL_SENTINEL = 123;

function setupWinding(
  device: Device,
  geometry: Geometry,
  queries: Float32Array,
  options: {threshold?: number; maximumIterations?: number} = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends GPUVectorFormat>(
    id: string,
    format: Format,
    width: number,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values.length ? values : new Uint32Array(64));
    buffers.push(buffer);
    const view = importGraphBuffer(graph, id, buffer, format, values.length / width);
    return {
      buffer,
      // Empty inputs are never bound. Put the empty view at the end of the buffer.
      view: values.length
        ? view
        : graph.createDataView(view.buffer, {format, length: 0, byteOffset: buffer.byteLength})
    };
  };
  const output = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    const values = format === 'float32' ? new Float32Array(length) : new Uint32Array(length);
    buffer.write(values.fill(OUTPUT_TAIL_SENTINEL));
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  };
  let parameters: GPUParameterBuffer<'float32'> | undefined;
  let offsetsBuffer: Buffer | undefined;
  let queriesBuffer: Buffer;
  const destroyBuffers = () => {
    try {
      parameters?.destroy();
    } finally {
      buffers.forEach(buffer => buffer.destroy());
    }
  };
  try {
    const dimension = geometry.kind === 'triangle-mesh' ? 3 : 2;
    const rows = queries.length / dimension;
    const winding = output('winding', 'float32', rows + 1);
    const inside = output('inside', 'uint32', rows + 1);
    const validity = output('validity', 'uint32', rows + 1);
    const iterationCount = output('iteration-count', 'uint32', 1);
    const converged = output('converged', 'uint32', 1);
    const iterationLimitReached = output('iteration-limit-reached', 'uint32', 1);
    parameters =
      options.threshold === undefined
        ? undefined
        : new GPUParameterBuffer(device, {
            id: 'winding-parameters',
            format: 'float32',
            length: 1,
            values: getGPUWindingNumberParameterValues(options.threshold)
          });
    const common = {
      maximumIterations: options.maximumIterations,
      parameters: parameters?.importToGraph(graph),
      output: {
        windingNumber: winding.view,
        inside: inside.view,
        validity: validity.view,
        status: {
          iterationCount: iterationCount.view,
          converged: converged.view,
          iterationLimitReached: iterationLimitReached.view
        }
      }
    };
    if (geometry.kind === 'triangle-mesh') {
      const queryInput = input('queries', 'float32x3', 3, queries);
      queriesBuffer = queryInput.buffer;
      graph.add(
        new GPUWindingNumber({
          ...common,
          kind: geometry.kind,
          queries: queryInput.view,
          positions: input('positions', 'float32x3', 3, geometry.positions).view,
          triangles: input('triangles', 'uint32x3', 3, geometry.triangles).view
        })
      );
    } else {
      const queryInput = input('queries', 'float32x2', 2, queries);
      queriesBuffer = queryInput.buffer;
      const ringOffsets = input('ring-offsets', 'uint32', 1, geometry.ringOffsets);
      offsetsBuffer = ringOffsets.buffer;
      graph.add(
        new GPUWindingNumber({
          ...common,
          kind: geometry.kind,
          queries: queryInput.view,
          positions: input('positions', 'float32x2', 2, geometry.positions).view,
          ringOffsets: ringOffsets.view
        })
      );
    }
    const compiled = graph.compile();
    return {
      parameters,
      offsetsBuffer,
      queriesBuffer,
      async run() {
        submitGraph(device, compiled);
        const [windingRows, insideRows, validityRows, iterations, convergence, limitReached] =
          await Promise.all([
            readFloat32(winding.buffer),
            readUint32(inside.buffer),
            readUint32(validity.buffer),
            readUint32(iterationCount.buffer),
            readUint32(converged.buffer),
            readUint32(iterationLimitReached.buffer)
          ]);
        expect(windingRows.pop()).toBe(OUTPUT_TAIL_SENTINEL);
        expect(insideRows.pop()).toBe(OUTPUT_TAIL_SENTINEL);
        expect(validityRows.pop()).toBe(OUTPUT_TAIL_SENTINEL);
        return {
          windingNumber: windingRows,
          inside: insideRows,
          validity: validityRows,
          status: [iterations[0], convergence[0], limitReached[0]]
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

it('releases allocated buffers when test graph setup throws', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const geometry = makeCube();
  const queries = new Float32Array([0, 0, 0]);
  const createBuffer = device.createBuffer.bind(device);
  const created: Buffer[] = [];
  let failAfter = Infinity;
  const spy = vi.spyOn(device, 'createBuffer').mockImplementation(settings => {
    if (created.length === failAfter) throw new Error('winding allocation failure');
    const buffer = createBuffer(settings);
    created.push(buffer);
    return buffer;
  });
  try {
    expect(() => setupWinding(device, geometry, queries, {threshold: Infinity})).toThrow(
      /^winding-number threshold must be a finite number/
    );
    expect(created).toHaveLength(6);
    expect(created.every(buffer => buffer.destroyed)).toBe(true);

    created.length = 0;
    failAfter = 2;
    expect(() => setupWinding(device, geometry, queries)).toThrow('winding allocation failure');
    expect(created).toHaveLength(2);
    expect(created.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    spy.mockRestore();
    for (const buffer of created) {
      if (!buffer.destroyed) buffer.destroy();
    }
  }
});

function expectWinding(
  actual: Awaited<ReturnType<ReturnType<typeof setupWinding>['run']>>,
  expected: ReturnType<typeof computeWindingReference>,
  status: [number, number, number],
  fixture = 'winding fixture'
): void {
  expect(actual.inside, `${fixture} inside flags`).toEqual(expected.inside);
  expect(actual.validity, `${fixture} validity flags`).toEqual(expected.validity);
  expect(actual.status, `${fixture} tile status`).toEqual(status);
  expect(actual.windingNumber).toHaveLength(expected.windingNumber.length);
  for (const [row, value] of expected.windingNumber.entries()) {
    const computed = actual.windingNumber[row];
    const diagnostic = `${fixture} row ${row} expected ${value}, received ${computed}`;
    if (Number.isNaN(value)) {
      expect(computed, diagnostic).toBeNaN();
    } else {
      expect(Number.isFinite(computed), diagnostic).toBe(true);
      // Fixtures contain at most 76 bounded angle increments and stay away from the test threshold.
      expect(Math.abs(computed - value), diagnostic).toBeLessThan(3e-5);
    }
  }
}

it('matches closed, opened, nested and inverted-shell winding in three dimensions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cube = makeCube();
  const cases = [
    {
      name: 'closed unit cube',
      geometry: cube,
      // Interior, exterior, on a triangle, on an edge, at a vertex and coplanar exterior.
      queries: new Float32Array([0, 0, 0, 2, 0, 0, 0.5, -0.5, 1, 1, 0, 1, 1, 1, 1, 2, 0, 1])
    },
    {
      name: 'open unit cube',
      geometry: makeCube(1, true),
      queries: new Float32Array([0, 0, 0, 0, 0, 0.875, 0, 0, 1.125])
    },
    ...[false, true].map(invertInner => ({
      name: invertInner ? 'inverted inner cube' : 'same-orientation nested cubes',
      geometry: combineCubes(invertInner),
      queries: new Float32Array([0, 0, 0, 0.75, 0, 0, 2, 0, 0])
    })),
    {
      name: 'inverted cube',
      geometry: {...cube, triangles: Uint32Array.from(cube.triangles).reverse()},
      queries: new Float32Array([0, 0, 0, 2, 0, 0])
    },
    ...[1e-22, 1e30, 1.6e38].map(scale => ({
      name: `closed cube at scale ${scale}`,
      geometry: makeCube(scale),
      queries: new Float32Array([0, 0, 0, 2 * scale, 0, 0])
    })),
    {
      name: 'open cube at scale 1.6e38',
      geometry: makeCube(1.6e38, true),
      queries: new Float32Array([0, 0, 0, 0, 0, 3.2e38])
    }
  ];
  for (const {name, geometry, queries} of cases) {
    const winding = setupWinding(device, geometry, queries);
    try {
      expectWinding(
        await winding.run(),
        computeWindingReference(geometry, queries),
        [1, 1, 0],
        name
      );
    } finally {
      winding.destroy();
    }
  }
});

it('matches oppositely oriented polygon rings and the signed lobes of a self-intersection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {geometry: makeNestedRings(), queries: new Float32Array([0, 0, 1, 0, 3, 0, 2, 0, 2, 2])},
    {geometry: makeBowTie(), queries: new Float32Array([0, 1, 0, -1, 0, 0, 0, 3])}
  ];
  for (const {geometry, queries} of cases) {
    const winding = setupWinding(device, geometry, queries);
    try {
      expectWinding(await winding.run(), computeWindingReference(geometry, queries), [1, 1, 0]);
    } finally {
      winding.destroy();
    }
  }
});

it('keeps the analytic solid angle of slender triangles in all cyclic vertex orderings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const queries = new Float32Array([0, 0, 1]);
  for (const length of [2 ** 26, 2 ** 60]) {
    for (const rotation of [0, 1, 2]) {
      const mesh = makeSlenderFace(length, rotation);
      const winding = setupWinding(device, mesh, queries, {threshold: 0.1});
      try {
        expectWinding(
          await winding.run(),
          {windingNumber: [getSlenderFaceWinding(length)], inside: [1], validity: [1]},
          [1, 1, 0],
          `slender triangle at scale ${length}, cyclic rotation ${rotation}`
        );
      } finally {
        winding.destroy();
      }
    }
  }
});

it('keeps the analytic winding and containment when the solid-angle denominator would cancel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const scale of [2 ** -15, 2 ** -30]) {
    const winding = setupWinding(
      device,
      makeCancellingFace(scale),
      new Float32Array([0, 0, scale]),
      {
        threshold: -0.2
      }
    );
    try {
      expectWinding(
        await winding.run(),
        {windingNumber: [getCancellingFaceWinding(scale)], inside: [1], validity: [1]},
        [1, 1, 0],
        `cancelling triangle at scale ${scale}`
      );
    } finally {
      winding.destroy();
    }
  }
});

it('uses the original tilted face plane for the exact boundary and both neighboring sides', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const geometry = makeTiltedFace();
  const queries = getTiltedFaceQueries();
  const winding = setupWinding(device, geometry, queries, {threshold: 0.1});
  try {
    expectWinding(
      await winding.run(),
      computeWindingReference(geometry, queries, 0.1),
      [1, 1, 0],
      'tilted face boundary, both sides and coplanar exterior'
    );
  } finally {
    winding.destroy();
  }
});

it('distinguishes points one unit from the long ring edge and the exact boundary between them', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const geometry = makeWideRing();
  const queries = new Float32Array([0, 1, 0, 0, 0, -1]);
  const winding = setupWinding(device, geometry, queries);
  try {
    expectWinding(
      await winding.run(),
      {windingNumber: [1, NaN, 0], inside: [1, 0, 0], validity: [1, 0, 1]},
      [1, 1, 0],
      'wide ring'
    );
  } finally {
    winding.destroy();
  }
});

it('publishes provisional prefix results and accumulates the mesh or ring tail exactly once', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {geometry: makeBudgetMesh(), queries: new Float32Array([0, 0, 0, 2, 0, 0])},
    {geometry: makeBudgetRings(), queries: new Float32Array([0, 0, 3, 0])}
  ];
  for (const {geometry, queries} of cases) {
    for (const budget of [0, 1, 2]) {
      const winding = setupWinding(device, geometry, queries, {maximumIterations: budget});
      try {
        const complete = Number(budget === 2);
        expectWinding(
          await winding.run(),
          computeWindingReference(geometry, queries, 0.5, budget * 64),
          [budget, complete, 1 - complete]
        );
      } finally {
        winding.destroy();
      }
    }
  }
});

it('replays updated thresholds, malformed offsets and nonfinite queries on one ring graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const geometry = makeNestedRings();
  const queries = new Float32Array([0, 0, 1, 0, 0, 3]);
  const winding = setupWinding(device, geometry, queries, {threshold: 0.5});
  try {
    const status = [1, 1, 0] satisfies [number, number, number];
    expectWinding(await winding.run(), computeWindingReference(geometry, queries, 0.5), status);
    winding.parameters?.write(getGPUWindingNumberParameterValues(1.5));
    expectWinding(await winding.run(), computeWindingReference(geometry, queries, 1.5), status);

    const malformed = new Uint32Array([0, 2, 9]);
    winding.offsetsBuffer?.write(malformed);
    expectWinding(
      await winding.run(),
      computeWindingReference({...geometry, ringOffsets: malformed}, queries, 1.5),
      status
    );
    winding.offsetsBuffer?.write(geometry.ringOffsets);
    queries[0] = NaN;
    winding.queriesBuffer.write(queries);
    winding.parameters?.write(getGPUWindingNumberParameterValues(0.5));
    expectWinding(await winding.run(), computeWindingReference(geometry, queries, 0.5), status);

    winding.parameters?.write(new Float32Array([Infinity]));
    expectWinding(
      await winding.run(),
      computeWindingReference(geometry, queries, Infinity),
      status
    );
  } finally {
    winding.destroy();
  }
});

it('defines zero winding for empty geometry and rewrites scalar status even for zero queries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cube = makeCube();
  const cases = [
    {geometry: cube, queries: new Float32Array()},
    {
      geometry: {...cube, positions: new Float32Array(), triangles: new Uint32Array()},
      queries: new Float32Array([0, 0, 0])
    },
    {
      geometry: {
        ...makeNestedRings(),
        positions: new Float32Array(),
        ringOffsets: new Uint32Array([0])
      },
      queries: new Float32Array([0, 0])
    }
  ];
  for (const {geometry, queries} of cases) {
    const winding = setupWinding(device, geometry, queries, {threshold: 0});
    try {
      expectWinding(await winding.run(), computeWindingReference(geometry, queries, 0), [0, 1, 0]);
    } finally {
      winding.destroy();
    }
  }
});

it('marks an out-of-range mesh index invalid instead of reading a robust-access zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const geometry = makeCube();
  geometry.triangles[0] = 0xffffffff;
  const queries = new Float32Array([0, 0, 0, 2, 0, 0]);
  const winding = setupWinding(device, geometry, queries);
  try {
    expectWinding(await winding.run(), computeWindingReference(geometry, queries), [1, 1, 0]);
  } finally {
    winding.destroy();
  }
});
