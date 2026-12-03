// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUVariationalHyperbolicLCSParameterValues,
  GPUVariationalHyperbolicLCS,
  GPUVariationalHyperbolicLCSOperation
} from '../../../src/raster-analysis/variational-lcs/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeLCSReference,
  makeLCSAxisExchangeFixture,
  makeLCSBoundaryFixture,
  makeLCSDiagonalFixture,
  makeLCSFixture,
  makeLCSSingularFixture,
  makeLCSTinyStepFixture,
  type LCSFixture
} from './variational-lcs-reference';

const STATUS_NAMES = [
  'count',
  'requiredCount',
  'overflow',
  'vertexCount',
  'requiredVertexCount',
  'iterationCount',
  'iterationLimitReached',
  'converged',
  'approximation',
  'validity',
  'complete',
  'unresolvedCount'
] as const;

const FLOAT_SENTINEL = -12345;
const WORD_SENTINEL = 0xffffffff;

function createRun(device: Device, fixture: LCSFixture, lineCapacity = 5, vertexCapacity = 20) {
  const graph = new GPUCommandGraph<undefined>(device, {id: 'test-variational-lcs'});
  const buffers: Buffer[] = [];
  const {grid, endpoints, validity, seeds, settings, maximumIterations} = fixture;
  const cellCount = grid.width * grid.height;
  function input<Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array,
    length: number
  ) {
    const buffer = createInputBuffer(device, values.length ? values : new Float32Array(2));
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  }
  function output<Format extends 'float32x2' | 'float32x4' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) {
    const components = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const wordCount = Math.max(components * length, components);
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    buffer.write(
      format === 'uint32'
        ? new Uint32Array(wordCount).fill(WORD_SENTINEL)
        : new Float32Array(wordCount).fill(FLOAT_SENTINEL)
    );
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  }

  try {
    const parameterValues = getGPUVariationalHyperbolicLCSParameterValues(settings, grid);
    const parameters = input('parameters', 'float32', parameterValues, parameterValues.length);
    const inputValidity = input('flow-validity', 'uint32', validity, cellCount);
    const positions = input('flow-endpoints', 'float32x2', endpoints, cellCount);
    const startPoints = input('start-points', 'float32x2', seeds, seeds.length / 2);
    const eigenvalues = output('eigenvalues', 'float32x2', cellCount);
    const eigenvectors = output('eigenvectors', 'float32x4', cellCount);
    const condition = output('condition-mask', 'uint32', cellCount);
    const conditionValidity = output('condition-validity', 'uint32', cellCount);
    const vertices = output('vertices', 'float32x2', vertexCapacity);
    const offsets = output('offsets', 'uint32', lineCapacity + 1);
    const sourceRows = output('source-feature-rows', 'uint32', lineCapacity);
    const statusPorts = STATUS_NAMES.map(name => ({
      name,
      ...output(`status-${name}`, 'uint32', 1)
    }));
    const status = Object.fromEntries(statusPorts.map(({name, view}) => [name, view])) as Record<
      (typeof STATUS_NAMES)[number],
      typeof sourceRows.view
    >;
    graph.add(
      new GPUVariationalHyperbolicLCS({
        grid,
        maximumIterations,
        positions: positions.view,
        validity: inputValidity.view,
        seeds: startPoints.view,
        parameters: parameters.view,
        output: {
          eigenvalues: eigenvalues.view,
          eigenvectors: eigenvectors.view,
          conditionMask: condition.view,
          validity: conditionValidity.view,
          status,
          lines: {
            positions: vertices.view,
            offsets: offsets.view,
            sourceFeatureRows: sourceRows.view
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      async read() {
        submitGraph(device, compiled);
        const [valueRows, vectorRows, mask, valid, lineVertices, lineOffsets, rows, words] =
          await Promise.all([
            readFloat32(eigenvalues.buffer),
            readFloat32(eigenvectors.buffer),
            readUint32(condition.buffer),
            readUint32(conditionValidity.buffer),
            readFloat32(vertices.buffer),
            readUint32(offsets.buffer),
            readUint32(sourceRows.buffer),
            Promise.all(
              statusPorts.map(
                async ({name, buffer}) => [name, (await readUint32(buffer))[0]] as const
              )
            )
          ]);
        return {
          valueRows,
          vectorRows,
          mask,
          valid,
          lineVertices,
          lineOffsets,
          rows,
          status: Object.fromEntries(words)
        };
      },
      updateValidity(next: Uint32Array) {
        inputValidity.buffer.write(next);
      },
      updatePositions(next: Float32Array) {
        positions.buffer.write(next);
      },
      updateParameters(next: Float32Array) {
        parameters.buffer.write(next);
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

type Readback = Awaited<ReturnType<ReturnType<typeof createRun>['read']>>;
type Reference = ReturnType<typeof computeLCSReference>;

function expectNear(actual: number, expected: number, absoluteTolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(absoluteTolerance);
}

function compare(result: Readback, expected: Reference) {
  expect(result.mask).toEqual(Array.from(expected.conditionMask));
  expect(result.valid).toEqual(Array.from(expected.conditionValidity));
  expect(result.status).toEqual(expected.status);
  expect(result.lineOffsets.slice(0, expected.lines.length + 1)).toEqual(expected.offsets);
  expect(result.rows.slice(0, expected.lines.length)).toEqual(
    expected.lines.map(line => line.seedRow)
  );
  for (const [index, cell] of expected.cells.entries()) {
    if (Number.isNaN(cell.larger)) {
      expect(result.valueRows.slice(2 * index, 2 * index + 2)).toEqual([NaN, NaN]);
    } else {
      expectNear(result.valueRows[2 * index], cell.smaller, 5e-5);
      expectNear(result.valueRows[2 * index + 1], cell.larger, 5e-5);
    }
    const [tangentX, tangentY, normalX, normalY] = result.vectorRows.slice(
      4 * index,
      4 * index + 4
    );
    if (!cell.tangent) {
      expect([tangentX, tangentY, normalX, normalY]).toEqual([NaN, NaN, NaN, NaN]);
    } else {
      expectNear(Math.hypot(tangentX, tangentY), 1, 5e-5);
      expectNear(Math.hypot(normalX, normalY), 1, 5e-5);
      expectNear(tangentX * normalX + tangentY * normalY, 0, 5e-5);
      expectNear(Math.abs(tangentX * cell.tangent[0] + tangentY * cell.tangent[1]), 1, 5e-5);
    }
  }
  for (const [index, line] of expected.lines.entries()) {
    const coordinates = result.lineVertices.slice(
      2 * expected.offsets[index],
      2 * expected.offsets[index + 1]
    );
    expect(coordinates.every(Number.isFinite)).toBe(true);
    const orderedError = (points: typeof line.points) =>
      Math.max(
        ...points.map(([x, y], point) =>
          Math.hypot(coordinates[2 * point] - x, coordinates[2 * point + 1] - y)
        )
      );
    // Eigenvector signs can change the orientation of the complete candidate, preserving geometry.
    expect(
      Math.min(orderedError(line.points), orderedError([...line.points].reverse()))
    ).toBeLessThan(2e-4);
  }
}

describe('GPUVariationalHyperbolicLCS', () => {
  it.each([
    'ridge',
    'sheared',
    'valley',
    'uniform',
    'contracting',
    'turning',
    'tangential-gradient'
  ] as const)('matches the independent reference for %s flow', async kind => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSFixture(kind);
    const expected = computeLCSReference(fixture);
    if (kind === 'turning') {
      // The canonical eigensolver direction changes sign across y=0. Both trace branches
      // must travel away from the seed instead of bouncing back at that seam.
      expect(expected.lines).toHaveLength(2);
      expect(Math.abs(expected.lines[0].points[0][1])).toBeGreaterThan(0.9);
      expect(Math.abs(expected.lines[0].points[4][1])).toBeGreaterThan(0.9);
      expect(expected.lines[0].points[0][1] * expected.lines[0].points[4][1]).toBeLessThan(0);
    }
    const run = createRun(device, fixture);
    try {
      compare(await run.read(), expected);
    } finally {
      run.destroy();
    }
  });

  it('overwrites masks and status when a replay loses a halo cell or receives invalid parameters', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSFixture();
    const run = createRun(device, fixture);
    try {
      compare(await run.read(), computeLCSReference(fixture));
      fixture.validity[4] = 0;
      run.updateValidity(fixture.validity);
      compare(await run.read(), computeLCSReference(fixture));

      fixture.validity.fill(1);
      fixture.endpoints[2 * 40] = Infinity;
      run.updateValidity(fixture.validity);
      run.updatePositions(fixture.endpoints);
      const nonfinite = await run.read();
      compare(nonfinite, computeLCSReference(fixture));
      expect(nonfinite.valueRows.slice(80, 82)).toEqual([NaN, NaN]);
      expect(nonfinite.valueRows.slice(82, 84)).toEqual([NaN, NaN]);
      expect(nonfinite.mask[40]).toBe(0);
      expect(nonfinite.valid[40]).toBe(0);
      const invalidParameters = getGPUVariationalHyperbolicLCSParameterValues(
        fixture.settings,
        fixture.grid
      );
      invalidParameters[8] = 0;
      run.updateParameters(invalidParameters);
      const invalid = await run.read();
      expect(invalid.mask.every(word => word === 0)).toBe(true);
      expect(invalid.valid.every(word => word === 0)).toBe(true);
      expect(invalid.valueRows.every(Number.isNaN)).toBe(true);
      expect(invalid.vectorRows.every(Number.isNaN)).toBe(true);
      expect(Object.values(invalid.status)).toEqual(new Array(STATUS_NAMES.length).fill(0));
      expect(invalid.lineOffsets[0]).toBe(0);
    } finally {
      run.destroy();
    }
  });

  it('rejects a replay determinant inconsistent with the unchanged packed axes', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSDiagonalFixture(2);
    const run = createRun(device, fixture);
    try {
      const original = await run.read();
      expect(original.status).toMatchObject({validity: 1, converged: 1, complete: 1});
      expect(original.valueRows.slice(80, 82)).toEqual([1, 4]);
      const words = getGPUVariationalHyperbolicLCSParameterValues(fixture.settings, fixture.grid);
      words[6] = 2;
      run.updateParameters(words);
      const invalid = await run.read();
      expect(invalid.status).toMatchObject({validity: 0, converged: 0, complete: 0});
      expect(invalid.valueRows.every(Number.isNaN)).toBe(true);
      expect(invalid.vectorRows.every(Number.isNaN)).toBe(true);
      expect(invalid.valid.every(word => word === 0)).toBe(true);
      words[6] = 1;
      run.updateParameters(words);
      expect((await run.read()).valueRows.slice(80, 82)).toEqual([1, 4]);
    } finally {
      run.destroy();
    }
  });

  it('keeps the eigenvalues of a collapsed map while rejecting its strainlines', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSSingularFixture();
    const run = createRun(device, fixture);
    try {
      const result = await run.read();
      compare(result, computeLCSReference(fixture));
      expect(result.valueRows[80]).toBe(0);
      expectNear(result.valueRows[81], (95 / 32) ** 2, 5e-5);
      expect(result.mask[40]).toBe(0);
      expect(result.status).toMatchObject({count: 0, requiredCount: 0});
    } finally {
      run.destroy();
    }
  });

  it('rejects the analytically isotropic midpoint between perpendicular sampled axes', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSAxisExchangeFixture();
    const run = createRun(device, fixture);
    try {
      const result = await run.read();
      compare(result, computeLCSReference(fixture));
      expectNear(result.valueRows[89], (2 + 3 / 32) ** 2, 5e-5);
      expectNear(result.valueRows[90], (2 - 3 / 32) ** 2, 5e-5);
      expectNear(Math.abs(result.vectorRows[177]), 1, 5e-5);
      expectNear(Math.abs(result.vectorRows[180]), 1, 5e-5);
      expect(result.mask[44]).toBe(1);
      expect(result.status).toMatchObject({count: 0, requiredCount: 0});
    } finally {
      run.destroy();
    }
  });

  it('traces the last evaluable column without admitting the exterior seed', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSBoundaryFixture();
    const run = createRun(device, fixture);
    try {
      const result = await run.read();
      compare(result, computeLCSReference(fixture));
      expect(result.mask[27]).toBe(1);
      expect(result.status).toMatchObject({count: 1, requiredCount: 1, vertexCount: 5});
      expect(result.rows[0]).toBe(0);
    } finally {
      run.destroy();
    }
  });

  it.each([
    0,
    2 ** 20
  ])('distinguishes a tiny step from a numerical stall at world y=%s', async centerY => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSTinyStepFixture(centerY);
    const run = createRun(device, fixture);
    try {
      const result = await run.read();
      compare(result, computeLCSReference(fixture));
      expect(result.mask[40]).toBe(1);
      if (centerY === 0) {
        expect(result.status).toMatchObject({
          count: 1,
          vertexCount: 5,
          iterationCount: 2,
          iterationLimitReached: 1,
          unresolvedCount: 0,
          converged: 0,
          complete: 0
        });
        const worldY = [1, 3, 5, 7, 9]
          .map(offset => result.lineVertices[offset])
          .sort((first, second) => first - second);
        for (const [index, coordinate] of worldY.entries())
          expectNear(coordinate, (index - 2) * 1e-8, 1e-13);
      } else {
        expect(result.status).toMatchObject({
          count: 0,
          iterationCount: 0,
          iterationLimitReached: 0,
          unresolvedCount: 1,
          converged: 0,
          complete: 0,
          validity: 1
        });
      }
    } finally {
      run.destroy();
    }
  });

  it('resolves both eigenvalues of a high-stretch diagonal flow within relative error', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSDiagonalFixture(2 ** 28);
    const run = createRun(device, fixture);
    try {
      const result = await run.read();
      const reference = computeLCSReference(fixture).cells[40];
      expectNear(result.valueRows[80] / reference.smaller, 1, 2e-6);
      expectNear(result.valueRows[81] / reference.larger, 1, 2e-6);
      expectNear(result.valueRows[80], 1, 2e-6);
      expectNear(result.valueRows[81] / 2 ** 56, 1, 2e-6);
    } finally {
      run.destroy();
    }
  });

  it('publishes exact sizes and leaves unused tail rows alone under truncation', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSFixture();
    const run = createRun(device, fixture, 3, 7);
    try {
      const result = await run.read();
      compare(result, computeLCSReference(fixture, 3, 7));
      expect(result.lineOffsets).toEqual([0, 5, WORD_SENTINEL, WORD_SENTINEL]);
      expect(result.rows).toEqual([0, WORD_SENTINEL, WORD_SENTINEL]);
      expect(result.lineVertices.slice(10)).toEqual(new Array(4).fill(FLOAT_SENTINEL));
    } finally {
      run.destroy();
    }
  });

  it('clears completeness on feature capacity alone, even when both traces finish', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = {...makeLCSFixture(), maximumIterations: 8};
    const run = createRun(device, fixture, 1, 20);
    try {
      const result = await run.read();
      compare(result, computeLCSReference(fixture, 1, 20));
      expect(result.status).toMatchObject({
        count: 1,
        requiredCount: 2,
        vertexCount: 9,
        requiredVertexCount: 18,
        overflow: 1,
        converged: 1,
        iterationLimitReached: 0,
        unresolvedCount: 0,
        complete: 0
      });
      expect(result.lineOffsets).toEqual([0, 9]);
      expect(result.rows[0]).toBe(0);
    } finally {
      run.destroy();
    }
  });

  it('lowers the named graph form and writes completeness and geometry', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = {...makeLCSFixture(), maximumIterations: 8};
    const status = Object.fromEntries(STATUS_NAMES.map(name => [name, `status-${name}`])) as Record<
      (typeof STATUS_NAMES)[number],
      string
    >;
    const operation = new GPUVariationalHyperbolicLCSOperation({
      grid: fixture.grid,
      maximumIterations: fixture.maximumIterations,
      lineCapacity: 1,
      vertexCapacity: 20,
      positions: 'flow',
      validity: 'flow-validity',
      seeds: 'seeds',
      parameters: 'parameters',
      output: {
        eigenvalues: 'eigenvalues',
        eigenvectors: 'eigenvectors',
        conditionMask: 'mask',
        validity: 'condition-validity',
        lines: {positions: 'vertices', offsets: 'offsets', sourceFeatureRows: 'source-rows'},
        status
      }
    });
    const result = await runOperationGraph(device, {
      inputs: {
        flow: {format: 'float32x2', values: fixture.endpoints},
        'flow-validity': {format: 'uint32', values: fixture.validity},
        seeds: {format: 'float32x2', values: fixture.seeds},
        parameters: {
          format: 'float32',
          values: getGPUVariationalHyperbolicLCSParameterValues(fixture.settings, fixture.grid)
        }
      },
      operations: [operation],
      outputs: [
        'eigenvalues',
        'mask',
        'vertices',
        'offsets',
        'source-rows',
        ...Object.values(status)
      ]
    });
    const expected = computeLCSReference(fixture, 1, 20);
    expect(Array.from(result['mask'])).toEqual(Array.from(expected.conditionMask));
    expect(Array.from(result['offsets'])).toEqual([0, 9]);
    expect(Array.from(result['source-rows'])).toEqual([0]);
    expectNear(result['eigenvalues'][81], (95 / 32) ** 2, 5e-5);
    const worldY = Array.from(result['vertices'].slice(0, 18)).filter(
      (_, index) => index % 2 === 1
    );
    expect(worldY.sort((first, second) => first - second)).toEqual([
      -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2
    ]);
    for (const name of STATUS_NAMES)
      expect(Array.from(result[status[name]])).toEqual([expected.status[name]]);
  });

  it.each([
    'zero-budget',
    'natural-stop-at-budget',
    'no-seeds',
    'no-capacity'
  ] as const)('defines %s without reading unwritten scratch', async kind => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeLCSFixture();
    if (kind === 'zero-budget') fixture.maximumIterations = 0;
    if (kind === 'natural-stop-at-budget') {
      fixture.maximumIterations = 4;
      fixture.seeds = Float32Array.of(0, 0);
    }
    if (kind === 'no-seeds') fixture.seeds = new Float32Array();
    const lineCapacity = kind === 'no-capacity' ? 0 : 5;
    const vertexCapacity = kind === 'no-capacity' ? 0 : 20;
    const run = createRun(device, fixture, lineCapacity, vertexCapacity);
    try {
      compare(await run.read(), computeLCSReference(fixture, lineCapacity, vertexCapacity));
    } finally {
      run.destroy();
    }
  });
});
