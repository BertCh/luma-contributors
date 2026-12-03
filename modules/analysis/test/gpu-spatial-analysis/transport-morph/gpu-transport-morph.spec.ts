// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTransportMorph,
  type GPUTransportMorphPointDistribution,
  type GPUTransportMorphProps
} from '../../../src/gpu-spatial-analysis/transport-morph/gpu-transport-morph';
import {getGPUTransportMorphParameterValues} from '../../../src/gpu-spatial-analysis/transport-morph/transport-morph-parameters';
import {GPUSinkhornDivergence} from '../../../src/gpu-spatial-analysis/optimal-transport/index';
import {getGPUSinkhornDivergenceParameterValues} from '../../../src/gpu-spatial-analysis/optimal-transport/sinkhorn-divergence-parameters';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  coupleQuantiles,
  morphReference,
  rasterDensityReference,
  type Point,
  type TransportAtom
} from './transport-morph-reference';
import {makeMorphOutput, type MorphTestFormat} from './transport-morph-test-views';

const TOLERANCE = 2e-5;

function makeRunner(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs = new Map<string, Buffer>();
  const retain = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const scalar = (name: string, values: readonly number[]) => {
    const buffer = retain(createInputBuffer(device, Float32Array.from(values)));
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'float32', values.length)};
  };
  const word = (name: string, values: readonly number[]) => {
    const buffer = retain(createInputBuffer(device, Uint32Array.from(values)));
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32', values.length)};
  };
  const distribution = (
    name: string,
    points: readonly Point[],
    mass: readonly number[]
  ): GPUTransportMorphPointDistribution => {
    // The first vec2 is deliberately outside the graph view. Shader offsets count words.
    const buffer = retain(createInputBuffer(device, Float32Array.of(-91, -92, ...points.flat())));
    const positions = importGraphBuffer(
      graph,
      `${name}-positions`,
      buffer,
      'float32x2',
      points.length + 1
    );
    return {
      positions: graph.createDataView(positions.buffer, {
        format: 'float32x2',
        length: points.length,
        byteOffset: 8
      }),
      mass: scalar(`${name}-mass`, mass).view
    };
  };
  const outputView = <Format extends MorphTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => {
    const components = format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
    const buffer = retain(createOutputBuffer(device, length * components));
    outputs.set(name, buffer);
    return importGraphBuffer(graph, `output-${name}`, buffer, format, length);
  };
  const floats = (name: string, length?: number) => readFloat32(outputs.get(name)!, length);
  const words = (name: string, length?: number) => readUint32(outputs.get(name)!, length);
  return {
    graph,
    distribution,
    scalar,
    word,
    outputView,
    async withCompiled(
      input: GPUTransportMorphProps['input'],
      parameters: GPUTransportMorphProps['parameters'],
      capacity: number,
      sourceCount: number,
      run: (submit: () => void) => Promise<void>
    ) {
      const output = makeMorphOutput(
        outputView,
        capacity,
        sourceCount,
        input.kind === 'sinkhorn-grid'
      );
      graph.add(new GPUTransportMorph({input, parameters, output}));
      const compiled = graph.compile();
      try {
        await run(() => {
          submitGraph(device, compiled);
        });
      } finally {
        compiled.destroy();
      }
    },
    floats,
    words,
    async status() {
      const names = [
        'count',
        'required-count',
        'overflow',
        'complete',
        'invalid-count',
        'approximation'
      ] as const;
      const values = await Promise.all(names.map(name => words(name, 1)));
      return Object.fromEntries(names.map((name, index) => [name, values[index][0]]));
    },
    async atoms(count: number): Promise<TransportAtom[]> {
      if (count === 0) return [];
      const [positions, mass, sourceRows, targetRows] = await Promise.all([
        floats('positions', 2 * count),
        floats('mass', count),
        words('source-rows', count),
        words('target-rows', count)
      ]);
      return mass.map((weight, index) => ({
        sourceRow: sourceRows[index],
        targetRow: targetRows[index],
        mass: weight,
        position: [positions[2 * index], positions[2 * index + 1]]
      }));
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectValues(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Math.abs(actual[index] - expected[index])).toBeLessThanOrEqual(TOLERANCE);
    }
  }
}

function expectAtoms(actual: readonly TransportAtom[], expected: readonly TransportAtom[]) {
  const byPair = (first: TransportAtom, second: TransportAtom) =>
    first.sourceRow - second.sourceRow || first.targetRow - second.targetRow;
  const orderedActual = [...actual].sort(byPair);
  const orderedExpected = [...expected].sort(byPair);
  expect(orderedActual.map(atom => [atom.sourceRow, atom.targetRow])).toEqual(
    orderedExpected.map(atom => [atom.sourceRow, atom.targetRow])
  );
  expectValues(
    orderedActual.map(atom => atom.mass),
    orderedExpected.map(atom => atom.mass)
  );
  expectValues(
    orderedActual.flatMap(atom => atom.position),
    orderedExpected.flatMap(atom => atom.position)
  );
}

it('matches uneven quantiles, including duplicate CDF boundaries, and rewrites status on invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const sourcePositions = [
      [0, 0],
      [2, 0],
      [4, 0]
    ] as const;
    const targetPositions = [
      [-7, 0],
      [10, 0],
      [14, 0],
      [20, 0]
    ] as const;
    const sourceMass = [0, 0.625, 0.375];
    const targetMass = [0, 0.25, 0.375, 0.375];
    const pairs = coupleQuantiles(sourceMass, targetMass);
    const parameters = runner.scalar('parameters', [0, 1e-5]);
    await runner.withCompiled(
      {
        kind: 'points',
        source: runner.distribution('source', sourcePositions, sourceMass),
        target: runner.distribution('target', targetPositions, targetMass),
        plan: {kind: 'quantile'}
      },
      parameters.view,
      6,
      sourcePositions.length,
      async submit => {
        for (const time of [0, 0.5, 1]) {
          parameters.buffer.write(getGPUTransportMorphParameterValues({time}));
          submit();
          const expected = morphReference(sourcePositions, targetPositions, pairs, time);
          expect(await runner.status()).toEqual({
            count: 3,
            'required-count': 3,
            overflow: 0,
            complete: 1,
            'invalid-count': 0,
            approximation: 0
          });
          expectAtoms(await runner.atoms(3), expected.atoms);
          expectValues(await runner.floats('barycentric'), expected.barycentric.flat());
          expectValues(await runner.floats('projected'), expected.projected.flat());
          expect(await runner.words('validity')).toEqual([0, 1, 1]);
          expectValues(await runner.floats('mass-diagnostics'), [1, 0, 0, 1]);
        }
        parameters.buffer.write(Float32Array.of(1.5, 1e-5));
        submit();
        expect(await runner.status()).toEqual({
          count: 0,
          'required-count': 0,
          overflow: 0,
          complete: 0,
          'invalid-count': 0,
          approximation: 0
        });
        expect(await runner.words('validity')).toEqual([0, 0, 0]);
        expectValues(await runner.floats('mass-diagnostics'), [0, 1, 1, 0]);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('keeps a rectangular split coupling separate from its projection and forwards upstream status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const sourcePositions = [
      [2, 4],
      [9, 3]
    ] as const;
    const targetPositions = [
      [-2, 0],
      [4, 6],
      [8, 2]
    ] as const;
    const pairs = [
      {sourceRow: 0, targetRow: 0, mass: 1},
      {sourceRow: 0, targetRow: 2, mass: 2},
      {sourceRow: 1, targetRow: 1, mass: 1}
    ];
    const source = runner.distribution('source', sourcePositions, [3, 1]);
    const target = runner.distribution('target', targetPositions, [1, 1, 2]);
    const upstreamComplete = runner.word('upstream-complete', [1]);
    const upstreamApproximation = runner.word('upstream-approximation', [0]);
    const parameters = runner.scalar('parameters', [0.25, 1e-5]);
    const plan = runner.scalar('plan', [1, 0, 2, 0, 1, 0]);
    await runner.withCompiled(
      {
        kind: 'points',
        source,
        target,
        plan: {
          kind: 'dense',
          values: plan.view,
          complete: upstreamComplete.view,
          approximation: upstreamApproximation.view
        }
      },
      parameters.view,
      3,
      sourcePositions.length,
      async submit => {
        submit();
        const expected = morphReference(sourcePositions, targetPositions, pairs, 0.25);
        expect((await runner.status())['complete']).toBe(1);
        expectAtoms(await runner.atoms(3), expected.atoms);
        expectValues(await runner.floats('projected'), expected.projected.flat());
        expectValues(await runner.floats('mass-diagnostics'), [4, 0, 0, 4]);

        upstreamComplete.buffer.write(Uint32Array.of(0));
        upstreamApproximation.buffer.write(Uint32Array.of(1));
        submit();
        expect(await runner.status()).toEqual({
          count: 3,
          'required-count': 3,
          overflow: 0,
          complete: 0,
          'invalid-count': 0,
          approximation: 1
        });

        // Change only pairing while preserving total and row masses. The target L1 error must fail.
        upstreamComplete.buffer.write(Uint32Array.of(1));
        plan.buffer.write(Float32Array.of(2, 0, 1, 0, 1, 0));
        submit();
        expect((await runner.status())['complete']).toBe(0);
        expectValues(await runner.floats('mass-diagnostics'), [4, 0, 2, 4]);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('clamps the atom count while preserving whole-plan marginal and barycentric diagnostics', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const parameters = runner.scalar('parameters', [0.5, 1e-5]);
    await runner.withCompiled(
      {
        kind: 'points',
        source: runner.distribution('source', [[6, 0]], [1]),
        target: runner.distribution(
          'target',
          [
            [0, 0],
            [8, 0]
          ],
          [0.25, 0.75]
        ),
        plan: {kind: 'quantile'}
      },
      parameters.view,
      1,
      1,
      async submit => {
        submit();
        expect(await runner.status()).toEqual({
          count: 1,
          'required-count': 2,
          overflow: 1,
          complete: 0,
          'invalid-count': 0,
          approximation: 0
        });
        expectAtoms(await runner.atoms(1), [
          {sourceRow: 0, targetRow: 0, mass: 0.25, position: [3, 0]}
        ]);
        expectValues(await runner.floats('barycentric'), [6, 0]);
        expectValues(await runner.floats('mass-diagnostics'), [1, 0, 0, 1]);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('withholds a certificate when a rounded dense marginal can hide excess mass', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const excess = 2 ** -14;
    const plan = runner.scalar('plan', [4096, excess]);
    const parameters = runner.scalar('parameters', [0.5, 1e-5]);
    await runner.withCompiled(
      {
        kind: 'points',
        source: runner.distribution(
          'source',
          [
            [0, 0],
            [1, 0]
          ],
          [4096, excess]
        ),
        target: runner.distribution('target', [[2, 0]], [4096]),
        plan: {kind: 'dense', values: plan.view}
      },
      parameters.view,
      2,
      2,
      async submit => {
        submit();
        const status = await runner.status();
        expect(status['count']).toBe(2);
        expect(status['invalid-count']).toBe(0);
        expect(status['complete']).toBe(0);
        expect((await runner.atoms(2)).map(atom => atom.mass)).toEqual([4096, excess]);
        // A larger tolerance admits the same numerical bound.
        parameters.buffer.write(Float32Array.of(0.5, 0.01));
        submit();
        expect((await runner.status())['complete']).toBe(1);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('excludes dense pairs with rejected marginals and keeps a legitimate zero for diagnostics', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const source = runner.distribution('source', [[1, 2]], [1]);
    const target = runner.distribution('target', [[3, 4]], [1]);
    const sourceMass = runner.scalar('source-replay', [-1]);
    const targetMass = runner.scalar('target-replay', [1]);
    const plan = runner.scalar('plan', [1]);
    await runner.withCompiled(
      {
        kind: 'points',
        source: {...source, mass: sourceMass.view},
        target: {...target, mass: targetMass.view},
        plan: {kind: 'dense', values: plan.view}
      },
      runner.scalar('parameters', [0.5, 1e-5]).view,
      1,
      1,
      async submit => {
        submit();
        expect((await runner.status())['count']).toBe(0);
        expect((await runner.status())['invalid-count']).toBe(1);
        expect(await runner.words('validity')).toEqual([0]);
        expectValues(await runner.floats('barycentric'), [NaN, NaN]);

        sourceMass.buffer.write(Float32Array.of(0));
        submit();
        expect((await runner.status())['count']).toBe(1);
        expect((await runner.status())['invalid-count']).toBe(0);
        expect((await runner.status())['complete']).toBe(0);
        expectValues(await runner.floats('mass-diagnostics'), [1, 1, 0, 1]);

        sourceMass.buffer.write(Float32Array.of(1));
        targetMass.buffer.write(Float32Array.of(NaN));
        submit();
        expect((await runner.status())['count']).toBe(0);
        expect((await runner.status())['invalid-count']).toBe(1);
        expect(await runner.words('validity')).toEqual([0]);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('retains a positive interval between prefixes that round to the same float32 value', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const tinyMass = 2 ** -36;
    const sourcePositions = [
      [0, 0],
      [1, 0],
      [2, 0]
    ] as const;
    const targetPositions = [
      [3, 0],
      [4, 0],
      [5, 0]
    ] as const;
    const sourceMass = [1, tinyMass, 1];
    const targetMass = [1, 1, tinyMass];
    const sourceWeights = runner.scalar('source-weights', sourceMass);
    const targetWeights = runner.scalar('target-weights', targetMass);
    const source = runner.distribution('source', sourcePositions, sourceMass);
    const target = runner.distribution('target', targetPositions, targetMass);
    const expected = morphReference(
      sourcePositions,
      targetPositions,
      coupleQuantiles(sourceMass, targetMass),
      0.5
    );
    await runner.withCompiled(
      {
        kind: 'points',
        source: {...source, mass: sourceWeights.view},
        target: {...target, mass: targetWeights.view},
        plan: {kind: 'quantile'}
      },
      runner.scalar('parameters', [0.5, 1e-5]).view,
      5,
      3,
      async submit => {
        submit();
        expect((await runner.status())['complete']).toBe(1);
        const atoms = await runner.atoms(4);
        expectAtoms(atoms, expected.atoms);
        expect(atoms.find(atom => atom.sourceRow === 1)?.mass).toBe(tinyMass);
        expect(atoms.find(atom => atom.targetRow === 2)?.mass).toBe(tinyMass);
        // Each entry fits in uint64 units. The true total is 2^64 + 1 and cannot be scanned.
        sourceWeights.buffer.write(Float32Array.of(1, 1, 2 ** -63));
        targetWeights.buffer.write(Float32Array.of(1, 1, 2 ** -63));
        submit();
        expect((await runner.status())['invalid-count']).toBe(1);
        expect((await runner.status())['complete']).toBe(0);
        expect((await runner.status())['count']).toBe(0);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('keeps exact two-row quantiles and diagnoses unequal integer totals and subnormal intervals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const tinyMass = 2 ** -50;
    const source = runner.distribution(
      'source',
      [
        [0, 0],
        [1, 0]
      ],
      [1, tinyMass]
    );
    const target = runner.distribution(
      'target',
      [
        [3, 0],
        [4, 0]
      ],
      [1, tinyMass]
    );
    const sourceWeights = runner.scalar('source-weights', [1, tinyMass]);
    const targetWeights = runner.scalar('target-weights', [1, tinyMass]);
    await runner.withCompiled(
      {
        kind: 'points',
        source: {...source, mass: sourceWeights.view},
        target: {...target, mass: targetWeights.view},
        plan: {kind: 'quantile'}
      },
      runner.scalar('parameters', [0.5, 1e-5]).view,
      3,
      2,
      async submit => {
        submit();
        expect((await runner.status())['complete']).toBe(1);
        expect((await runner.status())['invalid-count']).toBe(0);
        expect((await runner.atoms(2)).find(atom => atom.sourceRow === 1)?.mass).toBe(tinyMass);

        targetWeights.buffer.write(Float32Array.of(1, 0));
        submit();
        expect((await runner.status())['invalid-count']).toBe(0);
        expect((await runner.status())['complete']).toBe(0);
        expect((await runner.status())['count']).toBe(1);

        sourceWeights.buffer.write(Float32Array.of(2 ** -120, 2 ** -149));
        targetWeights.buffer.write(Float32Array.of(2 ** -120, 2 ** -149));
        submit();
        expect((await runner.status())['invalid-count']).toBe(2);
        expect((await runner.status())['complete']).toBe(0);
        expect((await runner.status())['count']).toBe(1);

        const normalMass = 2 ** -125;
        const subnormalInterval = 2 ** -148;
        sourceWeights.buffer.write(Float32Array.of(normalMass, normalMass));
        targetWeights.buffer.write(
          Float32Array.of(normalMass + subnormalInterval, normalMass - subnormalInterval)
        );
        submit();
        expect((await runner.status())['invalid-count']).toBe(1);
        expect((await runner.status())['complete']).toBe(0);
        expect((await runner.status())['count']).toBe(2);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('reconstructs a Sinkhorn split, respects a rotated affine, and conserves density through four-cell deposition', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const grid = {
      width: 2,
      height: 2,
      affine: [0, 3, 100, 2, 0, 200],
      pixelInterpretation: 'area'
    } as const;
    const sourcePositions = [
      [101.5, 201],
      [101.5, 203],
      [104.5, 201],
      [104.5, 203]
    ] as const;
    const indexPositions = [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1]
    ] as const;
    const pairs = [
      {sourceRow: 0, targetRow: 0, mass: 0.25},
      {sourceRow: 0, targetRow: 3, mass: 0.75}
    ];
    const sourceLogs = runner.scalar('source-logs', [0, 0, -1e30, -1e30]);
    const targetLogs = runner.scalar('target-logs', [Math.log(0.25), -1e30, -1e30, Math.log(0.75)]);
    const sourceMask = runner.word('source-validity', [1, 0, 1, 1]);
    const converged = runner.word('converged', [1]);
    const invalidCount = runner.word('upstream-invalid', [0]);
    const epsilon = runner.scalar('epsilon', [1]);
    const parameters = runner.scalar(
      'parameters',
      Array.from(getGPUTransportMorphParameterValues({time: 0.5, grid}))
    );
    const sinkhornParameters = runner.scalar(
      'sinkhorn-parameters',
      Array.from(getGPUSinkhornDivergenceParameterValues({cellWidth: 2, cellHeight: 3, epsilon: 1}))
    );
    await runner.withCompiled(
      {
        kind: 'sinkhorn-grid',
        grid,
        source: makeGPURasterBand(sourceLogs.view, grid, {validity: sourceMask.view}),
        target: makeGPURasterBand(targetLogs.view, grid),
        // For the only positive source, g_j = distanceSquared(0,j) and f_0 = 0.
        sourcePotential: runner.scalar('source-potential', [0, NaN, 0, 0]).view,
        targetPotential: runner.scalar('target-potential', [0, 0, 0, 13]).view,
        epsilon: epsilon.view,
        sinkhornParameters: sinkhornParameters.view,
        converged: converged.view,
        invalidCount: invalidCount.view
      },
      parameters.view,
      4,
      4,
      async submit => {
        for (const time of [0.5, 0, 1]) {
          parameters.buffer.write(getGPUTransportMorphParameterValues({time, grid}));
          submit();
          expect(await runner.status()).toEqual({
            count: 2,
            'required-count': 2,
            overflow: 0,
            complete: 1,
            'invalid-count': 0,
            approximation: 1
          });
          const geometry = morphReference(sourcePositions, sourcePositions, pairs, time);
          const indexGeometry = morphReference(indexPositions, indexPositions, pairs, time);
          expectAtoms(await runner.atoms(2), geometry.atoms);
          expectValues(await runner.floats('projected'), geometry.projected.flat());
          expectValues(
            await runner.floats('density'),
            rasterDensityReference(2, 2, 6, indexGeometry.atoms)
          );
          expect(await runner.words('raster-validity')).toEqual([1, 1, 1, 1]);
          expectValues(await runner.floats('mass-diagnostics'), [1, 0, 0, 1]);
        }
        converged.buffer.write(Uint32Array.of(0));
        submit();
        expect(await runner.status()).toEqual({
          count: 2,
          'required-count': 2,
          overflow: 0,
          complete: 0,
          'invalid-count': 0,
          approximation: 1
        });
        converged.buffer.write(Uint32Array.of(1));
        invalidCount.buffer.write(Uint32Array.of(2));
        submit();
        expect(await runner.status()).toEqual({
          count: 2,
          'required-count': 2,
          overflow: 0,
          complete: 0,
          'invalid-count': 2,
          approximation: 1
        });
        epsilon.buffer.write(Float32Array.of(0));
        submit();
        expect((await runner.status())['count']).toBe(0);
        expect(await runner.words('raster-validity')).toEqual([0, 0, 0, 0]);
        expectValues(await runner.floats('density'), [NaN, NaN, NaN, NaN]);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('cancels the cost before applying log masses at both equivalent dual gauges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [30, 1]});
    const sourcePotentials = runner.scalar('source-potentials', [0, 0]);
    const targetPotentials = runner.scalar('target-potentials', [0, 900]);
    const source = runner.scalar('source-logs', [0, -1e30]);
    const target = runner.scalar('target-logs', [Math.log(0.5), Math.log(0.5)]);
    const metric = runner.scalar('sinkhorn-parameters', [30, 1]);
    const parameters = runner.scalar(
      'parameters',
      Array.from(getGPUTransportMorphParameterValues({time: 1, grid}))
    );
    await runner.withCompiled(
      {
        kind: 'sinkhorn-grid',
        grid,
        source: makeGPURasterBand(source.view, grid),
        target: makeGPURasterBand(target.view, grid),
        sourcePotential: sourcePotentials.view,
        targetPotential: targetPotentials.view,
        epsilon: runner.scalar('epsilon', [1]).view,
        sinkhornParameters: metric.view
      },
      parameters.view,
      2,
      2,
      async submit => {
        for (const gauge of [0, 4096]) {
          sourcePotentials.buffer.write(Float32Array.of(gauge, 0));
          targetPotentials.buffer.write(Float32Array.of(-gauge, 900 - gauge));
          submit();
          const status = await runner.status();
          expect(status['complete']).toBe(1);
          expect(status['count']).toBe(2);
          const atoms = await runner.atoms(2);
          for (const atom of atoms) expect(Math.abs(atom.mass - 0.5)).toBeLessThan(2e-6);
          expectValues(await runner.floats('mass-diagnostics'), [1, 0, 0, 1]);
        }
      }
    );
  } finally {
    runner.destroy();
  }
});

it('reconstructs a two-source axial coupling and rejects a metric that reverses its preference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const grid = makeGPURasterMetadata({width: 2, height: 2, cellSize: [3, 1]});
    const epsilon = 8 / Math.log(3);
    // Horizontal cost is 9, vertical cost is 1, so the two Gibbs weights have ratio 1:3.
    const targetPotential = 1 + epsilon * Math.log(1.5);
    const logHalf = Math.log(0.5);
    const source = runner.scalar('source-logs', [logHalf, -1e30, -1e30, logHalf]);
    const target = runner.scalar('target-logs', [-1e30, logHalf, logHalf, -1e30]);
    const metric = runner.scalar('sinkhorn-parameters', [3, 1]);
    const parameters = runner.scalar(
      'parameters',
      Array.from(getGPUTransportMorphParameterValues({time: 0.5, grid}))
    );
    const positions = [
      [1.5, -0.5],
      [4.5, -0.5],
      [1.5, -1.5],
      [4.5, -1.5]
    ] as const;
    const pairs = [
      {sourceRow: 0, targetRow: 1, mass: 0.125},
      {sourceRow: 0, targetRow: 2, mass: 0.375},
      {sourceRow: 3, targetRow: 1, mass: 0.375},
      {sourceRow: 3, targetRow: 2, mass: 0.125}
    ];
    await runner.withCompiled(
      {
        kind: 'sinkhorn-grid',
        grid,
        source: makeGPURasterBand(source.view, grid),
        target: makeGPURasterBand(target.view, grid),
        sourcePotential: runner.scalar('source-potentials', [0, 0, 0, 0]).view,
        targetPotential: runner.scalar('target-potentials', [
          0,
          targetPotential,
          targetPotential,
          0
        ]).view,
        epsilon: runner.scalar('epsilon', [epsilon]).view,
        sinkhornParameters: metric.view
      },
      parameters.view,
      4,
      4,
      async submit => {
        submit();
        expect((await runner.status())['complete']).toBe(1);
        expect((await runner.status())['count']).toBe(4);
        expectAtoms(await runner.atoms(4), morphReference(positions, positions, pairs, 0.5).atoms);

        // With the axes exchanged, the masses would still balance but the preferred direction flips.
        metric.buffer.write(Float32Array.of(1, 3));
        submit();
        expect((await runner.status())['complete']).toBe(0);
        expect((await runner.status())['count']).toBe(0);
        expect(await runner.words('validity')).toEqual([0, 0, 0, 0]);
        expect(await runner.words('raster-validity')).toEqual([0, 0, 0, 0]);
      }
    );
  } finally {
    runner.destroy();
  }
});

it('takes live cross-plan factors from a preceding Sinkhorn solve stopped mid-schedule', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = makeRunner(device);
  try {
    const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: [2, 1]});
    const requestedEpsilon = 0.5;
    const liveEpsilon = 2;
    const sinkhornParameters = runner.scalar(
      'sinkhorn-parameters',
      Array.from(
        getGPUSinkhornDivergenceParameterValues({
          cellWidth: 2,
          cellHeight: 1,
          epsilon: requestedEpsilon,
          epsilonStart: 4,
          scalingFactor: 0.5
        })
      )
    );
    const crossPlan = {
      sourceLogMass: runner.outputView('solver-source-logs', 'float32', 2),
      targetLogMass: runner.outputView('solver-target-logs', 'float32', 2),
      sourcePotential: runner.outputView('solver-source-potential', 'float32', 2),
      targetPotential: runner.outputView('solver-target-potential', 'float32', 2),
      epsilon: runner.outputView('solver-epsilon', 'float32', 1)
    };
    const converged = runner.outputView('solver-converged', 'uint32', 1);
    const invalidCount = runner.outputView('solver-invalid', 'uint32', 1);
    const iterationLimitReached = runner.outputView('solver-limit', 'uint32', 1);
    const sourceMass = runner.scalar('solver-source', [2, 2]);
    const targetMass = runner.scalar('solver-target', [3, 3]);
    runner.graph.add(
      new GPUSinkhornDivergence({
        grid,
        source: sourceMass.view,
        target: targetMass.view,
        parameters: sinkhornParameters.view,
        maximumIterations: 1,
        output: {
          divergence: runner.outputView('solver-divergence', 'float32', 1),
          status: {converged, invalidCount, iterationLimitReached},
          crossPlan
        }
      })
    );
    const parameters = runner.scalar(
      'parameters',
      Array.from(getGPUTransportMorphParameterValues({time: 0.5, grid}))
    );
    // Symmetry makes all factors uniform on each side. The final source update normalizes
    // each row, so off/diagonal is exp(-cost / liveEpsilon), independent of the first target update.
    const ratio = Math.exp(-4 / liveEpsilon);
    const diagonal = 0.5 / (1 + ratio);
    const offDiagonal = 0.5 - diagonal;
    const positions = [
      [1, -0.5],
      [3, -0.5]
    ] as const;
    const pairs = [
      {sourceRow: 0, targetRow: 0, mass: diagonal},
      {sourceRow: 0, targetRow: 1, mass: offDiagonal},
      {sourceRow: 1, targetRow: 0, mass: offDiagonal},
      {sourceRow: 1, targetRow: 1, mass: diagonal}
    ];
    await runner.withCompiled(
      {
        kind: 'sinkhorn-grid',
        grid,
        source: makeGPURasterBand(crossPlan.sourceLogMass, grid),
        target: makeGPURasterBand(crossPlan.targetLogMass, grid),
        sourcePotential: crossPlan.sourcePotential,
        targetPotential: crossPlan.targetPotential,
        epsilon: crossPlan.epsilon,
        sinkhornParameters: sinkhornParameters.view,
        converged,
        invalidCount
      },
      parameters.view,
      4,
      2,
      async submit => {
        submit();
        expect(await runner.floats('solver-epsilon')).toEqual([liveEpsilon]);
        expect(await runner.words('solver-limit')).toEqual([1]);
        expect(await runner.words('solver-converged')).toEqual([0]);
        expectValues(await runner.floats('solver-source-logs'), [Math.log(0.5), Math.log(0.5)]);
        expectValues(await runner.floats('solver-target-logs'), [Math.log(0.5), Math.log(0.5)]);
        expect(await runner.status()).toEqual({
          count: 4,
          'required-count': 4,
          overflow: 0,
          complete: 0,
          'invalid-count': 0,
          approximation: 1
        });
        expectAtoms(await runner.atoms(4), morphReference(positions, positions, pairs, 0.5).atoms);
        expectValues(await runner.floats('mass-diagnostics'), [1, 0, 0, 1]);

        // The producer must clear every factor destination when a replay has no source mass.
        sourceMass.buffer.write(Float32Array.of(0, 0));
        submit();
        expectValues(await runner.floats('solver-epsilon'), [NaN]);
        for (const name of [
          'solver-source-logs',
          'solver-target-logs',
          'solver-source-potential',
          'solver-target-potential'
        ])
          expectValues(await runner.floats(name), [NaN, NaN]);
        expect((await runner.status())['count']).toBe(0);
      }
    );
  } finally {
    runner.destroy();
  }
});
