// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPUPointPatternEnvelopeOperation} from '../../../src/gpu-spatial-analysis/point-process/cpu-point-pattern-envelope-operation';
import {GPUInhomogeneousPointPattern} from '../../../src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern';
import {
  GPUPointPatternEnvelopeOperation,
  type PointPatternEnvelopeOperationProps
} from '../../../src/gpu-spatial-analysis/point-process/gpu-point-pattern-envelope-operation';
import {GPUStudyWindowPreparation} from '../../../src/gpu-spatial-analysis/study-window/gpu-study-window-preparation';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ADJACENT_RADII_FIXTURE,
  BOUNDARY_CASES,
  computeIsotropicPatternOracle,
  computeRankLengthOracle,
  DISCONNECTED_WINDOW,
  getRankLengthFixture,
  type IsotropicFixture,
  RECTANGLE_WINDOW,
  ROUNDED_DISTANCE_FIXTURE,
  UNIT_SQUARE_WINDOW,
  WINDOW_WITH_HOLE
} from './point-pattern-refinements-oracle';

const RECTANGLE_FIXTURE: IsotropicFixture = {
  window: RECTANGLE_WINDOW,
  positions: [
    [1, 5],
    [3, 5],
    [-1, 5]
  ],
  intensity: [2, 4, NaN],
  radii: [1, 2, 3]
};

function createIsotropicGraph(device: Device, fixture: IsotropicFixture, bandwidth?: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const createView = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    values: readonly number[]
  ) => {
    const buffer = device.createBuffer({
      data: format === 'uint32' ? Uint32Array.from(values) : Float32Array.from(values),
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const rows = values.length / (format === 'float32x2' ? 2 : 1);
    return {
      buffer,
      view: importGraphBuffer(graph, `isotropic-test-${buffers.length}`, buffer, format, rows)
    };
  };
  const ringOffsets = [0];
  const polygonOffsets = [0];
  for (const polygon of fixture.window) {
    for (const ring of polygon) {
      ringOffsets.push(ringOffsets[ringOffsets.length - 1] + ring.length);
    }
    polygonOffsets.push(polygonOffsets[polygonOffsets.length - 1] + polygon.length);
  }
  let window: GPUStudyWindowPreparation | undefined;
  const destroyInputs = () => {
    try {
      window?.destroy();
    } finally {
      buffers.forEach(buffer => buffer.destroy());
    }
  };
  try {
    window = new GPUStudyWindowPreparation({
      positions: createView('float32x2', fixture.window.flat(3)).view,
      ringOffsets: createView('uint32', ringOffsets).view,
      polygonOffsets: createView('uint32', polygonOffsets).view,
      featureOffsets: createView('uint32', [0, fixture.window.length]).view,
      samplingGrid: [8, 8]
    });
    const positions = createView('float32x2', fixture.positions.flat());
    const supplied = createView('float32', fixture.intensity);
    const radii = createView('float32', fixture.radii);
    const intensity = createView(
      'float32',
      fixture.intensity.map(() => -9)
    );
    const k = createView(
      'float32',
      fixture.radii.map(() => -9)
    );
    const correlation = createView(
      'float32',
      fixture.radii.map(() => -9)
    );
    const status = createView(
      'uint32',
      fixture.radii.map(() => 99)
    );
    graph.add(window);
    graph.add(
      new GPUInhomogeneousPointPattern({
        positions: positions.view,
        studyWindow: window,
        ...(bandwidth === undefined
          ? {suppliedIntensity: supplied.view}
          : {bandwidth, selfContribution: 'include'}),
        radii: radii.view,
        edgeCorrection: 'isotropic',
        output: {
          intensity: intensity.view,
          k: k.view,
          pairCorrelation: correlation.view,
          status: status.view
        }
      })
    );
    const compiled = graph.compile();
    return {
      async run() {
        submitGraph(device, compiled, undefined);
        return {
          intensity: await readFloat32(intensity.buffer, fixture.positions.length),
          k: await readFloat32(k.buffer, fixture.radii.length),
          pairCorrelation: await readFloat32(correlation.buffer, fixture.radii.length),
          status: await readUint32(status.buffer, fixture.radii.length)
        };
      },
      updateIntensity(values: readonly number[]) {
        supplied.buffer.write(Float32Array.from(values));
      },
      updateRadii(values: readonly number[]) {
        radii.buffer.write(Float32Array.from(values));
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyInputs();
        }
      }
    };
  } catch (error) {
    destroyInputs();
    throw error;
  }
}

function expectIsotropicResult(
  actual: Awaited<ReturnType<ReturnType<typeof createIsotropicGraph>['run']>>,
  fixture: IsotropicFixture
): void {
  const expected = computeIsotropicPatternOracle(fixture);
  expect(actual.status).toEqual(expected.status);
  for (const field of ['intensity', 'k', 'pairCorrelation'] as const) {
    expect(actual[field].length).toBe(expected[field].length);
    expected[field].forEach((value, index) => {
      if (Number.isNaN(value)) expect(actual[field][index]).toBeNaN();
      else if (value === 0) expect(actual[field][index]).toBe(0);
      else {
        // The production kernel partitions the circumference via float32 signed fans.
        expect(Math.abs(actual[field][index] - value)).toBeLessThan(1e-8 + 2e-5 * Math.abs(value));
      }
    });
  }
}

it('PP01 replays unequal intensities and invalid radii through the same isotropic graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const state = createIsotropicGraph(device, RECTANGLE_FIXTURE);
  try {
    expectIsotropicResult(await state.run(), RECTANGLE_FIXTURE);
    const higherIntensity = {...RECTANGLE_FIXTURE, intensity: [4, 8, NaN]};
    state.updateIntensity(higherIntensity.intensity);
    expectIsotropicResult(await state.run(), higherIntensity);
    const malformedRadii = {...higherIntensity, radii: [1, 2, 1.5]};
    state.updateRadii(malformedRadii.radii);
    expectIsotropicResult(await state.run(), malformedRadii);
    state.updateRadii(RECTANGLE_FIXTURE.radii);
    const invalidIntensity = {...RECTANGLE_FIXTURE, intensity: [0, 8, NaN]};
    state.updateIntensity(invalidIntensity.intensity);
    expectIsotropicResult(await state.run(), invalidIntensity);
    state.updateIntensity(RECTANGLE_FIXTURE.intensity);
    expectIsotropicResult(await state.run(), RECTANGLE_FIXTURE);
  } finally {
    state.destroy();
  }
});

it('PP01 excludes a pair outside the cutoff even when its rounded length equals that cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const state = createIsotropicGraph(device, ROUNDED_DISTANCE_FIXTURE);
  try {
    expectIsotropicResult(await state.run(), ROUNDED_DISTANCE_FIXTURE);
    const smallerCutoff = {...ROUNDED_DISTANCE_FIXTURE, radii: [0.5, 1]};
    state.updateRadii(smallerCutoff.radii);
    expectIsotropicResult(await state.run(), smallerCutoff);
  } finally {
    state.destroy();
  }
});

it('PP01 agrees with float64 annular area at adjacent ordinary radii', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const state = createIsotropicGraph(device, ADJACENT_RADII_FIXTURE);
  try {
    expectIsotropicResult(await state.run(), ADJACENT_RADII_FIXTURE);
  } finally {
    state.destroy();
  }
});

const POLYGON_CASES: ReadonlyArray<{name: string; fixture: IsotropicFixture}> = [
  {
    name: 'hole and distinct coincident rows',
    fixture: {
      window: WINDOW_WITH_HOLE,
      positions: [
        [3, 5],
        [3, 7],
        [3, 5],
        [5, 5]
      ],
      intensity: [2, 4, 8, 0],
      radii: [1, 2, 3]
    }
  },
  {
    name: 'disconnected components',
    fixture: {
      window: DISCONNECTED_WINDOW,
      positions: [
        [3, 2],
        [6, 2]
      ],
      intensity: [0.5, 1],
      radii: [1, 3, 4]
    }
  },
  {
    name: 'single included event with no pair slots',
    fixture: {
      window: RECTANGLE_WINDOW,
      positions: [[5, 5]],
      intensity: [1],
      radii: [1, 2, 3]
    }
  }
];

for (const {name, fixture} of [...POLYGON_CASES, ...BOUNDARY_CASES]) {
  it(`PP01 matches the arc-intersection oracle for ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const state = createIsotropicGraph(device, fixture);
    try {
      expectIsotropicResult(await state.run(), fixture);
    } finally {
      state.destroy();
    }
  });
}

it('PP01 feeds estimated event intensity to the same isotropic estimator', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Each bandwidth-.5 disk is inside the window and contains only its own event.
  const fixture = {...RECTANGLE_FIXTURE, intensity: [8 / Math.PI, 8 / Math.PI, NaN]};
  const state = createIsotropicGraph(device, fixture, 0.5);
  try {
    expectIsotropicResult(await state.run(), fixture);
  } finally {
    state.destroy();
  }
});

it('PP01 suppresses only radii that need an unrepresentable pair weight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const state = createIsotropicGraph(device, {
    ...RECTANGLE_FIXTURE,
    intensity: [2 ** -80, 2 ** -80, NaN]
  });
  try {
    const result = await state.run();
    expect(result.status).toEqual([0, 4, 4]);
    expect(result.k).toEqual([0, NaN, NaN]);
    expect(result.pairCorrelation).toEqual([0, NaN, NaN]);
  } finally {
    state.destroy();
  }
});

const COINCIDENT_UNIT_SQUARE: IsotropicFixture = {
  window: UNIT_SQUARE_WINDOW,
  positions: [
    [0.5, 0.5],
    [0.5, 0.5]
  ],
  intensity: [1, 1],
  radii: [2 ** -65, 0.5]
};

it('PP01 reports a positive pair weight below float32 range as unresolved', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const state = createIsotropicGraph(device, {
    ...COINCIDENT_UNIT_SQUARE,
    intensity: [2 ** 76, 2 ** 76],
    radii: [0.25, 0.5]
  });
  try {
    const result = await state.run();
    // The combined weight is 2 / (2^76 * 2^76) = 2^-151.
    expect(result.status).toEqual([4, 4]);
    expect(result.k).toEqual([NaN, NaN]);
    expect(result.pairCorrelation).toEqual([NaN, NaN]);
  } finally {
    state.destroy();
  }
});

it('PP01 flags annular overflow while keeping K and later annuli usable', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const state = createIsotropicGraph(device, COINCIDENT_UNIT_SQUARE);
  try {
    const result = await state.run();
    expect(result.status).toEqual([5, 0]);
    expect(result.k).toEqual([2, 2]);
    expect(result.pairCorrelation).toEqual([NaN, 0]);
    // The second radius is greater than half the unit square's diameter.
    state.updateRadii([0.25, 1]);
    expectIsotropicResult(await state.run(), {...COINCIDENT_UNIT_SQUARE, radii: [0.25, 1]});
    // K = 2^125 still fits float32, and dividing it by pi/64 does not.
    state.updateRadii([0.125, 0.5]);
    state.updateIntensity([2 ** -62, 2 ** -62]);
    const ordinaryRadius = await state.run();
    expect(ordinaryRadius.status).toEqual([5, 0]);
    expect(ordinaryRadius.k).toEqual([2 ** 125, 2 ** 125]);
    expect(ordinaryRadius.pairCorrelation).toEqual([NaN, 0]);
  } finally {
    state.destroy();
  }
});

it('PP01 releases test buffers and the window if graph compilation fails', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const failure = new Error('PP01 fixture graph compilation failure');
  const allocations = vi.spyOn(device, 'createBuffer');
  const destroyWindow = vi.spyOn(GPUStudyWindowPreparation.prototype, 'destroy');
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementationOnce(() => {
    throw failure;
  });
  try {
    expect(() => createIsotropicGraph(device, RECTANGLE_FIXTURE)).toThrow(failure);
    expect(compile).toHaveBeenCalledTimes(1);
    expect(destroyWindow).toHaveBeenCalled();
    expect(allocations.mock.results.length).toBeGreaterThanOrEqual(11);
    for (const allocation of allocations.mock.results) {
      if (allocation.type === 'return') expect(allocation.value.destroyed).toBe(true);
    }
  } finally {
    compile.mockRestore();
    destroyWindow.mockRestore();
    for (const allocation of allocations.mock.results) {
      if (allocation.type === 'return' && !allocation.value.destroyed) allocation.value.destroy();
    }
    allocations.mockRestore();
  }
});

const RANK_CASES = [
  {name: 'later rank breaks tie', ...getRankLengthFixture(2), level: 0.6},
  {name: 'full-vector tie straddles cutoff', ...getRankLengthFixture(0), level: 0.8},
  {
    name: 'level immediately below attainable cutoff',
    ...getRankLengthFixture(2),
    level: 0.6 - Number.EPSILON / 2
  },
  {
    name: 'half midrank and signed-zero tie',
    observed: Float32Array.of(0),
    simulations: Float32Array.of(-0, 2),
    level: 1 / 3
  },
  {
    name: 'finite negative ordinates',
    observed: Float32Array.of(-1),
    simulations: Float32Array.of(-2, 1),
    level: 2 / 3
  },
  {
    name: 'invalid simulated ordinate',
    observed: Float32Array.of(0, 1),
    simulations: Float32Array.of(0, 1, Infinity, 2),
    level: 0.6
  }
];

for (const {name, observed, simulations, level} of RANK_CASES) {
  it(`PP02 matches an independent rank-count oracle for ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const props: PointPatternEnvelopeOperationProps = {
      observed: 'observed',
      simulations: 'simulations',
      curveRowCount: observed.length,
      statistic: 'extreme-rank',
      rankTieBreaker: 'extreme-rank-length',
      significanceLevel: level,
      nullModel: 'exchangeable fixture',
      fittedParameters: 'none',
      output: {
        lower: 'lower',
        upper: 'upper',
        statistics: 'statistics',
        status: 'status',
        pValueInterval: 'pValueInterval'
      }
    };
    const inputs = {
      observed: {format: 'float32' as const, values: observed},
      simulations: {format: 'float32' as const, values: simulations}
    };
    const expected = computeRankLengthOracle(observed, simulations, level);
    for (const Operation of [GPUPointPatternEnvelopeOperation, CPUPointPatternEnvelopeOperation]) {
      const result = await runOperationGraph(device, {
        inputs,
        outputs: Object.keys(expected),
        operations: [new Operation(props)]
      });
      for (const [field, values] of Object.entries(expected)) {
        expect(result[field].length).toBe(values.length);
        values.forEach((value, index) => {
          const actual = result[field][index];
          if (Number.isNaN(value)) expect(actual).toBeNaN();
          else if (
            field === 'lower' ||
            field === 'upper' ||
            field === 'status' ||
            value === 0 ||
            (field === 'statistics' && (index === 0 || index === 3))
          ) {
            // Bounds may copy either representation of a tied signed zero.
            expect(actual === value).toBe(true);
          } else {
            expect(Math.abs(actual - value)).toBeLessThan(2e-6 * Math.abs(value));
          }
        });
      }
    }
  });
}
