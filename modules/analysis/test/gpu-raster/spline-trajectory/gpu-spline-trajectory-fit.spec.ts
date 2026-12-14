// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUDistanceField,
  getGPUDistanceFieldParameterValues
} from '../../../src/raster-analysis/distance-field/index';
import {
  GPUSplineTrajectoryFit,
  getGPUSplineTrajectoryFitParameterValues,
  type GPUSplineTrajectoryFitStatus
} from '../../../src/raster-analysis/cost-distance/spline-trajectory/index';
import {FiniteDifferenceGradientCheck} from '../../../src/testing/inverse-problem/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  CORRIDOR_CLEARANCE,
  CORRIDOR_CONTROLS,
  CORRIDOR_GRID,
  CORRIDOR_ORIGIN,
  evaluateDenseSpline,
  fitDenseSpline,
  getCorridorField,
  getDenseSplineObjective,
  getDenseSplineResidual,
  type DenseSplineSettings
} from './spline-trajectory-oracle';

type FixtureOptions = {
  controls: Float32Array;
  settings: DenseSplineSettings;
  samplesPerSpan: number;
  maximumIterations: number;
  values?: Float32Array;
  grid?: GPURasterMetadata;
  localOrigin?: readonly [number, number];
  withValidityAndCertificate?: boolean;
};

const STATUS_NAMES = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'unresolvedCount',
  'complete',
  'approximation'
] as const;

const ASSESSMENT_SETTINGS = {
  minimumClearance: 1,
  smoothnessWeight: 0,
  stepSize: 0.125,
  tolerance: 0
};

function makeUnitPointGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'};
}

type Readback = {
  controlPoints: number[];
  positions: number[];
  derivatives: number[];
  secondDerivatives: number[];
  residuals: number[];
  validity: number[];
  status: Record<(typeof STATUS_NAMES)[number], number>;
};

type Fixture = {
  run: () => Promise<Readback>;
  controls: Buffer;
  clearance: Buffer;
  validity?: Buffer;
  complete?: Buffer;
  parameters: GPUParameterBuffer<'float32'>;
};

async function withSplineFixture(
  options: FixtureOptions,
  use: (fixture: Fixture) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const resources: {destroy(): void}[] = [];
  const track = <Resource extends {destroy(): void}>(resource: Resource): Resource => {
    resources.push(resource);
    return resource;
  };
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const {
      settings,
      samplesPerSpan,
      maximumIterations,
      grid = CORRIDOR_GRID,
      localOrigin = CORRIDOR_ORIGIN
    } = options;
    const cellCount = grid.width * grid.height;
    const controlCount = options.controls.length / 2;
    const sampleCount = (controlCount - 3) * samplesPerSpan + 1;

    const controls = track(createOutputBuffer(device, options.controls.length));
    controls.write(options.controls);
    const initialControlPoints = importGraphBuffer(
      graph,
      'initial-controls',
      controls,
      'float32x2',
      controlCount
    );
    const clearance = track(createOutputBuffer(device, cellCount));
    const clearanceValues = importGraphBuffer(
      graph,
      'clearance-values',
      clearance,
      'float32',
      cellCount
    );
    if (options.values) {
      clearance.write(options.values);
    } else {
      // Two horizontal walls of seed cell centers. Exact EDT clearance at (column, row) is
      // min(row, height - 1 - row). The fitter borrows this very output view.
      const seeds = track(
        createInputBuffer(
          device,
          Uint32Array.from({length: cellCount}, (_, index) =>
            Number(index < grid.width || index >= cellCount - grid.width)
          )
        )
      );
      const distanceSettings = track(
        new GPUParameterBuffer(device, {
          id: 'distance-settings',
          format: 'float32',
          length: 8,
          values: getGPUDistanceFieldParameterValues({localOrigin}, grid)
        })
      );
      graph.add(
        new GPUDistanceField({
          grid,
          parameters: distanceSettings.importToGraph(graph),
          seedMask: importGraphBuffer(graph, 'wall-seeds', seeds, 'uint32', cellCount),
          output: {distances: clearanceValues}
        })
      );
    }
    const validity = options.withValidityAndCertificate
      ? track(createOutputBuffer(device, cellCount))
      : undefined;
    validity?.write(new Uint32Array(cellCount).fill(1));
    const complete = options.withValidityAndCertificate
      ? track(createOutputBuffer(device, 1))
      : undefined;
    complete?.write(Uint32Array.of(1));
    const parameters = track(
      new GPUParameterBuffer(device, {
        id: 'fit-settings',
        format: 'float32',
        length: 8,
        values: getGPUSplineTrajectoryFitParameterValues({...settings, localOrigin}, grid)
      })
    );
    const makeVector = (name: string, count: number) => {
      const buffer = track(createOutputBuffer(device, 2 * count));
      return {buffer, view: importGraphBuffer(graph, name, buffer, 'float32x2', count)};
    };
    const outputControls = makeVector('output-controls', controlCount);
    const positions = makeVector('positions', sampleCount);
    const derivatives = makeVector('derivatives', sampleCount);
    const secondDerivatives = makeVector('second-derivatives', sampleCount);
    const residuals = track(createOutputBuffer(device, sampleCount));
    const outputValidity = track(createOutputBuffer(device, sampleCount));
    const statusBuffers = new Map<string, Buffer>();
    const statusViews = {} as Record<(typeof STATUS_NAMES)[number], GraphDataView<'uint32'>>;
    for (const name of STATUS_NAMES) {
      const buffer = track(createOutputBuffer(device, 1));
      statusBuffers.set(name, buffer);
      statusViews[name] = importGraphBuffer(graph, name, buffer, 'uint32', 1);
    }
    const status: GPUSplineTrajectoryFitStatus = statusViews;
    graph.add(
      new GPUSplineTrajectoryFit({
        grid,
        localOrigin,
        clearance: {
          id: 'corridor',
          format: 'float32',
          storage: {kind: 'buffer', values: clearanceValues},
          validity:
            validity && importGraphBuffer(graph, 'input-validity', validity, 'uint32', cellCount)
        },
        clearanceStatus: complete && {
          complete: importGraphBuffer(graph, 'input-complete', complete, 'uint32', 1)
        },
        initialControlPoints,
        parameters: parameters.importToGraph(graph),
        samplesPerSpan,
        maximumIterations,
        output: {
          controlPoints: outputControls.view,
          positions: positions.view,
          derivatives: derivatives.view,
          secondDerivatives: secondDerivatives.view,
          constraintResiduals: importGraphBuffer(
            graph,
            'constraint-residuals',
            residuals,
            'float32',
            sampleCount
          ),
          validity: importGraphBuffer(
            graph,
            'output-validity',
            outputValidity,
            'uint32',
            sampleCount
          ),
          status
        }
      })
    );
    const execution = graph.compile();
    compiled = execution;
    await use({
      controls,
      clearance,
      validity,
      complete,
      parameters,
      async run() {
        submitGraph(device, execution);
        const values = await Promise.all([
          readFloat32(outputControls.buffer),
          readFloat32(positions.buffer),
          readFloat32(derivatives.buffer),
          readFloat32(secondDerivatives.buffer),
          readFloat32(residuals),
          readUint32(outputValidity)
        ]);
        const status = await Promise.all(
          STATUS_NAMES.map(
            async name => [name, (await readUint32(statusBuffers.get(name)!, 1))[0]] as const
          )
        );
        return {
          controlPoints: values[0],
          positions: values[1],
          derivatives: values[2],
          secondDerivatives: values[3],
          residuals: values[4],
          validity: values[5],
          status: Object.fromEntries(status) as Readback['status']
        };
      }
    });
  } finally {
    compiled?.destroy();
    for (const resource of resources.reverse()) resource.destroy();
  }
}

function expectNear(actual: number[], expected: ArrayLike<number>, tolerance: number): void {
  expect(actual).toHaveLength(expected.length);
  for (let index = 0; index < actual.length; index++) {
    expect(Number.isFinite(actual[index]), `nonfinite value at word ${index}`).toBe(true);
    expect(Math.abs(actual[index] - expected[index]), `word ${index}`).toBeLessThanOrEqual(
      tolerance
    );
  }
}

function expectDenseFit(result: Readback, oracle: ReturnType<typeof fitDenseSpline>): void {
  expectNear(result.controlPoints, oracle.controls, 3e-5);
  expectNear(
    result.positions,
    oracle.samples.flatMap(row => row.position),
    5e-5
  );
  expectNear(
    result.derivatives,
    oracle.samples.flatMap(row => row.derivative),
    2e-4
  );
  expectNear(
    result.secondDerivatives,
    oracle.samples.flatMap(row => row.secondDerivative),
    2e-3
  );
  expectNear(
    result.residuals,
    oracle.samples.map(row => row.residual),
    5e-5
  );
  expect(result.validity).toEqual(oracle.samples.map(() => 1));
  expect(result.status.iterationCount).toBe(oracle.iterationCount);
  expect(result.status.converged).toBe(Number(oracle.converged));
}

it('fits a curved seed into an exact distance-field corridor and leaves its sources intact', async () => {
  const settings = {
    minimumClearance: 1.5,
    smoothnessWeight: Math.fround(0.025),
    stepSize: 0.25,
    tolerance: 0
  };
  const samplesPerSpan = 8;
  const maximumIterations = 24;
  const field = getCorridorField();
  const oracle = fitDenseSpline(
    CORRIDOR_CONTROLS,
    field,
    settings,
    samplesPerSpan,
    maximumIterations
  );
  await withSplineFixture(
    {controls: CORRIDOR_CONTROLS, settings, samplesPerSpan, maximumIterations},
    async fixture => {
      const result = await fixture.run();
      expectDenseFit(result, oracle);
      expect(result.positions.slice(0, 2)).toEqual([0.5, 2.5]);
      expect(result.positions.slice(-2)).toEqual([3.5, 2.5]);
      expect(result.status).toEqual({
        iterationCount: 24,
        converged: 0,
        iterationLimitReached: 1,
        unresolvedCount: 0,
        complete: 1,
        approximation: 1
      });
      expect(getDenseSplineResidual(CORRIDOR_CONTROLS, 0.5, field, settings.minimumClearance)).toBe(
        1
      );
      for (let index = 0; index <= 128; index++) {
        expect(
          getDenseSplineResidual(
            result.controlPoints,
            index / 128,
            field,
            settings.minimumClearance
          )
        ).toBe(0);
      }
      expect(await readFloat32(fixture.clearance)).toEqual(Array.from(CORRIDOR_CLEARANCE));
      expect(await readFloat32(fixture.controls)).toEqual(Array.from(CORRIDOR_CONTROLS));

      fixture.controls.write(Float32Array.of(0.5, 2.5, 1.5, 2.5, 2.5, 2.5, 3.5, 2.5));
      expect((await fixture.run()).status).toEqual({
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0,
        unresolvedCount: 0,
        complete: 1,
        approximation: 1
      });
      fixture.controls.write(CORRIDOR_CONTROLS);
      const rearmed = await fixture.run();
      expect(rearmed.controlPoints).toEqual(result.controlPoints);
      expect(rearmed.status).toEqual(result.status);
    }
  );
});

it('matches the finite-difference gradient across multiple clamped knot spans', async () => {
  const controls = Float32Array.of(
    1.25,
    2.625,
    2.375,
    1.25,
    3.3,
    2.95,
    5.05,
    1.35,
    6.45,
    3.2,
    8.1,
    2.8
  );
  const values = Float32Array.from({length: 70}, (_, index) => {
    const column = index % 10;
    const row = Math.floor(index / 10);
    return 0.4 + 0.12 * column + 0.2 * row + 0.015 * column * row;
  });
  const field = getCorridorField(values);
  const settings = {
    minimumClearance: 4,
    smoothnessWeight: Math.fround(0.08),
    stepSize: 0.125,
    tolerance: 0
  };
  const samplesPerSpan = 6;
  await withSplineFixture(
    {controls, settings, samplesPerSpan, maximumIterations: 1, values},
    async fixture => {
      const result = await fixture.run();
      expectDenseFit(result, fitDenseSpline(controls, field, settings, samplesPerSpan, 1));
      const interiors = Array.from(controls.slice(2, -2));
      const inferredGradient = result.controlPoints
        .slice(2, -2)
        .map((coordinate, index) => (interiors[index] - coordinate) / settings.stepSize);
      const checked = await new FiniteDifferenceGradientCheck({
        parameters: interiors,
        objective: candidate =>
          getDenseSplineObjective(
            [...controls.slice(0, 2), ...candidate, ...controls.slice(-2)],
            field,
            settings,
            samplesPerSpan
          ),
        gradient: () => inferredGradient,
        minimumStepSize: 1e-6,
        maximumStepSize: 1e-3,
        stepSizeCount: 5,
        absoluteTolerance: 2e-5,
        relativeTolerance: 2e-4
      }).run();
      expect(checked.status.passed).toBe(true);
      expect(result.status.unresolvedCount).toBe(18);
      expect(result.status.complete).toBe(0);
    }
  );
});

it('leaves a sub-ulp clearance deficit unresolved and accepts an exactly clear tile', async () => {
  const grid = makeUnitPointGrid(2, 2);
  const controls = Float32Array.of(0.125, 0, 0.125, 0.25, 0.125, 0.75, 0.125, 1);
  const below = 1 - 2 ** -24;
  const values = Float32Array.of(1, below, 1, below);
  expect(
    getDenseSplineResidual(
      controls,
      0.5,
      {
        width: 2,
        height: 2,
        firstCenter: [0, 0],
        step: [1, 1],
        values
      },
      1
    )
  ).toBe(2 ** -27);

  await withSplineFixture(
    {
      grid,
      localOrigin: [0, 0],
      controls,
      values,
      settings: ASSESSMENT_SETTINGS,
      samplesPerSpan: 1,
      maximumIterations: 0
    },
    async fixture => {
      const result = await fixture.run();
      expect(result.validity).toEqual([1, 1]);
      expect(result.status.unresolvedCount).toBe(1);
      expect(result.status.complete).toBe(0);

      fixture.clearance.write(Float32Array.of(1, 1, 1, 1));
      const exactlyClear = await fixture.run();
      expect(exactlyClear.residuals).toEqual([0, 0]);
      expect(exactlyClear.status.unresolvedCount).toBe(0);
      expect(exactlyClear.status.complete).toBe(1);
    }
  );
});

it.each([
  false,
  true
])('admits endpoint centers with a 1/41 cell step (reversed: %s)', async reversed => {
  const first = Number(reversed);
  const last = Number(!reversed);
  const grid: GPURasterMetadata = {
    ...makeUnitPointGrid(42, 2),
    affine: [(last - first) / 41, 0, first, 0, 1, 0]
  };
  const controls = Float32Array.of(last, 0, last, 0.25, last, 0.75, last, 1);
  await withSplineFixture(
    {
      grid,
      localOrigin: [0, 0],
      controls,
      values: new Float32Array(84).fill(2),
      settings: ASSESSMENT_SETTINGS,
      samplesPerSpan: 1,
      maximumIterations: 0
    },
    async fixture => {
      const result = await fixture.run();
      expect(result.controlPoints).toEqual(Array.from(controls));
      expect(result.positions).toEqual([last, 0, last, 1]);
      expect(result.validity).toEqual([1, 1]);
      expect(result.status.unresolvedCount).toBe(0);
      expect(result.status.complete).toBe(1);
    }
  );
});

it('checks a cubic bow outside the rectangle between its clear endpoints', async () => {
  const grid = makeUnitPointGrid(4, 4);
  const controls = Float32Array.of(0, 1, 1, 3, 2, 3, 3, 1);
  const values = Float32Array.from({length: 16}, (_, index) => (index < 8 ? 2 : 0));
  expect(evaluateDenseSpline(controls, 0.5).position).toEqual([1.5, 2.5]);
  expect(
    getDenseSplineResidual(
      controls,
      0.5,
      {
        width: 4,
        height: 4,
        firstCenter: [0, 0],
        step: [1, 1],
        values
      },
      1
    )
  ).toBe(1);

  await withSplineFixture(
    {
      grid,
      localOrigin: [0, 0],
      controls,
      values,
      settings: ASSESSMENT_SETTINGS,
      samplesPerSpan: 1,
      maximumIterations: 0
    },
    async fixture => {
      const result = await fixture.run();
      expect(result.positions).toEqual([0, 1, 3, 1]);
      expect(result.validity).toEqual([1, 1]);
      expect(result.residuals).toEqual([0, 0]);
      expect(result.status.unresolvedCount).toBe(1);
      expect(result.status.complete).toBe(0);
    }
  );
});

it('flags an obstacle between clear samples and rewrites failure evidence on replay', async () => {
  const controls = Float32Array.of(1.75, 3.5, 3.0833333, 3.5, 4.4166667, 3.5, 5.75, 3.5);
  const settings = {minimumClearance: 1, smoothnessWeight: 0, stepSize: 0.25, tolerance: 0};
  const values = new Float32Array(70).fill(2);
  values[32] = 0;
  const field = getCorridorField(values);
  expect(getDenseSplineResidual(controls, 0.1875, field, settings.minimumClearance)).toBeCloseTo(
    1,
    6
  );
  await withSplineFixture(
    {
      controls,
      settings,
      samplesPerSpan: 2,
      maximumIterations: 0,
      values,
      withValidityAndCertificate: true
    },
    async fixture => {
      const unresolved = await fixture.run();
      expectDenseFit(unresolved, fitDenseSpline(controls, field, settings, 2, 0));
      expect(unresolved.residuals).toEqual([0, 0, 0]);
      expect(unresolved.status).toEqual({
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 1,
        unresolvedCount: 1,
        complete: 0,
        approximation: 1
      });
      const mask = new Uint32Array(70).fill(1);
      mask[34] = 0;
      fixture.validity!.write(mask);
      const missing = await fixture.run();
      expect(missing.validity).toEqual([1, 0, 1]);
      expect(missing.residuals).toEqual([0, NaN, 0]);
      expect(missing.status.unresolvedCount).toBe(2);
      expect(missing.status.complete).toBe(0);

      fixture.validity!.write(new Uint32Array(70).fill(1));
      fixture.clearance.write(new Float32Array(70).fill(2));
      const clear = await fixture.run();
      expect(clear.validity).toEqual([1, 1, 1]);
      expect(clear.status.unresolvedCount).toBe(0);
      expect(clear.status.complete).toBe(1);

      fixture.parameters.write(
        getGPUSplineTrajectoryFitParameterValues(
          {...settings, localOrigin: CORRIDOR_ORIGIN, minimumClearance: 3},
          CORRIDOR_GRID
        )
      );
      const tighter = await fixture.run();
      expectNear(tighter.residuals, [1, 1, 1], 1e-6);
      expect(tighter.status.unresolvedCount).toBe(2);

      fixture.complete!.write(Uint32Array.of(0));
      const incomplete = await fixture.run();
      expect(incomplete.controlPoints.every(Number.isNaN)).toBe(true);
      expect(incomplete.positions.every(Number.isNaN)).toBe(true);
      expect(incomplete.derivatives.every(Number.isNaN)).toBe(true);
      expect(incomplete.secondDerivatives.every(Number.isNaN)).toBe(true);
      expect(incomplete.residuals.every(Number.isNaN)).toBe(true);
      expect(incomplete.validity).toEqual([0, 0, 0]);
      expect(incomplete.status).toEqual({
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        unresolvedCount: 2,
        complete: 0,
        approximation: 1
      });

      fixture.complete!.write(Uint32Array.of(1));
      fixture.controls.write(Float32Array.of(1.75, 3.5, 3.25, 10, 4.25, -2, 5.75, 3.5));
      expect((await fixture.run()).controlPoints).toEqual([
        1.75, 3.5, 3.25, 6.5, 4.25, 0.5, 5.75, 3.5
      ]);

      fixture.controls.write(Float32Array.of(-1, 3.5, 3.25, 3.5, 4.25, 3.5, 5.75, 3.5));
      const invalidEndpoint = await fixture.run();
      expect(invalidEndpoint.controlPoints.every(Number.isNaN)).toBe(true);
      expect(invalidEndpoint.status).toEqual(incomplete.status);
    }
  );
});
