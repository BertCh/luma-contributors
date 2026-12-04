// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUParticleFootprint,
  type GPUParticleFootprintOutput,
  type GPUParticleFootprintRelease
} from '../../../src/raster-analysis/particle-footprint/gpu-particle-footprint';
import {
  getGPUParticleFootprintCompositionParameterValues,
  GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH
} from '../../../src/raster-analysis/particle-footprint/particle-footprint-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  affineCompositionReference,
  affineCompositionScene,
  boundaryCompositionScene,
  getColumnChordDwell,
  mixedTermCompositionScene,
  NONLINEAR_COMPOSED_COLUMNS,
  NONLINEAR_COMPOSED_JACOBIAN,
  NONLINEAR_PEAK_ERROR,
  nonlinearCompositionScene,
  reconvergingCompositionScene
} from './particle-footprint-composition-reference';
import {
  computeFootprintReference,
  type FootprintScene,
  footprintSettings,
  IDENTITY_AFFINE,
  missingChordSupportScene,
  roundedFaceLandingScene,
  uniformSlice
} from './particle-footprint-reference';

const FOOTPRINT_FIELDS = ['dwellTime', 'visitDensity', 'sensitivity', 'firstArrivalTime'] as const;
const STATUS_FIELDS = [
  'particleCount',
  'escapedCount',
  'invalidCount',
  'stepCount',
  'unresolvedCount',
  'complete',
  'approximation'
] as const;
const ROUTES = ['direct', 'composed'] as const;
type Route = (typeof ROUTES)[number];
type FootprintResult = Record<(typeof FOOTPRINT_FIELDS)[number], number[]> & {
  status: Record<(typeof STATUS_FIELDS)[number], number>;
};
type Comparison = {
  direct: FootprintResult;
  composed: FootprintResult;
  diagnostics: {
    positions: number[];
    jacobian: number[];
    errorEstimate: number[];
    validity: number[];
    uncertainCount: number;
  };
};

async function withComposition(
  scene: FootprintScene,
  check: (
    run: (maximumError: number, releaseRows?: Uint32Array) => Promise<Comparison>
  ) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputBuffers = new Map<string, Buffer>();
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH
  });
  let compiled: CompiledGPUCommandGraph<unknown> | undefined;
  const addBand = (
    name: string,
    source: FootprintScene['velocitySlices'][number]['horizontal']
  ): GPURasterBufferBand<'float32'> => {
    const {values, validity, ...calibration} = source;
    const buffer = createInputBuffer(device, values);
    const validityBuffer = validity && createInputBuffer(device, validity);
    buffers.push(buffer);
    if (validityBuffer) buffers.push(validityBuffer);
    return {
      id: name,
      format: 'float32',
      storage: {kind: 'buffer', values: importGraphBuffer(graph, name, buffer, 'float32')},
      validity:
        validityBuffer && importGraphBuffer(graph, `${name}-validity`, validityBuffer, 'uint32'),
      ...calibration
    };
  };
  const makeOutput = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const components = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const buffer = createOutputBuffer(device, length * components);
    buffers.push(buffer);
    outputBuffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  const readResult = async (route: Route): Promise<FootprintResult> => {
    const readField = (field: (typeof FOOTPRINT_FIELDS)[number]) =>
      readFloat32(outputBuffers.get(`${route}-${field}`)!);
    const [dwellTime, visitDensity, sensitivity, firstArrivalTime, status] = await Promise.all([
      readField('dwellTime'),
      readField('visitDensity'),
      readField('sensitivity'),
      readField('firstArrivalTime'),
      Promise.all(
        STATUS_FIELDS.map(
          async name =>
            [name, (await readUint32(outputBuffers.get(`${route}-${name}`)!))[0]] as const
        )
      )
    ]);
    return {
      dwellTime,
      visitDensity,
      sensitivity,
      firstArrivalTime,
      status: Object.fromEntries(status) as FootprintResult['status']
    };
  };
  try {
    const {width, height, release} = scene;
    const cellCount = width * height;
    const particleCount =
      release.kind === 'cells' ? release.receptorCells.length : release.particleCount;
    const releaseBuffer = createInputBuffer(
      device,
      release.kind === 'cells' ? release.receptorCells : release.mask
    );
    buffers.push(releaseBuffer);
    const releaseView = importGraphBuffer(graph, 'receptors', releaseBuffer, 'uint32');
    const gpuRelease: GPUParticleFootprintRelease =
      release.kind === 'cells'
        ? {kind: 'cells', receptorCells: releaseView}
        : {kind: 'mask', mask: releaseView, particleCount};
    const velocitySlices = scene.velocitySlices.map((slice, index) => ({
      horizontal: addBand(`horizontal-${index}`, slice.horizontal),
      vertical: addBand(`vertical-${index}`, slice.vertical)
    }));
    const parameterView = parameters.importToGraph(graph);
    for (const route of ROUTES) {
      const output: GPUParticleFootprintOutput = {
        dwellTime: makeOutput(`${route}-dwellTime`, 'float32', cellCount),
        visitDensity: makeOutput(`${route}-visitDensity`, 'float32', cellCount),
        sensitivity: makeOutput(`${route}-sensitivity`, 'float32', cellCount),
        firstArrivalTime: makeOutput(`${route}-firstArrivalTime`, 'float32', cellCount),
        status: {
          particleCount: makeOutput(`${route}-particleCount`, 'uint32', 1),
          escapedCount: makeOutput(`${route}-escapedCount`, 'uint32', 1),
          invalidCount: makeOutput(`${route}-invalidCount`, 'uint32', 1),
          stepCount: makeOutput(`${route}-stepCount`, 'uint32', 1),
          unresolvedCount: makeOutput(`${route}-unresolvedCount`, 'uint32', 1),
          complete: makeOutput(`${route}-complete`, 'uint32', 1),
          approximation: makeOutput(`${route}-approximation`, 'uint32', 1)
        }
      };
      if (route === 'composed') {
        output.composition = {
          positions: makeOutput('positions', 'float32x2', particleCount),
          jacobian: makeOutput('jacobian', 'float32x4', particleCount),
          errorEstimate: makeOutput('errorEstimate', 'float32', particleCount),
          validity: makeOutput('validity', 'uint32', particleCount),
          status: {uncertainCount: makeOutput('uncertainCount', 'uint32', 1)}
        };
      }
      graph.add(
        new GPUParticleFootprint({
          id: route,
          grid: {
            width,
            height,
            affine: scene.affine ?? IDENTITY_AFFINE,
            pixelInterpretation: 'area'
          },
          temporalContext: {
            unit: 'second',
            epoch: 0n,
            encoding: 'float32-relative',
            axis: {kind: 'regular', step: scene.sliceSpacing ?? 1}
          },
          release: gpuRelease,
          velocitySlices,
          parameters: parameterView,
          maximumSteps: scene.maximumSteps,
          output
        })
      );
    }
    const compiledFootprints = graph.compile();
    compiled = compiledFootprints;
    await check(async (maximumError, releaseRows) => {
      parameters.write(
        getGPUParticleFootprintCompositionParameterValues({
          ...footprintSettings(scene),
          maximumError
        })
      );
      if (releaseRows) releaseBuffer.write(releaseRows);
      submitGraph(device, compiledFootprints, undefined);
      const [direct, composed, positions, jacobian, errorEstimate, validity, uncertainCount] =
        await Promise.all([
          readResult('direct'),
          readResult('composed'),
          readFloat32(outputBuffers.get('positions')!),
          readFloat32(outputBuffers.get('jacobian')!),
          readFloat32(outputBuffers.get('errorEstimate')!),
          readUint32(outputBuffers.get('validity')!),
          readUint32(outputBuffers.get('uncertainCount')!)
        ]);
      return {
        direct,
        composed,
        diagnostics: {
          positions,
          jacobian,
          errorEstimate,
          validity,
          uncertainCount: uncertainCount[0]
        }
      };
    });
  } finally {
    compiled?.destroy();
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectValues(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(Number.isNaN(actual[index]), `row ${index}`).toBe(true);
    } else {
      expect(Math.abs(actual[index] - expected[index]), `row ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

function expectRaster(
  actual: FootprintResult,
  expected: {
    [Field in (typeof FOOTPRINT_FIELDS)[number]]: ArrayLike<number>;
  } & Pick<FootprintResult, 'status'>,
  timeStep: number
) {
  for (const field of FOOTPRINT_FIELDS) {
    const tolerance = field === 'visitDensity' ? 0 : (4 * timeStep) / 65536;
    expectValues(actual[field], expected[field], tolerance);
  }
  expect(actual.status).toEqual(expected.status);
}

it.each([
  'translation',
  'shear',
  'rotation',
  'ordered-shears'
] as const)('composes supported interior %s chords and their discrete Jacobian', async flow => {
  const scene = affineCompositionScene(flow);
  const analytic = affineCompositionReference(flow);
  await withComposition(scene, async run => {
    const maximumError = flow === 'translation' ? 0 : 0.001;
    const {direct, composed, diagnostics} = await run(maximumError);
    expect(diagnostics.validity).toEqual([1]);
    expect(diagnostics.uncertainCount).toBe(0);
    expect(diagnostics.errorEstimate[0]).toBeGreaterThanOrEqual(0);
    expect(diagnostics.errorEstimate[0]).toBeLessThanOrEqual(maximumError);
    expectValues(diagnostics.positions, analytic.position, 2e-5);
    expectValues(diagnostics.jacobian, analytic.jacobian, 2e-5);
    expectRaster(direct, computeFootprintReference(scene), scene.timeStep);
    expectRaster(composed, direct, scene.timeStep);
  });
});

it('includes the off-center bilinear mixed term in both Jacobian columns', async () => {
  await withComposition(mixedTermCompositionScene(), async run => {
    const {direct, composed, diagnostics} = await run(0);
    expect(composed).toEqual(direct);
    expect(diagnostics.validity).toEqual([1]);
    expect(diagnostics.errorEstimate).toEqual([0]);
    // Horizontal displacement is (1/2)uv at (u,v)=(1/4,1/2). Its column and row
    // derivatives are 1/4 and 1/8, respectively, before adding the identity.
    expect(diagnostics.positions).toEqual([2.8125, 3]);
    expect(diagnostics.jacobian).toEqual([1.25, 0, 0.125, 1]);
  });
});

it('uses the composed nonlinear chords only within budget and clears scratch diagnostics on replay', async () => {
  const scene = nonlinearCompositionScene();
  await withComposition(scene, async run => {
    const withinBudget = await run(0.125);
    expect(withinBudget.composed.status).toEqual(withinBudget.direct.status);
    expect(withinBudget.diagnostics.validity).toEqual([1]);
    expect(withinBudget.diagnostics.uncertainCount).toBe(0);
    expectValues(withinBudget.diagnostics.positions, [1.875, 0.5], 1e-6);
    expectValues(withinBudget.diagnostics.jacobian, NONLINEAR_COMPOSED_JACOBIAN, 1e-6);
    expect(withinBudget.diagnostics.errorEstimate[0]).toBeGreaterThanOrEqual(NONLINEAR_PEAK_ERROR);
    expect(withinBudget.diagnostics.errorEstimate[0]).toBeLessThan(NONLINEAR_PEAK_ERROR + 1e-6);
    expectValues(
      withinBudget.composed.dwellTime,
      getColumnChordDwell(NONLINEAR_COMPOSED_COLUMNS, scene.width),
      1 / 65536
    );
    expect(withinBudget.direct.dwellTime[1]).toBe(0.125);
    expect(withinBudget.composed.dwellTime[1]).toBe(0.25);

    const beyondBudget = await run(0.03125);
    expect(beyondBudget.composed).toEqual(beyondBudget.direct);
    expect(beyondBudget.diagnostics.validity).toEqual([0]);
    expect(beyondBudget.diagnostics.uncertainCount).toBe(1);
    expect(beyondBudget.diagnostics.positions).toEqual([NaN, NaN]);
    expect(beyondBudget.diagnostics.jacobian).toEqual([NaN, NaN, NaN, NaN]);
    expect(beyondBudget.diagnostics.errorEstimate[0]).toBeGreaterThanOrEqual(NONLINEAR_PEAK_ERROR);
    expect(await run(0.125)).toEqual(withinBudget);
  });
});

it('retains the peak discrepancy after the trajectories meet again', async () => {
  await withComposition(reconvergingCompositionScene(), async run => {
    const {diagnostics} = await run(0.125);
    expect(diagnostics.validity).toEqual([1]);
    expectValues(diagnostics.positions, [2.5, 0.5], 1e-6);
    expectValues(diagnostics.jacobian, [0, 0, 0, 1], 1e-6);
    expectValues(diagnostics.errorEstimate, [NONLINEAR_PEAK_ERROR], 1e-6);
    const fallback = await run(0.03125);
    expect(fallback.composed).toEqual(fallback.direct);
    expect(fallback.diagnostics.uncertainCount).toBe(1);
  });
});

it('mixes an accepted query with a direct replay that clips an outer-boundary chord', async () => {
  await withComposition(boundaryCompositionScene(), async run => {
    const {direct, composed, diagnostics} = await run(0.125);
    expect(direct.status).toMatchObject({complete: 1, escapedCount: 1, stepCount: 3});
    expect(direct.dwellTime).toEqual([0.5, 0.75, 1, 0.75, 0.5, 0.5, 0.5, 0.25]);
    expect(direct.firstArrivalTime).toEqual([1.25, 0.75, 0.25, 0, 1.25, 0.75, 0.25, 0]);
    expect(composed).toEqual(direct);
    expect(diagnostics).toEqual({
      positions: [NaN, NaN, 1.5, 0.5],
      jacobian: [NaN, NaN, NaN, NaN, 1, 0, 0, 1],
      errorEstimate: [0, 0],
      validity: [0, 1],
      uncertainCount: 1
    });
  });
});

it('defers a no-data crossing to the direct route and propagates its incomplete status', async () => {
  await withComposition(missingChordSupportScene(), async run => {
    const {direct, composed, diagnostics} = await run(1);
    expect(direct.status).toMatchObject({complete: 0, invalidCount: 1});
    expect(composed).toEqual(direct);
    expect(diagnostics.validity).toEqual([0]);
    expect(diagnostics.uncertainCount).toBe(0);
  });
});

it('excludes a traversal-limited direct fallback from uncertainCount', async () => {
  await withComposition(
    {
      ...boundaryCompositionScene(),
      width: 400,
      maximumSteps: 1,
      release: {kind: 'cells', receptorCells: Uint32Array.of(350)},
      velocitySlices: [uniformSlice(400, 1, 300)]
    },
    async run => {
      const {direct, composed, diagnostics} = await run(1);
      expect(direct.status).toMatchObject({complete: 0, unresolvedCount: 1, invalidCount: 0});
      expect(composed).toEqual(direct);
      expect(diagnostics.validity).toEqual([0]);
      expect(diagnostics.uncertainCount).toBe(0);
    }
  );
});

it.each([
  {steps: 1, movement: 0, maximumError: 0},
  {steps: 2, movement: 2 ** -26, maximumError: 0.125}
])('closes a query whose terminal encoding fails at $steps steps', async ({
  steps,
  movement,
  maximumError
}) => {
  await withComposition(roundedFaceLandingScene(steps, movement), async run => {
    const {direct, composed, diagnostics} = await run(maximumError);
    expect(direct.visitDensity).toEqual([steps + 1]);
    expect(direct.dwellTime).toEqual([steps]);
    expect(direct.status).toMatchObject({complete: 1, escapedCount: 0});
    expect(composed).toEqual(direct);
    expect(diagnostics).toMatchObject({
      validity: [0],
      positions: [NaN, NaN],
      jacobian: [NaN, NaN, NaN, NaN],
      uncertainCount: 1
    });
    expect(diagnostics.errorEstimate[0]).toBeGreaterThan(0);
    if (maximumError > 0) expect(diagnostics.errorEstimate[0]).toBeLessThan(maximumError);
  });
});

it('publishes identity at zero steps in cyclic release order and resets for an empty mask', async () => {
  const scene = affineCompositionScene('translation');
  const mask = new Uint32Array(scene.width * scene.height);
  mask[3] = 2;
  mask[34] = 4;
  await withComposition(
    {
      ...scene,
      maximumSteps: 0,
      release: {kind: 'mask', mask, particleCount: 3}
    },
    async run => {
      const {direct, composed, diagnostics} = await run(0);
      expect(composed).toEqual(direct);
      expect(diagnostics.positions).toEqual([3.5, 0.5, 4.5, 3.5, 3.5, 0.5]);
      expect(diagnostics.jacobian).toEqual([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
      expect(diagnostics.errorEstimate).toEqual([0, 0, 0]);
      expect(diagnostics.validity).toEqual([1, 1, 1]);
      const empty = await run(0, new Uint32Array(mask.length));
      expect(empty.composed.status).toMatchObject({complete: 0, particleCount: 0});
      expect(empty.diagnostics).toEqual({
        positions: Array(6).fill(NaN),
        jacobian: Array(12).fill(NaN),
        errorEstimate: [NaN, NaN, NaN],
        validity: [0, 0, 0],
        uncertainCount: 0
      });
    }
  );
});
