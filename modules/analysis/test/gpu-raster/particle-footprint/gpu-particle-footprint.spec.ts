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
  getGPUParticleFootprintParameterValues,
  GPUParticleFootprint,
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH,
  type GPUParticleFootprintRelease
} from '../../../src/raster-analysis/particle-footprint/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeFootprintReference,
  crossingScene,
  faceAlignedChordScene,
  footprintSettings,
  interiorBoundaryScene,
  minimumStepScene,
  missingChordSupportScene,
  overflowScene,
  translatedSlowScene,
  escapeScene,
  type FootprintScene,
  IDENTITY_AFFINE,
  rotationScene,
  roundedFaceLandingScene,
  shearedScene,
  timeSlicedScene,
  uniformScene,
  uniformSlice
} from './particle-footprint-reference';

type GPUResult = {
  dwellTime: number[];
  visitDensity: number[];
  sensitivity: number[];
  firstArrivalTime?: number[];
  status: Record<string, number>;
};

async function withFootprint(
  scene: FootprintScene,
  hasFirstArrival: boolean,
  check: (
    run: (parameters?: Float32Array, mask?: Uint32Array) => Promise<GPUResult>
  ) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const parameters = new GPUParameterBuffer(device, {
    id: 'footprint-parameters',
    format: 'float32',
    length: GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
  });
  let compiled: CompiledGPUCommandGraph<unknown> | undefined;
  const addBand = (
    id: string,
    source: FootprintScene['velocitySlices'][number]['horizontal']
  ): GPURasterBufferBand<'float32'> => {
    const {values, validity, ...calibration} = source;
    const valuesBuffer = createInputBuffer(device, values);
    buffers.push(valuesBuffer);
    const validityBuffer = validity && createInputBuffer(device, validity);
    if (validityBuffer) buffers.push(validityBuffer);
    return {
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: importGraphBuffer(graph, id, valuesBuffer, 'float32')},
      validity:
        validityBuffer && importGraphBuffer(graph, `${id}-validity`, validityBuffer, 'uint32'),
      ...calibration
    };
  };
  const makeOutput = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const {width, height, release} = scene;
    const cellCount = width * height;
    const releaseBuffer = createInputBuffer(
      device,
      release.kind === 'cells' ? release.receptorCells : release.mask
    );
    buffers.push(releaseBuffer);
    const releaseView = importGraphBuffer(graph, 'receptors', releaseBuffer, 'uint32');
    const gpuRelease: GPUParticleFootprintRelease =
      release.kind === 'cells'
        ? {kind: 'cells', receptorCells: releaseView}
        : {kind: 'mask', mask: releaseView, particleCount: release.particleCount};
    const velocitySlices = scene.velocitySlices.map((slice, index) => ({
      horizontal: addBand(`horizontal-${index}`, slice.horizontal),
      vertical: addBand(`vertical-${index}`, slice.vertical)
    }));
    const dwellTime = makeOutput('dwell', 'float32', cellCount);
    const visitDensity = makeOutput('visits', 'float32', cellCount);
    const sensitivity = makeOutput('sensitivity', 'float32', cellCount);
    const firstArrivalTime = hasFirstArrival
      ? makeOutput('arrival', 'float32', cellCount)
      : undefined;
    const status = {
      particleCount: makeOutput('particles', 'uint32', 1),
      escapedCount: makeOutput('escaped', 'uint32', 1),
      invalidCount: makeOutput('invalid', 'uint32', 1),
      stepCount: makeOutput('steps', 'uint32', 1),
      unresolvedCount: makeOutput('unresolved', 'uint32', 1),
      complete: makeOutput('complete', 'uint32', 1),
      approximation: makeOutput('approximation', 'uint32', 1)
    };
    graph.add(
      new GPUParticleFootprint({
        grid: {width, height, pixelInterpretation: 'area', affine: scene.affine ?? IDENTITY_AFFINE},
        temporalContext: {
          unit: 'second',
          epoch: 0n,
          encoding: 'float32-relative',
          axis: {kind: 'regular', step: scene.sliceSpacing ?? 1}
        },
        velocitySlices,
        release: gpuRelease,
        maximumSteps: scene.maximumSteps,
        parameters: parameters.importToGraph(graph),
        output: {
          dwellTime: dwellTime.view,
          visitDensity: visitDensity.view,
          sensitivity: sensitivity.view,
          firstArrivalTime: firstArrivalTime?.view,
          status: {
            particleCount: status.particleCount.view,
            escapedCount: status.escapedCount.view,
            invalidCount: status.invalidCount.view,
            stepCount: status.stepCount.view,
            unresolvedCount: status.unresolvedCount.view,
            complete: status.complete.view,
            approximation: status.approximation.view
          }
        }
      })
    );
    const compiledFootprint = graph.compile();
    compiled = compiledFootprint;
    await check(
      async (words = getGPUParticleFootprintParameterValues(footprintSettings(scene)), mask) => {
        parameters.write(words);
        if (mask) releaseBuffer.write(mask);
        submitGraph(device, compiledFootprint, undefined);
        const [dwellValues, visitValues, sensitivityValues, arrivalValues, statusEntries] =
          await Promise.all([
            readFloat32(dwellTime.buffer),
            readFloat32(visitDensity.buffer),
            readFloat32(sensitivity.buffer),
            firstArrivalTime && readFloat32(firstArrivalTime.buffer),
            Promise.all(
              Object.entries(status).map(
                async ([name, port]) => [name, (await readUint32(port.buffer))[0]] as const
              )
            )
          ]);
        return {
          dwellTime: dwellValues,
          visitDensity: visitValues,
          sensitivity: sensitivityValues,
          firstArrivalTime: arrivalValues,
          status: Object.fromEntries(statusEntries)
        };
      }
    );
  } finally {
    compiled?.destroy();
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectFootprint(result: GPUResult, scene: FootprintScene, hasFirstArrival: boolean): void {
  const expected = computeFootprintReference(scene);
  for (const field of ['dwellTime', 'visitDensity', 'sensitivity', 'firstArrivalTime'] as const) {
    if (field === 'firstArrivalTime' && !hasFirstArrival) {
      expect(result[field]).toBeUndefined();
      continue;
    }
    const actual = result[field]!;
    expect(actual.length).toBe(expected[field].length);
    for (const [cell, value] of expected[field].entries()) {
      if (Number.isNaN(value)) {
        expect(Number.isNaN(actual[cell]), `${field} at cell ${cell}`).toBe(true);
      } else {
        // The binary64 and GPU chords may round a crossing to neighboring time quanta.
        const tolerance = field === 'visitDensity' ? 1e-6 : 1e-6 + (2 * scene.timeStep) / 65536;
        expect(Number.isFinite(actual[cell]), `${field} at cell ${cell}`).toBe(true);
        expect(Math.abs(actual[cell] - value), `${field} at cell ${cell}`).toBeLessThan(tolerance);
      }
    }
  }
  expect(result.status).toEqual(expected.status);
}

it('returns the backward uniform-flow line and replays contended accumulation deterministically', async () => {
  const scene = uniformScene();
  scene.release = {
    kind: 'cells',
    receptorCells: Uint32Array.from({length: 1024}, (_, index) => (index % 3 ? 4 : 5))
  };
  await withFootprint(scene, true, async run => {
    const first = await run();
    expectFootprint(first, scene, true);
    expect(await run()).toEqual(first);
    expect(await run()).toEqual(first);
  });
});

it('matches the backward rotation arc and signed affine oracle', async () => {
  const rotation = rotationScene();
  await withFootprint(rotation, true, async run => expectFootprint(await run(), rotation, true));
  const sheared = shearedScene();
  await withFootprint(sheared, false, async run => expectFootprint(await run(), sheared, false));
});

it('walks three chronological velocity fields backward and rewrites the result when release time changes', async () => {
  const scene = timeSlicedScene();
  await withFootprint(scene, true, async run => {
    const first = await run();
    expectFootprint(first, scene, true);
    const earlier = {...scene, releaseTime: 1};
    expectFootprint(
      await run(getGPUParticleFootprintParameterValues(footprintSettings(earlier))),
      earlier,
      true
    );
    expect(await run()).toEqual(first);
  });
});

it('counts midpoint and landing exits separately from invalid seed cells', async () => {
  const scene = escapeScene();
  await withFootprint(scene, true, async run => {
    expectFootprint(await run(), scene, true);
    const longer = {...scene, timeStep: 2};
    expectFootprint(
      await run(getGPUParticleFootprintParameterValues(footprintSettings(longer))),
      longer,
      true
    );
  });
});

it('compacts nonzero receptor flags and clears maps and counters on an empty mask or malformed parameters', async () => {
  const scene: FootprintScene = {
    width: 3,
    height: 2,
    maximumSteps: 0,
    timeStep: 0.25,
    velocitySlices: [uniformSlice(3, 2, 0)],
    release: {kind: 'mask', mask: Uint32Array.of(0, 9, 0, 0, 2, 0), particleCount: 3}
  };
  await withFootprint(scene, true, async run => {
    const first = await run();
    expectFootprint(first, scene, true);
    expect(first.visitDensity[1]).toBeCloseTo(2 / 3);
    expect(first.visitDensity[4]).toBeCloseTo(1 / 3);

    const blank = new Uint32Array(6);
    const noReleases = {...scene, release: {kind: 'mask' as const, mask: blank, particleCount: 3}};
    expectFootprint(await run(undefined, blank), noReleases, true);
    expectFootprint(
      await run(Float32Array.of(NaN, 0), Uint32Array.of(0, 9, 0, 0, 2, 0)),
      noReleases,
      true
    );
    expect(await run()).toEqual(first);
  });
});

it('includes releases on invalid velocity in normalization and honors calibration and validity', async () => {
  const velocity = uniformSlice(5, 1, 2);
  velocity.horizontal.scale = 0.5;
  velocity.horizontal.validity = Uint32Array.of(1, 0, 1, 1, 1);
  const scene: FootprintScene = {
    width: 5,
    height: 1,
    maximumSteps: 2,
    timeStep: 1,
    velocitySlices: [velocity],
    release: {kind: 'cells', receptorCells: Uint32Array.of(0, 4)}
  };
  await withFootprint(scene, true, async run => {
    const result = await run();
    expectFootprint(result, scene, true);
    expect(result.status).toMatchObject({particleCount: 2, invalidCount: 1, escapedCount: 0});
    expect(result.sensitivity[4]).toBe(0.25);
  });
});

it('preserves 1024 subcell steps in column 32768', async () => {
  const scene = translatedSlowScene();
  await withFootprint(scene, true, async run => {
    const result = await run();
    expect(result.visitDensity.slice(32766, 32770)).toEqual([0, 512, 513, 0]);
    expect(result.dwellTime.slice(32766, 32770)).toEqual([0, 512, 512, 0]);
    expect(result.firstArrivalTime?.slice(32766, 32770)).toEqual([NaN, 512, 0, NaN]);
    expect(result.visitDensity.reduce((sum, count) => sum + count, 0)).toBe(1025);
    expect(result.dwellTime.reduce((sum, ticks) => sum + ticks, 0)).toBe(1024);
    expect(result.status).toMatchObject({stepCount: 1024, particleCount: 1, complete: 1});
  });
});

it('samples an exact encoded interior time and distinguishes the adjacent float32 times', async () => {
  const scene = interiorBoundaryScene();
  const boundary = Math.fround(scene.releaseTime!);
  expect(boundary).toBe(36_000_008);
  expect(Math.fround(boundary / scene.sliceSpacing!)).toBe(3.000000238418579);
  await withFootprint(scene, true, async run => {
    for (const [releaseTime, count] of [
      [boundary - 4, 1],
      [scene.releaseTime!, 1],
      [boundary + 4, 0]
    ] as const) {
      const variant = {...scene, releaseTime};
      const result = await run(getGPUParticleFootprintParameterValues(footprintSettings(variant)));
      expectFootprint(result, variant, true);
      expect(result.visitDensity[0]).toBe(count);
      expect(result.status['invalidCount']).toBe(1 - count);
    }
  });
});

it('credits a transit cell with the greatest residence and its first actual entry', async () => {
  const scene = crossingScene();
  await withFootprint(scene, true, async run => {
    const result = await run();
    expect(result.dwellTime).toEqual([0.25, 0.5, 0.25]);
    expect(result.sensitivity).toEqual([0.25, 0.5, 0.25]);
    expect(result.firstArrivalTime).toEqual([0.75, 0.25, 0]);
    expect(result.visitDensity).toEqual([1, 0, 1]);
    expectFootprint(result, scene, true);
  });
});

it.each([
  ['missing support between RK2 samples', missingChordSupportScene()],
  ['256 positive-length intervals after a face-aligned start', faceAlignedChordScene()]
] as const)('matches the independent footprint for %s', async (_name, scene) => {
  await withFootprint(scene, true, async run => {
    expectFootprint(await run(), scene, true);
  });
});

it.each([
  ['a first landing inside the face', 1, 0, 2, 0],
  ['a second landing inside the face', 2, 2 ** -26, 3, 0],
  ['a second landing exactly on the outer face', 2, 2 ** -25, 2, 1]
] as const)('keeps full dwell and classifies %s', async (_name, steps, movement, visits, escapes) => {
  const scene = roundedFaceLandingScene(steps, movement);
  await withFootprint(scene, true, async run => {
    const result = await run();
    expect(result.dwellTime).toEqual([steps]);
    expect(result.visitDensity).toEqual([visits]);
    expect(result.status).toMatchObject({
      escapedCount: escapes,
      invalidCount: 0,
      stepCount: steps,
      complete: 1
    });
    expectFootprint(result, scene, true);
  });
});

it('uses normal half durations and reports oversized finite displacement as a domain exit', async () => {
  const minimum = minimumStepScene();
  await withFootprint(minimum, true, async run => {
    const result = await run();
    expectFootprint(result, minimum, true);
    expect(result.visitDensity).toEqual([0, 0, 2, 0]);
    expect(result.dwellTime[2]).toBe(2 ** -125);
  });
  const overflow = overflowScene();
  await withFootprint(overflow, true, async run => {
    const result = await run();
    expectFootprint(result, overflow, true);
    expect(result.status).toMatchObject({escapedCount: 1, invalidCount: 0, complete: 1});
  });
});

it('replays grid affine and slice spacing independently on one compiled graph', async () => {
  const scene = timeSlicedScene();
  await withFootprint(scene, true, async run => {
    const baseline = await run();
    for (const variant of [
      {...scene, affine: [2, 0, 1e12, 0, 1, 0] as const},
      {...scene, sliceSpacing: 4}
    ]) {
      const result = await run(getGPUParticleFootprintParameterValues(footprintSettings(variant)));
      expectFootprint(result, variant, true);
      expect(result.dwellTime).not.toEqual(baseline.dwellTime);
    }
    const singular = await run(Float32Array.of(1, 4, 2, 1, 0, 1, 0));
    expect(singular.status).toMatchObject({particleCount: 0, complete: 0});
    expect(singular.dwellTime.every(value => value === 0)).toBe(true);
    expect(singular.firstArrivalTime?.every(Number.isNaN)).toBe(true);
    expect(await run()).toEqual(baseline);
  });
});

it('propagates a fixed-point carry under contention and flags exhausted cell traversal', async () => {
  const stationary: FootprintScene = {
    width: 1,
    height: 1,
    maximumSteps: 65,
    timeStep: 1,
    velocitySlices: [uniformSlice(1, 1, 0)],
    release: {kind: 'cells', receptorCells: new Uint32Array(1025)}
  };
  await withFootprint(stationary, true, async run => {
    const result = await run();
    expect(result.dwellTime).toEqual([66_625]);
    expect(result.sensitivity).toEqual([65]);
    expect(await run()).toEqual(result);
  });
  const bounded: FootprintScene = {
    width: 400,
    height: 1,
    maximumSteps: 1,
    timeStep: 1,
    velocitySlices: [uniformSlice(400, 1, 300)],
    release: {kind: 'cells', receptorCells: Uint32Array.of(350)}
  };
  await withFootprint(bounded, true, async run => {
    const result = await run();
    expectFootprint(result, bounded, true);
    expect(result.status).toMatchObject({unresolvedCount: 1, complete: 0});
  });
});
