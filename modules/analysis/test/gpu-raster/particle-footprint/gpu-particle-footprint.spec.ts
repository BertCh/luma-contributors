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
  computeFootprintOriginReference,
  constantFlowOriginScene,
  MISSING_ORIGIN_REGION,
  rotatingOriginScene,
  type OriginRegionLabels
} from './particle-footprint-origin-reference';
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

type FootprintReadback = {
  dwellTime: number[];
  visitDensity: number[];
  sensitivity: number[];
  firstArrivalTime?: number[];
  status: Record<string, number>;
};

type GPUResult = FootprintReadback & {
  legacyWords?: FootprintReadback;
  composition?: {validity: number[]; uncertainCount: number};
  originAttribution?: {
    transitionCounts: number[];
    originRegionId?: number[];
    status: {unknownCount: number; outOfDomainCount: number; complete: number};
  };
};

async function withFootprint(
  scene: FootprintScene,
  hasFirstArrival: boolean,
  check: (
    run: (parameters?: Float32Array, mask?: Uint32Array, labels?: Uint32Array) => Promise<GPUResult>
  ) => Promise<void>,
  origins?: OriginRegionLabels & {countsOnly?: boolean},
  options: {composition?: boolean; readLegacyWords?: boolean} = {}
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const packParameters = () =>
    options.composition
      ? getGPUParticleFootprintCompositionParameterValues({
          ...footprintSettings(scene),
          maximumError: 0
        })
      : getGPUParticleFootprintParameterValues(footprintSettings(scene));
  const parameters = new GPUParameterBuffer(device, {
    id: 'footprint-parameters',
    format: 'float32',
    length: options.composition
      ? GPU_PARTICLE_FOOTPRINT_COMPOSITION_PARAMETER_LENGTH
      : GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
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
  const makeOutput = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const componentCount = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    const buffer = createOutputBuffer(device, length * componentCount);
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
    const regionLabelsBuffer = origins && createInputBuffer(device, origins.values);
    if (regionLabelsBuffer) buffers.push(regionLabelsBuffer);
    const labelValidityBuffer = origins?.validity && createInputBuffer(device, origins.validity);
    if (labelValidityBuffer) buffers.push(labelValidityBuffer);
    const particleCount =
      release.kind === 'cells' ? release.receptorCells.length : release.particleCount;
    const attributionOutputs = origins && {
      transitionCounts: makeOutput('transitions', 'uint32', origins.regionCount ** 2),
      originRegionId: origins.countsOnly
        ? undefined
        : makeOutput('origins', 'uint32', particleCount),
      unknownCount: makeOutput('unknown-origins', 'uint32', 1),
      outOfDomainCount: makeOutput('out-of-domain', 'uint32', 1),
      complete: makeOutput('attribution-complete', 'uint32', 1)
    };
    const compositionOutputs = options.composition && {
      positions: makeOutput('composition-positions', 'float32x2', particleCount),
      jacobian: makeOutput('composition-jacobian', 'float32x4', particleCount),
      errorEstimate: makeOutput('composition-error', 'float32', particleCount),
      validity: makeOutput('composition-validity', 'uint32', particleCount),
      uncertainCount: makeOutput('composition-fallbacks', 'uint32', 1)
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
        originAttribution:
          origins && regionLabelsBuffer
            ? {
                regionCount: origins.regionCount,
                regionLabels: {
                  id: 'labels',
                  format: 'uint32',
                  storage: {
                    kind: 'buffer',
                    values: importGraphBuffer(graph, 'labels', regionLabelsBuffer, 'uint32')
                  },
                  validity: labelValidityBuffer
                    ? importGraphBuffer(graph, 'label-validity', labelValidityBuffer, 'uint32')
                    : undefined,
                  noDataValue: origins.noDataValue
                }
              }
            : undefined,
        output: {
          dwellTime: dwellTime.view,
          visitDensity: visitDensity.view,
          sensitivity: sensitivity.view,
          firstArrivalTime: firstArrivalTime?.view,
          composition: compositionOutputs
            ? {
                positions: compositionOutputs.positions.view,
                jacobian: compositionOutputs.jacobian.view,
                errorEstimate: compositionOutputs.errorEstimate.view,
                validity: compositionOutputs.validity.view,
                status: {uncertainCount: compositionOutputs.uncertainCount.view}
              }
            : undefined,
          status: {
            particleCount: status.particleCount.view,
            escapedCount: status.escapedCount.view,
            invalidCount: status.invalidCount.view,
            stepCount: status.stepCount.view,
            unresolvedCount: status.unresolvedCount.view,
            complete: status.complete.view,
            approximation: status.approximation.view
          },
          originAttribution: attributionOutputs && {
            transitionCounts: attributionOutputs.transitionCounts.view,
            originRegionId: attributionOutputs.originRegionId?.view,
            status: {
              unknownCount: attributionOutputs.unknownCount.view,
              outOfDomainCount: attributionOutputs.outOfDomainCount.view,
              complete: attributionOutputs.complete.view
            }
          }
        }
      })
    );
    const compiledFootprint = graph.compile();
    compiled = compiledFootprint;
    await check(async (words = packParameters(), mask, labels) => {
      parameters.write(words);
      if (mask) releaseBuffer.write(mask);
      if (labels) regionLabelsBuffer?.write(labels);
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
      let originAttribution: GPUResult['originAttribution'];
      if (attributionOutputs) {
        const {transitionCounts, originRegionId, unknownCount, outOfDomainCount, complete} =
          attributionOutputs;
        const [transitions, originIds, unknownCounts, exitCounts, completeValues] =
          await Promise.all([
            readUint32(transitionCounts.buffer),
            originRegionId && readUint32(originRegionId.buffer),
            readUint32(unknownCount.buffer),
            readUint32(outOfDomainCount.buffer),
            readUint32(complete.buffer)
          ]);
        originAttribution = {
          transitionCounts: transitions,
          originRegionId: originIds,
          status: {
            unknownCount: unknownCounts[0],
            outOfDomainCount: exitCounts[0],
            complete: completeValues[0]
          }
        };
      }
      const footprintStatus = Object.fromEntries(statusEntries);
      let legacyWords: FootprintReadback | undefined;
      if (options.readLegacyWords) {
        const [dwellWords, visitWords, sensitivityWords, arrivalWords] = await Promise.all([
          readUint32(dwellTime.buffer),
          readUint32(visitDensity.buffer),
          readUint32(sensitivity.buffer),
          firstArrivalTime && readUint32(firstArrivalTime.buffer)
        ]);
        legacyWords = {
          dwellTime: dwellWords,
          visitDensity: visitWords,
          sensitivity: sensitivityWords,
          firstArrivalTime: arrivalWords,
          status: footprintStatus
        };
      }
      let composition: GPUResult['composition'];
      if (compositionOutputs) {
        const [validity, fallbacks] = await Promise.all([
          readUint32(compositionOutputs.validity.buffer),
          readUint32(compositionOutputs.uncertainCount.buffer)
        ]);
        composition = {validity, uncertainCount: fallbacks[0]};
      }
      return {
        dwellTime: dwellValues,
        visitDensity: visitValues,
        sensitivity: sensitivityValues,
        firstArrivalTime: arrivalValues,
        status: footprintStatus,
        ...(originAttribution && {originAttribution}),
        ...(legacyWords && {legacyWords}),
        ...(composition && {composition})
      };
    });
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

it.each([
  ['constant flow', constantFlowOriginScene],
  ['solid-body rotation', rotatingOriginScene]
] as const)('matches backward endpoint attribution for %s', async (_name, makeScene) => {
  const {scene, labels} = makeScene();
  const expected = computeFootprintOriginReference(scene, labels);
  const options = {readLegacyWords: true};
  let baseline: FootprintReadback | undefined;
  await withFootprint(
    scene,
    true,
    async run => {
      baseline = (await run()).legacyWords;
    },
    undefined,
    options
  );
  expect(baseline).toBeDefined();
  await withFootprint(
    scene,
    true,
    async run => {
      const result = await run();
      expect(result.originAttribution).toEqual(expected);
      expect(result.legacyWords).toEqual(baseline);
      expectFootprint(result, scene, true);
      const known = expected.transitionCounts.reduce((sum, count) => sum + count, 0);
      const {unknownCount, outOfDomainCount} = expected.status;
      expect(known + unknownCount + outOfDomainCount).toBe(result.status['particleCount']);
      expect(await run()).toEqual(result);
    },
    labels,
    options
  );
});

it('rewrites zero-step mask attribution after label, mask and parameter updates', async () => {
  const mask = Uint32Array.of(0, 9, 2);
  const scene: FootprintScene = {
    width: 3,
    height: 1,
    velocitySlices: [uniformSlice(3, 1, 0)],
    maximumSteps: 0,
    timeStep: 1,
    release: {kind: 'mask', mask, particleCount: 3}
  };
  const labels = {regionCount: 2, values: Uint32Array.of(1, 0, 1)};
  const emptyMask = new Uint32Array(3);
  const empty: FootprintScene = {
    ...scene,
    release: {kind: 'mask', mask: emptyMask, particleCount: 3}
  };
  await withFootprint(
    scene,
    false,
    async run => {
      const baseline = await run();
      expect(baseline.originAttribution).toEqual(computeFootprintOriginReference(scene, labels));
      expect(baseline.originAttribution?.transitionCounts).toEqual([2, 0, 0, 1]);
      const changed = {...labels, values: Uint32Array.of(1, MISSING_ORIGIN_REGION, 0)};
      const relabelled = await run(undefined, undefined, changed.values);
      expect(relabelled.originAttribution).toEqual(computeFootprintOriginReference(scene, changed));
      expect(relabelled.status).toEqual(baseline.status);
      const invalidParameters = await run(
        new Float32Array(GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH)
      );
      const zeroResult = computeFootprintOriginReference(empty, labels);
      expect(invalidParameters.originAttribution).toEqual(zeroResult);
      expect(await run(undefined, mask, labels.values)).toEqual(baseline);
      const noReceptors = await run(undefined, emptyMask, labels.values);
      expect(noReceptors.originAttribution).toEqual(zeroResult);
      expect(await run(undefined, mask)).toEqual(baseline);
    },
    labels
  );
});

it('samples the half-open endpoint cell at an interior, lower and upper raster face', async () => {
  const velocity = uniformSlice(3, 2, 0.5);
  velocity.horizontal.values.fill(-0.5, 3);
  const scene: FootprintScene = {
    width: 3,
    height: 2,
    velocitySlices: [velocity],
    maximumSteps: 1,
    timeStep: 1,
    release: {kind: 'cells', receptorCells: Uint32Array.of(1, 0, 4, 5)}
  };
  const labels = {regionCount: 3, values: Uint32Array.of(0, 1, 2, 0, 2, 1)};
  const expected = computeFootprintOriginReference(scene, labels);
  expect(expected).toEqual({
    transitionCounts: [1, 0, 0, 0, 1, 0, 0, 1, 0],
    originRegionId: [1, 0, 1, MISSING_ORIGIN_REGION],
    status: {unknownCount: 0, outOfDomainCount: 1, complete: 1}
  });
  await withFootprint(
    scene,
    true,
    async run => {
      const result = await run();
      expect(result.originAttribution).toEqual(expected);
      expectFootprint(result, scene, true);
    },
    labels
  );
});

it('attributes an accepted float32 endpoint rounded onto the inclusive lower face', async () => {
  const scene: FootprintScene = {
    width: 1,
    height: 1,
    velocitySlices: [uniformSlice(1, 1, 5)],
    maximumSteps: 1,
    timeStep: 0.1,
    release: {kind: 'cells', receptorCells: Uint32Array.of(0)}
  };
  const labels = {regionCount: 1, values: Uint32Array.of(0)};
  // Binary64 carries the small excess after multiplying the packed duration by 5. The float32
  // kernel rounds that displacement to -0.5, so a seed at 0.5 lands exactly on the lower face.
  expect(0.5 - Math.fround(scene.timeStep) * 5).toBeLessThan(0);
  expect(0.5 - Math.fround(Math.fround(scene.timeStep) * 5)).toBe(0);
  expect(computeFootprintOriginReference(scene, labels).status.outOfDomainCount).toBe(1);
  await withFootprint(
    scene,
    true,
    async run => {
      const result = await run();
      expect(result.originAttribution).toEqual({
        transitionCounts: [1],
        originRegionId: [0],
        status: {unknownCount: 0, outOfDomainCount: 0, complete: 1}
      });
      expect(result.status).toMatchObject({escapedCount: 0, invalidCount: 0, complete: 1});
    },
    labels
  );
});

it('attributes both a composed endpoint and a direct fallback in a mask release', async () => {
  const scene: FootprintScene = {
    width: 5,
    height: 1,
    velocitySlices: [uniformSlice(5, 1, -1)],
    maximumSteps: 1,
    timeStep: 1,
    release: {kind: 'mask', mask: Uint32Array.of(0, 2, 0, 1, 0), particleCount: 2}
  };
  const labels = {regionCount: 3, values: Uint32Array.of(0, 1, 0, 2, 1)};
  // Backward translation lands at columns 2 and 4. The second release's composition stencil
  // includes the short-map sample at column 4, whose own trajectory leaves the grid.
  const expected = {
    transitionCounts: [0, 0, 0, 1, 0, 0, 0, 1, 0],
    originRegionId: [0, 1],
    status: {unknownCount: 0, outOfDomainCount: 0, complete: 1}
  };
  expect(computeFootprintOriginReference(scene, labels)).toEqual(expected);
  await withFootprint(
    scene,
    true,
    async run => {
      const mixed = await run();
      expect(mixed.composition).toEqual({validity: [1, 0], uncertainCount: 1});
      expect(mixed.originAttribution).toEqual(expected);
      const malformedBudget = Float32Array.of(
        ...getGPUParticleFootprintParameterValues(footprintSettings(scene)),
        NaN
      );
      const fallback = await run(malformedBudget);
      expect(fallback.composition).toEqual({validity: [0, 0], uncertainCount: 2});
      expect(fallback.originAttribution).toEqual(expected);
      expect(await run()).toEqual(mixed);
    },
    labels,
    {composition: true}
  );
});

it('keeps stopped and traversal-limited particles out of the transition matrix', async () => {
  const unsupported = missingChordSupportScene();
  const limited: FootprintScene = {
    width: 400,
    height: 1,
    velocitySlices: [uniformSlice(400, 1, 400)],
    maximumSteps: 1,
    timeStep: 1,
    release: {kind: 'cells', receptorCells: Uint32Array.of(350)}
  };
  const invalidStart = {
    ...crossingScene(),
    maximumSteps: 0,
    velocitySlices: [uniformSlice(3, 1, NaN)]
  };
  for (const scene of [unsupported, limited, invalidStart]) {
    const labels = {regionCount: 1, values: new Uint32Array(scene.width), countsOnly: true};
    await withFootprint(
      scene,
      true,
      async run => {
        const result = await run();
        const expected = computeFootprintOriginReference(scene, labels);
        expect(result.originAttribution).toEqual({...expected, originRegionId: undefined});
        expect(result.originAttribution?.status).toEqual({
          unknownCount: 1,
          outOfDomainCount: 0,
          complete: 0
        });
        expectFootprint(result, scene, true);
        if (scene === limited) {
          // The legacy geometric escape count includes this unresolved exterior landing.
          expect(result.status).toMatchObject({escapedCount: 1, unresolvedCount: 1});
        }
      },
      labels
    );
  }
});

it('withholds the previous step label when a later midpoint has missing velocity', async () => {
  const scene: FootprintScene = {
    width: 1,
    height: 1,
    velocitySlices: [NaN, 0, 0].map(speed => uniformSlice(1, 1, speed)),
    maximumSteps: 2,
    timeStep: 1,
    releaseTime: 2,
    release: {kind: 'cells', receptorCells: Uint32Array.of(0)}
  };
  const labels = {regionCount: 1, values: Uint32Array.of(0)};
  const expected = {
    transitionCounts: [0],
    originRegionId: [MISSING_ORIGIN_REGION],
    status: {unknownCount: 1, outOfDomainCount: 0, complete: 0}
  };
  expect(computeFootprintOriginReference(scene, labels)).toEqual(expected);
  await withFootprint(
    scene,
    true,
    async run => {
      const result = await run();
      expect(result.originAttribution).toEqual(expected);
      expect(result.visitDensity).toEqual([2]);
      expect(result.status).toMatchObject({particleCount: 1, stepCount: 2, invalidCount: 1});
      expectFootprint(result, scene, true);
    },
    labels
  );
});
