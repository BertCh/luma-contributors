// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUResidenceTimeParameterValues,
  GPUResidenceTime,
  GPU_RESIDENCE_TIME_PARAMETER_LENGTH
} from '../../../src/raster-analysis/residence-time/index';
import {GraphHarness} from '../../gpu-spatial-analysis/trajectory-staypoints/movement-spec-utils';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  makeBackwardAttribution,
  makeCornerCrossing,
  makeDecimalHorizon,
  makeExhaustedAfterExit,
  makeExitBeforeMissingStencil,
  makeGapCrossing,
  makeGrid,
  makeLargeReversingFlow,
  makeLinearStrain,
  makeMissingStencilCorner,
  makeMixedCorner,
  makeNearCornerCrossing,
  makeReversingFlow,
  makeRotation,
  makeSliceKink,
  makeSlowUniformFlow,
  makeUniformFlow,
  makeVisitLimit,
  TEMPORAL_CONTEXT
} from './residence-time-fixtures';
import {
  computeResidenceTimeReference,
  type ResidenceTimeReferenceInput
} from './residence-time-reference';

const EXTRA_FLOAT = -125;
const EXTRA_UINT = 0xdecafbad;
// Absolute timing tolerance for binary32 RK4 and bounded crossing localization.
const TIME_TOLERANCE = 0.0001;
type ReferenceRows = ReturnType<typeof computeResidenceTimeReference>;
type AnalyticRow = readonly [index: number, result: Partial<ReferenceRows[number]>];

async function compareWithReference(
  input: ResidenceTimeReferenceInput,
  {
    replay = false,
    analytic,
    shareApproximation = false
  }: {replay?: boolean; analytic?: AnalyticRow; shareApproximation?: boolean} = {}
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {grid, maximumIterations} = input;
  const cellCount = grid.width * grid.height;
  const harness = new GraphHarness(device, 'residence-test');
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_RESIDENCE_TIME_PARAMETER_LENGTH,
    values: getGPUResidenceTimeParameterValues(input)
  });
  try {
    const mask = {
      id: 'mask',
      format: 'uint32',
      storage: {kind: 'buffer', values: harness.input('mask', input.mask, 'uint32', cellCount)},
      validity:
        input.maskValidity &&
        harness.input('mask-validity', input.maskValidity, 'uint32', cellCount),
      noDataValue: input.maskNoDataValue
    } as const;
    const sourceRegions =
      input.sourceRegions &&
      ({
        id: 'sources',
        format: 'uint32',
        storage: {
          kind: 'buffer',
          values: harness.input('sources', input.sourceRegions, 'uint32', cellCount)
        },
        validity:
          input.sourceValidity &&
          harness.input('source-validity', input.sourceValidity, 'uint32', cellCount),
        noDataValue: input.sourceNoDataValue
      } as const);
    const velocitiesStart = {
      values: harness.input('start', input.velocitiesStart, 'float32x2', cellCount),
      validity:
        input.startValidity &&
        harness.input('start-validity', input.startValidity, 'uint32', cellCount)
    };
    const velocitiesEnd = input.velocitiesEnd && {
      values: harness.input('end', input.velocitiesEnd, 'float32x2', cellCount),
      validity:
        input.endValidity && harness.input('end-validity', input.endValidity, 'uint32', cellCount)
    };
    const approximationByteOffset = shareApproximation ? 256 : 0;
    const residenceStorage = harness.output(
      'residence-time',
      'float32',
      shareApproximation ? approximationByteOffset / 4 + 1 : cellCount + 1
    );
    const residenceTime = shareApproximation
      ? {
          buffer: residenceStorage.buffer,
          view: harness.graph.createDataView(residenceStorage.view.buffer, {
            format: 'float32',
            byteOffset: 0,
            length: cellCount + 1
          })
        }
      : residenceStorage;
    const floatOutput = {
      residenceTime,
      exposureTime: harness.output('exposure-time', 'float32', cellCount + 1)
    };
    const integerOutput = {
      validity: harness.output('validity', 'uint32', cellCount + 1),
      censored: harness.output('censored', 'uint32', cellCount + 1),
      iterationCount: harness.output('iteration-count', 'uint32', cellCount + 1),
      iterationLimitReached: harness.output('iteration-limit-reached', 'uint32', cellCount + 1),
      traversalLimitReached: harness.output('traversal-limit-reached', 'uint32', cellCount + 1)
    };
    const origin = sourceRegions && harness.output('origin', 'uint32', cellCount + 1);
    const approximation = shareApproximation
      ? {
          buffer: residenceStorage.buffer,
          view: harness.graph.createDataView(residenceStorage.view.buffer, {
            format: 'uint32',
            byteOffset: approximationByteOffset,
            length: 1
          })
        }
      : replay
        ? harness.output('approximation', 'uint32', 1)
        : undefined;
    for (const {buffer} of Object.values(floatOutput)) {
      buffer.write(Float32Array.of(EXTRA_FLOAT), cellCount * 4);
    }
    for (const {buffer} of [...Object.values(integerOutput), ...(origin ? [origin] : [])]) {
      buffer.write(Uint32Array.of(EXTRA_UINT), cellCount * 4);
    }
    harness.graph.add(
      new GPUResidenceTime({
        grid,
        mask,
        velocitiesStart,
        velocitiesEnd,
        maximumIterations,
        sourceRegions,
        temporalContext: TEMPORAL_CONTEXT,
        parameters: parameters.importToGraph(harness.graph),
        output: {
          residenceTime: floatOutput.residenceTime.view,
          exposureTime: floatOutput.exposureTime.view,
          validity: integerOutput.validity.view,
          censored: integerOutput.censored.view,
          traversalLimitReached: integerOutput.traversalLimitReached.view,
          originRegionId: origin?.view,
          status: {
            iterationCount: integerOutput.iterationCount.view,
            iterationLimitReached: integerOutput.iterationLimitReached.view,
            approximation: approximation?.view
          }
        }
      })
    );

    const compare = async (expected: ReferenceRows, check?: AnalyticRow) => {
      const compareTime = (actual: number, expected: number) =>
        Number.isNaN(expected)
          ? Number.isNaN(actual)
          : Number.isFinite(actual) &&
            Math.abs(actual - expected) <= TIME_TOLERANCE * Math.min(1, input.timeHorizon);
      for (const name of ['residenceTime', 'exposureTime'] as const) {
        const actual = await readFloat32(floatOutput[name].buffer, cellCount + 1);
        const mismatch = expected.findIndex((row, index) => !compareTime(actual[index], row[name]));
        expect(
          mismatch,
          mismatch < 0
            ? name
            : `${name}[${mismatch}]: got ${actual[mismatch]}, expected ${expected[mismatch][name]}`
        ).toBe(-1);
        if (check?.[1][name] !== undefined) {
          expect(
            compareTime(actual[check[0]], check[1][name]),
            `analytic ${name}: got ${actual[check[0]]}, expected ${check[1][name]}`
          ).toBe(true);
        }
        expect(actual[cellCount]).toBe(EXTRA_FLOAT);
      }
      for (const name of [
        'validity',
        'censored',
        'iterationCount',
        'iterationLimitReached',
        'traversalLimitReached'
      ] as const) {
        const actual = await readUint32(integerOutput[name].buffer);
        expect(actual, name).toEqual([...expected.map(row => row[name]), EXTRA_UINT]);
        if (check?.[1][name] !== undefined)
          expect(actual[check[0]], `analytic ${name}`).toBe(check[1][name]);
      }
      if (origin) {
        const actual = await readUint32(origin.buffer);
        expect(actual, 'originRegionId').toEqual([
          ...expected.map(row => row.originRegionId),
          EXTRA_UINT
        ]);
        if (check?.[1].originRegionId !== undefined)
          expect(actual[check[0]], 'analytic originRegionId').toBe(check[1].originRegionId);
      }
      if (approximation) {
        const actual = await readPackedBuffer(
          approximation.buffer,
          approximationByteOffset,
          'uint32',
          1
        );
        expect(Array.from(actual)).toEqual([1]);
      }
    };
    await harness.run(async compiled => {
      const expected = computeResidenceTimeReference(input);
      await compare(expected, analytic);
      if (replay) {
        const reversed = {...input, timeStep: -input.timeStep};
        parameters.write(getGPUResidenceTimeParameterValues(reversed));
        submitGraph(device, compiled, undefined);
        await compare(computeResidenceTimeReference(reversed));
        parameters.write(Float32Array.of(0));
        submitGraph(device, compiled, undefined);
        await compare(
          expected.map(() => ({
            residenceTime: NaN,
            exposureTime: NaN,
            validity: 0,
            censored: 0,
            iterationCount: 0,
            iterationLimitReached: 0,
            traversalLimitReached: 0,
            originRegionId: 0xffffffff
          }))
        );
      }
    });
  } finally {
    parameters.destroy();
  }
}

it.each([
  ['uniform flow on a signed sheared affine and a shortened horizon', makeUniformFlow],
  ['exit and re-entry inside one long step', makeGapCrossing],
  ['time-slice interpolation and velocity reversal', makeReversingFlow],
  ['four-stage RK4 on linear strain', makeLinearStrain],
  ['censoring on solid-body rotation', makeRotation],
  ['skipping cells touched only at a corner of a rotated grid', makeCornerCrossing],
  ['per-segment visit limit and an absorbing field edge', makeVisitLimit]
] as const)('matches the reference for %s', async (_name, makeInput) => {
  await compareWithReference(makeInput());
});

it('tracks the first backward source and overwrites flags and origin on parameter replay', async () => {
  const input = makeBackwardAttribution();
  await compareWithReference(input, {replay: true});
  input.sourceRegions?.set([17], 4);
  await compareWithReference({...input, timeHorizon: 0});
});

it('publishes partial or empty observations at the iteration budget', async () => {
  const input = makeUniformFlow();
  await compareWithReference({...input, maximumIterations: 1});
  await compareWithReference({...input, maximumIterations: 0});
});

it('honors unknown mask cells and only requires a velocity slice at a contributing time', async () => {
  const input = makeGapCrossing();
  await compareWithReference({
    ...input,
    maskValidity: Uint32Array.of(1, 1, 0, 1, 1),
    velocitiesEnd: new Float32Array(10).fill(NaN),
    sliceTimes: [2, 3]
  });
  await compareWithReference({
    ...input,
    startValidity: Uint32Array.of(1, 1, 0, 1, 1)
  });
});

it('preserves uniform displacement near release columns zero and 32768', async () => {
  for (const seedColumn of [0, 32768]) {
    await compareWithReference(makeSlowUniformFlow(seedColumn), {
      analytic: [seedColumn, {residenceTime: 512, exposureTime: 512, censored: 0, validity: 1}]
    });
  }
});

it('measures both crossings of a reversing trajectory with a zero-displacement RK4 landing', async () => {
  const firstExit = 1 - Math.SQRT1_2;
  await compareWithReference(
    {...makeReversingFlow(), timeStep: 2, maximumIterations: 1},
    {
      analytic: [
        2,
        {residenceTime: firstExit, exposureTime: 2 * firstExit, censored: 0, iterationCount: 1}
      ]
    }
  );
});

it('keeps residence and origin invariant when a mixed-sign corner crossing lands on a step join', async () => {
  for (const backward of [false, true]) {
    for (const step of [1, 0.5]) {
      await compareWithReference(makeMixedCorner(step, backward), {
        analytic: [
          2,
          {
            residenceTime: 1,
            exposureTime: 1,
            censored: 1,
            originRegionId: backward ? 42 : 0xffffffff
          }
        ]
      });
    }
  }
});

it('splits nominal advances at slice timestamps without inventing an early exit', async () => {
  for (const backward of [false, true]) {
    const input = makeSliceKink(backward);
    await compareWithReference(input, {
      analytic: [0, {residenceTime: 1, exposureTime: 1, censored: 1, iterationCount: 2}]
    });
    const firstAdvance = backward ? 1 / 8 : 7 / 8;
    await compareWithReference(
      {...input, maximumIterations: 1},
      {
        analytic: [
          0,
          {
            residenceTime: firstAdvance,
            exposureTime: firstAdvance,
            iterationCount: 1,
            iterationLimitReached: 1
          }
        ]
      }
    );
  }
  const firstExit = 7 / 8 + Math.sqrt(2 / 3) / 8;
  await compareWithReference(makeSliceKink(false, 12), {
    analytic: [
      0,
      {residenceTime: firstExit, exposureTime: firstExit, censored: 0, iterationCount: 2}
    ]
  });
});

it('publishes the settled first exit and measured exposure when traversal runs out of visits', async () => {
  const expected = {
    residenceTime: 1 / 256,
    exposureTime: 1 / 256,
    censored: 0,
    iterationCount: 1,
    traversalLimitReached: 1,
    validity: 1
  };
  const input = makeExhaustedAfterExit();
  await compareWithReference(input, {analytic: [0, expected]});
  const sourceRegions = new Uint32Array(140).fill(0xffffffff);
  sourceRegions[64] = 42;
  sourceRegions[135] = 13;
  await compareWithReference(
    {
      ...input,
      timeStep: -1,
      velocitiesStart: input.velocitiesStart.map(velocity => -velocity),
      sourceRegions
    },
    {analytic: [0, {...expected, originRegionId: 42}]}
  );
});

it('requires the full bilinear velocity stencil for a stationary seed', async () => {
  await compareWithReference(makeMissingStencilCorner(), {
    analytic: [0, {residenceTime: NaN, exposureTime: NaN, validity: 0, traversalLimitReached: 0}]
  });
});

it('visits the exterior cell between nearly simultaneous linear crossings', async () => {
  const input = makeNearCornerCrossing();
  await compareWithReference(input, {
    analytic: [
      0,
      {residenceTime: 0.5 / input.velocitiesStart[1], censored: 0, traversalLimitReached: 0}
    ]
  });
});

it('localizes the field exit before an unusable exterior stage', async () => {
  await compareWithReference(makeExitBeforeMissingStencil(), {
    analytic: [
      5,
      {residenceTime: 1 / 8, exposureTime: 1 / 8, validity: 1, iterationLimitReached: 0}
    ]
  });
});

it('reaches the packed decimal horizon without exhausting the advance budget', async () => {
  await compareWithReference(makeDecimalHorizon(), {
    analytic: [
      0,
      {residenceTime: 0.15, exposureTime: 0.15, iterationCount: 15, iterationLimitReached: 0}
    ]
  });
});

it('measures both visits of a bounded excursion with large reversing velocities', async () => {
  const input = makeLargeReversingFlow();
  const firstExit = (1 - Math.sqrt(1 - 1 / 64)) / 2;
  await compareWithReference(input, {
    analytic: [
      0,
      {
        residenceTime: input.timeHorizon * firstExit,
        exposureTime: input.timeHorizon * 2 * firstExit,
        validity: 1,
        traversalLimitReached: 0
      }
    ]
  });
});

it('writes separate residence and approximation subviews on one imported buffer', async () => {
  await compareWithReference(
    {
      grid: makeGrid(1, 1),
      mask: Uint32Array.of(1),
      velocitiesStart: Float32Array.of(0, 0),
      timeStep: 1,
      timeHorizon: 1,
      maximumIterations: 1
    },
    {shareApproximation: true, analytic: [0, {residenceTime: 1, exposureTime: 1, censored: 1}]}
  );
});
