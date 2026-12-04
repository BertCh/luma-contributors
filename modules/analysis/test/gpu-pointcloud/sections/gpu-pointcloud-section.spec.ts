// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUPointCloudSectionParameterValues,
  GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH,
  GPUPointCloudSection
} from '../../../src/gpu-spatial-analysis/sections/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  EXPECTED_PDAL_CROP_ROWS,
  getBentSectionFixture,
  projectSectionOnHost,
  type SectionSample
} from './pointcloud-section-reference';

const BYTE_OFFSET = 4;
const FLOAT_TAIL = -8192;
const UNSIGNED_TAIL = 0xffffffff;
const STATUS_NAMES = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete',
  'validity'
] as const;

async function makeSectionFixture(
  input: {positions: Float32Array; alignment: Float32Array; mask?: Uint32Array},
  halfWidth: number,
  capacity: number,
  candidateCapacity: number
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {view} = fixture;
  const parameters = new GPUParameterBuffer(device, {
    id: 'section-settings',
    format: 'float32',
    length: GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH,
    values: getGPUPointCloudSectionParameterValues({halfWidth})
  });
  try {
    const positions = view('float32x3', input.positions, BYTE_OFFSET);
    const alignment = view('float32', input.alignment, BYTE_OFFSET);
    const alignmentRows = fixture.graph.createDataView(alignment.view.buffer, {
      format: 'float32x2',
      length: input.alignment.length / 2,
      byteOffset: BYTE_OFFSET
    });
    const mask = input.mask && view('uint32', input.mask, BYTE_OFFSET);
    const ids = view('uint32', new Uint32Array(capacity).fill(UNSIGNED_TAIL), BYTE_OFFSET);
    const floatColumn = () =>
      view('float32', new Float32Array(capacity).fill(FLOAT_TAIL), BYTE_OFFSET);
    const chainage = floatColumn();
    const signedOffsets = floatColumn();
    const elevations = floatColumn();
    const status = {
      count: view('uint32', Uint32Array.of(UNSIGNED_TAIL), BYTE_OFFSET),
      requiredCount: view('uint32', Uint32Array.of(UNSIGNED_TAIL), BYTE_OFFSET),
      overflow: view('uint32', Uint32Array.of(UNSIGNED_TAIL), BYTE_OFFSET),
      candidateOverflow: view('uint32', Uint32Array.of(UNSIGNED_TAIL), BYTE_OFFSET),
      complete: view('uint32', Uint32Array.of(UNSIGNED_TAIL), BYTE_OFFSET),
      validity: view('uint32', Uint32Array.of(UNSIGNED_TAIL), BYTE_OFFSET)
    };
    fixture.graph.add(
      new GPUPointCloudSection({
        positions: positions.view,
        alignment: alignmentRows,
        mask: mask?.view,
        parameters: parameters.importToGraph(fixture.graph),
        candidateCapacity,
        output: {
          ids: ids.view,
          chainage: chainage.view,
          signedOffsets: signedOffsets.view,
          elevations: elevations.view,
          validity: status.validity.view,
          status: {
            count: status.count.view,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view,
            candidateOverflow: status.candidateOverflow.view,
            complete: status.complete.view
          }
        }
      })
    );
    return {
      run: fixture.run,
      writeHalfWidth: (value: number) => parameters.write(Float32Array.of(value)),
      writeAlignment: (next: Float32Array) => alignment.buffer.write(next, BYTE_OFFSET),
      read: async () => {
        const [statusEntries, outputIds, outputChainage, outputOffsets, outputElevations] =
          await Promise.all([
            Promise.all(
              STATUS_NAMES.map(
                async name =>
                  [name, (await readIntegers(status[name].buffer, BYTE_OFFSET))[0]] as const
              )
            ),
            readIntegers(ids.buffer, BYTE_OFFSET),
            readFloats(chainage.buffer, BYTE_OFFSET),
            readFloats(signedOffsets.buffer, BYTE_OFFSET),
            readFloats(elevations.buffer, BYTE_OFFSET)
          ]);
        return {
          status: Object.fromEntries(statusEntries),
          ids: outputIds.slice(0, capacity),
          chainage: outputChainage.slice(0, capacity),
          signedOffsets: outputOffsets.slice(0, capacity),
          elevations: outputElevations.slice(0, capacity)
        };
      },
      destroy: () => {
        try {
          fixture.destroy();
        } finally {
          parameters.destroy();
        }
      }
    };
  } catch (error) {
    fixture.destroy();
    parameters.destroy();
    throw error;
  }
}

type SectionSnapshot = Awaited<ReturnType<Awaited<ReturnType<typeof makeSectionFixture>>['read']>>;

function expectSection(
  actual: SectionSnapshot,
  expected: readonly SectionSample[],
  options: {requiredCount?: number; candidateOverflow?: number; validity?: number} = {}
) {
  const {requiredCount = expected.length, candidateOverflow = 0, validity = 1} = options;
  const overflow = Number(requiredCount > expected.length);
  expect(actual.status).toEqual({
    count: expected.length,
    requiredCount,
    overflow,
    candidateOverflow,
    complete: Number(validity === 1 && overflow === 0 && candidateOverflow === 0),
    validity
  });
  expect(actual.ids.slice(0, expected.length)).toEqual(expected.map(sample => sample.sourceRow));
  expect(actual.elevations.slice(0, expected.length)).toEqual(
    expected.map(sample => sample.elevation)
  );
  for (const [outputRow, sample] of expected.entries()) {
    expect(Math.abs(actual.chainage[outputRow] - sample.chainage)).toBeLessThanOrEqual(
      2e-6 * Math.max(1, Math.abs(sample.chainage))
    );
    expect(Math.abs(actual.signedOffsets[outputRow] - sample.signedOffset)).toBeLessThanOrEqual(
      2e-6 * Math.max(1, Math.abs(sample.signedOffset))
    );
  }
}

it('matches the host projection of the bent slab crop and replays edited input views', async () => {
  const input = getBentSectionFixture();
  const {positions, alignment, mask} = input;
  const expectedCrop = projectSectionOnHost(positions, alignment, 1, mask, EXPECTED_PDAL_CROP_ROWS);
  // PDAL excludes this circle-only boundary point. The section explicitly includes it.
  const expected = [...expectedCrop, {sourceRow: 13, chainage: 0, signedOffset: 0, elevation: 106}];
  const section = await makeSectionFixture(input, 1, 11, 64);
  try {
    await section.run();
    const first = await section.read();
    expectSection(first, expected);
    expect(first.ids.slice(expected.length)).toEqual([UNSIGNED_TAIL, UNSIGNED_TAIL]);
    for (const column of [first.chainage, first.signedOffsets, first.elevations]) {
      expect(column.slice(expected.length)).toEqual([FLOAT_TAIL, FLOAT_TAIL]);
    }

    section.writeHalfWidth(0);
    await section.run();
    expectSection(await section.read(), projectSectionOnHost(positions, alignment, 0, mask));

    section.writeHalfWidth(NaN);
    await section.run();
    expectSection(await section.read(), [], {validity: 0});

    section.writeHalfWidth(1);
    const invalidAlignment = alignment.slice();
    invalidAlignment[2] = NaN;
    section.writeAlignment(invalidAlignment);
    await section.run();
    expectSection(await section.read(), [], {validity: 0});

    const shiftedAlignment = alignment.map(
      (value, component) => value + (component % 2 === 0 ? 0.5 : 0)
    );
    section.writeAlignment(shiftedAlignment);
    await section.run();
    expectSection(await section.read(), projectSectionOnHost(positions, shiftedAlignment, 1, mask));
  } finally {
    section.destroy();
  }
});

it.each([0, 3])('keeps the source-order prefix at output capacity %d', async capacity => {
  const input = getBentSectionFixture();
  const expected = projectSectionOnHost(input.positions, input.alignment, 1, input.mask);
  const section = await makeSectionFixture(input, 1, capacity, 64);
  try {
    await section.run();
    expectSection(await section.read(), expected.slice(0, capacity), {
      requiredCount: expected.length
    });
  } finally {
    section.destroy();
  }
});

it('separates lost search candidates from output truncation and clears loss on replay', async () => {
  const input = {
    positions: Float32Array.of(1, 0, 7, 2, -0.25, -9),
    alignment: Float32Array.of(0, 0, 4, 0)
  };
  const section = await makeSectionFixture(input, 1, 3, 1);
  try {
    await section.run();
    expectSection(
      await section.read(),
      [{sourceRow: 0, chainage: 1, signedOffset: 0, elevation: 7}],
      {
        candidateOverflow: 1
      }
    );
    section.writeHalfWidth(0);
    await section.run();
    expectSection(await section.read(), projectSectionOnHost(input.positions, input.alignment, 0));
  } finally {
    section.destroy();
  }
});

it('publishes a valid empty section for an empty cloud', async () => {
  const input = {positions: new Float32Array(0), alignment: Float32Array.of(0, 0, 4, 0)};
  const section = await makeSectionFixture(input, 1, 2, 1);
  try {
    await section.run();
    const actual = await section.read();
    expectSection(actual, []);
    expect(actual.ids).toEqual([UNSIGNED_TAIL, UNSIGNED_TAIL]);
    expect(actual.elevations).toEqual([FLOAT_TAIL, FLOAT_TAIL]);
  } finally {
    section.destroy();
  }
});

it('keeps scan offsets continuous across the 256-row block boundary', async () => {
  const pointCount = 260;
  const positions = new Float32Array(pointCount * 3);
  for (let sourceRow = 0; sourceRow < pointCount; sourceRow++) {
    positions.set([1, sourceRow % 3 === 0 ? -1 : 2, sourceRow], 3 * sourceRow);
  }
  const alignment = Float32Array.of(0, 0, 4, 0);
  const section = await makeSectionFixture({positions, alignment}, 1, pointCount, pointCount);
  try {
    await section.run();
    expectSection(await section.read(), projectSectionOnHost(positions, alignment, 1));
  } finally {
    section.destroy();
  }
});

it('adds the Euclidean length of an oblique leg before projecting the next leg', async () => {
  const alignment = Float32Array.of(10, 20, 13, 24, 13, 28);
  const positions = Float32Array.of(11, 22.375, 9, 12, 21.625, -4, 14, 25, 17);
  const section = await makeSectionFixture({positions, alignment}, 1, 3, 12);
  try {
    await section.run();
    expectSection(await section.read(), [
      {sourceRow: 0, chainage: 2.5, signedOffset: 0.625, elevation: 9},
      {sourceRow: 1, chainage: 2.5, signedOffset: -0.625, elevation: -4},
      {sourceRow: 2, chainage: 6, signedOffset: -1, elevation: 17}
    ]);
  } finally {
    section.destroy();
  }
});

it('keeps the right-side sign in a cap when subtraction from the opposite endpoint rounds it away', async () => {
  const alignment = Float32Array.of(1024, 1024, 0, 0);
  const positions = Float32Array.of(-8, -8 + 2 ** -20, 19);
  const section = await makeSectionFixture({positions, alignment}, 12, 1, 1);
  try {
    await section.run();
    expectSection(await section.read(), [
      {
        sourceRow: 0,
        chainage: 1024 * Math.sqrt(2),
        // The foot is the origin, and cross((-1024,-1024), (-8,-8+2^-20)) is negative.
        signedOffset: -Math.sqrt(64 + (-8 + 2 ** -20) ** 2),
        elevation: 19
      }
    ]);
  } finally {
    section.destroy();
  }
});

it('refines equal oblique distances before breaking segment-order ties', async () => {
  const alignment = Float32Array.of(-2, -2, 1, 1, 0, 0);
  const positions = Float32Array.of(2049, -2048, 23);
  const section = await makeSectionFixture({positions, alignment}, 3000, 1, 4);
  try {
    await section.run();
    expectSection(await section.read(), [
      {
        sourceRow: 0,
        // Both feet are (0.5, 0.5). The first leg goes northeast, placing this point on its right.
        chainage: 2.5 * Math.sqrt(2),
        signedOffset: -4097 / Math.sqrt(2),
        elevation: 23
      }
    ]);
  } finally {
    section.destroy();
  }
});

it('chooses a later segment when two close distances are unequal', async () => {
  const alignment = Float32Array.of(0, 0, 4, 0, 4, 2, 0, 2);
  const positions = Float32Array.of(2, 1, 20, 2, 1 + 2 ** -23, 21);
  const section = await makeSectionFixture({positions, alignment}, 3, 2, 8);
  try {
    await section.run();
    expectSection(await section.read(), [
      {sourceRow: 0, chainage: 2, signedOffset: 1, elevation: 20},
      {sourceRow: 1, chainage: 8, signedOffset: 1 - 2 ** -23, elevation: 21}
    ]);
  } finally {
    section.destroy();
  }
});

it('includes a tied interior foot and cap at the slab limit in either alignment order', async () => {
  const alignment = Float32Array.of(0, 0, 4, 0, 4, 3, 1, 3, 1, 2);
  const reversedAlignment = Float32Array.of(1, 2, 1, 3, 4, 3, 4, 0, 0, 0);
  const positions = Float32Array.of(1, 1, 17);
  const section = await makeSectionFixture({positions, alignment}, 1, 1, 8);
  try {
    await section.run();
    expectSection(await section.read(), [
      {sourceRow: 0, chainage: 1, signedOffset: 1, elevation: 17}
    ]);

    section.writeAlignment(reversedAlignment);
    await section.run();
    expectSection(await section.read(), [
      {sourceRow: 0, chainage: 0, signedOffset: 0, elevation: 17}
    ]);

    section.writeHalfWidth(1 - 2 ** -24);
    await section.run();
    expectSection(await section.read(), []);
  } finally {
    section.destroy();
  }
});

it('includes an exact oblique endpoint at width zero and gives a collinear extension zero offset', async () => {
  const alignment = Float32Array.of(0, 0, 3, 4);
  const positions = Float32Array.of(3, 4, 17, 6, 8, 31);
  const section = await makeSectionFixture({positions, alignment}, 0, 2, 2);
  try {
    const endpoint = {sourceRow: 0, chainage: 5, signedOffset: 0, elevation: 17};
    await section.run();
    expectSection(await section.read(), [endpoint]);
    section.writeHalfWidth(5);
    await section.run();
    expectSection(await section.read(), [
      endpoint,
      {sourceRow: 1, chainage: 5, signedOffset: 0, elevation: 31}
    ]);
  } finally {
    section.destroy();
  }
});

it('marks a nonzero leg with an underflowing squared length as invalid', async () => {
  const tinyStep = 2 ** -80;
  const alignment = Float32Array.of(0, 0, tinyStep, 0);
  const positions = Float32Array.of(tinyStep, 0, 7);
  const section = await makeSectionFixture({positions, alignment}, 0, 1, 1);
  try {
    await section.run();
    expectSection(await section.read(), [], {validity: 0});
  } finally {
    section.destroy();
  }
});
