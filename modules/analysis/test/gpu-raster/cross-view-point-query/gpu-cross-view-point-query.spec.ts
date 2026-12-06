// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {packGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUCrossViewPointQuery,
  GPUCrossViewPointQueryOperation,
  getGPUCrossViewPointQueryParameterValues
} from '../../../src/raster-analysis/cross-view-point-query/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  IDENTITY_TRANSFORM,
  makeEpipoleCutoffFixture,
  makeEpipolarFixture,
  makeIdentityDepthEdgeFixture,
  makeIntegerPixelCentreFixture,
  makeObservedDepthFixture,
  makePrincipalPointFixture,
  makeSeededCrossViewFixture,
  makeTwoPlaneFixture,
  makeVerticalTranslationDepthEdgeFixture,
  referenceCrossViewPoint,
  REFERENCE_STATUS,
  type CrossViewFixture
} from './cross-view-point-query-reference';

const GUARD = 0x12345678;
const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;

function packParameters(fixture: CrossViewFixture) {
  return getGPUCrossViewPointQueryParameterValues({
    first: fixture.first.intrinsics,
    second: fixture.second.intrinsics,
    relativeDepthTolerance: fixture.relativeDepthTolerance
  });
}

function compareValues(actual: number[], expected: number[], label: string) {
  expect(actual, label).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `${label}[${index}]`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `${label}[${index}]`).toBe(true);
      // The absolute term covers cancellation around a small offset. The relative term
      // is eight unit roundoffs for the bounded ray, rotation, projection and line math.
      expect(Math.abs(actual[index] - value), `${label}[${index}]`).toBeLessThanOrEqual(
        2e-6 + Math.abs(value) * 2 ** -21
      );
    }
  }
}

function expectedRows(fixture: CrossViewFixture) {
  return Array.from({length: fixture.queryPixels.length / 2}, (_, index) =>
    referenceCrossViewPoint(fixture, [
      fixture.queryPixels[index * 2],
      fixture.queryPixels[index * 2 + 1]
    ])
  );
}

function makeRig(device: Device, fixture: CrossViewFixture) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function port<Format extends 'float32' | 'uint32' | 'float32x2' | 'float32x3'>(
    id: string,
    format: Format,
    components: number,
    values: Uint32Array | Float32Array
  ) {
    const buffer = createOutputBuffer(device, values.length + 2);
    buffers.push(buffer);
    const write = (words: Uint32Array | Float32Array) => buffer.write(words, WORD_BYTES);
    const sentinel = Uint32Array.of(GUARD);
    buffer.write(sentinel);
    write(values);
    buffer.write(sentinel, (values.length + 1) * WORD_BYTES);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {
      format,
      length: values.length / components,
      byteOffset: WORD_BYTES
    });
    return {buffer, view, write};
  }
  const depthPorts = new Map<string, ReturnType<typeof port<'float32'>>>();
  function band(id: string, image: CrossViewFixture['first']): GPURasterBufferBand<'float32'> {
    const values = port(id, 'float32', 1, image.depth);
    depthPorts.set(id, values);
    return {
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: values.view},
      validity: image.validity
        ? port(`${id}-validity`, 'uint32', 1, image.validity).view
        : undefined
    };
  }
  const queryCount = fixture.queryPixels.length / 2;
  const parameters = port('parameters', 'float32', 1, packParameters(fixture));
  const transform = port('pose', 'float32', 1, fixture.viewAToViewB);
  const poseValidity = port('pose-validity', 'uint32', 1, Uint32Array.of(1));
  const propagatedFraction = fixture.secondDepthPropagatedFraction
    ? port('second-propagated-fraction', 'float32', 1, fixture.secondDepthPropagatedFraction)
    : undefined;
  const pixels = port('pixels', 'float32x2', 2, new Float32Array(queryCount * 2).fill(99));
  const rowStatus = port('row-status', 'uint32', 1, new Uint32Array(queryCount).fill(99));
  const lines = fixture.useSecondDepth
    ? undefined
    : port('lines', 'float32x3', 3, new Float32Array(queryCount * 3).fill(99));
  const complete = port('complete', 'uint32', 1, Uint32Array.of(99));
  const approximation = port('approximation', 'uint32', 1, Uint32Array.of(99));
  function compile() {
    try {
      graph.add(
        new GPUCrossViewPointQuery({
          firstGrid: fixture.first.grid,
          secondGrid: fixture.second.grid,
          firstDepth: band('first-depth', fixture.first),
          secondDepth: fixture.useSecondDepth ? band('second-depth', fixture.second) : undefined,
          secondDepthPropagatedFraction: propagatedFraction?.view,
          queryPixels: port('queries', 'float32x2', 2, fixture.queryPixels).view,
          parameters: parameters.view,
          viewAToViewB: transform.view,
          viewAToViewBValidity: poseValidity.view,
          output: {
            pixels: pixels.view,
            rowStatus: rowStatus.view,
            epipolarLines: lines?.view,
            status: {complete: complete.view, approximation: approximation.view}
          }
        })
      );
      return graph.compile();
    } catch (error) {
      for (const buffer of buffers) buffer.destroy();
      throw error;
    }
  }
  const compiled = compile();

  async function readStatus(buffer: Buffer) {
    const [firstGuard, value, lastGuard] = await readUint32(buffer);
    expect([firstGuard, lastGuard]).toEqual([GUARD, GUARD]);
    return value;
  }
  return {
    parameters,
    transform,
    poseValidity,
    propagatedFraction,
    secondDepth: depthPorts.get('second-depth'),
    async run(certificate: number) {
      submitGraph(device, compiled, undefined);
      expect(await readStatus(complete.buffer)).toBe(certificate);
      expect(await readStatus(approximation.buffer)).toBe(certificate);
      const statuses = await readUint32(rowStatus.buffer);
      expect([statuses[0], statuses[statuses.length - 1]]).toEqual([GUARD, GUARD]);
      const pixelWords = await readUint32(pixels.buffer);
      expect([pixelWords[0], pixelWords[pixelWords.length - 1]]).toEqual([GUARD, GUARD]);
      if (lines) {
        const lineWords = await readUint32(lines.buffer);
        expect([lineWords[0], lineWords[lineWords.length - 1]]).toEqual([GUARD, GUARD]);
      }
      return {
        pixels: (await readFloat32(pixels.buffer)).slice(1, -1),
        rowStatus: statuses.slice(1, -1),
        lines: lines ? (await readFloat32(lines.buffer)).slice(1, -1) : []
      };
    },
    destroy() {
      try {
        compiled.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

function compareRows(
  actual: Awaited<ReturnType<ReturnType<typeof makeRig>['run']>>,
  fixture: CrossViewFixture
) {
  const expected = expectedRows(fixture);
  expect(actual.rowStatus).toEqual(expected.map(row => row.status));
  compareValues(
    actual.pixels,
    expected.flatMap(row => row.pixel),
    'projected pixels'
  );
  if (!fixture.useSecondDepth) {
    expect(actual.lines).toHaveLength(expected.length * 3);
    for (const [index, {line}] of expected.entries()) {
      const [horizontal, vertical, constant] = actual.lines.slice(index * 3, index * 3 + 3);
      const sign = horizontal * line[0] + vertical * line[1] < 0 ? -1 : 1;
      compareValues([sign * horizontal, sign * vertical, sign * constant], line, `line ${index}`);
    }
  }
}

it('answers exact two-plane occlusion over two workgroups and replays the depth tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeTwoPlaneFixture();
  const rig = makeRig(device, fixture);
  try {
    const occlusion = await rig.run(1);
    compareRows(occlusion, fixture);
    expect(occlusion.rowStatus.slice(0, 8)).toEqual([
      REFERENCE_STATUS.hidden,
      REFERENCE_STATUS.visible,
      REFERENCE_STATUS.visible,
      REFERENCE_STATUS.hidden,
      REFERENCE_STATUS.outsideImage,
      REFERENCE_STATUS.unavailable,
      REFERENCE_STATUS.unavailable,
      REFERENCE_STATUS.unavailable
    ]);
    expect(occlusion.rowStatus.slice(64)).toEqual([
      REFERENCE_STATUS.visible,
      REFERENCE_STATUS.visible,
      REFERENCE_STATUS.unavailable
    ]);
    compareValues(occlusion.pixels.slice(2 * 64), [4.5, 0, 6.25, 1, 6, 2], 'second workgroup');
    fixture.relativeDepthTolerance = 1;
    rig.parameters.write(packParameters(fixture));
    const withinTolerance = await rig.run(1);
    compareRows(withinTolerance, fixture);
    expect(withinTolerance.rowStatus[0]).toBe(REFERENCE_STATUS.visible);

    // A direct parameter write can bypass the host packer. The GPU must clear prior outputs.
    const rejected = packParameters(fixture);
    rejected[8] = NaN;
    rig.parameters.write(rejected);
    const invalid = await rig.run(0);
    expect(invalid.rowStatus).toEqual(new Array<number>(67).fill(REFERENCE_STATUS.invalidInput));
    expect(invalid.pixels).toEqual(new Array<number>(134).fill(NaN));
  } finally {
    rig.destroy();
  }
});

it('accepts nonzero pose validity and uses signed excess depth in camera B', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makePrincipalPointFixture();
  const rig = makeRig(device, fixture);
  try {
    for (const validity of [0, 1, 2]) {
      rig.poseValidity.write(Uint32Array.of(validity));
      const replay = await rig.run(Number(validity !== 0));
      if (validity === 0) {
        expect(replay.rowStatus).toEqual([REFERENCE_STATUS.invalidInput]);
        expect(replay.pixels).toEqual([NaN, NaN]);
      } else {
        compareRows(replay, fixture);
        expect(replay.rowStatus).toEqual([REFERENCE_STATUS.visible]);
      }
    }
    for (const [translationZ, expected] of [
      [1, REFERENCE_STATUS.hidden],
      [-1, REFERENCE_STATUS.visible]
    ] as const) {
      fixture.viewAToViewB[11] = translationZ;
      rig.transform.write(fixture.viewAToViewB);
      const replay = await rig.run(1);
      compareRows(replay, fixture);
      expect(replay.pixels).toEqual([0, 0]);
      expect(replay.rowStatus).toEqual([expected]);
    }
  } finally {
    rig.destroy();
  }
});

it('keeps both sides of an identity projection at the original depth edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeIdentityDepthEdgeFixture();
  const rig = makeRig(device, fixture);
  try {
    const projected = await rig.run(1);
    compareRows(projected, fixture);
    expect(projected.pixels).toEqual(Array.from(fixture.queryPixels));
    expect(projected.rowStatus).toEqual([REFERENCE_STATUS.visible, REFERENCE_STATUS.visible]);
  } finally {
    rig.destroy();
  }
});

it('binds a shared A-to-B pose record with integer-centred pinhole calibration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeIntegerPixelCentreFixture();
  fixture.viewAToViewB = packGPUPoseRecord(fixture.viewAToViewB);
  const rig = makeRig(device, fixture);
  try {
    const result = await rig.run(1);
    compareRows(result, fixture);
    expect(result.pixels).toEqual([1, 0]);
    expect(result.rowStatus).toEqual([REFERENCE_STATUS.visible]);
  } finally {
    rig.destroy();
  }
});

it('preserves the source column through vertical translation at a B depth edge', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeVerticalTranslationDepthEdgeFixture();
  const rig = makeRig(device, fixture);
  try {
    const projected = await rig.run(1);
    compareRows(projected, fixture);
    expect(projected.pixels).toEqual([0.5 - 2 ** -25, 1, 0.5, 1]);
    expect(projected.rowStatus).toEqual([REFERENCE_STATUS.visible, REFERENCE_STATUS.hidden]);
  } finally {
    rig.destroy();
  }
});

it('classifies only observed B depth when the producer supplies propagation provenance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeObservedDepthFixture();
  const rig = makeRig(device, fixture);
  try {
    const first = await rig.run(1);
    compareRows(first, fixture);
    expect(first.rowStatus).toEqual([
      REFERENCE_STATUS.hidden,
      REFERENCE_STATUS.unavailable,
      REFERENCE_STATUS.unavailable,
      REFERENCE_STATUS.unavailable
    ]);
    expect(first.pixels).toEqual(Array.from(fixture.queryPixels));

    const replayFractions = Float32Array.of(1, 0, 0, 1);
    fixture.secondDepthPropagatedFraction = replayFractions;
    rig.propagatedFraction?.write(replayFractions);
    const replay = await rig.run(1);
    compareRows(replay, fixture);
    expect(replay.rowStatus).toEqual([
      REFERENCE_STATUS.unavailable,
      REFERENCE_STATUS.hidden,
      REFERENCE_STATUS.unavailable,
      REFERENCE_STATUS.unavailable
    ]);
    expect(replay.pixels).toEqual(Array.from(fixture.queryPixels));
  } finally {
    rig.destroy();
  }
});

it('classifies projections outside the float32 offset limit as invalid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makePrincipalPointFixture();
  fixture.first.depth[0] = 2 ** -100;
  fixture.viewAToViewB[3] = 2 ** 26;
  const rig = makeRig(device, fixture);
  try {
    const finiteOutside = await rig.run(1);
    compareRows(finiteOutside, fixture);
    expect(finiteOutside.rowStatus).toEqual([REFERENCE_STATUS.outsideImage]);
    expect(finiteOutside.pixels[0] / 2 ** 126).toBeCloseTo(1, 6);

    fixture.viewAToViewB[3] = 2 ** 40;
    rig.transform.write(fixture.viewAToViewB);
    const invalid = await rig.run(1);
    compareRows(invalid, fixture);
    expect(invalid.rowStatus).toEqual([REFERENCE_STATUS.invalidInput]);
    expect(invalid.pixels).toEqual([NaN, NaN]);
  } finally {
    rig.destroy();
  }
});

it('keeps the rectified line when the accepted calibration produces an out-of-range projection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makePrincipalPointFixture();
  fixture.useSecondDepth = false;
  fixture.first.depth[0] = 2 ** -126;
  fixture.viewAToViewB[3] = 4;
  const rig = makeRig(device, fixture);
  try {
    // 4 / depth = 2^128 exceeds the cap. The horizontal baseline still produces y=0.
    const result = await rig.run(1);
    expect(result.pixels).toEqual([NaN, NaN]);
    expect(result.rowStatus).toEqual([REFERENCE_STATUS.invalidInput]);
    expect(Math.abs(result.lines[0])).toBe(0);
    expect(Math.abs(result.lines[2])).toBe(0);
    // A unit gradient passes through division and length normalization.
    expect(Math.abs(Math.abs(result.lines[1]) - 1)).toBeLessThanOrEqual(8 * 2 ** -24);
    rig.poseValidity.write(Uint32Array.of(0));
    expect((await rig.run(0)).lines).toEqual([NaN, NaN, NaN]);
  } finally {
    rig.destroy();
  }
});

it('lowers both operation modes and preserves packed vector outputs in a GPUGraph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeEpipolarFixture();
  fixture.queryPixels = Float32Array.of(3, 2);
  await checkCrossViewOperation(device, fixture);
  await checkCrossViewOperation(device, makeSeededCrossViewFixture(false));
  await checkCrossViewOperation(device, makeSeededCrossViewFixture(true));
});

async function checkCrossViewOperation(device: Device, fixture: CrossViewFixture) {
  const operation = new GPUCrossViewPointQueryOperation({
    queryCount: fixture.queryPixels.length / 2,
    firstGrid: fixture.first.grid,
    secondGrid: fixture.second.grid,
    firstDepth: {values: 'depthA', validity: fixture.first.validity ? 'maskA' : undefined},
    secondDepth: fixture.useSecondDepth ? {values: 'depthB'} : undefined,
    queryPixels: 'queries',
    parameters: 'cameraParameters',
    viewAToViewB: 'pose',
    output: {
      pixels: 'projection',
      rowStatus: 'classification',
      epipolarLines: fixture.useSecondDepth ? undefined : 'lines',
      status: {complete: 'complete', approximation: 'approximation'}
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      queries: {format: 'float32x2', values: fixture.queryPixels},
      pose: {format: 'float32', values: fixture.viewAToViewB},
      depthA: {format: 'float32', values: fixture.first.depth},
      ...(fixture.first.validity && {
        maskA: {format: 'uint32' as const, values: fixture.first.validity}
      }),
      ...(fixture.useSecondDepth && {
        depthB: {format: 'float32' as const, values: fixture.second.depth}
      }),
      cameraParameters: {format: 'float32', values: packParameters(fixture)}
    },
    operations: [operation],
    outputs: [
      'projection',
      'classification',
      'complete',
      'approximation',
      ...(fixture.useSecondDepth ? [] : ['lines'])
    ]
  });
  compareRows(
    {
      pixels: Array.from(result['projection']),
      rowStatus: Array.from(result['classification']),
      lines: fixture.useSecondDepth ? [] : Array.from(result['lines'])
    },
    fixture
  );
  expect(Array.from(result['complete'])).toEqual([1]);
  expect(Array.from(result['approximation'])).toEqual([1]);
}

it('projects with unequal intrinsics and a rotated pose, and rewrites lines on every replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeEpipolarFixture();
  const rig = makeRig(device, fixture);
  try {
    const predicted = await rig.run(1);
    compareRows(predicted, fixture);
    expect(predicted.rowStatus).toEqual([
      REFERENCE_STATUS.predicted,
      REFERENCE_STATUS.unavailable,
      REFERENCE_STATUS.outsideImage,
      REFERENCE_STATUS.outsideImage,
      REFERENCE_STATUS.unavailable
    ]);
    expect(predicted.lines.slice(12, 15).every(Number.isFinite)).toBe(true);

    fixture.viewAToViewB = IDENTITY_TRANSFORM;
    rig.transform.write(fixture.viewAToViewB);
    const pureRotation = await rig.run(1);
    compareRows(pureRotation, fixture);
    expect(pureRotation.lines).toEqual(new Array<number>(15).fill(NaN));

    fixture.viewAToViewB = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -4);
    rig.transform.write(fixture.viewAToViewB);
    const atCameraPlane = await rig.run(1);
    compareRows(atCameraPlane, fixture);
    expect(atCameraPlane.rowStatus[0]).toBe(REFERENCE_STATUS.outsideImage);

    rig.poseValidity.write(Uint32Array.of(0));
    const withheld = await rig.run(0);
    expect(withheld.rowStatus).toEqual(new Array<number>(5).fill(REFERENCE_STATUS.invalidInput));
    expect(withheld.pixels).toEqual(new Array<number>(10).fill(NaN));
    expect(withheld.lines).toEqual(new Array<number>(15).fill(NaN));

    // Reflection is orthogonal but is not a valid relative camera rotation.
    rig.poseValidity.write(Uint32Array.of(1));
    rig.transform.write(Float32Array.of(-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0));
    expect((await rig.run(0)).rowStatus).toEqual(
      new Array<number>(5).fill(REFERENCE_STATUS.invalidInput)
    );
  } finally {
    rig.destroy();
  }
});

it('withholds an epipolar line below the normal cutoff and keeps one above it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeEpipoleCutoffFixture();
  const rig = makeRig(device, fixture);
  try {
    const result = await rig.run(1);
    compareRows(result, fixture);
    expect(result.rowStatus).toEqual([REFERENCE_STATUS.predicted, REFERENCE_STATUS.predicted]);
    expect(result.lines.slice(0, 3)).toEqual([NaN, NaN, NaN]);
    expect(Math.abs(result.lines[4])).toBeCloseTo(1, 6);
  } finally {
    rig.destroy();
  }
});

it.each([
  0, 1
])('excludes the exact upper half-pixel boundary with both principal columns at %i', async principal => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeRig(device, {
    first: {
      grid: {width: 54 + principal, height: 1},
      intrinsics: {fx: 400, fy: 1, cx: principal, cy: 0},
      depth: new Float32Array(54 + principal).fill(1)
    },
    second: {
      grid: {width: 27 + principal, height: 1},
      intrinsics: {fx: 200, fy: 1, cx: principal, cy: 0},
      depth: new Float32Array(27 + principal)
    },
    useSecondDepth: false,
    queryPixels: Float32Array.of(53 + principal, 0),
    viewAToViewB: IDENTITY_TRANSFORM,
    relativeDepthTolerance: 0
  });
  try {
    const result = await rig.run(1);
    expect(result.pixels).toEqual([26.5 + principal, 0]);
    expect(result.rowStatus).toEqual([REFERENCE_STATUS.outsideImage]);
    expect(result.lines).toEqual([NaN, NaN, NaN]);
  } finally {
    rig.destroy();
  }
});

it('retains the principal-point shift at minimum normal depth and samples the shifted texel', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const minimumNormalDepth = 2 ** -126;
  const fixture: CrossViewFixture = {
    first: {
      grid: {width: 2, height: 1},
      intrinsics: {fx: 2 ** 24, fy: 1, cx: 0, cy: 0},
      depth: Float32Array.of(1, minimumNormalDepth)
    },
    second: {
      grid: {width: 3, height: 1},
      intrinsics: {fx: 2 ** 24, fy: 1, cx: 1, cy: 0},
      depth: Float32Array.of(1, 0, 1)
    },
    useSecondDepth: false,
    queryPixels: Float32Array.of(1, 0),
    viewAToViewB: IDENTITY_TRANSFORM,
    relativeDepthTolerance: 0
  };
  const predictor = makeRig(device, fixture);
  const classifier = makeRig(device, {...fixture, useSecondDepth: true});
  try {
    const prediction = await predictor.run(1);
    expect(prediction.rowStatus).toEqual([REFERENCE_STATUS.predicted]);
    expect(prediction.pixels).toEqual([2, 0]);
    const visible = await classifier.run(1);
    expect(visible.rowStatus).toEqual([REFERENCE_STATUS.visible]);
    expect(visible.pixels).toEqual([2, 0]);
    classifier.secondDepth?.write(Float32Array.of(1, 1, 0));
    const unavailable = await classifier.run(1);
    expect(unavailable.rowStatus).toEqual([REFERENCE_STATUS.unavailable]);
    expect(unavailable.pixels).toEqual([2, 0]);
  } finally {
    predictor.destroy();
    classifier.destroy();
  }
});

it('tests visibility with target Z from negative source X under a quarter turn about Y', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = makeRig(device, {
    first: {
      grid: {width: 1, height: 1},
      intrinsics: {fx: 2, fy: 1, cx: 1, cy: 0},
      depth: Float32Array.of(2)
    },
    second: {
      grid: {width: 3, height: 1},
      intrinsics: {fx: 1, fy: 1, cx: 0, cy: 0},
      depth: Float32Array.of(2, 2, 1.5)
    },
    useSecondDepth: true,
    queryPixels: Float32Array.of(0, 0),
    viewAToViewB: Float32Array.of(0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0),
    relativeDepthTolerance: 0
  });
  try {
    // R maps (-1, 0, 2) to (2, 0, 1). Only B column 2 changes on replay.
    const visible = await rig.run(1);
    expect(visible.pixels).toEqual([2, 0]);
    expect(visible.rowStatus).toEqual([REFERENCE_STATUS.visible]);
    rig.secondDepth?.write(Float32Array.of(2, 2, 0.5));
    const hidden = await rig.run(1);
    expect(hidden.pixels).toEqual([2, 0]);
    expect(hidden.rowStatus).toEqual([REFERENCE_STATUS.hidden]);
  } finally {
    rig.destroy();
  }
});

it('classifies seeded asymmetric projections and replays identical pixel and status words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSeededCrossViewFixture(true);
  const rig = makeRig(device, fixture);
  try {
    const result = await rig.run(1);
    compareRows(result, fixture);
    expect(result.rowStatus).toContain(REFERENCE_STATUS.visible);
    expect(result.rowStatus).toContain(REFERENCE_STATUS.hidden);
    expect(result.rowStatus).toContain(REFERENCE_STATUS.unavailable);
    expect(result.rowStatus).toContain(REFERENCE_STATUS.invalidInput);
    expect(await rig.run(1)).toEqual(result);
  } finally {
    rig.destroy();
  }
});

it('samples the two half-pixel borders of the largest image axis', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const image = {
    grid: {width: 4096, height: 1},
    intrinsics: {fx: 1, fy: 1, cx: 0, cy: 0},
    depth: new Float32Array(4096)
  };
  image.depth[0] = 2;
  image.depth[4095] = 1;
  const rig = makeRig(device, {
    first: image,
    second: {...image, depth: new Float32Array(4096).fill(1)},
    useSecondDepth: true,
    queryPixels: Float32Array.of(-0.5, 0, 4095.5 - 2 ** -12, 0, 4095.5, 0),
    viewAToViewB: IDENTITY_TRANSFORM,
    relativeDepthTolerance: 0
  });
  try {
    const result = await rig.run(1);
    expect(result.pixels).toEqual([-0.5, 0, 4095.5 - 2 ** -12, 0, NaN, NaN]);
    expect(result.rowStatus).toEqual([
      REFERENCE_STATUS.hidden,
      REFERENCE_STATUS.visible,
      REFERENCE_STATUS.outsideImage
    ]);
  } finally {
    rig.destroy();
  }
});

it('retains the source ray when a normal translation cancels the principal point at minimum depth', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const depthFloor = 2 ** -126;
  const rig = makeRig(device, {
    first: {
      grid: {width: 2, height: 1},
      intrinsics: {fx: 2 ** 24, fy: 1, cx: 0, cy: 0},
      depth: Float32Array.of(depthFloor, depthFloor)
    },
    second: {
      grid: {width: 2, height: 1},
      intrinsics: {fx: 2 ** 24, fy: 1, cx: -(2 ** 24), cy: 0},
      depth: Float32Array.of(0, depthFloor)
    },
    useSecondDepth: true,
    queryPixels: Float32Array.of(1, 0),
    viewAToViewB: Float32Array.of(1, 0, 0, depthFloor, 0, 1, 0, 0, 0, 0, 1, 0),
    relativeDepthTolerance: 0
  });
  try {
    // fx * tx / z exactly cancels cxB. The source ray contributes one column.
    const visible = await rig.run(1);
    expect(visible.pixels).toEqual([1, 0]);
    expect(visible.rowStatus).toEqual([REFERENCE_STATUS.visible]);
    rig.secondDepth?.write(Float32Array.of(depthFloor, 0));
    const missing = await rig.run(1);
    expect(missing.pixels).toEqual([1, 0]);
    expect(missing.rowStatus).toEqual([REFERENCE_STATUS.unavailable]);
  } finally {
    rig.destroy();
  }
});
