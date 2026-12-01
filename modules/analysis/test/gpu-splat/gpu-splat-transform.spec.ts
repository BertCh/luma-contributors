// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatFrame,
  GPUSplatSelection,
  GPUSplatTransform,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  getGPUSplatCameraParameterValues,
  getGPUSplatSelectionParameterValues,
  getGPUSplatTransformParameterValues,
  getSplatCovarianceValues
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-transform-oracle.json';
import {
  makeSplatTransformRotationView,
  packBaselineSplatTransformRotation
} from './gpu-splat-transform-test-utils';

const IDENTITY = [1, 0, 0, 0] as const;
const NO_TRANSLATION = [0, 0, 0] as const;
// Absolute tolerance for coordinates, scales, and unit quaternion components near unity.
const ABSOLUTE_TOLERANCE = 1e-5;
// Relative Frobenius error for covariance, including entries whose expected value is zero.
const COVARIANCE_RELATIVE_TOLERANCE = 1e-5;

function expectClose(actual: readonly number[], expected: readonly number[], label: string) {
  expect(actual.length, label).toBe(expected.length);
  actual.forEach((value, index) => {
    const message = `${label} word ${index}: got ${value}, expected ${expected[index]}`;
    expect(Number.isFinite(value), message).toBe(true);
    expect(Math.abs(value - expected[index]), message).toBeLessThanOrEqual(ABSOLUTE_TOLERANCE);
  });
}

function makeScene(
  fixture: ReturnType<typeof makeSpatialFixture>,
  data: Pick<typeof oracle, 'positions' | 'scales' | 'rotations' | 'opacities' | 'mask'>
) {
  const positions = fixture.view('float32x3', new Float32Array(data.positions), 4);
  const scales = fixture.view('float32x3', new Float32Array(data.scales), 8);
  const rotations = makeSplatTransformRotationView(fixture, data.rotations, 12);
  const opacities = fixture.view('float32', new Float32Array(data.opacities));
  const mask = fixture.view('uint32', new Uint32Array(data.mask));
  return {
    scene: {
      positions: positions.view,
      scales: scales.view,
      rotations: rotations.view,
      opacities: opacities.view,
      mask: mask.view
    },
    positions,
    rotations,
    opacities,
    mask
  };
}

function makeOutput(fixture: ReturnType<typeof makeSpatialFixture>, rowCount: number) {
  const positions = fixture.view('float32x3', new Float32Array(rowCount * 3).fill(NaN), 4);
  const scales = fixture.view('float32x3', new Float32Array(rowCount * 3).fill(NaN), 8);
  const rotations = makeSplatTransformRotationView(fixture, Array(rowCount * 4).fill(NaN), 12);
  const invalid = fixture.view('uint32', new Uint32Array([0xffffffff]));
  return {
    output: {
      positions: positions.view,
      scales: scales.view,
      rotations: rotations.view,
      status: {invalidCount: invalid.view}
    },
    read: () =>
      Promise.all([
        readFloats(positions.buffer, 4),
        readFloats(scales.buffer, 8),
        readFloats(rotations.buffer, 12)
      ]),
    readInvalid: () => readIntegers(invalid.buffer),
    readPositionWords: () => readIntegers(positions.buffer, 4)
  };
}

it('rotates a quarter turn, transforms covariance and inverts the similarity including antipodal quaternions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const quarterTurn = [Math.SQRT1_2, 0, 0, Math.SQRT1_2] as const;
    const halfTurn = [0, 1, 0, 0] as const;
    const source = makeScene(fixture, {
      positions: [1, 0, 0, 0, 2, -1, 0, 2, -1, 0, 2, -1, 0, 2, -1],
      scales: [1, 2, 3, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4],
      rotations: [...IDENTITY, 2, 3, 4, 5, -2, -3, -4, -5, ...halfTurn, 0, -1, 0, 0],
      opacities: [1, 0.5, 0.5, 0.5, 0.5],
      mask: [1, 1, 1, 1, 1]
    });
    const forwardParameters = fixture.view(
      'float32',
      getGPUSplatTransformParameterValues({
        rotation: quarterTurn,
        scale: 2,
        translation: [1, 2, 3]
      }),
      4
    );
    const inverseParameters = fixture.view(
      'float32',
      getGPUSplatTransformParameterValues({
        rotation: [Math.SQRT1_2, 0, 0, -Math.SQRT1_2],
        scale: 0.5,
        translation: [-1, 0.5, -1.5]
      })
    );
    const forward = makeOutput(fixture, 5);
    const inverse = makeOutput(fixture, 5);
    fixture.graph.add(
      new GPUSplatTransform({
        id: 'forward',
        scene: source.scene,
        parameters: forwardParameters.view,
        output: forward.output
      })
    );
    fixture.graph.add(
      new GPUSplatTransform({
        id: 'inverse',
        scene: {
          ...source.scene,
          positions: forward.output.positions,
          scales: forward.output.scales,
          rotations: forward.output.rotations
        },
        parameters: inverseParameters.view,
        output: inverse.output
      })
    );
    await fixture.run();
    const [positions, scales, rotations] = await forward.read();
    // A transposed rotation or translation scaled before addition maps this point elsewhere.
    expectClose(
      positions.slice(0, 3),
      [1, 4, 3],
      'quarter turn of (1, 0, 0), then scale and translation'
    );
    expectClose(
      [(positions[0] - 1) / 2, (positions[1] - 2) / 2, (positions[2] - 3) / 2],
      [0, 1, 0],
      'quarter-turn unit point'
    );
    expectClose(
      rotations.slice(4, 8),
      rotations.slice(8, 12),
      'q and −q after noncommuting rotation'
    );
    expectClose(rotations.slice(12, 16), rotations.slice(16, 20), 'canonical sign for w = 0');
    const covariance = getSplatCovarianceValues(
      [scales[3], scales[4], scales[5]],
      [rotations[4], rotations[5], rotations[6], rotations[7]]
    );
    const original = getSplatCovarianceValues([2, 3, 4], [2, 3, 4, 5]);
    // Quarter turn maps x′ = −y, y′ = x, z′ = z, and a scale of 2 quadruples covariance.
    const expectedCovariance = [
      original[4],
      -original[3],
      -original[5],
      -original[1],
      original[0],
      original[2],
      -original[7],
      original[6],
      original[8]
    ].map(value => value * 4);
    const relativeError =
      Math.hypot(...covariance.map((value, index) => value - expectedCovariance[index])) /
      Math.hypot(...expectedCovariance);
    expect(
      Number.isFinite(relativeError),
      `covariance got ${covariance}, expected ${expectedCovariance}`
    ).toBe(true);
    expect(
      relativeError,
      `covariance got ${covariance}, expected ${expectedCovariance}`
    ).toBeLessThanOrEqual(COVARIANCE_RELATIVE_TOLERANCE);
    const [restoredPositions, restoredScales, restoredRotations] = await inverse.read();
    expectClose(
      restoredPositions,
      [1, 0, 0, 0, 2, -1, 0, 2, -1, 0, 2, -1, 0, 2, -1],
      'inverse centres'
    );
    expectClose(restoredScales, [1, 2, 3, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4], 'inverse scales');
    const length = Math.hypot(2, 3, 4, 5);
    const unit = [2, 3, 4, 5].map(value => value / length);
    expectClose(
      restoredRotations,
      [...IDENTITY, ...unit, ...unit, ...halfTurn, ...halfTurn],
      'inverse orientations'
    );
    expect(await forward.readInvalid()).toEqual([0]);
    expect(await inverse.readInvalid()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('matches the independent SciPy float64 similarity and replays parameters, validity and masks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = oracle.opacities.length;
    const source = makeScene(fixture, oracle);
    const {rotation, scale, translation} = oracle.transform.settings;
    const parameters = fixture.view(
      'float32',
      getGPUSplatTransformParameterValues({
        rotation: [rotation[0], rotation[1], rotation[2], rotation[3]],
        scale,
        translation: [translation[0], translation[1], translation[2]]
      }),
      4
    );
    const result = makeOutput(fixture, rowCount);
    fixture.graph.add(
      new GPUSplatTransform({
        scene: source.scene,
        parameters: parameters.view,
        output: result.output
      })
    );
    await fixture.run();
    const [positions, scales, rotations] = await result.read();
    expectClose(positions, oracle.transform.positions, 'SciPy centres');
    expectClose(scales, oracle.transform.scales, 'SciPy scales');
    expectClose(rotations, oracle.transform.rotations, 'SciPy quaternions');
    expect(await result.readInvalid()).toEqual([0]);

    // Row 0 is both masked and invalid, row 1 is invalid only, and row 2 is newly masked.
    const replayPositions = new Float32Array(oracle.positions);
    new Uint32Array(replayPositions.buffer)[0] = 0x7fc01234;
    source.positions.buffer.write(replayPositions, 4);
    const replayOpacities = new Float32Array(oracle.opacities);
    replayOpacities[1] = 2;
    source.opacities.buffer.write(replayOpacities);
    const replayMask = new Uint32Array(oracle.mask);
    replayMask[2] = 0;
    source.mask.buffer.write(replayMask);
    parameters.buffer.write(
      getGPUSplatTransformParameterValues({rotation: IDENTITY, scale: 1, translation: [10, 0, 0]}),
      4
    );
    await fixture.run();
    const [replayedPositions, replayedScales, replayedRotations] = await result.read();
    const expectedPositions = oracle.positions.map((value, index) => {
      const row = Math.floor(index / 3);
      return row !== 1 && replayMask[row] && index % 3 === 0 ? value + 10 : value;
    });
    expect(
      Number.isNaN(replayedPositions[0]),
      `invalid row retained its NaN, got ${replayedPositions[0]}`
    ).toBe(true);
    expect((await result.readPositionWords())[0], 'invalid row NaN payload').toBe(0x7fc01234);
    expectClose(replayedPositions.slice(1), expectedPositions.slice(1), 'replay centres');
    expectClose(replayedScales, oracle.scales, 'replay scales');
    const expectedRotations = Array.from({length: rowCount}, (_, row) => {
      const sourceRotation = oracle.rotations.slice(4 * row, 4 * row + 4);
      if (row === 1 || replayMask[row] === 0) return sourceRotation;
      const norm = Math.hypot(...sourceRotation);
      const sign = sourceRotation[0] < 0 ? -1 : 1;
      return sourceRotation.map(component => (sign * component) / norm);
    }).flat();
    expectClose(replayedRotations, expectedRotations, 'replay orientations including pass-through');
    expect(await result.readInvalid()).toEqual([1]);

    source.positions.buffer.write(new Float32Array(oracle.positions), 4);
    source.opacities.buffer.write(new Float32Array(oracle.opacities));
    parameters.buffer.write(
      getGPUSplatTransformParameterValues({
        rotation: IDENTITY,
        scale: 1,
        translation: NO_TRANSLATION
      }),
      4
    );
    await fixture.run();
    expect(await result.readInvalid()).toEqual([0]);
    expectClose(
      (await result.read())[0],
      oracle.positions,
      'replay clears stale status and rewrites centres'
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves a raw subnormal quaternion and shrinks near-limit coordinates before rotating them', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const coordinate = Math.fround(3e38);
    const source = makeScene(fixture, {
      positions: [coordinate, coordinate, 0],
      scales: [1, 1, 1],
      rotations: [...IDENTITY],
      opacities: [0.5],
      mask: [1]
    });
    // The sole nonzero word is the smallest float32 subnormal, in the x component.
    source.rotations.buffer.write(new Uint32Array([0, 1, 0, 0]), 12);
    const parameters = fixture.view(
      'float32',
      getGPUSplatTransformParameterValues({
        rotation: IDENTITY,
        scale: 1,
        translation: NO_TRANSLATION
      })
    );
    const result = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatTransform({
        scene: source.scene,
        parameters: parameters.view,
        output: result.output
      })
    );
    await fixture.run();
    expect((await result.read())[2], 'x half-turn from raw subnormal [0, 1, 0, 0]').toEqual([
      0, 1, 0, 0
    ]);
    expect(await result.readInvalid()).toEqual([0]);

    parameters.buffer.write(
      getGPUSplatTransformParameterValues({
        rotation: [Math.cos(Math.PI / 8), 0, 0, Math.sin(Math.PI / 8)],
        scale: 0.25,
        translation: NO_TRANSLATION
      })
    );
    await fixture.run();
    const [positions] = await result.read();
    // The unscaled rotated y would overflow float32. Tolerance is relative to the expected y.
    const expectedY = Math.SQRT2 * coordinate * 0.25;
    const relativeTolerance = 1e-6;
    const message = `shrinking 45° turn: got ${positions}, expected [0, ${expectedY}, 0]`;
    expect(positions.every(Number.isFinite), message).toBe(true);
    expect(Math.abs(positions[1] / expectedY - 1), message).toBeLessThanOrEqual(relativeTolerance);
    expect(Math.abs(positions[0] / expectedY), message).toBeLessThanOrEqual(relativeTolerance);
    expect(positions[2], message).toBe(0);
    expect(await result.readInvalid()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('agrees with Frame and Selection on a masked zero scale across replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = makeScene(fixture, {
      positions: [0, 0, 2],
      scales: [0, 1, 1],
      rotations: [...IDENTITY],
      opacities: [1],
      mask: [0]
    });
    const transformed = makeOutput(fixture, 1);
    const similarity = getGPUSplatTransformParameterValues({
      rotation: IDENTITY,
      scale: 2,
      translation: [1, 0, 0]
    });
    fixture.graph.add(
      new GPUSplatTransform({
        scene: source.scene,
        parameters: fixture.view('float32', similarity).view,
        output: transformed.output
      })
    );
    const {positions, scales, rotations} = transformed.output;
    const scene = {...source.scene, positions, scales, rotations};
    const selectionMask = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const selectedCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const selectionInvalid = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatSelection({
        scene,
        criteria: {},
        parameters: fixture.view('uint32', getGPUSplatSelectionParameterValues({}, {})).view,
        output: {
          mask: selectionMask.view,
          status: {keptCount: selectedCount.view, invalidCount: selectionInvalid.view}
        }
      })
    );
    const frameInvalid = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const frameCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const cameraParameters = getGPUSplatCameraParameterValues({
      kind: 'orthographic',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [0.5, 0.5],
      near: 0,
      far: 4
    });
    fixture.graph.add(
      new GPUSplatFrame({
        scene,
        width: 1,
        height: 1,
        cameraKind: 'orthographic',
        cameraParameters: fixture.view('float32', cameraParameters).view,
        output: {
          records: fixture.view('float32', new Float32Array(GPU_SPLAT_FRAME_RECORD_STRIDE)).view,
          tileOffsets: fixture.view('uint32', new Uint32Array(2)).view,
          sceneRows: fixture.view('uint32', new Uint32Array(1)).view,
          status: {
            count: frameCount.view,
            requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
            overflow: fixture.view('uint32', new Uint32Array(1)).view,
            invalidCount: frameInvalid.view
          }
        }
      })
    );
    for (const mask of [0, 7, 0]) {
      source.mask.buffer.write(new Uint32Array([mask]));
      await fixture.run();
      expect(await transformed.read()).toEqual([[0, 0, 2], [0, 1, 1], [...IDENTITY]]);
      const expectedInvalid = [Number(mask !== 0)];
      expect(await transformed.readInvalid(), 'Transform invalidCount').toEqual(expectedInvalid);
      expect(await readIntegers(selectionInvalid.buffer), 'Selection invalidCount').toEqual(
        expectedInvalid
      );
      expect(await readIntegers(frameInvalid.buffer), 'Frame invalidCount').toEqual(
        expectedInvalid
      );
      expect(await readIntegers(selectionMask.buffer)).toEqual([0]);
      expect(await readIntegers(selectedCount.buffer)).toEqual([0]);
      expect(await readIntegers(frameCount.buffer)).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 0, 0, 1], positionWords: [8]},
  {rotation: [2, 3, 2, 3], positionWords: [4]},
  {rotation: [1, 2, 3, 5], positionWords: [0, 1, 2, 3, 4, 5, 6, 7, 8]}
] as const)('keeps the unaffected position words bit for bit for $rotation', async ({
  rotation,
  positionWords
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = makeScene(fixture, {
      positions: [1, 0, 0, 0, 1, 0, 0, 0, 1],
      scales: [1, 2, 3, 1, 2, 3, 1, 2, 3],
      rotations: [...IDENTITY, ...IDENTITY, ...IDENTITY],
      opacities: [1, 1, 1],
      mask: [1, 1, 1]
    });
    const actual = makeOutput(fixture, 3);
    const baseline = makeOutput(fixture, 3);
    const parameters = getGPUSplatTransformParameterValues({
      rotation,
      scale: 1,
      translation: NO_TRANSLATION
    });
    const baselineParameters = new Float32Array([
      ...packBaselineSplatTransformRotation(rotation),
      1,
      ...NO_TRANSLATION
    ]);
    for (const [id, values, result] of [
      ['current-rotation', parameters, actual],
      ['baseline-packed-rotation', baselineParameters, baseline]
    ] as const) {
      fixture.graph.add(
        new GPUSplatTransform({
          id,
          scene: source.scene,
          parameters: fixture.view('float32', values).view,
          output: result.output
        })
      );
    }
    await fixture.run();
    const [actualWords, baselineWords] = await Promise.all([
      actual.readPositionWords(),
      baseline.readPositionWords()
    ]);
    // Use the same GPU path for both packs so contraction can't change the baseline.
    // The shared covariance probe compares the unchanged lanes with the original expression.
    for (const word of positionWords) {
      expect(actualWords[word], `position word ${word} for [${rotation}]`).toBe(
        baselineWords[word]
      );
    }
    expect(await actual.readInvalid()).toEqual([0]);
    expect(await baseline.readInvalid()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], axisIndex: 2},
  {rotation: [1, 7, 5, 5], axisIndex: 0}
] as const)('preserves the exact zero rotation diagonal for $rotation', async ({
  rotation,
  axisIndex
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const position = [0, 0, 0];
    const scales = [2, 2, 2];
    position[axisIndex] = 4096;
    scales[axisIndex] = 2 ** -30;
    const source = makeScene(fixture, {
      positions: position,
      scales,
      rotations: [...IDENTITY],
      opacities: [1],
      mask: [1]
    });
    const result = makeOutput(fixture, 1);
    const parameters = getGPUSplatTransformParameterValues({
      rotation,
      scale: 1,
      translation: NO_TRANSLATION
    });
    fixture.graph.add(
      new GPUSplatTransform({
        scene: source.scene,
        parameters: fixture.view('float32', parameters).view,
        output: result.output
      })
    );
    await fixture.run();
    const [positions, outputScales] = await result.read();
    // 1² + 7² = 5² + 5². Normalizing first can erase this exact cancellation.
    expect(Math.abs(positions[axisIndex]), `transformed position ${positions}`).toBe(0);
    expect(outputScales).toEqual(scales);
    expect(await result.readInvalid()).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
