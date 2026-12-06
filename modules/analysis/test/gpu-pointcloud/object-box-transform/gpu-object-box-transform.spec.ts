// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPU_POSE_RECORD_LAYOUT} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  getGPUObjectBoxTransformParameterValues,
  GPU_OBJECT_BOX_TRANSFORM_FLAGS as TRANSFORM_FLAGS,
  GPUObjectBoxTransform
} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {
  GPU_OBJECT_BOX_FLAGS as BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT as BOX
} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  DOUBLE_X_POSE,
  IDENTITY_POSE,
  makeBox,
  makeMergeFixture,
  makeSeededTransformPairs,
  makeTransformFixture,
  makeWeightedCenterFixture,
  TRANSLATED_QUARTER_TURN
} from './object-box-transform-fixtures';
import {
  mergeReferenceBoxes,
  packReferenceBoxes,
  transformReferenceBoxes,
  unpackReferenceBoxes,
  type ReferenceBox
} from './object-box-transform-reference';

const BYTE_OFFSET = 4;
const SENTINEL = 0x12345678;
const GEOMETRY_TOLERANCE = 3e-5;

function expectBox(actual: ReferenceBox, expected: ReferenceBox) {
  for (const field of ['center', 'size', 'up'] as const) {
    expected[field].forEach((coordinate, axis) => {
      if (Number.isNaN(coordinate)) {
        expect(actual[field][axis], `${field}[${axis}]`).toBeNaN();
      } else {
        expect(Math.abs(actual[field][axis] - coordinate), `${field}[${axis}]`).toBeLessThan(
          GEOMETRY_TOLERANCE
        );
      }
    });
  }
  if (Number.isNaN(expected.yaw)) {
    expect(actual.yaw).toBeNaN();
  } else {
    expect(actual.yaw).toBeGreaterThanOrEqual(Math.fround(-Math.PI / 2));
    expect(actual.yaw).toBeLessThan(Math.fround(Math.PI / 2));
    // The canonical axial representation can straddle its wrap at a perpendicular heading.
    expect(Math.abs(Math.sin(actual.yaw - expected.yaw))).toBeLessThan(GEOMETRY_TOLERANCE);
  }
  for (const field of [
    'supportPixelCount',
    'status',
    'confidence',
    'classId',
    'objectId',
    'flags'
  ] as const) {
    expect(actual[field], field).toBe(expected[field]);
  }
}

it('transforms indexed poses and replays poses, flags and tolerance on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeTransformFixture();
  try {
    const inputBoxes = fixture.view('uint32', scene.boxes, BYTE_OFFSET);
    const poses = fixture.view('float32', scene.poses, BYTE_OFFSET);
    const poseIndices = fixture.view('uint32', scene.poseIndices, BYTE_OFFSET);
    const parameterValues = getGPUObjectBoxTransformParameterValues();
    const parameters = fixture.view('float32', parameterValues, BYTE_OFFSET);
    const outputBoxes = fixture.view(
      'uint32',
      new Uint32Array(scene.boxes.length + 2).fill(SENTINEL),
      BYTE_OFFSET
    );
    fixture.graph.add(
      new GPUObjectBoxTransform({
        boxes: inputBoxes.view,
        sourceToTarget: poses.view,
        poseIndices: poseIndices.view,
        objectCount: scene.objectCount,
        parameters: parameters.view,
        output: {boxes: outputBoxes.view}
      })
    );
    const input = unpackReferenceBoxes(scene.boxes);
    const check = async () => {
      const expected = transformReferenceBoxes(
        input,
        scene.poses,
        scene.poseIndices,
        parameterValues[0]
      );
      const words = Uint32Array.from(await readIntegers(outputBoxes.buffer, BYTE_OFFSET));
      const actual = unpackReferenceBoxes(words);
      actual.forEach((box, index) => expectBox(box, expected[index]));
      expect(Array.from(words.slice(scene.boxes.length))).toEqual([SENTINEL, SENTINEL]);
      return actual;
    };
    await fixture.run();
    const initial = await check();
    expect(initial[0].yaw).toBeCloseTo(-Math.PI / 4, 5);
    expect(initial[2].flags & TRANSFORM_FLAGS.nonRigidTransform).toBe(0);
    expect(initial[10]).toMatchObject({
      center: [NaN, NaN, NaN],
      yaw: NaN,
      flags: TRANSFORM_FLAGS.nonRigidTransform | TRANSFORM_FLAGS.invalidPose
    });
    expect(initial[11].flags).toBe(TRANSFORM_FLAGS.nonRigidTransform);
    expect(initial[12].flags).toBe(TRANSFORM_FLAGS.nonRigidTransform);
    expect(initial[13].flags).toBe(0);

    parameterValues.set(getGPUObjectBoxTransformParameterValues({rigidityTolerance: 0.0001}));
    parameters.buffer.write(parameterValues, BYTE_OFFSET);
    scene.poseIndices[5] = 1; // A previously invalid row now uses the translated rotation.
    poseIndices.buffer.write(scene.poseIndices, BYTE_OFFSET);
    scene.poses[GPU_POSE_RECORD_LAYOUT.wordCount + GPU_POSE_RECORD_LAYOUT.translationX] = 11;
    poses.buffer.write(scene.poses, BYTE_OFFSET);
    await fixture.run();
    const strict = await check();
    expect(strict[2].flags & TRANSFORM_FLAGS.nonRigidTransform).toBe(
      TRANSFORM_FLAGS.nonRigidTransform
    );
    expect(strict[5].center).toEqual([9, 21, 33]);
    expect(strict[5].flags).toBe(0);

    parameterValues[0] = 0;
    parameters.buffer.write(parameterValues, BYTE_OFFSET);
    await fixture.run();
    const rejected = await check();
    expect(rejected[13]).toMatchObject({
      center: [NaN, NaN, NaN],
      flags: BOX_FLAGS.invalidParameters
    });

    parameterValues[0] = NaN;
    parameters.buffer.write(parameterValues, BYTE_OFFSET);
    await fixture.run();
    await check();
  } finally {
    fixture.destroy();
  }
});

function createMergeOutput(fixture: ReturnType<typeof makeSpatialFixture>, capacity: number) {
  const boxes = fixture.view(
    'uint32',
    new Uint32Array(capacity * BOX.strideWords + 2).fill(SENTINEL),
    BYTE_OFFSET
  );
  const sourceRows = fixture.view(
    'uint32',
    new Uint32Array(capacity + 1).fill(SENTINEL),
    BYTE_OFFSET
  );
  const scalar = () => fixture.view('uint32', new Uint32Array([SENTINEL]), BYTE_OFFSET);
  const count = scalar();
  const requiredCount = scalar();
  const overflow = scalar();
  const approximation = scalar();
  const output = {
    boxes: boxes.view,
    sourceRows: sourceRows.view,
    status: {
      count: count.view,
      requiredCount: requiredCount.view,
      overflow: overflow.view,
      approximation: approximation.view
    }
  };
  const read = async () => {
    const [words, source, countWords, required, overflowWords, approximationWords] =
      await Promise.all(
        [boxes, sourceRows, count, requiredCount, overflow, approximation].map(port =>
          readIntegers(port.buffer, BYTE_OFFSET)
        )
      );
    return {
      words,
      source,
      count: countWords[0],
      requiredCount: required[0],
      overflow: overflowWords[0],
      approximation: approximationWords[0]
    };
  };
  return {output, read};
}

it('compacts equal IDs, encloses all members, publishes capacity loss and resets merge status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const scene = makeMergeFixture();
  try {
    const boxes = fixture.view('uint32', scene.boxes, BYTE_OFFSET);
    const poses = fixture.view('float32', scene.poses, BYTE_OFFSET);
    const poseIndices = fixture.view('uint32', scene.poseIndices, BYTE_OFFSET);
    const sharedPose = fixture.view('float32', IDENTITY_POSE, BYTE_OFFSET);
    const full = createMergeOutput(fixture, scene.objectCount);
    const small = createMergeOutput(fixture, 2);
    const props = {boxes: boxes.view, objectCount: scene.objectCount, merge: true};
    fixture.graph.add(
      new GPUObjectBoxTransform({
        ...props,
        id: 'box-merge-full',
        sourceToTarget: poses.view,
        poseIndices: poseIndices.view,
        output: full.output
      })
    );
    fixture.graph.add(
      new GPUObjectBoxTransform({
        ...props,
        id: 'box-merge-small',
        sourceToTarget: sharedPose.view,
        output: small.output
      })
    );

    const check = async (port: typeof full, capacity: number) => {
      const input = unpackReferenceBoxes(scene.boxes);
      const transformed =
        port === full
          ? transformReferenceBoxes(input, scene.poses, scene.poseIndices)
          : transformReferenceBoxes(input, IDENTITY_POSE);
      const expected = mergeReferenceBoxes(transformed, capacity);
      const actual = await port.read();
      expect(actual).toMatchObject({
        count: expected.count,
        requiredCount: expected.requiredCount,
        overflow: expected.overflow,
        approximation: expected.approximation
      });
      expect(actual.source.slice(0, expected.count)).toEqual(expected.sourceRows);
      const records = unpackReferenceBoxes(
        Uint32Array.from(actual.words.slice(0, expected.count * BOX.strideWords))
      );
      records.forEach((box, index) => expectBox(box, expected.boxes[index]));
      expect(actual.source.slice(expected.count)).toEqual(
        new Array(capacity + 1 - expected.count).fill(SENTINEL)
      );
      expect(actual.words.slice(expected.count * BOX.strideWords)).toEqual(
        new Array((capacity - expected.count) * BOX.strideWords + 2).fill(SENTINEL)
      );
      return records;
    };

    await fixture.run();
    const initial = await check(full, scene.objectCount);
    expect(initial[0].flags).toBe(
      TRANSFORM_FLAGS.mergedApproximation | BOX_FLAGS.touchesImageBorder
    );
    expect(initial[5]).toMatchObject({
      center: [NaN, NaN, NaN],
      yaw: NaN,
      flags: TRANSFORM_FLAGS.nonRigidTransform | TRANSFORM_FLAGS.invalidPose
    });
    await check(small, 2);
    scene.boxes[BOX.strideWords + BOX.supportPixelCount] = 0xffffffff;
    scene.boxes[4 * BOX.strideWords + BOX.supportPixelCount] = 1;
    boxes.buffer.write(scene.boxes, BYTE_OFFSET);
    await fixture.run();
    const saturated = await check(full, scene.objectCount);
    expect(saturated[1].supportPixelCount).toBe(0xffffffff);
    expect(saturated[1].flags & TRANSFORM_FLAGS.supportCountSaturated).toBe(
      TRANSFORM_FLAGS.supportCountSaturated
    );

    scene.boxes[2 * BOX.strideWords + BOX.objectId] = 12;
    scene.boxes[2 * BOX.strideWords + BOX.flags] = BOX_FLAGS.touchesImageBorder;
    scene.boxes[4 * BOX.strideWords + BOX.objectId] = 15;
    boxes.buffer.write(scene.boxes, BYTE_OFFSET);
    await fixture.run();
    await check(full, scene.objectCount);
    await check(small, 2);
  } finally {
    fixture.destroy();
  }
});

it('applies a shared nonidentity pose and refreshes overflow and approximation on a one-box destination', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const source = packReferenceBoxes([
    makeBox({objectId: 1}),
    makeBox({center: [2, 2, 3], objectId: 2}),
    makeBox({center: [3, 2, 3], objectId: 2, flags: BOX_FLAGS.approximation})
  ]);
  try {
    const boxes = fixture.view('uint32', source, BYTE_OFFSET);
    const pose = fixture.view('float32', TRANSLATED_QUARTER_TURN, BYTE_OFFSET);
    const destination = createMergeOutput(fixture, 1);
    fixture.graph.add(
      new GPUObjectBoxTransform({
        boxes: boxes.view,
        sourceToTarget: pose.view,
        objectCount: 3,
        merge: true,
        output: destination.output
      })
    );
    const check = async (currentPose: Float32Array) => {
      const actual = await destination.read();
      const expected = mergeReferenceBoxes(
        transformReferenceBoxes(unpackReferenceBoxes(source), currentPose),
        1
      );
      const [record] = unpackReferenceBoxes(Uint32Array.from(actual.words));
      expectBox(record, expected.boxes[0]);
      return {record, actual};
    };

    await fixture.run();
    const exact = await check(TRANSLATED_QUARTER_TURN);
    expect(exact.record).toMatchObject({center: [8, 21, 33], flags: 0});
    expect(exact.actual).toMatchObject({count: 1, requiredCount: 2, overflow: 1, approximation: 0});

    source[BOX.flags] = BOX_FLAGS.approximation;
    boxes.buffer.write(source, BYTE_OFFSET);
    await fixture.run();
    const inherited = await check(TRANSLATED_QUARTER_TURN);
    expect(inherited.record.flags).toBe(BOX_FLAGS.approximation);
    expect(inherited.actual.approximation).toBe(1);

    source[BOX.flags] = 0;
    source[2 * BOX.strideWords + BOX.objectId] = 3;
    boxes.buffer.write(source, BYTE_OFFSET);
    pose.buffer.write(DOUBLE_X_POSE, BYTE_OFFSET);
    await fixture.run();
    const nonRigid = await check(DOUBLE_X_POSE);
    expect(nonRigid.record).toMatchObject({
      center: [2, 2, 3],
      flags: TRANSFORM_FLAGS.nonRigidTransform
    });
    expect(nonRigid.actual).toMatchObject({
      count: 1,
      requiredCount: 3,
      overflow: 1,
      approximation: 1
    });

    source[BOX.strideWords + BOX.objectId] = 1;
    source[2 * BOX.strideWords + BOX.objectId] = 1;
    boxes.buffer.write(source, BYTE_OFFSET);
    pose.buffer.write(TRANSLATED_QUARTER_TURN, BYTE_OFFSET);
    await fixture.run();
    const fused = await check(TRANSLATED_QUARTER_TURN);
    expect(fused.record).toMatchObject({
      center: [8, 22, 33],
      flags: TRANSFORM_FLAGS.mergedApproximation
    });
    expect(fused.actual).toMatchObject({count: 1, requiredCount: 1, overflow: 0, approximation: 1});
  } finally {
    fixture.destroy();
  }
});

it('keeps the representable positive-support center when a distant row supplies the axes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const source = makeWeightedCenterFixture();
  try {
    const boxes = fixture.view('uint32', source.boxes, BYTE_OFFSET);
    const pose = fixture.view('float32', IDENTITY_POSE, BYTE_OFFSET);
    const destination = createMergeOutput(fixture, 2);
    fixture.graph.add(
      new GPUObjectBoxTransform({
        boxes: boxes.view,
        sourceToTarget: pose.view,
        objectCount: source.objectCount,
        merge: true,
        output: destination.output
      })
    );
    await fixture.run();
    const actual = await destination.read();
    const records = unpackReferenceBoxes(Uint32Array.from(actual.words));
    expect(actual.source.slice(0, 2)).toEqual([0, 2]);
    expect(records.map(box => box.center)).toEqual([
      [2 ** -10, 0, 0],
      [2 ** -10, 0, 0]
    ]);
    expect(records.map(box => box.supportPixelCount)).toEqual([1, 1]);
    expect(actual).toMatchObject({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      approximation: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('includes the last legal merge member and preserves a representable mean after reordering', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const cube = (horizontal: number, objectId: number) =>
    makeBox({
      center: [horizontal, 0, 4],
      size: [2, 2, 2],
      supportPixelCount: 1,
      yaw: 0,
      objectId
    });
  const rows = Array.from({length: 256}, (_, row) => cube(row === 255 ? 256 : 0, 7));
  const source = fixture.view('uint32', packReferenceBoxes(rows), BYTE_OFFSET);
  const pose = fixture.view('float32', IDENTITY_POSE, BYTE_OFFSET);
  const destination = createMergeOutput(fixture, 1);
  try {
    fixture.graph.add(
      new GPUObjectBoxTransform({
        boxes: source.view,
        sourceToTarget: pose.view,
        objectCount: rows.length,
        merge: true,
        output: destination.output
      })
    );
    await fixture.run();
    const full = await destination.read();
    expect(full).toMatchObject({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      approximation: 1
    });
    const [box] = unpackReferenceBoxes(Uint32Array.from(full.words));
    // The centroid is 256 / 256 and the furthest face is at 257.
    expect(box).toMatchObject({
      supportPixelCount: 256,
      center: [1, 0, 4],
      size: [512, 2, 2]
    });
    const positive = cube(1, 7);
    const negative = cube(-1 + 2 ** -24, 7);
    // Distinct IDs make the unused rows overflow rather than contribute support to ID 7.
    const tail = rows.slice(2).map((row, index) => ({...row, objectId: index + 8}));
    for (const pair of [
      [positive, negative],
      [negative, positive],
      [positive, negative]
    ]) {
      source.buffer.write(packReferenceBoxes([...pair, ...tail]), BYTE_OFFSET);
      await fixture.run();
      const result = await destination.read();
      expect(result).toMatchObject({
        count: 1,
        requiredCount: 255,
        overflow: 1,
        approximation: 1
      });
      expect(result.source).toEqual([0, SENTINEL]);
      expect(result.words.slice(BOX.strideWords)).toEqual([SENTINEL, SENTINEL]);
      const [merged] = unpackReferenceBoxes(Uint32Array.from(result.words));
      expect(merged.supportPixelCount).toBe(2);
      expect(merged.center).toEqual([2 ** -25, 0, 4]);
    }
    const distant = cube(65536, 7);
    const near = {...cube(1, 7), supportPixelCount: 511};
    // The physical weighted center is (65536 + 511) / 512, exact in binary32.
    const expectedWord = new Uint32Array(Float32Array.of(128.998046875).buffer)[0];
    for (const pair of [
      [distant, near],
      [near, distant]
    ]) {
      source.buffer.write(packReferenceBoxes([...pair, ...tail]), BYTE_OFFSET);
      await fixture.run();
      const result = await destination.read();
      expect(result.words[BOX.center]).toBe(expectedWord);
      expect(result.words[BOX.supportPixelCount]).toBe(512);
    }
  } finally {
    fixture.destroy();
  }
});

it('checks transformed and fused outputs for 24 seeded weighted pairs with one shared pose', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const {boxes, expected, fused} = makeSeededTransformPairs();
  const packed = packReferenceBoxes(boxes);
  const source = fixture.view('uint32', packed, BYTE_OFFSET);
  const parameters = fixture.view('float32', TRANSLATED_QUARTER_TURN, BYTE_OFFSET);
  const dense = fixture.view('uint32', new Uint32Array(packed.length), BYTE_OFFSET);
  const compact = createMergeOutput(fixture, fused.length);
  try {
    const props = {
      boxes: source.view,
      objectCount: boxes.length,
      sourceToTarget: parameters.view
    };
    fixture.graph.add(
      new GPUObjectBoxTransform({
        ...props,
        id: 'seeded-transform',
        output: {boxes: dense.view}
      })
    );
    fixture.graph.add(
      new GPUObjectBoxTransform({
        ...props,
        id: 'seeded-fusion',
        merge: true,
        output: compact.output
      })
    );
    await fixture.run();
    const denseWords = await readIntegers(dense.buffer, BYTE_OFFSET);
    const actual = unpackReferenceBoxes(Uint32Array.from(denseWords));
    actual.forEach((box, row) => {
      expect(box.center).toEqual(expected[row].center);
      expect(box.size).toEqual(expected[row].size);
      expect(box.up).toEqual([1, 0, 0]);
      expect(box.flags).toBe(0);
      // Two ulps on the magnitude of the axial boundary cover its float32 encoding.
      expect(Math.abs(box.yaw + Math.PI / 2)).toBeLessThanOrEqual(2 * 2 ** -23);
    });
    const compactWords = await compact.read();
    expect(compactWords).toMatchObject({
      count: 24,
      requiredCount: 24,
      overflow: 0,
      approximation: 1
    });
    expect(compactWords.source).toEqual([...fused.map((_, row) => 2 * row), SENTINEL]);
    const records = unpackReferenceBoxes(Uint32Array.from(compactWords.words));
    records.forEach((box, row) => {
      expect(box.center).toEqual(fused[row].center);
      expect(box.supportPixelCount).toBe(fused[row].supportPixelCount);
      // The stored quarter angle deviates by less than one float32 ulp.
      // Allow 16 roundoffs on spans and deltas below 8 m for trig, dot products and union.
      box.size.forEach((extent, axis) =>
        expect(Math.abs(extent - fused[row].size[axis])).toBeLessThanOrEqual(16 * 8 * 2 ** -24)
      );
    });
    await fixture.run();
    expect(await compact.read()).toEqual(compactWords);
    expect(await readIntegers(dense.buffer, BYTE_OFFSET)).toEqual(denseWords);
  } finally {
    fixture.destroy();
  }
});
