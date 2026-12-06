// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_BACKGROUND_LABEL,
  packGPUPoseRecord
} from '../../../src/analysis-core/contracts/camera-geometry';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createGPUQueryScene} from '../../../src/gpu-spatial-analysis/spatial-perception-query/index';
import {GPUObjectBoxTransform} from '../../../src/pointcloud-analysis/object-box-transform/index';
import {
  GPUObjectBoxes3D,
  GPU_OBJECT_BOX_RECORD_LAYOUT
} from '../../../src/pointcloud-analysis/object-boxes-3d/index';
import {
  GPU_OBJECT_RELATIONS_MISSING_ROW,
  GPUObjectRelations
} from '../../../src/pointcloud-analysis/object-relations/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {IDENTITY_POSE} from '../object-box-transform/object-box-transform-fixtures';
import {packRelationFixtureBoxes} from './object-relations-reference';
import {createInputBuffer} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it.each([
  false,
  true
])('queries real fitted box relations with target-frame transform %s', async transform => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);

  const grid = {width: 10, height: 4};
  const pixelCount = grid.width * grid.height;
  const objectCount = 2;
  const pairCount = objectCount ** 2;
  const boxWordCount = objectCount * GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords;
  const labels = new Uint32Array(pixelCount).fill(GPU_BACKGROUND_LABEL);
  const points = new Float32Array(pixelCount * 3);
  const validity = new Uint32Array(pixelCount);
  const centers = [
    [0, 1, 8],
    [0.5, -1.125, 7.75]
  ];
  const halfSizes = [
    [2, 1, 3],
    [1, 1, 0.5]
  ];
  for (let object = 0; object < objectCount; object++) {
    for (let corner = 0; corner < 8; corner++) {
      // Put each eight-corner support set entirely inside the labeled image.
      const pixel = (object + 1) * grid.width + 1 + corner;
      labels[pixel] = object;
      validity[pixel] = 1;
      for (let axis = 0; axis < 3; axis++) {
        const sign = (corner & (1 << axis)) === 0 ? -1 : 1;
        points[pixel * 3 + axis] = centers[object][axis] + sign * halfSizes[object][axis];
      }
    }
  }

  const labelBuffer = createInputBuffer(device, labels);
  const pointBuffer = createInputBuffer(device, points);
  const validityBuffer = createInputBuffer(device, validity);
  const classBuffer = createInputBuffer(device, new Uint32Array([3, 9]));
  const objectIdBuffer = createInputBuffer(device, new Uint32Array([17, 29]));
  const identityBuffer = createInputBuffer(device, new Uint32Array([17, 0, 29, 1]));
  const poseBuffer = transform
    ? createInputBuffer(device, packGPUPoseRecord([0, 0, 1, 1, 0, 1, 0, 0, -1, 0, 0, 20]))
    : undefined;
  try {
    const query = createGPUQueryScene({
      device,
      bindScene(graph) {
        const fittedBoxes = createTransientView(graph, 'fitted-boxes', 'uint32', boxWordCount);
        graph.add(
          new GPUObjectBoxes3D({
            grid,
            objectCount,
            lowerPercentile: 0,
            upperPercentile: 1,
            labels: importGraphBuffer(graph, 'labels', labelBuffer, 'uint32'),
            pointMap: importGraphBuffer(graph, 'points', pointBuffer, 'float32x3'),
            validity: importGraphBuffer(graph, 'validity', validityBuffer, 'uint32'),
            classIds: importGraphBuffer(graph, 'classes', classBuffer, 'uint32'),
            objectIds: importGraphBuffer(graph, 'box-object-ids', objectIdBuffer, 'uint32'),
            output: {boxes: fittedBoxes}
          })
        );

        const boxes = poseBuffer
          ? createTransientView(graph, 'target-boxes', 'uint32', boxWordCount)
          : fittedBoxes;
        if (poseBuffer) {
          graph.add(
            new GPUObjectBoxTransform({
              objectCount,
              boxes: fittedBoxes,
              sourceToTarget: importGraphBuffer(graph, 'camera-to-rig', poseBuffer, 'float32'),
              output: {boxes}
            })
          );
        }

        const relations = {
          flags: createTransientView(graph, 'relation-flags', 'uint32', pairCount),
          distance: createTransientView(graph, 'relation-distance', 'float32', pairCount),
          nearestRows: createTransientView(graph, 'relation-nearest', 'uint32', pairCount),
          visibility: createTransientView(graph, 'relation-visibility', 'uint32', objectCount),
          status: {
            complete: createTransientView(graph, 'relation-complete', 'uint32', 1),
            invalidCount: createTransientView(graph, 'relation-invalid', 'uint32', 1),
            unresolvedCount: createTransientView(graph, 'relation-unresolved', 'uint32', 1)
          }
        };
        graph.add(
          new GPUObjectRelations({
            boxes,
            contactTolerance: 0.2,
            output: relations,
            ...(poseBuffer
              ? ({
                  viewpoint: [1, 0, 20],
                  cameraRight: [0, 0, -1],
                  cameraForward: [1, 0, 0]
                } as const)
              : {})
          })
        );
        return {
          objects: {
            boxes,
            metricFrame: poseBuffer ? 'rig' : 'camera',
            identities: importGraphBuffer(graph, 'query-identities', identityBuffer, 'uint32x2'),
            classNames: new Map([
              [3, 'base'],
              [9, 'top']
            ])
          },
          relations
        };
      }
    });

    const upper = await query.dispatch({name: 'relate', arguments: {a: 29, b: 17}});
    const lower = await query.dispatch({name: 'relate', arguments: {a: 17, b: 29}});
    expect(upper).toMatchObject({
      value: {
        distanceMeters: 0.125,
        relations: ['above', 'on', 'right', 'in-front', 'nearest-of-class', 'visible']
      },
      status: {complete: 1, invalidCount: 0, unresolvedCount: 0}
    });
    expect(lower).toMatchObject({
      value: {
        distanceMeters: 0.125,
        relations: ['below', 'left', 'behind', 'nearest-of-class', 'visible']
      },
      status: {complete: 1, invalidCount: 0, unresolvedCount: 0}
    });
    expect(await query.dispatch({name: 'findObjects', arguments: {class: 'top'}})).toMatchObject({
      value: {objects: [{objectId: 29, className: 'top', geometryStatus: 'ok'}]}
    });
  } finally {
    for (const buffer of [
      labelBuffer,
      pointBuffer,
      validityBuffer,
      classBuffer,
      objectIdBuffer,
      identityBuffer,
      poseBuffer
    ]) {
      buffer?.destroy();
    }
  }
});

it('uses only the live compact prefix across fusion replay and rejects invalid axial yaw on both routes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const objectCount = 2;
  const stride = GPU_OBJECT_BOX_RECORD_LAYOUT.strideWords;
  const records = packRelationFixtureBoxes([
    {center: [0, 0, 10], size: [2, 2, 2], objectId: 7},
    {center: [0, 0, 2], size: [2, 2, 2], objectId: 8}
  ]);
  const source = fixture.view('uint32', records);
  const pose = fixture.view('float32', IDENTITY_POSE);
  const target = fixture.view('uint32', new Uint32Array(records.length));
  const scalar = () => fixture.view('uint32', Uint32Array.of(0xdeadbeef));
  const mergeStatus = {
    count: scalar(),
    requiredCount: scalar(),
    overflow: scalar(),
    approximation: scalar()
  };
  const runRelations = (
    id: string,
    boxes: typeof source.view,
    liveCount?: typeof mergeStatus.count.view
  ) => {
    const flags = fixture.view('uint32', new Uint32Array(4));
    const distance = fixture.view('float32', new Float32Array(4));
    const nearestRows = fixture.view('uint32', new Uint32Array(4));
    const visibility = fixture.view('uint32', new Uint32Array(2));
    const complete = scalar();
    const invalidCount = scalar();
    const unresolvedCount = scalar();
    fixture.graph.add(
      new GPUObjectRelations({
        id,
        boxes,
        liveCount,
        output: {
          flags: flags.view,
          distance: distance.view,
          nearestRows: nearestRows.view,
          visibility: visibility.view,
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            unresolvedCount: unresolvedCount.view
          }
        }
      })
    );
    return async () => ({
      flags: await readIntegers(flags.buffer),
      distance: await readFloats(distance.buffer),
      nearest: await readIntegers(nearestRows.buffer),
      visibility: await readIntegers(visibility.buffer),
      complete: (await readIntegers(complete.buffer))[0],
      invalid: (await readIntegers(invalidCount.buffer))[0],
      unresolved: (await readIntegers(unresolvedCount.buffer))[0]
    });
  };
  try {
    fixture.graph.add(
      new GPUObjectBoxTransform({
        objectCount,
        merge: true,
        boxes: source.view,
        sourceToTarget: pose.view,
        output: {
          boxes: target.view,
          sourceRows: fixture.view('uint32', new Uint32Array(2)).view,
          status: {
            count: mergeStatus.count.view,
            requiredCount: mergeStatus.requiredCount.view,
            overflow: mergeStatus.overflow.view,
            approximation: mergeStatus.approximation.view
          }
        }
      })
    );
    const direct = runRelations('direct-boxes', source.view);
    const fused = runRelations('fused-boxes', target.view, mergeStatus.count.view);
    await fixture.run();
    const first = await fused();
    expect(first).toMatchObject({
      distance: [NaN, 6, 6, NaN],
      visibility: [0, 1],
      complete: 1,
      invalid: 0,
      unresolved: 0
    });
    expect(first.nearest[0]).toBe(1);
    const firstTail = (await readIntegers(target.buffer)).slice(stride);
    const duplicate = records.slice();
    duplicate.copyWithin(stride, 0, stride);
    source.buffer.write(duplicate);
    await fixture.run();
    expect(await readIntegers(mergeStatus.count.buffer)).toEqual([1]);
    expect((await readIntegers(target.buffer)).slice(stride)).toEqual(firstTail);
    expect(await fused()).toEqual({
      flags: [0, 0, 0, 0],
      distance: [NaN, NaN, NaN, NaN],
      nearest: Array(4).fill(GPU_OBJECT_RELATIONS_MISSING_ROW),
      visibility: [1, 0],
      complete: 0,
      invalid: 0,
      unresolved: 0
    });
    const invalid = records.slice();
    new Float32Array(invalid.buffer)[GPU_OBJECT_BOX_RECORD_LAYOUT.yaw] = 2;
    source.buffer.write(invalid);
    await fixture.run();
    expect(await direct()).toEqual(await fused());
    expect(await direct()).toMatchObject({
      invalid: 1,
      complete: 0,
      visibility: [0, 1]
    });
    const wideUnion = packRelationFixtureBoxes([
      {center: [-(2 ** 23), 0, 8], size: [32, 32, 32], objectId: 7},
      {center: [2 ** 23, 0, 8], size: [32, 32, 32], objectId: 7}
    ]);
    source.buffer.write(wideUnion);
    await fixture.run();
    expect(await readIntegers(mergeStatus.count.buffer)).toEqual([1]);
    const fusedFloats = await readFloats(target.buffer);
    expect(fusedFloats[GPU_OBJECT_BOX_RECORD_LAYOUT.center]).toBe(0);
    expect(fusedFloats[GPU_OBJECT_BOX_RECORD_LAYOUT.size]).toBe(2 ** 24 + 32);
    expect(await fused()).toMatchObject({invalid: 0, complete: 0, visibility: [1, 0]});
    const endpoint = new Uint32Array(Float32Array.of(Math.PI / 2).buffer);
    for (const [yawWord, accepted] of [
      [endpoint[0], 0],
      [endpoint[0] - 1, 1]
    ]) {
      const words = packRelationFixtureBoxes([
        {center: [0, 0, 10], size: [1, 1, 1], up: [0, 0, 1], objectId: 7},
        {center: [6, 0, 10], size: [1, 1, 1], up: [0, 0, 1], objectId: 8}
      ]);
      words[GPU_OBJECT_BOX_RECORD_LAYOUT.yaw] = yawWord;
      source.buffer.write(words);
      await fixture.run();
      for (const read of [direct, fused]) {
        expect(await read()).toMatchObject({invalid: 1 - accepted, visibility: [accepted, 1]});
      }
    }
    const marginalSeed = packRelationFixtureBoxes([
      {center: [0, 0, 10], size: [2, 2, 2], up: [0.5, 65 * 2 ** -27, 0], objectId: 7},
      {center: [6, 0, 10], size: [2, 2, 2], objectId: 8}
    ]);
    source.buffer.write(marginalSeed);
    await fixture.run();
    for (const read of [direct, fused]) {
      expect(await read()).toMatchObject({invalid: 0, visibility: [1, 1]});
    }
    source.buffer.write(records);
    await fixture.run();
    expect(await fused()).toEqual(first);
  } finally {
    fixture.destroy();
  }
});

it('keeps exact separation after a shared translation through the transform output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const records = packRelationFixtureBoxes([
    {center: [2, 0, 8], size: [2, 2, 2]},
    {center: [6, 0, 8], size: [2, 2, 2]}
  ]);
  const boxes = fixture.view('uint32', records);
  const target = fixture.view('uint32', new Uint32Array(records.length));
  const translation = 2 ** 24;
  const translatedPose = IDENTITY_POSE.slice();
  translatedPose[3] = translation;
  try {
    fixture.graph.add(
      new GPUObjectBoxTransform({
        objectCount: 2,
        boxes: boxes.view,
        sourceToTarget: fixture.view('float32', translatedPose).view,
        output: {boxes: target.view}
      })
    );
    const distance = fixture.view('float32', new Float32Array(4));
    const visibility = fixture.view('uint32', new Uint32Array(2));
    const complete = fixture.view('uint32', new Uint32Array(1));
    const invalid = fixture.view('uint32', new Uint32Array(1));
    const unresolved = fixture.view('uint32', new Uint32Array(1));
    fixture.graph.add(
      new GPUObjectRelations({
        boxes: target.view,
        viewpoint: [translation, 0, 0],
        output: {
          flags: fixture.view('uint32', new Uint32Array(4)).view,
          distance: distance.view,
          nearestRows: fixture.view('uint32', new Uint32Array(4)).view,
          visibility: visibility.view,
          status: {
            complete: complete.view,
            invalidCount: invalid.view,
            unresolvedCount: unresolved.view
          }
        }
      })
    );
    await fixture.run();
    const transformed = await readFloats(target.buffer);
    const {center, strideWords} = GPU_OBJECT_BOX_RECORD_LAYOUT;
    expect([transformed[center], transformed[strideWords + center]]).toEqual([
      translation + 2,
      translation + 6
    ]);
    expect(await readFloats(distance.buffer)).toEqual([NaN, 2, 2, NaN]);
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect(await readIntegers(invalid.buffer)).toEqual([0]);
    expect(await readIntegers(unresolved.buffer)).toEqual([0]);
    expect(await readIntegers(visibility.buffer)).toEqual([1, 1]);
  } finally {
    fixture.destroy();
  }
});
