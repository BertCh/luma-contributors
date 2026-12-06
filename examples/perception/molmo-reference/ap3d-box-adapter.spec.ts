// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../modules/analysis/src/analysis-core/kernels/gpu-contributor-utils';
import {createGPUQueryScene} from '../../../modules/analysis/src/gpu-spatial-analysis/spatial-perception-query/gpu-spatial-query-scene';
import {GPU_OBJECT_BOX_RECORD_LAYOUT} from '../../../modules/analysis/src/pointcloud-analysis/object-boxes-3d/index';
import {
  getGPUPerceptionBoxRecordParameterValues,
  GPUPerceptionBoxRecordAdapter
} from '../../../modules/analysis/src/pointcloud-analysis/perception-metrics-adapters/index';
import {GPUPerceptionMetrics} from '../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import {
  readFloat32,
  requireTestDevice,
  submitGraph
} from '../../../modules/analysis/src/testing/index';
import {SceneBuffers, submitGraph as submitSceneGraph} from '../ask-the-scene/src/scene-buffers';
import {GPUAP3DBoxAdapter, GPU_AP3D_BOX_STATUS} from './src/gpu-ap3d-box-adapter';
import {
  createAP3DBoxFixture,
  createDisplacedAP3DFixture,
  createSeededAP3DBoxRows,
  V1_YAW_BOUNDARY
} from './ap3d-box-fixture';
import {
  adaptMolmoBoxForAP3D,
  adaptObjectBoxForAP3D,
  packAP3DCameraToGravity
} from './src/ap3d-box-adapter';

it('scores the converted non-cubic fitted and reference boxes at IoU and AP3D one', async () => {
  const {records, rowIndex, fitterFrame, referenceFrame, reference} = createAP3DBoxFixture();
  const predicted = adaptObjectBoxForAP3D(records, rowIndex, fitterFrame);
  const expected = adaptMolmoBoxForAP3D(reference, referenceFrame);
  if (predicted.status !== 'usable' || expected.status !== 'usable') {
    throw new Error('Both fixtures must adapt to usable AP3D rows');
  }
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;

  function upload<Format extends 'float32' | 'float32x3' | 'float32x4'>(
    id: string,
    format: Format,
    values: readonly number[],
    length = 1
  ) {
    const buffer = device.createBuffer({
      data: Float32Array.from(values),
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length})};
  }

  try {
    const iou = upload('iou', 'float32', [-1]);
    const averagePrecision = upload('ap3d', 'float32', [-1, -1], 2);
    graph.add(
      new GPUPerceptionMetrics({
        id: 'box-adapter-test',
        metric: 'boxes',
        prediction: {
          centerYaw: upload('fit-center-yaw', 'float32x4', predicted.box.centerYaw).view,
          size: upload('fit-size', 'float32x3', predicted.box.size).view
        },
        reference: {
          centerYaw: upload('molmo-center-yaw', 'float32x4', expected.box.centerYaw).view,
          size: upload('molmo-size', 'float32x3', expected.box.size).view
        },
        averagePrecision: {
          scores: upload('scores', 'float32', [0.8]).view,
          thresholds: upload('thresholds', 'float32', [0.5, 1], 2).view
        },
        output: {iou: iou.view, averagePrecision: averagePrecision.view}
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readFloat32(iou.buffer)).toEqual([1]);
    expect(await readFloat32(averagePrecision.buffer)).toEqual([1, 1]);
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});

it('converts a batch of 24 signed-axis box fixtures and writes explicit status for every rejected row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const sceneBuffers = new SceneBuffers(device, 'resident-box-cases');
  let compiled: ReturnType<typeof sceneBuffers.graph.compile> | undefined;
  try {
    const {records, frame, expected} = createSeededAP3DBoxRows();
    const count = expected.length + 6;
    const pose = packAP3DCameraToGravity(frame);
    const output = {
      centerYaw: sceneBuffers.view('centers', 'float32x4', count),
      size: sceneBuffers.view('sizes', 'float32x3', count),
      scores: sceneBuffers.view('scores', 'float32', count),
      status: sceneBuffers.view('status', 'uint32', count, new Uint32Array(count).fill(0xdeadbeef))
    };
    sceneBuffers.graph.add(
      new GPUAP3DBoxAdapter({
        boxes: sceneBuffers.view('fitted-records', 'uint32', records.length, records),
        cameraToGravity: sceneBuffers.view('camera-to-gravity', 'float32', pose.length, pose),
        output
      })
    );
    compiled = await sceneBuffers.graph.compileAsync();
    await submitSceneGraph(device, compiled);
    const centers = new Float32Array(await sceneBuffers.read(output.centerYaw));
    const sizes = new Float32Array(await sceneBuffers.read(output.size));
    const scores = new Float32Array(await sceneBuffers.read(output.scores));
    const statuses = new Uint32Array(await sceneBuffers.read(output.status));
    for (const [row, oracle] of expected.entries()) {
      expect(statuses[row]).toBe(GPU_AP3D_BOX_STATUS.ok);
      expect(Array.from(centers.subarray(row * 4, row * 4 + 3), value => value + 0)).toEqual(
        oracle.centerYaw.slice(0, 3)
      );
      // WGSL allows 4096 ULP for atan2 (at most 2^-10 here), and 2^-11 per
      // sine/cosine component. A unit direction perturbed by < sqrt(2) * 2^-11
      // changes its angle by < 2^-10, including the axis-normalization roundoff.
      // https://www.w3.org/TR/WGSL/#floating-point-accuracy
      expect(Math.abs(centers[row * 4 + 3] - oracle.centerYaw[3])).toBeLessThanOrEqual(2 ** -9);
      expect(Array.from(sizes.subarray(row * 3, row * 3 + 3))).toEqual(oracle.size);
      expect(scores[row]).toBe(oracle.confidence);
    }
    expect(Array.from(statuses.subarray(expected.length))).toEqual([
      GPU_AP3D_BOX_STATUS.invalidInput,
      GPU_AP3D_BOX_STATUS.invalidInput,
      GPU_AP3D_BOX_STATUS.invalidInput,
      GPU_AP3D_BOX_STATUS.invalidInput,
      GPU_AP3D_BOX_STATUS.unavailable,
      GPU_AP3D_BOX_STATUS.unsupportedTilt
    ]);
    for (let row = expected.length; row < count; row++) {
      expect(centers.subarray(row * 4, row * 4 + 4).every(Number.isNaN)).toBe(true);
      expect(sizes.subarray(row * 3, row * 3 + 3).every(Number.isNaN)).toBe(true);
      expect(scores[row]).toBeNaN();
    }
  } finally {
    compiled?.destroy();
    sceneBuffers.destroy();
  }
});

it('admits the same two v1 boundary rows on both resident routes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const {records, fitterFrame, rowIndex} = createAP3DBoxFixture();
    const layout = GPU_OBJECT_BOX_RECORD_LAYOUT;
    const boundaryRecords = new Uint32Array(3 * layout.strideWords);
    const values = new Float32Array(boundaryRecords.buffer);
    for (const [row, yaw] of V1_YAW_BOUNDARY.entries()) {
      const start = row * layout.strideWords;
      boundaryRecords.set(records.subarray(rowIndex * layout.strideWords), start);
      values[start + layout.yaw] = yaw;
      values[start + layout.confidence] = 0.75;
    }
    const boxes = buffers.view('boxes', 'uint32', boundaryRecords.length, boundaryRecords);
    const identities = buffers.view('identities', 'uint32x2', 3, Uint32Array.of(0, 0, 1, 1, 2, 2));
    const pose = packAP3DCameraToGravity(fitterFrame);
    const poseInput = buffers.view('pose', 'float32', pose.length, pose);
    const parameters = getGPUPerceptionBoxRecordParameterValues(fitterFrame);
    const status = buffers.view('status', 'uint32', 3, new Uint32Array(3).fill(0xdeadbeef));
    const scores = buffers.view('scores', 'float32', 3);
    const validity = buffers.view('validity', 'uint32', 3, new Uint32Array(3).fill(0xdeadbeef));
    const confidence = buffers.view('confidence', 'float32', 3);
    buffers.graph.add(
      new GPUAP3DBoxAdapter({
        boxes,
        cameraToGravity: poseInput,
        output: {
          centerYaw: buffers.view('legacy-centers', 'float32x4', 3),
          size: buffers.view('legacy-sizes', 'float32x3', 3),
          scores,
          status
        }
      })
    );
    buffers.graph.add(
      new GPUPerceptionBoxRecordAdapter({
        boxes,
        parameters: buffers.view('parameters', 'float32', parameters.length, parameters),
        output: {
          centerYaw: buffers.view('resident-centers', 'float32x4', 3),
          size: buffers.view('resident-sizes', 'float32x3', 3),
          confidence,
          validity
        }
      })
    );
    compiled = await buffers.graph.compileAsync();
    await submitSceneGraph(device, compiled);
    expect(new Uint32Array(await buffers.read(status))).toEqual(
      Uint32Array.of(
        GPU_AP3D_BOX_STATUS.partial,
        GPU_AP3D_BOX_STATUS.invalidInput,
        GPU_AP3D_BOX_STATUS.partial
      )
    );
    expect(new Uint32Array(await buffers.read(validity))).toEqual(Uint32Array.of(1, 0, 1));
    for (const view of [scores, confidence]) {
      const actual = new Float32Array(await buffers.read(view));
      expect(actual[0]).toBe(0.75);
      expect(actual[1]).toBeNaN();
      expect(actual[2]).toBe(0.75);
    }
    const scene = createGPUQueryScene({
      device,
      bindScene(graph) {
        return {
          objects: {
            boxes: importGraphBuffer(graph, 'boxes', buffers.buffer(boxes), 'uint32'),
            identities: importGraphBuffer(
              graph,
              'identities',
              buffers.buffer(identities),
              'uint32x2'
            ),
            metricFrame: 'camera metres',
            classNames: new Map()
          }
        };
      }
    });
    for (const [objectId, distanceMeters] of [
      [0, 0],
      [1, null],
      [2, 0]
    ] as const) {
      const endpoint = {kind: 'object', objectId} as const;
      const result = await scene.dispatch({name: 'measure', arguments: {a: endpoint, b: endpoint}});
      expect(result.value.distanceMeters).toBe(distanceMeters);
    }

    // The first Gram off-diagonal is the upper float32 neighbour of 0.002.
    pose[1] = Math.fround(0.002);
    buffers.buffer(poseInput).write(pose);
    await submitSceneGraph(device, compiled);
    expect(new Uint32Array(await buffers.read(status))).toEqual(
      new Uint32Array(3).fill(GPU_AP3D_BOX_STATUS.invalidInput)
    );
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});

it('converts displaced oblique centers on both resident AP3D routes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const buffers = new SceneBuffers(device);
  let compiled: ReturnType<typeof buffers.graph.compile> | undefined;
  try {
    const {frame, records, expected, references} = createDisplacedAP3DFixture();
    const rows = expected.length;
    const boxes = buffers.view('boxes', 'uint32', records.length, records);
    const pose = packAP3DCameraToGravity(frame);
    const parameters = getGPUPerceptionBoxRecordParameterValues(frame);
    const legacyCenters = buffers.view('legacy-centers', 'float32x4', rows);
    const residentCenters = buffers.view('resident-centers', 'float32x4', rows);
    buffers.graph.add(
      new GPUAP3DBoxAdapter({
        boxes,
        cameraToGravity: buffers.view('pose', 'float32', pose.length, pose),
        output: {
          centerYaw: legacyCenters,
          size: buffers.view('legacy-size', 'float32x3', rows),
          scores: buffers.view('legacy-scores', 'float32', rows),
          status: buffers.view('legacy-status', 'uint32', rows)
        }
      })
    );
    buffers.graph.add(
      new GPUPerceptionBoxRecordAdapter({
        boxes,
        parameters: buffers.view('parameters', 'float32', parameters.length, parameters),
        output: {
          centerYaw: residentCenters,
          size: buffers.view('resident-size', 'float32x3', rows),
          confidence: buffers.view('resident-confidence', 'float32', rows),
          validity: buffers.view('resident-validity', 'uint32', rows)
        }
      })
    );
    compiled = await buffers.graph.compileAsync();
    await submitSceneGraph(device, compiled);
    for (const [route, centers] of [
      ['cameraToGravity', legacyCenters],
      ['parameters', residentCenters]
    ] as const) {
      const actual = new Float32Array(await buffers.read(centers));
      for (const [row, center] of expected.entries()) {
        const reference = adaptMolmoBoxForAP3D(references[row], frame, route);
        if (reference.status !== 'usable') throw new Error('Expected a usable CPU box.');
        expect(reference.box.centerYaw.slice(0, 3)).toEqual(center);
        // Here the axis lengths are near one: normalization is a scaled dot plus
        // inverseSqrt (2 ULP) and multiplications. Budget 16 unit roundoffs per
        // normalization and 16 for projection, the dot products and translation.
        // Summed absolute coordinates bound both the affine and subtract-first paths.
        const metres = [...references[row].camera_center!, ...frame.origin].reduce(
          (sum, coordinate) => sum + Math.abs(coordinate),
          0
        );
        const error = 64 * 2 ** -24 * metres;
        for (const [axis, expectedCoordinate] of center.entries()) {
          expect(Math.abs(actual[4 * row + axis] - expectedCoordinate)).toBeLessThanOrEqual(error);
        }
      }
    }
  } finally {
    compiled?.destroy();
    buffers.destroy();
  }
});
