// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUPerceptionMetrics} from '../../../modules/analysis/src/raster-analysis/perception-metrics/index';
import {
  readFloat32,
  requireTestDevice,
  submitGraph
} from '../../../modules/analysis/src/testing/index';
import {createAP3DBoxFixture} from './ap3d-box-fixture';
import {adaptMolmoBoxForAP3D, adaptObjectBoxForAP3D} from './src/ap3d-box-adapter';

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
