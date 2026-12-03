// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {validateGPURepresentationDescriptor} from '../../../src/analysis-core/representation-contract/index';
import {GPUSplatToPointCloud} from '../../../src/splat-analysis/operations/gpu-splat-to-point-cloud';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {POINT_CLOUD_DESCRIPTOR} from './point-cloud-descriptor';
import {sampleSplatCentresOnCPU} from './point-cloud-reference';

it('validates a point payload and matches its contents before and after mask replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const rotationsBuffer = device.createBuffer({
    data: Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  try {
    const rotationsHandle = fixture.graph.importBuffer(
      {
        id: 'identity-rotations',
        byteLength: rotationsBuffer.byteLength,
        usage: rotationsBuffer.usage
      },
      rotationsBuffer
    );
    const rotations = fixture.graph.createDataView(rotationsHandle, {
      format: 'float32x4',
      length: 2
    });
    const centres = [4, -5, 6, 0, 0, 0];
    const mask = fixture.view('uint32', Uint32Array.of(0, 7));
    const positions = fixture.view('float32x3', new Float32Array(6).fill(99));
    const sourceRows = fixture.view('uint32', Uint32Array.of(99, 99));
    const validity = fixture.view('uint32', Uint32Array.of(99, 99));
    const scalar = () => fixture.view('uint32', Uint32Array.of(99));
    const count = scalar();
    const requiredCount = scalar();
    const overflow = scalar();
    const invalidCount = scalar();
    const approximation = scalar();
    const complete = scalar();
    const views = {positions: positions.view, sourceRows: sourceRows.view, validity: validity.view};
    validateGPURepresentationDescriptor('splat-to-point-cloud', POINT_CLOUD_DESCRIPTOR, views);
    const shortBuffer = fixture.view('float32', new Float32Array(4)).view.buffer;
    const shortPositions = fixture.graph.createDataView(shortBuffer, {
      format: 'float32x3',
      length: 2,
      byteStride: 12,
      rowByteLength: 4
    });
    expect(() =>
      validateGPURepresentationDescriptor('splat-to-point-cloud', POINT_CLOUD_DESCRIPTOR, {
        ...views,
        positions: shortPositions
      })
    ).toThrow('splat-to-point-cloud views.positions.rowByteLength must be an integer in [12, 12]');

    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene: {
          positions: fixture.view('float32x3', Float32Array.from(centres)).view,
          scales: fixture.view('float32x3', new Float32Array(6).fill(1)).view,
          opacities: fixture.view('float32', Float32Array.of(1, 1)).view,
          rotations,
          mask: mask.view
        },
        samplesPerSplat: 1,
        includeCenters: true,
        output: {
          ...views,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            invalidCount: invalidCount.view,
            approximation: approximation.view,
            complete: complete.view
          }
        }
      })
    );

    for (const maskValues of [
      [0, 7],
      [1, 0],
      [0, 0]
    ]) {
      mask.buffer.write(Uint32Array.from(maskValues));
      await fixture.run();
      const expected = sampleSplatCentresOnCPU(centres, maskValues);
      // Centers are copied float32 words and holes are NaN, so exact number comparison is valid.
      const observedPositions = await readFloats(positions.buffer);
      const observedSourceRows = await readIntegers(sourceRows.buffer);
      const observedValidity = await readIntegers(validity.buffer);
      expect(observedPositions).toEqual(expected.positions);
      expect(observedSourceRows).toEqual(expected.sourceRows);
      expect(observedValidity).toEqual(expected.validity);

      const {positions: positionField, sourceRows: sourceField} = POINT_CLOUD_DESCRIPTOR.fields;
      const rowWidth = positionField.byteStride / Float32Array.BYTES_PER_ELEMENT;
      for (const [row, keep] of maskValues.entries()) {
        if (keep !== 0) continue;
        expect(observedSourceRows[row]).toBe(sourceField.empty.value);
        expect(observedPositions.slice(row * rowWidth, (row + 1) * rowWidth)).toEqual(
          new Array<number>(rowWidth).fill(positionField.empty.invalidValue)
        );
      }
      expect(await readIntegers(count.buffer)).toEqual([expected.count]);
      expect(await readIntegers(requiredCount.buffer)).toEqual([expected.count]);
      expect(await readIntegers(overflow.buffer)).toEqual([0]);
      expect(await readIntegers(invalidCount.buffer)).toEqual([0]);
      expect(await readIntegers(approximation.buffer)).toEqual([0]);
      expect(await readIntegers(complete.buffer)).toEqual([1]);
    }
  } finally {
    fixture.destroy();
    rotationsBuffer.destroy();
  }
});
