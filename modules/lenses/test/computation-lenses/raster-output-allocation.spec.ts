// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createFillNode} from '@luma-contributors/analysis/analysis-core';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {expect, test} from 'vitest';
import {runRasterLens} from '../../src/computation-lenses/scenarios/gpu-raster/raster-lens-harness';

test('byte-length raster outputs capture zeroes in unwritten words on WebGPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const formats = [
    {format: 'float32', type: 'f32', value: '-2.5', expected: -2.5},
    {format: 'uint32', type: 'u32', value: '7u', expected: 7},
    {format: 'sint32', type: 'i32', value: '-3', expected: -3}
  ] as const;
  const result = await runRasterLens({
    device,
    scenarioId: 'gpu-raster.output-allocation-fixture',
    label: 'Raster output allocation',
    domain: 'gpu-raster',
    grid: {
      width: 3,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    },
    coordinateModel: 'projected',
    unit: 'm',
    dataset: {id: 'fixture', version: '1'},
    async build(session) {
      for (const {format, type, value} of formats) {
        for (const [label, length] of [
          ['empty', 0],
          ['unwritten', 3],
          ['partial', 3]
        ] as const) {
          const name = `${format}-${label}`;
          const view = session.output(name, format, {role: 'output'}, length);
          expect(view).toMatchObject({
            length,
            buffer: {
              id: name,
              byteLength: length * 4,
              transient: false,
              usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
            }
          });
          if (label === 'partial') {
            session.graph.add(
              createFillNode(session.graph, {
                id: `fill-${format}`,
                operation: 'Fill',
                view,
                type,
                value,
                componentCount: 1
              })
            );
          }
        }
      }
    }
  });
  expect(result.captures!.snapshots).toHaveLength(9);
  for (const {format, type, expected} of formats) {
    for (const [label, values] of [
      ['empty', []],
      ['unwritten', [0, 0, 0]],
      ['partial', [expected, 0, 0]]
    ] as const) {
      const name = `${format}-${label}`;
      const capture = result.captures!.snapshots.find(snapshot => snapshot.name === name)!;
      expect(capture).toMatchObject({resource: name, elementType: type});
      expect(Array.from(capture.values)).toEqual(values);
    }
  }
});
