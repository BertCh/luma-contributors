// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {createExcitationRecords} from '../../src/gpu-synthesis/excitation-records';
import {GPUModalBank} from '../../src/gpu-synthesis/gpu-modal-bank';
import {ModalBankTwin} from '../../src/gpu-synthesis/modal-bank-cpu';
import {packModalBankParameters} from '../../src/gpu-synthesis/modal-bank-parameters';
import {SYNTHESIS_BLOCK_FRAMES} from '../../src/gpu-synthesis/gpu-synthesis-types';
import {
  appendClipBlock,
  CLIP_FRAMES,
  createClipParityCases,
  expectClipParity,
  packClipBlock,
  renderClipReferences
} from './clip-parity-helpers';

test('the GPU modal bank matches app percussion clips in one dispatch per block', {
  timeout: 120_000
}, async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const cases = createClipParityCases(true, true);
  const {layout, parameters, shapes} = packModalBankParameters(cases.map(({element}) => element));
  const twin = new ModalBankTwin(cases.map(({element}) => element));
  const twinBlock = new Float32Array(layout.outputLength);
  const twinOutput = cases.map(() => new Float32Array(CLIP_FRAMES));
  const records = createExcitationRecords(layout.excitationCapacity);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];

  function bind(id: string, data: Float32Array) {
    const buffer = device.createBuffer({
      id,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const resource = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(resource, {format: 'float32' as const, length: data.length})
    };
  }

  const output = cases.map(() => new Float32Array(CLIP_FRAMES));
  try {
    const excitation = bind('clip-excitations', records);
    const pressure = bind('clip-pressure', new Float32Array(layout.outputLength));
    const bank = new GPUModalBank({
      layout,
      excitations: excitation.view,
      output: pressure.view,
      parameters: bind('clip-parameters', parameters).view,
      shapes: bind('clip-shapes', shapes).view,
      state: bind('clip-state', new Float32Array(layout.stateLength)).view
    });
    expect(bank.estimatedCommandNodeCount).toBe(1);
    graph.add(bank);
    const compiled = graph.compile();
    try {
      for (let start = 0; start < CLIP_FRAMES; start += SYNTHESIS_BLOCK_FRAMES) {
        packClipBlock(cases, start, records);
        twin.renderBlock(records, twinBlock);
        appendClipBlock(twinOutput, twinBlock, start);
        excitation.buffer.write(records);
        const encoder = device.createCommandEncoder();
        const encoding = compiled.encode(encoder, {parameters: undefined});
        expect(encoding.stats.computePassCount).toBe(1);
        device.submit(encoder.finish());
        const bytes = await pressure.buffer.readAsync();
        appendClipBlock(
          output,
          new Float32Array(bytes.buffer, bytes.byteOffset, layout.outputLength),
          start
        );
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
  expectClipParity('GPU vs offline', cases, output, renderClipReferences(cases), 1e-4);
  const coupledIndices = cases.flatMap(({element}, index) =>
    element.tubeResonator?.twoWayCoupling ? [index] : []
  );
  expectClipParity(
    'GPU vs float32 twin',
    coupledIndices.map(index => cases[index]),
    coupledIndices.map(index => output[index]),
    coupledIndices.map(index => twinOutput[index]),
    1e-4
  );
});
