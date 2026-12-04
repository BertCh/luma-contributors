// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getMobileSAMCommandNodes,
  MobileSAMProgram,
  mobileSAMPort
} from '../../../src/raster-analysis/segment-anything/mobile-sam-program';
import {planEfficientTAMMemoryAttention} from '../../../src/raster-analysis/video-segment-anything/efficienttam-memory';
import {EfficientTAMProgram} from '../../../src/raster-analysis/video-segment-anything/efficienttam-program';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {FIXTURE_CONFIGURATION} from './efficienttam-fixture';
import {
  createReverseHistoryReference,
  REVERSE_FIXTURE_SPATIAL_EMBEDDINGS
} from './efficienttam-reverse-reference';

const ANCHOR_SPATIAL_EMBEDDING = -0.5;

function spatialWords(marker: number) {
  return Array.from({length: 16}, (_, element) => marker + element / 16);
}

function pointerWords(marker: number) {
  return Array.from({length: 8}, (_, channel) => 100 + 2 * marker + channel / 8);
}

it('gathers spatial ages and exact pointer order on either side of a reverse cursor wrap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length})};
  };

  try {
    // Lower only admission and gathering from the production plan so the unprojected token
    // order is observable. Attention can produce the same logits after a pointer permutation.
    const plan = new EfficientTAMProgram();
    const vision = mobileSAMPort('vision', 32, 'float32');
    planEfficientTAMMemoryAttention(plan, FIXTURE_CONFIGURATION, vision, false, true);
    const capture = new MobileSAMProgram();
    const steps = plan.steps.filter(
      step =>
        step.kind === 'kernel' &&
        (step.name === 'mask-unused-history' || step.name === 'gather-live-history')
    );
    expect(steps).toHaveLength(2);
    capture.steps.push(...steps);

    // The 32x32 fixture has four spatial tokens of four channels in each of seven slots.
    // Its sixteen pointers each split eight channels across two tokens.
    const bank = bind('bank', 'float32', 240);
    const state = bind('state', 'uint32', 4);
    const frameIndex = bind('index', 'uint32', 1);
    const invalid = bind('invalid', 'uint32', 1);
    const mask = bind('mask', 'float32', 60);
    const keys = bind('keys', 'float32', 240);
    const values = bind('values', 'float32', 240);
    const temporalWeights = bind('temporal-weights', 'float32', 28);
    const temporalRows = [...REVERSE_FIXTURE_SPATIAL_EMBEDDINGS, ANCHOR_SPATIAL_EMBEDDING];
    temporalWeights.buffer.write(
      Float32Array.from(temporalRows.flatMap(value => [value, 0, 0, 0]))
    );
    graph.add(
      getMobileSAMCommandNodes(graph, 'capture-reverse-gather', device, capture, {
        memory: bank.view,
        memoryState: state.view,
        frameIndex: frameIndex.view,
        'weights.maskmem_tpos_enc': temporalWeights.view,
        'invalid-memory-state': invalid.view,
        'memory-attention-mask': mask.view,
        'positioned-memory-tokens': keys.view,
        'memory-tokens': values.view
      })
    );
    const execution = graph.compile();
    try {
      const anchor = 0xffffffff;
      const reference = createReverseHistoryReference<number>();
      expect(reference.apply('initialize', anchor, 0)).toBe(true);
      for (let distance = 1; distance < 29; distance++) {
        expect(reference.apply('track', anchor - distance, distance)).toBe(true);
      }
      for (const distance of [29, 30]) {
        expect(reference.apply('track', anchor - distance, distance)).toBe(true);
        const bankWords = [
          ...reference.spatialSlots.flatMap(marker => spatialWords(marker!)),
          ...reference.pointerSlots.flatMap(marker => pointerWords(marker!))
        ];
        bank.buffer.write(Float32Array.from(bankWords));
        state.buffer.write(Uint32Array.from(reference.state));
        frameIndex.buffer.write(Uint32Array.of(anchor - distance - 1));
        submitGraph(device, execution);

        // At cursor 29 the nearest marker is 29. At cursor 0 it is 30. The anchor is
        // still marker zero. Derive each recent marker by its distance from the request.
        const spatialMarkers = [0, ...Array.from({length: 6}, (_, age) => distance - age)];
        const pointerMarkers = [0, ...Array.from({length: 15}, (_, age) => distance - age)];
        const expectedPointers = pointerMarkers.flatMap(pointerWords);
        const [actualKeys, actualValues, invalidState] = await Promise.all([
          readFloat32(keys.buffer),
          readFloat32(values.buffer),
          readUint32(invalid.buffer)
        ]);
        expect(invalidState).toEqual([0]);
        expect(actualValues).toEqual([
          ...spatialMarkers.flatMap(spatialWords),
          ...expectedPointers
        ]);
        expect(actualKeys.slice(112)).toEqual(expectedPointers);
        const expectedSpatialKeys = spatialMarkers.flatMap((marker, age) =>
          spatialWords(marker).map((value, element) => {
            const pixel = Math.floor(element / 4);
            const channel = element % 4;
            const coordinate = channel < 2 ? Math.floor(pixel / 2) : pixel % 2;
            const phase = (2 * Math.PI * (coordinate + 1)) / 2.000001;
            const position = channel % 2 === 0 ? Math.sin(phase) : Math.cos(phase);
            const temporal = age === 0 ? ANCHOR_SPATIAL_EMBEDDING : temporalRows[age - 1];
            return value + position + (channel === 0 ? temporal : 0);
          })
        );
        for (const [element, expected] of expectedSpatialKeys.entries()) {
          expect(actualKeys[element]).toBeCloseTo(expected, 4);
        }
      }
    } finally {
      execution.destroy();
    }
  } finally {
    for (const buffer of buffers.reverse()) buffer.destroy();
  }
}, 60_000);
