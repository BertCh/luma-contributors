// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import type {
  OperationRunSpec,
  RunBuilder,
  RunFormat
} from '../../../../../website/src/gpu/runs/define-run';
import scene from '../../../../../website/src/gpu/runs/entries/raster-bands-indices/label-surface-nets';
import type {RunInteractionResult} from '../../../../../website/src/gpu/runs/interaction';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

it('keeps the marker and missing samples within the active volume across cached builds', () => {
  const specification = scene as unknown as OperationRunSpec<unknown, unknown>;
  const world = {width: 1, height: 1};
  const inputs = specification.createInputs({world, aspect: 1, seed: 0, random: () => 0});
  const device = createNullWebGPUDevice();
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  const masks = new Map<number, Uint32Array>();
  function build(height: number) {
    const graph = new GPUCommandGraph(device);
    const allocate = <Format extends RunFormat>(id: string, format: Format, length: number) => ({
      id,
      format,
      length,
      buffer,
      view: createTransientView(graph, id, format, length),
      write(data: Float32Array | Int32Array | Uint32Array) {
        if (id === 'validity') masks.set(height, Uint32Array.from(data));
      }
    });
    const builder: RunBuilder = {
      device,
      graph,
      allocate,
      // The scene only uploads scalar uint32 labels.
      upload: (id, format, data) => allocate(id, format, data.length),
      own: resource => resource
    };
    const values = {maximumIterations: 2, 'grid.nz': height};
    const {outputs, update} = specification.build(builder, inputs, values);
    return {
      update: () => update!(values),
      pick(column: number, layer: number) {
        return specification.interaction!.resolve(
          {x: 0, y: 0, unitX: column / 8, unitY: 1 - layer / 8},
          {
            inputs,
            outputs,
            values,
            world,
            pixelSize: 0.01,
            toUnit: point => point,
            peek: () => null,
            build: 1
          }
        );
      }
    };
  }
  function expectMissingColumn(height: number, column: number, layer: number) {
    const mask = masks.get(height)!;
    expect(mask).toHaveLength(9 * 7 * height);
    expect(Array.from(mask.keys()).filter(row => mask[row] === 0)).toEqual(
      Array.from({length: 7}, (_, depth) => column + 9 * (depth + 7 * layer))
    );
  }
  function expectMarker(result: RunInteractionResult, column: number, layer: number) {
    const marker = result.glyphs?.[0];
    expect(marker?.shape).toBe('ring');
    if (marker?.shape !== 'ring') return;
    expect(marker.at[0]).toBeCloseTo(0.5 + (column - 4) / 9);
    expect(marker.at[1]).toBeCloseTo(0.5 + (layer - 4) / 9);
  }

  try {
    const full = build(9);
    const trimmed = build(4);
    expectMarker(full.pick(4, 7), 4, 7);
    full.update();
    expectMissingColumn(9, 4, 7);

    trimmed.update();
    expectMissingColumn(4, 4, 3);
    const firstTrimmedPick = trimmed.pick(4, 7);
    expectMarker(firstTrimmedPick, 4, 3);
    expect(firstTrimmedPick.rerun).toBe(false);
    const movedTrimmedPick = trimmed.pick(7, 3);
    expectMarker(movedTrimmedPick, 7, 3);
    expect(movedTrimmedPick.rerun).toBe(true);
    trimmed.update();
    expectMissingColumn(4, 7, 3);

    expectMarker(full.pick(7, 7), 7, 7);
    expectMarker(trimmed.pick(7, 7), 7, 3);
    trimmed.update();
    expectMissingColumn(4, 7, 3);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});
