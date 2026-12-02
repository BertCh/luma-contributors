// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />
/// <reference path="../../../../../website/src/gpu/data/rasters.d.ts" />

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GraphRunner} from '../../../../../website/src/gpu/demos/kit';
import type {
  OperationRunSpec,
  RunBuilder,
  RunFormat
} from '../../../../../website/src/gpu/runs/define-run';
import run from '../../../../../website/src/gpu/runs/entries/raster-bands-indices/view-factor-radiosity';
import {GPURadiositySolve} from '../../../src/raster-analysis/view-factor-radiosity/gpu-radiosity-solve';
import {GPUViewFactorHits} from '../../../src/raster-analysis/view-factor-radiosity/gpu-view-factor-hits';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const {defineOperationRun} = vi.hoisted(() => ({defineOperationRun: vi.fn()}));
vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({defineOperationRun}));

it('submits visibility once and keeps its buffers across material changes and solver rebuilds', async () => {
  const device = createNullWebGPUDevice();
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  const submitVisibility = vi.fn();
  const destroyVisibilityRunner = vi.fn();
  const destroySolveScene = vi.fn();
  const getHitNodes = vi.spyOn(GPUViewFactorHits.prototype, 'getCommandNodes');
  const getSolveNodes = vi.spyOn(GPURadiositySolve.prototype, 'getCommandNodes');
  const importBuffer = vi.spyOn(GPUCommandGraph.prototype, 'importBuffer');
  vi.spyOn(GraphRunner, 'create').mockImplementation(async (device, id, build) => {
    build(new GPUCommandGraph(device, {id}));
    return {
      device,
      compiled: {} as GraphRunner['compiled'],
      run: submitVisibility,
      destroy: destroyVisibilityRunner
    };
  });
  defineOperationRun.mockReturnValue(() => ({render() {}, destroy: destroySolveScene}));
  const world = {width: 1, height: 1};
  const seed = 42;
  const write = vi.fn();
  try {
    const instance = await run({
      device,
      canvas: {} as HTMLCanvasElement,
      width: 360,
      height: 360,
      theme: 'dark',
      reducedMotion: true,
      seed,
      parameters: {}
    });
    try {
      const [spec] = defineOperationRun.mock.calls[0] as [OperationRunSpec<unknown, unknown>];
      const inputs = spec.createInputs({world, aspect: 1, seed, random: () => 0});
      const values = {maximumIterations: 2, reflectance: 0.8};
      const build = (maximumIterations: number) => {
        const graph = new GPUCommandGraph(device);
        const allocate = <Format extends RunFormat>(
          id: string,
          format: Format,
          length: number
        ) => ({
          id,
          format,
          length,
          buffer,
          view: createTransientView(graph, id, format, length),
          write: (data: Float32Array | Uint32Array | Int32Array) => write(id, data.slice())
        });
        const builder: RunBuilder = {
          device,
          graph,
          allocate,
          upload: (id, format, data) => allocate(id, format, data.length),
          own: resource => resource
        };
        return spec.build(builder, inputs, {...values, maximumIterations});
      };
      const first = build(values.maximumIterations);
      first.update?.(values);
      const gesture = spec.interaction?.resolve(
        {x: 0.9, y: 0.5, unitX: 0.9, unitY: 0.5},
        {
          inputs,
          outputs: first.outputs,
          values,
          world,
          pixelSize: 1 / 360,
          toUnit: point => point,
          peek: () => null,
          build: 1
        }
      );
      expect(gesture?.rerun).toBe(true);
      first.update?.({...values, reflectance: 0.4});
      expect(write.mock.calls[0][1]).not.toEqual(write.mock.calls[2][1]);
      expect(write).toHaveBeenLastCalledWith('reflectance', new Float32Array(405).fill(0.4));
      build(6);

      expect(getHitNodes).toHaveBeenCalledTimes(1);
      expect(submitVisibility).toHaveBeenCalledTimes(1);
      expect(destroyVisibilityRunner).toHaveBeenCalledTimes(1);
      expect(getSolveNodes).toHaveBeenCalledTimes(2);
      for (const id of [
        'hit-offsets',
        'hit-targets',
        'hit-weights',
        'hit-validity',
        'hit-complete'
      ]) {
        const imports = importBuffer.mock.calls.filter(([descriptor]) => descriptor.id === id);
        expect(imports).toHaveLength(3);
        expect(imports.every(([, physical]) => physical === imports[0][1])).toBe(true);
      }
    } finally {
      instance.destroy();
    }
    expect(destroySolveScene).toHaveBeenCalledTimes(1);
  } finally {
    vi.restoreAllMocks();
    buffer.destroy();
    device.destroy();
  }
});
