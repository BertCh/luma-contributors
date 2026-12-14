// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spyOnGraphEntries} from '../../../../../test/utils/graph-entry-spy';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import type {
  OperationRunSpec,
  RunBuffer,
  RunBuilder,
  RunFormat
} from '../../../../../website/src/gpu/runs/define-run';
import type {NetworkInput} from '../../../../../website/src/gpu/runs/inputs';
import {createPointIndex} from '../../../../../website/src/gpu/runs/pick';
import type {GPUAlternativeRoutes} from '../../../src/gpu-network/alternative-routes/gpu-alternative-routes';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

const SCENE_MODULE =
  '../../../../../website/src/gpu/runs/entries/network-routing-access/alternative-routes';

type SceneInputs = {
  network: NetworkInput;
  source: number;
  target: number;
  index: ReturnType<typeof createPointIndex>;
};
type SceneOutputs = {
  costs: RunBuffer<'float32'>;
  counts: RunBuffer<'uint32'>;
  complete: RunBuffer<'uint32'>;
};
type Readback = Float32Array | Uint32Array | Int32Array;

it('reads the retained route prefix and reports the independent search certificate', async () => {
  const scene = (await import(SCENE_MODULE)).default as OperationRunSpec<SceneInputs, SceneOutputs>;
  const network: NetworkInput = {
    nodeCount: 2,
    nodes: Float32Array.of(0, 0, 1, 0),
    edgePairs: Uint32Array.of(0, 1),
    edgeCount: 1,
    offsets: Uint32Array.of(0, 1, 2),
    neighbors: Uint32Array.of(1, 0),
    slotCount: 2,
    lengths: Float32Array.of(1, 1),
    fillWeights: target => target.fill(1),
    findNearestNode: x => Number(x >= 0.5)
  };
  const inputs = {network, source: 0, target: 0, index: createPointIndex(network.nodes, 2)};
  const values = {routeCount: 3, congestion: 0};
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph<void>(device);
  const add = spyOnGraphEntries(graph);
  const buffers: Buffer[] = [];
  const results = new Map<unknown, Readback>();
  const allocate = <Format extends RunFormat>(id: string, format: Format, length: number) => {
    const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
    buffers.push(buffer);
    return {
      id,
      format,
      length,
      buffer,
      view: createTransientView(graph, id, format, length),
      write: (data: Readback) => results.set(buffer, data)
    };
  };
  const builder: RunBuilder = {
    device,
    graph,
    allocate,
    upload(id, format, data) {
      const buffer = allocate(id, format, data.length / (format.endsWith('x2') ? 2 : 1));
      buffer.write(data);
      return buffer;
    },
    own: resource => resource
  };
  try {
    const {outputs} = scene.build(builder, inputs, values);
    const contributor = add.mock.calls[0][0] as GPUAlternativeRoutes;
    expect(outputs.counts?.view).toBe(contributor.props.output.counts);
    expect(outputs.complete?.view).toBe(contributor.props.output.complete);

    const readout = () =>
      scene.interaction!.resolve(
        {x: 0, y: 0, unitX: 0, unitY: 1},
        {
          inputs,
          outputs,
          values,
          world: {width: 1, height: 1},
          pixelSize: 0.01,
          toUnit: point => point,
          peek: ({buffer}) => results.get(buffer) ?? null,
          build: 1
        }
      ).readout;

    outputs.costs.write(Float32Array.of(0, 5, 7));
    outputs.counts.write(Uint32Array.of(1));
    expect(readout()).toBe('routes pending / 3');
    outputs.complete.write(Uint32Array.of(1));
    expect(readout()).toBe('routes 1 / 3 · costs 0.00');
    outputs.complete.write(Uint32Array.of(0));
    expect(readout()).toBe('routes 1 / 3 · costs 0.00 · incomplete search');
    outputs.counts.write(Uint32Array.of(0));
    expect(readout()).toBe('routes 0 / 3 · incomplete search');
  } finally {
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
});
