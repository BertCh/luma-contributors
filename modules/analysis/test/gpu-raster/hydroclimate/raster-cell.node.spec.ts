// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterPrecipitationPhase,
  type GPURasterPrecipitationPhaseProps
} from '../../../src/raster-analysis/hydroclimate';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';

function createScene() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  let sequence = 0;
  const floats = (length = 6) =>
    createTransientView(graph, `float-${sequence++}`, 'float32', length);
  const flags = () => createTransientView(graph, `flags-${sequence++}`, 'uint32', 6);
  const band = () => makeGPURasterBand(floats(), grid);
  const props: GPURasterPrecipitationPhaseProps = {
    id: 'phase-test',
    grid,
    input: {
      precipitation: band(),
      temperature: band(),
      snowThreshold: band(),
      rainThreshold: band()
    },
    output: {snowfall: floats(), rainfall: floats(), validity: flags()}
  };
  return {device, graph, flags, floats, props};
}

it('fuses a shared validity mask at eight bindings and splits independent masks without scratch', () => {
  const {device, graph, props, flags} = createScene();
  try {
    const shared = flags();
    for (const band of Object.values(props.input)) band.validity = shared;
    const fused = new GPURasterPrecipitationPhase(props);
    expect(fused.estimatedCommandNodeCount).toBe(1);
    const nodes = fused.getCommandNodes(graph);
    expect(nodes).toHaveLength(1);
    expect(nodes[0].resources).toHaveLength(8);
    props.input.rainThreshold.validity = flags();
    const split = new GPURasterPrecipitationPhase(props);
    expect(split.estimatedCommandNodeCount).toBe(2);
    expect(split.getCommandNodes(graph).map(node => node.resources?.length)).toEqual([3, 7]);
  } finally {
    device.destroy();
  }
});

it('captures band getters, grid and destinations once while retaining the original views', () => {
  const {device, graph, props, floats} = createScene();
  try {
    const original = props.input.temperature.storage.values;
    const destination = props.output.snowfall;
    let reads = 0;
    Object.defineProperty(props.input.temperature, 'storage', {
      get() {
        reads++;
        return {kind: 'buffer', values: reads === 1 ? original : floats(2)};
      }
    });
    const contributor = new GPURasterPrecipitationPhase(props);
    props.grid.height = 20;
    props.output.snowfall = floats(2);
    props.input.temperature.scale = 33;
    const nodes = contributor.getCommandNodes(graph);
    expect(reads).toBe(1);
    for (const view of [original, destination]) {
      expect(
        nodes[0].resources?.some(resource => 'buffer' in resource && resource.buffer === view)
      ).toBe(true);
    }
    const [kernel] = getParsedKernelSources(nodes).getConfigurations('phase-test-evaluate');
    expect(kernel.constants).toMatchObject({INVOCATION_COUNT: 6});
    expect(kernel.source).not.toContain('33.0');
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      /phase-test.*target graph/
    );
  } finally {
    device.destroy();
  }
});

it('rejects missing descriptors, wrong layouts, calibration overflow, aliases and copy-only buffers before declaration', () => {
  const {device, graph, props, floats} = createScene();
  try {
    const construct = () => new GPURasterPrecipitationPhase(props);
    const {temperature} = props.input;
    const original = temperature.storage;
    Object.assign(temperature, {storage: undefined});
    expect(construct).toThrow(/phase-test.*input.temperature/);
    temperature.storage = original;
    temperature.scale = Number.MAX_VALUE;
    expect(construct).toThrow(/phase-test.*temperature.scale/);
    delete temperature.scale;
    props.output.snowfall = floats(2);
    expect(construct).toThrow(/phase-test.*output.snowfall/);
    props.output.snowfall = temperature.storage.values;
    expect(construct).toThrow(/phase-test.*overlap/);
    const copyOnly = graph.createTransientBuffer({
      id: 'copy-only',
      byteLength: 24,
      usage: Buffer.COPY_DST
    });
    props.output.snowfall = graph.createDataView(copyOnly, {format: 'float32', length: 6});
    expect(construct).toThrow(/phase-test.*output.snowfall.*STORAGE/);
    Object.assign(props.grid, {affine: undefined});
    expect(construct).toThrow(/phase-test.*grid.affine/);
  } finally {
    device.destroy();
  }
});
