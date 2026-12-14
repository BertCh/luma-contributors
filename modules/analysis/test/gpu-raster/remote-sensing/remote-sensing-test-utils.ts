// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUFFT2D} from '@luma.gl/graph/gpu-primitives';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterRegistration} from '../../../src/raster-analysis/remote-sensing/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';

export function createRemoteSensingHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; length: number; integer: boolean}>();
  let serial = 0;
  const importView = <Format extends 'float32' | 'uint32' | 'float32x2'>(
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: `remote-${serial++}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length});
  };
  const input = (values: number[]) =>
    importView(createInputBuffer(device, Float32Array.from(values)), 'float32', values.length);
  const mask = (values: number[]) =>
    importView(createInputBuffer(device, Uint32Array.from(values)), 'uint32', values.length);
  const output = <Format extends 'float32' | 'uint32' | 'float32x2'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const scalarCount = length * (format === 'float32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, scalarCount);
    outputs.set(name, {buffer, length: scalarCount, integer: format === 'uint32'});
    return importView(buffer, format, length);
  };
  return {
    graph,
    input,
    mask,
    output,
    async run(contributor: GPUCommandNodeProducer, readFloatsAsWords = false) {
      let compiled: ReturnType<typeof graph.compile> | undefined;
      try {
        graph.add(contributor);
        compiled = graph.compile();
        submitGraph(device, compiled, undefined);
        const result: Record<string, number[]> = {};
        for (const [name, entry] of outputs)
          result[name] = await (entry.integer || readFloatsAsWords
            ? readUint32(entry.buffer, entry.length)
            : readFloat32(entry.buffer, entry.length));
        return result;
      } finally {
        try {
          compiled?.destroy();
        } finally {
          buffers.forEach(buffer => buffer.destroy());
        }
      }
    }
  };
}

/** Substitute one batch-six forward transform while keeping the production pack and products. */
export function getBatchedMaskedRegistrationNodes(
  graph: GPUCommandGraph,
  contributor: GPURasterRegistration
): GPUCommandNode[] {
  const nodes = contributor.getCommandNodes(graph);
  const {id, props} = contributor;
  const width = 2 ** Math.ceil(Math.log2(2 * props.grid.width - 1));
  const height = 2 ** Math.ceil(Math.log2(2 * props.grid.height - 1));
  const planeGroupLength = width * height * 3;
  const wordCount = planeGroupLength * 2;
  const pack = createTransientView(graph, `${id}-parity-packed`, 'float32x2', planeGroupLength * 2);
  const spectrum = createTransientView(
    graph,
    `${id}-parity-spectrum`,
    'float32x2',
    planeGroupLength * 2
  );
  const words = (view: GraphDataView, firstWord = 0) =>
    graph.createDataView(view.buffer, {
      format: 'uint32',
      byteOffset: view.byteOffset + firstWord * Uint32Array.BYTES_PER_ELEMENT,
      length: wordCount
    });
  // Use uint32 copies so this A/B test changes only the FFT batching and preserves input bits.
  const copy = (
    suffix: string,
    source: GraphDataView<'uint32'>,
    destination: GraphDataView<'uint32'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-parity-${suffix}`,
      operation: 'MaskedRegistrationFFTParity',
      invocationCount: wordCount,
      bindings: [
        {name: 'source', view: source, type: 'u32', access: 'read'},
        {name: 'destination', view: destination, type: 'u32', access: 'read_write'}
      ],
      body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
    });
  const forwards = ['reference', 'moving'].map(image =>
    nodes.filter(node => node.id.startsWith(`${id}-masked-${image}-fft-`))
  );
  const getField = (node: GPUCommandNode, usage: 'storage-read' | 'storage-write') => {
    const resource = node.resources?.find(entry => entry.usage === usage);
    if (!resource || !('buffer' in resource) || !('format' in resource.buffer)) {
      throw new Error(`Missing ${usage} buffer on ${node.id}`);
    }
    return resource.buffer;
  };
  const before = forwards.map((passes, image) =>
    copy(
      `pack-${image}`,
      words(getField(passes[0], 'storage-read')),
      words(pack, image * wordCount)
    )
  );
  const after = forwards.map((passes, image) =>
    copy(
      `unpack-${image}`,
      words(spectrum, image * wordCount),
      words(getField(passes.at(-1)!, 'storage-write'))
    )
  );
  const batched = new GPUFFT2D({
    id: `${id}-parity-fft`,
    input: pack,
    output: spectrum,
    width,
    height,
    batchCount: 6
  }).getCommandNodes(graph);
  const firstForward = nodes.indexOf(forwards[0][0]);
  return [
    ...nodes.slice(0, firstForward),
    ...before,
    ...batched,
    ...after,
    ...nodes.slice(firstForward + forwards[0].length + forwards[1].length)
  ];
}
