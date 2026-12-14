// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Buffer, Device} from '@luma.gl/core';
import {
  GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {expect} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32
} from '../utils/gpu-contributor-test-utils';
import type {
  ActivationSample,
  CheckpointProvenance,
  CheckpointReference
} from './language-checkpoint-reference';

export function openCheckpointDirectory(directory: string) {
  // Same Vite /@fs convention as the opt-in MoGe fixture. The model stays out of Vite's bundle.
  const path = directory.replace(/\/$/u, '');
  const encoded = path.split('/').map(encodeURIComponent).join('/');
  const root = path.startsWith('/') ? `/@fs${encoded}` : `/${encoded}`;
  async function load(file: string) {
    const response = await fetch(`${root}/${file}`);
    expect(response.ok, `${response.url}: HTTP ${response.status}`).toBe(true);
    return response;
  }
  return {
    async json<Value>(file: string) {
      return (await (await load(file)).json()) as Value;
    },
    async floats(file: string) {
      return new Float32Array(await (await load(`reference/${file}`)).arrayBuffer());
    },
    async weights(revision: string, reference: CheckpointReference) {
      const manifest = (await (await load('PROVENANCE.json')).json()) as CheckpointProvenance;
      expect(manifest.revision).toBe(revision);
      expect(reference.revision).toBe(revision);
      const file = 'model.safetensors';
      expect(manifest.files[file].sha256).toBe(reference.checkpointSha256);
      const bytes = await (await load(file)).arrayBuffer();
      expect(bytes.byteLength).toBe(manifest.files[file].size);
      // The Node inventory check hashes the same file. Avoid an additional archive-sized browser
      // allocation from SubtleCrypto's input copy while the float32 GPU weights are being uploaded.
      return bytes;
    }
  };
}

export function createCheckpointBuffers(device: Device) {
  const owned = new Set<Buffer>();
  const track = (buffer: Buffer) => {
    owned.add(buffer);
    return buffer;
  };
  return {
    input: (values: Float32Array | Uint32Array) => track(createInputBuffer(device, values)),
    output: (length = 1) => track(createOutputBuffer(device, length)),
    view<Format extends 'float32' | 'uint32'>(
      graph: GPUCommandGraph,
      name: string,
      buffer: Buffer,
      format: Format
    ) {
      return importGraphBuffer(graph, name, buffer, format, buffer.byteLength / 4);
    },
    destroyBuffer(buffer: Buffer) {
      if (owned.delete(buffer)) buffer.destroy();
    },
    destroy() {
      for (const buffer of owned) buffer.destroy();
      owned.clear();
    }
  };
}

export function expectActivation(
  name: string,
  actual: ArrayLike<number>,
  expected: ActivationSample,
  relativeLimit: number
) {
  expect(actual.length, name).toBe(expected.values.length);
  let errorSquared = 0;
  let referenceSquared = 0;
  for (const [index, value] of expected.values.entries()) {
    errorSquared += (actual[index] - value) ** 2;
    referenceSquared += value ** 2;
  }
  const relativeError = Math.sqrt(errorSquared / Math.max(referenceSquared, Number.MIN_VALUE));
  expect
    .soft(relativeError, `${name} sampled relative L2 error`)
    .toBeLessThanOrEqual(relativeLimit);
}

export function expectFirstLogits(
  actual: readonly number[],
  expected: Float32Array,
  maximumError: number
) {
  expect(actual).toHaveLength(expected.length);
  let difference = 0;
  for (const [index, value] of expected.entries()) {
    difference = Math.max(difference, Math.abs(actual[index] - value));
  }
  const topFive = (logits: ArrayLike<number>) =>
    Array.from({length: logits.length}, (_, index) => index)
      .sort((left, right) => logits[right] - logits[left] || left - right)
      .slice(0, 5);
  const actualTop = topFive(actual);
  const expectedTop = topFive(expected);
  expect.soft(actualTop[0], 'first-step argmax').toBe(expectedTop[0]);
  expect.soft(new Set(actualTop), 'first-step top-five set').toEqual(new Set(expectedTop));
  expect
    .soft(difference, 'maximum absolute first-step logit error')
    .toBeLessThanOrEqual(maximumError);
}

export function float32DotError(width: number) {
  // Each dot can round once per multiplication and once per addition. gamma(2n) bounds
  // absolute error relative to the sum of product magnitudes for a length-n float32 dot.
  const rounded = 2 * width * 2 ** -24;
  return rounded / (1 - rounded);
}

type CaptureRequest = {
  stage: string;
  weight: GraphDataView<'float32'>;
  sample: ActivationSample;
};
type Capture = {stage: string; sample: ActivationSample; buffer: Buffer};

/** Tap the public producer's existing commands, immediately after their weighted output pass. */
export function addCheckpointCaptures(
  graph: GPUCommandGraph,
  nodes: readonly GPUCommandNode[],
  buffers: ReturnType<typeof createCheckpointBuffers>,
  requests: readonly CaptureRequest[]
) {
  const inserted = new Map<string, GPUCommandNode[]>();
  const captures: Capture[] = [];
  for (const {stage, weight, sample} of requests) {
    const length = sample.shape.reduce((product, axis) => product * axis, 1);
    const candidates = nodes.flatMap(node => {
      const resources = node.resources ?? [];
      if (
        !resources.some(
          resource =>
            'buffer' in resource &&
            resource.buffer instanceof GraphDataView &&
            resource.buffer.buffer.id === weight.buffer.id &&
            resource.usage === 'storage-read'
        )
      )
        return [];
      return resources.flatMap(resource => {
        if (
          'buffer' in resource &&
          resource.buffer instanceof GraphDataView &&
          resource.buffer.format === 'float32' &&
          resource.buffer.length === length &&
          (resource.usage === 'storage-write' || resource.usage === 'storage-read-write')
        ) {
          return [{node, view: resource.buffer as GraphDataView<'float32'>}];
        }
        return [];
      });
    });
    expect(
      candidates.map(candidate => candidate.node.id),
      stage + ' producer'
    ).toHaveLength(1);
    const [{node, view}] = candidates;
    const indices = buffers.input(Uint32Array.from(sample.indices));
    const result = buffers.output(sample.indices.length);
    const id = `capture-${stage}`;
    const capture = createWGSLKernelNode(graph, {
      id,
      operation: 'CheckpointActivationSample',
      invocationCount: sample.indices.length,
      bindings: [
        getWGSLKernelBinding('source', view),
        getWGSLKernelBinding('indices', buffers.view(graph, `${id}-indices`, indices, 'uint32')),
        getWGSLKernelBinding(
          'result',
          buffers.view(graph, `${id}-result`, result, 'float32'),
          'read_write'
        )
      ],
      body: 'result[resultOffset + index] = source[sourceOffset + indices[indicesOffset + index]];'
    });
    expect(
      sample.indices.every(index => index >= 0 && index < length),
      stage
    ).toBe(true);
    inserted.set(node.id, [...(inserted.get(node.id) ?? []), {...capture, dependsOn: [node.id]}]);
    captures.push({stage, sample, buffer: result});
  }
  graph.add(nodes.flatMap(node => [node, ...(inserted.get(node.id) ?? [])]));
  return captures;
}

export async function expectCaptures(captures: readonly Capture[], relativeLimit: number) {
  for (const {stage, sample, buffer} of captures) {
    expectActivation(stage, await readFloat32(buffer), sample, relativeLimit);
  }
}
