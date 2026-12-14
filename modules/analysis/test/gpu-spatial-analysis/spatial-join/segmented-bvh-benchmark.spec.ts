// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// yarn test-benchmarks --silent=false segmented-bvh-benchmark.spec.ts
// Independent unsorted right-hand feature sets with CPU-known sizes. A prepared join with
// partition metadata still needs one whole-domain hierarchy for cross-partition queries.
import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView} from '@luma.gl/graph/api';
import {type GPUBVHSegment, GPUSegmentedBVH} from '@luma.gl/graph/gpu-spatial-index';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getFeatureBVHNodes} from '../../../src/gpu-spatial-analysis/spatial-join/spatial-join-passes';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createSegments} from './spatial-join-query-order-fixtures';

const SAMPLE_COUNT = 7;

async function compareRefits(device: Device, capacities: number[]) {
  let sourceCount = 0;
  let nodeCount = 0;
  let leafCount = 0;
  const segments: GPUBVHSegment[] = capacities.map((leafCapacity, metadataOffset) => {
    const segment = {
      sourceOffset: sourceCount,
      sourceCount: leafCapacity - (metadataOffset % 5),
      nodeOffset: nodeCount,
      leafOffset: leafCount,
      metadataOffset,
      leafCapacity
    };
    sourceCount += segment.sourceCount;
    nodeCount += leafCapacity * 2 - 1;
    leafCount += leafCapacity;
    return segment;
  });
  const features = createSegments(sourceCount, 1000, 142);
  const minima = Float32Array.from(
    features.flatMap(([start, end]) => start.map((value, axis) => Math.min(value, end[axis])))
  );
  const maxima = Float32Array.from(
    features.flatMap(([start, end]) => start.map((value, axis) => Math.max(value, end[axis])))
  );
  const resources: {destroy(): void}[] = [];
  function retain<Resource extends {destroy(): void}>(resource: Resource) {
    resources.push(resource);
    return resource;
  }
  async function compile(mode: 'independent' | 'segmented') {
    const graph = retain(new GPUCommandGraph(device, {id: mode}));
    const minimumBuffer = retain(createInputBuffer(device, minima));
    const maximumBuffer = retain(createInputBuffer(device, maxima));
    const output = (length: number) => retain(createOutputBuffer(device, length));
    const minimumNodes = output(2 * nodeCount);
    const maximumNodes = output(2 * nodeCount);
    const children = output(2 * nodeCount);
    const identities = output(leafCount);
    const counts = output(segments.length);
    const overflows = output(segments.length);
    const views = {
      minima: importGraphBuffer(graph, 'minima', minimumBuffer, 'float32x2'),
      maxima: importGraphBuffer(graph, 'maxima', maximumBuffer, 'float32x2'),
      nodeMinima: importGraphBuffer(graph, 'node-minima', minimumNodes, 'float32x2'),
      nodeMaxima: importGraphBuffer(graph, 'node-maxima', maximumNodes, 'float32x2'),
      nodeChildren: importGraphBuffer(graph, 'children', children, 'uint32x2'),
      leafIds: importGraphBuffer(graph, 'identities', identities, 'uint32'),
      counts: importGraphBuffer(graph, 'counts', counts, 'uint32'),
      overflows: importGraphBuffer(graph, 'overflows', overflows, 'uint32')
    };
    function slice<Format extends 'float32x2' | 'uint32x2' | 'uint32'>(
      view: GPUGraphDataView<Format>,
      first: number,
      length: number
    ) {
      return graph.createDataView(view.buffer, {
        format: view.format,
        byteOffset: first * view.rowByteLength,
        length
      });
    }
    if (mode === 'segmented') {
      graph.add(new GPUSegmentedBVH({...views, segments}));
    } else {
      for (const {
        sourceOffset,
        sourceCount,
        leafCapacity,
        nodeOffset,
        leafOffset,
        metadataOffset
      } of segments) {
        const length = 2 * leafCapacity - 1;
        const {nodes} = getFeatureBVHNodes(
          graph,
          `batch-${metadataOffset}`,
          slice(views.minima, sourceOffset, sourceCount),
          slice(views.maxima, sourceOffset, sourceCount),
          leafCapacity,
          undefined,
          {
            nodeMinima: slice(views.nodeMinima, nodeOffset, length),
            nodeMaxima: slice(views.nodeMaxima, nodeOffset, length),
            nodeChildren: slice(views.nodeChildren, nodeOffset, length),
            leafIds: slice(views.leafIds, leafOffset, leafCapacity),
            count: slice(views.counts, metadataOffset, 1),
            overflow: slice(views.overflows, metadataOffset, 1)
          }
        );
        graph.add(nodes);
      }
    }
    const compiled = retain(await graph.compileAsync());
    return {
      mode,
      nodes: compiled.preflight.nodes.length,
      samples: [] as number[],
      async submit() {
        const start = performance.now();
        submitGraph(device, compiled);
        await (device.handle as GPUDevice).queue.onSubmittedWorkDone();
        return performance.now() - start;
      },
      async check() {
        minimumBuffer.write(minima);
        maximumBuffer.write(maxima);
        await this.submit();
        const lower = await readFloat32(minimumNodes);
        const upper = await readFloat32(maximumNodes);
        expect(await readUint32(counts)).toEqual(segments.map(segment => segment.sourceCount));
        expect(await readUint32(overflows)).toEqual(segments.map(() => 0));
        for (const {sourceOffset, sourceCount, nodeOffset} of segments) {
          for (const axis of [0, 1]) {
            const indices = Array.from(
              {length: sourceCount},
              (_, row) => 2 * (sourceOffset + row) + axis
            );
            expect(lower[2 * nodeOffset + axis]).toBe(
              Math.min(...indices.map(index => minima[index]))
            );
            expect(upper[2 * nodeOffset + axis]).toBe(
              Math.max(...indices.map(index => maxima[index]))
            );
          }
        }
        return {
          lower,
          upper,
          children: await readUint32(children),
          identities: await readUint32(identities)
        };
      }
    };
  }
  try {
    const independent = await compile('independent');
    const segmented = await compile('segmented');
    // Check both the initial build and a refit of the same storage after moving all features.
    expect(await segmented.check()).toEqual(await independent.check());
    for (const bounds of [minima, maxima]) {
      for (let index = 0; index < bounds.length; index++) bounds[index] += 64;
    }
    expect(await independent.check()).toEqual(await segmented.check());
    // Alternate order. Host elapsed time includes encode, submit and queue completion only.
    for (let repeat = 0; repeat < SAMPLE_COUNT; repeat++) {
      for (const run of repeat % 2 ? [independent, segmented] : [segmented, independent]) {
        run.samples.push(await run.submit());
      }
    }
    return [independent, segmented].map(({mode, nodes, samples}) => ({
      mode,
      nodes,
      batches: segments.length,
      capacities: [...new Set(capacities)],
      sourceCount,
      medianMilliseconds: samples.sort((left, right) => left - right)[
        Math.floor(samples.length / 2)
      ]
    }));
  } finally {
    for (const resource of resources.reverse()) resource.destroy();
  }
}

it('compares feature BVH refits for independent right-hand batches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const capacities of [
    [64],
    Array<number>(32).fill(64),
    Array.from({length: 32}, (_, index) => [16, 32, 64, 128][index % 4])
  ]) {
    const results = await compareRefits(device, capacities);
    // eslint-disable-next-line no-console
    console.log('FEATURE_BVH_REFIT', JSON.stringify(results));
  }
}, 120_000);
