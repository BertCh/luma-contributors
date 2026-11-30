// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPURasterContrastEqualization,
  getGPURasterContrastEqualizationParameterValues
} from '../../../src/raster-analysis/raster-contrast-equalization';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it('equalizes a raster and reflected population beyond the old 2^24 envelopes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 4097;
  const height = 4096;
  const length = width * height;
  const graph = new GPUCommandGraph(device);
  // WebGPU initializes the input to zero: no cell-proportional CPU fixture/readback arrays.
  const source = createOutputBuffer(device, length);
  const values = createOutputBuffer(device, length);
  const validity = createOutputBuffer(device, length);
  const approximation = createOutputBuffer(device, 1);
  const parameters = createInputBuffer(
    device,
    getGPURasterContrastEqualizationParameterValues({clipLimit: 0})
  );
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPURasterContrastEqualization({
        grid: {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
        input: {
          id: 'constant',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'constant', source, 'float32', length)
          }
        },
        tileWidth: 256,
        tileHeight: 256,
        binCount: 2,
        parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32', 8),
        output: {
          values: importGraphBuffer(graph, 'values', values, 'float32', length),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', length),
          status: {
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32', 1)
          }
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    // Every reflected tile is constant: its occupied bin's CDF is exactly one, independently
    // of tile shape and interpolation. Include row/tile boundaries and the last reflected tile.
    for (const cell of [0, 255, 256, width - 1, width, Math.floor(length / 2), length - 1]) {
      const bytes = await values.readAsync(cell * 4, 4);
      expect(new Float32Array(bytes.buffer, bytes.byteOffset, 1)[0]).toBe(1);
      const flags = await validity.readAsync(cell * 4, 4);
      expect(new Uint32Array(flags.buffer, flags.byteOffset, 1)[0]).toBe(1);
    }
    expect(await readUint32(approximation, 1)).toEqual([1]);
  } finally {
    compiled?.destroy();
    for (const buffer of [source, values, validity, approximation, parameters]) buffer.destroy();
  }
}, 120000);

it('interpolates a histogram-match CDF between adjacent prefixes above 2^24', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const grid = {
    width: 2,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0] as const,
    pixelInterpretation: 'point' as const
  };
  const source = createInputBuffer(device, Float32Array.of(0, 1));
  const parameters = createInputBuffer(
    device,
    getGPURasterContrastEqualizationParameterValues({
      referenceDomain: [0, 128]
    })
  );
  const values = createOutputBuffer(device, 2);
  const validity = createOutputBuffer(device, 2);
  const approximation = createOutputBuffer(device, 1);
  const input = {
    id: 'source',
    format: 'float32' as const,
    storage: {
      kind: 'buffer' as const,
      values: importGraphBuffer(graph, 'source', source, 'float32', 2)
    }
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const nodes = new GPURasterContrastEqualization({
      grid,
      input,
      mode: 'match-histograms',
      binCount: 129,
      reference: {grid, input},
      parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32', 8),
      output: {
        values: importGraphBuffer(graph, 'values', values, 'float32', 2),
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 2),
        status: {
          approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32', 1)
        }
      }
    }).getCommandNodes(graph);
    const mapping = nodes.find(node => node.id.endsWith('-mapping'))!;
    const mappingViews = mapping.resources?.flatMap(resource =>
      'buffer' in resource && 'format' in resource.buffer ? [resource.buffer] : []
    );
    const cumulative = mappingViews?.find(view => view.buffer.id.endsWith('-cumulative'))!;
    const counts = mappingViews?.find(view => view.buffer.id.endsWith('-counts'))!;
    graph.add(nodes[0]);
    // Supply synthetic global prefixes to the production mapping. Source has twice the reference
    // population, so its first knot is exactly halfway between reference prefixes 2^24 and 2^24+1.
    const threshold = 2 ** 24;
    const sourceCount = 2 * (threshold + 2);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'seed-large-prefixes',
        operation: 'HistogramMatchPrefixProbe',
        invocationCount: cumulative.length,
        bindings: [
          {name: 'cumulative', view: cumulative, type: 'u32', access: 'read_write'},
          {name: 'counts', view: counts, type: 'u32', access: 'read_write'}
        ],
        body: `var prefix = ${sourceCount}u;
if (index == 0u) { prefix = ${2 * threshold + 1}u; }
if (index >= 129u) { prefix += ${threshold}u + min(index - 129u, 2u); }
cumulative[cumulativeOffset + index] = prefix;
if (index < 2u) { counts[countsOffset + index] = select(${threshold + 2}u, ${sourceCount}u, index == 0u); }`
      })
    );
    graph.add(mapping);
    graph.add(nodes.at(-1)!);
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(validity, 2)).toEqual([1, 1]);
    expect(await readFloat32(values, 2)).toEqual([0.5, 2]);
  } finally {
    compiled?.destroy();
    for (const buffer of [source, parameters, values, validity, approximation]) buffer.destroy();
  }
});
