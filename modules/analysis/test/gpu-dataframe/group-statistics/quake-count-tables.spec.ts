// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {addQuakeCountTables} from '../../../../../examples/deck/spatial-analysis-showcase/src/scenes/time/quake-count-tables';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUGroupStatistics} from '../../../src/dataframe-analysis/group-statistics';
import {
  createInputBuffer,
  createOutputBuffer,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it.each([
  512, 513
])('replays the quake scene counts and depth summary for %i rows', async rowCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const classBinCount = 192;
  const magnitudeBinCount = 50;
  const distanceBinCount = 64;
  const buffers: Buffer[] = [];
  const own = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const makeKeys = (bins: number) =>
    own(
      createInputBuffer(
        device,
        Uint32Array.from({length: rowCount}, (_, row) =>
          row < 3 ? [bins - 1, bins, 0xffffffff][row] : row % bins
        )
      )
    );
  const classKeys = makeKeys(classBinCount);
  const magnitudeKeys = makeKeys(magnitudeBinCount);
  const distanceKeys = makeKeys(distanceBinCount);
  const mask = own(createInputBuffer(device, new Uint32Array(rowCount).fill(7)));
  const depths = own(
    createInputBuffer(
      device,
      Float32Array.from({length: rowCount}, (_, row) => row % 101)
    )
  );
  const probabilities = new GPUParameterBuffer(device, {
    id: 'quake-percentiles',
    format: 'float32',
    length: 3,
    values: new Float32Array([0.25, 0.5, 0.75])
  });
  const graphs: ReturnType<GPUCommandGraph['compile']>[] = [];
  const build = (published: boolean) => {
    const graph = new GPUCommandGraph(device);
    const keysView = (id: string, buffer: Buffer) =>
      importGraphBuffer(graph, id, buffer, 'uint32', rowCount);
    const selection = keysView('mask', mask);
    const output = <Format extends 'uint32' | 'float32'>(
      id: string,
      format: Format,
      rows: number
    ) => {
      const buffer = own(createOutputBuffer(device, rows));
      return {
        buffer,
        view: importGraphBuffer(graph, id, buffer, format, rows)
      };
    };
    const table = (id: string, rows: number) => ({
      keys: createTransientView(graph, `${id}-keys`, 'uint32', rows),
      status: {
        count: createTransientView(graph, `${id}-count`, 'uint32', 1),
        overflow: createTransientView(graph, `${id}-overflow`, 'uint32', 1)
      }
    });
    const distanceCounts = output('distance-counts', 'uint32', distanceBinCount);
    const means = output('depth-means', 'float32', distanceBinCount);
    const deviations = output('depth-deviations', 'float32', distanceBinCount);
    const quantiles = output('depth-percentiles', 'float32', distanceBinCount * 3);
    graph.add(
      new GPUGroupStatistics({
        id: 'quake-depth-by-distance',
        keys: keysView('key-distance', distanceKeys),
        mask: selection,
        keyCount: distanceBinCount,
        variance: 'sample',
        probabilities: probabilities.importToGraph(graph),
        columns: [
          {
            values: importGraphBuffer(graph, 'depths', depths, 'float32', rowCount),
            statistics: ['mean', 'standardDeviation', 'percentiles'],
            output: {
              mean: means.view,
              standardDeviation: deviations.view,
              quantiles: quantiles.view
            }
          }
        ],
        output: {
          ...table('distance', distanceBinCount),
          rowCount: distanceCounts.view
        }
      })
    );
    const classCounts = output('class-counts', 'uint32', classBinCount);
    const magnitudeCounts = output('magnitude-table-counts', 'uint32', magnitudeBinCount);
    const classKeyView = keysView('key-class', classKeys);
    const magnitudeKeyView = keysView('key-magnitude', magnitudeKeys);
    if (published) {
      addQuakeCountTables(graph, {
        id: 'quake',
        classKeys: classKeyView,
        magnitudeKeys: magnitudeKeyView,
        mask: selection,
        classCounts: classCounts.view,
        magnitudeCounts: magnitudeCounts.view,
        createLegacyOutput: table
      });
    } else {
      graph.add(
        new GPUGroupStatistics({
          id: 'quake-class-by-distance',
          keys: classKeyView,
          mask: selection,
          keyCount: classBinCount,
          columns: [],
          output: {
            ...table('class', classBinCount),
            rowCount: classCounts.view
          }
        })
      );
      graph.add(
        new GPUGroupStatistics({
          id: 'quake-magnitude-counts',
          keys: magnitudeKeyView,
          keyCount: magnitudeBinCount,
          columns: [],
          output: {
            ...table('magnitude-table', magnitudeBinCount),
            rowCount: magnitudeCounts.view
          }
        })
      );
    }
    const compiled = graph.compile();
    graphs.push(compiled);
    for (const id of ['quake-class-by-distance', 'quake-magnitude-counts']) {
      expect(compiled.preflight.nodes.filter(node => node.id.startsWith(`${id}-`))).toHaveLength(
        published && rowCount === 512 ? 2 : 13
      );
    }
    return async () => {
      submitGraph(device, compiled, undefined);
      return await Promise.all(
        [distanceCounts, means, deviations, quantiles, classCounts, magnitudeCounts].map(
          async ({buffer}) => {
            const bytes = await buffer.readAsync();
            return Array.from(
              new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
            );
          }
        )
      );
    };
  };
  try {
    const reference = build(false);
    const published = build(true);
    const selected = await published();
    expect(selected).toEqual(await reference());
    expect(selected[4][classBinCount - 1]).toBeGreaterThan(0);
    expect(selected[5][magnitudeBinCount - 1]).toBeGreaterThan(0);
    expect(selected[4].reduce((total, count) => total + count)).toBe(rowCount - 2);
    expect(selected[5].reduce((total, count) => total + count)).toBe(rowCount - 2);

    mask.write(new Uint32Array(rowCount));
    const cleared = await published();
    expect(cleared).toEqual(await reference());
    expect(cleared[0]).toEqual(new Array(distanceBinCount).fill(0));
    expect(cleared[4]).toEqual(new Array(classBinCount).fill(0));
    expect(cleared[5]).toEqual(selected[5]);
  } finally {
    for (const graph of graphs) graph.destroy();
    probabilities.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
