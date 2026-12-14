// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {GPUPartitionWindows} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic
} from '@luma-contributors/analysis/raster-analysis';
import type {packRankInput} from './column-rank';
import {bind, type ColumnGraph, type ColumnView} from './column-graph';
import {readUint32Buffer} from './pack';

/**
 * SQL rank gives the first position of a tie. Reversing the order gives its
 * last position measured from the other end. Average those positions in the
 * original row order. Resident consumers keep every intermediate on the GPU.
 */
export function addRank(
  {graph, storage, checkHostReadback}: ColumnGraph,
  output: ColumnView,
  {upper, lower}: ReturnType<typeof packRankInput>,
  signal: AbortSignal
) {
  const count = upper.length;
  const valid = Uint32Array.from(upper, word => Number(word !== 0xffffffff));
  const finite = valid.reduce((total, flag) => total + flag, 0);
  const timestampValidity = bind(graph, storage('rank-valid', valid), 'uint32');
  const partitionIds = bind(graph, storage('rank-partition', new Uint32Array(count)), 'uint32');
  const values = bind(graph, storage('rank-observations', new Float32Array(count)), 'float32');
  function position(id: string, reverse: boolean) {
    // The window contributor accepts signed int64 (low, high). Convert the
    // unsigned ordering by flipping its sign bit. Complement for descending.
    const words = new Uint32Array(2 * count);
    const flip = reverse ? 0xffffffff : 0;
    for (let index = 0; index < count; index++) {
      words[index * 2] = lower[index] ^ flip;
      words[index * 2 + 1] = upper[index] ^ flip ^ 0x80000000;
    }
    const buffer = storage(id, words);
    const timestamps = graph.createDataView(
      graph.importBuffer(
        {
          id: buffer.id,
          usage: buffer.usage,
          byteLength: buffer.byteLength
        },
        buffer
      ),
      {format: 'uint32x2', length: count}
    );
    const rank = createTransientView(graph, id + '-rank', 'uint32', count);
    const countBuffer = checkHostReadback ? storage(id + '-count', 1) : undefined;
    const countView = countBuffer
      ? bind(graph, countBuffer, 'uint32')
      : createTransientView(graph, id + '-count', 'uint32', 1);
    if (countBuffer) {
      checkHostReadback?.(async () => {
        const [written] = await readUint32Buffer(countBuffer, signal, 1);
        if (written !== count)
          throw new Error(`GPUPartitionWindows ${id} rank wrote ${written} of ${count} rows.`);
      });
    }
    graph.add(
      new GPUPartitionWindows({
        id,
        partitionIds,
        timestamps,
        timestampValidity,
        values,
        output: {
          rank,
          lag: createTransientView(graph, id + '-lag', 'float32', count),
          lead: createTransientView(graph, id + '-lead', 'float32', count),
          sum: createTransientView(graph, id + '-sum', 'float32', count),
          validity: createTransientView(graph, id + '-flags', 'uint32x3', count),
          status: {count: countView}
        }
      })
    );
    // The null peer group sorts last in both directions, with rank finite + 1.
    const lookup = Float32Array.from({length: count + 1}, (_, index) =>
      index === 0 || index > finite ? NaN : reverse ? finite + 1 - index : index
    );
    const positions = createTransientView(graph, id + '-positions', 'float32', count);
    graph.add(
      new GPUGather({
        id: id + '-lookup',
        source: bind(graph, storage(id + '-index', lookup), 'float32'),
        indices: rank,
        output: positions
      })
    );
    return positions;
  }
  const first = position('ascending', false);
  const last = position('descending', true);
  const parameters = getGPURasterArithmeticParameterValues({
    operation: 'add',
    scaleA: 0.5,
    scaleB: 0.5
  });
  graph.add(
    new GPURasterArithmetic({
      id: 'average-rank',
      cellCount: count,
      a: first,
      b: last,
      parameters: bind(graph, storage('rank-parameters', parameters), 'float32'),
      output: {values: output}
    })
  );
}
