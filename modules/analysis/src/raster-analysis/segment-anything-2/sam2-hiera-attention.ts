// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MobileSAMImage} from '../segment-anything/mobile-sam-kernels';
import type {MobileSAMTensor} from '../segment-anything/mobile-sam-program';
import type {SAM2Program} from './sam2-program';

// Keep packed QKV and attention summaries within portable storage binding sizes.
const MAXIMUM_WINDOWS_PER_BATCH = 256;
// 128 queries × 4 heads × 256 key tiles × 99 summary words stays below 50 MiB.
const MAXIMUM_GLOBAL_QUERY_ROWS = 128;

function partitionSAM2Windows(
  program: SAM2Program,
  name: string,
  image: MobileSAMImage,
  windowSide: number,
  firstWindow: number,
  windowCount: number
) {
  const {side, channels, data: source} = image;
  const windowsPerSide = Math.ceil(side / windowSide);
  const windowCells = windowSide ** 2;
  const destination = program.allocate(name, windowCount * windowCells * channels, 'float32');
  program.kernel(
    name,
    {source},
    {destination},
    destination.length,
    /* wgsl */ `
    let pixel = index / ${channels}u;
    let windowIndex = pixel / ${windowCells}u + ${firstWindow}u;
    let cell = pixel % ${windowCells}u;
    let column = windowIndex % ${windowsPerSide}u * ${windowSide}u + cell % ${windowSide}u;
    let row = windowIndex / ${windowsPerSide}u * ${windowSide}u + cell / ${windowSide}u;
    var value = 0.0;
    if (column < ${side}u && row < ${side}u) {
      value = source[sourceOffset + (row * ${side}u + column) * ${channels}u + index % ${channels}u];
    }
    destination[destinationOffset + index] = value;
  `
  );
  return destination;
}

function attendSAM2Windows(
  program: SAM2Program,
  name: string,
  projected: MobileSAMTensor,
  windowSide: number,
  windowCount: number,
  channels: number,
  headCount: number,
  stride: number
) {
  const headWidth = channels / headCount;
  const querySide = windowSide / stride;
  const queryCount = querySide ** 2;
  const keyCount = windowSide ** 2;
  const lead = windowCount * channels;
  const query = program.allocate(`${name}-queries`, lead * queryCount, 'float32');
  const key = program.allocate(`${name}-keys`, lead * keyCount, 'float32');
  const values = program.allocate(`${name}-values`, key.length, 'float32');
  // Checkpoint QKV is [window, cell, (Q,K,V), head, channel]. The shared kernel
  // uses [window, head, cell, channel]. Only Q is max-pooled, after the linear bias.
  program.kernel(
    `${name}-split-qkv`,
    {projected},
    {query, key, values},
    key.length,
    /* wgsl */ `
    let channel = index % ${headWidth}u;
    let keyCell = index / ${headWidth}u % ${keyCount}u;
    let keyWindowHead = index / ${headWidth * keyCount}u;
    let keyRow = keyWindowHead / ${headCount}u * ${keyCount}u + keyCell;
    let keyChannel = keyWindowHead % ${headCount}u * ${headWidth}u + channel;
    let keyBase = projectedOffset + keyRow * ${3 * channels}u + keyChannel;
    key[keyOffset + index] = projected[keyBase + ${channels}u];
    values[valuesOffset + index] = projected[keyBase + ${2 * channels}u];
    if (index < ${query.length}u) {
      let queryCell = index / ${headWidth}u % ${queryCount}u;
      let queryWindowHead = index / ${headWidth * queryCount}u;
      let queryWindow = queryWindowHead / ${headCount}u;
      let queryChannel = queryWindowHead % ${headCount}u * ${headWidth}u + channel;
      let sourceCell = queryCell / ${querySide}u * ${stride * windowSide}u +
        queryCell % ${querySide}u * ${stride}u;
      let queryBase = projectedOffset + (queryWindow * ${keyCount}u + sourceCell) * ${3 * channels}u + queryChannel;
      var maximum = projected[queryBase];
      ${
        stride === 2
          ? `
        maximum = max(maximum, projected[queryBase + ${3 * channels}u]);
        maximum = max(maximum, projected[queryBase + ${windowSide * 3 * channels}u]);
        maximum = max(maximum, projected[queryBase + ${(windowSide + 1) * 3 * channels}u]);
      `
          : ''
      }
      query[queryOffset + index] = maximum;
    }
  `
  );
  return program.attention(
    `${name}-window-attention`,
    {windowCount, headCount, queryCount, keyCount, headWidth},
    query,
    key,
    values
  );
}

export function planSAM2WindowAttention(
  program: SAM2Program,
  name: string,
  normalized: MobileSAMImage,
  channels: number,
  heads: number,
  windowSide: number,
  stride: number
) {
  const {side, channels: inputChannels} = normalized;
  const windowsPerSide = Math.ceil(side / windowSide);
  const totalWindows = windowsPerSide ** 2;
  const querySide = windowSide / stride;
  const queryCount = querySide ** 2;
  const headWidth = channels / heads;
  const outputSide = side / stride;
  const destination = program.allocate(
    `${name}-unpartitioned`,
    outputSide ** 2 * channels,
    'float32'
  );
  const weight = program.weight(
    `${name}.attn.qkv.weight`,
    [3 * channels, inputChannels],
    'transpose'
  );
  const bias = program.weight(`${name}.attn.qkv.bias`, [3 * channels]);
  for (let firstWindow = 0; firstWindow < totalWindows; firstWindow += MAXIMUM_WINDOWS_PER_BATCH) {
    const windowCount = Math.min(MAXIMUM_WINDOWS_PER_BATCH, totalWindows - firstWindow);
    const batch = `${name}-windows-${firstWindow}`;
    const partitioned = partitionSAM2Windows(
      program,
      batch,
      normalized,
      windowSide,
      firstWindow,
      windowCount
    );
    const rows = windowCount * windowSide ** 2;
    const projected = program.allocate(`${batch}-projected`, rows * 3 * channels, 'float32');
    program.multiply(partitioned, weight, rows, inputChannels, 3 * channels, projected);
    program.kernel(
      `${batch}-qkv-bias`,
      {weights: program.weightTensor(bias)},
      {projected},
      projected.length,
      /* wgsl */ `
      projected[projectedOffset + index] += weights[weightsOffset + ${bias.offset}u + index % ${3 * channels}u];
    `
    );
    const attended = attendSAM2Windows(
      program,
      batch,
      projected,
      windowSide,
      windowCount,
      channels,
      heads,
      stride
    );
    program.kernel(
      `${batch}-scatter`,
      {attended},
      {destination},
      attended.length,
      /* wgsl */ `
      let channel = index % ${headWidth}u + index / ${headWidth * queryCount}u % ${heads}u * ${headWidth}u;
      let cell = index / ${headWidth}u % ${queryCount}u;
      let windowIndex = index / ${queryCount * channels}u + ${firstWindow}u;
      let column = windowIndex % ${windowsPerSide}u * ${querySide}u + cell % ${querySide}u;
      let row = windowIndex / ${windowsPerSide}u * ${querySide}u + cell / ${querySide}u;
      if (column < ${outputSide}u && row < ${outputSide}u) {
        destination[destinationOffset + (row * ${outputSide}u + column) * ${channels}u + channel] =
          attended[attendedOffset + index];
      }
    `
    );
  }
  return destination;
}

export function attendSAM2Global(
  program: SAM2Program,
  name: string,
  projected: MobileSAMTensor,
  rows: number,
  channels: number,
  headCount: number
) {
  const headWidth = channels / headCount;
  const key = program.allocate(`${name}-global-keys`, rows * channels, 'float32');
  const values = program.allocate(`${name}-global-values`, key.length, 'float32');
  program.kernel(
    `${name}-split-global-keys-and-values`,
    {projected},
    {key, values},
    key.length,
    /* wgsl */ `
    let row = index / ${headWidth}u % ${rows}u;
    let channel = index / ${headWidth * rows}u * ${headWidth}u + index % ${headWidth}u;
    let base = projectedOffset + row * ${3 * channels}u + channel;
    key[keyOffset + index] = projected[base + ${channels}u];
    values[valuesOffset + index] = projected[base + ${2 * channels}u];
  `
  );
  const destination = program.allocate(`${name}-global-response`, key.length, 'float32');
  for (let firstRow = 0; firstRow < rows; firstRow += MAXIMUM_GLOBAL_QUERY_ROWS) {
    const queryCount = Math.min(MAXIMUM_GLOBAL_QUERY_ROWS, rows - firstRow);
    const part = `${name}-rows-${firstRow}`;
    const query = program.allocate(`${part}-query`, queryCount * channels, 'float32');
    program.kernel(
      query.name,
      {projected},
      {query},
      query.length,
      /* wgsl */ `
      let row = index / ${headWidth}u % ${queryCount}u + ${firstRow}u;
      let channel = index / ${headWidth * queryCount}u * ${headWidth}u + index % ${headWidth}u;
      query[queryOffset + index] = projected[projectedOffset + row * ${3 * channels}u + channel];
    `
    );
    const response = program.attention(
      `${part}-attention`,
      {windowCount: 1, headCount, queryCount, keyCount: rows, headWidth},
      query,
      key,
      values
    );
    program.kernel(
      `${part}-publish`,
      {response},
      {destination},
      response.length,
      /* wgsl */ `
      let row = index / ${headWidth}u % ${queryCount}u + ${firstRow}u;
      let channel = index / ${headWidth * queryCount}u * ${headWidth}u + index % ${headWidth}u;
      destination[destinationOffset + row * ${channels}u + channel] = response[responseOffset + index];
    `
    );
  }
  return destination;
}

export function poolSAM2Shortcut(
  program: SAM2Program,
  name: string,
  source: MobileSAMTensor,
  side: number,
  channels: number
) {
  const outputSide = side / 2;
  const destination = program.allocate(name, outputSide ** 2 * channels, 'float32');
  program.kernel(
    name,
    {source},
    {destination},
    destination.length,
    /* wgsl */ `
    let pixel = index / ${channels}u;
    let column = pixel % ${outputSide}u * 2u;
    let row = pixel / ${outputSide}u * 2u;
    let base = sourceOffset + (row * ${side}u + column) * ${channels}u + index % ${channels}u;
    destination[destinationOffset + index] = max(
      max(source[base], source[base + ${channels}u]),
      max(source[base + ${side * channels}u], source[base + ${(side + 1) * channels}u])
    );
  `
  );
  return destination;
}
