// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUNeuralActivation,
  GPUNeuralConvolution,
  GPUNeuralDepthwiseConvolution
} from '../../analysis-core/neural-kernels/index';
import {planNeuralAttention} from '../../analysis-core/neural-kernels/neural-attention-wgsl';
import type {Florence2Binding, Florence2FloatView, Florence2Nodes} from './florence2-nodes';
import type {Florence2Model} from './florence2-parameters';

type VisionTensor = {values: Florence2FloatView; rows: number; width: number};

/** Plan whole-window batches with the same scratch layout as the delegated attention kernel. */
export function planFlorence2VisionAttention(
  id: string,
  device: Device,
  model: Florence2Model,
  stageSizes: readonly number[]
): number[] {
  const {windowSize} = model;
  const windowArea = windowSize ** 2;
  const bindingWordLimit = Math.floor(
    Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 4
  );
  return model.visionStages.map(({width, headCount, groupCount}, index) => {
    const size = stageSizes[index];
    const windowCount = Math.ceil(size / windowSize) ** 2;
    const windowWidth = width / headCount;
    const windowPlan = {
      batchSize: 1,
      headCount,
      queryCount: windowArea,
      keyCount: windowArea,
      queryWidth: windowWidth,
      valueWidth: windowWidth,
      parameters: false
    };
    const windowId = `${id} model.visionStages[${index}].windowAttention`;
    const single = planNeuralAttention(windowId, device, windowPlan);
    const wordsPerWindow = Math.max(single.leadingScratch, 3 * windowArea * width);
    const batchSize = Math.min(windowCount, Math.floor(bindingWordLimit / wordsPerWindow));
    // The direct Q/K/V projection also occupies storage even when attention needs no summary.
    validateCapacity(
      id,
      `model.visionStages[${index}].windowAttention batch size`,
      batchSize,
      1,
      windowCount
    );
    planNeuralAttention(windowId, device, {...windowPlan, batchSize});
    const groupWidth = width / groupCount;
    planNeuralAttention(`${id} model.visionStages[${index}].channelAttention`, device, {
      batchSize: 1,
      headCount: groupCount,
      queryCount: groupWidth,
      keyCount: groupWidth,
      queryWidth: size ** 2,
      valueWidth: size ** 2,
      parameters: false
    });
    return batchSize;
  });
}

function moveChannels<Parameters>(
  builder: Florence2Nodes<Parameters>,
  source: VisionTensor,
  toPlanar: boolean
): VisionTensor {
  const {rows, width} = source;
  const values = builder.float('image-layout', rows * width);
  builder.kernel(
    'image-layout',
    rows * width,
    [
      ['source', source.values],
      ['destination', values, 'read_write']
    ],
    `
    let planar = index % ${width}u * ${rows}u + index / ${width}u;
    destination[destinationOffset + ${toPlanar ? 'planar' : 'index'}] =
      source[sourceOffset + ${toPlanar ? 'index' : 'planar'}];
  `
  );
  return {...source, values};
}

function applyDepthwise<Parameters>(
  builder: Florence2Nodes<Parameters>,
  source: VisionTensor,
  name: string,
  size: number
): VisionTensor {
  const planar = moveChannels(builder, source, true);
  const values = builder.float('depthwise', source.rows * source.width);
  builder.add(
    new GPUNeuralDepthwiseConvolution({
      id: builder.name('depthwise'),
      device: builder.graph.device,
      shape: {
        batchSize: 1,
        inputChannels: source.width,
        outputChannels: source.width,
        inputHeight: size,
        inputWidth: size,
        kernelHeight: 3,
        kernelWidth: 3,
        paddingX: 1,
        paddingY: 1
      },
      input: planar.values,
      residual: planar.values,
      weights: {format: 'float32', values: builder.weight(`${name}.weight`)},
      bias: builder.weight(`${name}.bias`),
      output: builder.output(values)
    })
  );
  return moveChannels(builder, {...source, values}, false);
}

/** @internal Declares the partition, attention and crop for each window batch. */
export function windowAttention<Parameters>(
  builder: Florence2Nodes<Parameters>,
  source: VisionTensor,
  name: string,
  size: number,
  windowSize: number,
  headCount: number,
  maximumWindowBatch: number
): VisionTensor {
  const {width} = source;
  const windowsAcross = Math.ceil(size / windowSize);
  const windowCount = windowsAcross ** 2;
  const headWidth = width / headCount;
  const packed = builder.float('crop-windows', source.rows * width);
  for (let firstWindow = 0; firstWindow < windowCount; firstWindow += maximumWindowBatch) {
    const batchSize = Math.min(maximumWindowBatch, windowCount - firstWindow);
    addWindowBatch(
      builder,
      source,
      name,
      size,
      windowSize,
      windowsAcross,
      headCount,
      headWidth,
      firstWindow,
      batchSize,
      packed
    );
  }
  return {...source, values: packed};
}

function addWindowBatch<Parameters>(
  builder: Florence2Nodes<Parameters>,
  source: VisionTensor,
  name: string,
  size: number,
  windowSize: number,
  windowsAcross: number,
  headCount: number,
  headWidth: number,
  firstWindow: number,
  batchSize: number,
  packed: Florence2FloatView
): void {
  const {width} = source;
  const windowArea = windowSize ** 2;
  const rows = batchSize * windowArea;
  const values = builder.float('partition-windows', rows * width);
  // Pad before the biased projections. Padded tokens participate in softmax in Microsoft's model.
  builder.kernel(
    'partition-windows',
    rows * width,
    [
      ['source', source.values],
      ['destination', values, 'read_write']
    ],
    `
    let channel = index % ${width}u;
    let row = index / ${width}u;
    let windowIndex = row / ${windowArea}u + ${firstWindow}u;
    let windowRow = row % ${windowArea}u;
    let x = windowIndex % ${windowsAcross}u * ${windowSize}u + windowRow % ${windowSize}u;
    let y = windowIndex / ${windowsAcross}u * ${windowSize}u + windowRow / ${windowSize}u;
    var value = 0.0;
    if (x < ${size}u && y < ${size}u) {
      value = source[sourceOffset + (y * ${size}u + x) * ${width}u + channel];
    }
    destination[destinationOffset + index] = value;
  `
  );
  const projected = builder.linear({values, rows, width}, `${name}.qkv`, 3 * width);
  const [query, key, value] = [0, 1, 2].map(projection => {
    const packed = builder.float('window-heads', rows * width);
    builder.kernel(
      'window-heads',
      rows * width,
      [
        ['source', projected.values],
        ['destination', packed, 'read_write']
      ],
      `
      let channel = index % ${headWidth}u;
      let token = index / ${headWidth}u % ${windowArea}u;
      let headIndex = index / ${headWidth * windowArea}u % ${headCount}u;
      let windowIndex = index / ${headWidth * windowArea * headCount}u;
      let row = windowIndex * ${windowArea}u + token;
      destination[destinationOffset + index] =
        source[sourceOffset + row * ${3 * width}u + ${projection * width}u + headIndex * ${headWidth}u + channel];
    `
    );
    return packed;
  });
  const attended = builder.attention(
    batchSize,
    headCount,
    windowArea,
    windowArea,
    headWidth,
    query,
    key,
    value
  );
  builder.kernel(
    'crop-windows',
    rows * width,
    [
      ['source', attended],
      ['destination', packed, 'read_write']
    ],
    `
    let channel = index % ${width}u;
    let row = index / ${width}u;
    let localWindow = row / ${windowArea}u;
    let windowIndex = localWindow + ${firstWindow}u;
    let token = row % ${windowArea}u;
    let x = windowIndex % ${windowsAcross}u * ${windowSize}u + token % ${windowSize}u;
    let y = windowIndex / ${windowsAcross}u * ${windowSize}u + token / ${windowSize}u;
    let headIndex = channel / ${headWidth}u;
    let sourceIndex = ((localWindow * ${headCount}u + headIndex) * ${windowArea}u + token) *
      ${headWidth}u + channel % ${headWidth}u;
    if (x < ${size}u && y < ${size}u) {
      destination[destinationOffset + (y * ${size}u + x) * ${width}u + channel] = source[sourceOffset + sourceIndex];
    }
  `
  );
}

function channelAttention<Parameters>(
  builder: Florence2Nodes<Parameters>,
  source: VisionTensor,
  name: string,
  groupCount: number
): VisionTensor {
  const {rows, width} = source;
  const groupWidth = width / groupCount;
  const projected = builder.linear(source, `${name}.qkv`, 3 * width);
  const [query, key, value] = [0, 1, 2].map(projection => {
    const packed = builder.float('channel-heads', rows * width);
    builder.kernel(
      'channel-heads',
      rows * width,
      [
        ['source', projected.values],
        ['destination', packed, 'read_write']
      ],
      `
      let row = index % ${rows}u;
      let channel = index / ${rows}u;
      destination[destinationOffset + index] =
        source[sourceOffset + row * ${3 * width}u + ${projection * width}u + channel];
    `
    );
    return packed;
  });
  // A head holds one group of channels. The spatial sites are the dot-product width,
  // so the shared attention scale is 1/sqrt(rows), as required for DaViT channel attention.
  const attended = builder.attention(
    1,
    groupCount,
    groupWidth,
    groupWidth,
    rows,
    query,
    key,
    value
  );
  return moveChannels(builder, {...source, values: attended}, false);
}

/** DaViT plus Florence's learned 2D positions, pooled image token and language projection. */
export function addFlorence2Vision<Parameters>(
  builder: Florence2Nodes<Parameters>,
  image: Florence2FloatView,
  model: Florence2Model,
  imageSize: number,
  stageSizes: readonly number[],
  windowBatchSizes: readonly number[]
): VisionTensor {
  let size = imageSize;
  let source = {values: builder.float('checked-image', size ** 2 * 3), rows: size ** 2, width: 3};
  builder.add(
    new GPUNeuralActivation({
      id: builder.name('validate-image'),
      device: builder.graph.device,
      input: image,
      activation: 'identity',
      rowCount: source.rows,
      width: 3,
      output: builder.output(source.values)
    })
  );
  model.visionStages.forEach((stage, stageIndex) => {
    const nextSize = stageSizes[stageIndex];
    const prefix = `vision_tower.convs.${stageIndex}`;
    if (stage.patchPrenorm) source = builder.normalize(source, `${prefix}.norm`);
    const planar = stageIndex === 0 ? source : moveChannels(builder, source, true);
    const width = stage.width;
    const values = builder.float('patch-embed', nextSize ** 2 * width);
    builder.add(
      new GPUNeuralConvolution({
        id: builder.name('patch-embed'),
        device: builder.graph.device,
        shape: {
          batchSize: 1,
          inputChannels: source.width,
          outputChannels: width,
          inputHeight: size,
          inputWidth: size,
          kernelHeight: stage.patchSize,
          kernelWidth: stage.patchSize,
          strideX: stage.patchStride,
          strideY: stage.patchStride,
          paddingX: stage.patchPadding,
          paddingY: stage.patchPadding
        },
        input: planar.values,
        weights: {format: 'float32', values: builder.weight(`${prefix}.proj.weight`)},
        bias: builder.weight(`${prefix}.proj.bias`),
        output: builder.output(values)
      })
    );
    size = nextSize;
    source = moveChannels(builder, {values, rows: size ** 2, width}, false);
    if (!stage.patchPrenorm) source = builder.normalize(source, `${prefix}.norm`);

    for (let block = 0; block < stage.depth; block++) {
      for (const kind of ['spatial', 'channel'] as const) {
        const name = `vision_tower.blocks.${stageIndex}.${block}.${kind}_block`;
        const attention = `${name}.${kind === 'spatial' ? 'window' : 'channel'}_attn`;
        source = applyDepthwise(builder, source, `${name}.conv1.fn.dw`, size);
        const normalized = builder.normalize(source, `${attention}.norm`);
        const attended =
          kind === 'spatial'
            ? windowAttention(
                builder,
                normalized,
                `${attention}.fn`,
                size,
                model.windowSize,
                stage.headCount,
                windowBatchSizes[stageIndex]
              )
            : channelAttention(builder, normalized, `${attention}.fn`, stage.groupCount);
        source = builder.linear(attended, `${attention}.fn.proj`, width, {residual: source.values});
        source = applyDepthwise(builder, source, `${name}.conv2.fn.dw`, size);
        source = builder.feedForward(
          builder.normalize(source, `${name}.ffn.norm`),
          `${name}.ffn.fn.net.fc1`,
          `${name}.ffn.fn.net.fc2`,
          width * 4,
          source.values
        );
      }
    }
  });

  const {rows, width} = source;
  const positioned = builder.float('vision-positions', rows * width);
  builder.kernel(
    'vision-positions',
    rows * width,
    [
      ['source', source.values],
      ['destination', positioned, 'read_write'],
      ['columns', builder.weight('image_pos_embed.column_embeddings.weight')],
      ['rows', builder.weight('image_pos_embed.row_embeddings.weight')]
    ],
    `
    let cell = index / ${width}u;
    let channel = index % ${width}u;
    let halfWidth = ${width / 2}u;
    var positionValue = 0.0;
    if (channel < halfWidth) {
      positionValue = columns[columnsOffset + (cell % ${size}u) * halfWidth + channel];
    } else {
      positionValue = rows[rowsOffset + (cell / ${size}u) * halfWidth + channel - halfWidth];
    }
    // Single-frame sine/cosine temporal embedding at time index zero.
    destination[destinationOffset + index] =
      source[sourceOffset + index] + positionValue + f32(channel % 2u);
  `
  );

  let sums = positioned;
  for (let sourceRows = rows; sourceRows > 1; sourceRows = Math.ceil(sourceRows / 2)) {
    const next = builder.float('spatial-sums', Math.ceil(sourceRows / 2) * width);
    builder.kernel(
      'spatial-sums',
      next.length,
      [
        ['source', sums],
        ['destination', next, 'read_write'],
        ['complete', builder.complete, 'atomic']
      ],
      `
      let channel = index % ${width}u;
      let secondRow = index / ${width}u * 2u + 1u;
      var sum = source[sourceOffset + (secondRow - 1u) * ${width}u + channel];
      if (secondRow < ${sourceRows}u) { sum += source[sourceOffset + secondRow * ${width}u + channel]; }
      if ((bitcast<u32>(sum) & 0x7f800000u) == 0x7f800000u) { atomicAnd(&complete[completeOffset], 0u); }
      destination[destinationOffset + index] = sum;
    `
    );
    sums = next;
  }
  const combined = builder.float('image-features', (rows + 1) * width);
  // When the grid has one cell the two input views are identical. Bind it only once.
  const combinedBindings: Florence2Binding[] = [
    ['source', positioned],
    ['destination', combined, 'read_write']
  ];
  if (rows > 1) combinedBindings.push(['sums', sums]);
  builder.kernel(
    'image-features',
    combined.length,
    combinedBindings,
    `
    var value = 0.0;
    if (index < ${width}u) {
      value = ${rows > 1 ? 'sums[sumsOffset + index]' : 'source[sourceOffset + index]'} / ${rows}.0;
    } else {
      value = source[sourceOffset + index - ${width}u];
    }
    destination[destinationOffset + index] = value;
  `
  );
  return builder.normalize(
    builder.linear({values: combined, rows: rows + 1, width}, 'image_projection', model.width, {
      projection: true
    }),
    'image_proj_norm'
  );
}
