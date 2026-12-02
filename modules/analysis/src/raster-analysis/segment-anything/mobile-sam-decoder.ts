// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  attendMobileSAM,
  normalizeMobileSAM,
  projectMobileSAM,
  normalizeMobileSAMUpscaling,
  getMobileSAMUpscalingRead,
  projectMobileSAMUpscaling
} from './mobile-sam-kernels';
import {
  MOBILE_SAM_MASK_TOKEN_COUNT,
  MOBILE_SAM_PATCH_SIZE,
  type MobileSAMConfiguration,
  type MobileSAMGrid
} from './mobile-sam-parameters';
import {mobileSAMPort, MobileSAMProgram, type MobileSAMTensor} from './mobile-sam-program';

export type MobileSAMDecodeShape = {
  pointCount: number;
  box: boolean;
  multimask: boolean;
  inputComplete: boolean;
  promptEmbedding: boolean;
};

export function planMobileSAMDecoder(
  model: MobileSAMConfiguration,
  grid: MobileSAMGrid,
  options: MobileSAMDecodeShape
) {
  const program = new MobileSAMProgram();
  const side = model.imageSize / MOBILE_SAM_PATCH_SIZE;
  const imageRows = side ** 2;
  const channels = model.embeddingChannels;
  const image = mobileSAMPort('embedding', imageRows * channels, 'float32');
  const encoded = encodePrompt(program, grid, options, image, side, channels);
  const {tokens, addImagePosition, invalid} = encoded;
  const tokenRows = tokens.length / channels;
  let queries = tokens;
  let keys = encoded.image;

  const prefix = 'mask_decoder.transformer';
  const attention = (
    name: string,
    query: MobileSAMTensor,
    key: MobileSAMTensor,
    value: MobileSAMTensor,
    downsample: boolean
  ) => {
    const queryRows = query.length / channels;
    const keyRows = key.length / channels;
    const inner = downsample ? channels / 2 : channels;
    const projectedQuery = projectMobileSAM(
      program,
      `${name}.q_proj`,
      query,
      queryRows,
      channels,
      inner
    );
    const projectedKey = projectMobileSAM(program, `${name}.k_proj`, key, keyRows, channels, inner);
    const projectedValue = projectMobileSAM(
      program,
      `${name}.v_proj`,
      value,
      keyRows,
      channels,
      inner
    );
    const attended = attendMobileSAM(
      program,
      name,
      projectedQuery,
      projectedKey,
      projectedValue,
      queryRows,
      keyRows,
      inner,
      model.decoderHeads
    );
    return projectMobileSAM(program, `${name}.out_proj`, attended, queryRows, inner, channels);
  };

  for (let layer = 0; layer < model.decoderDepth; layer++) {
    const name = `${prefix}.layers.${layer}`;
    const self = layer === 0 ? queries : program.add(`${name}-self-position`, queries, tokens);
    queries = normalizeMobileSAM(
      program,
      `${name}.norm1`,
      attention(`${name}.self_attn`, self, self, queries, false),
      channels,
      0.00001,
      layer === 0 ? undefined : queries
    );
    const imageWithPosition = addImagePosition(`${name}-image-position`, keys);
    const beforeMLP = program.add(`${name}-query-position`, queries, tokens);
    queries = normalizeMobileSAM(
      program,
      `${name}.norm2`,
      attention(`${name}.cross_attn_token_to_image`, beforeMLP, imageWithPosition, keys, true),
      channels,
      0.00001,
      queries
    );
    const intermediate = projectMobileSAM(
      program,
      `${name}.mlp.lin1`,
      queries,
      tokenRows,
      channels,
      model.decoderFeedForwardChannels,
      'relu'
    );
    const response = projectMobileSAM(
      program,
      `${name}.mlp.lin2`,
      intermediate,
      tokenRows,
      model.decoderFeedForwardChannels,
      channels
    );
    queries = normalizeMobileSAM(program, `${name}.norm3`, response, channels, 0.00001, queries);
    const afterMLP = program.add(`${name}-updated-query-position`, queries, tokens);
    keys = normalizeMobileSAM(
      program,
      `${name}.norm4`,
      attention(`${name}.cross_attn_image_to_token`, imageWithPosition, afterMLP, queries, true),
      channels,
      0.00001,
      keys
    );
  }
  const finalQuery = program.add(`${prefix}-final-query-position`, queries, tokens);
  const finalKey = addImagePosition(`${prefix}-final-image-position`, keys);
  queries = normalizeMobileSAM(
    program,
    `${prefix}.norm_final_attn`,
    attention(`${prefix}.final_attn_token_to_image`, finalQuery, finalKey, keys, true),
    channels,
    0.00001,
    queries
  );

  const first = projectMobileSAMUpscaling(
    program,
    'mask_decoder.output_upscaling.0',
    {data: keys, side, channels},
    channels / 4
  );
  const firstNormalized = normalizeMobileSAMUpscaling(
    program,
    'mask_decoder.output_upscaling.1',
    first
  );
  const upscaled = projectMobileSAMUpscaling(
    program,
    'mask_decoder.output_upscaling.3',
    firstNormalized,
    channels / 8
  );

  const predict = (name: string, tokenRow: number, outputWidth: number) => {
    const token = program.allocate(`${name}-token`, channels, 'float32');
    program.kernel(
      token.name,
      {queries},
      {token},
      channels,
      /* wgsl */ `
      token[tokenOffset + index] = queries[queriesOffset + ${tokenRow * channels}u + index];
    `
    );
    const firstLayer = projectMobileSAM(
      program,
      `${name}.layers.0`,
      token,
      1,
      channels,
      channels,
      'relu'
    );
    const secondLayer = projectMobileSAM(
      program,
      `${name}.layers.1`,
      firstLayer,
      1,
      channels,
      channels,
      'relu'
    );
    return projectMobileSAM(program, `${name}.layers.2`, secondLayer, 1, channels, outputWidth);
  };
  const hypernetworks = Array.from({length: MOBILE_SAM_MASK_TOKEN_COUNT}, (_, mask) =>
    predict(`mask_decoder.output_hypernetworks_mlps.${mask}`, mask + 1, channels / 8)
  );
  const predictedIoU = predict('mask_decoder.iou_prediction_head', 0, MOBILE_SAM_MASK_TOKEN_COUNT);

  const firstMask = options.multimask ? 1 : 0;
  const maskCount = options.multimask ? MOBILE_SAM_MASK_TOKEN_COUNT - 1 : 1;
  const selected = hypernetworks.slice(firstMask, firstMask + maskCount);
  const maskBindings = Object.fromEntries(
    selected.map((tensor, index) => [`mask${index}`, tensor])
  );
  const lowSide = upscaled.side;
  const lowPixels = lowSide ** 2;
  const logits = program.allocate('decoder-logits', lowPixels * maskCount, 'float32');
  program.kernel(
    logits.name,
    {features: upscaled.data, weights: program.weightTensor(upscaled.bias), ...maskBindings},
    {logits},
    logits.length,
    /* wgsl */ `
    let pixel = index % ${lowPixels}u;
    let mask = index / ${lowPixels}u;
    var sum = 0.0;
    for (var channel = 0u; channel < ${upscaled.channels}u; channel++) {
      var coefficient = mask0[mask0Offset + channel];
      ${selected
        .slice(1)
        .map(
          (_, index) =>
            `if (mask == ${index + 1}u) { coefficient = mask${index + 1}[mask${index + 1}Offset + channel]; }`
        )
        .join('\n')}
      sum += readUpscaled(pixel, channel) * coefficient;
    }
    logits[logitsOffset + index] = sum;
  `,
    {declarations: getMobileSAMUpscalingRead(upscaled, 'gelu')}
  );
  const invalidOutput = program.allocate('invalid-mask-values', logits.length, 'uint32');
  program.kernel(
    'check-masks',
    {logits, predictedIoU},
    {invalidOutput},
    logits.length,
    /* wgsl */ `
    let mask = index / ${lowPixels}u;
    let value = logits[logitsOffset + index];
    let score = predictedIoU[predictedIoUOffset + ${firstMask}u + mask];
    invalidOutput[invalidOutputOffset + index] = select(1u, 0u, finite(value) && finite(score));
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const badOutput = program.reduce('invalid-masks', invalidOutput);
  const lowResolutionLogits = mobileSAMPort('output.lowResolutionLogits', logits.length, 'float32');
  program.kernel(
    'publish-low-resolution',
    {logits, invalid, badOutput},
    {lowResolutionLogits},
    logits.length,
    /* wgsl */ `
    let valid = invalid[invalidOffset] == 0u && badOutput[badOutputOffset] == 0u;
    lowResolutionLogits[lowResolutionLogitsOffset + index] = select(missing(), logits[logitsOffset + index], valid);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const iou = mobileSAMPort('output.iou', maskCount, 'float32');
  const complete = mobileSAMPort('output.status.complete', 1, 'uint32');
  program.kernel(
    'publish-iou',
    {predictedIoU, invalid, badOutput},
    {iou, complete},
    maskCount,
    /* wgsl */ `
    let valid = invalid[invalidOffset] == 0u && badOutput[badOutputOffset] == 0u;
    iou[iouOffset + index] = select(missing(), predictedIoU[predictedIoUOffset + ${firstMask}u + index], valid);
    if (index == 0u) { complete[completeOffset] = u32(valid); }
  `,
    {declarations: RASTER_FINITE_WGSL}
  );

  const maskLogits = mobileSAMPort(
    'output.maskLogits',
    grid.width * grid.height * maskCount,
    'float32'
  );
  publishGridMasks(program, maskLogits, logits, grid, lowSide, invalid, badOutput);
  return program;
}

function encodePrompt(
  program: MobileSAMProgram,
  grid: MobileSAMGrid,
  options: MobileSAMDecodeShape,
  image: MobileSAMTensor,
  side: number,
  channels: number
) {
  const {pointCount, box} = options;
  const outputTokenCount = 1 + MOBILE_SAM_MASK_TOKEN_COUNT;
  const rows = outputTokenCount + pointCount + (box ? 2 : Number(pointCount > 0));
  const gaussian = program.weight('prompt_encoder.pe_layer.positional_encoding_gaussian_matrix', [
    2,
    channels / 2
  ]);
  const positional = program.weightTensor(gaussian);
  const points = Array.from({length: 4}, (_, tag) =>
    program.weight(`prompt_encoder.point_embeddings.${tag}.weight`, [1, channels])
  );
  const absent = program.weight('prompt_encoder.not_a_point_embed.weight', [1, channels]);
  const emptyMask = program.weight('prompt_encoder.no_mask_embed.weight', [1, channels]);
  const iouToken = program.weight('mask_decoder.iou_token.weight', [1, channels]);
  const maskTokens = program.weight('mask_decoder.mask_tokens.weight', [
    MOBILE_SAM_MASK_TOKEN_COUNT,
    channels
  ]);
  const outputTokens = program.weightTensor(iouToken);

  const pointsView = mobileSAMPort('points.coordinates', pointCount * 2, 'float32');
  const labels = mobileSAMPort('points.labels', pointCount, 'uint32');
  const boxView = mobileSAMPort('box', 4, 'float32');
  const inputComplete = mobileSAMPort('inputStatus.complete', 1, 'uint32');
  const promptBindings = {
    ...(pointCount > 0 && {points: pointsView, labels}),
    ...(box && {box: boxView})
  };
  const invalidRows = program.allocate(
    'invalid-decoder-values',
    Math.max(side ** 2, pointCount + Number(box)),
    'uint32'
  );
  program.kernel(
    'check-decoder-input',
    {image, ...promptBindings, ...(options.inputComplete && {inputComplete})},
    {invalidRows},
    invalidRows.length,
    /* wgsl */ `
      var valid = true;
      if (index < ${side ** 2}u) {
        let base = imageOffset + index * ${channels}u;
        for (var channel = 0u; channel < ${channels}u; channel++) {
          valid = valid && finite(image[base + channel]);
        }
      }
      ${
        pointCount > 0
          ? `if (index < ${pointCount}u) {
        let x = points[pointsOffset + index * 2u];
        let y = points[pointsOffset + index * 2u + 1u];
        valid = valid && finite(x) && finite(y) && x >= 0.0 && x < ${grid.width}.0 &&
          y >= 0.0 && y < ${grid.height}.0 && labels[labelsOffset + index] <= 1u;
      }`
          : ''
      }
      ${
        box
          ? `if (index == 0u) {
        let left = box[boxOffset];
        let top = box[boxOffset + 1u];
        let right = box[boxOffset + 2u];
        let bottom = box[boxOffset + 3u];
        valid = valid && finite(left) && finite(top) && finite(right) && finite(bottom) &&
          left >= 0.0 && top >= 0.0 && left < right && top < bottom &&
          right <= ${grid.width}.0 && bottom <= ${grid.height}.0;
      }`
          : ''
      }
      ${options.inputComplete ? 'if (index == 0u) { valid = valid && inputComplete[inputCompleteOffset] == 1u; }' : ''}
      invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);
    `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const invalid = program.reduce('invalid-decoder-input', invalidRows);
  const position = /* wgsl */ `
    fn positionalValue(x: f32, y: f32, channel: u32) -> f32 {
      let frequency = channel % ${channels / 2}u;
      let base = positionalOffset + ${gaussian.offset}u + frequency;
      let phase = 6.283185307179586 * ((2.0 * x - 1.0) * positional[base] +
        (2.0 * y - 1.0) * positional[base + ${channels / 2}u]);
      return select(sin(phase), cos(phase), channel >= ${channels / 2}u);
    }`;
  const tokens = program.allocate('decoder-tokens', rows * channels, 'float32');
  program.kernel(
    'embed-sparse-prompts',
    {positional, outputTokens, invalid, ...promptBindings},
    {tokens},
    tokens.length,
    /* wgsl */ `
      let channel = index % ${channels}u;
      let row = index / ${channels}u;
      var value = positional[positionalOffset + ${absent.offset}u + channel];
      if (row == 0u) {
        value = outputTokens[outputTokensOffset + ${iouToken.offset}u + channel];
      } else if (row < ${outputTokenCount}u) {
        value = outputTokens[outputTokensOffset + ${maskTokens.offset}u + (row - 1u) * ${channels}u + channel];
      } else if (invalid[invalidOffset] == 0u) {
        let prompt = row - ${outputTokenCount}u;
        var hasPosition = false;
        var x = 0.0;
        var y = 0.0;
        ${
          pointCount > 0
            ? `if (prompt < ${pointCount}u) {
          x = points[pointsOffset + prompt * 2u];
          y = points[pointsOffset + prompt * 2u + 1u];
          let isPositive = labels[labelsOffset + prompt] == 1u;
          let tag = select(${points[0].offset}u, ${points[1].offset}u, isPositive);
          value = positional[positionalOffset + tag + channel];
          hasPosition = true;
        }`
            : ''
        }
        ${
          box
            ? `if (prompt >= ${pointCount}u) {
          let corner = prompt - ${pointCount}u;
          x = box[boxOffset + corner * 2u];
          y = box[boxOffset + corner * 2u + 1u];
          let tag = select(${points[2].offset}u, ${points[3].offset}u, corner == 1u);
          value = positional[positionalOffset + tag + channel];
          hasPosition = true;
        }`
            : ''
        }
        if (hasPosition) {
          let imageX = (x * ${grid.resizedWidth}.0 / ${grid.width}.0 + 0.5) / ${grid.imageSize}.0;
          let imageY = (y * ${grid.resizedHeight}.0 / ${grid.height}.0 + 0.5) / ${grid.imageSize}.0;
          value += positionalValue(imageX, imageY, channel);
        }
      }
      tokens[tokensOffset + index] = value;
    `,
    {declarations: position}
  );
  if (options.promptEmbedding) {
    const promptEmbedding = mobileSAMPort('output.promptEmbedding', tokens.length, 'float32');
    program.kernel(
      'publish-prompt-embedding',
      {tokens, invalid},
      {promptEmbedding},
      tokens.length,
      /* wgsl */ `
      promptEmbedding[promptEmbeddingOffset + index] = select(missing(), tokens[tokensOffset + index], invalid[invalidOffset] == 0u);
    `,
      {declarations: RASTER_FINITE_WGSL}
    );
  }
  const addImagePosition = (name: string, source: MobileSAMTensor) => {
    const destination = program.allocate(name, image.length, 'float32');
    program.kernel(
      name,
      {source, positional},
      {destination},
      image.length,
      /* wgsl */ `
      let row = index / ${channels}u;
      let x = (f32(row % ${side}u) + 0.5) / ${side}.0;
      let y = (f32(row / ${side}u) + 0.5) / ${side}.0;
      destination[destinationOffset + index] = source[sourceOffset + index] +
        positionalValue(x, y, index % ${channels}u);
    `,
      {declarations: position}
    );
    return destination;
  };
  const withMask = program.allocate('decoder-image', image.length, 'float32');
  program.kernel(
    withMask.name,
    {image, positional, invalid},
    {destination: withMask},
    image.length,
    /* wgsl */ `
    let value = select(0.0, image[imageOffset + index], invalid[invalidOffset] == 0u);
    destination[destinationOffset + index] = value + positional[positionalOffset + ${emptyMask.offset}u + index % ${channels}u];
  `
  );
  return {tokens, addImagePosition, image: withMask, invalid};
}

function publishGridMasks(
  program: MobileSAMProgram,
  destination: MobileSAMTensor,
  source: MobileSAMTensor,
  grid: MobileSAMGrid,
  lowSide: number,
  invalid: MobileSAMTensor<'uint32'>,
  badOutput: MobileSAMTensor<'uint32'>
) {
  const {width, height, resizedWidth, resizedHeight, imageSize} = grid;
  // Evaluate the two SAM bilinear interpolations without storing a full-size padded mask.
  program.kernel(
    'publish-grid-logits',
    {source, invalid, badOutput},
    {destination},
    destination.length,
    /* wgsl */ `
    if (invalid[invalidOffset] != 0u || badOutput[badOutputOffset] != 0u) {
      destination[destinationOffset + index] = missing();
      return;
    }
    let pixel = index % ${width * height}u;
    let mask = index / ${width * height}u;
    let column = pixel % ${width}u;
    let row = pixel / ${width}u;
    let x = sourceCoordinate(column, ${resizedWidth}.0, ${width}.0);
    let y = sourceCoordinate(row, ${resizedHeight}.0, ${height}.0);
    let left = u32(x);
    let right = min(left + 1u, ${resizedWidth - 1}u);
    let top = u32(y);
    let bottom = min(top + 1u, ${resizedHeight - 1}u);
    let base = sourceOffset + mask * ${lowSide ** 2}u;
    let upper = mix(sampleCanvas(base, left, top), sampleCanvas(base, right, top), fract(x));
    let lower = mix(sampleCanvas(base, left, bottom), sampleCanvas(base, right, bottom), fract(x));
    destination[destinationOffset + index] = mix(upper, lower, fract(y));
  `,
    {
      declarations: /* wgsl */ `
    ${RASTER_FINITE_WGSL}
    fn sourceCoordinate(position: u32, sourceSize: f32, targetSize: f32) -> f32 {
      return clamp((f32(position) + 0.5) * sourceSize / targetSize - 0.5, 0.0, sourceSize - 1.0);
    }

    fn sampleCanvas(base: u32, column: u32, row: u32) -> f32 {
      let x = sourceCoordinate(column, ${lowSide}.0, ${imageSize}.0);
      let y = sourceCoordinate(row, ${lowSide}.0, ${imageSize}.0);
      let left = u32(x);
      let right = min(left + 1u, ${lowSide - 1}u);
      let top = u32(y) * ${lowSide}u;
      let bottom = min(u32(y) + 1u, ${lowSide - 1}u) * ${lowSide}u;
      let upper = mix(source[base + top + left], source[base + top + right], fract(x));
      let lower = mix(source[base + bottom + left], source[base + bottom + right], fract(x));
      return mix(upper, lower, fract(y));
    }
  `
    }
  );
}
