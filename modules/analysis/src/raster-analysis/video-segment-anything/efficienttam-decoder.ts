// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  attendMobileSAM,
  getMobileSAMUpscalingRead,
  normalizeMobileSAM,
  normalizeMobileSAMUpscaling,
  projectMobileSAM,
  projectMobileSAMUpscaling
} from '../segment-anything/mobile-sam-kernels';
import {
  mobileSAMPort,
  type MobileSAMProgram,
  type MobileSAMTensor
} from '../segment-anything/mobile-sam-program';
import {EFFICIENT_TAM_SIGMOID_WGSL} from './efficienttam-kernels';
import {planEfficientTAMMaskPrompt, replaceEmptyPromptPointer} from './efficienttam-mask-prompt';
import {EFFICIENT_TAM_PATCH_SIZE, type EfficientTAMConfiguration} from './efficienttam-parameters';

const MASK_COUNT = 4;
const OBJECT_TOKEN = 0;
const QUALITY_TOKEN = 1;
const FIRST_MASK_TOKEN = 2;
const FIRST_PROMPT_TOKEN = FIRST_MASK_TOKEN + MASK_COUNT;

export function planEfficientTAMDecoder(
  program: MobileSAMProgram,
  model: EfficientTAMConfiguration,
  grid: {width: number; height: number},
  image: MobileSAMTensor,
  pointCount: number,
  hasBox: boolean,
  hasMask: boolean
) {
  const width = model.embeddingChannels;
  const side = model.imageSize / EFFICIENT_TAM_PATCH_SIZE;
  const boxTokens = hasBox ? 2 : 0;
  // The video predictor sends boxes as point labels 2 and 3, so PromptEncoder appends padding.
  const promptCount = Math.max(1, pointCount + boxTokens) + 1;
  const rows = FIRST_PROMPT_TOKEN + promptCount;
  const positionalPrefix = 'sam_prompt_encoder';
  const gaussian = program.weight(
    `${positionalPrefix}.pe_layer.positional_encoding_gaussian_matrix`,
    [2, width / 2]
  );
  const positional = program.weightTensor(gaussian);
  const pointWeights = Array.from({length: 4}, (_, label) =>
    program.weight(`${positionalPrefix}.point_embeddings.${label}.weight`, [1, width])
  );
  const absent = program.weight(`${positionalPrefix}.not_a_point_embed.weight`, [1, width]);
  const emptyMask = program.weight(`${positionalPrefix}.no_mask_embed.weight`, [1, width]);
  const maskPrompt = hasMask ? planEfficientTAMMaskPrompt(program, model) : undefined;
  const densePrompt = maskPrompt?.dense;
  const maskPrefix = 'sam_mask_decoder';
  const objectToken = program.weight(`${maskPrefix}.obj_score_token.weight`, [1, width]);
  const qualityToken = program.weight(`${maskPrefix}.iou_token.weight`, [1, width]);
  const maskTokens = program.weight(`${maskPrefix}.mask_tokens.weight`, [MASK_COUNT, width]);
  const outputTokens = program.weightTensor(maskTokens);
  const points = mobileSAMPort('points.coordinates', pointCount * 2, 'float32');
  const labels = mobileSAMPort('points.labels', pointCount, 'uint32');
  const box = mobileSAMPort('box', 4, 'float32');
  const promptBindings = {...(pointCount > 0 && {points, labels}), ...(hasBox && {box})};
  const invalidRows = program.allocate('invalid-prompts', Math.max(pointCount, 1), 'uint32');
  program.kernel(
    invalidRows.name,
    promptBindings,
    {invalidRows},
    invalidRows.length,
    /* wgsl */ `
    var valid = true;
    ${
      pointCount > 0
        ? `
      let point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
      valid = finite(point.x) && finite(point.y) && all(point >= vec2f(0.0)) &&
        point.x < ${grid.width}.0 && point.y < ${grid.height}.0 && labels[labelsOffset + index] <= 1u;
    `
        : ''
    }
    ${
      hasBox
        ? `
      if (index == 0u) {
        let left = box[boxOffset];
        let top = box[boxOffset + 1u];
        let right = box[boxOffset + 2u];
        let bottom = box[boxOffset + 3u];
        valid = valid && finite(left) && finite(top) && finite(right) && finite(bottom) &&
          left >= 0.0 && top >= 0.0 && right > left && bottom > top &&
          right <= ${grid.width}.0 && bottom <= ${grid.height}.0;
      }
    `
        : ''
    }
    invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const invalid = program.reduce('invalid-prompt-data', invalidRows);

  const fourier = /* wgsl */ `
    fn fourierPosition(position: vec2f, channel: u32) -> f32 {
      let frequency = positionalOffset + ${gaussian.offset}u + channel % ${width / 2}u;
      let scaled = 2.0 * position - vec2f(1.0);
      let phase = 6.283185307179586 * dot(scaled,
        vec2f(positional[frequency], positional[frequency + ${width / 2}u]));
      return select(sin(phase), cos(phase), channel >= ${width / 2}u);
    }
  `;
  const tokens = program.allocate('video-decoder-tokens', rows * width, 'float32');
  program.kernel(
    tokens.name,
    {positional, outputTokens, invalid, ...promptBindings},
    {tokens},
    tokens.length,
    /* wgsl */ `
    let channel = index % ${width}u;
    let row = index / ${width}u;
    var value = positional[positionalOffset + ${absent.offset}u + channel];
    if (row == ${OBJECT_TOKEN}u) {
      value = outputTokens[outputTokensOffset + ${objectToken.offset}u + channel];
    } else if (row == ${QUALITY_TOKEN}u) {
      value = outputTokens[outputTokensOffset + ${qualityToken.offset}u + channel];
    } else if (row < ${FIRST_PROMPT_TOKEN}u) {
      value = outputTokens[outputTokensOffset + ${maskTokens.offset}u + (row - ${FIRST_MASK_TOKEN}u) * ${width}u + channel];
    } else if (invalid[invalidOffset] == 0u) {
      let prompt = row - ${FIRST_PROMPT_TOKEN}u;
      var weightOffset = ${absent.offset}u;
      var coordinate = vec2f(0.0);
      var hasCoordinate = false;
      ${
        hasBox
          ? `
        if (prompt < 2u) {
          let first = boxOffset + prompt * 2u;
          coordinate = vec2f(box[first], box[first + 1u]);
          weightOffset = select(${pointWeights[2].offset}u, ${pointWeights[3].offset}u, prompt == 1u);
          hasCoordinate = true;
        }
      `
          : ''
      }
      ${
        pointCount > 0
          ? `
        if (${hasBox ? 'prompt >= 2u && ' : ''}prompt < ${boxTokens + pointCount}u) {
          let click = prompt - ${boxTokens}u;
          let first = pointsOffset + click * 2u;
          coordinate = vec2f(points[first], points[first + 1u]);
          weightOffset = select(${pointWeights[0].offset}u, ${pointWeights[1].offset}u,
            labels[labelsOffset + click] == 1u);
          hasCoordinate = true;
        }
      `
          : ''
      }
      if (hasCoordinate) {
        let normalized = coordinate / vec2f(${grid.width}.0, ${grid.height}.0) +
          vec2f(0.5 / ${model.imageSize}.0);
        value = positional[positionalOffset + weightOffset + channel] + fourierPosition(normalized, channel);
      }
    }
    tokens[tokensOffset + index] = value;
  `,
    {declarations: fourier}
  );

  const addPosition = (name: string, source: MobileSAMTensor) => {
    const destination = program.allocate(name, image.length, 'float32');
    program.kernel(
      name,
      {source, positional},
      {destination},
      destination.length,
      /* wgsl */ `
      let row = index / ${width}u;
      let center = vec2f(f32(row % ${side}u), f32(row / ${side}u)) + vec2f(0.5);
      destination[destinationOffset + index] = source[sourceOffset + index] +
        fourierPosition(center / ${side}.0, index % ${width}u);
    `,
      {declarations: fourier}
    );
    return destination;
  };

  const attention = (
    name: string,
    query: MobileSAMTensor,
    key: MobileSAMTensor,
    value: MobileSAMTensor,
    downsample: boolean
  ) => {
    const queryRows = query.length / width;
    const keyRows = key.length / width;
    const projectedWidth = downsample ? width / 2 : width;
    const projectedQuery = projectMobileSAM(
      program,
      `${name}.q_proj`,
      query,
      queryRows,
      width,
      projectedWidth
    );
    const projectedKey = projectMobileSAM(
      program,
      `${name}.k_proj`,
      key,
      keyRows,
      width,
      projectedWidth
    );
    const projectedValue = projectMobileSAM(
      program,
      `${name}.v_proj`,
      value,
      keyRows,
      width,
      projectedWidth
    );
    const response = attendMobileSAM(
      program,
      name,
      projectedQuery,
      projectedKey,
      projectedValue,
      queryRows,
      keyRows,
      projectedWidth,
      model.decoderHeads
    );
    return projectMobileSAM(
      program,
      `${name}.out_proj`,
      response,
      queryRows,
      projectedWidth,
      width
    );
  };

  let queries = tokens;
  let keys = program.allocate('video-decoder-image', image.length, 'float32');
  program.kernel(
    keys.name,
    {image, ...(densePrompt ? {densePrompt} : {positional})},
    {keys},
    keys.length,
    /* wgsl */ `
    keys[keysOffset + index] = image[imageOffset + index] +
      ${
        densePrompt
          ? 'densePrompt[densePromptOffset + index]'
          : `positional[positionalOffset + ${emptyMask.offset}u + index % ${width}u]`
      };
  `
  );
  const transformer = `${maskPrefix}.transformer`;
  for (let layer = 0; layer < model.decoderDepth; layer++) {
    const name = `${transformer}.layers.${layer}`;
    const positionedSelf =
      layer === 0 ? queries : program.add(`${name}-self-position`, queries, tokens);
    queries = normalizeMobileSAM(
      program,
      `${name}.norm1`,
      attention(`${name}.self_attn`, positionedSelf, positionedSelf, queries, false),
      width,
      1e-5,
      layer === 0 ? undefined : queries
    );
    const positionedImage = addPosition(`${name}-image-position`, keys);
    const positionedQuery = program.add(`${name}-query-position`, queries, tokens);
    queries = normalizeMobileSAM(
      program,
      `${name}.norm2`,
      attention(`${name}.cross_attn_token_to_image`, positionedQuery, positionedImage, keys, true),
      width,
      1e-5,
      queries
    );
    const hidden = projectMobileSAM(
      program,
      `${name}.mlp.layers.0`,
      queries,
      rows,
      width,
      width * 8,
      'relu'
    );
    const response = projectMobileSAM(
      program,
      `${name}.mlp.layers.1`,
      hidden,
      rows,
      width * 8,
      width
    );
    queries = normalizeMobileSAM(program, `${name}.norm3`, response, width, 1e-5, queries);
    const updatedQuery = program.add(`${name}-updated-query-position`, queries, tokens);
    keys = normalizeMobileSAM(
      program,
      `${name}.norm4`,
      attention(`${name}.cross_attn_image_to_token`, positionedImage, updatedQuery, queries, true),
      width,
      1e-5,
      keys
    );
  }
  const finalQuery = program.add(`${transformer}-final-query-position`, queries, tokens);
  const finalKey = addPosition(`${transformer}-final-image-position`, keys);
  queries = normalizeMobileSAM(
    program,
    `${transformer}.norm_final_attn`,
    attention(`${transformer}.final_attn_token_to_image`, finalQuery, finalKey, keys, true),
    width,
    1e-5,
    queries
  );

  const extract = (name: string, row: number) => {
    const token = program.allocate(name, width, 'float32');
    program.kernel(
      name,
      {queries},
      {token},
      width,
      /* wgsl */ `
      token[tokenOffset + index] = queries[queriesOffset + ${row * width}u + index];
    `
    );
    return token;
  };
  const predict = (name: string, token: MobileSAMTensor, outputWidth: number) => {
    const first = projectMobileSAM(program, `${name}.layers.0`, token, 1, width, width, 'relu');
    const second = projectMobileSAM(program, `${name}.layers.1`, first, 1, width, width, 'relu');
    return projectMobileSAM(program, `${name}.layers.2`, second, 1, width, outputWidth);
  };

  const objectScore = predict(
    `${maskPrefix}.pred_obj_score_head`,
    extract('object-token', OBJECT_TOKEN),
    1
  );
  const scores = predict(
    `${maskPrefix}.iou_prediction_head`,
    extract('quality-token', QUALITY_TOKEN),
    MASK_COUNT
  );
  const hypernetworks = Array.from({length: MASK_COUNT}, (_, mask) =>
    predict(
      `${maskPrefix}.output_hypernetworks_mlps.${mask}`,
      extract(`mask-token-${mask}`, FIRST_MASK_TOKEN + mask),
      width / 8
    )
  );
  const multi = !densePrompt && pointCount + boxTokens <= 1;
  const firstMask = multi ? 1 : 0;
  const maskCount = multi ? 3 : 1;
  const selection = program.allocate('selected-mask-token-index', 1, 'uint32');
  const invalidHead = program.allocate('invalid-mask-head', 1, 'uint32');
  const selectedScore = program.allocate('selected-iou', 1, 'float32');
  program.kernel(
    'select-video-mask',
    {scores, objectScore},
    {selection, selectedScore, invalidHead},
    1,
    /* wgsl */ `
    var best = ${firstMask}u;
    var score = efficientTAMSigmoid(scores[scoresOffset + best]);
    var valid = finite(scores[scoresOffset + best]) && finite(objectScore[objectScoreOffset]);
    for (var mask = ${firstMask + 1}u; mask < ${firstMask + maskCount}u; mask++) {
      let candidate = scores[scoresOffset + mask];
      let confidence = efficientTAMSigmoid(candidate);
      valid = valid && finite(candidate);
      if (confidence > score) {
        score = confidence;
        best = mask;
      }
    }
    selection[selectionOffset] = best;
    selectedScore[selectedScoreOffset] = score;
    invalidHead[invalidHeadOffset] = select(1u, 0u, valid);
  `,
    {declarations: RASTER_FINITE_WGSL + EFFICIENT_TAM_SIGMOID_WGSL}
  );

  const selectedToken = program.allocate('selected-mask-token', width, 'float32');
  program.kernel(
    selectedToken.name,
    {queries, selection},
    {selectedToken},
    width,
    /* wgsl */ `
    let row = selection[selectionOffset] + ${FIRST_MASK_TOKEN}u;
    selectedToken[selectedTokenOffset + index] = queries[queriesOffset + row * ${width}u + index];
  `
  );
  const pointer = predict('obj_ptr_proj', selectedToken, width);
  const noObject = program.weight('no_obj_ptr', [1, width]);
  program.kernel(
    'occluded-pointer',
    {objectScore, weights: program.weightTensor(noObject)},
    {pointer},
    width,
    /* wgsl */ `
    if (objectScore[objectScoreOffset] <= 0.0) {
      pointer[pointerOffset + index] = weights[weightsOffset + ${noObject.offset}u + index];
    }
  `
  );

  if (maskPrompt) {
    replaceEmptyPromptPointer(program, maskPrompt.objectScore, pointer, width);
    return {...maskPrompt, invalidHead, pointer};
  }

  const first = projectMobileSAMUpscaling(
    program,
    `${maskPrefix}.output_upscaling.0`,
    {data: keys, side, channels: width},
    width / 4
  );
  const normalized = normalizeMobileSAMUpscaling(
    program,
    `${maskPrefix}.output_upscaling.1`,
    first
  );
  const upscaled = projectMobileSAMUpscaling(
    program,
    `${maskPrefix}.output_upscaling.3`,
    normalized,
    width / 8
  );
  const activeNetworks = hypernetworks.slice(firstMask, firstMask + maskCount);
  const networks = Object.fromEntries(
    activeNetworks.map((network, index) => [`network${index}`, network])
  );
  const lowLogits = program.allocate('selected-low-logits', upscaled.side ** 2, 'float32');
  program.kernel(
    lowLogits.name,
    {
      features: upscaled.data,
      weights: program.weightTensor(upscaled.bias),
      selection,
      objectScore,
      ...networks
    },
    {lowLogits},
    lowLogits.length,
    /* wgsl */ `
    var logit = -1024.0;
    if (objectScore[objectScoreOffset] > 0.0) {
      let mask = selection[selectionOffset] - ${firstMask}u;
      logit = 0.0;
      for (var channel = 0u; channel < ${upscaled.channels}u; channel++) {
        var coefficient = network0[network0Offset + channel];
        ${
          multi
            ? `
          if (mask == 1u) { coefficient = network1[network1Offset + channel]; }
          if (mask == 2u) { coefficient = network2[network2Offset + channel]; }
        `
            : ''
        }
        logit += readUpscaled(index, channel) * coefficient;
      }
    }
    lowLogits[lowLogitsOffset + index] = logit;
  `,
    {declarations: getMobileSAMUpscalingRead(upscaled, 'gelu')}
  );

  return {
    invalid,
    invalidHead,
    lowLogits,
    pointer,
    objectScore,
    selectedScore,
    highLogits: undefined
  };
}
