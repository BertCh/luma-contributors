// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  getMobileSAMUpscalingRead,
  normalizeMobileSAM,
  projectMobileSAMUpscaling,
  type MobileSAMImage
} from '../segment-anything/mobile-sam-kernels';
import {mobileSAMPort, type MobileSAMTensor} from '../segment-anything/mobile-sam-program';
import {
  NETWORK_BILINEAR,
  NETWORK_SIGMOID,
  POOL_DECLARATIONS
} from '../sky-segmentation/u2netp-kernels';
import {planSAMTwoWayTransformer, predictSAMToken} from './sam-two-way-transformer';
import {
  applySAM2Gelu,
  combineSAM2Completion,
  findSAM2InvalidWeights,
  findSAM2InvalidWords,
  publishSAM2Completion,
  publishSAM2Tensor,
  type SAM2CompletionCheck
} from './sam2-kernels';
import {
  getSAM2FeatureSizes,
  SAM2_DECODER_MAXIMUM_QUERY_KEY_MAGNITUDE,
  SAM2_EMBEDDING_STRIDE,
  SAM2_MASK_COUNT,
  type SAM2Grid,
  type SAM2ModelShape
} from './sam2-parameters';
import {SAM2Program} from './sam2-program';
import {
  planSAM2Prompts,
  SAM2_FIRST_MASK_TOKEN,
  SAM2_IOU_TOKEN,
  SAM2_OBJECT_TOKEN,
  type SAM2PromptShape
} from './sam2-prompts';

const DECODER_PREFIX = 'mask_decoder';
const STABILITY_DELTA = 0.05;

function addSAM2UpscalingSkip(
  program: SAM2Program,
  name: string,
  source: ReturnType<typeof projectMobileSAMUpscaling>,
  skip: MobileSAMTensor
): MobileSAMImage {
  const {side, channels, data: features} = source;
  const data = program.allocate(name, side ** 2 * channels, 'float32');
  program.kernel(
    name,
    {features, weights: program.weightTensor(source.bias), skip},
    {destination: data},
    data.length,
    /* wgsl */ `
    destination[destinationOffset + index] = readUpscaled(index / ${channels}u, index % ${channels}u) +
      skip[skipOffset + index];
  `,
    {declarations: getMobileSAMUpscalingRead(source, 'linear')}
  );
  return {side, channels, data};
}

export function planSAM2Decoder(
  model: SAM2ModelShape,
  grid: SAM2Grid,
  options: SAM2PromptShape & {multimask: boolean; dynamicMultimask: boolean}
) {
  const program = new SAM2Program();
  const {logits, scores, objectScore, lowSide, checks} = planSAM2DecoderHeads(
    program,
    model,
    grid,
    options
  );
  const complete = combineSAM2Completion(program, 'decode-complete', [
    ...checks,
    ...findSAM2InvalidWeights(program)
  ]);
  planSAM2MaskOutputs(
    program,
    grid,
    lowSide,
    options.multimask,
    options.dynamicMultimask,
    logits,
    scores,
    complete
  );
  publishSAM2Tensor(program, 'output.objectScoreLogit', objectScore, complete);
  publishSAM2Completion(program, complete);
  return program;
}

/** Shared mask decoder heads. Video supplies a memory-conditioned embedding. */
export function planSAM2DecoderHeads(
  program: SAM2Program,
  model: SAM2ModelShape,
  grid: SAM2Grid,
  options: SAM2PromptShape,
  videoImage?: MobileSAMTensor,
  maskInput?: MobileSAMTensor
) {
  const {channels, decoderHeads, decoderDepth} = model;
  const side = model.imageSize / SAM2_EMBEDDING_STRIDE;
  const sizes = getSAM2FeatureSizes(model);
  const embedding = videoImage ?? mobileSAMPort('features.embedding', sizes.embedding, 'float32');
  const fine = mobileSAMPort(
    'features.highResolutionFeatures[0]',
    sizes.highResolutionFeatures[0],
    'float32'
  );
  const middle = mobileSAMPort(
    'features.highResolutionFeatures[1]',
    sizes.highResolutionFeatures[1],
    'float32'
  );
  const invalidEmbedding = findSAM2InvalidWords(program, 'embedding', embedding);
  const invalidFine = findSAM2InvalidWords(program, 'fine-features', fine);
  const invalidMiddle = findSAM2InvalidWords(program, 'middle-features', middle);
  const {
    tokens,
    addPosition,
    invalid,
    invalidMask,
    keys: initialKeys
  } = planSAM2Prompts(program, model, grid, options, videoImage, maskInput);
  const invalidProjections: SAM2CompletionCheck[] = [];
  const {queries, keys} = planSAMTwoWayTransformer(
    program,
    `${DECODER_PREFIX}.transformer`,
    {
      channels,
      heads: decoderHeads,
      depth: decoderDepth,
      feedForwardChannels: channels * 8,
      feedForwardLayers: ['mlp.layers.0', 'mlp.layers.1']
    },
    tokens,
    initialKeys,
    addPosition,
    (name, query, key) => {
      for (const [role, projection] of [
        ['query', query],
        ['key', key]
      ] as const) {
        const value = findSAM2InvalidWords(
          program,
          `${name}-${role}-range`,
          projection,
          SAM2_DECODER_MAXIMUM_QUERY_KEY_MAGNITUDE
        );
        invalidProjections.push({value, expected: 0});
      }
    }
  );

  const first = projectMobileSAMUpscaling(
    program,
    `${DECODER_PREFIX}.output_upscaling.0`,
    {data: keys, side, channels},
    channels / 4
  );
  const withMiddle = addSAM2UpscalingSkip(program, 'decoder-add-middle-skip', first, middle);
  const normalized = normalizeMobileSAM(
    program,
    `${DECODER_PREFIX}.output_upscaling.1`,
    withMiddle.data,
    withMiddle.channels,
    1e-6
  );
  applySAM2Gelu(program, 'decoder-first-upscaling-gelu', normalized);
  const second = projectMobileSAMUpscaling(
    program,
    `${DECODER_PREFIX}.output_upscaling.3`,
    {...withMiddle, data: normalized},
    channels / 8
  );
  const withFine = addSAM2UpscalingSkip(program, 'decoder-add-fine-skip', second, fine);
  applySAM2Gelu(program, 'decoder-second-upscaling-gelu', withFine.data);

  const predict = (name: string, token: number, outputWidth: number) =>
    predictSAMToken(program, name, queries, token, channels, outputWidth);
  const objectScore = predict(`${DECODER_PREFIX}.pred_obj_score_head`, SAM2_OBJECT_TOKEN, 1);
  const quality = predict(`${DECODER_PREFIX}.iou_prediction_head`, SAM2_IOU_TOKEN, SAM2_MASK_COUNT);
  const scores = program.allocate('iou-scores', SAM2_MASK_COUNT, 'float32');
  program.kernel(scores.name, {source: quality}, {result: scores}, scores.length, NETWORK_SIGMOID, {
    declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL
  });
  const networks = Array.from({length: SAM2_MASK_COUNT}, (_, mask) =>
    predict(
      `${DECODER_PREFIX}.output_hypernetworks_mlps.${mask}`,
      SAM2_FIRST_MASK_TOKEN + mask,
      withFine.channels
    )
  );
  const lowSide = withFine.side;
  const lowArea = lowSide ** 2;
  const logits = program.allocate('unselected-mask-logits', SAM2_MASK_COUNT * lowArea, 'float32');
  // Unlike the video tracker, the image predictor never suppresses masks based on object score.
  program.kernel(
    logits.name,
    {
      features: withFine.data,
      networkZero: networks[0],
      networkOne: networks[1],
      networkTwo: networks[2],
      networkThree: networks[3]
    },
    {logits},
    logits.length,
    /* wgsl */ `
    let maskIndex = index / ${lowArea}u;
    let base = featuresOffset + index % ${lowArea}u * ${withFine.channels}u;
    var logit = 0.0;
    for (var channel = 0u; channel < ${withFine.channels}u; channel++) {
      var coefficient = networkZero[networkZeroOffset + channel];
      if (maskIndex == 1u) { coefficient = networkOne[networkOneOffset + channel]; }
      if (maskIndex == 2u) { coefficient = networkTwo[networkTwoOffset + channel]; }
      if (maskIndex == 3u) { coefficient = networkThree[networkThreeOffset + channel]; }
      logit += features[base + channel] * coefficient;
    }
    logits[logitsOffset + index] = logit;
  `
  );
  const invalidLogits = findSAM2InvalidWords(program, 'all-mask-logits', logits);
  const invalidScores = findSAM2InvalidWords(program, 'all-mask-scores', scores);
  const invalidObjectScore = findSAM2InvalidWords(program, 'object-score', objectScore);
  const invalidValues = [
    invalid,
    invalidEmbedding,
    invalidFine,
    invalidMiddle,
    invalidLogits,
    invalidScores,
    invalidObjectScore
  ];
  if (invalidMask) invalidValues.push(invalidMask);
  const checks: SAM2CompletionCheck[] = [
    ...invalidValues.map(value => ({value, expected: 0 as const})),
    ...invalidProjections
  ];
  // The bypass uses the transformer and object-score head. Upscaling, IoU and
  // predicted mask flags certify only the ordinary decoder's outputs.
  const pointerChecks: SAM2CompletionCheck[] = [
    {value: invalid, expected: 0},
    {value: invalidEmbedding, expected: 0},
    {value: invalidObjectScore, expected: 0},
    ...invalidProjections
  ];
  if (invalidMask) pointerChecks.push({value: invalidMask, expected: 0});
  return {logits, scores, objectScore, queries, lowSide, checks, pointerChecks};
}

export function selectSAM2StableMask(
  program: SAM2Program,
  logits: MobileSAMTensor,
  scores: MobileSAMTensor,
  lowArea: number
) {
  const intersection = program.allocate('single-mask-intersection-rows', lowArea, 'uint32');
  const unionRows = program.allocate('single-mask-union-rows', lowArea, 'uint32');
  program.kernel(
    'classify-single-mask-stability',
    {logits},
    {intersection, unionRows},
    lowArea,
    /* wgsl */ `
    let value = logits[logitsOffset + index];
    intersection[intersectionOffset + index] = u32(value > ${STABILITY_DELTA});
    unionRows[unionRowsOffset + index] = u32(value > -${STABILITY_DELTA});
  `
  );
  const intersectionCount = program.sum('single-mask-intersection-count', intersection);
  const unionCount = program.sum('single-mask-union-count', unionRows);
  const selected = program.allocate('stable-mask-token', 1, 'uint32');
  program.kernel(
    'select-stable-single-mask',
    {scores, intersectionCount, unionCount},
    {selected},
    1,
    /* wgsl */ `
    let denominator = unionCount[unionCountOffset];
    let numerator = intersectionCount[intersectionCountOffset];
    var best = 0u;
    // Native Tiny's low-resolution area is 65536, so both integer products are exact.
    if (100u * numerator < 98u * denominator) {
      best = 1u;
      var bestScore = scores[scoresOffset + best];
      for (var candidate = 2u; candidate < 4u; candidate++) {
        let confidence = scores[scoresOffset + candidate];
        if (confidence > bestScore) {
          best = candidate;
          bestScore = confidence;
        }
      }
    }
    selected[selectedOffset] = best;
  `
  );
  return selected;
}

export function planSAM2MaskOutputs(
  program: SAM2Program,
  grid: SAM2Grid,
  side: number,
  multimask: boolean,
  dynamicMultimask: boolean,
  logits: MobileSAMTensor,
  scores: MobileSAMTensor,
  complete: MobileSAMTensor<'uint32'>
) {
  const maskCount = multimask ? 3 : 1;
  const area = side ** 2;
  const gridArea = grid.width * grid.height;
  const selected =
    !multimask && dynamicMultimask
      ? selectSAM2StableMask(program, logits, scores, area)
      : undefined;
  const maskIndex = (position: string) =>
    selected ? 'selected[selectedOffset]' : multimask ? `(${position}) + 1u` : '0u';
  const selection: Record<string, MobileSAMTensor<'uint32'>> = selected ? {selected} : {};
  const low = mobileSAMPort('output.lowResolutionLogits', maskCount * area, 'float32');
  const nativeLogits = program.allocate('selected-native-logits', low.length, 'float32');
  program.kernel(
    nativeLogits.name,
    {logits, ...selection},
    {destination: nativeLogits},
    nativeLogits.length,
    /* wgsl */ `
    let maskIndex = ${maskIndex(`index / ${area}u`)};
    destination[destinationOffset + index] = logits[logitsOffset + maskIndex * ${area}u + index % ${area}u];
  `
  );
  program.kernel(
    'publish-native-logits',
    {nativeLogits, complete},
    {destination: low},
    low.length,
    /* wgsl */ `
    let value = nativeLogits[nativeLogitsOffset + index];
    destination[destinationOffset + index] = select(missing(), clamp(value, -32.0, 32.0), complete[completeOffset] == 1u);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const iou = mobileSAMPort('output.iou', maskCount, 'float32');
  program.kernel(
    'publish-mask-scores',
    {scores, complete, ...selection},
    {iou},
    maskCount,
    /* wgsl */ `
    let maskIndex = ${maskIndex('index')};
    let value = scores[scoresOffset + maskIndex];
    iou[iouOffset + index] = select(missing(), value, complete[completeOffset] == 1u);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const destination = mobileSAMPort('output.maskLogits', maskCount * gridArea, 'float32');
  program.kernel(
    'publish-original-grid-logits',
    {source: nativeLogits, complete},
    {result: destination},
    destination.length,
    /* wgsl */ `
      if (complete[completeOffset] != 1u) {
        result[resultOffset + index] = missing();
        return;
      }
      ${NETWORK_BILINEAR}
    `,
    {
      declarations: RASTER_FINITE_WGSL + POOL_DECLARATIONS,
      constants: {
        INPUT_WIDTH: side,
        INPUT_HEIGHT: side,
        OUTPUT_WIDTH: grid.width,
        OUTPUT_HEIGHT: grid.height
      }
    }
  );
}
