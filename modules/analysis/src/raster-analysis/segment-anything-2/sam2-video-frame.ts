// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EFFICIENT_TAM_RESIZE_WGSL} from '../video-segment-anything/efficienttam-kernels';
import {planEfficientTAMMemoryEncoder} from '../video-segment-anything/efficienttam-memory';
import {EFFICIENT_TAM_CONFIGURATION} from '../video-segment-anything/efficienttam-parameters';
import {projectMobileSAM} from '../segment-anything/mobile-sam-kernels';
import {mobileSAMPort, type MobileSAMTensor} from '../segment-anything/mobile-sam-program';
import {planSAM2DecoderHeads, selectSAM2StableMask} from './sam2-decoder';
import {
  combineSAM2Completion,
  findSAM2InvalidWeights,
  findSAM2InvalidWords,
  publishSAM2Tensor,
  type SAM2CompletionCheck
} from './sam2-kernels';
import {getSAM2FeatureSizes, type SAM2Grid, type SAM2ModelShape} from './sam2-parameters';
import {SAM2Program} from './sam2-program';
import {SAM2_FIRST_MASK_TOKEN, type SAM2PromptShape} from './sam2-prompts';
import {planSAM2VideoBinaryMask} from './sam2-video-binary-mask';
import {planSAM2MemoryAttention} from './sam2-video-memory';
import {
  getSAM2VideoMemoryLayout,
  SAM2_VIDEO_MEMORY_CHANNELS,
  SAM2_VIDEO_MEMORY_DEPTH,
  SAM2_VIDEO_PARAMETER_LENGTH,
  SAM2_VIDEO_STATE_LENGTH
} from './sam2-video-parameters';

// The video heads use this logit for occluded masks, which still produce a memory.
const NO_OBJECT_LOGIT = -1024;
// The shared encoder's stable sigmoid maps these logits to exact float32 zero and one.
const BINARY_MEMORY_LOGIT = 1024;

type FrameShape = SAM2PromptShape & {
  stage: 'initialize' | 'track';
  inputMode?: 'decoder' | 'binary-mask';
  memoryCapacity: number;
};

export function planSAM2VideoFrame(
  model: SAM2ModelShape,
  grid: SAM2Grid,
  options: FrameShape,
  memoryChannels = SAM2_VIDEO_MEMORY_CHANNELS,
  memoryDepth = SAM2_VIDEO_MEMORY_DEPTH
) {
  const program = new SAM2Program();
  const {stage, memoryCapacity} = options;
  const width = model.channels;
  const {side, spatialLength, memoryLength} = getSAM2VideoMemoryLayout(
    memoryCapacity,
    model,
    memoryChannels
  );
  const memory = mobileSAMPort('memory', memoryLength, 'float32');
  const memoryState = mobileSAMPort('memoryState', SAM2_VIDEO_STATE_LENGTH, 'uint32');
  const parameters = mobileSAMPort('parameters', SAM2_VIDEO_PARAMETER_LENGTH, 'uint32');
  const inputComplete = mobileSAMPort('features.status.complete', 1, 'uint32');
  const inputIncomplete = mobileSAMPort('output.status.inputIncomplete', 1, 'uint32');
  const overflow = mobileSAMPort('output.status.overflow', 1, 'uint32');
  // Zero refuses the submission; a positive word is the next count, so the slot is count - 1.
  const admission = program.allocate('video-admitted-count', 1, 'uint32');
  const admitted = program.allocate('video-admitted', 1, 'uint32');
  program.kernel(
    'admit-video-frame',
    {parameters, inputComplete, ...(stage === 'track' && {memoryState})},
    {admission, admitted, overflow, inputIncomplete},
    1,
    /* wgsl */ `
      let objectIdentity = parameters[parametersOffset + 1u];
      let totalVideoFrames = parameters[parametersOffset + 2u];
      let certified = inputComplete[inputCompleteOffset] == 1u;
      var valid = objectIdentity != 0xffffffffu;
      var full = false;
      var nextCount = 1u;
      ${
        stage === 'track'
          ? /* wgsl */ `
        let frameIndex = parameters[parametersOffset];
        let count = memoryState[memoryStateOffset];
        let previous = memoryState[memoryStateOffset + 1u];
        valid = valid && count > 0u && count <= ${memoryCapacity}u &&
          objectIdentity == memoryState[memoryStateOffset + 2u] &&
          frameIndex > previous && frameIndex - previous == 1u;
        full = valid && count == ${memoryCapacity}u;
        nextCount = count + 1u;
      `
          : ''
      }
      // The clip length counts committed frames starting at the prompt, regardless of its index.
      let withinClip = totalVideoFrames == 0u || nextCount <= totalVideoFrames;
      let canCommit = valid && certified && !full && withinClip;
      admission[admissionOffset] = select(0u, nextCount, canCommit);
      admitted[admittedOffset] = u32(canCommit);
      overflow[overflowOffset] = u32(full);
      inputIncomplete[inputIncompleteOffset] = u32(!certified);
    `
  );

  const vision = mobileSAMPort(
    'features.embedding',
    getSAM2FeatureSizes(model).embedding,
    'float32'
  );
  const checks: SAM2CompletionCheck[] = [
    {value: admitted, expected: 1},
    {value: findSAM2InvalidWords(program, 'video-raw-embedding', vision), expected: 0}
  ];
  const binary =
    options.inputMode === 'binary-mask'
      ? planSAM2VideoBinaryMask(program, model.imageSize)
      : undefined;
  let conditioned = vision;
  if (stage === 'initialize' && !binary) {
    const noMemory = program.weight('no_mem_embed', [1, 1, width]);
    conditioned = program.allocate('video-initial-embedding', vision.length, 'float32');
    program.kernel(
      conditioned.name,
      {vision, weights: program.weightTensor(noMemory)},
      {conditioned},
      vision.length,
      /* wgsl */ `
        conditioned[conditionedOffset + index] = vision[visionOffset + index] +
          weights[weightsOffset + ${noMemory.offset}u + index % ${width}u];
      `
    );
  } else if (stage === 'track') {
    conditioned = planSAM2MemoryAttention(
      program,
      {side, width, memoryChannels, memoryDepth, memoryCapacity},
      vision,
      memory,
      admission,
      parameters,
      checks
    );
  }

  const heads = planSAM2DecoderHeads(
    program,
    model,
    grid,
    options,
    conditioned,
    binary?.pointerPrompt
  );
  const {objectScore: decoderObjectScore, queries} = heads;
  // A box adds two sparse points. Zero or one point uses the best of mask tokens 1–3.
  const multimask = !binary && options.pointCount + (options.hasBox ? 2 : 0) <= 1;
  const prediction = binary ?? planSAM2VideoDecoderPrediction(program, heads, multimask);
  const {lowLogits, lowSide, objectScore, score} = prediction;
  const gridLogits = resizeSAM2VideoLogits(program, grid, lowLogits, lowSide);
  const selected = multimask && 'selected' in prediction ? prediction.selected : undefined;

  const maskToken = program.allocate('video-object-mask-token', width, 'float32');
  // Single-mask stability fallback changes the published mask, but its pointer still uses token zero.
  program.kernel(
    maskToken.name,
    {queries, ...(selected && {selected})},
    {maskToken},
    width,
    /* wgsl */ `
    let row = ${SAM2_FIRST_MASK_TOKEN}u${selected ? ' + selected[selectedOffset]' : ''};
    maskToken[maskTokenOffset + index] = queries[queriesOffset + row * ${width}u + index];
  `
  );
  const first = projectMobileSAM(
    program,
    'obj_ptr_proj.layers.0',
    maskToken,
    1,
    width,
    width,
    'relu'
  );
  const second = projectMobileSAM(program, 'obj_ptr_proj.layers.1', first, 1, width, width, 'relu');
  const projectedPointer = projectMobileSAM(
    program,
    'obj_ptr_proj.layers.2',
    second,
    1,
    width,
    width
  );
  const absentPointer = program.weight('no_obj_ptr', [1, width]);
  const pointer = program.allocate('video-object-pointer', width, 'float32');
  // The decoder first applies its own occlusion gate to the pointer. A supplied
  // mask then also substitutes the absent pointer when that mask is empty.
  program.kernel(
    pointer.name,
    {
      projectedPointer,
      objectScore,
      ...(binary && {decoderObjectScore}),
      weights: program.weightTensor(absentPointer)
    },
    {pointer},
    width,
    /* wgsl */ `
      pointer[pointerOffset + index] = select(
        weights[weightsOffset + ${absentPointer.offset}u + index],
        projectedPointer[projectedPointerOffset + index], objectScore[objectScoreOffset] > 0.0${
          binary ? ' && decoderObjectScore[decoderObjectScoreOffset] > 0.0' : ''
        }
      );
    `
  );

  // EfficientTAM-Ti shares Tiny's stride-16 mask encoder: four padded 3×3 downsamplers,
  // two depthwise ConvNeXt fusion blocks and a pointwise memory projection.
  // Predictor preflight reconstructs the stored native logits for each interacted frame.
  const interactionLogits =
    stage === 'initialize' && (binary || options.pointCount > 0 || options.hasBox)
      ? planSAM2ClickedMemoryLogits(program, lowLogits, lowSide, model.imageSize)
      : undefined;
  const encoded = planEfficientTAMMemoryEncoder(
    program,
    {
      ...EFFICIENT_TAM_CONFIGURATION,
      imageSize: model.imageSize,
      embeddingChannels: width,
      memoryChannels
    },
    vision,
    lowLogits,
    interactionLogits
  );
  const absentSpatial = program.weight('no_obj_embed_spatial', [1, memoryChannels]);
  const candidate = program.allocate('video-memory-candidate', spatialLength, 'float32');
  program.kernel(
    candidate.name,
    {encoded, objectScore, weights: program.weightTensor(absentSpatial)},
    {candidate},
    spatialLength,
    /* wgsl */ `
      let offset = select(weights[weightsOffset + ${absentSpatial.offset}u + index % ${memoryChannels}u],
        0.0, objectScore[objectScoreOffset] > 0.0);
      candidate[candidateOffset + index] = encoded[encodedOffset + index] + offset;
    `
  );
  for (const source of [gridLogits, maskToken, projectedPointer]) {
    checks.push({
      value: findSAM2InvalidWords(program, `${source.name}-finite`, source),
      expected: 0
    });
  }
  if (binary) checks.push({value: binary.invalid, expected: 0});
  const complete = planSAM2VideoCommit(
    program,
    {
      admission,
      parameters,
      candidate,
      pointer,
      memory,
      memoryState
    },
    [
      ...checks,
      ...(binary ? heads.pointerChecks : heads.checks),
      ...program.attentionCompletes.map(value => ({value, expected: 1 as const})),
      ...findSAM2InvalidWeights(program)
    ]
  );

  publishSAM2Tensor(program, 'output.lowResolutionLogits', lowLogits, complete);
  publishSAM2Tensor(program, 'output.maskLogits', gridLogits, complete);
  publishSAM2Tensor(program, 'output.iou', score, complete);
  publishSAM2Tensor(program, 'output.objectScoreLogit', objectScore, complete);
  return program;
}

function planSAM2VideoDecoderPrediction(
  program: SAM2Program,
  {logits, scores, objectScore, lowSide}: ReturnType<typeof planSAM2DecoderHeads>,
  multimask: boolean
) {
  const lowArea = lowSide ** 2;
  const selected = multimask
    ? program.allocate('video-selected-mask', 1, 'uint32')
    : selectSAM2StableMask(program, logits, scores, lowArea);
  if (multimask) {
    program.kernel(
      'select-video-mask',
      {scores},
      {selected},
      1,
      /* wgsl */ `
      var best = 1u;
      for (var candidate = 2u; candidate < 4u; candidate++) {
        if (scores[scoresOffset + candidate] > scores[scoresOffset + best]) { best = candidate; }
      }
      selected[selectedOffset] = best;
    `
    );
  }
  const score = program.allocate('video-selected-iou', 1, 'float32');
  program.kernel(
    score.name,
    {scores, selected},
    {score},
    1,
    /* wgsl */ `
    score[scoreOffset] = scores[scoresOffset + selected[selectedOffset]];
  `
  );
  const lowLogits = program.allocate('video-native-logits', lowArea, 'float32');
  program.kernel(
    lowLogits.name,
    {logits, objectScore, selected},
    {lowLogits},
    lowArea,
    /* wgsl */ `
    let maskIndex = selected[selectedOffset];
    lowLogits[lowLogitsOffset + index] = select(
      ${NO_OBJECT_LOGIT}.0, logits[logitsOffset + maskIndex * ${lowArea}u + index],
      objectScore[objectScoreOffset] > 0.0
    );
  `
  );
  return {selected, score, objectScore, lowLogits, lowSide};
}

function resizeSAM2VideoLogits(
  program: SAM2Program,
  grid: SAM2Grid,
  source: MobileSAMTensor,
  sourceSide: number
) {
  const gridLogits = program.allocate('video-grid-logits', grid.width * grid.height, 'float32');
  program.kernel(
    gridLogits.name,
    {lowLogits: source},
    {gridLogits},
    gridLogits.length,
    /* wgsl */ `
    let pixel = vec2u(index % ${grid.width}u, index / ${grid.width}u);
    let coordinate = resizeCoordinate(
      pixel, vec2u(${sourceSide}u), vec2u(${grid.width}u, ${grid.height}u)
    );
    let corners = bilinearCornerIndices(coordinate, vec2u(${sourceSide}u));
    let values = vec4f(lowLogits[lowLogitsOffset + corners.x], lowLogits[lowLogitsOffset + corners.y],
      lowLogits[lowLogitsOffset + corners.z], lowLogits[lowLogitsOffset + corners.w]);
    gridLogits[gridLogitsOffset + index] = interpolateBilinear(values, fract(coordinate));
  `,
    {declarations: EFFICIENT_TAM_RESIZE_WGSL}
  );
  return gridLogits;
}

/** Resize before thresholding. Zero is background in the upstream predictor's interacted frames. */
export function planSAM2ClickedMemoryLogits(
  program: SAM2Program,
  lowLogits: MobileSAMTensor,
  lowSide: number,
  imageSize: number
) {
  const clickedLogits = program.allocate('video-clicked-memory-logits', imageSize ** 2, 'float32');
  program.kernel(
    clickedLogits.name,
    {lowLogits},
    {clickedLogits},
    clickedLogits.length,
    /* wgsl */ `
    let pixel = vec2u(index % ${imageSize}u, index / ${imageSize}u);
    let coordinate = resizeCoordinate(pixel, vec2u(${lowSide}u), vec2u(${imageSize}u));
    let corners = bilinearCornerIndices(coordinate, vec2u(${lowSide}u));
    let values = vec4f(lowLogits[lowLogitsOffset + corners.x], lowLogits[lowLogitsOffset + corners.y],
      lowLogits[lowLogitsOffset + corners.z], lowLogits[lowLogitsOffset + corners.w]);
    let logit = interpolateBilinear(values, fract(coordinate));
    clickedLogits[clickedLogitsOffset + index] = select(-${BINARY_MEMORY_LOGIT}.0, ${BINARY_MEMORY_LOGIT}.0, logit > 0.0);
  `,
    {declarations: EFFICIENT_TAM_RESIZE_WGSL}
  );
  return clickedLogits;
}

type CommitPorts = {
  admission: MobileSAMTensor<'uint32'>;
  parameters: MobileSAMTensor<'uint32'>;
  candidate: MobileSAMTensor;
  pointer: MobileSAMTensor;
  memory: MobileSAMTensor;
  memoryState: MobileSAMTensor<'uint32'>;
};

export function planSAM2VideoCommit(
  program: SAM2Program,
  {admission, parameters, candidate, pointer, memory, memoryState}: CommitPorts,
  checks: readonly SAM2CompletionCheck[]
) {
  const complete = combineSAM2Completion(program, 'video-frame-complete', [
    ...checks,
    {value: findSAM2InvalidWords(program, 'video-memory-candidate-finite', candidate), expected: 0}
  ]);
  const spatialLength = candidate.length;
  const slotLength = spatialLength + pointer.length;
  const published = mobileSAMPort('output.status.complete', 1, 'uint32');
  // One dispatch publishes the certificate and commits this slot and its header. Admission
  // is immutable scratch, so no invocation reads a header another invocation could change.
  program.kernel(
    'commit-video-memory',
    {complete, admission, parameters, candidate, pointer},
    {memory, memoryState, published},
    slotLength,
    /* wgsl */ `
      let success = complete[completeOffset];
      if (index == 0u) { published[publishedOffset] = success; }
      if (success != 1u) { return; }
      let nextCount = admission[admissionOffset];
      let base = memoryOffset + (nextCount - 1u) * ${slotLength}u;
      if (index < ${spatialLength}u) {
        memory[base + index] = candidate[candidateOffset + index];
      } else {
        memory[base + index] = pointer[pointerOffset + index - ${spatialLength}u];
      }
      if (index == 0u) {
        memoryState[memoryStateOffset] = nextCount;
        memoryState[memoryStateOffset + 1u] = parameters[parametersOffset];
        memoryState[memoryStateOffset + 2u] = parameters[parametersOffset + 1u];
      }
    `
  );
  return complete;
}
