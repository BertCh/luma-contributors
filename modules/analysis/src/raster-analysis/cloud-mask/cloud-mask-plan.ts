// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUNeuralActivationKind} from '../../analysis-core/neural-kernels/index';
import {
  CLOUD_MASK_CLASS_COUNT,
  CLOUD_MASK_REDUCTION_WIDTH,
  type RasterCloudMaskEncoder,
  type RasterCloudMaskModelVersion
} from './cloud-mask-parameters';

type Shape = {width: number; height: number; channels: number};
export type CloudTensor = Shape & {index: number; length: number};
export type CloudConvolution = {
  kind: 'convolution';
  kernel: number;
  padding: number;
  stride: number;
  groups: number;
  activation: GPUNeuralActivationKind;
};
type CloudKernel =
  | CloudConvolution
  | {kind: 'normal-moments'; first: boolean; sourceArea: number}
  | {kind: 'normalize' | 'normal-relative'; area: number}
  | {kind: 'spatial-mean'; first: boolean; sourceArea: number}
  | {kind: 'covariance-moments'; first: boolean; sourceArea: number; headWidth: number}
  | {kind: 'covariance-softmax'; headWidth: number}
  | {kind: 'covariance-apply'; headWidth: number}
  | {kind: 'fourier'}
  | {
      kind:
        | 'nearest'
        | 'concatenate'
        | 'shuffle'
        | 'slice'
        | 'mish'
        | 'relu'
        | 'gelu'
        | 'add'
        | 'affine'
        | 'layer-relative'
        | 'layer-norm'
        | 'gate'
        | 'scaled-add'
        | 'prediction';
      startChannel?: number;
    };

export type CloudWeight =
  | {kind: 'convolution'; name: string; shape: readonly number[]; bias: boolean; batchNorm?: string}
  | {kind: 'affine'; name: string; channels: number; batchNorm: boolean}
  | {kind: 'vector'; name: string; shape: readonly number[]};

export type CloudStep = {
  kernel: CloudKernel;
  inputs: readonly CloudTensor[];
  output: CloudTensor;
  weight?: CloudWeight;
};

export type CloudNetwork = {
  steps: readonly CloudStep[];
  scratchLengths: readonly number[];
  scratchSlots: readonly number[];
  commandNodeCount: number;
};

type CloudStackModel = {encoder: RasterCloudMaskEncoder; modelVersion: RasterCloudMaskModelVersion};

export function getCloudWeightLength(weight: CloudWeight): number {
  if (weight.kind === 'affine') return 2 * weight.channels;
  const length = weight.shape.reduce((product, count) => product * count, 1);
  return length + (weight.kind === 'convolution' ? weight.shape[0] : 0);
}

export function planCloudNetwork(
  width: number,
  height: number,
  models: readonly CloudStackModel[]
): CloudNetwork {
  const steps: CloudStep[] = [];
  const tile = {width, height, channels: 3};
  const input: CloudTensor = {...tile, index: -1, length: width * height * 3};
  function write(
    kernel: CloudKernel,
    inputs: readonly CloudTensor[],
    shape: Shape,
    weight?: CloudWeight
  ) {
    const output: CloudTensor = {
      ...shape,
      index: steps.length,
      length: shape.width * shape.height * shape.channels
    };
    steps.push({kernel, inputs, output, weight});
    return output;
  }

  function convolution(
    source: CloudTensor,
    name: string,
    channels: number,
    kernel: number,
    options: {
      stride?: number;
      padding?: number;
      groups?: number;
      activation?: GPUNeuralActivationKind;
      bias?: boolean;
      batchNorm?: string;
      linear?: boolean;
    } = {}
  ) {
    const {
      stride = 1,
      padding = Math.floor(kernel / 2),
      groups = 1,
      activation = 'identity',
      bias = !options.batchNorm,
      batchNorm,
      linear = false
    } = options;
    const outputAxis = (size: number) => Math.floor((size + 2 * padding - kernel) / stride) + 1;
    return write(
      {kind: 'convolution', kernel, padding, stride, groups, activation},
      [source],
      {width: outputAxis(source.width), height: outputAxis(source.height), channels},
      {
        kind: 'convolution',
        name,
        bias,
        batchNorm,
        shape: linear
          ? [channels, source.channels]
          : [channels, source.channels / groups, kernel, kernel]
      }
    );
  }

  function pointwise(kind: 'affine' | 'layer-norm', source: CloudTensor, name: string) {
    const values =
      kind === 'layer-norm' ? write({kind: 'layer-relative'}, [source], source) : source;
    return write({kind}, [values], values, {
      kind: 'affine',
      name,
      channels: source.channels,
      batchNorm: kind === 'affine'
    });
  }

  function combine(
    kind: 'add' | 'gate' | 'scaled-add',
    first: CloudTensor,
    second: CloudTensor,
    weight?: CloudWeight
  ) {
    return write({kind}, [first, second], first, weight);
  }

  function nearest(source: CloudTensor, shape: Pick<Shape, 'width' | 'height'>) {
    if (source.width === shape.width && source.height === shape.height) return source;
    return write({kind: 'nearest'}, [source], {
      width: shape.width,
      height: shape.height,
      channels: source.channels
    });
  }

  function concatenate(first: CloudTensor, second: CloudTensor) {
    return write({kind: 'concatenate'}, [first, second], {
      ...first,
      channels: first.channels + second.channels
    });
  }

  function shuffle(source: CloudTensor, name: string, channels: number) {
    const expanded = convolution(source, name, channels * 4, 1);
    const activated = write({kind: 'mish'}, [expanded], expanded);
    return write({kind: 'shuffle'}, [activated], {
      width: expanded.width * 2,
      height: expanded.height * 2,
      channels
    });
  }

  function reduce(
    kind: 'spatial-mean' | 'normal-moments' | 'covariance-moments',
    source: CloudTensor,
    channels: number,
    headWidth = 0
  ) {
    const area = source.width * source.height;
    let sourceArea = area;
    let current = source;
    let first = true;
    do {
      const partialCount = Math.ceil(sourceArea / CLOUD_MASK_REDUCTION_WIDTH);
      const words = kind === 'spatial-mean' ? 1 : kind === 'normal-moments' ? 4 : 3;
      const kernel =
        kind === 'covariance-moments'
          ? ({kind, first, sourceArea, headWidth} as const)
          : ({kind, first, sourceArea} as const);
      current = write(kernel, [current], {width: partialCount, height: words, channels});
      sourceArea = partialCount;
      first = false;
    } while (sourceArea > 1);
    return current;
  }

  const statistics = reduce('normal-moments', input, 3);
  const relative = write(
    {kind: 'normal-relative', area: width * height},
    [input, statistics],
    tile
  );
  const normalized = write({kind: 'normalize', area: width * height}, [relative, statistics], tile);

  function regnet(version: RasterCloudMaskModelVersion) {
    const stem = version === 4 ? 'encoder.model.stem' : 'layers.0.0';
    let current = convolution(normalized, `${stem}.conv`, 32, 3, {
      stride: 2,
      activation: 'relu',
      batchNorm: `${stem}.bn`
    });
    const features = [current];
    const stageWidths = [48, 104, 208, 440];
    const stageDepths = [1, 3, 6, 6];
    for (const [stage, channels] of stageWidths.entries()) {
      const prefix = version === 4 ? `encoder.model.s${stage + 1}` : `layers.0.${stage + 1}`;
      for (let block = 0; block < stageDepths[stage]; block++) {
        const name = `${prefix}.b${block + 1}`;
        const shortcut = current;
        const stride = block === 0 ? 2 : 1;
        const reduced = convolution(current, `${name}.conv1.conv`, channels, 1, {
          activation: 'relu',
          batchNorm: `${name}.conv1.bn`
        });
        const spatial = convolution(reduced, `${name}.conv2.conv`, channels, 3, {
          stride,
          groups: channels / 8,
          activation: 'relu',
          batchNorm: `${name}.conv2.bn`
        });
        const mean = reduce('spatial-mean', spatial, channels);
        const squeeze = convolution(mean, `${name}.se.fc1`, shortcut.channels / 4, 1, {
          activation: 'relu'
        });
        const excitation = convolution(squeeze, `${name}.se.fc2`, channels, 1, {
          activation: 'sigmoid'
        });
        const gated = combine('gate', spatial, excitation);
        const projected = convolution(gated, `${name}.conv3.conv`, channels, 1, {
          batchNorm: `${name}.conv3.bn`
        });
        const residual =
          block === 0
            ? convolution(shortcut, `${name}.downsample.conv`, channels, 1, {
                stride,
                batchNorm: `${name}.downsample.bn`
              })
            : shortcut;
        const summed = combine('add', projected, residual);
        current = write({kind: 'relu'}, [summed], summed);
      }
      features.push(current);
    }
    return features;
  }

  function edgeNext(version: RasterCloudMaskModelVersion) {
    const stemConvolution = version === 4 ? 'encoder.model.stem_0' : 'layers.0.0.0';
    const stemNorm = version === 4 ? 'encoder.model.stem_1' : 'layers.0.0.1';
    let current = convolution(normalized, stemConvolution, 48, 4, {stride: 4, padding: 0});
    current = pointwise('layer-norm', current, stemNorm);
    const stem = current;
    const features: CloudTensor[] = [];
    const stageWidths = [48, 96, 160, 304];
    const stageDepths = [3, 3, 9, 3];
    const kernelSizes = [3, 5, 7, 9];
    const scaleCounts = [2, 2, 3, 4];
    for (const [stage, channels] of stageWidths.entries()) {
      const stageName = version === 4 ? `encoder.model.stages_${stage}` : `layers.0.1.${stage}`;
      if (stage > 0) {
        current = pointwise('layer-norm', current, `${stageName}.downsample.0`);
        current = convolution(current, `${stageName}.downsample.1`, channels, 2, {
          stride: 2,
          padding: 0
        });
      }
      for (let block = 0; block < stageDepths[stage]; block++) {
        const name = `${stageName}.blocks.${block}`;
        const shortcut = current;
        if (stage > 0 && block === stageDepths[stage] - 1) {
          const scaleCount = scaleCounts[stage];
          const splitWidth = Math.ceil(channels / scaleCount);
          let accumulated: CloudTensor | undefined;
          let lastScale: CloudTensor | undefined;
          for (let scale = 0; scale < scaleCount; scale++) {
            const startChannel = scale * splitWidth;
            let split = write({kind: 'slice', startChannel}, [current], {
              ...current,
              channels: Math.min(splitWidth, channels - startChannel)
            });
            if (scale < scaleCount - 1) {
              if (lastScale) split = combine('add', split, lastScale);
              lastScale = convolution(split, `${name}.convs.${scale}`, splitWidth, 3, {
                groups: splitWidth
              });
              split = lastScale;
            }
            accumulated = accumulated ? concatenate(accumulated, split) : split;
          }
          current = accumulated!;
          if (stage === 1) {
            const encoding = write({kind: 'fourier'}, [], {...current, channels: 64});
            const position = convolution(
              encoding,
              `${name}.pos_embd.token_projection`,
              channels,
              1
            );
            current = combine('add', current, position);
          }
          const normalizedAttention = pointwise('layer-norm', current, `${name}.norm_xca`);
          const queryKeyValue = convolution(
            normalizedAttention,
            `${name}.xca.qkv`,
            channels * 3,
            1,
            {linear: true}
          );
          const headWidth = channels / 8;
          const moment = reduce(
            'covariance-moments',
            queryKeyValue,
            channels * headWidth,
            headWidth
          );
          const attention = write(
            {kind: 'covariance-softmax', headWidth},
            [moment],
            {
              width: headWidth,
              height: 1,
              channels
            },
            {kind: 'vector', name: `${name}.xca.temperature`, shape: [8, 1, 1]}
          );
          const attended = write(
            {kind: 'covariance-apply', headWidth},
            [queryKeyValue, attention],
            current
          );
          const projected = convolution(attended, `${name}.xca.proj`, channels, 1, {linear: true});
          current = combine('scaled-add', current, projected, {
            kind: 'vector',
            name: `${name}.gamma_xca`,
            shape: [channels]
          });
        } else {
          current = convolution(current, `${name}.conv_dw`, channels, kernelSizes[stage], {
            groups: channels
          });
        }
        current = pointwise('layer-norm', current, `${name}.norm`);
        current = convolution(current, `${name}.mlp.fc1`, 4 * channels, 1, {linear: true});
        current = write({kind: 'gelu'}, [current], current);
        current = convolution(current, `${name}.mlp.fc2`, channels, 1, {linear: true});
        current = combine('scaled-add', shortcut, current, {
          kind: 'vector',
          name: `${name}.gamma`,
          shape: [channels]
        });
      }
      features.push(current);
    }
    return {stem, features};
  }

  function modernDecoder(features: readonly (CloudTensor | null)[]) {
    let current = features.at(-1)!;
    const widths = [256, 128, 64, 32, 16];
    for (const [index, channels] of widths.entries()) {
      const skip = features[features.length - 2 - index];
      const shape =
        index === 4
          ? tile
          : (skip ?? {width: Math.floor(width / 2), height: Math.floor(height / 2)});
      current = nearest(current, shape);
      if (skip) current = concatenate(current, skip);
      const name = `decoder.blocks.${index}`;
      current = convolution(current, `${name}.conv1.0`, channels, 3, {
        activation: 'relu',
        batchNorm: `${name}.conv1.1`
      });
      current = convolution(current, `${name}.conv2.0`, channels, 3, {
        activation: 'relu',
        batchNorm: `${name}.conv2.1`
      });
    }
    return convolution(current, 'segmentation_head.0', CLOUD_MASK_CLASS_COUNT, 3);
  }

  function legacyDecoder(deep: CloudTensor, skips: readonly CloudTensor[]) {
    let current = pointwise('affine', deep, 'layers.1');
    current = write({kind: 'relu'}, [current], current);
    function mishConv(source: CloudTensor, name: string, channels: number) {
      const convolved = convolution(source, name, channels, 3);
      return write({kind: 'mish'}, [convolved], convolved);
    }

    current = mishConv(current, 'layers.3.0.0', 2 * deep.channels);
    current = mishConv(current, 'layers.3.1.0', deep.channels);
    for (const [index, skip] of skips.entries()) {
      const name = `layers.${4 + index}`;
      const up = nearest(
        shuffle(current, `${name}.shuf.0.0`, Math.floor(current.channels / 2)),
        skip
      );
      const merged = concatenate(up, pointwise('affine', skip, `${name}.bn`));
      const activated = write({kind: 'mish'}, [merged], merged);
      const channels =
        index === skips.length - 1 ? Math.floor(merged.channels / 2) : merged.channels;
      current = mishConv(activated, `${name}.conv1.0`, channels);
      current = mishConv(current, `${name}.conv2.0`, channels);
    }
    const finalIndex = 4 + skips.length;
    current = nearest(shuffle(current, `layers.${finalIndex}.0.0`, current.channels), tile);
    const shortcut = concatenate(current, normalized);
    current = mishConv(shortcut, `layers.${finalIndex + 3}.convpath.0.0`, shortcut.channels);
    current = convolution(current, `layers.${finalIndex + 3}.convpath.1.0`, shortcut.channels, 3);
    current = combine('add', current, shortcut);
    current = write({kind: 'mish'}, [current], current);
    return convolution(current, `layers.${finalIndex + 4}.0`, CLOUD_MASK_CLASS_COUNT, 1);
  }

  const predictions = models.map(({encoder, modelVersion}) => {
    if (encoder === 'regnety_004') {
      const features = regnet(modelVersion);
      return modelVersion === 4
        ? modernDecoder(features)
        : legacyDecoder(features[4], features.slice(0, 4).reverse());
    }
    const {stem, features} = edgeNext(modelVersion);
    return modelVersion === 4
      ? modernDecoder([null, ...features])
      : legacyDecoder(features[3], [stem]);
  });
  write({kind: 'prediction'}, [...predictions, statistics], {
    ...tile,
    channels: CLOUD_MASK_CLASS_COUNT
  });

  // Keep every skip live through its last read. A node cannot reuse an input's slot for its output.
  const lastUse = steps.map((_, index) => index);
  for (const {inputs, output} of steps) {
    for (const source of inputs) {
      if (source.index >= 0) lastUse[source.index] = output.index;
    }
  }
  const slotEnds: number[] = [];
  const scratchLengths: number[] = [];
  const scratchSlots = steps.slice(0, -1).map(({output}) => {
    let selected = -1;
    let smallestGrowth = Infinity;
    for (const [slot, end] of slotEnds.entries()) {
      const growth = Math.max(0, output.length - scratchLengths[slot]);
      if (end < output.index && growth < smallestGrowth) {
        selected = slot;
        smallestGrowth = growth;
      }
    }
    if (selected === -1) {
      selected = scratchLengths.length;
      scratchLengths.push(0);
    }
    slotEnds[selected] = lastUse[output.index];
    scratchLengths[selected] = Math.max(scratchLengths[selected], output.length);
    return selected;
  });
  return {
    steps,
    scratchLengths,
    scratchSlots,
    // Reset the tile certificate, then collect each three-command convolution's certificate.
    commandNodeCount: steps.reduce(
      (total, step) => total + (step.kernel.kind === 'convolution' ? 4 : 1),
      1
    )
  };
}
