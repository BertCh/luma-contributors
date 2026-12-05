// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {TINYCLIP_LIMITS, TinyCLIPTokenizer} from '@luma-contributors/analysis/raster-analysis';
import {getGPUTextPointingParameterValues} from '../../../../modules/analysis/src/raster-analysis/text-pointing/index';

const TINYCLIP_PHOTO_ID = 'ask-the-scene-tinyclip';

export type TinyCLIPTowerConfig = {
  modelWidth: number;
  headCount: number;
  hiddenWidth: number;
  layerCount: number;
};

export type TinyCLIPPhotoConfig = {
  vision: TinyCLIPTowerConfig & {imageSize: number; patchSize: number};
  text: TinyCLIPTowerConfig;
  tokenizer: import('@luma-contributors/analysis/raster-analysis').TinyCLIPTokenizerProps;
  embeddingWidth: number;
  minimumSimilarity: number;
  confidenceMidpoint?: number;
  confidenceScale?: number;
  intersectionOverUnionThreshold?: number;
};

export function isRecord(input: unknown): input is Record<string, unknown> {
  return Boolean(input && typeof input === 'object' && !Array.isArray(input));
}

function checkTower(name: string, tower: TinyCLIPTowerConfig) {
  const id = TINYCLIP_PHOTO_ID;
  validateRequirement(id, isRecord(tower), `tinyclip.${name} must be a tower configuration`);
  validateCapacity(id, `${name}.modelWidth`, tower.modelWidth, 1, TINYCLIP_LIMITS.maximumWidth);
  validateCapacity(id, `${name}.headCount`, tower.headCount, 1, TINYCLIP_LIMITS.maximumHeadCount);
  validateRequirement(
    id,
    tower.modelWidth % tower.headCount === 0,
    `${name}.headCount must divide modelWidth`
  );
  validateCapacity(
    id,
    `${name}.hiddenWidth`,
    tower.hiddenWidth,
    1,
    TINYCLIP_LIMITS.maximumHiddenWidth
  );
  validateCapacity(
    id,
    `${name}.layerCount`,
    tower.layerCount,
    1,
    TINYCLIP_LIMITS.maximumLayerCount
  );
}

function encoderWeights<Weight>(
  tower: TinyCLIPTowerConfig,
  prefix: string,
  rowCount: number,
  embeddingWidth: number,
  read: (name: string, shape: readonly number[]) => Weight
) {
  const {modelWidth, hiddenWidth, headCount, layerCount} = tower;
  const norm = (name: string) => ({
    scale: read(`${name}.scale`, [modelWidth]),
    shift: read(`${name}.shift`, [modelWidth])
  });
  const linear = (name: string, inputWidth: number, outputWidth: number) => ({
    weights: read(`${name}.weight`, [outputWidth, inputWidth]),
    bias: read(`${name}.bias`, [outputWidth])
  });
  return {
    modelWidth,
    headCount,
    hiddenWidth,
    embeddingWidth,
    positionEmbedding: read(`${prefix}.position_embedding`, [rowCount, modelWidth]),
    projection: read(`${prefix}.projection`, [modelWidth, embeddingWidth]),
    outputNorm: norm(`${prefix}.output_norm`),
    blocks: Array.from({length: layerCount}, (_, index) => {
      const path = `${prefix}.blocks.${index}`;
      return {
        attentionNorm: norm(`${path}.attention_norm`),
        query: linear(`${path}.query`, modelWidth, modelWidth),
        key: linear(`${path}.key`, modelWidth, modelWidth),
        value: linear(`${path}.value`, modelWidth, modelWidth),
        attentionOutput: linear(`${path}.attention_output`, modelWidth, modelWidth),
        feedForwardNorm: norm(`${path}.feed_forward_norm`),
        feedForwardExpansion: linear(`${path}.expansion`, modelWidth, hiddenWidth),
        feedForwardOutput: linear(`${path}.output`, hiddenWidth, modelWidth)
      };
    })
  };
}

/** The same names and shapes drive preflight and the actual upload allocator. */
export function getTinyCLIPPhotoLayout(configuration: TinyCLIPPhotoConfig) {
  const id = TINYCLIP_PHOTO_ID;
  validateRequirement(id, isRecord(configuration), 'tinyclip must be a model configuration object');
  const {
    vision,
    text,
    tokenizer: tokenizerProps,
    embeddingWidth,
    minimumSimilarity
  } = configuration;
  checkTower('vision', vision);
  checkTower('text', text);
  validateRequirement(
    id,
    isRecord(tokenizerProps),
    'tinyclip.tokenizer must be a tokenizer configuration object'
  );
  const tokenizer = new TinyCLIPTokenizer(tokenizerProps);
  validateCapacity(id, 'embeddingWidth', embeddingWidth, 1, TINYCLIP_LIMITS.maximumEmbeddingWidth);
  const {imageSize, patchSize} = vision;
  validateCapacity(id, 'vision.imageSize', imageSize, 1, TINYCLIP_LIMITS.maximumImageSize);
  validateCapacity(id, 'vision.patchSize', patchSize, 1, TINYCLIP_LIMITS.maximumPatchSize);
  validateRequirement(id, imageSize % patchSize === 0, 'vision.patchSize must divide imageSize');
  const patchCount = (imageSize / patchSize) ** 2;
  validateCapacity(id, 'vision patch count', patchCount, 1, TINYCLIP_LIMITS.maximumPatchCount);

  return {
    tokenizer,
    imageSize,
    patchSize,
    embeddingWidth,
    pointingParameters: getGPUTextPointingParameterValues({
      minimumSimilarity,
      confidenceMidpoint: configuration.confidenceMidpoint ?? minimumSimilarity,
      confidenceScale: configuration.confidenceScale ?? 10,
      intersectionOverUnionThreshold: configuration.intersectionOverUnionThreshold ?? 0.5
    }),
    text<Weight>(read: (name: string, shape: readonly number[]) => Weight) {
      return {
        weights: encoderWeights(text, 'text', tokenizer.contextLength, embeddingWidth, read),
        tokenEmbedding: read('text.token_embedding', [tokenizer.vocabularySize, text.modelWidth])
      };
    },
    vision<Weight>(read: (name: string, shape: readonly number[]) => Weight) {
      return {
        weights: encoderWeights(vision, 'vision', patchCount + 1, embeddingWidth, read),
        patchEmbedding: read('vision.patch_embedding', [
          vision.modelWidth,
          3,
          patchSize,
          patchSize
        ]),
        classEmbedding: read('vision.class_embedding', [vision.modelWidth]),
        inputNorm: {
          scale: read('vision.input_norm.scale', [vision.modelWidth]),
          shift: read('vision.input_norm.shift', [vision.modelWidth])
        }
      };
    }
  };
}
