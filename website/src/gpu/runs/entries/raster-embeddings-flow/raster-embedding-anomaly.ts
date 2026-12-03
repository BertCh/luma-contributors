// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterEmbeddingAnomalyParameterValues,
  GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH,
  GPURasterEmbeddingAnomaly,
  GPURasterEmbeddingCovariance,
  type GPURasterEmbeddingAnomalyModel
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {
  createEmbeddingRaster,
  createTrainingSet,
  DIMENSIONS,
  getPixelBox,
  getPixelCenter
} from './_lib/embedding';
import {parameters} from './raster-embedding-anomaly.parameters';

const REST = [0.32, 0.55] as const;
const REFERENCE_RADIUS = 5;

export default defineOperationRun({
  parameters,
  rebuildOn: ['method'],
  buildCache: 2,
  caption:
    'Six Sentinel-2 bands stand in for embeddings. The box marks the covariance sample. Nearest label uses examples selected by spectral rules.',
  async createInputs({aspect, random, world}) {
    const raster = await createEmbeddingRaster(aspect);
    const column = Math.floor(REST[0] * raster.columns);
    const row = Math.floor(REST[1] * raster.rows);
    const referencePixel = row * raster.columns + column;
    const referenceMask = Uint32Array.from({length: raster.pixelCount}, (_, pixel) =>
      Number(
        Math.abs((pixel % raster.columns) - column) <= REFERENCE_RADIUS &&
          Math.abs(Math.floor(pixel / raster.columns) - row) <= REFERENCE_RADIUS
      )
    );
    const centers = new Float32Array(raster.pixelCount * 2);
    for (let pixel = 0; pixel < raster.pixelCount; pixel++) {
      centers.set(getPixelCenter(raster, world, pixel), 2 * pixel);
    }
    return {
      ...raster,
      referencePixel,
      referenceMask,
      probePixel: referencePixel,
      cellIndex: createPointIndex(centers),
      training: createTrainingSet(raster, random, 3)
    };
  },
  build(builder, {pixelCount, vectors, referenceMask, training, nearInfrared}, values) {
    const embedding = builder.upload('vectors', 'float32', vectors);
    const distance = builder.allocate('distance', 'float32', pixelCount);
    const validity = builder.allocate('validity', 'uint32', pixelCount);
    const nearest = values.method === 1;
    const nearestLabelIndex = nearest
      ? builder.allocate('nearest-label-index', 'uint32', pixelCount)
      : undefined;
    const ridge = nearest
      ? undefined
      : builder.allocate('parameters', 'float32', GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH);
    let model: GPURasterEmbeddingAnomalyModel;
    if (ridge) {
      const mean = builder.allocate('mean', 'float32', DIMENSIONS).view;
      const covariance = builder.allocate('covariance', 'float32', DIMENSIONS ** 2).view;
      builder.graph.add(
        new GPURasterEmbeddingCovariance({
          pixelCount,
          dimensions: DIMENSIONS,
          vectors: embedding.view,
          mask: builder.upload('reference-mask', 'uint32', referenceMask).view,
          output: {mean, covariance}
        })
      );
      model = {method: 'mahalanobis', mean, covariance, parameters: ridge.view};
    } else {
      model = {
        method: 'nearest-label',
        labelCount: training.count,
        labelVectors: builder.upload('label-vectors', 'float32', training.vectors).view
      };
    }
    builder.graph.add(
      new GPURasterEmbeddingAnomaly({
        pixelCount,
        dimensions: DIMENSIONS,
        vectors: embedding.view,
        model,
        output: {
          distance: distance.view,
          validity: validity.view,
          nearestLabelIndex: nearestLabelIndex?.view,
          status: ridge && {
            validity: builder.allocate('model-validity', 'uint32', 1).view,
            notPositiveDefinite: builder.allocate('not-positive-definite', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        distance,
        nearestLabelIndex,
        nearInfrared: builder.upload('near-infrared', 'float32', nearInfrared)
      },
      update: current =>
        ridge?.write(
          getGPURasterEmbeddingAnomalyParameterValues({ridgeLambda: current.ridgeLambda})
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe anomaly distance',
    rest: REST,
    resolve(pointer, {inputs, outputs, world, peek}) {
      const index = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, inputs.probePixel);
      inputs.probePixel = index;
      const distance = peek(outputs.distance)?.[index];
      const glyphs = [getPixelBox(inputs, world, index)];
      let label: number | undefined;
      if (outputs.nearestLabelIndex) {
        label = peek(outputs.nearestLabelIndex)?.[index];
        const example = label === undefined ? undefined : inputs.training.pixels[label];
        if (example !== undefined) glyphs.push(getPixelBox(inputs, world, example, 1));
      } else {
        glyphs.push(getPixelBox(inputs, world, inputs.referencePixel, REFERENCE_RADIUS));
      }
      return {
        glyphs,
        spotlight: {at: getPixelCenter(inputs, world, index), radius: 0.13},
        readout:
          distance === undefined || !Number.isFinite(distance)
            ? 'distance unavailable'
            : `distance ${distance.toFixed(2)}${label === undefined || label === 0xffffffff ? '' : ` · label ${label}`}`
      };
    }
  },
  draw: ({inputs: {columns, rows}, outputs, values}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.nearInfrared,
      columns,
      rows,
      ramp: 'grey',
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.distance,
      columns,
      rows,
      range: [0, values.method === 1 ? 1.2 : 7],
      ramp: 'sequential',
      smoothing: true,
      alpha: 0.86
    }
  ]
});
