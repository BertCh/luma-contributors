// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUEmbeddingFewShotClassifierParameterValues,
  getGPUEmbeddingFewShotClassifierStateWordCount,
  GPUEmbeddingFewShotClassifier,
  GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import type {FewShotMapCorrectionLens} from '@luma-contributors/lenses/gpu-raster/computation-pack/index';
import type {Buffer, Device} from '@luma.gl/core';
import {acquireGpuSlot} from '../../../device';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters} from './raster-embedding-few-shot-classifier.parameters';

const COLUMNS = 48;
const ROWS = 32;
const PIXEL_COUNT = COLUMNS * ROWS;
const DIMENSIONS = 2;
const CLASS_COUNT = 3;
const LABEL_CLASSES = Uint32Array.of(0, 0, 1, 1, 2, 2);
const LABEL_CAPACITY = LABEL_CLASSES.length;
const SUGGESTION_CAPACITY = 12;
const REST = [0.24, 0.32] as const;
const SEEDS = [REST, [0.1, 0.57], [0.47, 0.24], [0.54, 0.69], [0.77, 0.28], [0.89, 0.7]];
const RASTER_SHAPE = {columns: COLUMNS, rows: ROWS};

export default defineOperationRun({
  parameters,
  rebuildOn: ['method'],
  caption: 'Synthetic embeddings. Move one label. Small dots mark low-margin pixels to label next.',
  createInputs({world}) {
    const bounds = [0, 0, world.width, 1] as const;
    const centers = new Float32Array(2 * PIXEL_COUNT);
    const vectors = new Float32Array(DIMENSIONS * PIXEL_COUNT);
    const backdrop = new Float32Array(PIXEL_COUNT);
    // Use two components as in the GPU fixture, with a varying direction across the raster.
    for (let pixel = 0; pixel < PIXEL_COUNT; pixel++) {
      const column = pixel % COLUMNS;
      const row = Math.floor(pixel / COLUMNS);
      centers.set(getRasterCellCenter(COLUMNS, ROWS, bounds, column, row), 2 * pixel);
      const horizontal = (column + 0.5) / COLUMNS;
      const vertical = (row + 0.5) / ROWS;
      const angle = 4.8 * horizontal + 0.75 * Math.sin(8 * vertical + 6 * horizontal);
      vectors.set([Math.cos(angle), Math.sin(angle)], DIMENSIONS * pixel);
      backdrop[pixel] = Math.cos(angle);
    }
    const pointIndex = createPointIndex(centers);
    const seedPixels = SEEDS.map(([x, y]) => pointIndex.nearest(world.width * x, 1 - y));
    return {
      width: world.width,
      centers,
      vectors,
      backdrop,
      pointIndex,
      seedPixels,
      movedPixel: seedPixels[0]
    };
  },
  build(builder, inputs, {method}) {
    const floats = (name: string, length: number) => builder.allocate(name, 'float32', length).view;
    const integers = (name: string, length = 1) => builder.allocate(name, 'uint32', length).view;
    const positions = builder.allocate('positions', 'float32', 2 * LABEL_CAPACITY);
    const samplePositions = builder.allocate('sample-positions', 'float32x2', LABEL_CAPACITY);
    const sampleClasses = builder.upload('sample-classes', 'uint32', LABEL_CLASSES);
    const editPairs = Uint32Array.from(
      Array.from(LABEL_CLASSES, (label, slot) => [slot, label]).flat()
    );
    const controls = builder.allocate(
      'controls',
      'uint32',
      GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH
    );
    const labels = builder.allocate('labels', 'uint32', PIXEL_COUNT);
    const margin = builder.allocate('margin', 'float32', PIXEL_COUNT);
    const suggestions = builder.allocate('suggestions', 'uint32', SUGGESTION_CAPACITY);
    builder.graph.add(
      new GPUEmbeddingFewShotClassifier({
        grid: {
          width: COLUMNS,
          height: ROWS,
          affine: [inputs.width / COLUMNS, 0, 0, 0, -1 / ROWS, 1],
          pixelInterpretation: 'area'
        },
        dimensions: DIMENSIONS,
        classCount: CLASS_COUNT,
        labelCapacity: LABEL_CAPACITY,
        editCapacity: LABEL_CAPACITY,
        ...(method === 1 ? {method: 'knn', neighborCount: 3} : {method: 'prototype'}),
        vectors: builder.upload('vectors', 'float32', inputs.vectors).view,
        positions: positions.view,
        edits: builder.upload('edits', 'uint32', editPairs).view,
        parameters: controls.view,
        state: {
          words: integers(
            'state',
            getGPUEmbeddingFewShotClassifierStateWordCount(
              PIXEL_COUNT,
              DIMENSIONS,
              CLASS_COUNT,
              LABEL_CAPACITY
            )
          ),
          memoryVectors: floats('memory-vectors', LABEL_CAPACITY * DIMENSIONS),
          memoryClasses: integers('memory-classes', LABEL_CAPACITY)
        },
        output: {
          labels: labels.view,
          probabilities: floats('probabilities', PIXEL_COUNT * CLASS_COUNT),
          margin: margin.view,
          validity: integers('validity', PIXEL_COUNT),
          prototypes: floats('prototypes', CLASS_COUNT * DIMENSIONS),
          classCounts: integers('class-counts', CLASS_COUNT),
          suggestions: {
            ids: suggestions.view,
            status: {
              count: integers('suggestion-count'),
              requiredCount: integers('required-count'),
              overflow: integers('suggestion-overflow')
            }
          },
          status: {
            invalidCount: integers('invalid-count'),
            candidateOverflow: integers('edit-overflow'),
            complete: integers('complete')
          }
        }
      })
    );

    let previousPixel = -1;
    return {
      outputs: {
        backdrop: builder.upload('backdrop', 'float32', inputs.backdrop),
        labels,
        margin,
        suggestions,
        samplePositions,
        sampleClasses
      },
      update({temperature}) {
        const reset = previousPixel < 0;
        const moved = previousPixel !== inputs.movedPixel;
        if (reset) {
          const initialPositions = Float32Array.from(
            [inputs.movedPixel, ...inputs.seedPixels.slice(1)].flatMap(pixel => [
              inputs.centers[2 * pixel],
              inputs.centers[2 * pixel + 1]
            ])
          );
          positions.write(initialPositions);
          samplePositions.write(initialPositions);
        } else if (moved) {
          const center = inputs.centers.subarray(2 * inputs.movedPixel, 2 * inputs.movedPixel + 2);
          positions.write(center);
          samplePositions.write(center);
        }
        controls.write(
          getGPUEmbeddingFewShotClassifierParameterValues({
            temperature,
            reset,
            editCount: reset ? LABEL_CAPACITY : Number(moved)
          })
        );
        previousPixel = inputs.movedPixel;
      }
    };
  },
  async afterRun({inputs, outputs, upload}) {
    const bytes = await outputs.suggestions.buffer.readAsync();
    const suggestions = new Uint32Array(bytes.buffer, bytes.byteOffset, SUGGESTION_CAPACITY);
    const positions = new Float32Array(2 * SUGGESTION_CAPACITY);
    let count = 0;
    for (const pixel of suggestions) {
      if (pixel >= PIXEL_COUNT) break;
      positions.set(inputs.centers.subarray(2 * pixel, 2 * pixel + 2), 2 * count++);
    }
    return {positions: upload('suggestion-positions', 'float32x2', positions), count};
  },
  interaction: {
    kind: 'drag',
    hint: 'move one label',
    rest: REST,
    resolve(pointer, {inputs}) {
      const pixel = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.movedPixel);
      const rerun = pixel !== inputs.movedPixel;
      inputs.movedPixel = pixel;
      const at: [number, number] = [inputs.centers[2 * pixel], inputs.centers[2 * pixel + 1]];
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at}],
        readout: `Class 0 label · cell ${(pixel % COLUMNS) + 1}, ${Math.floor(pixel / COLUMNS) + 1}`
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {layer: 'raster', ...RASTER_SHAPE, values: outputs.backdrop, range: [-1, 1], context: true},
    {layer: 'raster', ...RASTER_SHAPE, values: outputs.labels},
    {
      layer: 'raster',
      ...RASTER_SHAPE,
      values: outputs.margin,
      ramp: 'grey',
      range: [0, 1],
      alpha: 0.48
    },
    ...(extra?.count
      ? [
          {
            layer: 'dots' as const,
            positions: extra.positions,
            count: extra.count,
            radius: 2.5,
            color: [...theme.ink, 1] as const
          }
        ]
      : []),
    {
      layer: 'dots',
      positions: outputs.samplePositions,
      values: outputs.sampleClasses,
      radius: 6,
      context: true
    }
  ]
});

/** Opens a separate correction session on the small synthetic raster from the browser fixture. */
export async function mountFewShotCorrectionDemo(
  target: HTMLElement,
  signal: AbortSignal
): Promise<() => Promise<void>> {
  signal.throwIfAborted();
  const releaseSlot = await acquireGpuSlot();
  const buffers: Buffer[] = [];
  let device: Device | undefined;
  let lens: FewShotMapCorrectionLens | undefined;
  let unmount: (() => void) | undefined;
  const dispose = async () => {
    try {
      unmount?.();
      await lens?.destroy();
    } finally {
      try {
        for (const buffer of buffers) buffer.destroy();
        device?.destroy();
      } finally {
        releaseSlot();
      }
    }
  };

  try {
    signal.throwIfAborted();
    const [
      {Buffer, luma},
      {webgpuAdapter},
      {FewShotMapCorrectionLens, mountFewShotMapCorrectionLens}
    ] = await Promise.all([
      import('@luma.gl/core'),
      import('@luma.gl/core/webgpu'),
      import('@luma-contributors/lenses/gpu-raster/computation-pack/index')
    ]);
    signal.throwIfAborted();
    const correctionDevice = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
    device = correctionDevice;
    signal.throwIfAborted();

    const width = 3;
    const height = 2;
    const pixelCount = width * height;
    const classCount = 3;
    const dimensions = 2;
    const labelCapacity = 4;
    const editCapacity = 6;
    lens = new FewShotMapCorrectionLens(correctionDevice, {
      classes: ['Forest', 'Water', 'Built'],
      temperature: 1,
      bind(importBuffer) {
        const allocate = <Format extends 'float32' | 'uint32'>(
          name: string,
          format: Format,
          length: number,
          data?: Float32Array | Uint32Array
        ) => {
          const buffer = correctionDevice.createBuffer({
            id: name,
            byteLength: length * 4,
            usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
          });
          buffers.push(buffer);
          if (data) buffer.write(data);
          return importBuffer(name, buffer, format, length);
        };
        const floats = (name: string, length: number) => allocate(name, 'float32', length);
        const words = (name: string, length = 1) => allocate(name, 'uint32', length);
        return {
          grid: {width, height, affine: [0, 2, 10, -3, 1, 20], pixelInterpretation: 'area'},
          dimensions,
          classCount,
          labelCapacity,
          editCapacity,
          vectors: allocate(
            'vectors',
            'float32',
            pixelCount * dimensions,
            Float32Array.of(1, 0, 0, 1, 1, 1, 1, 1, -1, 0, 1, 0)
          ),
          mask: allocate('mask', 'uint32', pixelCount, Uint32Array.of(1, 1, 1, 1, 1, 0)),
          positions: floats('positions', editCapacity * 2),
          edits: words('edits', editCapacity * 2),
          parameters: words('parameters', GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH),
          state: {
            words: words(
              'state',
              getGPUEmbeddingFewShotClassifierStateWordCount(
                pixelCount,
                dimensions,
                classCount,
                labelCapacity
              )
            ),
            memoryVectors: floats('memory-vectors', labelCapacity * dimensions),
            memoryClasses: words('memory-classes', labelCapacity)
          },
          output: {
            labels: words('labels', pixelCount),
            probabilities: floats('probabilities', pixelCount * classCount),
            margin: floats('margin', pixelCount),
            validity: words('validity', pixelCount),
            prototypes: floats('prototypes', classCount * dimensions),
            classCounts: words('class-counts', classCount),
            suggestions: {
              ids: words('suggestions', pixelCount),
              status: {
                count: words('suggestion-count'),
                requiredCount: words('required-count'),
                overflow: words('suggestion-overflow')
              }
            },
            status: {
              invalidCount: words('invalid-count'),
              candidateOverflow: words('edit-overflow'),
              complete: words('complete')
            }
          }
        };
      }
    });
    await lens.applyEdits(0, [
      {kind: 'set-pixel', slot: 0, classIndex: 0, pixelId: 0},
      {kind: 'set-pixel', slot: 1, classIndex: 1, pixelId: 1}
    ]);
    signal.throwIfAborted();
    unmount = mountFewShotMapCorrectionLens(target, lens);
    return dispose;
  } catch (error) {
    await dispose();
    throw error;
  }
}
