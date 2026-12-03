// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPURasterTexture computes seven gray-level co-occurrence features (contrast, dissimilarity,
// homogeneity, ASM, energy, correlation, entropy) in a window around every cell. The scene is
// smooth on the left and rough on the right. The seven features of a cell are stored side by side,
// so GPURasterSampling reads the wide feature raster at the right column to pull out the feature
// the slider selects as a plain per-cell raster. Levels, radius and offset are construction props;
// roughness rewrites the scene: the added noise grows from nothing at the left edge to full at the
// right. The pointer is a curtain and the window: left of it the input scene in grey, right of it
// the chosen feature of every cell; the (2 * radius + 1) cells square under the pointer is outlined
// and that cell's features are read out.

import {
  getGPURasterSamplingParameterValues,
  GPURasterSampling,
  GPURasterTexture,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {getDisplayRasterRows} from '../../inputs';
import {sampleFocusedNearInfrared} from '../../../data/reflectance';
import {formatNumber} from '../../interaction';
import type {RunLabel} from '../../text';
import {parameters} from './glcm-texture.parameters';
import {getCellAt, getCellBox, getCurtainX, getSwipeResult} from './support/gestures';

const FEATURE_COUNT = 7;
const FEATURES = [
  'contrast',
  'dissimilarity',
  'homogeneity',
  'ASM',
  'energy',
  'correlation',
  'entropy'
];
const OFFSETS = [
  [1, 0],
  [0, 1],
  [1, 1],
  [-1, 1]
] as const;

export default defineOperationRun({
  parameters,
  rebuildOn: ['levels', 'radius', 'direction'],
  caption: 'Feather River near-infrared reflectance in; seven texture features per cell out.',
  createInputs: async context => {
    // Per-pixel histograms and seven feature planes keep this grid at poster density.
    const rows = getDisplayRasterRows(context, 65536, 180);
    const columns = Math.max(16, Math.round(rows * context.aspect));
    const nir = await sampleFocusedNearInfrared(columns, rows);
    return {columns, rows, nir, noise: Float32Array.from(nir, () => context.random())};
  },
  build(builder, inputs, values) {
    const {columns, rows} = inputs;
    const cellCount = columns * rows;
    const scene = builder.allocate('scene', 'float32', cellCount);
    const features = builder.allocate('features', 'float32', cellCount * FEATURE_COUNT);
    const pairCount = builder.allocate('pair-count', 'uint32', cellCount);
    builder.graph.add(
      new GPURasterTexture({
        grid: makeGPURasterMetadata({width: columns, height: rows}),
        values: scene.view,
        levels: values.levels,
        range: [0, 1],
        radius: values.radius,
        offset: OFFSETS[Math.round(values.direction)],
        symmetric: true,
        features: features.view,
        pairCount: pairCount.view
      })
    );
    // The feature raster is columns * 7 wide; feature m of cell (column, row) is pixel
    // (column * 7 + m, row), so one sampling pass per feature gathers it into a per-cell raster.
    const wideGrid = makeGPURasterMetadata({
      width: columns * FEATURE_COUNT,
      height: rows,
      origin: [0, rows]
    });
    const samplingParameters = builder.upload(
      'sampling-parameters',
      'float32',
      getGPURasterSamplingParameterValues({method: 'nearest'}, wideGrid)
    );
    const gathered = FEATURES.map((name, feature) => {
      const positions = new Float32Array(cellCount * 2);
      for (let cell = 0; cell < cellCount; cell++) {
        positions[cell * 2] = (cell % columns) * FEATURE_COUNT + feature + 0.5;
        positions[cell * 2 + 1] = rows - Math.floor(cell / columns) - 0.5;
      }
      const output = builder.allocate(name, 'float32', cellCount);
      builder.graph.add(
        new GPURasterSampling({
          id: `gather-${name}`,
          grid: wideGrid,
          values: features.view,
          positions: builder.upload(`positions-${name}`, 'float32x2', positions).view,
          parameters: samplingParameters.view,
          output: {values: output.view}
        })
      );
      return output;
    });
    return {
      outputs: {scene, features, gathered},
      update: current =>
        scene.write(
          Float32Array.from(inputs.noise, (noise, index) => {
            const rough = (index % columns) / (columns - 1);
            return Math.max(
              0,
              Math.min(1, 2 * inputs.nir[index] + current.roughness * rough * (noise - 0.5))
            );
          })
        )
    };
  },
  // The shown feature's 2nd to 98th percentile fits the ramp, so a few extreme cells cannot flatten
  // the rest. Sequential features start below the minimum: the smooth side stays visible.
  async afterRun({inputs: {columns, rows}, outputs, values}) {
    const feature = Math.round(values.feature);
    const bytes = await outputs.gathered[feature].buffer.readAsync();
    const sorted = Float32Array.from(
      new Float32Array(bytes.buffer, bytes.byteOffset, columns * rows)
    )
      .filter(Number.isFinite)
      .sort();
    const low = sorted[Math.floor(sorted.length * 0.02)] ?? 0;
    const high = sorted[Math.floor(sorted.length * 0.98)] ?? 1;
    const span = Math.max(high - low, 1e-6);
    return {range: [low - span * 0.4, high] as const};
  },
  interaction: {
    kind: 'swipe',
    hint: 'swipe input and texture',
    rest: [0.4, 0.5],
    resolve: (pointer, {inputs, outputs, values, world, peek}) => {
      const {columns, rows} = inputs;
      const grid = {columns, rows};
      const {column, row, index} = getCellAt(grid, world, pointer);
      const features = peek(outputs.features);
      const at = (feature: number) =>
        features ? formatNumber(features[index * FEATURE_COUNT + feature]) : '-';
      return getSwipeResult(
        pointer,
        `contrast ${at(0)} | homogeneity ${at(2)} | entropy ${at(6)}`,
        [getCellBox(grid, world, column, row, values.radius)]
      );
    }
  },
  draw: ({inputs: {columns, rows}, outputs, values, extra, world, interaction}) => {
    const curtain = getCurtainX(interaction, world);
    const feature = Math.round(values.feature);
    const labels: RunLabel[] = [
      {
        text: 'input: near-infrared + noise',
        at: [curtain - 0.01, 0.97],
        anchor: 'top-right',
        role: 'title'
      },
      {
        text: `${FEATURES[feature]} in a window of ${2 * values.radius + 1} x ${2 * values.radius + 1} cells`,
        at: [curtain + 0.01, 0.97],
        anchor: 'top-left',
        role: 'title'
      },
      {
        text: 'added noise grows from left to right',
        at: [0.02, 0.02],
        anchor: 'bottom-left',
        role: 'label'
      }
    ];
    return [
      {
        layer: 'raster',
        values: outputs.scene,
        columns,
        rows,
        ramp: 'grey',
        range: [0, 1],
        clip: {side: 'left', x: curtain}
      },
      {
        layer: 'raster',
        values: outputs.gathered[feature],
        columns,
        rows,
        ramp: feature === 5 ? 'diverging' : 'sequential',
        range: feature === 5 ? 'auto' : (extra?.range ?? 'auto'),
        smoothing: false,
        clip: {side: 'right', x: curtain}
      },
      {layer: 'text', labels}
    ];
  }
});
