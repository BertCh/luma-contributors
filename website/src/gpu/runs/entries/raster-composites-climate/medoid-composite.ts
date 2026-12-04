// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPURasterMedoidComposite picks, per cell, the one observation whose six-band spectrum has the
// smallest total distance to the cell's other observations, so the composite is a real acquisition
// and the slice it came from is its provenance. The scenes are a synthetic stand-in (see
// support/hazy-scenes.ts): the real July 2021 reflectance bands, eight times, with seeded thick
// cloud (flagged by QA) and thin haze (not flagged). `sliceCount` is a construction prop. The map
// shows the near-infrared band of the medoid composite. The pointer probes a cell and an inset
// plots its observations across the six bands with the medoid and the plain mean of the valid ones.

import {GPURasterMedoidComposite} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type OperationRunSpec, type RunBuffer} from '../../define-run';
import {formatNumber} from '../../interaction';
import {getThemeColor} from './support/panel';
import {
  MEDOID_SPECTRA_PANEL,
  getClimatePanelLayers,
  getClimatePanelWorldBounds,
  uploadClimatePanelBacking
} from './support/positioned-panel';
import {parameters} from './medoid-composite.parameters';
import {getCellAt, getCellBox, getCellCenter} from '../raster-bands-indices/support/gestures';
import {
  BAND_COUNT,
  SCENE_COUNT,
  composeHazyScenes,
  createHazyScenes,
  getSpectraPoints,
  findShowcaseCell,
  getValidMean,
  type ComposedScenes,
  type HazyScenes
} from './support/hazy-scenes';

const NO_SLICE = 0xffffffff;
const REFLECTANCE_RANGE = [0, 0.55] as const;

type MedoidInputs = {
  world: {width: number; height: number};
  scenes: HazyScenes;
  composed: ComposedScenes | null;
};

type MedoidOutputs = {
  backing: ReturnType<typeof uploadClimatePanelBacking>;
  composite: RunBuffer<'float32'>;
  sliceIndex: RunBuffer<'uint32'>;
  bandX: RunBuffer<'float32'>;
  validY: RunBuffer<'float32'>;
  flaggedY: RunBuffer<'float32'>;
  meanLine: RunBuffer<'float32'>;
  medoidLine: RunBuffer<'float32'>;
};

export const medoidCompositeSpec = {
  parameters,
  rebuildOn: ['sliceCount'],
  caption: 'Eight synthetic scenes from one July image in; one real observation per cell out.',
  createInputs: async ({random, aspect, world}): Promise<MedoidInputs> => ({
    world,
    scenes: await createHazyScenes(random, aspect, 20),
    composed: null
  }),
  build(builder, inputs, values) {
    const {cellCount} = inputs.scenes;
    const sliceCount = Math.round(values.sliceCount);
    const observations = builder.allocate('values', 'float32', cellCount * sliceCount * BAND_COUNT);
    const validity = builder.allocate('validity', 'uint32', cellCount * sliceCount);
    const composite = builder.allocate('composite', 'float32', cellCount * BAND_COUNT);
    const sliceIndex = builder.allocate('slice-index', 'uint32', cellCount);
    const status = builder.allocate('status', 'uint32', cellCount);
    builder.graph.add(
      new GPURasterMedoidComposite({
        cellCount,
        sliceCount,
        bandCount: BAND_COUNT,
        values: observations.view,
        mask: validity.view,
        output: {composite: composite.view, sliceIndex: sliceIndex.view, status: status.view}
      })
    );
    const pointCount = sliceCount * BAND_COUNT;
    const bandNumbers = Float32Array.from({length: pointCount}, (_, index) => index % BAND_COUNT);
    return {
      outputs: {
        backing: uploadClimatePanelBacking(builder, inputs.world, [MEDOID_SPECTRA_PANEL]),
        composite,
        sliceIndex,
        bandX: builder.upload('band-x', 'float32', bandNumbers),
        validY: builder.allocate('valid-y', 'float32', pointCount),
        flaggedY: builder.allocate('flagged-y', 'float32', pointCount),
        meanLine: builder.allocate('mean-line', 'float32', BAND_COUNT),
        medoidLine: builder.allocate('medoid-line', 'float32', BAND_COUNT)
      },
      update: current => {
        const composed = composeHazyScenes(inputs.scenes, sliceCount, current.haze);
        inputs.composed = composed;
        observations.write(composed.values);
        validity.write(composed.validity);
      }
    };
  },
  // The composite's near-infrared band, for the map.
  async afterRun({inputs, outputs, upload}) {
    const bytes = await outputs.composite.buffer.readAsync();
    const composite = new Float32Array(
      bytes.buffer,
      bytes.byteOffset,
      inputs.scenes.cellCount * BAND_COUNT
    );
    const nearInfrared = Float32Array.from(
      {length: inputs.scenes.cellCount},
      (_, cell) => composite[cell * BAND_COUNT + 3]
    );
    return {nearInfrared: upload('near-infrared', 'float32', nearInfrared)};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a cell',
    rest: ({inputs, world, toUnit}) => {
      const {column, row} = findShowcaseCell(inputs.scenes, SCENE_COUNT);
      return toUnit(getCellCenter(inputs.scenes, world, column, row));
    },
    resolve: (pointer, {inputs, outputs, values, world, peek}) => {
      const {scenes, composed} = inputs;
      const grid = {columns: scenes.columns, rows: scenes.rows};
      const {column, row, index} = getCellAt(grid, world, pointer);
      if (!composed) return {};
      const sliceCount = Math.round(values.sliceCount);
      const spectra = getSpectraPoints(composed, index, sliceCount);
      outputs.validY.write(spectra.accepted);
      outputs.flaggedY.write(spectra.all);
      outputs.meanLine.write(getValidMean(composed, index, sliceCount));
      const medoid = peek(outputs.composite);
      const chosen = peek(outputs.sliceIndex);
      if (medoid) {
        outputs.medoidLine.write(
          medoid.slice(index * BAND_COUNT, (index + 1) * BAND_COUNT) as Float32Array
        );
      }
      let validCount = 0;
      for (let slice = 0; slice < sliceCount; slice++)
        validCount += composed.validity[index * sliceCount + slice];
      const scene = chosen ? chosen[index] : NO_SLICE;
      const [left, bottom, right, top] = getClimatePanelWorldBounds(MEDOID_SPECTRA_PANEL, world);
      return {
        spotlight: null,
        glyphs: [
          getCellBox(grid, world, column, row),
          {
            shape: 'box',
            minimum: [left, bottom],
            maximum: [right, top]
          }
        ],
        readout:
          scene === NO_SLICE
            ? `no valid observation (${formatNumber(validCount, 0)} of ${sliceCount})`
            : `medoid: scene ${scene} | ${formatNumber(validCount, 0)} of ${sliceCount} valid`
      };
    }
  },
  draw: ({inputs, outputs, extra, theme}) => [
    {
      layer: 'raster',
      values: extra.nearInfrared,
      columns: inputs.scenes.columns,
      rows: inputs.scenes.rows,
      ramp: 'sequential',
      range: [0, 0.3]
    },
    ...getClimatePanelLayers(outputs.backing, theme),
    {
      layer: 'chart',
      kind: 'scatter',
      values: outputs.flaggedY,
      xValues: outputs.bandX,
      xRange: [-0.5, BAND_COUNT - 0.5],
      range: REFLECTANCE_RANGE,
      panel: MEDOID_SPECTRA_PANEL,
      radius: 3.5,
      color: [1, 0.72, 0.2, 0.95]
    },
    {
      layer: 'chart',
      kind: 'scatter',
      values: outputs.validY,
      xValues: outputs.bandX,
      xRange: [-0.5, BAND_COUNT - 0.5],
      range: REFLECTANCE_RANGE,
      panel: MEDOID_SPECTRA_PANEL,
      radius: 3.5,
      color: getThemeColor(theme.ink, 0.8)
    },
    {
      layer: 'chart',
      kind: 'line',
      values: outputs.meanLine,
      range: REFLECTANCE_RANGE,
      panel: MEDOID_SPECTRA_PANEL,
      color: getThemeColor(theme.muted, 1)
    },
    {
      layer: 'chart',
      kind: 'line',
      values: outputs.medoidLine,
      range: REFLECTANCE_RANGE,
      panel: MEDOID_SPECTRA_PANEL,
      color: getThemeColor(theme.categories[0], 1)
    }
  ]
} satisfies OperationRunSpec<MedoidInputs, MedoidOutputs, {nearInfrared: RunBuffer<'float32'>}>;

export default defineOperationRun(medoidCompositeSpec);
