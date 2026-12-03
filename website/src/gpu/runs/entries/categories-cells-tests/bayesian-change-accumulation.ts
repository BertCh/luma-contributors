// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUBayesianChangeAccumulation} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {readFloats} from './_lib/readback';
import {parameters} from './bayesian-change-accumulation.parameters';

// Adapt the headless replay fixture's likelihoods, including the recovered observation.
const LIKELIHOODS_BY_EPOCH = [
  [0.65, 0.36, 0.44],
  [0.25, 1, 0.5],
  [0.43, 0.25, 1],
  [0.5, 0.25, 0.125],
  [1, 1, 1]
] as const;
const EPOCH_COUNT = LIKELIHOODS_BY_EPOCH.length;
const OBJECT_COUNT = 8;
const ROW_COUNT = OBJECT_COUNT * EPOCH_COUNT;

export default defineOperationRun({
  parameters,
  caption:
    'Synthetic objects down, epochs across. Color shows change probability. The priors slider sets its starting value.',
  createInputs({world}) {
    const likelihoods = new Float32Array(ROW_COUNT * 3);
    const occluded = new Uint32Array(ROW_COUNT).fill(1);
    const centers = new Float32Array(ROW_COUNT * 2);
    for (let object = 0; object < OBJECT_COUNT; object++) {
      const firstRow = object * EPOCH_COUNT;
      for (const [
        epoch,
        [unchanged, disappearance, modification]
      ] of LIKELIHOODS_BY_EPOCH.entries()) {
        const row = firstRow + epoch;
        likelihoods.set(
          object % 2
            ? [unchanged, modification, disappearance]
            : [unchanged, disappearance, modification],
          row * 3
        );
        centers.set(
          getRasterCellCenter(EPOCH_COUNT, OBJECT_COUNT, [0, 0, world.width, 1], epoch, object),
          row * 2
        );
      }
      occluded[firstRow + 1 + (object % 3)] = 0;
    }
    return {
      likelihoods,
      occluded,
      observed: new Uint32Array(ROW_COUNT).fill(1),
      cellIndex: createPointIndex(centers),
      hoveredRow: -1
    };
  },
  build(builder, inputs) {
    const priors = builder.allocate('priors', 'float32x3', OBJECT_COUNT);
    const mask = builder.allocate('mask', 'uint32', ROW_COUNT);
    const posterior = builder.allocate('posterior', 'float32x4', ROW_COUNT);
    const priorRows = new Float32Array(OBJECT_COUNT * 3);
    builder.graph.add(
      new GPUBayesianChangeAccumulation({
        epochCount: EPOCH_COUNT,
        priors: priors.view,
        likelihoods: builder.upload('likelihoods', 'float32x3', inputs.likelihoods).view,
        mask: mask.view,
        output: {
          posterior: posterior.view,
          validity: builder.allocate('validity', 'uint32', ROW_COUNT).view,
          status: {
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {posterior},
      update(values) {
        const change = values.priors;
        for (let object = 0; object < OBJECT_COUNT; object++) {
          const disappearanceShare = object < OBJECT_COUNT / 2 ? 0.7 : 0.3;
          const disappearance = change * disappearanceShare;
          priorRows.set([1 - change, disappearance, change - disappearance], object * 3);
        }
        priors.write(priorRows);
        mask.write(values.mask ? inputs.occluded : inputs.observed);
      }
    };
  },
  async afterRun({outputs, upload}) {
    const posterior = await readFloats(outputs.posterior);
    const change = Float32Array.from({length: ROW_COUNT}, (_, row) => posterior[row * 4 + 3]);
    return upload('change-probability', 'float32', change);
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect an epoch',
    rest: [0.7, 0.3125],
    resolve(pointer, {inputs, outputs, values, world, peek}) {
      const row = chooseSticky(inputs.cellIndex, pointer.x, pointer.y, inputs.hoveredRow);
      inputs.hoveredRow = row;
      const object = Math.floor(row / EPOCH_COUNT);
      const epoch = row % EPOCH_COUNT;
      const posterior = peek(outputs.posterior);
      const formatPercent = (probability: number) => `${Math.round(probability * 100)}%`;
      const missing = values.mask === 1 && inputs.occluded[row] === 0;
      return {
        spotlight: null,
        glyphs: [
          {
            shape: 'box',
            minimum: [(epoch * world.width) / EPOCH_COUNT, 1 - (object + 1) / OBJECT_COUNT],
            maximum: [((epoch + 1) * world.width) / EPOCH_COUNT, 1 - object / OBJECT_COUNT],
            dashed: missing
          }
        ],
        readout:
          (posterior ? `Change ${formatPercent(posterior[row * 4 + 3])} · ` : '') +
          `object ${object + 1}, epoch ${epoch + 1}${missing ? ' · occluded' : ''}` +
          (posterior
            ? ` · ${formatPercent(posterior[row * 4 + 1])} disappearance · ${formatPercent(posterior[row * 4 + 2])} modification`
            : '')
      };
    }
  },
  draw: ({extra}) => [
    {layer: 'raster', values: extra, columns: EPOCH_COUNT, rows: OBJECT_COUNT, range: [0, 1]}
  ]
});
