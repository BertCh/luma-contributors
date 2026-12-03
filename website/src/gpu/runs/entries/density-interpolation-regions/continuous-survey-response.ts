// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContinuousSurveyResponse} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {parameters} from './continuous-survey-response.parameters';
import {addPositionGather} from './support/gather';

const REST: [number, number] = [0.5, 0.5];
const WINDOW_HALF_WIDTH = 0.23;
const WINDOW_HALF_HEIGHT = 0.24;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic survey waves. A site inside the box does not respond.',
  createInputs: ({world}) => ({
    width: world.width,
    window: {x: REST[0] * world.width, y: 1 - REST[1]}
  }),
  build(builder, {width, window}, {waves, capacity}) {
    // As in the finite-phase fixture, each wave has its own lattice phase, packed provenance
    // and a complete wave-status row. Here the lattice covers two bands of an area frame.
    const rowCount = waves * capacity;
    const columnCount = capacity / 4;
    const positions = new Float32Array(rowCount * 2);
    const provenance = new Uint32Array(rowCount * 4);
    const strata = new Uint32Array(rowCount);
    const waveStatus = new Uint32Array(waves * 4);
    for (let wave = 0; wave < waves; wave++) {
      const phase = wave === 0 ? 0.25 : 0.75;
      waveStatus.set([capacity, capacity, capacity, 0], wave * 4);
      for (let slot = 0; slot < capacity; slot++) {
        const row = wave * capacity + slot;
        const bandRow = Math.floor(slot / columnCount);
        positions[2 * row] = (0.05 + (0.9 * ((slot % columnCount) + phase)) / columnCount) * width;
        positions[2 * row + 1] = 0.08 + (0.84 * (bandRow + phase)) / 4;
        strata[row] = Number(bandRow >= 2);
        provenance.set([0, 10 + wave, slot, wave], row * 4);
      }
    }

    const positionView = builder.upload('positions', 'float32x2', positions);
    const mask = builder.allocate('response-mask', 'uint32', rowCount);
    const sourceRows = builder.allocate('source-rows', 'uint32', capacity);
    const selectedStrata = builder.allocate('selected-strata', 'uint32', capacity);
    const selectedProbabilities = builder.allocate('selected-probabilities', 'float32', capacity);
    const count = builder.allocate('count', 'uint32', 1);
    const unresolvedCount = builder.allocate('unresolved-count', 'uint32', 1);
    const halfWidth = WINDOW_HALF_WIDTH * width;
    const responses = new Uint32Array(rowCount);
    builder.graph.add(
      new GPUContinuousSurveyResponse({
        waves,
        capacity,
        stratumCount: 2,
        provenance: builder.upload('provenance', 'uint32x4', provenance).view,
        waveStatus: builder.upload('wave-status', 'uint32x4', waveStatus).view,
        strata: builder.upload('strata', 'uint32', strata).view,
        mask: mask.view,
        output: {
          sourceRows: sourceRows.view,
          strata: selectedStrata.view,
          inclusionProbabilities: selectedProbabilities.view,
          status: {
            count: count.view,
            requiredCount: builder.allocate('required-count', 'uint32', 1).view,
            overflow: builder.allocate('overflow', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view,
            unresolvedCount: unresolvedCount.view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        positions: positionView,
        selected: addPositionGather(builder, sourceRows, positionView, 'selected-positions'),
        selectedStrata,
        count,
        unresolvedCount
      },
      update: () => {
        for (let row = 0; row < rowCount; row++) {
          responses[row] = Number(
            Math.abs(positions[2 * row] - window.x) > halfWidth ||
              Math.abs(positions[2 * row + 1] - window.y) > WINDOW_HALF_HEIGHT
          );
        }
        mask.write(responses);
      }
    };
  },
  rebuildOn: ['waves', 'capacity'],
  interaction: {
    kind: 'window',
    hint: 'move nonresponse box',
    rest: REST,
    resolve(pointer, {inputs, outputs, world, peek}) {
      const halfWidth = WINDOW_HALF_WIDTH * world.width;
      const {x, y} = pointer;
      const moved = x !== inputs.window.x || y !== inputs.window.y;
      inputs.window.x = x;
      inputs.window.y = y;
      const count = peek(outputs.count)?.[0];
      const unresolvedCount = peek(outputs.unresolvedCount)?.[0];
      return {
        rerun: moved,
        glyphs: [
          {
            shape: 'box',
            minimum: [x - halfWidth, y - WINDOW_HALF_HEIGHT],
            maximum: [x + halfWidth, y + WINDOW_HALF_HEIGHT]
          }
        ],
        readout:
          count === undefined || unresolvedCount === undefined
            ? 'Nonresponse window'
            : `${count} selected · ${unresolvedCount} unfilled`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', positions: outputs.positions, radius: 3, context: true},
    {
      layer: 'dots',
      positions: outputs.selected,
      values: outputs.selectedStrata,
      radius: 5,
      ramp: 'categorical'
    }
  ]
});
