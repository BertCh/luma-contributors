// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatShapeStatistics on a north-up map. Flat ground discs, cliff needles and rounded
// crowns stand out in different channels of the shape triplet. An ink rim marks every
// splat the operation flags as near-transparent.

import {
  getGPUSplatShapeStatisticsParameterValues,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEAR_TRANSPARENT,
  GPUSplatShapeStatistics
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {createLegend} from '../../text';
import {addSplatDisplayKernel, addSplatMapPoints} from './_lib/display';
import {allocateSplatStatus, uploadSplatScene} from './_lib/graph';
import {createSplatSceneData, getWorldOfMap} from './_lib/scene';
import {OPACITY_THRESHOLDS, parameters} from './splat-shape-statistics.parameters';

const PRODUCTS = ['linearity', 'planarity', 'sphericity'] as const;
const EXCLUDED_BITS =
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_INVALID | GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED;
const SCORE_RANGE = [0, 1] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Shape scores for ground discs, cliff needles and crowns in a synthetic mountain survey. ' +
    'An ink rim marks splats below nearTransparentThreshold.',
  createInputs({aspect}) {
    const data = createSplatSceneData(aspect);
    const centres = new Float32Array(2 * data.count);
    for (let row = 0; row < data.count; row++) {
      centres.set(
        getWorldOfMap(data, data.positions[3 * row], data.positions[3 * row + 1]),
        2 * row
      );
    }
    return {data, centres, pointIndex: createPointIndex(centres), previousRow: -1};
  },
  build(builder, {data}) {
    const {scene, positions} = uploadSplatScene(builder, data);
    const settings = builder.upload(
      'shape-settings',
      'float32',
      getGPUSplatShapeStatisticsParameterValues()
    );
    const shapes = builder.allocate('shapes', 'float32x3', data.count);
    const rowStatus = builder.allocate('row-status', 'uint32', data.count);
    const status = allocateSplatStatus(builder, 'shape', ['invalidCount']);
    builder.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        parameters: settings.view,
        output: {shapes: shapes.view, rowStatus: rowStatus.view, status: status.views}
      })
    );
    const map = addSplatMapPoints(builder, 'shape-map', data, positions);
    const component = builder.upload('shape-component', 'uint32', Uint32Array.of(1));
    const centres = builder.allocate('valid-centres', 'float32x2', data.count);
    const flagged = builder.allocate('transparent-centres', 'float32x2', data.count);
    const scores = builder.allocate('shape-scores', 'float32', data.count);
    const probeCentre = builder.allocate('probe-centre', 'float32x2', 1);
    const probeScore = builder.allocate('probe-score', 'float32', 1);
    addSplatDisplayKernel(builder, {
      id: 'display-shapes',
      count: data.count,
      bindings: {
        mapCentres: {buffer: map.positions, type: 'f32', access: 'read'},
        shapes: {buffer: shapes, type: 'f32', access: 'read'},
        rowStatus: {buffer: rowStatus, type: 'u32', access: 'read'},
        component: {buffer: component, type: 'u32', access: 'read'},
        centres: {buffer: centres, type: 'f32', access: 'read_write'},
        flagged: {buffer: flagged, type: 'f32', access: 'read_write'},
        scores: {buffer: scores, type: 'f32', access: 'read_write'}
      },
      body: `let flags = rowStatus[rowStatusOffset + index];
let usable = (flags & ${EXCLUDED_BITS}u) == 0u;
let transparent = (flags & ${GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEAR_TRANSPARENT}u) != 0u;
let coordinate = 2u * index;
for (var axis = 0u; axis < 2u; axis++) {
  let value = mapCentres[mapCentresOffset + coordinate + axis];
  centres[centresOffset + coordinate + axis] = select(-10.0, value, usable);
  flagged[flaggedOffset + coordinate + axis] = select(-10.0, value, usable && transparent);
}
scores[scoresOffset + index] = shapes[shapesOffset + 3u * index + component[componentOffset]];`
    });
    return {
      outputs: {
        centres,
        flagged,
        scores,
        shapes,
        rowStatus,
        probeCentre,
        probeScore,
        invalidCount: status.buffers.invalidCount
      },
      update: current => {
        settings.write(
          getGPUSplatShapeStatisticsParameterValues({
            nearTransparentThreshold: OPACITY_THRESHOLDS[current.nearTransparentThreshold]
          })
        );
        component.write(Uint32Array.of(current.output));
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a splat',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, values, peek}) {
      const atRest = pointer.unitX === 0.5 && pointer.unitY === 0.5;
      const rowStatus = peek(outputs.rowStatus);
      const isUsable = (row: number) => row >= 0 && ((rowStatus?.[row] ?? 0) & EXCLUDED_BITS) === 0;
      const candidate = chooseSticky(
        inputs.pointIndex,
        pointer.x,
        pointer.y,
        !atRest && isUsable(inputs.previousRow) ? inputs.previousRow : -1
      );
      const row = isUsable(candidate)
        ? candidate
        : (inputs.pointIndex.within(pointer.x, pointer.y, 0.03).find(isUsable) ?? -1);
      inputs.previousRow = row;
      const invalidCount = peek(outputs.invalidCount)?.[0];
      const invalid = invalidCount ? `invalidCount ${invalidCount} · ` : '';
      if (row < 0) return {readout: `${invalid}No usable splat here`};
      const shapeValues = peek(outputs.shapes);
      const at = [inputs.centres[2 * row], inputs.centres[2 * row + 1]] as const;
      const score = shapeValues?.[3 * row + values.output];
      if (score !== undefined) {
        // Redraw the exact probed result over later splats that might cover its original dot.
        outputs.probeCentre.write(Float32Array.from(at));
        outputs.probeScore.write(Float32Array.of(score));
      }
      const order = [values.output, (values.output + 1) % 3, (values.output + 2) % 3];
      const scores = order
        .map(index => `${PRODUCTS[index]} ${shapeValues?.[3 * row + index].toFixed(2) ?? '…'}`)
        .join(' · ');
      const flagged =
        (rowStatus?.[row] ?? 0) & GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEAR_TRANSPARENT
          ? 'near-transparent · '
          : '';
      return {
        focus: score === undefined ? undefined : row,
        glyphs: [{shape: 'crosshair', at}],
        spotlight: {at, radius: 0.12},
        readout: `${invalid}${flagged}${scores}`
      };
    }
  },
  draw: ({outputs, theme, values, interaction}) => [
    {layer: 'dots', positions: outputs.flagged, radius: 4, color: [...theme.ink, 0.85]},
    {
      layer: 'dots',
      positions: outputs.centres,
      values: outputs.scores,
      radius: 2.4,
      ramp: 'diverging',
      range: SCORE_RANGE
    },
    {
      layer: 'dots',
      positions: outputs.probeCentre,
      values: outputs.probeScore,
      count: interaction.focus === undefined ? 0 : 1,
      radius: 3.4,
      ramp: 'diverging',
      range: SCORE_RANGE
    },
    {
      layer: 'text',
      ...createLegend({
        title: PRODUCTS[values.output],
        entries: [
          {label: '0', swatch: theme.diverging[0]},
          {label: '0.5', swatch: theme.diverging[2]},
          {label: '1', swatch: theme.diverging[5]}
        ]
      })
    }
  ]
});
