// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addShorelineChangeRecipe,
  getGPUShorelineChangeParameterValues,
  GPU_SHORELINE_CHANGE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {addKernelPass} from './shared/kernel';
import {parameters} from './shoreline-change.parameters';

const STATION_COUNT = 17;
const BASELINE_HEIGHT = 0.5;
const YEARS = [5, 0, 2, 4, 1];

export default defineOperationRun({
  parameters,
  caption:
    'Transects and selected crossings on synthetic dated shorelines. Hover for the fitted rate.',
  createInputs: ({world}) => {
    const stationStart = world.width * 0.14;
    const stationSpacing = (world.width * 0.72) / (STATION_COUNT - 1);
    const stations = new Float32Array(STATION_COUNT * 2);
    for (let row = 0; row < STATION_COUNT; row++) {
      stations.set([stationStart + row * stationSpacing, BASELINE_HEIGHT], row * 2);
    }
    const positions: number[] = [];
    const edges: number[] = [];
    const lineOffsets = [0];
    const featureOffsets = [0];
    // Adapt the translating fixture's unsorted dates, absent feature and extra landward crossing.
    for (const year of YEARS) {
      if (year !== 4) {
        const partCount = year === 2 ? 2 : 1;
        for (let part = 0; part < partCount; part++) {
          for (let vertex = 0; vertex <= 8; vertex++) {
            const fraction = vertex / 8;
            const row = positions.length / 2;
            positions.push(
              world.width * (0.06 + 0.88 * fraction),
              0.25 + 0.105 * year - 0.055 * part + 0.035 * Math.sin(9 * fraction + 0.6 * year)
            );
            if (vertex > 0) edges.push(row - 1, row);
          }
          lineOffsets.push(positions.length / 2);
        }
      }
      featureOffsets.push(lineOffsets.length - 1);
    }
    return {
      stations,
      stationIndex: createPointIndex(stations),
      focus: {row: -1},
      baseline: Float32Array.of(
        world.width * 0.07,
        BASELINE_HEIGHT,
        world.width * 0.93,
        BASELINE_HEIGHT
      ),
      shorelinePositions: Float32Array.from(positions),
      shorelineEdges: Uint32Array.from(edges),
      shorelineOffsets: Uint32Array.from(lineOffsets),
      featureOffsets: Uint32Array.from(featureOffsets)
    };
  },
  build(builder, inputs) {
    const dateCount = YEARS.length;
    const crossingCount = STATION_COUNT * dateCount;
    const baseline = builder.upload('baseline', 'float32x2', inputs.baseline);
    const baselineEdge = builder.upload('baseline-edge', 'uint32x2', Uint32Array.of(0, 1));
    const shorelinePositions = builder.upload('shorelines', 'float32x2', inputs.shorelinePositions);
    const shorelineEdges = builder.upload('shoreline-edges', 'uint32x2', inputs.shorelineEdges);
    const transectEdges = builder.upload(
      'transect-edges',
      'uint32x2',
      Uint32Array.from({length: STATION_COUNT * 2}, (_, index) => index)
    );
    const settings = builder.allocate(
      'cast-settings',
      'float32',
      GPU_SHORELINE_CHANGE_PARAMETER_LENGTH
    );
    const transectPositions = builder.allocate('transects', 'float32x2', STATION_COUNT * 2);
    const distances = builder.allocate('distances', 'float32', crossingCount);
    const validity = builder.allocate('crossing-validity', 'uint32', crossingCount);
    const regressionRate = builder.allocate('regression-rate', 'float32x4', STATION_COUNT);
    const validCount = builder.allocate('valid-count', 'uint32', STATION_COUNT);
    const complete = builder.allocate('complete', 'uint32', 1);
    addShorelineChangeRecipe(builder.graph, {
      baseline: {
        positions: baseline.view,
        lineOffsets: builder.upload('baseline-offsets', 'uint32', Uint32Array.of(0, 2)).view
      },
      queryPositions: builder.upload('stations', 'float32x2', inputs.stations).view,
      transectIds: builder.upload(
        'station-ids',
        'uint32',
        Uint32Array.from({length: STATION_COUNT}, (_, row) => row + 1)
      ).view,
      radius: builder.upload('snap-radius', 'float32', Float32Array.of(0.025)).view,
      baselineCandidateCapacity: 2 * STATION_COUNT,
      pairCapacity: STATION_COUNT * (inputs.shorelineEdges.length / 2),
      shorelines: {
        positions: shorelinePositions.view,
        lineOffsets: builder.upload('shoreline-offsets', 'uint32', inputs.shorelineOffsets).view,
        featureOffsets: builder.upload('acquisitions', 'uint32', inputs.featureOffsets).view
      },
      dates: builder.upload(
        'dates',
        'float32',
        Float32Array.from(YEARS, year => year * 31_557_600)
      ).view,
      positionalUncertainty: builder.upload(
        'uncertainty',
        'float32',
        Float32Array.of(0.014, 0.012, 0.015, NaN, 0.012)
      ).view,
      temporalContext: {
        unit: 'second',
        encoding: 'float32-relative',
        epoch: 0n,
        axis: {kind: 'irregular'}
      },
      parameters: settings.view,
      output: {
        transects: {
          positions: transectPositions.view,
          lineOffsets: builder.allocate('transect-offsets', 'uint32', STATION_COUNT + 1).view,
          validity: builder.allocate('transect-validity', 'uint32', STATION_COUNT).view
        },
        distances: distances.view,
        validity: validity.view,
        endpointRate: builder.allocate('endpoint-rate', 'float32x4', STATION_COUNT).view,
        regressionRate: regressionRate.view,
        validCount: validCount.view,
        status: {complete: complete.view}
      }
    });
    const crossingPoints = builder.allocate('crossing-points', 'float32x2', crossingCount);
    addKernelPass(builder, {
      id: 'draw-selected-shoreline-crossings',
      invocationCount: crossingCount,
      bindings: [
        {name: 'castPositions', buffer: transectPositions, access: 'read'},
        {name: 'castSettings', buffer: settings, access: 'read'},
        {name: 'crossingDistances', buffer: distances, access: 'read'},
        {name: 'crossingValidity', buffer: validity, access: 'read'},
        {name: 'crossingPoints', buffer: crossingPoints, access: 'read_write'}
      ],
      body: /* wgsl */ `
  crossingPoints[crossingPointsOffset + index] = vec2f(-10.0);
  if (crossingValidity[crossingValidityOffset + index] != 0u) {
    let vertex = castPositionsOffset + 2u * (index / ${dateCount}u);
    let start = castPositions[vertex];
    let direction = normalize(castPositions[vertex + 1u] - start);
    let alongCast = castSettings[castSettingsOffset] + crossingDistances[crossingDistancesOffset + index];
    crossingPoints[crossingPointsOffset + index] = start + direction * alongCast;
  }`
    });
    return {
      outputs: {
        baseline,
        baselineEdge,
        shorelinePositions,
        shorelineEdges,
        transectPositions,
        transectEdges,
        crossingPoints,
        regressionRate,
        validCount,
        complete
      },
      update: values =>
        settings.write(
          getGPUShorelineChangeParameterValues({
            landwardDistance: values.landwardDistance,
            seawardDistance: values.seawardDistance,
            seawardSide: 'left'
          })
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'pick a transect',
    rest: [0.5, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const row = chooseSticky(inputs.stationIndex, pointer.x, BASELINE_HEIGHT, inputs.focus.row);
      inputs.focus.row = row;
      if (row < 0) return {};
      const complete = peek(outputs.complete);
      const counts = peek(outputs.validCount);
      const rates = peek(outputs.regressionRate);
      const rate = rates?.[row * 4];
      let readout = 'Reading crossings';
      if (complete?.[0] === 0) {
        readout = 'Crossings incomplete';
      } else if (rate !== undefined && Number.isFinite(rate)) {
        readout = `OLS ${rate.toFixed(3)} units/yr`;
      } else if (counts) {
        readout = `${counts[row]} dated crossings`;
      }
      return {
        focus: row,
        glyphs: [{shape: 'ring', at: [inputs.stations[2 * row], BASELINE_HEIGHT], radius: 0.026}],
        readout
      };
    }
  },
  draw: ({outputs, interaction}) => [
    {
      layer: 'segments',
      context: true,
      nodes: outputs.shorelinePositions,
      edges: outputs.shorelineEdges,
      radius: 2
    },
    {
      layer: 'segments',
      context: true,
      nodes: outputs.baseline,
      edges: outputs.baselineEdge,
      radius: 2
    },
    {
      layer: 'segments',
      nodes: outputs.transectPositions,
      edges: outputs.transectEdges,
      radius: 1.4,
      highlight: {
        id: typeof interaction.focus === 'number' ? interaction.focus : undefined,
        color: [0.95, 0.56, 0.18, 1]
      }
    },
    {layer: 'dots', positions: outputs.crossingPoints, radius: 3.3, color: [0.17, 0.69, 0.73, 1]}
  ]
});
