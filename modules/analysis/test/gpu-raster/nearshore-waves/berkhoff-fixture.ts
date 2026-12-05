// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import type {CPUNearshoreWavesFrame} from '../../../src/raster-analysis/nearshore-waves/index';

// Berkhoff, Booij and Radder (1982), doi:10.1016/0378-3839(82)90022-9.
// Bathymetry from Kirby and Dalrymple, CACR-93-05, equations (7.13)–(7.16).
// Section lines from the XBeach non-hydrostatic verification report, Figure 4-13.
// Sample locations below are regular points on those lines, pending the surveyed gauge table.
// Approximate observed open-circle peaks in Wei and Kirby, CACR-94-02 Fig. 23.
// https://bpb-us-w2.wpmucdn.com/sites.udel.edu/dist/0/7241/files/2018/03/CACR-94-02-ucbfb7.pdf#page=42
export const BERKHOFF_MEASURED_PEAKS = [
  {section: 3, column: 5, normalizedHeight: 2.2},
  {section: 5, column: 9, normalizedHeight: 1.9}
] as const;

export function makeBerkhoffFixture(cellSize: number) {
  const startColumn = -13;
  const startNorth = 10;
  const width = Math.round(30 / cellSize);
  const height = Math.round(20 / cellSize);
  const grid = makeGPURasterMetadata({width, height, cellSize, origin: [startColumn, startNorth]});
  const angle = (20 * Math.PI) / 180;
  const elevation = Float32Array.from({length: width * height}, (_, index) => {
    const column = startColumn + ((index % width) + 0.5) * cellSize;
    const north = startNorth - (Math.floor(index / width) + 0.5) * cellSize;
    const alongSlope = column * Math.cos(angle) - north * Math.sin(angle);
    const acrossSlope = column * Math.sin(angle) + north * Math.cos(angle);
    const plane = -0.45 + 0.02 * Math.max(0, 5.84 + alongSlope);
    const ellipse = (alongSlope / 3.75) ** 2 + (acrossSlope / 5) ** 2;
    return plane + Math.max(0, 0.5 * Math.sqrt(Math.max(0, 1 - ellipse)) - 0.3);
  });
  const heightIncident = 0.0464;
  const channels = ['first-row', 'last-row'] as const;
  const options = {
    maximumDepth: 0.65,
    maximumComponentCount: 1,
    waveMakerSide: 'west' as const,
    spongeWidth: Math.round(3 / cellSize),
    solidSides: channels
  };
  const timeStep = 1 / Math.ceil(8 / cellSize);
  const periodSteps = Math.round(1 / timeStep);
  const start: CPUNearshoreWavesFrame = {
    timeStep,
    waveMakerDepth: 0.45,
    rampDuration: 4,
    componentCount: 1,
    components: new Float32Array([heightIncident / 2, 1, 270, 0])
  };
  const sections = [
    ...[1, 3, 5, 7, 9].map(column =>
      Array.from({length: 11}, (_, index) => [column, index - 5] as const)
    ),
    ...[-2, 0, 2].map(north => Array.from({length: 12}, (_, index) => [index, north] as const))
  ];
  const cells = Uint32Array.from(
    sections.flat(),
    ([column, north]) =>
      Math.floor((startNorth - north) / cellSize) * width +
      Math.floor((column - startColumn) / cellSize)
  );
  return {grid, elevation, options, start, periodSteps, heightIncident, cells, sections};
}

/** Adds dense transverse gauges at the two peak sections and three offshore reference gauges. */
export function makeBerkhoffPeakFixture(cellSize: number) {
  const fixture = makeBerkhoffFixture(cellSize);
  const {grid, periodSteps} = fixture;
  const samplesPerSection = Math.round(10 / cellSize);
  const getCell = (column: number, north: number) =>
    Math.floor((grid.affine[5] - north) / cellSize) * grid.width +
    Math.floor((column - grid.affine[2]) / cellSize);
  const upstream = [-9, -8, -7].map(column => getCell(column, 0));
  const cells = Uint32Array.from([
    ...upstream,
    ...BERKHOFF_MEASURED_PEAKS.flatMap(({column}) =>
      Array.from({length: samplesPerSection}, (_, row) => getCell(column, 5 - row * cellSize))
    )
  ]);
  return {
    ...fixture,
    gauges: {cells, sampleCapacity: 5 * periodSteps},
    sections: BERKHOFF_MEASURED_PEAKS.map((measured, index) => {
      const start = upstream.length + index * samplesPerSection;
      return {...measured, start, end: start + samplesPerSection};
    }),
    upstreamCount: upstream.length
  };
}

/** Average per-period crest-to-trough height relative to the specified incident height. */
export function getBerkhoffHeights(
  samples: Float32Array,
  gaugeCount: number,
  periodSteps: number,
  incidentHeight: number
) {
  const periods = samples.length / (gaugeCount * periodSteps);
  return Float32Array.from({length: gaugeCount}, (_, gauge) => {
    let total = 0;
    for (let period = 0; period < periods; period++) {
      let crest = -Infinity;
      let trough = Infinity;
      for (let step = 0; step < periodSteps; step++) {
        const sample = samples[(period * periodSteps + step) * gaugeCount + gauge];
        crest = Math.max(crest, sample);
        trough = Math.min(trough, sample);
      }
      total += crest - trough;
    }
    return total / (periods * incidentHeight);
  });
}
