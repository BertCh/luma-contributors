// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridGeoreference,
  getRasterGroundScale
} from '../../../src/analysis-core/contracts/raster-grid';
import type {
  GPUTerrainRadioCoverageProps,
  GPUTerrainRadioCoverageSettings
} from '../../../src/gpu-terrain/radio-coverage';

/** Independent float64 implementation of P.526 §4.1 using log(x + sqrt(x²+1)) = asinh(x). */
export function knifeEdgeLoss(diffractionParameter: number): number {
  return diffractionParameter <= -0.78
    ? 0
    : 6.9 + (20 / Math.LN10) * Math.asinh(diffractionParameter - 0.1);
}

export function freeSpaceLoss(distance: number, frequency: number): number {
  return 20 * Math.log10((4 * Math.PI * Math.max(1, distance) * frequency) / 299_792_458);
}

export type TerrainRadioOracleInput = Pick<
  GPUTerrainRadioCoverageProps,
  'grid' | 'aggregation' | 'maximumProfileSamples' | 'diffractionMethod'
> & {
  elevation: ArrayLike<number>;
  elevationValidity?: ArrayLike<number>;
  transmitterPositions: ArrayLike<number>;
  transmitterSignals: ArrayLike<number>;
  settings?: GPUTerrainRadioCoverageSettings;
};

type RadioSample = {distance: number; height: number; ground: number};

function sampleTerrain(input: TerrainRadioOracleInput, column: number, row: number): number {
  const {width, height} = input.grid;
  const left = Math.floor(column);
  const top = Math.floor(row);
  const right = Math.min(left + 1, width - 1);
  const bottom = Math.min(top + 1, height - 1);
  const columnFraction = column - left;
  const rowFraction = row - top;
  const corners = [
    [left, top, (1 - rowFraction) * (1 - columnFraction)],
    [right, top, (1 - rowFraction) * columnFraction],
    [left, bottom, rowFraction * (1 - columnFraction)],
    [right, bottom, rowFraction * columnFraction]
  ];
  let elevation = 0;
  for (const [cornerColumn, cornerRow, weight] of corners) {
    if (weight === 0) continue;
    const offset = cornerRow * width + cornerColumn;
    const value = input.elevation[offset];
    if (input.elevationValidity?.[offset] === 0 || !Number.isFinite(value)) return NaN;
    elevation += weight * value;
  }
  return elevation;
}

function chooseEdge(
  samples: readonly RadioSample[],
  startIndex: number,
  endIndex: number,
  wavelength: number,
  onlyTerrainEdges = false
) {
  const start = samples[startIndex];
  const end = samples[endIndex];
  let strongest: {position: number; diffractionParameter: number} | undefined;
  for (let position = startIndex + 1; position < endIndex; position++) {
    const point = samples[position];
    if (onlyTerrainEdges) {
      const previous = samples[position - 1];
      const next = samples[position + 1];
      const incoming = (point.ground - previous.ground) / (point.distance - previous.distance);
      const outgoing = (next.ground - point.ground) / (next.distance - point.distance);
      if (incoming - outgoing <= 2 ** -20 * (Math.abs(incoming) + Math.abs(outgoing))) continue;
    }
    const before = point.distance - start.distance;
    const after = end.distance - point.distance;
    const leadingRise = point.height - start.height;
    const trailingRise = end.height - point.height;
    const leadingSlope = leadingRise / before;
    const trailingSlope = trailingRise / after;
    const grazing =
      Math.abs(leadingSlope - trailingSlope) <=
      2 ** -20 * (Math.abs(leadingSlope) + Math.abs(trailingSlope));
    // P.526 Eq. 27. Compute the turn as a difference of bearings in float64.
    const angle = grazing ? 0 : Math.atan2(leadingRise, before) - Math.atan2(trailingRise, after);
    const reciprocalLegs =
      1 / Math.hypot(before, leadingRise) + 1 / Math.hypot(after, trailingRise);
    const diffractionParameter = angle * Math.sqrt(2 / (wavelength * reciprocalLegs));
    if (strongest === undefined || diffractionParameter > strongest.diffractionParameter) {
      strongest = {position, diffractionParameter};
    }
  }
  return strongest;
}

function computeLink(
  input: TerrainRadioOracleInput,
  georeference: ReturnType<typeof getRasterGridGeoreference>,
  transmitter: number,
  column: number,
  row: number
) {
  const {grid, settings} = input;
  const [sourceColumn, sourceRow, sourceHeight] = Array.from(
    {length: 3},
    (_, field) => input.transmitterPositions[3 * transmitter + field]
  );
  const radiatedPower = input.transmitterSignals[2 * transmitter];
  const frequency = input.transmitterSignals[2 * transmitter + 1];
  if (
    !Number.isFinite(sourceColumn) ||
    !Number.isFinite(sourceRow) ||
    sourceColumn < 0 ||
    sourceColumn > grid.width - 1 ||
    sourceRow < 0 ||
    sourceRow > grid.height - 1 ||
    !Number.isFinite(sourceHeight) ||
    sourceHeight < 0 ||
    sourceHeight > 10_000 ||
    !Number.isFinite(radiatedPower) ||
    !Number.isFinite(frequency) ||
    frequency < 30e6 ||
    frequency > 100e9
  )
    return undefined;

  const reverse = row < sourceRow || (row === sourceRow && column < sourceColumn);
  const [startColumn, endColumn] = reverse ? [column, sourceColumn] : [sourceColumn, column];
  const [startRow, endRow] = reverse ? [row, sourceRow] : [sourceRow, row];
  const deltaColumn = endColumn - startColumn;
  const deltaRow = endRow - startRow;
  const {cellSize, northEdge, southEdge} = georeference;
  const edge = northEdge + (southEdge - northEdge) * ((row + sourceRow + 1) / (2 * grid.height));
  const groundScale = getRasterGroundScale(settings?.cellSizeMode ?? 'uniform', edge);
  const distance = Math.hypot(
    deltaColumn * cellSize[0] * groundScale[0],
    deltaRow * cellSize[1] * groundScale[1]
  );
  const transmitterGround = sampleTerrain(input, sourceColumn, sourceRow);
  const receiverGround = sampleTerrain(input, column, row);
  const transmitterAltitude = transmitterGround + sourceHeight;
  const receiverAltitude = receiverGround + (settings?.receiverHeight ?? 1.5);
  const [startHeight, endHeight] = reverse
    ? [receiverAltitude, transmitterAltitude]
    : [transmitterAltitude, receiverAltitude];
  const [startGround, endGround] = reverse
    ? [receiverGround, transmitterGround]
    : [transmitterGround, receiverGround];
  const slantDistance = Math.hypot(distance, endHeight - startHeight);
  if (!Number.isFinite(slantDistance) || slantDistance > 500_000) return undefined;

  const nominalIntervals = Math.max(
    1,
    Math.ceil(Math.max(Math.abs(deltaColumn), Math.abs(deltaRow)))
  );
  const intervals = Math.min(nominalIntervals, (input.maximumProfileSamples ?? 128) + 1);
  const effectiveRadius = 6_371_008.8 * (settings?.effectiveEarthRadiusFactor ?? 4 / 3);
  const samples: RadioSample[] = [{distance: 0, height: startHeight, ground: startGround}];
  for (let sample = 1; sample < intervals; sample++) {
    // Compute the rational point directly so exact pixel corners carry no spurious weights.
    const sampleColumn = (startColumn * (intervals - sample) + endColumn * sample) / intervals;
    const sampleRow = (startRow * (intervals - sample) + endRow * sample) / intervals;
    const travelled = (distance * sample) / intervals;
    const altitude = sampleTerrain(input, sampleColumn, sampleRow);
    if (!Number.isFinite(altitude)) return undefined;
    samples.push({
      distance: travelled,
      height: altitude + (travelled * (distance - travelled)) / (2 * effectiveRadius),
      ground: altitude
    });
  }
  samples.push({distance, height: endHeight, ground: endGround});

  const wavelength = 299_792_458 / frequency;
  const main = chooseEdge(samples, 0, intervals, wavelength);
  let loss = main ? knifeEdgeLoss(main.diffractionParameter) : 0;
  const lineOfSight = main === undefined || main.diffractionParameter <= 0;
  if (main && loss > 0 && input.diffractionMethod !== 'single-knife-edge') {
    const leading = chooseEdge(samples, 0, main.position, wavelength, true);
    const trailing = chooseEdge(samples, main.position, intervals, wavelength, true);
    for (const edge of [leading, trailing]) {
      if (edge) loss += knifeEdgeLoss(edge.diffractionParameter);
    }
  }
  return {
    power: radiatedPower - freeSpaceLoss(slantDistance, frequency) - loss,
    lineOfSight,
    complete: intervals === nominalIntervals
  };
}

/** Raster oracle with an independently materialized terrain profile and direct dBm arithmetic. */
export function computeTerrainRadioCoverage(input: TerrainRadioOracleInput) {
  const {width, height} = input.grid;
  const georeference = getRasterGridGeoreference(input.grid);
  const transmitterCount = input.transmitterPositions.length / 3;
  const cellCount = width * height;
  const receivedPower = new Float32Array(cellCount).fill(NaN);
  const bestServerIndex = new Uint32Array(cellCount).fill(0xffffffff);
  const lineOfSight = new Uint32Array(cellCount);
  const validity = new Uint32Array(cellCount);
  let complete = 1;
  for (let cell = 0; cell < cellCount; cell++) {
    let bestPower = -Infinity;
    const usablePowers: number[] = [];
    for (let transmitter = 0; transmitter < transmitterCount; transmitter++) {
      const link = computeLink(
        input,
        georeference,
        transmitter,
        cell % width,
        Math.floor(cell / width)
      );
      if (!link?.complete) complete = 0;
      if (!link) continue;
      usablePowers.push(link.power);
      if (link.power > bestPower) {
        bestPower = link.power;
        bestServerIndex[cell] = transmitter;
        lineOfSight[cell] = Number(link.lineOfSight);
      }
    }
    if (usablePowers.length) {
      const relativeEnergy = usablePowers.reduce(
        (total, power) => total + 10 ** ((power - bestPower) / 10),
        0
      );
      receivedPower[cell] =
        input.aggregation === 'energetic-sum'
          ? bestPower + 10 * Math.log10(relativeEnergy)
          : bestPower;
      validity[cell] = 1;
    }
  }
  return {receivedPower, bestServerIndex, lineOfSight, validity, complete, approximation: 1};
}

/** Fixed grid fixture with metre or degree axes as declared by the test. */
export function makeRadioGrid(
  width: number,
  height: number,
  cellSize: readonly [number, number],
  firstRow = 0
): GPURasterMetadata {
  return {
    width,
    height,
    affine: [cellSize[0], 0, 0, 0, cellSize[1], firstRow],
    pixelInterpretation: 'area'
  };
}
