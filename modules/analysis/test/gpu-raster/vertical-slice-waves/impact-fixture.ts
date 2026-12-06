// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUVerticalSliceModel} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {PARTICLE} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {measureExterior, rasterizeWater, trackExteriorOnset} from './exterior-fixture';
import {makeSolitaryFlume, measureSurface} from './slice-fixtures';

/** Flood-fill the raster in place and measure air pockets enclosed by water. */
export function measureEnclosedCavities(
  fill: Float64Array,
  geometry: {
    columns: number;
    rows: number;
    spacing: number;
    firstX: number;
    firstZ: number;
    crestX: number;
  },
  previousOpen?: Uint8Array
) {
  const {columns, rows, spacing, firstX, firstZ, crestX} = geometry;
  const cavities: {
    area: number;
    width: number;
    height: number;
    cavityCentreX: number;
    previousOpenFraction: number;
  }[] = [];
  const queue = new Uint32Array(fill.length);
  const openUnderLip = new Uint8Array(fill.length);
  const beneath = new Uint8Array(fill.length);
  for (let column = 0; column < columns; column++) {
    let waterAbove = false;
    for (let row = rows - 1; row >= 0; row--) {
      const pixel = row * columns + column;
      if (fill[pixel] >= 0.5) waterAbove = true;
      else if (waterAbove) beneath[pixel] = 1;
    }
  }
  for (let seed = 0; seed < fill.length; seed++) {
    if (fill[seed] >= 0.5) continue;
    let size = 1;
    queue[0] = seed;
    fill[seed] = 1;
    let exterior = false;
    let touchesEdge = false;
    let previousOpenCount = 0;
    let sumX = 0;
    let minimumX = Infinity,
      maximumX = -Infinity,
      minimumZ = Infinity,
      maximumZ = -Infinity;
    const visit = (node: number) => {
      if (fill[node] < 0.5) {
        queue[size++] = node;
        fill[node] = 1;
      }
    };
    for (let index = 0; index < size; index++) {
      const node = queue[index];
      const row = Math.floor(node / columns),
        column = node % columns;
      previousOpenCount += previousOpen?.[node] ?? 0;
      if (column === 0 || column === columns - 1 || row === 0 || row === rows - 1)
        touchesEdge = true;
      const x = firstX + column * spacing,
        z = firstZ + row * spacing;
      sumX += x;
      minimumX = Math.min(minimumX, x);
      maximumX = Math.max(maximumX, x);
      minimumZ = Math.min(minimumZ, z);
      maximumZ = Math.max(maximumZ, z);
      if (
        column === 0 ||
        column === columns - 1 ||
        row === 0 ||
        row === rows - 1 ||
        z <= (x - 12) / 15 + 0.05
      )
        exterior = true;
      if (column > 0) visit(node - 1);
      if (column + 1 < columns) visit(node + 1);
      if (row > 0) visit(node - columns);
      if (row + 1 < rows) visit(node + columns);
    }
    if (touchesEdge)
      for (let index = 0; index < size; index++) openUnderLip[queue[index]] = beneath[queue[index]];
    const area = size * spacing ** 2;
    const width = maximumX - minimumX + spacing,
      height = maximumZ - minimumZ + spacing;
    if (!exterior && minimumX >= crestX - 0.1 && area >= 0.01 && width >= 0.1 && height >= 0.1) {
      cavities.push({
        area,
        width,
        height,
        cavityCentreX: sumX / size,
        previousOpenFraction: previousOpenCount / size
      });
    }
  }
  return {openUnderLip, cavities};
}

// Identify the first water-enclosed void under a previously overturned face.
// Pick & Feddersen (2026), Eq. 3.7, define overturn area at first jet impact. Exclude exterior air,
// bed contacts and subcell holes. The pixel count gives area per unit width.
export function measureImpact(
  cellSize: number,
  volumeHistory: 'retain' | 'reset' = 'reset',
  speedBudget = 6,
  endTime = 6,
  stepFraction = 1,
  windowHeight = 2
) {
  const {props} = makeSolitaryFlume(31, cellSize, 0.45, 6, 12, 1 / 15, windowHeight);
  props.bedContact = 'interpolated';
  props.volumeHistory = volumeHistory;
  props.speedBudget = speedBudget;
  props.timeStep = (stepFraction * (0.4 * cellSize)) / (props.soundSpeed + speedBudget);
  const track = trackExteriorOnset();
  let onset: ReturnType<typeof track>;
  let marker: {x: number; time: number} | undefined;
  let maxRatio = 1;
  const model = new CPUVerticalSliceModel(props);
  const spacing = cellSize / 4;
  const targetAreaRatio = 5.319 * (1 / 15 / 0.45 ** 0.25) - 0.043;
  let elapsed = 0;
  let previousOpen: Uint8Array | undefined;
  type Pocket = {
    time: number;
    crestX: number;
    crestHeight: number;
    area: number;
    width: number;
    height: number;
    areaRatio: number;
    previousOpenFraction: number;
    markerCrestX: number;
    cavityCentreX: number;
  };
  let firstEnclosed: Pocket | undefined;
  let firstClosure: Pocket | undefined;
  let largest: Pocket | undefined;
  let failure: string | undefined;
  for (let frame = 1; frame <= Math.floor(endTime * 95); frame++) {
    const target = Math.round(frame / (95 * model.timeStep));
    try {
      model.advance(target - elapsed);
    } catch (error) {
      failure = String(error);
      break;
    }
    elapsed = target;
    if (model.time < 3) continue;
    let highest = -Infinity;
    let crestX = 0;
    const {data, count} = model.particles;
    for (let particle = 0; particle < count; particle++) {
      const start = particle * PARTICLE.stride;
      const x = data[start + PARTICLE.x];
      const z = data[start + PARTICLE.z];
      if (data[start + PARTICLE.surfaceColumn] >= 0 && x > 12 && x < 27 && z > highest) {
        highest = z;
        crestX = x;
      }
    }
    if (!marker) {
      const {surfaceX, surfaceZ} = measureSurface(model, props.columns);
      for (let index = 0; index + 1 < surfaceX.length; index++) {
        const x = surfaceX[index];
        if (
          x >= Math.max(12, crestX - cellSize) &&
          x <= Math.min(27, crestX + 1) &&
          surfaceZ[index] >= 1 &&
          surfaceX[index + 1] < x &&
          surfaceZ[index + 1] < surfaceZ[index]
        ) {
          marker = {x, time: model.time};
          break;
        }
      }
    }
    for (let p = 0; p < count; p++)
      maxRatio = Math.max(maxRatio, data[p * PARTICLE.stride + PARTICLE.volumeRatio]);
    const face = measureExterior(model, props, crestX);
    onset ??= track(face, model.time);
    // Start tracking atmospheric air before the persistence confirmation. At
    // the confirmation frame the pre-impact pocket can already have closed.
    if (!(onset || face.peakReach > 0) || face.height <= 0) {
      previousOpen = undefined;
      continue;
    }
    const firstX = crestX - 0.5;
    const firstZ = props.waterLevel - 0.4;
    const columns = Math.ceil(1.75 / spacing) + 1;
    const rows = Math.ceil(1.25 / spacing) + 1;
    const fill = rasterizeWater(model, cellSize, firstX, firstZ, columns, rows);
    const {openUnderLip, cavities} = measureEnclosedCavities(
      fill,
      {columns, rows, spacing, firstX, firstZ, crestX},
      previousOpen
    );
    for (const cavity of cavities) {
      const pocket = {
        ...cavity,
        time: model.time,
        markerCrestX: crestX,
        crestX: face.crestX,
        crestHeight: face.height,
        areaRatio: cavity.area / face.height ** 2
      };
      firstEnclosed ??= pocket;
      // In the crest frame most of this void must have been connected to
      // exterior air under water one observation earlier.
      if (onset && !firstClosure && pocket.previousOpenFraction >= 0.5) firstClosure = pocket;
      if (!largest || pocket.area > largest.area) largest = pocket;
    }
    previousOpen = openUnderLip;
    if (firstClosure && model.time >= firstClosure.time + 0.25) break;
  }
  return {
    cellSize,
    timeStep: model.timeStep,
    targetAreaRatio,
    volumeHistory,
    speedBudget,
    onset,
    marker,
    maxRatio,
    firstEnclosed,
    firstClosure,
    largest,
    endTime: model.time,
    failure
  };
}
