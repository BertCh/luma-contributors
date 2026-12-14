// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_RASTER_COMPONENT_NO_LABEL,
  type GPURasterComponentClassFormat,
  type GPURasterComponentLabelMode,
  type GPURasterConnectedComponentsOutput
} from '../../../src/raster-analysis/connected-components/index';

export type ComponentScene = {
  width: number;
  height: number;
  classes: Uint32Array | Int32Array;
  classValidity?: Uint32Array;
  classNoData?: number;
  foregroundClasses?: Uint32Array | Int32Array;
  values?: Float32Array;
  valueValidity?: Uint32Array;
  valueNoData?: number;
  valueScale?: number;
  valueOffset?: number;
};

export type OracleComponent = {
  firstCell: number;
  classValue: number;
  cellCount: number;
  minimumColumn: number;
  minimumRow: number;
  maximumColumn: number;
  maximumRow: number;
  touchesRasterEdge: number;
  validCount: number;
  sum: number;
  sumMagnitude: number;
  mean: number;
};

/**
 * Independent CPU flood fill. As in scipy.ndimage.label, each class is a separate foreground mask
 * and the cross or full 3x3 neighborhood defines adjacency. A row-major seed gives the minimum
 * cell. The value sum uses JavaScript double precision over calibrated float32 observations.
 */
export function computeRasterComponents(
  scene: ComponentScene,
  connectivity: 4 | 8,
  labelMode: GPURasterComponentLabelMode
): {labels: number[]; validity: number[]; components: OracleComponent[]} {
  const {width, height, classes, classValidity, classNoData, values, valueValidity, valueNoData} =
    scene;
  const roundedNoData = valueNoData === undefined ? undefined : Math.fround(valueNoData);
  const scale = Math.fround(scene.valueScale ?? 1);
  const offset = Math.fround(scene.valueOffset ?? 0);
  const foreground = scene.foregroundClasses && new Set(scene.foregroundClasses);
  const validity = Array.from(classes, (category, index) =>
    Number(
      category !== 0xffffffff &&
        (classValidity === undefined || classValidity[index] !== 0) &&
        category !== classNoData &&
        (foreground === undefined || foreground.has(category))
    )
  );
  const labels = new Array<number>(classes.length).fill(GPU_RASTER_COMPONENT_NO_LABEL);
  const components: OracleComponent[] = [];
  for (let seed = 0; seed < classes.length; seed++) {
    if (!validity[seed] || labels[seed] !== GPU_RASTER_COMPONENT_NO_LABEL) continue;
    const category = classes[seed];
    const label = labelMode === 'dense' ? components.length : seed;
    const queue = [seed];
    labels[seed] = label;
    let minimumColumn = width;
    let minimumRow = height;
    let maximumColumn = 0;
    let maximumRow = 0;
    let sum = 0;
    let sumMagnitude = 0;
    let validCount = 0;
    for (let next = 0; next < queue.length; next++) {
      const cell = queue[next];
      const column = cell % width;
      const row = Math.floor(cell / width);
      minimumColumn = Math.min(minimumColumn, column);
      minimumRow = Math.min(minimumRow, row);
      maximumColumn = Math.max(maximumColumn, column);
      maximumRow = Math.max(maximumRow, row);
      const rawValue = values?.[cell];
      if (
        rawValue !== undefined &&
        Number.isFinite(rawValue) &&
        valueValidity?.[cell] !== 0 &&
        rawValue !== roundedNoData
      ) {
        const calibrated = Math.fround(rawValue * scale + offset);
        if (Number.isFinite(calibrated)) {
          sum += calibrated;
          sumMagnitude += Math.abs(calibrated);
          validCount++;
        }
      }
      for (let rowDelta = -1; rowDelta <= 1; rowDelta++) {
        for (let columnDelta = -1; columnDelta <= 1; columnDelta++) {
          const distance = Math.abs(rowDelta) + Math.abs(columnDelta);
          if (distance === 0 || (connectivity === 4 && distance === 2)) continue;
          const adjacentColumn = column + columnDelta;
          const adjacentRow = row + rowDelta;
          if (
            adjacentColumn < 0 ||
            adjacentColumn >= width ||
            adjacentRow < 0 ||
            adjacentRow >= height
          )
            continue;
          const adjacent = adjacentRow * width + adjacentColumn;
          if (
            validity[adjacent] &&
            classes[adjacent] === category &&
            labels[adjacent] === GPU_RASTER_COMPONENT_NO_LABEL
          ) {
            labels[adjacent] = label;
            queue.push(adjacent);
          }
        }
      }
    }
    components.push({
      firstCell: seed,
      classValue: category,
      cellCount: queue.length,
      minimumColumn,
      minimumRow,
      maximumColumn,
      maximumRow,
      touchesRasterEdge: Number(
        minimumColumn === 0 ||
          minimumRow === 0 ||
          maximumColumn === width - 1 ||
          maximumRow === height - 1
      ),
      validCount,
      sum,
      sumMagnitude,
      mean: validCount ? sum / validCount : NaN
    });
  }
  return {labels, validity, components};
}

/** A bound for the fixed finite fixtures, based on at most n - 1 float32 additions. */
export function componentFloat32Error(
  component: OracleComponent,
  statistic: 'sum' | 'mean'
): number {
  const unitRoundoff = 2 ** -24;
  const additionError = Math.max(0, component.validCount - 1) * unitRoundoff;
  const sumError = (additionError / (1 - additionError)) * component.sumMagnitude;
  if (statistic === 'sum') return sumError;
  const scaledError = sumError / component.validCount;
  return scaledError + unitRoundoff * (Math.abs(component.mean) + scaledError);
}

export function checkerboardScene(): ComponentScene {
  return {
    width: 4,
    height: 3,
    classes: new Uint32Array([0, 7, 0, 7, 7, 0, 7, 0, 0, 7, 0, 7])
  };
}

export function ringScene(): ComponentScene {
  return {
    width: 5,
    height: 5,
    classes: new Int32Array([
      -11, -11, -11, -11, -11, -11, 3, 3, 3, -11, -11, 3, -11, 3, -11, -11, 3, 3, 3, -11, -11, -11,
      -11, -11, -11
    ]),
    foregroundClasses: new Int32Array([3]),
    classValidity: new Uint32Array(25).fill(5),
    values: new Float32Array([
      0,
      0,
      0,
      0,
      0,
      0,
      1,
      -999,
      3,
      0,
      0,
      4,
      0,
      NaN,
      0,
      0,
      6,
      7,
      Infinity,
      0,
      0,
      0,
      0,
      0,
      0
    ]),
    valueValidity: Uint32Array.from({length: 25}, (_, cell) => (cell === 17 ? 0 : 2)),
    valueNoData: -999,
    valueScale: 2,
    valueOffset: -1
  };
}

/** A square inward spiral of class 17 separated from adjacent turns by one cell. */
export function spiralScene(): ComponentScene {
  const width = 11;
  const height = 11;
  const classes = new Uint32Array(width * height);
  for (let layer = 0; layer < 5; layer += 2) {
    const farEdge = width - 1 - layer;
    for (let column = layer; column <= farEdge; column++) {
      classes[layer * width + column] = 17;
      classes[farEdge * width + column] = 17;
    }
    for (let row = layer; row <= farEdge; row++) classes[row * width + farEdge] = 17;
    for (let row = layer + 2; row <= farEdge; row++) classes[row * width + layer] = 17;
    if (layer + 2 <= farEdge - 2) classes[(layer + 2) * width + layer + 1] = 17;
  }
  return {width, height, classes, foregroundClasses: new Uint32Array([17])};
}

/** A single path with hundreds of turns/edges, with no neighbor shortcuts under four-connectivity. */
export function snakeScene(): ComponentScene {
  const width = 65;
  const height = 35;
  const classes = new Uint32Array(width * height);
  for (let row = 0; row < height; row++) {
    if (row % 2 === 0) {
      classes.fill(16777217, row * width, (row + 1) * width);
    } else {
      const connectorColumn = row % 4 === 1 ? width - 1 : 0;
      classes[row * width + connectorColumn] = 16777217;
    }
  }
  return {width, height, classes, classNoData: 0};
}

/** A rotated/sheared lattice exercises row order without deriving topology from world distances. */
export function componentGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [2, 0.5, 100, -0.25, -3, 200], pixelInterpretation: 'area'};
}

export function createComponentTestOutput(
  view: <Format extends GPURasterComponentClassFormat | 'float32'>(
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  classFormat: GPURasterComponentClassFormat,
  cellCount: number,
  capacity: number,
  withValues: boolean
): GPURasterConnectedComponentsOutput {
  const column = () => view('uint32', capacity);
  const scalar = () => view('uint32', 1);
  return {
    labels: view('uint32', cellCount),
    validity: view('uint32', cellCount),
    components: {
      ids: column(),
      classValues: view(classFormat, capacity),
      cellCount: column(),
      minimumColumn: column(),
      minimumRow: column(),
      maximumColumn: column(),
      maximumRow: column(),
      touchesRasterEdge: column(),
      values: withValues
        ? {validCount: column(), sum: view('float32', capacity), mean: view('float32', capacity)}
        : undefined,
      status: {
        count: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        componentCount: scalar(),
        iterationCount: scalar(),
        converged: scalar(),
        iterationLimitReached: scalar(),
        complete: scalar()
      }
    }
  };
}
