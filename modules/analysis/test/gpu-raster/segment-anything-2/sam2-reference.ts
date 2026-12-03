// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Grid = {width: number; height: number};

function triangularAxis(values: ArrayLike<number>, outputIndex: number, outputSize: number) {
  const scale = values.length / outputSize;
  const distanceLimit = Math.max(scale, 1);
  const center = (outputIndex + 0.5) * scale - 0.5;
  let weightSum = 0;
  let total = 0;
  for (let index = 0; index < values.length; index++) {
    const distance = Math.abs(center - index);
    if (distance < distanceLimit) {
      const weight = distanceLimit - distance;
      weightSum += weight;
      total += values[index] * weight;
    }
  }
  return total / weightSum;
}

export function resizeChannel(
  values: ArrayLike<number>,
  grid: Grid,
  side: number,
  channel: number
) {
  const means = [0.485, 0.456, 0.406];
  const deviations = [0.229, 0.224, 0.225];
  return Array.from({length: side ** 2}, (_, pixel) => {
    const column = pixel % side;
    const row = Math.floor(pixel / side);
    const vertical = Array.from({length: grid.height}, (_, sourceRow) =>
      triangularAxis(
        Array.from(
          {length: grid.width},
          (_, sourceColumn) => values[sourceRow * grid.width + sourceColumn]
        ),
        column,
        side
      )
    );
    return (triangularAxis(vertical, row, side) / 255 - means[channel]) / deviations[channel];
  });
}

function cubicWeight(distance: number): number {
  const magnitude = Math.abs(distance);
  if (magnitude <= 1) return 1 + magnitude ** 2 * (1.25 * magnitude - 2.25);
  return magnitude < 2 ? -0.75 * magnitude ** 3 + 3.75 * magnitude ** 2 - 6 * magnitude + 3 : 0;
}

export function interpolateLearnedPosition(
  values: readonly number[],
  side: number,
  x: number,
  y: number
) {
  const contributions = (position: number) => {
    const center = ((position + 0.5) * 2) / side - 0.5;
    const start = Math.floor(center) - 1;
    const first = Array.from({length: 4}, (_, index) => start + index)
      .filter(index => index <= 0)
      .reduce((weight, index) => weight + cubicWeight(center - index), 0);
    return [first, 1 - first];
  };
  const [left, right] = contributions(x);
  const [top, bottom] = contributions(y);
  return (
    left * top * values[0] +
    right * top * values[1] +
    left * bottom * values[2] +
    right * bottom * values[3]
  );
}

function attend(query: number, keys: readonly number[], values: readonly number[]) {
  const weights = keys.map(key => Math.exp(query * key));
  return (
    values.reduce((sum, value, index) => sum + value * weights[index], 0) /
    weights.reduce((sum, value) => sum + value, 0)
  );
}

export function windowAttentionReference(source: readonly number[], side: number) {
  const outputSide = side / 2;
  const entry = (row: number, column: number, channel: number) =>
    row >= side || column >= side ? 0 : source[(row * side + column) * 2 + channel];
  return Array.from({length: 2 * outputSide ** 2}, (_, index) => {
    const channel = index % 2;
    const outputRow = Math.floor(index / (2 * outputSide));
    const outputColumn = Math.floor(index / 2) % outputSide;
    const rows = [0, 1, 2, 3].map(local => Math.floor(outputRow / 2) * 4 + local);
    const columns = [0, 1, 2, 3].map(local => Math.floor(outputColumn / 2) * 4 + local);
    const cells = rows.flatMap(row => columns.map(column => entry(row, column, channel)));
    const pool = [0, 1].flatMap(vertical =>
      [0, 1].map(horizontal =>
        entry(outputRow * 2 + vertical, outputColumn * 2 + horizontal, channel)
      )
    );
    const query = Math.max(
      ...pool.map(value => (channel === 0 ? 0.5 * value + 0.25 : -0.625 * value - 0.25))
    );
    const keys = cells.map(value => (channel === 0 ? value + 0.125 : 0.25 * value - 0.125));
    const values = cells.map(value => (channel === 0 ? 2 * value - 0.75 : -value + 0.5));
    return attend(query, keys, values);
  });
}

export function globalAttentionReference(
  projected: readonly number[],
  rows: number,
  scale = 1 / Math.sqrt(2)
) {
  const projection = (row: number, component: number, channel: number) =>
    projected[12 * row + component * 4 + channel];
  return Array.from({length: rows}, (_, queryRow) =>
    [0, 2].flatMap(first => {
      const scores = Array.from(
        {length: rows},
        (_, keyRow) =>
          scale *
          (projection(queryRow, 0, first) * projection(keyRow, 1, first) +
            projection(queryRow, 0, first + 1) * projection(keyRow, 1, first + 1))
      );
      return [first, first + 1].map(channel =>
        attend(
          1,
          scores,
          Array.from({length: rows}, (_, keyRow) => projection(keyRow, 2, channel))
        )
      );
    })
  ).flat();
}

// Numerical integration of the Gaussian density gives an independent erf/GELU oracle.
export function geluReference(value: number) {
  const intervalCount = 128;
  const width = value / intervalCount;
  const density = (position: number) => Math.exp(-(position ** 2) / 2) / Math.sqrt(2 * Math.PI);
  let integral = density(0) + density(value);
  for (let index = 1; index < intervalCount; index++) {
    integral += (index % 2 ? 4 : 2) * density(index * width);
  }
  return value * (0.5 + (width * integral) / 3);
}

export function normalizeFirstChannel(value: number, channels: number, epsilon: number) {
  const mean = value / channels;
  const variance = value ** 2 / channels - mean ** 2;
  return (value - mean) / Math.sqrt(variance + epsilon);
}

/** Oracle for the nonzero first Hiera block with uniform attention and a scalar GELU MLP. */
export function hieraFirstStageReference(image: readonly number[], side: number) {
  const normalized = image.map(value => normalizeFirstChannel(value + 8, 2, 1e-6));
  return image.map((value, index) => {
    const firstColumn = Math.floor((index % side) / 4) * 4;
    const firstRow = Math.floor(index / (4 * side)) * 4;
    const window = [0, 1, 2, 3].flatMap(row =>
      normalized.slice(
        (firstRow + row) * side + firstColumn,
        (firstRow + row) * side + firstColumn + 4
      )
    );
    const residual = value + window.reduce((sum, channel) => sum + channel, 0) / 16;
    return residual + 0.5 * geluReference(normalizeFirstChannel(residual + 8, 2, 1e-6));
  });
}

/** One prompt plus one image channel enter the mask-token coefficient via two attention layers. */
export function promptedMaskLogitReference(clickColumn: number, imageCell: number) {
  const clickPhase = (Math.PI / 4) * ((2 * clickColumn) / 3 - 1 + 1 / 32);
  // Four learned mask tokens, one object token, one IoU token, one click, and one padding token.
  let query = Math.sin(clickPhase) / 8;
  for (let norm = 0; norm < 3; norm++) query = normalizeFirstChannel(query, 16, 1e-5);
  const image = [normalizeFirstChannel(imageCell, 16, 1e-5), 0, 0, 0];
  const positioned = image.map(
    (value, pixel) => value + Math.sin(((pixel % 2 ? 1 : -1) * Math.PI) / 8)
  );
  // Cross-attention uses width 8 split across two heads, hence a scale of one half.
  const response = attend(query / 2, positioned, image);
  const mean = (query + response) / 16;
  const variance = (query ** 2 + response ** 2) / 16 - mean ** 2;
  const coefficient = Math.max(0, 2 + (response - mean) / Math.sqrt(variance + 1e-5));
  return geluReference(1) * coefficient;
}

export function promptReference(
  coordinate: readonly [number, number],
  label: number,
  grid: Grid,
  imageSize: number
) {
  const x = (2 * coordinate[0]) / grid.width - 1 + 1 / imageSize;
  const y = (2 * coordinate[1]) / grid.height - 1 + 1 / imageSize;
  const phase = Math.PI * (x / 4 - y / 2);
  return [label + Math.sin(phase), label + Math.cos(phase)];
}

export function resizeLogits(values: readonly number[], side: number, grid: Grid) {
  const sample = (x: number, y: number) =>
    values[Math.min(side - 1, Math.max(0, y)) * side + Math.min(side - 1, Math.max(0, x))];
  return Array.from({length: grid.width * grid.height}, (_, pixel) => {
    const x = (((pixel % grid.width) + 0.5) * side) / grid.width - 0.5;
    const y = ((Math.floor(pixel / grid.width) + 0.5) * side) / grid.height - 0.5;
    const left = Math.floor(x);
    const top = Math.floor(y);
    return [0, 1].reduce(
      (vertical, row) =>
        vertical +
        (1 - Math.abs(y - top - row)) *
          [0, 1].reduce(
            (horizontal, column) =>
              horizontal + (1 - Math.abs(x - left - column)) * sample(left + column, top + row),
            0
          ),
      0
    );
  });
}

export function selectStableMaskReference(logits: readonly number[], scores: readonly number[]) {
  const intersection = logits.filter(value => value > 0.05).length;
  const union = logits.filter(value => value > -0.05).length;
  if (!union || intersection / union >= 0.98) return 0;
  return [1, 2, 3].reduce((best, candidate) =>
    scores[candidate] > scores[best] ? candidate : best
  );
}

export function decoderReference(fine: readonly number[], middle: readonly number[], side: number) {
  const upscaled = Array.from({length: side ** 2}, (_, pixel) => {
    const row = Math.floor(pixel / side);
    const column = pixel % side;
    const middleIndex = Math.floor(row / 2) * (side / 2) + Math.floor(column / 2);
    const middleActivated = geluReference(normalizeFirstChannel(middle[4 * middleIndex], 4, 1e-6));
    const childWeight = [
      [2, 0],
      [-1, 0.1]
    ][row % 2][column % 2];
    return [
      geluReference(childWeight * middleActivated + fine[2 * pixel]),
      geluReference(fine[2 * pixel + 1])
    ];
  });
  return [
    [0, 0.02],
    [0.5, 0],
    [40, 0],
    [-1, 0.25]
  ].map(coefficients =>
    upscaled.map(([first, second]) => coefficients[0] * first + coefficients[1] * second)
  );
}
