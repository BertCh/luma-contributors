// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Keep PyTorch's float32 softmax and compute the selected disk's centroid in float64. */
export function referenceHeatmapPosition(
  scores: readonly number[],
  width: number,
  height: number,
  temperature = 20
): [number, number] {
  if (scores.length !== width * height) throw new Error('Heatmap dimensions do not match');
  const scaled = scores.map(score => Math.fround(Math.fround(score) * temperature));
  const maximum = Math.max(...scaled);
  const mass = scaled.map(score => Math.fround(Math.exp(Math.fround(score - maximum))));
  const total = Math.fround(mass.reduce((sum, value) => sum + value, 0));
  const probabilities = mass.map(value => Math.fround(value / total));
  const winner = probabilities.indexOf(Math.max(...probabilities));
  const coordinates = (index: number) => [(index % width) + 0.5, Math.floor(index / width) + 0.5];
  const [winnerX, winnerY] = coordinates(winner);
  const insideDisk = probabilities.map((probability, index) => {
    const [x, y] = coordinates(index);
    return Math.hypot(x - winnerX, y - winnerY) < 5 ? probability : 0;
  });
  const localMass = insideDisk.reduce((sum, value) => sum + value, 0);
  return [
    insideDisk.reduce((sum, value, index) => sum + value * coordinates(index)[0], 0) / localMass,
    insideDisk.reduce((sum, value, index) => sum + value * coordinates(index)[1], 0) / localMass
  ];
}

/** Equal float32 scaled peaks separated by more than the centroid radius. */
export function roundedTieHeatmap(): number[] {
  const scores = new Array<number>(16).fill(0);
  scores[0] = 0.875 + 2 ** -24;
  scores[6] = 0.875 + 2 * 2 ** -24;
  return scores;
}

export const SOURCE_WIDTH = 32;
export const SOURCE_HEIGHT = 16;
export const MODEL_AXIS = 16;
export const FRAME_COUNT = 3;
export const QUERIES = [0, 3, 12, 2, 15, 2];

/** Each nonzero tensor entry for a sparse, analytically traceable full-network fixture. */
export const SPARSE_TENSORS: Readonly<Record<string, readonly (readonly [number, number])[]>> = {
  'resnet_torch.block_groups.1.blocks.0.bn_0.bias': [[0, 1]],
  'resnet_torch.block_groups.1.blocks.0.proj_conv.weight': [[0, 1]],
  'extra_convs.blocks.4.conv_1.bias': [[0, 1]],
  'torch_cost_volume_track_mods.hid1.weight': [[4, 1]],
  'torch_cost_volume_track_mods.hid2.weight': [[0, 0.1]],
  'torch_cost_volume_track_mods.hid3.weight': [[4, 1]],
  'torch_cost_volume_track_mods.hid4.weight': [[0, 1]],
  'torch_cost_volume_track_mods.occ_out.weight': [
    [0, 2],
    [16, -1]
  ],
  'torch_pips_mixer.linear.weight': [
    [413, 0.2],
    [461, 1],
    [509, 0.3]
  ],
  'torch_pips_mixer.blocks.0.layer_norm.weight': Array.from(
    {length: 512},
    (_, index) => [index, 1] as const
  ),
  'torch_pips_mixer.blocks.0.mlp1_up.weight': [
    [0, 1],
    [2, -0.5]
  ],
  'torch_pips_mixer.blocks.0.mlp1_up_1.weight': [[1, 1]],
  'torch_pips_mixer.layer_norm.weight': Array.from(
    {length: 512},
    (_, index) => [index, 1] as const
  ),
  'torch_pips_mixer.linear_1.weight': [
    [0, 0.1],
    [512, -0.05]
  ],
  'torch_pips_mixer.linear_1.bias': [
    [0, 0.2],
    [1, 0.35],
    [2, -0.25],
    [3, 0.5],
    [4, -0.0625],
    [132, 0.125]
  ]
};

function firstNormalizedChannel(value: number): number {
  // The other 511 hidden channels are zero, so (mean, variance) have closed forms.
  const fraction = 1 / 512;
  return (value * (1 - fraction)) / Math.sqrt(value ** 2 * fraction * (1 - fraction) + 1e-5);
}

function gelu(value: number): number {
  return (value * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (value + 0.044715 * value ** 3)))) / 2;
}

/** Sum of the interpolation tents of the unit-valued cells along an axis. */
function cellSupport(edgeCoordinate: number, count: number): number {
  return Array.from({length: count}, (_, cell) =>
    Math.max(0, 1 - Math.abs(edgeCoordinate - (cell + 0.5)))
  ).reduce((sum, weight) => sum + weight, 0);
}

/**
 * Analytic sparse-checkpoint oracle. The group-1 projection and fifth extra block write
 * the constant unit descriptor [1, 0, ...] to the high and low grids. The position head's top-left
 * tap is present only at (1, 1). The occlusion pathway passes its center sample to [2, -1].
 * Only the first mixer block's temporal path has nonzero weights. Its taps use the prior
 * and following frames, so frame padding and query boundaries both matter.
 */
export function referenceSparseBootsTapir(
  queries: readonly number[],
  iterationCount: number
): {positions: number[]; occlusion: number[]; expectedDistance: number[]; validity: number[]} {
  const result = {
    positions: [] as number[],
    occlusion: [] as number[],
    expectedDistance: [] as number[],
    validity: [] as number[]
  };
  const [centerX, centerY] = referenceHeatmapPosition([0, 0, 0, Math.fround(0.1)], 2, 2);
  for (let query = 0; query < queries.length; query += 3) {
    const [seedFrame, seedY, seedX] = queries.slice(query, query + 3);
    const valid =
      Number.isInteger(seedFrame) &&
      seedFrame >= 0 &&
      seedFrame < FRAME_COUNT &&
      seedX >= 0 &&
      seedX < SOURCE_WIDTH &&
      seedY >= 0 &&
      seedY < SOURCE_HEIGHT;
    let points = Array.from({length: FRAME_COUNT}, (_, frame) =>
      frame === seedFrame
        ? [seedX, seedY]
        : [(centerX * SOURCE_WIDTH) / 2, (centerY * SOURCE_HEIGHT) / 2]
    );
    for (let iteration = 0; iteration < iterationCount; iteration++) {
      const correlations = points.map(([x, y]) => {
        const horizontal = x / SOURCE_WIDTH;
        const vertical = y / SOURCE_HEIGHT;
        const high = cellSupport(horizontal * 4 + 1, 4) * cellSupport(vertical * 4, 4);
        const low = cellSupport(horizontal * 2, 2) * cellSupport(vertical * 2, 2);
        const pooled = cellSupport(horizontal - 1, 1) * cellSupport(vertical, 1);
        return (
          Math.fround(0.2) * high * (1 - 0.0625 * iteration) +
          (low + Math.fround(0.3) * pooled) * (1 + 0.125 * iteration)
        );
      });
      const normalized = correlations.map(firstNormalizedChannel);
      points = points.map(([x, y], frame) => {
        const temporalInput = (normalized[frame - 1] ?? 0) - 0.5 * (normalized[frame + 1] ?? 0);
        const hidden = firstNormalizedChannel(correlations[frame] + gelu(temporalInput));
        return [
          x + ((Math.fround(0.2) + Math.fround(0.1) * hidden) * SOURCE_WIDTH) / MODEL_AXIS,
          y + ((Math.fround(0.35) - Math.fround(0.05) * hidden) * SOURCE_HEIGHT) / MODEL_AXIS
        ];
      });
    }
    for (const [x, y] of points) {
      result.positions.push(valid ? x : NaN, valid ? y : NaN);
      result.occlusion.push(valid ? 2 - 0.25 * iterationCount : NaN);
      result.expectedDistance.push(valid ? -1 + 0.5 * iterationCount : NaN);
      result.validity.push(Number(valid));
    }
  }
  return result;
}
