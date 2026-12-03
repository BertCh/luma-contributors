// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';
import type {RunLegendItem} from '../../legend';

export const parameters: GpuSceneParameter[] = [
  {id: 'nearRadius', label: 'nearRadius', min: 40, max: 150, step: 5, default: 90, unit: 'm'},
  {id: 'objectMargin', label: 'objectMargin', min: 0.05, max: 0.55, step: 0.05, default: 0.25}
];

// Indexed by GPU_DEPTH_TERRAIN_PIXEL_CLASS.
const CLASS_COLORS = [
  {label: 'Sky', color: [125, 180, 220]},
  {label: 'Terrain', color: [68, 142, 109]},
  {label: 'Object', color: [231, 140, 57]},
  {label: 'Far', color: [133, 108, 178]},
  {label: 'Unknown', color: [134, 137, 146]}
] as const;

export const categories = CLASS_COLORS.map(
  ({color: [red, green, blue]}) => [red / 255, green / 255, blue / 255] as const
);

export const legend: RunLegendItem[] = CLASS_COLORS.map(({label, color}) => ({
  label,
  color: `rgb(${color.join(', ')})`
}));
