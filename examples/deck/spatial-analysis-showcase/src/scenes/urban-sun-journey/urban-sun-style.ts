// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Color} from '@deck.gl/core';
import type {UrbanSunPosition} from './urban-sun-data';

const METERS_PER_DEGREE = 111320;
export type UrbanSunDisplayOptions = {
  view: 'shadowHours' | 'insolation' | 'skyViewFactor' | 'firstSunVisibility';
};

export const URBAN_SUN_DISPLAY = {
  shadowHours: {title: 'Daylight in shadow', unit: 'h', maximum: 2.75},
  insolation: {title: 'Solar irradiation', unit: 'Wh/m²', maximum: 2400},
  skyViewFactor: {title: 'Visible sky fraction', unit: '', maximum: 1},
  firstSunVisibility: {title: 'Direct sun at 08:00', unit: '', maximum: 1}
} satisfies Record<UrbanSunDisplayOptions['view'], {title: string; unit: string; maximum: number}>;

export const URBAN_SUN_COLORS = {
  low: [36, 52, 99],
  high: [249, 192, 91],
  roof: [37, 37, 49],
  street: [255, 251, 243],
  canopy: [46, 105, 69],
  missing: [160, 160, 163]
} satisfies Record<string, [number, number, number]>;

/** Only the map presentation uses longitude and latitude. Compute stays in local metres. */
export function projectUrbanSunPosition([east, north]: UrbanSunPosition): [number, number] {
  return [east / METERS_PER_DEGREE, north / METERS_PER_DEGREE];
}

export function getUrbanSunRamp(view: UrbanSunDisplayOptions['view']) {
  const {low, high} = URBAN_SUN_COLORS;
  return view === 'shadowHours' ? [high, low] : [low, high];
}

export function getUrbanSunValueColor(
  view: UrbanSunDisplayOptions['view'],
  value: number,
  alpha = 255
): Color {
  if (!Number.isFinite(value)) return URBAN_SUN_COLORS.missing;
  const fraction = Math.max(0, Math.min(1, value / URBAN_SUN_DISPLAY[view].maximum));
  const [low, high] = getUrbanSunRamp(view);
  return [
    Math.round(low[0] + (high[0] - low[0]) * fraction),
    Math.round(low[1] + (high[1] - low[1]) * fraction),
    Math.round(low[2] + (high[2] - low[2]) * fraction),
    alpha
  ];
}
