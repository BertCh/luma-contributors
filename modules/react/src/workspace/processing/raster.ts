// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import type {MapDataset} from '../session';
import {contourTool} from './raster-contours';
import {drainageTool, reachTool} from './raster-flow';
import {bandTool, terrainTool} from './raster-gpu';
import {gridPolygon} from './raster-grid';
import {fillTool, focalTool, patchTool, rasterizeTool} from './raster-local';
import {changeTool, zonesTool} from './raster-zones';
import type {ProcessingTool} from './types';

export const rasterTools: ProcessingTool[] = [
  rasterizeTool,
  fillTool,
  focalTool,
  patchTool,
  zonesTool,
  changeTool,
  terrainTool,
  drainageTool,
  reachTool,
  contourTool,
  bandTool
];

const WIDTH = 52;
const HEIGHT = 40;

/** Synthetic landscape with a winding valley, two ridges and a compact town. */
export const rasterSample: MapDataset = {
  name: 'Valley terrain',
  source:
    'Synthetic elevation, reflectance and population for exploring terrain and raster tools. No observed values.',
  style: {
    field: 'Elevation (m)',
    palette: 'Viridis',
    outline: false,
    classes: 9,
    opacity: 0.95
  },
  get features() {
    return Array.from({length: WIDTH * HEIGHT}, (_, index): MapFeature => {
      const row = Math.floor(index / WIDTH);
      const column = index % WIDTH;
      const valley = column - 25 - 5 * Math.sin(row / 5);
      const ridge = Math.abs(valley) * (1 + 0.15 * Math.sin(row / 3 + column / 4));
      const elevation = 540 + (HEIGHT - row) * 5 + ridge * 13;
      const development = Math.exp(-(((column - 21) / 5) ** 2 + ((row - 29) / 6) ** 2));
      const forest = Math.max(0, Math.min(1, 1 - development - Math.abs(12 - ridge) / 15));
      const river = Math.abs(valley) < 1;
      return {
        type: 'Feature',
        id: index,
        geometry: gridPolygon([-105.7, 39.55, -105.44, 39.71], WIDTH, HEIGHT, index),
        properties: {
          name: 'Cell ' + (row + 1) + ', ' + (column + 1),
          'Elevation (m)': Math.round(elevation * 10) / 10,
          'Earlier elevation (m)':
            Math.round((elevation + 5 * development - (river ? 2 : 0)) * 10) / 10,
          'Near infrared': river ? 0.04 : 0.2 + 0.35 * forest,
          Red: river ? 0.08 : 0.25 - 0.18 * forest,
          Green: river ? 0.15 : 0.15 + 0.05 * forest,
          Population: river ? 0 : Math.round(225 * development),
          'Land cover': river ? 1 : development > 0.4 ? 2 : forest > 0.5 ? 3 : 4,
          'Elevation with gaps':
            (column - 13) ** 2 + (row - 15) ** 2 < 20 || index % 37 === 0
              ? null
              : Math.round(elevation * 10) / 10
        }
      };
    });
  }
};
