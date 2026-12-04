// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ProjectionBounds} from '@luma.gl/graph/gpu-project';
import type {
  GPULocalFrameExtent,
  GPULocalFrameObjective
} from '../../../src/gpu-spatial-analysis/geometry-measures/local-frame-recipe/local-frame-selection';

type Coordinate = readonly [number, number];

type LocalFrameOracleRow = {
  input: Coordinate;
  projected: Coordinate;
  inverse: Coordinate | null;
  forwardValid: boolean;
};

type LocalFrameOracleScene = {
  name: string;
  objective: GPULocalFrameObjective;
  extent: GPULocalFrameExtent;
  origin: Coordinate;
  planarBounds: ProjectionBounds;
  rows: readonly LocalFrameOracleRow[];
  sphericalDistance: number;
  wgs84Distance: number;
  arealScale?: number;
};

export const PLANAR_SCALE = [0.5, 0.75] as const;
export const PLANAR_TRANSLATION = [120, -80] as const;

// Original synthetic coordinates. Generated with pyproj 3.8.0 / PROJ 9.8.1.
// pyproj.Proj uses +proj=aeqd +R=6371008.8 or +proj=laea +ellps=WGS84, plus
// +lat_0/+lon_0 from origin and +units=m. Inverse uses inverse=True on independently
// scaled and translated X/Y and unwraps longitude to the branch nearest the midpoint.
// Distances are pyproj.Geod(a=6371008.8, f=0) and pyproj.Geod(ellps='WGS84').inv
// on input rows 0 and 1, using their original binary64 degree coordinates.
export const LOCAL_FRAME_ORACLES: readonly LocalFrameOracleScene[] = [
  {
    name: 'dateline',
    objective: 'distance',
    extent: [179, 19, -179, 21],
    origin: [180, 20],
    planarBounds: [-60000, -80000, 40000, 80000],
    rows: [
      {
        input: [179.25, 19.5],
        projected: [-78613.56359929602, -55422.9663006898],
        inverse: [179.6258535787815, 19.625066838999714],
        forwardValid: true
      },
      {
        input: [-179.5, 20.75],
        projected: [51992.62212519381, 83474.83175467039],
        inverse: [180.25084659417664, 20.562132737392492],
        forwardValid: true
      },
      {
        input: [180, 20],
        projected: [0, 0],
        inverse: [180.001148438841, 19.999280540009906],
        forwardValid: true
      },
      {
        input: [-180, 20],
        projected: [0, 0],
        inverse: [180.001148438841, 19.999280540009906],
        forwardValid: true
      },
      {
        input: [178.9, 20],
        projected: [-114937.29000608374, 377.36883815966104],
        inverse: null,
        forwardValid: false
      },
      {
        input: [-179.1, 20.8],
        projected: [93555.78682097196, 89210.59450867756],
        inverse: null,
        forwardValid: true
      }
    ],
    sphericalDistance: 190657.97331940613,
    wgs84Distance: 190348.42239117756
  },
  {
    name: 'high latitude',
    objective: 'distance',
    extent: [26, 88.5, 44, 89.5],
    origin: [35, 89],
    planarBounds: [-16000, -41000, 16000, 41000],
    rows: [
      {
        input: [28, 88.57],
        projected: [-19376.509219265765, -46628.99866842402],
        inverse: [31.256425537922215, 88.68196087156463],
        forwardValid: true
      },
      {
        input: [43, 89.4],
        projected: [9285.129700099216, 45127.23909307263],
        inverse: [38.519801705526966, 89.30234353689164],
        forwardValid: true
      },
      {
        input: [35, 89],
        projected: [0, 0],
        inverse: [35.06179137721399, 88.99927996186773],
        forwardValid: true
      },
      {
        input: [37, 89.15],
        projected: [3298.4374338201387, 16736.828582598053],
        inverse: [36.02673606801022, 89.1120262792866],
        forwardValid: true
      },
      {
        input: [37, 88.25],
        projected: [6790.280387431383, -83277.8124678278],
        inverse: null,
        forwardValid: false
      }
    ],
    sphericalDistance: 96128.53433423801,
    wgs84Distance: 96559.52714894612
  },
  {
    name: 'small area',
    objective: 'area',
    extent: [8.53, 47.37, 8.55, 47.39],
    origin: [8.54, 47.38],
    planarBounds: [-1200, -1200, 1200, 1200],
    rows: [
      {
        input: [8.534, 47.376],
        projected: [-453.1247135389285, -444.69545887851945],
        inverse: [8.538588959046866, 47.376280543410004],
        forwardValid: true
      },
      {
        input: [8.542, 47.384],
        projected: [151.01874871491637, 444.7150743037643],
        inverse: [8.54258912254413, 47.3822804192263],
        forwardValid: true
      },
      {
        input: [8.54, 47.38],
        projected: [0, 1.3774926480285417e-10],
        inverse: [8.54158906497509, 47.3792804237804],
        forwardValid: true
      },
      {
        input: [8.545, 47.375],
        projected: [377.611059764113, -555.8789492735561],
        inverse: [8.5440889774741, 47.37553044353462],
        forwardValid: true
      },
      {
        input: [8.54, 47.405],
        projected: [0, 2779.4616553882483],
        inverse: null,
        forwardValid: false
      }
    ],
    sphericalDistance: 1074.3112045827927,
    wgs84Distance: 1075.1931749553694,
    // pyproj.Proj.get_factors at input row 0, via numerical derivatives.
    arealScale: 0.9999999999338962
  }
];
