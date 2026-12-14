// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {lazyEngine} from '../gpu/lazy-engine';
import bandMath from './band-math';
import cloudHeights from './cloud-heights';
import cloudSurfaces from './cloud-surfaces';
import getisOrd from './getis-ord';
import globalSpatial from './global-spatial';
import idwSurface from './idw-surface';
import localMoran from './local-moran';
import networkReachability from './network-reachability';
import rateClusters from './rate-clusters';

export const cpuEngines: Record<string, ToolImplementation | undefined> = {
  'band-math': bandMath,
  'cloud-heights': cloudHeights,
  'cloud-surfaces': cloudSurfaces,
  'getis-ord': getisOrd,
  'global-spatial': globalSpatial,
  'idw-surface': idwSurface,
  'kriging-with-diagnostics': lazyEngine(() => import('./kriging-with-diagnostics'), {
    difference:
      'CPU evaluates great-circle distances and solves in float64. Borderline radius matches, closest-site ties, and ill-conditioned solves can round differently.'
  }),
  'local-moran': localMoran,
  'network-reachability': networkReachability,
  'rate-clusters': rateClusters,
  'terrain-derivatives': lazyEngine(() => import('./terrain-derivatives'), {
    difference:
      'CPU uses float64 Horn gradients, WGS84 scaling, and illumination before storing float32 raster bands. Rounding may differ from WebGPU.'
  })
};
