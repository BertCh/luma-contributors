// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ground} from '../../cartography/grounds';
import {defineScene} from '../scene';

export type LidarJourneyViewOptions = {view: 'returns' | 'ground' | 'canopy' | 'crowns' | 'roofs'};

export default defineScene<LidarJourneyViewOptions>({
  id: 'lidar-journey',
  title: 'What can LiDAR tell us about trees and roofs?',
  chapter: 'terrain',
  order: 8.5,
  summary:
    'Find terrain, measure canopy, trace candidate crowns, and outline roof planes from a bounded LiDAR plot.',
  contributors: [
    'GPUPointCloudGround',
    'GPUPointCloudSurfaces',
    'GPUPointCloudHeight',
    'GPUPointCloudPlotMetrics',
    'addPointCloudTreeCrownsRecipe',
    'GPUPointCloudPlaneSegmentation',
    'GPUGroupConvexHull'
  ],
  datasets: [{id: 'lidar-ground', role: 'USGS 3DEP King County 2021 tile 2282, 180 m sample'}],
  initialView: {longitude: -122.33976786609728, latitude: 47.595888866686835, zoom: 17.8},
  basemap: ground('paperSheet', {labels: 'none'}),
  furniture: {title: true, credit: true, scaleBar: true},
  options: [
    {
      id: 'view',
      kind: 'select',
      label: 'Map shows',
      apply: 'param',
      default: 'roofs',
      options: [
        {value: 'returns', label: 'LAS returns'},
        {value: 'ground', label: 'Ground classification'},
        {value: 'canopy', label: 'Canopy cover'},
        {value: 'crowns', label: 'Crown candidates'},
        {value: 'roofs', label: 'Roof candidates'}
      ]
    },
    {id: 'downloadArrow', kind: 'button', label: 'Download roof table as Arrow'},
    {id: 'downloadParquet', kind: 'button', label: 'Download roof polygons as GeoParquet'}
  ],
  readouts: [
    {id: 'rows', label: 'Admitted returns'},
    {id: 'ground', label: 'Supported ground returns'},
    {id: 'metrics', label: 'Measured cells'},
    {id: 'trees', label: 'Crown candidates'},
    {id: 'roofs', label: 'Footprints'}
  ],
  story: [
    {
      id: 'returns',
      title: 'Start with measured returns',
      options: {view: 'returns'},
      readouts: ['rows'],
      controls: ['view'],
      body: 'Hover a return to see its original classification and source row. The public plot keeps one original return per occupied 0.5 m sampling cell and retains finite returns in LAS classes 1–6.',
      caveat:
        'Point density describes this sampled plot. The original acquisition included many more returns.',
      textAlternative: 'Brown and green points show the retained returns of the LiDAR plot.'
    },
    {
      id: 'ground',
      title: 'Separate ground from objects',
      options: {view: 'ground'},
      readouts: ['ground'],
      controls: ['view'],
      body: 'Source class-2 cell minima seed a 3×3 morphological opening. Returns at most 0.3 m above the opening establish local terrain when the window has full support. Gray marks a return without full window support.',
      textAlternative:
        'Green points show accepted ground and gray points show incomplete ground support.'
    },
    {
      id: 'canopy',
      title: 'Measure height above the ground',
      options: {view: 'canopy'},
      readouts: ['metrics'],
      controls: ['view'],
      body: 'Each supported cell measures the fraction of admitted returns strictly above two metres. Hover a cell for point density and the 50th and 95th height percentiles. Known buildings are excluded from these metrics.',
      textAlternative: 'Cells range from purple at low cover to yellow at high cover.'
    },
    {
      id: 'crowns',
      title: 'Trace candidate crowns',
      options: {view: 'crowns'},
      readouts: ['trees'],
      controls: ['view'],
      body: 'The tree recipe smooths canopy heights, finds local summits, and labels neighbouring canopy cells by summit. Marker IDs connect the summit table, its cells, and assigned source returns.',
      caveat:
        'Unclassified roof returns may still contribute to the canopy and crown estimates on the public plot.',
      textAlternative: 'Coloured cells show crown candidates and dots mark their summits.'
    },
    {
      id: 'roofs',
      title: 'Outline the returns that fit',
      options: {view: 'roofs'},
      readouts: ['roofs'],
      controls: ['view', 'downloadArrow', 'downloadParquet'],
      body: 'Within each search window, a seeded plane fit admits elevated returns that lie within 0.15 m of its plane. The footprint is the convex hull of the inliers projected onto the ground. The downloads contain the same polygons, plane measurements, and source lineage.',
      caveat:
        'The public windows search unclassified returns. Convex hulls can bridge gaps, and a fitted plane is a candidate roof.',
      textAlternative:
        'Thin outlines show the search areas and orange polygons show supported plane footprints.'
    }
  ],
  legends: ({view}) =>
    view === 'canopy'
      ? [
          {
            kind: 'ramp',
            title: 'Share above 2 m',
            ramp: 'viridis',
            extent: [0, 100],
            unit: '%'
          }
        ]
      : [],
  create: async context =>
    (await import('./lidar-journey.display')).createLidarJourneyScene(context)
});
