// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const LAB_LENSES = {
  rgb: {
    name: 'RGB',
    group: 'observation',
    summary: 'Front-to-back scene colour.',
    classes: 'GPUSplatAttributeRaster'
  },
  expected: {
    name: 'Expected depth',
    group: 'observation',
    summary: 'Blending-weighted mean depth.',
    classes: 'GPUSplatDepth'
  },
  median: {
    name: 'Median depth',
    group: 'observation',
    summary: 'First depth where accumulated opacity reaches 50%.',
    classes: 'GPUSplatDepth'
  },
  difference: {
    name: 'Median − expected',
    group: 'observation',
    summary: 'Signed depth difference, revealing overlapping layers.',
    classes: 'GPUSplatDepth'
  },
  'first-surface': {
    name: 'First surface',
    group: 'observation',
    summary: 'Depth where opacity reaches the selected threshold.',
    classes: 'GPUSplatDepth'
  },
  normals: {
    name: 'Normals',
    group: 'normals',
    summary: 'Blended shortest axes, oriented towards the camera.',
    classes: 'GPUSplatNormals'
  },
  ambiguity: {
    name: 'Depth ambiguity',
    group: 'observation',
    summary: 'Depth standard deviation with opacity as brightness.',
    classes: 'GPUSplatDepthVariance · GPUSplatCoverage'
  },
  anisotropy: {
    name: 'Anisotropy',
    group: 'anisotropy',
    summary: 'Blended linearity, from flat discs to elongated needles.',
    classes: 'GPUSplatShapeStatistics · GPUSplatAttributeRaster'
  },
  points: {
    name: 'Point cloud',
    group: 'points',
    summary: 'Coloured points unprojected from expected depth.',
    classes: 'GPUSplatDepthToPointCloud'
  },
  elevation: {
    name: 'Orthographic elevation',
    group: 'elevation',
    summary: 'North-up surface elevation with terrain hillshade.',
    classes: 'GPUSplatToDSM · GPUTerrainDerivatives'
  },
  section: {
    name: 'Cross section',
    group: 'section',
    summary: 'Vertical Gaussian occupancy with a nadir surface profile.',
    classes: 'GPUSplatCrossSection · GPUSplatElevationProfile'
  },
  viewshed: {
    name: 'Viewshed',
    group: 'viewshed',
    summary: 'Ground visibility from a movable observer.',
    classes: 'GPUSplatViewshed'
  },
  lidar: {
    name: 'Synthetic LiDAR',
    group: 'lidar',
    summary:
      'First returns of a spinning multi-beam scanner, coloured by range over terrain relief.',
    classes: 'GPUSplatRayGrid · GPUSplatSimulateLiDAR · GPUSplatToDSM · GPUTerrainDerivatives'
  }
} as const;

export type LabLensId = keyof typeof LAB_LENSES;
export type LabGroup = (typeof LAB_LENSES)[LabLensId]['group'];
export const LAB_LENS_IDS = Object.keys(LAB_LENSES) as LabLensId[];

export function isLabLensId(value: string): value is LabLensId {
  return Object.hasOwn(LAB_LENSES, value);
}
