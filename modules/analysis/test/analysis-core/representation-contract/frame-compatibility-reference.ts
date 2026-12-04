// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPURepresentationDescriptor,
  GPURepresentationFrame
} from '../../../src/analysis-core/representation-contract/representation-descriptor';

export const POINT_CLOUD_FRAME = {
  id: 'survey',
  axes: ['east', 'north', 'up'],
  units: ['meters', 'meters', 'meters'],
  origin: [500_000, 4_100_000, 120],
  coordinateReferenceSystem: {authority: 'epsg:32633'},
  verticalDatum: 'EPSG:5703',
  epoch: 2020.25
} as const satisfies GPURepresentationFrame;

export const VECTOR_FRAME = {
  id: 'survey',
  axes: ['east', 'north'],
  units: ['meters', 'meters'],
  origin: [500_000, 4_100_000],
  coordinateReferenceSystem: {authority: 'urn:ogc:def:crs:EPSG::32633'},
  epoch: 2020.25
} as const satisfies GPURepresentationFrame;

/** Two XYZ point rows and two aligned positions on a vector feature. */
export const POINT_CLOUD_POSITIONS = [
  [1, 2, 45],
  [-2, 3, 7]
] as const;
export const VECTOR_POSITIONS = [
  [4, 6],
  [10, 8]
] as const;

export const SURVEY_POINT_XY_DESCRIPTOR = {
  kind: 'point-cloud',
  frame: POINT_CLOUD_FRAME,
  fields: {
    positions: {
      format: 'float32x2',
      byteStride: 8,
      rowDomain: 'points',
      unit: 'meters',
      empty: {kind: 'none'}
    }
  }
} as const satisfies GPURepresentationDescriptor;

export const SURVEY_MESH_DESCRIPTOR = {
  kind: 'mesh',
  frame: POINT_CLOUD_FRAME,
  fields: {
    positions: {
      format: 'float32x3',
      byteStride: 12,
      rowDomain: 'vertices',
      unit: 'meters',
      empty: {kind: 'none'}
    },
    indices: {
      format: 'uint32',
      byteStride: 4,
      rowDomain: 'face-corners',
      unit: 'index',
      empty: {kind: 'none'}
    }
  }
} as const satisfies GPURepresentationDescriptor;

/** World-coordinate distances between the cloud's XY positions and the feature positions. */
export function getSurveyDistancesOnCPU(
  vectorOrigin: readonly [number, number] = VECTOR_FRAME.origin
): number[] {
  const [cloudEasting, cloudNorthing] = POINT_CLOUD_FRAME.origin;
  const [vectorEasting, vectorNorthing] = vectorOrigin;
  return POINT_CLOUD_POSITIONS.map(([pointEasting, pointNorthing], row) => {
    const [featureEasting, featureNorthing] = VECTOR_POSITIONS[row];
    return Math.hypot(
      vectorEasting + featureEasting - (cloudEasting + pointEasting),
      vectorNorthing + featureNorthing - (cloudNorthing + pointNorthing)
    );
  });
}
