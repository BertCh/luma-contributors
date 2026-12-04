// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  LASColumnLoader,
  LASWriter,
  type LASLoaderOptions,
  type LASMesh
} from '@loaders.gl/pointclouds/las/bundled';
import type {LASPointCloudOptions} from '../../../src/pointcloud-analysis/las-columns/index';

// Synthetic LAS 1.2, format 1. The three binary rational scales make the expected
// offsets from the center exactly representable even at the large eastings/northings.
export const LAS_ORIGIN: [number, number, number] = [800_000, 4_500_000, 120];
export const LAS_SCALE: [number, number, number] = [1 / 1024, 1 / 512, 1 / 256];
export const LAS_LOCAL_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters',
  axisMetersPerUnit: [1, 1, 1]
} as const;
export const LAS_CLOUD_OPTIONS: LASPointCloudOptions = {spatialContext: LAS_LOCAL_CONTEXT};
export const LAS_LOCAL_POSITIONS = [
  -1 / 1024,
  0,
  0,
  1 / 1024,
  0,
  0,
  0,
  -1 / 256,
  0,
  0,
  1 / 256,
  0,
  0,
  0,
  -3 / 256,
  0,
  0,
  3 / 256
] as const;
export const LAS_POSITIONS = [
  799999.9990234375, 4500000, 120, 800000.0009765625, 4500000, 120, 800000, 4499999.99609375, 120,
  800000, 4500000.00390625, 120, 800000, 4500000, 119.98828125, 800000, 4500000, 120.01171875
] as const;
export const LAS_CLASSIFICATIONS = [2, 5, 5, 2, 2, 5] as const;
export const LAS_INTENSITY = [1, 65535, 267, 400, 4096, 0] as const;
export const LAS_RETURN_NUMBER = [1, 3, 2, 1, 2, 1] as const;
export const LAS_NUMBER_OF_RETURNS = [1, 3, 4, 2, 2, 5] as const;
export const LAS_GPS_TIME = [
  350000.125, 350000.125244140625, 350000.12548828125, 350000.125732421875, 350000.1259765625,
  350000.126220703125
] as const;

export function makeLASFixture(): ArrayBuffer {
  return LASWriter.encodeSync(
    {
      schema: {fields: [], metadata: {}},
      topology: 'point-list',
      mode: 0,
      attributes: {
        POSITION: {value: new Float64Array(LAS_POSITIONS), size: 3},
        classification: {value: new Uint8Array(LAS_CLASSIFICATIONS), size: 1},
        intensity: {value: new Uint16Array(LAS_INTENSITY), size: 1},
        returnNumber: {value: new Uint8Array(LAS_RETURN_NUMBER), size: 1},
        numberOfReturns: {value: new Uint8Array(LAS_NUMBER_OF_RETURNS), size: 1},
        gpsTime: {value: new Float64Array(LAS_GPS_TIME), size: 1}
      }
    },
    {las: {version: '1.2', pointDataRecordFormat: 1, scale: LAS_SCALE, offset: LAS_ORIGIN}}
  );
}

export const LAS_LOAD_OPTIONS = {
  las: {
    shape: 'arrow',
    fp64: true,
    columns: ['classification', 'intensity', 'returnNumber', 'numberOfReturns', 'GPS_TIME']
  }
} as const satisfies LASLoaderOptions;

export function loadLASFixture(fp64 = true) {
  return LASColumnLoader.parseSync(makeLASFixture(), {
    las: {...LAS_LOAD_OPTIONS.las, fp64}
  });
}

/** Packed mesh adapter fixture. The installed Arrow 17 converter cannot produce this shape. */
export function makeLASMeshFixture(fp64 = true): LASMesh {
  const {loaderData} = loadLASFixture();
  return {
    loader: 'las',
    loaderData,
    topology: 'point-list',
    mode: 0,
    schema: {fields: [], metadata: {}},
    attributes: {
      POSITION: {
        value: fp64 ? new Float64Array(LAS_POSITIONS) : new Float32Array(LAS_POSITIONS),
        size: 3
      },
      classification: {value: new Uint8Array(LAS_CLASSIFICATIONS), size: 1},
      intensity: {value: new Uint16Array(LAS_INTENSITY), size: 1},
      returnNumber: {value: new Uint8Array(LAS_RETURN_NUMBER), size: 1},
      numberOfReturns: {value: new Uint8Array(LAS_NUMBER_OF_RETURNS), size: 1},
      GPS_TIME: {value: new Float64Array(LAS_GPS_TIME), size: 1}
    }
  };
}

/** Decode the explicitly low-word-first GPU layout, including fractional GPS seconds. */
export function readLASGPSWords(words: ArrayLike<number>): number[] {
  const scratch = new DataView(new ArrayBuffer(words.length * 4));
  for (let word = 0; word < words.length; word++) scratch.setUint32(word * 4, words[word], true);
  return Array.from({length: words.length / 2}, (_, row) => scratch.getFloat64(row * 8, true));
}

/** The south-to-north cells contain the south point, four central points, the north point and none. */
export function getLASSurfaceReference() {
  return {
    terrain: [0, -3 / 256, 0, 0],
    surface: [0, 3 / 256, 0, 0],
    canopy: [0, 6 / 256, 0, 0],
    coverage: [1, 3, 3, 0]
  };
}

/** The six opposite-axis points have zero mean and two equal squared contributions on each axis. */
export function getLASFeatureReference() {
  const varianceX = (1 / 1024) ** 2 / 3;
  const varianceY = (1 / 256) ** 2 / 3;
  const varianceZ = (3 / 256) ** 2 / 3;
  return {
    covariance: [varianceX, 0, 0, varianceY, 0, varianceZ],
    eigenvalues: [varianceZ, varianceY, varianceX],
    normal: [1, 0, 0],
    shapes: [128 / 144, 15 / 144, 1 / 144],
    status: [0]
  };
}
