// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUImageHeightSurface,
  type GPUImageHeightSurfaceProps
} from '../../../src/raster-analysis/image-height-surface/gpu-image-height-surface';
import {
  getGPUImageHeightSurfaceBandParameterValues,
  getGPUImageHeightSurfaceParameterValues,
  GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT,
  GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH
} from '../../../src/raster-analysis/image-height-surface/image-height-surface-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeNadirReference,
  computeObliqueReference,
  HEIGHT_SURFACE_TEST_ANCHORS,
  HEIGHT_SURFACE_TEST_CAMERA,
  HEIGHT_SURFACE_TEST_DEPTH,
  HEIGHT_SURFACE_TEST_GRID,
  HEIGHT_SURFACE_TEST_IMAGE,
  HEIGHT_SURFACE_TEST_INVERSE,
  UPHILL_HEIGHT_SURFACE_ANCHORS,
  UPHILL_HEIGHT_SURFACE_PREDICTIONS,
  UPHILL_HEIGHT_SURFACE_SCENE
} from './image-height-surface-reference';

it('checks the oracle against a ground plane, two colliding heights, and nodata', () => {
  const direct = computeObliqueReference({predictions: HEIGHT_SURFACE_TEST_DEPTH});
  const fitted = computeObliqueReference({
    predictions: HEIGHT_SURFACE_TEST_INVERSE,
    anchors: HEIGHT_SURFACE_TEST_ANCHORS
  });
  for (const result of [direct, fitted]) {
    expect(result.complete).toBe(1);
    expect(result.approximation).toBe(1);
    expect(result.validity).toEqual([0, 1, 0, 0, 0, 1, 1, 0, 1, 0]);
    // Pixel 0 contributes 5.7 m. Later pixel 5 contributes about 5.66016 m to the same cell.
    expect(result.heights[1]).toBeCloseTo(5.7, 5);
    expect(result.heights[5]).toBeCloseTo(0, 5);
    expect(result.heights[6]).toBeCloseTo(0, 5);
    expect(result.heights[8]).toBe(0);
    expect(result.heights[2]).toBeNaN(); // DEM hole.
    expect(result.heights[7]).toBeNaN(); // Image hole.
  }

  const invalidFit = computeObliqueReference({
    predictions: HEIGHT_SURFACE_TEST_INVERSE,
    anchors: [1, 6, 1, 6]
  });
  expect(invalidFit.complete).toBe(0);
  expect(invalidFit.validity).toEqual(new Array(10).fill(0));
  expect(invalidFit.heights.every(Number.isNaN)).toBe(true);
  const clipped = computeObliqueReference({predictions: HEIGHT_SURFACE_TEST_DEPTH, near: 3});
  expect(clipped.complete).toBe(1);
  expect(clipped.heights[1]).toBeNaN(); // Both building returns are in front of the near plane.

  const nadir = computeNadirReference(
    [0, 1, -501, 4, NaN, Infinity, -999, 5],
    [1, 1, 1, 0, 1, 1, 1, 7],
    2,
    3,
    -999
  );
  expect(nadir.heights).toEqual([3, 5, 0, NaN, NaN, NaN, NaN, 13]);
  expect(nadir.validity).toEqual([1, 1, 1, 0, 0, 0, 0, 1]);
  expect(computeNadirReference(Float32Array.of(0.1), [1], 1, 0, 0.1).heights).toEqual([NaN]);
  expect(computeNadirReference([3], [1], 1, 0, NaN, 2)).toEqual({
    heights: [NaN],
    validity: [0],
    complete: 0,
    approximation: 0
  });
  const uncertified = computeObliqueReference({
    predictions: HEIGHT_SURFACE_TEST_DEPTH,
    complete: 2
  });
  expect(uncertified.complete).toBe(0);
  expect(uncertified.approximation).toBe(0);
  expect(uncertified.heights.every(Number.isNaN)).toBe(true);
});

it('agrees with the hand-derived fit on three noncollinear uphill controls', () => {
  const scene = UPHILL_HEIGHT_SURFACE_SCENE;
  const anchors = UPHILL_HEIGHT_SURFACE_ANCHORS;
  const predictions = UPHILL_HEIGHT_SURFACE_PREDICTIONS;
  const firstPair = computeObliqueReference({scene, predictions, anchors: anchors.slice(0, 4)});
  expect(firstPair.complete).toBe(1);
  expect(firstPair.heights[4]).toBe(2);
  // The three implied inverse depths are 1/20, 1/10, 1/8. At the mean predictor (0)
  // the least-squares inverse depth is their mean, 11/120. Height is 100 + 60/11 - 103.
  const expected = computeObliqueReference({scene, predictions, anchors});
  expect(expected.complete).toBe(1);
  expect(expected.heights[4]).toBeCloseTo(27 / 11, 12);
  const shifted = computeObliqueReference({
    scene,
    predictions: predictions.map(value => value + 65537),
    anchors
  });
  expect(shifted).toEqual(expected);
});

it('packs the local image rays and the half-cell shift for a point grid', () => {
  const packed = getGPUImageHeightSurfaceParameterValues(
    HEIGHT_SURFACE_TEST_CAMERA,
    HEIGHT_SURFACE_TEST_GRID
  );
  expect(Array.from(packed)).toEqual(
    Array.from(Float32Array.of(2.2, 0.32, 20, 0, 0.15, -0.8, 0.25, 0, 0, 0, 0.1, 0.3, 2, 1, 1, 14))
  );
  const point = getGPUImageHeightSurfaceParameterValues(HEIGHT_SURFACE_TEST_CAMERA, {
    ...HEIGHT_SURFACE_TEST_GRID,
    pixelInterpretation: 'point'
  });
  expect(Array.from(point.slice(0, 2))).toEqual(Array.from(Float32Array.of(2.7, 0.82)));
  expect(() =>
    getGPUImageHeightSurfaceParameterValues(
      {...HEIGHT_SURFACE_TEST_CAMERA, focalLength: [0, 2]},
      HEIGHT_SURFACE_TEST_GRID
    )
  ).toThrow(/^gpu-image-height-surface camera.focalLength\[0\] must be positive/);
  expect(() =>
    getGPUImageHeightSurfaceParameterValues(
      {...HEIGHT_SURFACE_TEST_CAMERA, near: 0},
      HEIGHT_SURFACE_TEST_GRID
    )
  ).toThrow(/^gpu-image-height-surface camera.near must be positive/);
});

it('shares the splat rotation correction while localizing the raw translation in float64', () => {
  const camera = {
    ...HEIGHT_SURFACE_TEST_CAMERA,
    focalLength: [1, 1] as const,
    viewMatrix: [1.00004, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, -10000, 0, 20, 1]
  };
  const grid = {
    ...HEIGHT_SURFACE_TEST_GRID,
    affine: [0.25, 0, 0, 0, 0.25, 0] as const
  };
  const packed = getGPUImageHeightSurfaceParameterValues(camera, grid);
  expect(packed[0]).toBe(40000);
  expect(packed[6]).toBe(4);
  const local = getGPUImageHeightSurfaceParameterValues(
    {...camera, viewMatrix: [...camera.viewMatrix.slice(0, 12), -10000.123456, 0, 20, 1]},
    {...grid, affine: [0.25, 0, 10000, 0, 0.25, 0]}
  );
  expect(local[0]).toBeCloseTo(0.493824, 6);
});

it('rejects malformed grids, band and output ports, certificates, aliases and calibration topology', () => {
  const context = createKernelAuditContext('height-surface-construction');
  const {view, device} = context;
  try {
    const band = (length: number) => ({
      id: 'source',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: view('float32', length)},
      validity: view('uint32', length)
    });
    const nadir = {
      mode: 'nadir',
      grid: HEIGHT_SURFACE_TEST_GRID,
      prediction: band(10),
      output: {
        heights: view('float32', 10),
        validity: view('uint32', 10),
        status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
      }
    } satisfies GPUImageHeightSurfaceProps;
    const oblique = {
      mode: 'oblique',
      depthKind: 'relative-inverse-z',
      grid: nadir.grid,
      output: nadir.output,
      depth: band(8),
      terrain: band(10),
      imageGrid: HEIGHT_SURFACE_TEST_IMAGE,
      anchors: view('uint32x2', 2),
      parameters: view('float32', GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH)
    } satisfies GPUImageHeightSurfaceProps;
    const refusal = (props: GPUImageHeightSurfaceProps, message: RegExp) =>
      expect(() => new GPUImageHeightSurface(props)).toThrow(
        new RegExp(`^gpu-image-height-surface ${message.source}`)
      );
    refusal({...nadir, mode: 'other'} as unknown as GPUImageHeightSurfaceProps, /mode must be/);
    refusal(
      {...nadir, grid: {...nadir.grid, width: 0}},
      /grid dimensions must be positive integers/
    );
    refusal(
      {...nadir, grid: {...nadir.grid, affine: [0, 0, 0, 0, 0, 0]}},
      /grid.affine must have a finite nonzero determinant/
    );
    refusal(
      {...nadir, grid: {...nadir.grid, affine: [1e-40, 0, 0, 0, 1, 0]}},
      /grid.affine inverse must be finite and nonsingular in float32/
    );
    refusal(
      {
        ...nadir,
        grid: {...nadir.grid, pixelInterpretation: 'invalid'}
      } as unknown as GPUImageHeightSurfaceProps,
      /grid.pixelInterpretation must be 'area' or 'point'/
    );
    refusal(
      {...nadir, prediction: {...nadir.prediction, id: ''}},
      /prediction.id must be nonempty/
    );
    refusal({...nadir, prediction: band(9)}, /prediction.storage.values must have 10 rows/);
    const beforeMalformedBand = getAuditResourceCounts(context);
    for (const property of ['scale', 'offset', 'noDataValue'] as const) {
      for (const value of [null, 2]) {
        refusal(
          {
            ...nadir,
            prediction: {...nadir.prediction, [property]: value}
          } as unknown as GPUImageHeightSurfaceProps,
          new RegExp(`prediction\\.${property} must be supplied through prediction\\.calibration`)
        );
      }
    }
    expect(getAuditResourceCounts(context)).toEqual(beforeMalformedBand);
    expect(() => new GPUImageHeightSurface(nadir).getCommandNodes(context.graph)).not.toThrow();
    expect(() => getGPUImageHeightSurfaceBandParameterValues({scale: Infinity})).toThrow(
      /^gpu-image-height-surface calibration.scale must be a finite number/
    );
    refusal(
      {...nadir, prediction: {...nadir.prediction, calibration: view('float32', 2)}},
      /prediction.calibration must have 3 rows/
    );
    refusal(
      {...nadir, prediction: {...nadir.prediction, validity: view('uint32', 9)}},
      /prediction.validity must have 10 rows/
    );
    refusal(
      {...nadir, output: {...nadir.output, heights: view('float32', 9)}},
      /output.heights must have 10 rows/
    );
    refusal(
      {...nadir, output: {...nadir.output, validity: view('uint32', 1)}},
      /output.validity must have 10 rows/
    );
    refusal(
      {
        ...nadir,
        output: {...nadir.output, status: {...nadir.output.status, complete: view('uint32', 2)}}
      },
      /output.status.complete must have 1 rows/
    );
    const unsupportedStatus = {...nadir.output.status, overflow: view('uint32', 1)};
    refusal(
      {...nadir, output: {...nadir.output, status: unsupportedStatus}},
      /output.status.overflow has no writer/
    );
    refusal({...nadir, inputComplete: view('uint32', 2)}, /inputComplete must have 1 rows/);
    refusal(
      {...nadir, output: {...nadir.output, heights: nadir.prediction.storage.values}},
      /.*logical byte ranges must not overlap/
    );
    refusal(
      {...oblique, imageGrid: {...oblique.imageGrid, width: 2 ** 23 + 1}},
      /imageGrid.width must be an integer in \[1, 8388608\]/
    );
    refusal({...oblique, depth: band(7)}, /depth.storage.values must have 8 rows/);
    refusal({...oblique, terrain: band(2)}, /terrain.storage.values must have 10 rows/);
    refusal({...oblique, parameters: view('float32', 1)}, /parameters must have 16 rows/);
    refusal(
      {...oblique, anchors: undefined} as unknown as GPUImageHeightSurfaceProps,
      /anchors must supply 2 to 32 packed uint32x2 rows/
    );
    refusal(
      {...oblique, anchors: view('uint32x2', 1)},
      /anchors.length must be an integer in \[2, 32\]/
    );
    refusal(
      {
        ...oblique,
        anchors: view('uint32x2', GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT + 1)
      },
      /anchors.length must be an integer in \[2, 32\]/
    );
    refusal(
      {...oblique, anchors: view('uint32', 2) as unknown as GraphDataView<'uint32x2'>},
      /anchors must be packed/
    );
    refusal(
      {...oblique, depthKind: 'metric-z'} as unknown as GPUImageHeightSurfaceProps,
      /anchors are supported only/
    );
    refusal(
      {
        ...oblique,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
      },
      /spatialContext does not support longitude-latitude/
    );
    refusal(
      {
        ...oblique,
        spatialContext: {coordinateSpace: 'planar', metric: 'native'}
      },
      /spatialContext.units must be 'meters'/
    );
    refusal(
      {
        ...oblique,
        grid: {
          ...oblique.grid,
          affine: [0.0001, 0, 0, 0, 0.0001, 0],
          coordinateReferenceSystem: {authority: 'EPSG:4326'}
        }
      },
      /grid.coordinateReferenceSystem must identify planar linear coordinates/
    );
    const projectedGrid = {
      ...oblique.grid,
      coordinateReferenceSystem: {authority: 'EPSG:32632'}
    };
    const frame = {kind: 'crs' as const, id: 'test-frame', crs: 'EPSG:32631'};
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters',
      frame
    } as const;
    refusal(
      {
        ...oblique,
        grid: projectedGrid,
        spatialContext
      },
      /grid.coordinateReferenceSystem authority must match spatialContext.frame.crs/
    );
    expect(
      () =>
        new GPUImageHeightSurface({
          ...oblique,
          grid: projectedGrid,
          spatialContext: {...spatialContext, frame: {...frame, crs: 'EPSG:32632'}}
        })
    ).not.toThrow();
    const foot = {unit: {type: 'LinearUnit', conversion_factor: 0.3048}};
    refusal(
      {
        ...oblique,
        grid: {
          ...oblique.grid,
          coordinateReferenceSystem: {
            projectionJson: {type: 'EngineeringCRS', coordinate_system: {axis: [foot, foot]}}
          }
        }
      },
      /grid.coordinateReferenceSystem horizontal units must agree with spatialContext/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots ports and emits separate initialization, atomic maximum and publication kernels', () => {
  const {view, graph, device} = createKernelAuditContext('height-surface-wgsl');
  try {
    const props = {
      mode: 'oblique' as const,
      depthKind: 'relative-inverse-z' as const,
      grid: {...HEIGHT_SURFACE_TEST_GRID},
      imageGrid: {...HEIGHT_SURFACE_TEST_IMAGE},
      depth: {
        id: 'depth',
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: view('float32', 8)},
        validity: view('uint32', 8)
      },
      terrain: {
        id: 'terrain',
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: view('float32', 10)},
        validity: view('uint32', 10)
      },
      anchors: view('uint32x2', GPU_IMAGE_HEIGHT_SURFACE_MAXIMUM_ANCHOR_COUNT),
      parameters: view('float32', GPU_IMAGE_HEIGHT_SURFACE_PARAMETER_LENGTH),
      inputComplete: view('uint32', 1),
      output: {
        heights: view('float32', 10),
        validity: view('uint32', 10),
        status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
      }
    } satisfies GPUImageHeightSurfaceProps;
    const contributor = new GPUImageHeightSurface(props);
    props.grid.width = 1;
    props.imageGrid.width = 1;
    props.anchors = view('uint32x2', 2);
    props.output.status.complete = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toEqual([
      'gpu-image-height-surface-prepare',
      'gpu-image-height-surface-clear',
      'gpu-image-height-surface-scatter',
      'gpu-image-height-surface-publish'
    ]);
    const sources = getGPUCommandNodeKernelSources(nodes).map(kernel => kernel.source);
    expect(sources).toHaveLength(4);
    expect(getStorageBindingCount(sources[0])).toBe(8);
    expect(sources[0]).toContain('const ANCHOR_COUNT = 32u;');
    expect(sources[0]).toContain('anchorsOffset + 2u * anchorIndex');
    expect(sources[1]).toContain('fillTarget[fillTargetOffset + index] = 0u;');
    expect(sources[2]).toContain('const IMAGE_WIDTH = 4u;');
    expect(sources[2]).toContain('const CELL_WIDTH = 5u;');
    expect(sources[2]).toContain('atomicMax(&maximumKey[maximumKeyOffset + cell], key)');
    expect(sources[3]).toContain('bitcast<f32>(key - 1u)');
  } finally {
    device.destroy();
  }
});
