// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  fitRasterGroundControlPoints,
  GPU_RASTER_GCP_WARP_PARAMETER_LENGTH,
  GPURasterGCPWarp,
  type GPURasterGCPWarpProps,
  type RasterGroundControlPoint
} from '../../../src/raster-analysis/gcp-warp/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CONTROL_POINTS,
  DESTINATION_GRID,
  getShearedWarpReference,
  GROUND_ORIGIN_X,
  GROUND_ORIGIN_Y,
  ORDER_ONE_NEAREST,
  SOURCE_HEIGHT,
  SOURCE_WIDTH,
  WITHHELD_CONTROL
} from './gcp-warp-reference';

function makeWarpProps(graph: GPUCommandGraph, valuesId = 'values'): GPURasterGCPWarpProps {
  return {
    id: 'gcp-check',
    controlPoints: CONTROL_POINTS,
    sourceGrid: {width: SOURCE_WIDTH, height: SOURCE_HEIGHT, pixelInterpretation: 'area'},
    destinationGrid: DESTINATION_GRID,
    input: {
      id: 'source',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: createTransientView(graph, 'source', 'float32', SOURCE_WIDTH * SOURCE_HEIGHT)
      }
    },
    output: {
      values: createTransientView(graph, valuesId, 'float32', 6),
      validity: createTransientView(graph, 'validity', 'uint32', 6)
    }
  };
}

it('fits a sheared image at a large ground origin and predicts the withheld control', () => {
  const fit = fitRasterGroundControlPoints(CONTROL_POINTS);
  const [columnToX, rowToX, originX, columnToY, rowToY, originY] = fit.affine;
  expect(columnToX).toBeCloseTo(2, 12);
  expect(rowToX).toBeCloseTo(1, 12);
  expect(columnToY).toBeCloseTo(-1, 12);
  expect(rowToY).toBeCloseTo(-2, 12);
  expect(originX).toBe(GROUND_ORIGIN_X);
  expect(originY).toBe(GROUND_ORIGIN_Y);
  const [column, row] = WITHHELD_CONTROL.image;
  expect(columnToX * column + rowToX * row + originX).toBe(WITHHELD_CONTROL.ground[0]);
  expect(columnToY * column + rowToY * row + originY).toBe(WITHHELD_CONTROL.ground[1]);
  expect(fit.rootMeanSquareError).toBeCloseTo(0, 12);
  expect(getShearedWarpReference('nearest')).toEqual(ORDER_ONE_NEAREST);
});

it('uses all controls and reports signed residuals in their original row order', () => {
  // The checkerboard error is orthogonal to the constant, column and row regressors.
  const signs = [1, -1, -1, 1];
  const controls = CONTROL_POINTS.map(({image, ground}, index) => ({
    image,
    ground: [ground[0] + signs[index], ground[1] - 2 * signs[index]] as const
  }));
  const fit = fitRasterGroundControlPoints(controls);
  expect(fit.residuals).toHaveLength(4);
  for (const [index, [residualX, residualY]] of fit.residuals.entries()) {
    expect(residualX).toBeCloseTo(-signs[index], 12);
    expect(residualY).toBeCloseTo(2 * signs[index], 12);
  }
  expect(fit.rootMeanSquareError).toBeCloseTo(Math.sqrt(5), 12);
});

it('fits with exactly three independent controls whose centered axes are correlated', () => {
  const fit = fitRasterGroundControlPoints([
    {image: [1, 1], ground: [12, -1]},
    {image: [4, 2], ground: [22, 13]},
    {image: [2, 4], ground: [10, 17]}
  ]);
  const expected = [4, -2, 10, 3, 5, -9];
  for (const [index, coefficient] of fit.affine.entries()) {
    expect(coefficient).toBeCloseTo(expected[index], 12);
  }
  expect(fit.rootMeanSquareError).toBeCloseTo(0, 12);
});

it('rejects a zero least-squares ground row even when reduction order leaves a tiny slope', () => {
  const triples = [
    [0, 0, 0],
    [1, 1, 3],
    [1, 0, -2],
    [1, 0, 2],
    [1, 1, -3],
    [0, 0, 0],
    [0, 1, 0],
    [0, 1, 0]
  ] as const;
  const controls = triples.map(([column, row, groundY]) => ({
    image: [column, row] as const,
    ground: [column, groundY] as const
  }));
  // At each image location Y averages to zero, while X equals the image column.
  for (const order of [controls, [...controls].reverse()]) {
    expect(() => fitRasterGroundControlPoints(order)).toThrow(
      /^raster-gcp-warp controlPoints\.ground must yield a transform of rank 2/
    );
  }
});

it('refuses an absolute origin rounded by an entire source pixel', () => {
  const groundOrigin = 2 ** 53;
  const controls: RasterGroundControlPoint[] = [
    {image: [1, 0], ground: [groundOrigin + 2, 0]},
    {image: [3, 0], ground: [groundOrigin + 4, 0]},
    {image: [1, 2], ground: [groundOrigin + 2, 2]},
    {image: [3, 2], ground: [groundOrigin + 4, 2]}
  ];
  expect(() => fitRasterGroundControlPoints(controls)).toThrow(
    /^raster-gcp-warp controlPoints must yield an absolute affine origin that rounds within half a source pixel/
  );
});

it('reports the subnormal image span limit even for an identity fit', () => {
  const span = 2 ** -1024;
  const corners = [
    [0, 0],
    [span, 0],
    [0, span],
    [span, span]
  ] as const;
  expect(() =>
    fitRasterGroundControlPoints(corners.map(point => ({image: point, ground: point})))
  ).toThrow(/^raster-gcp-warp controlPoints\.image nonzero axis spans .* at least 2\^-1022/);
});

it.each<[string, readonly RasterGroundControlPoint[], RegExp]>([
  [
    'too few controls',
    CONTROL_POINTS.slice(0, 2),
    /controlPoints\.length must be an integer in \[3, 4294967295\]/
  ],
  [
    'nonfinite image coordinates',
    [{...CONTROL_POINTS[0], image: [NaN, 0]}, ...CONTROL_POINTS.slice(1)],
    /controlPoints\[0\]\.image must contain two finite/
  ],
  [
    'nonfinite ground coordinates',
    [CONTROL_POINTS[0], {...CONTROL_POINTS[1], ground: [0, Infinity]}, ...CONTROL_POINTS.slice(2)],
    /controlPoints\[1\]\.ground must contain two finite/
  ],
  [
    'overflowing coordinate differences',
    [
      {...CONTROL_POINTS[0], image: [-Number.MAX_VALUE, 0]},
      {...CONTROL_POINTS[1], image: [Number.MAX_VALUE, 0]},
      CONTROL_POINTS[2]
    ],
    /controlPoints\[1\] must have finite coordinate differences/
  ],
  [
    'collinear image coordinates',
    CONTROL_POINTS.map(({ground}, index) => ({image: [index, 2 * index] as const, ground})),
    /controlPoints\.image must have design rank 3/
  ],
  [
    'an image axis with no variation',
    CONTROL_POINTS.map(({ground}, index) => ({image: [1, index] as const, ground})),
    /controlPoints\.image must have design rank 3/
  ],
  [
    'numerically collinear image coordinates',
    CONTROL_POINTS.map(({ground}, index) => ({
      image: [index, index + (index === 2 ? 1e-13 : 0)] as const,
      ground
    })),
    /controlPoints\.image must have design rank 3/
  ],
  [
    'a collapsed fitted ground transform',
    CONTROL_POINTS.map(({image}) => ({
      image,
      ground: [image[0] + image[1], 2 * (image[0] + image[1])] as const
    })),
    /controlPoints\.ground must yield a transform of rank 2/
  ],
  [
    'an affine determinant outside float64 range',
    CONTROL_POINTS.map(({image}) => ({
      image,
      ground: [image[0] * 2 ** 600, image[1] * 2 ** 600] as const
    })),
    /controlPoints must yield six finite affine coefficients and a finite nonzero determinant/
  ],
  [
    'a residual outside float64 range',
    [
      {image: [0, 0], ground: [0, 0]},
      {image: [1, 0], ground: [1, Number.MAX_VALUE]},
      {image: [1, 0], ground: [1, Number.MAX_VALUE]},
      {image: [1, 0], ground: [1, -Number.MAX_VALUE]},
      {image: [0, 1], ground: [0, Number.MAX_VALUE / 4]}
    ],
    /controlPoints must yield finite residuals and rootMeanSquareError/
  ]
])('rejects %s at construction with the contributor ID', (_, controlPoints, message) => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => new GPURasterGCPWarp({...makeWarpProps(graph), controlPoints})).toThrow(
    new RegExp(`^gcp-check ${message.source}`)
  );
});

it('validates source support, destination outputs and sampler options at construction', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeWarpProps(graph);
  const input = props.input as GPURasterBufferBand<'float32'>;
  expect(
    () =>
      new GPURasterGCPWarp({
        ...props,
        input: {
          ...input,
          storage: {
            kind: 'buffer',
            values: createTransientView(graph, 'short-source', 'float32', 19)
          }
        }
      })
  ).toThrow(/^gcp-check input source values must contain exactly one sample per pixel/);
  expect(
    () => new GPURasterGCPWarp({...props, input: {...input, scale: Number.MAX_VALUE}})
  ).toThrow(/^gcp-check input\.scale must be a finite number/);
  expect(
    () => new GPURasterGCPWarp({...props, input: {...input, offset: Number.MAX_VALUE}})
  ).toThrow(/^gcp-check input\.offset must be a finite number/);
  expect(
    () =>
      new GPURasterGCPWarp({
        ...props,
        output: {
          ...props.output,
          validity: createTransientView(graph, 'short-validity', 'uint32', 5)
        }
      })
  ).toThrow(/^gcp-check output\.validity must hold at least 6 entries/);
  expect(() => new GPURasterGCPWarp({...props, method: 'bad' as never})).toThrow(
    /^gcp-check method must be/
  );
  expect(
    () =>
      new GPURasterGCPWarp({
        ...props,
        destinationGrid: {...props.destinationGrid, affine: [0, 0, 0, 0, 0, 0]}
      })
  ).toThrow(/^gcp-check .*grid\.affine must be invertible/);
});

it.each([null, undefined, {length: 6}])('names a malformed destination affine (%j)', affine => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeWarpProps(graph);
  expect(
    () =>
      new GPURasterGCPWarp({
        ...props,
        destinationGrid: {...props.destinationGrid, affine: affine as never}
      })
  ).toThrow(/^gcp-check destinationGrid\.affine must contain six finite coefficients/);
});

it('refuses a destination composition whose two axes become dependent in the packed words', () => {
  const shear = 4096;
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const initial = makeWarpProps(graph);
  const props: GPURasterGCPWarpProps = {
    ...initial,
    controlPoints: [
      {image: [0, 0], ground: [0, 0]},
      {image: [1, 0], ground: [1, 0]},
      {image: [0, 1], ground: [-shear, 1]},
      {image: [1, 1], ground: [1 - shear, 1]}
    ],
    sourceGrid: {width: 2, height: 2, pixelInterpretation: 'point'},
    destinationGrid: {
      width: 2,
      height: shear + 1,
      pixelInterpretation: 'point',
      affine: [1, 0, 0, 0, 1, 0]
    },
    input: {
      id: 'small-source',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'small-source', 'float32', 4)}
    },
    output: {
      values: createTransientView(graph, 'shear-values', 'float32', 2 * (shear + 1)),
      validity: createTransientView(graph, 'shear-validity', 'uint32', 2 * (shear + 1))
    }
  };
  const collapsed = [1, 0, 0, shear, 1, -shear] as const;
  const message = /^gcp-check destinationGrid\.affine composed .* invertible in float32/;
  // The exact top-left entry is 4096² + 1. After rounding, the determinant is zero.
  expect(
    () =>
      new GPURasterGCPWarp({
        ...props,
        destinationGrid: {...props.destinationGrid, affine: collapsed}
      })
  ).toThrow(message);
  const contributor = new GPURasterGCPWarp(props);
  const target = new Float32Array(GPU_RASTER_GCP_WARP_PARAMETER_LENGTH).fill(-1);
  expect(() => contributor.getParameterValues(collapsed, target)).toThrow(message);
  expect(target.every(value => value === -1)).toBe(true);
  expect(() =>
    contributor.getParameterValues(undefined, new Float32Array(target.length - 1))
  ).toThrow(/^gcp-check target must hold 20 values/);
});

it.each([
  'width',
  'height'
] as const)('refuses a destination %s with inexact absolute indices before allocating outputs', axis => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeWarpProps(graph);
  const lastExactIndex = 2 ** 24;
  expect(Math.fround(lastExactIndex + 1)).toBe(lastExactIndex);
  expect(
    () =>
      new GPURasterGCPWarp({
        ...props,
        destinationGrid: {
          width: 1,
          height: 1,
          pixelInterpretation: 'point',
          affine: [
            1,
            0,
            axis === 'width' ? -lastExactIndex : 0,
            0,
            1,
            axis === 'height' ? -lastExactIndex : 0
          ],
          [axis]: lastExactIndex + 2
        }
      })
  ).toThrow(
    new RegExp(`^gcp-check destinationGrid\\.${axis} must be an integer in \\[1, 16777217\\]`)
  );
});

it('snapshots the fit and delegates to the existing parameterized sampling kernel', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  // Before the sampler received its internal namespace, this output ID collided with scratch.
  const props = makeWarpProps(graph, 'gcp-check-elevation-values');
  const controlPoints = CONTROL_POINTS.slice();
  const originalValues = props.output.values;
  const contributor = new GPURasterGCPWarp({...props, controlPoints});
  try {
    controlPoints.length = 0;
    props.sourceGrid.width = 10;
    props.output.values = createTransientView(graph, 'replacement', 'float32', 1);
    expect(contributor.fit.affine[2]).toBe(GROUND_ORIGIN_X);
    const nodes = contributor.getCommandNodes(graph);
    const kernels = getParsedKernelSources(nodes);
    const sampleKernelId = 'gcp-check-internal-reprojection-sample';
    const sampleKernel = kernels.get(sampleKernelId);
    expect(sampleKernel).toMatch(/readAffine\(18u\)/);
    expect(sampleKernel).toMatch(/weightSum/);
    expect(kernels.configurations.find(kernel => kernel.id === sampleKernelId)?.operation).toBe(
      'GPURasterReprojection'
    );
    expect(
      nodes.some(node =>
        node.resources?.some(resource => 'buffer' in resource && resource.buffer === originalValues)
      )
    ).toBe(true);
  } finally {
    contributor.destroy();
    graph.device.destroy();
  }
});
