// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {createIsochronesBandParametersNode} from '../../../src/gpu-network/network-isochrones/network-isochrones-passes';
import {computeIsolinesOnCPU} from '../../../src/raster-analysis/isolines/cpu-isolines-operation';
import {GPUIsobandRings} from '../../../src/raster-analysis/isolines/gpu-isoband-rings';
import {GPUIsobands} from '../../../src/raster-analysis/isolines/gpu-isobands';
import {GPUIsolines} from '../../../src/raster-analysis/isolines/gpu-isolines';
import {
  getGPUIsobandsParameterValues,
  GPU_ISOBANDS_PARAMETER_LENGTH
} from '../../../src/raster-analysis/isolines/isobands-parameters';
import {getGPUIsolinesParameterValues} from '../../../src/raster-analysis/isolines/isolines-parameters';
import type {GPUIsolinesTile} from '../../../src/raster-analysis/isolines/isolines-tile';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {useCPUExecutorTestHooks} from '../../gpu-spatial-analysis/segment-intersection/cpu-executor-test-hooks';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {buildIsobandTrianglesOnCPU} from './isobands-oracle';

useCPUExecutorTestHooks();

const SOUTH_UP: GPURasterMetadata = {
  width: 5,
  height: 4,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
};
const NORTH_UP: GPURasterMetadata = {...SOUTH_UP, affine: [1, 0, 0, 0, -1, 4]};
const LEVELS = Float32Array.of(2.75);

function makeSurface(grid: GPURasterMetadata, northUp = false): Float32Array {
  return Float32Array.from({length: grid.width * grid.height}, (_, sample) => {
    const row = Math.floor(sample / grid.width);
    return (sample % grid.width) + (northUp ? grid.height - 1 - row : row) / 2;
  });
}

function getRows(values: Float32Array, count: number, width: number): number[][] {
  return Array.from({length: count}, (_, row) =>
    Array.from(values.subarray(row * width, (row + 1) * width))
  );
}

function sortSegments(segments: number[][]): number[][] {
  return segments.sort(([startX, startY], [otherX, otherY]) => startX - otherX || startY - otherY);
}

function runIsolines(
  grid: GPURasterMetadata,
  values: Float32Array,
  parameters: Float32Array,
  tile?: GPUIsolinesTile
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const segmentCapacity = 16;
    const input = createTransientView(graph, 'values', 'float32', values.length);
    const contributor = new GPUIsolines({
      grid,
      tile,
      values: input,
      levels: createTransientView(graph, 'levels', 'float32', LEVELS.length),
      parameters: createTransientView(graph, 'parameters', 'float32', parameters.length),
      output: {
        segments: createTransientView(graph, 'segments', 'float32x4', segmentCapacity),
        segmentLevels: createTransientView(graph, 'segment-levels', 'uint32', segmentCapacity),
        segmentEdges: createTransientView(graph, 'segment-edges', 'uint32x2', segmentCapacity),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1)
        }
      }
    });
    const memory = createCPUGraphMemory();
    const props = contributor.props;
    memory.write(input, values);
    memory.write(props.levels, LEVELS);
    memory.write(props.parameters, parameters);
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    const count = memory.readUint32(props.output.status.count)[0];
    expect(memory.readUint32(props.output.status.overflow)[0]).toBe(0);
    const gpu = {
      segments: getRows(memory.readFloat32(props.output.segments), count, 4),
      edges: Array.from(memory.readUint32(props.output.segmentEdges!, count * 2))
    };
    const cpu = computeIsolinesOnCPU(
      {values, levels: LEVELS, parameters},
      {grid, tile, segmentCapacity}
    );
    expect(gpu.segments).toEqual(getRows(cpu.segments, cpu.count[0], 4));
    expect(gpu.edges).toEqual(Array.from(cpu.segmentEdges.subarray(0, count * 2)));
    return gpu;
  } finally {
    device.destroy();
  }
}

it('places native north-up and south-up samples on the same directed contours', () => {
  const getSegments = (grid: GPURasterMetadata, northUp: boolean) =>
    sortSegments(
      runIsolines(
        grid,
        makeSurface(grid, northUp),
        getGPUIsolinesParameterValues({levelCount: 1}, grid)
      ).segments
    );
  const southUp = getSegments(SOUTH_UP, false);
  expect(southUp).toHaveLength(4);
  expect(getSegments(NORTH_UP, true)).toEqual(southUp);
  for (const [startX, startY, endX, endY] of southUp) {
    const high = [1, 0.5]; // Gradient of the world surface.
    expect((endX - startX) * high[1] - (endY - startY) * high[0]).toBeGreaterThan(0);
  }
});

it('documents native contour rows and identifies halo samples by index', () => {
  const operations = readFileSync('docs/api/gpu-raster/operations-analysis.md', 'utf8');
  const start = operations.indexOf('Marching-squares contours of any float32 raster');
  const introduction = operations.slice(start, operations.indexOf('Corners with', start));
  expect(introduction).toContain('in their native row order');
  expect(introduction).toContain('north-up rasters');
  expect(introduction).not.toMatch(/minY|y-down/);

  const guide = readFileSync(
    'examples/deck/spatial-analysis-showcase/src/docs/guides/hydrology.md',
    'utf8'
  );
  expect(guide).toContain("Contours use the grid affine and keep the DEM's native row order.");
  const tiles = readFileSync('docs/api/gpu-raster/isolines-tiles.md', 'utf8');
  expect(tiles).toContain('samples at `column + 1` and `row + 1` in its halo');
});

it('rotates contour vertices and applies the half-cell shift only to area pixels', () => {
  const values = makeSurface(SOUTH_UP);
  const point: GPURasterMetadata = {...SOUTH_UP, pixelInterpretation: 'point'};
  const rotatedPoint: GPURasterMetadata = {...point, affine: [0, -2, 10, 3, 0, 20]};
  const rotatedArea: GPURasterMetadata = {...rotatedPoint, pixelInterpretation: 'area'};
  const contours = (grid: GPURasterMetadata) =>
    runIsolines(grid, values, getGPUIsolinesParameterValues({levelCount: 1}, grid)).segments;
  expect(contours(rotatedPoint)).toEqual(
    contours(point).map(([startX, startY, endX, endY]) => [
      10 - 2 * startY,
      20 + 3 * startX,
      10 - 2 * endY,
      20 + 3 * endX
    ])
  );
  expect(contours(rotatedArea)).toEqual(
    contours(rotatedPoint).map(([startX, startY, endX, endY]) => [
      startX - 1,
      startY + 1.5,
      endX - 1,
      endY + 1.5
    ])
  );
});

it('shares exact seam positions and edge IDs across tiles of a rotated, reflected domain', () => {
  const domain: GPURasterMetadata = {...SOUTH_UP, affine: [0, 2, 10, 3, 1, 20]};
  const parameters = getGPUIsolinesParameterValues({levelCount: 1, localOrigin: [15, 28]}, domain);
  const values = makeSurface(domain);
  const whole = runIsolines(domain, values, parameters);
  const tileGrid = {...domain, width: 3};
  const tiles = [0, 2].map(columnOffset => {
    const samples = Float32Array.from(
      {length: 3 * domain.height},
      (_, sample) => values[Math.floor(sample / 3) * domain.width + columnOffset + (sample % 3)]
    );
    return runIsolines(tileGrid, samples, parameters, {
      domainWidth: domain.width,
      domainHeight: domain.height,
      columnOffset,
      rowOffset: 0,
      ownedCells: [0, 0, 2, domain.height - 1]
    });
  });
  expect(sortSegments(tiles.flatMap(tile => tile.segments))).toEqual(sortSegments(whole.segments));
  const [left, right] = tiles;
  const seam = left.edges.find(edge => right.edges.includes(edge));
  expect(seam).toBeDefined();
  const endpoint = (tile: typeof left) => {
    const index = tile.edges.indexOf(seam!);
    const word = 2 * (index % 2);
    return tile.segments[Math.floor(index / 2)].slice(word, word + 2);
  };
  expect(endpoint(left)).toEqual(endpoint(right));
  expect(left.edges.indexOf(seam!) % 2).not.toBe(right.edges.indexOf(seam!) % 2);
});

it('retains the previous positive-Y placement precision for ordinary and projected coordinates', () => {
  const values = makeSurface(SOUTH_UP);
  const columnStep = 1.25;
  const rowStep = 2.5;
  for (const [minimumX, minimumY, localOrigin] of [
    [10, 20, undefined],
    [500123.37, 4600456.91, [500125.07, 4600463.01]]
  ] as const) {
    const grid: GPURasterMetadata = {
      ...SOUTH_UP,
      affine: [columnStep, 0, minimumX, 0, rowStep, minimumY]
    };
    const actual = runIsolines(
      grid,
      values,
      getGPUIsolinesParameterValues({levelCount: 1, localOrigin}, grid)
    ).segments;
    const point: GPURasterMetadata = {...SOUTH_UP, pixelInterpretation: 'point'};
    const indices = runIsolines(
      point,
      values,
      getGPUIsolinesParameterValues({levelCount: 1}, point)
    ).segments;
    const roundFloat32 = Math.fround;
    actual.forEach((segment, index) => {
      segment.forEach((coordinate, component) => {
        const horizontal = component % 2 === 0;
        const minimum = horizontal ? minimumX : minimumY;
        const step = horizontal ? columnStep : rowStep;
        const origin = localOrigin?.[horizontal ? 0 : 1] ?? 0;
        const anchor = localOrigin ? Math.round((origin - minimum) / step) : 0;
        // Previous layout: diagonal step, corner anchor and a half-cell in the shader.
        const anchorPosition = roundFloat32(minimum - origin + anchor * step);
        const previous = roundFloat32(
          anchorPosition +
            roundFloat32(roundFloat32(indices[index][component] - anchor + 0.5) * step)
        );
        expect(coordinate).toBe(previous);
      });
    });
  }
});

it('keeps world triangle winding, ring holes and index-order classes under reflection', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const values = createTransientView(graph, 'values', 'float32', 25);
    const breaks = createTransientView(graph, 'breaks', 'float32', 1);
    const parameters = createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_ISOBANDS_PARAMETER_LENGTH
    );
    const makeCount = (name: string) => createTransientView(graph, name, 'uint32', 1);
    const bands = {
      bandClasses: createTransientView(graph, 'classes', 'uint32', 25),
      triangles: createTransientView(graph, 'triangles', 'float32x2', 144),
      triangleBands: createTransientView(graph, 'triangle-bands', 'uint32', 48),
      status: {count: makeCount('triangle-count'), overflow: makeCount('triangle-overflow')}
    };
    const rings = {
      ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', 5),
      positions: createTransientView(graph, 'ring-positions', 'float32x2', 40),
      ringAreas: createTransientView(graph, 'ring-areas', 'float32', 4),
      ringIsHole: createTransientView(graph, 'ring-is-hole', 'uint32', 4),
      status: {
        count: makeCount('ring-count'),
        overflow: makeCount('ring-overflow'),
        edgeOverflow: makeCount('edge-overflow'),
        openSegmentCount: makeCount('open-segment-count')
      }
    };
    const grid: GPURasterMetadata = {...SOUTH_UP, height: 5};
    const props = {grid, values, breaks, parameters};
    const nodes = [
      ...new GPUIsobands({...props, output: bands}).getCommandNodes(graph),
      ...new GPUIsobandRings({
        ...props,
        edgeCapacity: 24,
        splitTouchingRings: false,
        output: rings
      }).getCommandNodes(graph)
    ];
    const statisticsIndex = nodes.findIndex(
      node => node.id === 'isoband-rings-assembly-ring-stats'
    );
    expect(statisticsIndex).toBeGreaterThan(0);
    const lowestBinding = nodes[statisticsIndex].resources?.[4];
    if (!lowestBinding || !('buffer' in lowestBinding))
      throw new Error('Missing lowest-vertex binding');
    const lowestVertices = lowestBinding.buffer as GraphDataView<'uint32'>;
    const samples = Float32Array.from({length: 25}, (_, index) => (index === 7 ? 0 : 2));
    const expectedClasses = Array.from(samples, value => Number(value >= 1));
    for (const affine of [grid.affine, [1, 0, 0, 0, -1, 5]] as const) {
      const memory = createCPUGraphMemory();
      memory.write(values, samples);
      memory.write(breaks, Float32Array.of(1));
      memory.write(
        parameters,
        getGPUIsobandsParameterValues({breakCount: 1, firstBand: 1}, {...grid, affine})
      );
      executeCommandNodesOnCPU(nodes.slice(0, statisticsIndex), memory);
      // The interpreter cannot execute the cooperative ring statistics kernel. Supply its
      // shoelace areas and lowest vertices, then execute the actual ring orientation kernel.
      const offsets = memory.readUint32(rings.ringOffsets);
      const vertices = getRows(memory.readFloat32(rings.positions), offsets[offsets.length - 1], 2);
      const areas = new Float32Array(rings.ringAreas.length);
      const lowest = new Uint32Array(rings.ringAreas.length);
      for (let ring = 0; ring < areas.length; ring++) {
        const first = offsets[ring];
        const last = offsets[ring + 1];
        let sum = 0;
        lowest[ring] = first;
        for (let vertex = first; vertex + 1 < last; vertex++) {
          const [x, y] = vertices[vertex];
          const [nextX, nextY] = vertices[vertex + 1];
          const [lowestX, lowestY] = vertices[lowest[ring]];
          sum += x * nextY - nextX * y;
          if (y < lowestY || (y === lowestY && x < lowestX)) lowest[ring] = vertex;
        }
        areas[ring] = sum / 2;
      }
      memory.write(rings.ringAreas, areas);
      memory.write(lowestVertices, lowest);
      executeCommandNodesOnCPU(nodes.slice(statisticsIndex + 1), memory);
      expect(Array.from(memory.readUint32(bands.bandClasses))).toEqual(expectedClasses);
      const triangleCount = memory.readUint32(bands.status.count)[0];
      expect(triangleCount).toBeGreaterThan(32);
      const triangleAreas = getRows(memory.readFloat32(bands.triangles), triangleCount, 6).map(
        ([firstX, firstY, secondX, secondY, thirdX, thirdY]) =>
          ((secondX - firstX) * (thirdY - firstY) - (secondY - firstY) * (thirdX - firstX)) / 2
      );
      expect(triangleAreas.every(area => area > 0)).toBe(true);
      expect(triangleAreas.reduce((total, area) => total + area, 0)).toBe(15.5);
      const ringCount = memory.readUint32(rings.status.count)[0];
      expect(ringCount).toBe(2);
      expect(memory.readUint32(rings.status.overflow)[0]).toBe(0);
      expect(memory.readUint32(rings.status.edgeOverflow)[0]).toBe(0);
      expect(memory.readUint32(rings.status.openSegmentCount)[0]).toBe(0);
      const ringAreas = memory.readFloat32(rings.ringAreas, ringCount);
      const holes = memory.readUint32(rings.ringIsHole, ringCount);
      expect(
        Array.from(holes, (hole, index) => [hole, ringAreas[index]]).sort(
          ([first], [second]) => first - second
        )
      ).toEqual([
        [0, 16],
        [1, -0.5]
      ]);
    }
  } finally {
    device.destroy();
  }
});

const POINT_CELL: GPURasterMetadata = {
  width: 2,
  height: 2,
  pixelInterpretation: 'point',
  affine: [1, 0, 0, 0, 1, 0]
};

it.each([
  [[1.00000004, 0.99999992, 0, 1.00000007, 1.00000004, 0], /determinant must keep its sign/],
  [[1, 1, 0, 1, 1 + 2 ** -25, 0], /invertible.*float32/],
  [[1e40, 0, 0, 0, 1, 0], /axes must be finite in float32/],
  [[1, 0, 0, 0, 1, 1e40], /sample anchor.*finite in float32/]
] as const)('rejects invalid float32 geometry for affine %j', (affine, message) => {
  const grid = {...POINT_CELL, affine};
  expect(() => getGPUIsolinesParameterValues({levelCount: 1}, grid)).toThrow(
    new RegExp(String.raw`^isolines grid\.affine .*${message.source}`)
  );
  expect(() => getGPUIsobandsParameterValues({breakCount: 1}, grid)).toThrow(
    new RegExp(String.raw`^isobands grid\.affine .*${message.source}`)
  );
});

function createIsobandFixture(graph: GPUCommandGraph, grid: GPURasterMetadata, capacity: number) {
  const sampleCount = grid.width * grid.height;
  const bandClasses = createTransientView(graph, 'classes', 'uint32', sampleCount);
  const geometry = {
    triangles: createTransientView(graph, 'triangles', 'float32x2', 3 * capacity),
    triangleBands: createTransientView(graph, 'triangle-bands', 'uint32', capacity),
    status: {
      count: createTransientView(graph, 'count', 'uint32', 1),
      overflow: createTransientView(graph, 'overflow', 'uint32', 1)
    }
  };
  const input = {
    grid,
    values: createTransientView(graph, 'values', 'float32', sampleCount),
    breaks: createTransientView(graph, 'breaks', 'float32', 1),
    parameters: createTransientView(graph, 'parameters', 'float32', GPU_ISOBANDS_PARAMETER_LENGTH)
  };
  return {input, bandClasses, geometry};
}

it('retains the same reflected triangle when the capacity clips the fan', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid: GPURasterMetadata = {...POINT_CELL, affine: [1, 0, 0, 0, -1, 1]};
    const {input, geometry} = createIsobandFixture(graph, grid, 1);
    const memory = createCPUGraphMemory();
    const scene = {...grid, values: Float32Array.of(1, 1, 1, 1), breaks: Float32Array.of(2)};
    const parameters = getGPUIsobandsParameterValues({breakCount: 1}, grid);
    memory.write(input.values, scene.values);
    memory.write(input.breaks, scene.breaks);
    memory.write(input.parameters, parameters);
    executeCommandNodesOnCPU(
      new GPUIsobands({...input, output: geometry}).getCommandNodes(graph),
      memory
    );
    const expected = [0, 1, 1, 0, 1, 1];
    expect(Array.from(memory.readFloat32(geometry.triangles))).toEqual(expected);
    expect(memory.readUint32(geometry.status.overflow)[0]).toBe(1);
    const cpu = buildIsobandTrianglesOnCPU(scene, parameters, 1, 1);
    expect(cpu.requiredCount).toBe(2);
    expect(cpu.triangles).toEqual(expected);
  } finally {
    device.destroy();
  }
});

it('classifies a singular grid when only raster classes are requested', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const grid: GPURasterMetadata = {...POINT_CELL, affine: [1, 1, 0, 1, 1, 0]};
    const {input, bandClasses, geometry} = createIsobandFixture(graph, grid, 1);
    expect(() => new GPUIsobands({...input, output: geometry})).toThrow(
      /^isobands grid\.affine must be invertible/
    );
    expect(() => getGPUIsobandsParameterValues({breakCount: 1}, grid)).toThrow(
      /^isobands grid\.affine must be invertible/
    );
    const settings = new Float32Array(GPU_ISOBANDS_PARAMETER_LENGTH).fill(NaN);
    getGPUIsobandsParameterValues({breakCount: 1, geometry: false}, grid, settings);
    expect(settings.every(Number.isFinite)).toBe(true);
    const memory = createCPUGraphMemory();
    memory.write(input.values, Float32Array.of(0, 2, 1, NaN));
    memory.write(input.breaks, Float32Array.of(1));
    memory.write(input.parameters, settings);
    executeCommandNodesOnCPU(
      new GPUIsobands({...input, output: {bandClasses}}).getCommandNodes(graph),
      memory
    );
    expect(Array.from(memory.readUint32(bandClasses))).toEqual([0, 1, 1, 0xffffffff]);
  } finally {
    device.destroy();
  }
});

it.each([
  [0, 4600000, 2, 4600006],
  [2, -5, 4, -4],
  [10, 20, 13, 26]
])('places isochrone triangles at the splat centers for extent [%s, %s, %s, %s]', (...extent) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const width = 2;
    const height = 4;
    const grid: GPURasterMetadata = {...POINT_CELL, width, height, pixelInterpretation: 'area'};
    const {input, geometry} = createIsobandFixture(graph, grid, 6);
    const parameters = createTransientView(graph, 'isochrone-parameters', 'float32', 12);
    const node = createIsochronesBandParametersNode(graph, {
      id: 'isochrone-band-parameters',
      width,
      height,
      parameters,
      bandParameters: input.parameters
    });
    const memory = createCPUGraphMemory();
    memory.write(parameters, Float32Array.of(1, ...extent, 0, 1, 0, 0));
    memory.write(input.values, new Float32Array(width * height).fill(1));
    memory.write(input.breaks, Float32Array.of(2));
    executeCommandNodesOnCPU(
      [node, ...new GPUIsobands({...input, output: geometry}).getCommandNodes(graph)],
      memory
    );

    // The splat and the pre-D9 shader used an outer corner and added the half index
    // before scaling. Compare every retained triangle word, including ordinary inputs
    // whose half-step origins were already exactly representable in the point layout.
    const [minimumX, minimumY, maximumX, maximumY] = extent;
    const columnStep = Math.fround((maximumX - minimumX) / width);
    const rowStep = Math.fround((maximumY - minimumY) / height);
    const expected = new Float32Array(36);
    const pointLayout = new Float32Array(36);
    let word = 0;
    for (let row = 0; row < height - 1; row++) {
      for (const [column, sampleRow] of [
        [0, row],
        [1, row],
        [1, row + 1],
        [0, row],
        [1, row + 1],
        [0, row + 1]
      ]) {
        expected[word] = minimumX + Math.fround((column + 0.5) * columnStep);
        pointLayout[word++] =
          Math.fround(minimumX + columnStep / 2) + Math.fround(column * columnStep);
        expected[word] = minimumY + Math.fround((sampleRow + 0.5) * rowStep);
        pointLayout[word++] =
          Math.fround(minimumY + rowStep / 2) + Math.fround(sampleRow * rowStep);
      }
    }
    expect(memory.readUint32(geometry.status.count)[0]).toBe(6);
    expect(new Uint32Array(memory.readFloat32(geometry.triangles).buffer)).toEqual(
      new Uint32Array(expected.buffer)
    );
    if (minimumY === 4600000) {
      expect(expected[5]).toBe(4600002);
      expect(pointLayout[5]).toBe(4600002.5);
    } else {
      expect(new Uint32Array(pointLayout.buffer)).toEqual(new Uint32Array(expected.buffer));
    }
  } finally {
    device.destroy();
  }
});

it('packs the current frame extent as the isochrone area-grid affine', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const parameters = createTransientView(graph, 'isochrone-parameters', 'float32', 12);
    const bandParameters = createTransientView(
      graph,
      'band-parameters',
      'float32',
      GPU_ISOBANDS_PARAMETER_LENGTH
    );
    const width = 4;
    const height = 2;
    const node = createIsochronesBandParametersNode(graph, {
      id: 'isochrone-band-parameters',
      width,
      height,
      parameters,
      bandParameters
    });
    const memory = createCPUGraphMemory();
    for (const [minimumX, minimumY, columnStep, rowStep] of [
      [2, 4, 0.5, 1],
      [20, -5, 2, 0.25]
    ]) {
      memory.write(
        parameters,
        Float32Array.of(
          3,
          minimumX,
          minimumY,
          minimumX + width * columnStep,
          minimumY + height * rowStep,
          0,
          1,
          1,
          2
        )
      );
      executeCommandNodesOnCPU([node], memory);
      expect(memory.readFloat32(bandParameters)).toEqual(
        getGPUIsobandsParameterValues(
          {breakCount: 3, firstBand: 1, lastBand: 2},
          {
            width,
            height,
            pixelInterpretation: 'area',
            affine: [columnStep, 0, minimumX, 0, rowStep, minimumY]
          }
        )
      );
    }
  } finally {
    device.destroy();
  }
});
