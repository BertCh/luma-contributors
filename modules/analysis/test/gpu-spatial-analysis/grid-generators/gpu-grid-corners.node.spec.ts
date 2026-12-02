// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUGridCellCount,
  getGPUGridCornerCount,
  getGPUGridGeneratorParameterValues,
  getGPUGridVerticesPerCell,
  GPUGridGenerator,
  type GPUGridGeneratorProps
} from '../../../src/gpu-spatial-analysis/grid-generators/index';
import {WgslReflect} from 'wgsl_reflect';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

it('rejects overlapping outputs and co-bound prefixes while allowing separate disjoint slices', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const buffer = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  const description = {byteLength: 512, usage: Buffer.STORAGE};
  const first = graph.importBuffer({id: 'first', ...description}, buffer);
  const second = graph.importBuffer({id: 'second', ...description}, buffer);
  const positions = graph.createDataView(first, {format: 'float32x2', length: 4});
  const sameRange = graph.createDataView(second, {format: 'float32x2', length: 4});
  const partialRange = graph.createDataView(second, {
    format: 'float32x2',
    length: 4,
    byteOffset: 16
  });
  const separateRange = graph.createDataView(first, {
    format: 'float32x2',
    length: 4,
    byteOffset: 32
  });
  const props = {
    id: 'square-alias',
    gridType: 'square' as const,
    columns: 1,
    rows: 1,
    parameters: createTransientView(graph, 'parameters', 'float32', 4)
  };
  try {
    for (const corners of [positions, sameRange, partialRange]) {
      expect(() => new GPUGridGenerator({...props, output: {positions, corners}})).toThrow(
        /^square-alias .*output.positions.*output.corners.*logical.*must not overlap/
      );
    }
    const grid = new GPUGridGenerator({...props, output: {positions, corners: separateRange}});
    const memory = createCPUGraphMemory();
    memory.write(props.parameters, Float32Array.of(0, 0, 1, 1));
    executeCommandNodesOnCPU(grid.getCommandNodes(graph), memory);
    expect(memory.readFloat32(positions)).toEqual(Float32Array.of(0, 0, 1, 0, 1, 1, 0, 1));
    expect(memory.readFloat32(separateRange)).toEqual(Float32Array.of(0, 0, 1, 0, 0, 1, 1, 1));

    const centers = graph.createDataView(second, {format: 'float32x2', length: 1, byteOffset: 32});
    expect(() => new GPUGridGenerator({...props, output: {positions, centers}})).toThrow(
      /^square-alias .*output.positions.*output.centers.*aligned binding/
    );

    const extent = {
      kind: 'polygons' as const,
      positions: createTransientView(graph, 'extent', 'float32x2', 4),
      featureOffsets: createTransientView(graph, 'feature-offsets', 'uint32', 2),
      polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', 2),
      ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', 2)
    };
    for (const [geometryName, maskName, length] of [
      ['positions', 'intersects', 1],
      ['corners', 'cornerIntersects', 4]
    ] as const) {
      const mask = graph.createDataView(second, {format: 'uint32', length, byteOffset: 32});
      const output = {[geometryName]: positions, [maskName]: mask};
      expect(() => new GPUGridGenerator({...props, extent, output})).toThrow(
        new RegExp(`^square-alias .*output.${geometryName}.*output.${maskName}.*aligned binding`)
      );
    }
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('captures the validated grid configuration and keeps parameters live across submissions', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const parameters = createTransientView(graph, 'parameters', 'float32', 4);
  const centers = createTransientView(graph, 'centers', 'float32x2', 4);
  const extentPositions = createTransientView(graph, 'extent', 'float32x2', 4);
  const extent = {
    kind: 'polygons' as const,
    positions: extentPositions,
    featureOffsets: createTransientView(graph, 'feature-offsets', 'uint32', 2),
    polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', 2),
    ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', 2)
  };
  const output = {centers, intersects: createTransientView(graph, 'mask', 'uint32', 4)};
  const props: GPUGridGeneratorProps = {
    gridType: 'point',
    columns: 2,
    rows: 2,
    parameters,
    extent,
    output
  };
  try {
    const grid = new GPUGridGenerator(props);
    props.columns = 1;
    props.rows = 1;
    props.gridType = 'hex';
    props.hexOrientation = 'flat';
    props.parameters = createTransientView(graph, 'new-parameters', 'float32', 1);
    extent.positions = createTransientView(graph, 'new-extent', 'float32x2', 1);
    output.centers = createTransientView(graph, 'new-centers', 'float32x2', 1);
    expect(grid.props.extent?.positions).toBe(extentPositions);
    expect(grid.props.parameters).toBe(parameters);
    expect(grid.props.output.centers).toBe(centers);
    const generate = grid.getCommandNodes(graph).slice(0, 1);
    const memory = createCPUGraphMemory();
    for (const origin of [0, 8]) {
      memory.write(parameters, Float32Array.of(origin, 0, 1, 1));
      executeCommandNodesOnCPU(generate, memory);
      expect(memory.readFloat32(centers)).toEqual(
        Float32Array.of(origin + 0.5, 0.5, origin + 1.5, 0.5, origin + 0.5, 1.5, origin + 1.5, 1.5)
      );
    }
  } finally {
    device.destroy();
  }
});

it('generates finite triangle means and common polygon/corner lattice vertices at extreme scale', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const parameters = createTransientView(graph, 'parameters', 'float32', 4);
  const memory = createCPUGraphMemory();
  try {
    const centers = createTransientView(graph, 'triangle-centers', 'float32x2', 2);
    const triangle = new GPUGridGenerator({
      id: 'triangle',
      gridType: 'triangle',
      columns: 1,
      rows: 1,
      parameters,
      output: {centers, positions: createTransientView(graph, 'triangle-vertices', 'float32x2', 6)}
    });
    memory.write(
      parameters,
      getGPUGridGeneratorParameterValues({
        minX: 2 ** 127,
        minY: 0,
        cellWidth: 2 ** 105,
        cellHeight: 1
      })
    );
    executeCommandNodesOnCPU(triangle.getCommandNodes(graph), memory);
    expect(memory.readFloat32(centers)).toEqual(
      Float32Array.of(2 ** 127 + 2 ** 104, 1 / 3, 2 ** 127 + 2 ** 105, 2 / 3)
    );

    const positions = createTransientView(graph, 'square-vertices', 'float32x2', 8);
    const corners = createTransientView(graph, 'square-corners', 'float32x2', 6);
    const square = new GPUGridGenerator({
      id: 'square',
      gridType: 'square',
      columns: 2,
      rows: 1,
      parameters,
      output: {positions, corners}
    });
    const magnitude = 2 ** 127;
    memory.write(
      parameters,
      getGPUGridGeneratorParameterValues({
        minX: -magnitude,
        minY: 0,
        cellWidth: magnitude,
        cellHeight: 1
      })
    );
    executeCommandNodesOnCPU(square.getCommandNodes(graph), memory);
    expect(memory.readFloat32(positions)).toEqual(
      Float32Array.of(
        -magnitude,
        0,
        0,
        0,
        0,
        1,
        -magnitude,
        1,
        0,
        0,
        magnitude,
        0,
        magnitude,
        1,
        0,
        1
      )
    );
    expect(memory.readFloat32(corners)).toEqual(
      Float32Array.of(-magnitude, 0, 0, 0, magnitude, 0, -magnitude, 1, 0, 1, magnitude, 1)
    );
  } finally {
    device.destroy();
  }
});

it.each([
  ['pointy', 'width'],
  ['flat', 'width'],
  ['pointy', 'radius'],
  ['flat', 'radius']
] as const)('keeps %s hex centers finite along the %s axis', (hexOrientation, axis) => {
  const flat = hexOrientation === 'flat';
  const alongWidth = axis === 'width';
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const parameters = createTransientView(graph, 'parameters', 'float32', 4);
  const centers = createTransientView(graph, 'centers', 'float32x2', 3);
  const positions = createTransientView(graph, 'vertices', 'float32x2', 18);
  const memory = createCPUGraphMemory();
  try {
    const grid = new GPUGridGenerator({
      gridType: 'hex',
      hexOrientation,
      columns: flat === alongWidth ? 1 : 3,
      rows: flat === alongWidth ? 3 : 1,
      parameters,
      output: {centers, positions}
    });
    const width = 2 ** 127;
    const [alongOrigin, acrossOrigin] = alongWidth ? [-1.5 * width, 0] : [0, -1.25 * width];
    memory.write(
      parameters,
      getGPUGridGeneratorParameterValues({
        minX: flat ? acrossOrigin : alongOrigin,
        minY: flat ? alongOrigin : acrossOrigin,
        cellWidth: width,
        cellHeight: width
      })
    );
    executeCommandNodesOnCPU(grid.getCommandNodes(graph), memory);
    expect([...memory.readFloat32(positions)].every(Number.isFinite)).toBe(true);
    const radius = width / Math.sqrt(3);
    const expected = Array.from({length: 3}, (_, index) => {
      const along = alongWidth ? (index - 1) * width : (0.5 + 0.5 * (index & 1)) * width;
      const across = alongWidth ? radius : acrossOrigin + (1 + 1.5 * index) * radius;
      return flat ? [across, along] : [along, across];
    }).flat();
    const actual = memory.readFloat32(centers);
    for (const [index, value] of expected.entries()) {
      // Normalize the error before comparing so the tolerance applies across both axes.
      expect(Math.abs(actual[index] - value) / width).toBeLessThan(2 ** -22);
    }
  } finally {
    device.destroy();
  }
});

it('keeps the previous lattice and center words over ordinary float32 settings', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const parameters = createTransientView(graph, 'parameters', 'float32', 4);
  const memory = createCPUGraphMemory();
  const round = Math.fround;
  const words = (values: number[]) => new Uint32Array(Float32Array.from(values).buffer);
  try {
    const squarePositions = createTransientView(graph, 'square-vertices', 'float32x2', 24);
    const corners = createTransientView(graph, 'corners', 'float32x2', 12);
    const trianglePositions = createTransientView(graph, 'triangle-vertices', 'float32x2', 36);
    const centers = createTransientView(graph, 'triangle-centers', 'float32x2', 12);
    const hexagon = (['pointy', 'flat'] as const).map(hexOrientation => {
      const positions = createTransientView(graph, `${hexOrientation}-positions`, 'float32x2', 36);
      const corners = createTransientView(graph, `${hexOrientation}-corners`, 'float32x2', 22);
      const centers = createTransientView(graph, `${hexOrientation}-centers`, 'float32x2', 6);
      const grid = new GPUGridGenerator({
        id: hexOrientation,
        gridType: 'hex',
        hexOrientation,
        columns: 3,
        rows: 2,
        parameters,
        output: {positions, corners, centers}
      });
      return {hexOrientation, positions, corners, centers, nodes: grid.getCommandNodes(graph)};
    });
    const nodes = [
      ...hexagon.flatMap(grid => grid.nodes),
      ...new GPUGridGenerator({
        id: 'square',
        gridType: 'square',
        columns: 3,
        rows: 2,
        parameters,
        output: {positions: squarePositions, corners}
      }).getCommandNodes(graph),
      ...new GPUGridGenerator({
        id: 'triangle',
        gridType: 'triangle',
        columns: 3,
        rows: 2,
        parameters,
        output: {positions: trianglePositions, centers}
      }).getCommandNodes(graph)
    ];
    for (let sample = -4; sample <= 4; sample++) {
      const settings = Float32Array.of(
        sample * 1.37,
        -sample * 0.79,
        2 ** sample * 0.13,
        2 ** -sample * 0.29
      );
      memory.write(parameters, settings);
      executeCommandNodesOnCPU(nodes, memory);
      const [originX, originY, width, height] = settings;
      const point = (column: number, row: number, spacing = width) => [
        round(originX + round(column * spacing)),
        round(originY + round(row * height))
      ];
      const squareVertices: number[] = [];
      const triangleVertices: number[] = [];
      const triangleCenters: number[] = [];
      const halfWidth = round(0.5 * width);
      for (let row = 0; row < 2; row++) {
        for (let column = 0; column < 3; column++) {
          squareVertices.push(
            ...point(column, row),
            ...point(column + 1, row),
            ...point(column + 1, row + 1),
            ...point(column, row + 1)
          );
          const step = 2 * column + (row & 1);
          for (const vertices of [
            [
              point(step, row, halfWidth),
              point(step + 2, row, halfWidth),
              point(step + 1, row + 1, halfWidth)
            ],
            [
              point(step + 2, row, halfWidth),
              point(step + 3, row + 1, halfWidth),
              point(step + 1, row + 1, halfWidth)
            ]
          ]) {
            triangleVertices.push(...vertices.flat());
            for (const axis of [0, 1]) {
              triangleCenters.push(
                round(round(round(vertices[0][axis] + vertices[1][axis]) + vertices[2][axis]) / 3)
              );
            }
          }
        }
      }
      expect(memory.readUint32(squarePositions)).toEqual(words(squareVertices));
      expect(memory.readUint32(trianglePositions)).toEqual(words(triangleVertices));
      expect(memory.readUint32(centers)).toEqual(words(triangleCenters));
      expect(memory.readUint32(corners)).toEqual(
        words(
          Array.from({length: 12}, (_, index) => point(index % 4, Math.floor(index / 4))).flat()
        )
      );
      for (const {hexOrientation, positions, corners, centers} of hexagon) {
        const flat = hexOrientation === 'flat';
        const horizontal = [1, 0, -1, -1, 0, 1];
        const vertical = [1, 2, 1, -1, -2, -1];
        const vertices: number[] = [];
        const previousCenters: number[] = [];
        const circumradius = round(width / round(1.7320508));
        for (let row = 0; row < 2; row++) {
          for (let column = 0; column < 3; column++) {
            const latticeColumn = flat ? row : column;
            const latticeRow = flat ? column : row;
            const along = round(
              round(halfWidth + round(latticeColumn * width)) + (latticeRow & 1 ? halfWidth : 0)
            );
            const across = round(circumradius + round(round(latticeRow * 1.5) * circumradius));
            previousCenters.push(
              round(originX + (flat ? across : along)),
              round(originY + (flat ? along : across))
            );
            for (let corner = 0; corner < 6; corner++) {
              const slot = flat ? (7 - corner) % 6 : corner;
              const horizontalIndex = 2 * latticeColumn + (latticeRow & 1) + horizontal[slot] + 1;
              const verticalIndex = 3 * latticeRow + vertical[slot] + 2;
              const horizontalOffset = round(horizontalIndex * halfWidth);
              const verticalOffset = round(verticalIndex * round(halfWidth / round(1.7320508)));
              vertices.push(
                round(originX + (flat ? verticalOffset : horizontalOffset)),
                round(originY + (flat ? horizontalOffset : verticalOffset))
              );
            }
          }
        }
        const vertexWords = words(vertices);
        expect(memory.readUint32(positions)).toEqual(vertexWords);
        expect(memory.readUint32(centers)).toEqual(words(previousCenters));
        const pairs = (coordinates: Uint32Array) =>
          new Set(
            Array.from(
              {length: coordinates.length / 2},
              (_, index) => `${coordinates[2 * index]},${coordinates[2 * index + 1]}`
            )
          );
        expect(pairs(memory.readUint32(corners))).toEqual(pairs(vertexWords));
      }
    }
  } finally {
    device.destroy();
  }
});

it('GPUGridGenerator validates corner output capacities, types, dependencies and graph ownership', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `corner-view-${serial++}`, format, length);
  const base: GPUGridGeneratorProps = {
    gridType: 'square',
    columns: 2,
    rows: 3,
    parameters: view('float32', 4),
    output: {corners: view('float32x2', 12)}
  };
  const extent = {
    kind: 'polygons' as const,
    positions: view('float32x2', 4),
    featureOffsets: view('uint32', 2),
    polygonOffsets: view('uint32', 2),
    ringOffsets: view('uint32', 2)
  };
  expect(new GPUGridGenerator(base).cornerCount).toBe(12);
  expect(new GPUGridGenerator(base).getCommandNodes(graph).map(node => node.id)).toEqual([
    'grid-generator-corners'
  ]);
  for (const gridType of ['triangle', 'point'] as const) {
    expect(() => new GPUGridGenerator({...base, gridType})).toThrow(/output.corners/);
  }
  expect(() => new GPUGridGenerator({...base, output: {corners: view('float32x2', 11)}})).toThrow(
    /output.corners/
  );
  expect(
    () => new GPUGridGenerator({...base, output: {corners: view('uint32', 12) as never}})
  ).toThrow();
  expect(() => new GPUGridGenerator({...base, extent})).toThrow(/intersection/);
  expect(
    () =>
      new GPUGridGenerator({
        ...base,
        output: {...base.output, cornerIntersects: view('uint32', 12)}
      })
  ).toThrow(/intersection/);
  expect(
    () =>
      new GPUGridGenerator({
        ...base,
        extent,
        output: {...base.output, cornerIntersects: view('uint32', 11)}
      })
  ).toThrow(/one row per/);
  expect(
    () =>
      new GPUGridGenerator({
        ...base,
        extent,
        output: {positions: view('float32x2', 24), cornerIntersects: view('uint32', 12)}
      })
  ).toThrow(/one row per/);
  expect(
    () =>
      new GPUGridGenerator({
        ...base,
        extent,
        output: {...base.output, intersects: view('uint32', 6)}
      })
  ).toThrow(/cell geometry/);
  expect(
    new GPUGridGenerator({
      ...base,
      extent,
      output: {...base.output, cornerIntersects: view('uint32', 12)}
    })
      .getCommandNodes(graph)
      .map(node => node.id)
  ).toEqual([
    'grid-generator-corners',
    'grid-generator-extent-bounds-initialize',
    'grid-generator-extent-bounds',
    'grid-generator-corner-intersects'
  ]);
  const otherGraph = new GPUCommandGraph(device);
  const foreignCorners = createTransientView(otherGraph, 'foreign-corners', 'float32x2', 12);
  expect(() =>
    new GPUGridGenerator({...base, output: {corners: foreignCorners}}).getCommandNodes(graph)
  ).toThrow();
  device.destroy();
});

it('GPUGridGenerator polygon and corner kernels parse for every grid type', () => {
  const device = createNullWebGPUDevice();
  for (const [gridType, hexOrientation] of [
    ['square', undefined],
    ['hex', undefined],
    ['hex', 'flat'],
    ['triangle', undefined]
  ] as const) {
    const graph = new GPUCommandGraph(device);
    const columns = 3;
    const rows = 2;
    const generator = new GPUGridGenerator({
      gridType,
      hexOrientation,
      columns,
      rows,
      parameters: createTransientView(graph, 'parameters', 'float32', 4),
      output: {
        positions: createTransientView(
          graph,
          'positions',
          'float32x2',
          getGPUGridCellCount(gridType, columns, rows) * getGPUGridVerticesPerCell(gridType)
        ),
        centers: createTransientView(
          graph,
          'centers',
          'float32x2',
          getGPUGridCellCount(gridType, columns, rows)
        ),
        ...(gridType === 'triangle'
          ? {}
          : {
              corners: createTransientView(
                graph,
                'corners',
                'float32x2',
                getGPUGridCornerCount(gridType, columns, rows)
              )
            })
      }
    });
    const kernels = getGPUCommandNodeKernelSources(generator.getCommandNodes(graph));
    expect(kernels.length).toBeGreaterThan(0);
    for (const kernel of kernels) {
      expect(() => new WgslReflect(kernel.source), `${gridType} ${kernel.id}`).not.toThrow();
    }
  }
  device.destroy();
});

// GEO-109: the kernels place cells with f32 lattice indices, exact only up to 2^24, so a one-row
// square grid of 2^24 + 2 columns used to repeat cell positions silently. Closed-form limits:
// square/point `column + 1 <= 2^24`; triangle `2 * columns + 2 <= 2^24`; pointy hex
// `2 * columns + 1 <= 2^24` and `3 * rows + 1 <= 2^24` (flat hex swaps the axes).
it('GPUGridGenerator rejects columns and rows whose lattice indices float32 cannot represent', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let serial = 0;
  const create = (
    gridType: 'square' | 'point' | 'triangle' | 'hex',
    columns: number,
    rows: number,
    hexOrientation?: 'pointy' | 'flat'
  ) => {
    const cellCount = getGPUGridCellCount(gridType, columns, rows);
    const vertexCount = cellCount * getGPUGridVerticesPerCell(gridType);
    return new GPUGridGenerator({
      gridType,
      columns,
      rows,
      hexOrientation,
      parameters: createTransientView(graph, `limit-parameters-${serial++}`, 'float32', 4),
      output:
        gridType === 'point'
          ? {
              centers: createTransientView(
                graph,
                `limit-centers-${serial++}`,
                'float32x2',
                cellCount
              )
            }
          : {
              positions: createTransientView(
                graph,
                `limit-positions-${serial++}`,
                'float32x2',
                vertexCount
              )
            }
    });
  };
  const exact = 2 ** 24;
  const cases: [Parameters<typeof create>, 'columns' | 'rows', number][] = [
    [['point', exact / 2, 1], 'columns', exact / 2],
    [['square', exact, 1], 'columns', exact],
    [['square', 1, exact], 'rows', exact],
    [['triangle', exact / 2 - 1, 1], 'columns', exact / 2 - 1],
    [['triangle', 1, exact], 'rows', exact],
    [['hex', 8388607, 1], 'columns', 8388607],
    [['hex', 1, 5592405], 'rows', 5592405],
    [['hex', 5592405, 1, 'flat'], 'columns', 5592405],
    [['hex', 1, 8388607, 'flat'], 'rows', 8388607]
  ];
  for (const [[gridType, columns, rows, orientation], name, maximum] of cases) {
    const label = `${gridType} ${orientation ?? ''} ${name}`;
    expect(() => create(gridType, columns, rows, orientation), label).not.toThrow();
    const larger: [number, number] = name === 'columns' ? [columns + 1, rows] : [columns, rows + 1];
    expect(() => create(gridType, ...larger, orientation), label).toThrow(
      gridType === 'point'
        ? new RegExp(`${name}.*at most ${maximum}`)
        : `grid-generator ${name} must be an integer in [1, ${maximum}]`
    );
  }
  // The finding's reproduction: one row of 2^24 + 2 square cells.
  expect(() => create('square', exact + 2, 1)).toThrow(/columns must be an integer/);
});

it('admits exact half-cell center indices separately from square integer corners', () => {
  // Binary32 has 24 significand bits. Half-integers are exact only below 2^23;
  // round-to-even at columns 8388609 and 8388610 maps both unit centers to 8388610.
  expect([8388609, 8388610].map(column => Math.fround(Math.fround(column) + 0.5))).toEqual([
    8388610, 8388610
  ]);
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  expect(() => GPUGridGenerator.getMaximumAxisCellCounts({gridType: 'unknown' as never})).toThrow(
    /gridType.*square.*point.*received unknown/
  );
  expect(() =>
    GPUGridGenerator.getMaximumAxisCellCounts({gridType: 'hex', hexOrientation: 'unknown' as never})
  ).toThrow(/pointy.*flat.*received unknown/);
  expect(GPUGridGenerator.getMaximumAxisCellCounts({gridType: 'point'})).toEqual({
    columns: 8388608,
    rows: 8388608
  });
  expect(GPUGridGenerator.getMaximumAxisCellCounts({gridType: 'square', centers: true})).toEqual({
    columns: 8388608,
    rows: 8388608
  });
  expect(GPUGridGenerator.getMaximumAxisCellCounts({gridType: 'square'})).toEqual({
    columns: 16777216,
    rows: 16777216
  });
  const parameters = createTransientView(graph, 'parameters', 'float32', 4);
  const centers = createTransientView(graph, 'centers', 'float32x2', 1);
  try {
    for (const gridType of ['point', 'square'] as const) {
      for (const axis of ['columns', 'rows'] as const) {
        expect(
          () =>
            new GPUGridGenerator({
              gridType,
              columns: axis === 'columns' ? 8388609 : 1,
              rows: axis === 'rows' ? 8388609 : 1,
              parameters,
              output: {centers}
            })
        ).toThrow(new RegExp(`${axis}.*8388608.*received 8388609`));
      }
    }
  } finally {
    device.destroy();
  }
});

it('N2 sizing helpers reject unknown grid types and state their supported values', () => {
  expect(() => getGPUGridVerticesPerCell('hexagonal' as never)).toThrow(
    /square.*hex.*triangle.*point.*hexagonal/
  );
  expect(() => getGPUGridCellCount('hexagonal' as never, 2, 3)).toThrow(
    /square.*hex.*triangle.*point.*hexagonal/
  );
  expect(() => getGPUGridCornerCount('hexagonal' as never, 2, 3)).toThrow(/square.*hex.*hexagonal/);
  expect(() => getGPUGridCornerCount('point' as never, 2, 3)).toThrow(
    /square.*hex.*received point/
  );
  expect(getGPUGridCellCount('hex', 2, 3)).toBe(6);
  expect(getGPUGridCornerCount('hex', 2, 3)).toBe(22);
  expect(getGPUGridCellCount('triangle', 2, 3)).toBe(12);
  expect(getGPUGridCornerCount('square', 2, 3)).toBe(12);
});

it('rejects a cell geometry and its extent mask on one buffer at disjoint aligned offsets', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const buffer = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  const description = {byteLength: 512, usage: Buffer.STORAGE};
  const first = graph.importBuffer({id: 'mask-first', ...description}, buffer);
  const second = graph.importBuffer({id: 'mask-second', ...description}, buffer);
  const extent = {
    kind: 'polygons' as const,
    positions: createTransientView(graph, 'mask-extent', 'float32x2', 4),
    featureOffsets: createTransientView(graph, 'mask-feature-offsets', 'uint32', 2),
    polygonOffsets: createTransientView(graph, 'mask-polygon-offsets', 'uint32', 2),
    ringOffsets: createTransientView(graph, 'mask-ring-offsets', 'uint32', 2)
  };
  const parameters = createTransientView(graph, 'mask-parameters', 'float32', 4);
  try {
    for (const [gridType, geometryName, maskName, geometryLength, maskLength] of [
      ['square', 'positions', 'intersects', 4, 1],
      ['square', 'corners', 'cornerIntersects', 4, 4],
      ['point', 'centers', 'intersects', 1, 1]
    ] as const) {
      const geometry = graph.createDataView(first, {format: 'float32x2', length: geometryLength});
      const mask = graph.createDataView(second, {
        format: 'uint32',
        length: maskLength,
        byteOffset: 256
      });
      const id = `mask-${gridType}-${maskName}`;
      const output = {
        ...(geometryName === 'corners'
          ? {positions: createTransientView(graph, `${id}-positions`, 'float32x2', 4)}
          : {}),
        [geometryName]: geometry,
        [maskName]: mask
      };
      expect(
        () =>
          new GPUGridGenerator({
            id,
            gridType,
            columns: 1,
            rows: 1,
            parameters,
            extent,
            output
          } as GPUGridGeneratorProps)
      ).toThrow(
        new RegExp(
          `^${id} output\\.${maskName} must not share a buffer with read-only output\\.${geometryName}`
        )
      );
    }
    // Writable outputs of separate dispatches may still share one buffer at disjoint ranges.
    const positions = graph.createDataView(first, {format: 'float32x2', length: 4});
    const corners = graph.createDataView(second, {
      format: 'float32x2',
      length: 4,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUGridGenerator({
          id: 'mask-legal-packing',
          gridType: 'square',
          columns: 1,
          rows: 1,
          parameters,
          output: {positions, corners}
        })
    ).not.toThrow();
  } finally {
    buffer.destroy();
    device.destroy();
  }
});
