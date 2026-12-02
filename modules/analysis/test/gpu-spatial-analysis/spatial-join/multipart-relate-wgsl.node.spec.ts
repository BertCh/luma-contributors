// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getSpatialRelateWGSL,
  SPATIAL_RELATE_WORKGROUP_SIZE
} from '../../../src/gpu-spatial-analysis/spatial-join/spatial-relate-wgsl';
import {
  formatGPUSpatialRelate,
  getPredicateRelatePatterns,
  getRelateMatchesWGSL,
  getSpatialKindDimension,
  packGPUSpatialRelate
} from '../../../src/gpu-spatial-analysis/spatial-join/spatial-relate-types';
import {
  getSpatialPredicateWGSL,
  type SpatialPredicateSide
} from '../../../src/gpu-spatial-analysis/spatial-join/spatial-predicate-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {MULTIPART_PREDICATE_FIXTURES} from './multipart-predicates-fixtures';
import {
  createMultipartCPUGeometry,
  type MultipartFixtureGeometry
} from './multipart-predicates-test-utils';

function executeSpatialWGSL(
  leftGeometry: MultipartFixtureGeometry,
  rightGeometry: MultipartFixtureGeometry,
  buildShader: (
    left: SpatialPredicateSide,
    right: SpatialPredicateSide
  ) => {
    declarations: string;
    body: string;
  }
): Uint32Array {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const bindings: WGSLKernelBinding[] = [];
    const describe = (
      prefix: 'left' | 'right',
      input: MultipartFixtureGeometry
    ): SpatialPredicateSide => {
      const geometry = createMultipartCPUGeometry(input);
      const bind = (suffix: string, values: Float32Array | Uint32Array) => {
        const name = prefix + suffix;
        const view = createTransientView(
          graph,
          name,
          suffix === 'Positions' ? 'float32x2' : 'uint32',
          Math.max(1, values.length / (suffix === 'Positions' ? 2 : 1))
        );
        memory.write(view, values);
        bindings.push({name, view, type: suffix === 'Positions' ? 'f32' : 'u32', access: 'read'});
      };
      bind('Positions', geometry.positions);
      if (geometry.kind === 'polygons') {
        bind('RingOffsets', geometry.ringOffsets!);
        bind('FeatureRings', Uint32Array.of(0, geometry.ringOffsets!.length - 1));
      } else {
        if (geometry.lineOffsets) bind('RingOffsets', geometry.lineOffsets);
        if (geometry.featureOffsets) bind('FeatureOffsets', geometry.featureOffsets);
      }
      return {
        prefix,
        kind: geometry.kind,
        vertexCount: geometry.positions.length / 2,
        ...(geometry.kind !== 'polygons' && geometry.featureOffsets
          ? {
              partCount:
                geometry.kind === 'points'
                  ? geometry.positions.length / 2
                  : geometry.lineOffsets!.length - 1
            }
          : {})
      };
    };
    const left = describe('left', leftGeometry);
    const right = describe('right', rightGeometry);
    const output = createTransientView(graph, 'words', 'uint32', 2);
    const node = createWGSLKernelNode(graph, {
      id: 'spatial-relationship',
      operation: 'SpatialRelationshipTest',
      variant: 'probe',
      bindings: [...bindings, {name: 'words', view: output, type: 'u32', access: 'read_write'}],
      invocationCount: 1,
      ...buildShader(left, right)
    });
    executeCommandNodesOnCPU([node], memory);
    return memory.readUint32(output);
  } finally {
    device.destroy();
  }
}

function executeRelate(
  leftGeometry: MultipartFixtureGeometry,
  rightGeometry: MultipartFixtureGeometry,
  route: 'scalar' | 'cooperative',
  predicate?: 'within' | 'contains'
): Uint32Array {
  return executeSpatialWGSL(leftGeometry, rightGeometry, (left, right) => {
    const patterns = predicate
      ? getPredicateRelatePatterns(
          predicate,
          getSpatialKindDimension(left.kind),
          getSpatialKindDimension(right.kind)
        )
      : [];
    return {
      declarations: `${getSpatialRelateWGSL(left, right)}
${getRelateMatchesWGSL(patterns)}`,
      // Run the production lane classifier, serially merging its packed cells. These small
      // fixtures use the plain edge scan. The headless spec checks the actual workgroup merge.
      body: `${
        route === 'scalar'
          ? 'let matrix = pairRelate(0u, 0u);'
          : `var matrix = 0u;
  relateStride = ${SPATIAL_RELATE_WORKGROUP_SIZE}u;
  for (var lane = 0u; lane < ${Math.max(left.vertexCount, right.vertexCount)}u; lane++) {
    relateLane = lane;
    let contribution = pairRelateLane(0u, 0u);
    matrix |= contribution & 0x80000000u;
    for (var cell = 0u; cell < 18u; cell += 2u) {
      let value = max((matrix >> cell) & 3u, (contribution >> cell) & 3u);
      matrix = (matrix & ~(3u << cell)) | (value << cell);
    }
  }`
      }
  words[wordsOffset] = matrix;
  words[wordsOffset + 1u] = select(0u, 1u, relateMatches(matrix));`
    };
  });
}

function executeFastPredicate(
  leftGeometry: MultipartFixtureGeometry,
  rightGeometry: MultipartFixtureGeometry,
  predicate: 'within' | 'contains'
): Uint32Array {
  return executeSpatialWGSL(leftGeometry, rightGeometry, (left, right) => ({
    declarations: getSpatialPredicateWGSL(left, right, predicate, 0),
    body: `let matched = pairMatches(0u, 0u);
  words[wordsOffset] = select(0u, 1u, matched);
  words[wordsOffset + 1u] = select(0u, 1u, uncertainOrientation);`
  }));
}

// Packed matrix words captured from the original shader, in Shapely fixture order.
const ORIGINAL_RELATE_WORDS = [
  0x31001, 0x30011, 0x30001, 0x30001, 0x31011, 0x31011, 0x31010, 0x31010, 0x31001, 0x30011, 0x36001,
  0x30421, 0x32004, 0x30060, 0x36011, 0x31421, 0x3b004, 0x30870, 0x3b011, 0x31831, 0x30102, 0x30102,
  0x30102, 0x30102, 0x36562, 0x36526, 0x36520, 0x36520, 0x36421, 0x36421, 0x36024, 0x32460, 0x3b462,
  0x36836, 0x3b108, 0x309b0, 0x3b426, 0x36872, 0x3b001, 0x30831, 0x3b230, 0x33a30, 0x3b083, 0x3083b,
  0x00000, 0x00000, 0x30126, 0x32142
];

for (const [index, fixture] of MULTIPART_PREDICATE_FIXTURES.entries()) {
  it(`scalar WGSL matches Shapely: ${fixture.name}`, () => {
    const [actual] = executeRelate(fixture.left, fixture.right, 'scalar');
    expect(actual, fixture.name).toBe(ORIGINAL_RELATE_WORDS[index]);
    if (!fixture.left.positions.length || !fixture.right.positions.length) {
      expect(actual, fixture.name).toBe(0);
    } else {
      expect(actual >>> 31, fixture.name).toBe(0);
      expect(formatGPUSpatialRelate(actual), fixture.name).toBe(fixture.matrix);
    }
  });
}

function line(length: number): MultipartFixtureGeometry {
  return {kind: 'lines', positions: [0, 0, length, 0], lineOffsets: [0, 2]};
}

function polygon(positions: number[]): MultipartFixtureGeometry {
  return {kind: 'polygons', positions, ringOffsets: [0, positions.length / 2]};
}

const SHORT_LENGTH = 2 ** -80;
const LONG_LENGTH = 2 ** 80;
const SQUARE = polygon([-1, -1, 1, -1, 1, 1, -1, 1]);
const NARROW_BOX = polygon([0, -1, SHORT_LENGTH, -1, SHORT_LENGTH, 1, 0, 1]);
// The first three quarters of the line follow the upper boundary, then enter the interior.
const STEP = LONG_LENGTH * 0.75;
const WIDE_POLYGON = polygon([0, 0, STEP, 0, STEP, 1, LONG_LENGTH, 1, LONG_LENGTH, -1, 0, -1]);

for (const {name, segment, area, forward, reverse} of [
  {
    name: 'squared-length underflow',
    segment: line(SHORT_LENGTH),
    area: SQUARE,
    forward: '1FF0FF212',
    reverse: '102FF1FF2'
  },
  {
    name: 'squared-length overflow',
    segment: line(LONG_LENGTH),
    area: WIDE_POLYGON,
    forward: '11FF0F212',
    reverse: '1F2101FF2'
  }
]) {
  for (const route of ['scalar', 'cooperative'] as const) {
    it(`${route} relate preserves line interior with ${name}`, () => {
      expect([
        [...executeRelate(segment, area, route, 'within')],
        [...executeRelate(area, segment, route, 'contains')]
      ]).toEqual([
        [packGPUSpatialRelate(forward), 1],
        [packGPUSpatialRelate(reverse), 1]
      ]);
    });
  }
}

for (const {name, segment, area} of [
  {name: 'squared-length underflow', segment: line(SHORT_LENGTH), area: NARROW_BOX},
  {name: 'squared-length overflow', segment: line(LONG_LENGTH), area: WIDE_POLYGON}
]) {
  it(`fast containment preserves line interior with ${name}`, () => {
    expect([
      [...executeFastPredicate(segment, area, 'within')],
      [...executeFastPredicate(area, segment, 'contains')]
    ]).toEqual([
      [1, 0],
      [1, 0]
    ]);
  });
}
