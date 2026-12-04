// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUPointCloudICPParameterValues,
  GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH,
  GPUPointCloudICP
} from '@luma-contributors/analysis/pointcloud-analysis';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {POINT_CLOUD_NORM_FP64_MODULE} from '../../src/pointcloud-analysis/operations/pointcloud-norm-comparison-wgsl';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

// Before exact refinement, the ambiguous-key path at ordinary scales compared these two words.
const LEGACY_POINT_CLOUD_NORM_WGSL = `
fn legacyPointCloudNormKeysSeparated(first: f32, second: f32) -> bool {
  let firstKey = bitcast<u32>(first) & 0x7fffffffu;
  let secondKey = bitcast<u32>(second) & 0x7fffffffu;
  if (min(firstKey, secondKey) < 0x00800000u) { return false; }
  return max(firstKey, secondKey) - min(firstKey, secondKey) > 64u;
}
fn pointCloudSquaredNorm(candidate: vec3f, query: vec3f, scale: f32) -> vec2f {
  let differenceX = mul_fp64(sub_fp64(vec2f(candidate.x, 0.0), vec2f(query.x, 0.0)), vec2f(scale, 0.0));
  let differenceY = mul_fp64(sub_fp64(vec2f(candidate.y, 0.0), vec2f(query.y, 0.0)), vec2f(scale, 0.0));
  let differenceZ = mul_fp64(sub_fp64(vec2f(candidate.z, 0.0), vec2f(query.z, 0.0)), vec2f(scale, 0.0));
  return sum_fp64(sum_fp64(mul_fp64(differenceX, differenceX), mul_fp64(differenceY, differenceY)), mul_fp64(differenceZ, differenceZ));
}
fn compareLegacyPointCloudNorms(first: vec3f, firstQuery: vec3f, second: vec3f, secondQuery: vec3f) -> i32 {
  let maximumDifference = max(abs(first - firstQuery), abs(second - secondQuery));
  let magnitude = max(max(maximumDifference.x, maximumDifference.y), maximumDifference.z);
  let exponent = max((bitcast<u32>(magnitude) >> 23u) & 255u, 1u);
  let scale = bitcast<f32>(max(254u - exponent, 1u) << 23u);
  let firstNorm = pointCloudSquaredNorm(first, firstQuery, scale);
  let secondNorm = pointCloudSquaredNorm(second, secondQuery, scale);
  if (firstNorm.x < secondNorm.x || (firstNorm.x == secondNorm.x && firstNorm.y < secondNorm.y)) { return -1; }
  if (firstNorm.x > secondNorm.x || (firstNorm.x == secondNorm.x && firstNorm.y > secondNorm.y)) { return 1; }
  return 0;
}
`;

function getCorrespondence(
  targetPositions: number[],
  indexed: boolean,
  resident: boolean,
  {
    sourcePosition = [0, 0, 0],
    initialTransform = undefined as readonly number[] | undefined,
    useLegacyNorm = false
  } = {}
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const memory = createCPUGraphMemory();
    const source = createTransientView(graph, 'source', 'float32x3', 1);
    const target = createTransientView(graph, 'target', 'float32x3', targetPositions.length / 3);
    const parameters = resident
      ? createTransientView(graph, 'parameters', 'float32', GPU_POINT_CLOUD_ICP_PARAMETER_LENGTH)
      : undefined;
    const output = {
      transform: createTransientView(graph, 'transform', 'float32', 16),
      history: createTransientView(graph, 'history', 'float32x3', 1),
      inlierMask: createTransientView(graph, 'inlier-mask', 'uint32', 1),
      status: createTransientView(graph, 'status', 'uint32', 1)
    };
    memory.write(source, sourcePosition);
    memory.write(target, targetPositions);
    const maximumDistance = resident ? 0.5 : 1;
    if (parameters)
      memory.write(
        parameters,
        getGPUPointCloudICPParameterValues({maximumDistance: 1, initialTransform})
      );
    const contributor = new GPUPointCloudICP({
      source,
      target,
      parameters,
      initialTransform,
      maximumDistance,
      maximumIterations: 1,
      output,
      targetGrid: indexed ? {origin: [-2, -2, -2], cellSize: 4, dimensions: [1, 1, 1]} : undefined
    });
    const nodes = contributor.getCommandNodes(graph);
    const finalMatch = getWGSLKernelNodeRecord(graph, `${contributor.id}-match-1`)!;
    const getBinding = (name: string) =>
      finalMatch.bindings.find(binding => binding.name === name)!.view;
    if (indexed) {
      // Every target is in the only cell. Seed the exact index, since the upstream sort uses
      // workgroup barriers that the interpreter cannot execute.
      memory.write(getBinding('offsets'), Uint32Array.of(0, target.length));
      memory.write(
        getBinding('sortedIndices'),
        Uint32Array.from({length: target.length}, (_, row) => row)
      );
    }
    executeCommandNodesOnCPU(
      nodes
        .filter(node => !node.id.startsWith(`${contributor.id}-target-index`))
        .map(node => {
          if ((!indexed && !useLegacyNorm) || !node.id.startsWith(`${contributor.id}-match-`))
            return node;
          const record = getWGSLKernelNodeRecord(graph, node.id)!;
          let declarations = record.declarations!;
          if (indexed) {
            // The interpreter only accepts scalar select conditions. Evaluate the same
            // comparison and choice independently on each axis of the search window.
            const vectorSelect =
              'select(vec3f(offset), vec3f(0.0), abs(position) >= vec3f(0x1p+127f))';
            expect(declarations).toContain(vectorSelect);
            const scalarSelects = ['x', 'y', 'z'].map(
              axis => `select(offset, 0.0, abs(position.${axis}) >= 0x1p+127f)`
            );
            declarations = declarations.replace(vectorSelect, `vec3f(${scalarSelects.join(', ')})`);
          }
          if (useLegacyNorm) {
            declarations =
              LEGACY_POINT_CLOUD_NORM_WGSL +
              declarations
                .replaceAll('comparePointCloudNorms(point', 'compareLegacyPointCloudNorms(point')
                .replaceAll(
                  'pointCloudNormKeysSeparated(distance,',
                  'legacyPointCloudNormKeysSeparated(distance,'
                );
          }
          return createWGSLKernelNode(graph, {
            ...record,
            constants: undefined,
            workgroupSize: record.workgroupSize[0],
            ...(useLegacyNorm && {modules: [POINT_CLOUD_NORM_FP64_MODULE]}),
            declarations
          });
        }),
      memory
    );
    return {
      inlier: memory.readUint32(output.inlierMask)[0],
      target: Array.from(memory.readFloat32(getBinding('matches')))
    };
  } finally {
    device.destroy();
  }
}

const ROUNDED_TIE_OFFSET = 2 ** -13;
const ORDINARY_POINT_SET_COUNT = 16;
const ORDINARY_TARGET_COUNT = 8;
const MAXIMUM_FLOAT32 = 2 ** 128 - 2 ** 104;

for (const resident of [false, true]) {
  it(`ICP accepts both finite source endpoints and rejects pose overflow, resident=${resident}`, () => {
    for (const endpoint of [MAXIMUM_FLOAT32, -MAXIMUM_FLOAT32]) {
      const sourcePosition = [endpoint, 0, 0];
      expect(getCorrespondence(sourcePosition, false, resident, {sourcePosition})).toEqual({
        inlier: 1,
        target: sourcePosition
      });

      // Both the source and translation fit in f32, but their sum does not.
      const initialTransform = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, endpoint, 0, 0, 1];
      expect(Math.fround(endpoint + endpoint)).toBe(Math.sign(endpoint) * Infinity);
      expect(
        getCorrespondence(sourcePosition, false, resident, {sourcePosition, initialTransform})
          .inlier
      ).toBe(0);
    }
  });
}

function getOrdinaryPointSets() {
  let randomState = 20261201;
  const sample = () => {
    randomState = (Math.imul(randomState, 1664525) + 1013904223) >>> 0;
    return (randomState >>> 20) / 4096;
  };
  return Array.from({length: ORDINARY_POINT_SET_COUNT}, (_, set) => {
    // Jitter disjoint distance bands and rotate their row order. Both the closest row
    // and points outside the unit radius appear at different indices across the sets.
    const sourcePosition = Array.from({length: 3}, () => (sample() - 0.5) / 2);
    const targets = Array.from({length: ORDINARY_TARGET_COUNT}, (_, row) => [
      sourcePosition[0] + (((row + set) % ORDINARY_TARGET_COUNT) + 1) * (5 / 32) + sample() / 64,
      sourcePosition[1] + (sample() - 0.5) / 16,
      sourcePosition[2] + (sample() - 0.5) / 16
    ]);
    return {sourcePosition, targets};
  });
}

for (const indexed of [false, true]) {
  for (const resident of [false, true]) {
    it(`ICP excludes an outside-only rounded tie, indexed=${indexed}, resident=${resident}`, () => {
      expect(Math.fround(1 + ROUNDED_TIE_OFFSET ** 2)).toBe(1);
      expect(getCorrespondence([1, ROUNDED_TIE_OFFSET, 0], indexed, resident).inlier).toBe(0);
    });

    it(`ICP selects the closer target before breaking ties, indexed=${indexed}, resident=${resident}`, () => {
      expect(
        getCorrespondence([1, ROUNDED_TIE_OFFSET, 0, 1, 0, 0], indexed, resident).target
      ).toEqual([1, 0, 0]);
      // Both candidates now pass the cutoff. The subtler distance still decides the winner.
      expect(
        getCorrespondence([0.5, ROUNDED_TIE_OFFSET, 0, 0.5, 0, 0], indexed, resident).target
      ).toEqual([0.5, 0, 0]);
      expect(getCorrespondence([0.5, 0, 0, 0, 0.5, 0], indexed, resident).target).toEqual([
        0.5, 0, 0
      ]);
    });

    it(`ICP separates targets whose two-word norms round to a tie, indexed=${indexed}, resident=${resident}`, () => {
      const nearer = [0.5, Math.fround(0.3), 2 ** -23];
      const farther = [0.5, Math.fround(0.3), 2 ** -23 + 2 ** -46];
      expect(getCorrespondence([...farther, ...nearer], indexed, resident)).toEqual({
        inlier: 1,
        target: nearer
      });
    });

    it(`ICP chooses the lower row ID for exact norm permutations, indexed=${indexed}, resident=${resident}`, () => {
      const lowerRow = [0.5, Math.fround(0.4), Math.fround(0.12345)];
      const higherRow = [lowerRow[2], lowerRow[1], lowerRow[0]];
      expect(getCorrespondence([...lowerRow, ...higherRow], indexed, resident)).toEqual({
        inlier: 1,
        target: lowerRow
      });
    });

    it(`ICP distinguishes tiny squared offsets at the cutoff and in nearest-row selection, indexed=${indexed}, resident=${resident}`, () => {
      const tiny = 2 ** -80;
      expect(Math.fround(tiny ** 2)).toBe(0);
      expect(getCorrespondence([1, tiny, 0], indexed, resident).inlier).toBe(0);
      expect(getCorrespondence([1, tiny, 0, 1, 0, 0], indexed, resident)).toEqual({
        inlier: 1,
        target: [1, 0, 0]
      });
      expect(
        getCorrespondence([0.5, 2 * tiny, 0, 0.5, tiny, tiny], indexed, resident).target
      ).toEqual([0.5, tiny, tiny]);
      // A shared small coordinate cancels in one row. In the other row the signs are opposite.
      const sourcePosition = [0, tiny, 0];
      expect(
        getCorrespondence([1, -tiny, 0, 1, tiny, 0], indexed, resident, {sourcePosition})
      ).toEqual({inlier: 1, target: [1, tiny, 0]});
    });

    it(`keeps a tiny squared displacement exposed by coordinate cancellation, indexed=${indexed}, resident=${resident}`, () => {
      const baseline = 2 ** -12;
      const middle = 2 ** -13;
      const nearer = [0.5, baseline, middle];
      const farther = [0.5, baseline + 2 ** -35, middle];
      expect(
        getCorrespondence([...farther, ...nearer], indexed, resident, {
          sourcePosition: [0, baseline, 0]
        }).target
      ).toEqual(nearer);
    });

    it(`preserves legacy correspondence words on ordinary scales, indexed=${indexed}, resident=${resident}`, () => {
      for (const offset of [2 ** -14, 2 ** -12, 2 ** -6, -(2 ** -14), -(2 ** -6)]) {
        const targets = [0.5, offset, 0, 0.5, 0, 0, 1, offset, 0, 1, 0, 0];
        const actual = getCorrespondence(targets, indexed, resident);
        const legacy = getCorrespondence(targets, indexed, resident, {useLegacyNorm: true});
        expect(actual.inlier).toBe(legacy.inlier);
        expect(new Uint32Array(Float32Array.from(actual.target).buffer)).toEqual(
          new Uint32Array(Float32Array.from(legacy.target).buffer)
        );
      }
    });

    it(`preserves selected rows on ${ORDINARY_POINT_SET_COUNT} seeded point sets, indexed=${indexed}, resident=${resident}`, () => {
      for (const {sourcePosition, targets} of getOrdinaryPointSets()) {
        const distances = targets.map(target =>
          target.reduce(
            (sum, coordinate, axis) => sum + (coordinate - sourcePosition[axis]) ** 2,
            0
          )
        );
        const orderedDistances = [...distances, 1].sort((first, second) => first - second);
        expect(
          orderedDistances
            .slice(1)
            .every((distance, index) => distance - orderedDistances[index] > 1 / 1024)
        ).toBe(true);
        const getSelectedRow = (coordinates: number[]) =>
          targets.findIndex(target => target.every((value, axis) => value === coordinates[axis]));
        const actual = getCorrespondence(targets.flat(), indexed, resident, {sourcePosition});
        const legacy = getCorrespondence(targets.flat(), indexed, resident, {
          sourcePosition,
          useLegacyNorm: true
        });
        expect(actual.inlier).toBe(1);
        expect(legacy.inlier).toBe(1);
        expect(getSelectedRow(actual.target)).toBe(getSelectedRow(legacy.target));
        expect(getSelectedRow(actual.target)).toBe(distances.indexOf(orderedDistances[0]));
      }
    });
  }
}
