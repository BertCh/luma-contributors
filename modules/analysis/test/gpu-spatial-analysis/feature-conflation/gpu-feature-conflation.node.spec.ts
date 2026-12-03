// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {
  GPUFeatureConflation,
  GPU_FEATURE_CONFLATION_CHANGE as CHANGE,
  GPU_FEATURE_CONFLATION_NO_ROW as NO_ROW,
  getGPUFeatureConflationParameterValues,
  type GPUFeatureConflationParameters,
  type GPUFeatureConflationProps
} from '../../../src/gpu-spatial-analysis/feature-conflation/index';
import {
  CORE_PRIVATE_MEMORY_LIMIT_BYTES,
  createNullWebGPUDevice,
  getParsedKernelSources,
  getPrivateMemoryBytes,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {getReservedWGSLWords} from '../spatial-join/wgsl-reserved-words';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {createConflationProps, type ConflationTestFormat} from './feature-conflation-fixture';
import {building, referenceConflation, type Feature} from './feature-conflation-reference';
import {
  ALIGNED_WIDTH_PAIR,
  anisotropyScene,
  BOUNDARY_DEVIATION_PAIR,
  CENTROID_CANCELLATION_PAIR,
  CHANGE_SCENE,
  CHAIN_SCENE,
  GEOMETRY_SCENE,
  NEXT_FLOAT_ABOVE_HALF,
  ONE_THIRD_SPLIT_SCENE,
  PACKED_SPLIT_SCENE,
  ROUNDS_TO_HALF,
  THIN_RING_ROTATIONS,
  TIE_SCENE
} from './feature-conflation-scenes';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends ConflationTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = createConflationProps(
    [building(0, 0, 2, 1)],
    [building(1, 0, 3, 1)],
    4,
    view,
    view
  );
  return {device, graph, props, view};
}

function executeConflationPair(
  left: Feature,
  right: Feature,
  parameters: GPUFeatureConflationParameters = {}
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const view = <Format extends ConflationTestFormat>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const props = createConflationProps(
      [left],
      [right],
      1,
      (name, format, length, values) => {
        const input = view(name, format, length);
        memory.write(input, values);
        return input;
      },
      view
    );
    memory.write(props.parameters, getGPUFeatureConflationParameterValues(parameters));
    // The one-to-one classification doesn't require component propagation.
    const contributor = new GPUFeatureConflation({
      ...props,
      maximumVerticesPerFeature: 6,
      maximumIterations: 0
    });
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    const {output} = props;
    return {
      count: memory.readUint32(output.status.count)[0],
      invalidCount: memory.readUint32(output.status.invalidCount!)[0],
      unresolvedCount: memory.readUint32(output.status.unresolvedCount!)[0],
      scores: Array.from(memory.readFloat32(output.scores)),
      distances: Array.from(memory.readFloat32(output.distances)),
      validity: [
        memory.readUint32(output.left.validity)[0],
        memory.readUint32(output.right.validity)[0]
      ],
      matches: [
        memory.readUint32(output.left.matchRows)[0],
        memory.readUint32(output.right.matchRows)[0]
      ],
      classes: [
        memory.readUint32(output.left.changeClasses)[0],
        memory.readUint32(output.right.changeClasses)[0]
      ]
    };
  } finally {
    device.destroy();
  }
}

describe('GPUFeatureConflation executed precision regressions', () => {
  useCPUExecutorTestHooks();
  let restoreParser: () => void;
  beforeEach(() => {
    // wgsl_reflect gives bool arrays no storage. Use u32 flags for the exact determinant
    // and orientation in the interpreter so the same integer product limbs are evaluated.
    // Its vector mix also requires a vector weight.
    const parse = WgslParser.prototype.parse;
    const parser = vi.spyOn(WgslParser.prototype, 'parse').mockImplementation(function (
      this: WgslParser,
      source
    ) {
      if (typeof source !== 'string') return parse.call(this, source);
      return parse.call(
        this,
        source
          .replaceAll('array<bool, 6>', 'array<u32, 6>')
          .replaceAll('present[term] = true;', 'present[term] = 1u;')
          .replaceAll('if (!present[term])', 'if (present[term] == 0u)')
          .replaceAll('if (negatives[term])', 'if (negatives[term] != 0u)')
          .replaceAll(
            'negatives[term] = ((xBits[term] ^ yBits[term]) >> 31u) == 1u;',
            'negatives[term] = (xBits[term] ^ yBits[term]) >> 31u;'
          )
          .replaceAll(
            'mix(previous, current, previousDistance / denominator)',
            'mix(previous, current, vec2f(previousDistance / denominator))'
          )
      );
    });
    restoreParser = () => parser.mockRestore();
  });
  afterEach(() => restoreParser());
  it('keeps a thin concave ring valid and identical at every cyclic start', () => {
    for (const [start, rotated] of THIN_RING_ROTATIONS.entries()) {
      const result = executeConflationPair([[rotated]], [[THIN_RING_ROTATIONS[0]]], {
        searchDistance: 0
      });
      expect(result, `cyclic start ${start}`).toMatchObject({
        count: 1,
        invalidCount: 0,
        unresolvedCount: 0,
        validity: [1, 1],
        matches: [0, 0],
        classes: [CHANGE.unchanged, CHANGE.unchanged]
      });
      expect(result.scores[0]).toBe(1);
    }
  });

  it.each([
    false,
    true
  ])('retains the half-unit centroid offsets when inputs are reversed: %s', reverse => {
    const [large, unit] = CENTROID_CANCELLATION_PAIR;
    const [left, right] = reverse ? [unit, large] : [large, unit];
    const result = executeConflationPair(left, right, {minimumMatchScore: 0.25});
    expect(result.distances[1]).toBeCloseTo(Math.hypot(0.5, 0.5), 6);
    expect(result.scores[2]).toBeCloseTo(0.22928932, 6);
    expect(result.matches).toEqual([NO_ROW, NO_ROW]);
    expect(result.classes).toEqual([CHANGE.removed, CHANGE.added]);
  });

  it('keeps a half-unit width difference after aligning distant centroids', () => {
    const {left, right, parameters} = ALIGNED_WIDTH_PAIR;
    const result = executeConflationPair(left, right, parameters);
    expect(result.distances[3]).toBeCloseTo(0.5, 6);
    expect(result.matches).toEqual([0, 0]);
    expect(result.classes).toEqual([CHANGE.reshaped, CHANGE.reshaped]);
  });

  it('detects a small boundary deviation with a zero unchanged-distance threshold', () => {
    const {left, right, parameters, expectedDistance} = BOUNDARY_DEVIATION_PAIR;
    const result = executeConflationPair(left, right, parameters);
    expect(result.scores[0]).toBeGreaterThan(0.98);
    expect(result.distances[0]).toBeGreaterThan(0);
    expect(result.distances[0]).toBeCloseTo(expectedDistance, 9);
    expect(result.classes).toEqual([CHANGE.reshaped, CHANGE.reshaped]);
  });

  it('keeps the axis-aligned mixed moment zero near the isotropy cutoff', () => {
    const original = anisotropyScene(0);
    const rotated = anisotropyScene(Math.PI / 8);
    const first = executeConflationPair(original.left[0], original.right[0]);
    const second = executeConflationPair(rotated.left[0], rotated.right[0]);
    expect(first.distances[2]).toBeCloseTo(Math.PI / 2, 5);
    expect(Math.abs(second.distances[2] - Math.PI / 2)).toBeLessThan(0.025);
    expect(Math.abs(second.scores[2] - first.scores[2])).toBeLessThan(0.002);
  });
});

describe('GPUFeatureConflation construction', () => {
  it('rejects incompatible geometry, contexts, work budgets and candidate lengths', () => {
    const {device, props, view} = createFixture();
    try {
      const invalidCases: [GPUFeatureConflationProps, RegExp][] = [
        [
          {...props, left: {...props.left, kind: 'lines'} as unknown as typeof props.left},
          /^GPUFeatureConflation left.kind must be polygons/
        ],
        [
          {...props, left: {...props.left, ringOffsets: view('no-terminal', 'uint32', 0)}},
          /^GPUFeatureConflation left polygon offsets must contain terminal entries/
        ],
        [
          {...props, right: {...props.right, featureOffsets: view('oversized', 'uint32', 16386)}},
          /^GPUFeatureConflation right.featureOffsets.length.*16385/
        ],
        [
          {
            ...props,
            spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
          },
          /^GPUFeatureConflation .*longitude-latitude/
        ],
        [
          {
            ...props,
            rightSpatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
          },
          /^GPUFeatureConflation rightSpatialContext .*incompatible/
        ],
        [{...props, maximumIterations: 257}, /^GPUFeatureConflation maximumIterations.*256/],
        [
          {...props, maximumVerticesPerFeature: 2},
          /^GPUFeatureConflation maximumVerticesPerFeature.*3.*64/
        ],
        [
          {...props, parameters: view('bad-parameters', 'float32', 8)},
          /^GPUFeatureConflation parameters must have 9 rows/
        ],
        [
          {...props, output: {...props.output, leftRows: view('zero-capacity', 'uint32', 0)}},
          /^GPUFeatureConflation output.leftRows.length.*1.*262144/
        ],
        [
          {...props, output: {...props.output, leftRows: view('too-many-pairs', 'uint32', 262145)}},
          /^GPUFeatureConflation output.leftRows.length.*262144/
        ],
        [
          {...props, output: {...props.output, rightRows: view('short-pairs', 'uint32', 1)}},
          /^GPUFeatureConflation output.rightRows must have 4 rows/
        ],
        [
          {
            ...props,
            output: {
              ...props.output,
              scores: view(
                'wrong-score-format',
                'float32x4',
                4
              ) as unknown as typeof props.output.scores
            }
          },
          /^GPUFeatureConflation output.scores.*float32x3/
        ],
        [
          {
            ...props,
            output: {
              ...props.output,
              left: {...props.output.left, validity: view('short-validity', 'uint32', 0)}
            }
          },
          /^GPUFeatureConflation output.left.validity must have 1 rows/
        ],
        [
          {
            ...props,
            output: {
              ...props.output,
              status: {...props.output.status, complete: view('bad-status', 'uint32', 2)}
            }
          },
          /^GPUFeatureConflation output.status.complete must have 1 rows/
        ]
      ];
      for (const [input, expected] of invalidCases) {
        expect(() => new GPUFeatureConflation(input)).toThrow(expected);
      }
      const output = {
        ...props.output,
        status: {...props.output.status, uncertainCount: props.output.status.count}
      };
      expect(() => new GPUFeatureConflation({...props, output})).toThrow(
        /^GPUFeatureConflation output.status.uncertainCount has no writer/
      );
      expect(
        () =>
          new GPUFeatureConflation({
            ...props,
            output: {
              ...props.output,
              status: {...props.output.status, count: props.output.status.complete}
            }
          })
      ).toThrow(/^GPUFeatureConflation .*output.status.*overlap/);
      expect(
        () =>
          new GPUFeatureConflation({
            ...props,
            output: {...props.output, rightRows: props.left.ringOffsets}
          })
      ).toThrow(/^GPUFeatureConflation output.rightRows must have 4 rows/);
      expect(
        () =>
          new GPUFeatureConflation({
            ...props,
            output: {
              ...props.output,
              status: {...props.output.status, count: props.output.status.complete}
            },
            left: {...props.left, ringOffsets: props.output.status.complete}
          })
      ).toThrow(/^GPUFeatureConflation outputs must not share buffers with inputs/);
    } finally {
      device.destroy();
    }
  });

  it('rejects non-enumerable and inherited status destinations before graph declaration', () => {
    const {device, graph, props, view} = createFixture();
    try {
      const sentinel = view('unsupported-status-sentinel', 'uint32', 1);
      const hidden = Object.defineProperty({...props.output.status}, 'uncertainCount', {
        value: sentinel
      });
      const inherited = Object.assign(
        Object.create({uncertainCount: sentinel}),
        props.output.status
      );
      const add = vi.spyOn(graph, 'add');
      for (const status of [hidden, inherited]) {
        expect(
          () => new GPUFeatureConflation({...props, output: {...props.output, status}})
        ).toThrow(/^GPUFeatureConflation output.status.uncertainCount has no writer/);
      }
      expect(add).not.toHaveBeenCalled();
    } finally {
      device.destroy();
    }
  });

  it('rejects every out-of-range per-frame threshold at packing', () => {
    const invalid: Record<keyof GPUFeatureConflationParameters, number> = {
      searchDistance: -1,
      distanceScale: 0,
      minimumMatchScore: 2,
      minimumGroupIoU: Number.NaN,
      minimumUnchangedIoU: -1,
      unchangedDistance: -1,
      maximumMovedShapeDistance: Infinity,
      minimumMovedAreaRatio: -1,
      maximumMovedOrientationDifference: Math.PI
    };
    for (const [key, value] of Object.entries(invalid)) {
      expect(() => getGPUFeatureConflationParameterValues({[key]: value})).toThrow(
        new RegExp(`^GPUFeatureConflation ${key} must be a finite number in`)
      );
    }
  });

  it('packs the inclusive right-angle limit and rejects angles just outside it', () => {
    const maximumMovedOrientationDifference = Math.PI / 2;
    expect(getGPUFeatureConflationParameterValues({maximumMovedOrientationDifference})[8]).toBe(
      Math.fround(maximumMovedOrientationDifference)
    );
    for (const value of [-Number.MIN_VALUE, maximumMovedOrientationDifference + Number.EPSILON]) {
      expect(() =>
        getGPUFeatureConflationParameterValues({maximumMovedOrientationDifference: value})
      ).toThrow(
        /^GPUFeatureConflation maximumMovedOrientationDifference must be a finite number in/
      );
    }
  });

  it('snapshots nested views and work bounds and emits GPU-gated BVH and component stages', () => {
    const {device, graph, props, view} = createFixture();
    try {
      props.maximumVerticesPerFeature = 12;
      props.maximumIterations = 4;
      const contributor = new GPUFeatureConflation(props);
      props.maximumIterations = 0;
      props.maximumVerticesPerFeature = 6;
      const originalValidity = props.output.left.validity;
      props.output.left.validity = view('changed-validity', 'uint32', 0);
      expect(contributor.props.output.left.validity).toBe(originalValidity);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(nodes.some(node => node.id.startsWith('GPUFeatureConflation-bvh'))).toBe(true);
      expect(nodes.some(node => node.id.endsWith('count-candidates'))).toBe(true);
      expect(
        nodes.filter(node => node.id.endsWith('-hook')).map(node => node.condition?.source)
      ).toEqual(['gpu', 'gpu', 'gpu', 'gpu']);
      const sources = getParsedKernelSources(nodes);
      expect(sources.get('GPUFeatureConflation-prepare-left')).toContain(
        'MAXIMUM_VERTICES: u32 = 12u'
      );
      expect(sources.get('GPUFeatureConflation-score')).toContain('triangleIntersection');
      expect(sources.get('GPUFeatureConflation-component-round-3')).toContain(
        'dispatch[dispatchOffset + 0u] = 0u'
      );
      for (const source of sources.values()) expect(getReservedWGSLWords(source)).toEqual([]);
    } finally {
      device.destroy();
    }
  });

  it('keeps its maximal declaration and scoring shader within the named budgets', () => {
    const {device, graph, view} = createFixture();
    try {
      const feature = building(0, 0, 2, 1);
      const features = Array.from({length: 16384}, () => feature);
      const maximumView = <Format extends ConflationTestFormat>(
        name: string,
        format: Format,
        length: number
      ) => view(`maximum-${name}`, format, length);
      const props = createConflationProps(features, features, 262144, maximumView, maximumView);
      const contributor = new GPUFeatureConflation({
        ...props,
        maximumVerticesPerFeature: 64,
        maximumIterations: 256
      });
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const maximumKernels = nodes.filter(
        node =>
          node.id === `${contributor.id}-prepare-left` || node.id === `${contributor.id}-score`
      );
      const sources = getParsedKernelSources(maximumKernels);
      expect(sources.size).toBe(2);
      for (const {source, constants} of sources.configurations) {
        expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
        expect(getPrivateMemoryBytes(source, constants)).toBeLessThanOrEqual(
          CORE_PRIVATE_MEMORY_LIMIT_BYTES
        );
      }
    } finally {
      device.destroy();
    }
  });

  it('preflights feature scratch before adding resources and rejects foreign views', () => {
    const {device, graph, props} = createFixture();
    try {
      const contributor = new GPUFeatureConflation(props);
      expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
        /^GPUFeatureConflation .*graph/
      );
      Object.defineProperty(device, 'limits', {
        value: {...device.limits, maxStorageBufferBindingSize: 1024}
      });
      const allocate = vi.spyOn(graph, 'createTransientBuffer');
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        /^GPUFeatureConflation left feature scratch.*limit 1024/
      );
      expect(allocate).not.toHaveBeenCalled();
    } finally {
      device.destroy();
    }
  });
});

describe('float64 polygon conflation reference', () => {
  it('includes every split edge when one-third IoU rounds up to the packed threshold', () => {
    const {left, right} = ONE_THIRD_SPLIT_SCENE;
    const result = referenceConflation(left, right, {minimumGroupIoU: 1 / 3, searchDistance: 0});
    expect(result.pairs.map(pair => pair.scores[0])).toEqual([1 / 3, 1 / 3, 1 / 3]);
    expect(result.left[0]).toMatchObject({changeClass: CHANGE.split, componentRow: 0});
    expect(result.right.map(row => [row.changeClass, row.componentRow])).toEqual(
      Array(3).fill([CHANGE.split, 0])
    );
  });
  it('distinguishes stable, translated, split, merged, reshaped, removed and added features', () => {
    const result = referenceConflation(CHANGE_SCENE.left, CHANGE_SCENE.right);
    expect(result.left.map(row => row.changeClass)).toEqual([
      CHANGE.unchanged,
      CHANGE.moved,
      CHANGE.split,
      CHANGE.merged,
      CHANGE.merged,
      CHANGE.removed,
      CHANGE.reshaped
    ]);
    expect(result.right.map(row => row.changeClass)).toEqual([
      CHANGE.unchanged,
      CHANGE.moved,
      CHANGE.split,
      CHANGE.split,
      CHANGE.merged,
      CHANGE.reshaped,
      CHANGE.added
    ]);
    expect(result.left.map(row => row.matchRow)).toEqual([0, 1, 2, 4, NO_ROW, NO_ROW, 5]);
    const moved = result.pairs.find(pair => pair.leftRow === 1)!;
    moved.distances.forEach((distance, index) =>
      expect(distance).toBeCloseTo([0.5, 0.5, 0, 0][index], 12)
    );
    expect(moved.scores[0]).toBeCloseTo(0.6, 12);
    expect(moved.scores[2]).toBeCloseTo(0.76, 12);
  });

  it('resolves exact ties by row and prioritizes a genuinely higher near-tie score', () => {
    const result = referenceConflation(TIE_SCENE.left, TIE_SCENE.right);
    expect(result.pairs[0].scores[2]).toBe(result.pairs[1].scores[2]);
    expect(result.pairs[3].scores[2]).toBeGreaterThan(result.pairs[2].scores[2]);
    expect(result.left.map(row => row.matchRow)).toEqual([0, 3]);
    const leftTie = referenceConflation(TIE_SCENE.right.slice(0, 2), TIE_SCENE.left.slice(0, 1));
    expect(leftTie.right[0].matchRow).toBe(0);
    expect(leftTie.left[1].matchRow).toBe(NO_ROW);
  });

  it('measures concavity, holes, multipolygons and axial rotation as polygon geometry', () => {
    const result = referenceConflation(GEOMETRY_SCENE.left, GEOMETRY_SCENE.right);
    expect(result.pairs.map(pair => pair.scores[0])).toEqual([7 / 29, 0, 0.75, 0.5, 0, 1 / 7]);
    const rotated = referenceConflation([building(0, 0, 4, 1)], [building(1.5, -1.5, 2.5, 2.5)]);
    expect(rotated.pairs[0].distances[2]).toBeCloseTo(Math.PI / 2, 12);
    expect(rotated.left[0].changeClass).toBe(CHANGE.reshaped);
  });

  it('uses the rotation-invariant eigenvalue gap for a slightly elongated rectangle', () => {
    const original = anisotropyScene(0);
    const rotated = anisotropyScene(Math.PI / 8);
    const first = referenceConflation(original.left, original.right).pairs[0];
    const second = referenceConflation(rotated.left, rotated.right).pairs[0];
    expect(first.distances[2]).toBeCloseTo(Math.PI / 2, 10);
    // Materially tighter than the missing-axis error, while allowing storage rounding.
    expect(second.distances[2]).toBeCloseTo(Math.PI / 2, 2);
    expect(second.scores[2]).toBeCloseTo(first.scores[2], 3);
  });

  it('measures packed positions and includes or excludes the split using packed thresholds', () => {
    const {left, right} = PACKED_SPLIT_SCENE;
    const threshold = referenceConflation(left, right, {minimumGroupIoU: ROUNDS_TO_HALF});
    expect(threshold.pairs.map(pair => pair.scores[0])).toEqual([0.5, 0.5]);
    expect(threshold.left[0].changeClass).toBe(CHANGE.split);
    expect(threshold.right.map(row => row.componentRow)).toEqual([0, 0]);
    const above = referenceConflation(left, right, {minimumGroupIoU: NEXT_FLOAT_ABOVE_HALF});
    expect(above.left[0].componentRow).toBe(NO_ROW);
    expect(above.right.map(row => row.componentRow)).toEqual([NO_ROW, NO_ROW]);

    const roundedPosition = referenceConflation(
      [building(0, 0, 1, 1)],
      [building(1 + 2 ** -26, 0, 2, 1)],
      {searchDistance: 0}
    );
    expect(roundedPosition.pairs.map(pair => pair.scores[0])).toEqual([0]);
  });

  it('connects an alternating chain and treats the box distance as an inclusive axis margin', () => {
    const chain = referenceConflation(CHAIN_SCENE.left, CHAIN_SCENE.right, {searchDistance: 0});
    // Every edge joins congruent 2-by-1 rectangles one unit apart horizontally.
    const equalScore = chain.pairs[0].scores[2];
    expect(equalScore).toBeCloseTo(0.35 / 3 + 0.1 + 0.1 + 0.1 + 0.15, 12);
    expect(chain.pairs.map(pair => pair.scores[2])).toEqual(Array(5).fill(equalScore));
    // Each endpoint picks the lower-index neighbor. Only L0--R0 is mutual.
    expect(chain.left.map(row => row.matchRow)).toEqual([0, NO_ROW, NO_ROW]);
    expect(chain.right.map(row => row.matchRow)).toEqual([0, NO_ROW, NO_ROW]);
    expect(chain.maximumLabelDistance).toBe(5);
    expect(chain.left.concat(chain.right).map(row => row.componentRow)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(chain.left.concat(chain.right).map(row => row.changeClass)).toEqual(
      Array(6).fill(CHANGE.reshaped)
    );
    const left = [building(0, 0, 1, 1)];
    const right = [building(2, 2, 3, 3)];
    expect(referenceConflation(left, right, {searchDistance: 1}).pairs).toHaveLength(1);
    expect(referenceConflation(left, right, {searchDistance: 0.99}).pairs).toHaveLength(0);
  });
});
