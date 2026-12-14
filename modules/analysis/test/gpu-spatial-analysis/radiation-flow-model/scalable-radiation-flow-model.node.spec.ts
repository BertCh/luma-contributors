// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  GPUScalableRadiationFlowModel,
  GPU_SCALABLE_RADIATION_FLOW_MODEL_MAXIMUM_ZONES,
  type GPUScalableRadiationFlowModelProps
} from '../../../src/gpu-spatial-analysis/radiation-flow-model/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeProductKernelFlowMeanReference,
  computeRadiationRowReference,
  FLOW_MEAN_MEMBERSHIP_MARGIN,
  FLOW_MEAN_OVERSHOOT,
  RADIATION_GEOGRAPHIC_COINCIDENCE,
  RADIATION_TIED_ZONES
} from './radiation-flow-model-reference';

function makeProps(zoneCount = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'radiation-test'});
  const props: GPUScalableRadiationFlowModelProps = {
    positions: createTransientView(graph, 'positions', 'float32x2', zoneCount),
    populations: createTransientView(graph, 'populations', 'float32', zoneCount),
    outflows: createTransientView(graph, 'outflows', 'float32', zoneCount),
    output: {
      flows: createTransientView(graph, 'flows', 'float32', zoneCount * zoneCount),
      status: {invalidInput: createTransientView(graph, 'invalid-input', 'uint32', zoneCount)}
    }
  };
  return {graph, props};
}

describe('GPUScalableRadiationFlowModel construction', () => {
  const id = 'scalable-radiation-flow-model';

  it('accepts 4096 zones and rejects both sides of the declared zone range', () => {
    const maximum = GPU_SCALABLE_RADIATION_FLOW_MODEL_MAXIMUM_ZONES;
    expect(new GPUScalableRadiationFlowModel(makeProps(maximum).props).zoneCount).toBe(4096);
    expect(() => new GPUScalableRadiationFlowModel(makeProps(1).props)).toThrow(
      `${id} zoneCount must be an integer in [2,`
    );
    expect(() => new GPUScalableRadiationFlowModel(makeProps(maximum + 1).props)).toThrow(
      `${id} zoneCount must be at most 4096`
    );
  });

  it('keeps the maximum-shape sort shader within the portable array constructor limit', () => {
    const {graph, props} = makeProps(4096);
    const contributor = new GPUScalableRadiationFlowModel(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sorter = `${id}-tile-0-local-sort-bitonic-local-256`;
    const kernels = getParsedKernelSources(nodes.filter(node => node.id === sorter));
    const descriptors = kernels.get(sorter)?.match(/\bSortSegment\(/g) ?? [];
    // 127 origins times 16 runs; all other tiles have at most this many origins.
    expect(descriptors.length).toBe(2032);
    expect(descriptors.length).toBeLessThanOrEqual(2047);
  });

  it('rejects each mismatched packed view format', () => {
    const {graph, props} = makeProps();
    const wrongPositions = createTransientView(graph, 'wrong-positions', 'float32', 3);
    const wrongFloatScalar = createTransientView(graph, 'wrong-scalar', 'uint32', 3);
    const wrongFlows = createTransientView(graph, 'wrong-flows', 'uint32', 9);
    const cases: [string, string, GPUScalableRadiationFlowModelProps][] = [
      [
        'positions',
        'float32x2',
        {...props, positions: wrongPositions as unknown as GraphDataView<'float32x2'>}
      ],
      [
        'populations',
        'float32',
        {...props, populations: wrongFloatScalar as unknown as GraphDataView<'float32'>}
      ],
      [
        'outflows',
        'float32',
        {...props, outflows: wrongFloatScalar as unknown as GraphDataView<'float32'>}
      ],
      [
        'output.flows',
        'float32',
        {...props, output: {flows: wrongFlows as unknown as GraphDataView<'float32'>}}
      ],
      [
        'output.status.invalidInput',
        'uint32',
        {
          ...props,
          output: {
            ...props.output,
            status: {invalidInput: wrongPositions as unknown as GraphDataView<'uint32'>}
          }
        }
      ]
    ];
    for (const [path, format, invalid] of cases) {
      expect(() => new GPUScalableRadiationFlowModel(invalid)).toThrow(
        `${id} ${path} must be packed, uint32-aligned ${format} GPU data`
      );
    }
  });

  it('rejects mismatched lengths and unsupported status destinations', () => {
    const {graph, props} = makeProps();
    const short = createTransientView(graph, 'short', 'float32', 2);
    const shortStatus = createTransientView(graph, 'short-status', 'uint32', 2);
    const invalidInput = createTransientView(graph, 'status', 'uint32', 3);
    expect(() => new GPUScalableRadiationFlowModel({...props, populations: short})).toThrow(
      `${id} populations must have 3 rows`
    );
    expect(() => new GPUScalableRadiationFlowModel({...props, outflows: short})).toThrow(
      `${id} outflows must have 3 rows`
    );
    expect(() => new GPUScalableRadiationFlowModel({...props, output: {flows: short}})).toThrow(
      `${id} output.flows must have 9 rows`
    );
    expect(
      () =>
        new GPUScalableRadiationFlowModel({
          ...props,
          output: {...props.output, status: {invalidInput: shortStatus}}
        })
    ).toThrow(`${id} output.status.invalidInput must have 3 rows`);
    const extraStatus = {
      invalidInput,
      complete: createTransientView(graph, 'complete', 'uint32', 1)
    };
    expect(
      () =>
        new GPUScalableRadiationFlowModel({
          ...props,
          output: {...props.output, status: extraStatus}
        })
    ).toThrow(`${id} output.status.complete has no writer; supported fields: invalidInput`);
  });

  it('rejects options outside the supported normalization and metric', () => {
    const {props} = makeProps();
    const unsupported = 'row' as NonNullable<GPUScalableRadiationFlowModelProps['normalization']>;
    expect(() => new GPUScalableRadiationFlowModel({...props, normalization: unsupported})).toThrow(
      `${id} normalization must be 'none' or 'finite-size'`
    );
    expect(
      () =>
        new GPUScalableRadiationFlowModel({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'rhumb'}
        })
    ).toThrow(`${id} longitude-latitude positions need the great-circle metric`);
  });

  it('rejects input/output aliasing and overlapping output views', () => {
    const {graph, props} = makeProps();
    const aliasedPopulation = graph.createDataView(props.output.flows.buffer, {
      format: 'float32',
      length: 3
    });
    const aliasedStatus = graph.createDataView(props.output.flows.buffer, {
      format: 'uint32',
      length: 3
    });
    expect(
      () => new GPUScalableRadiationFlowModel({...props, populations: aliasedPopulation})
    ).toThrow(`${id} output.flows must use a separate storage buffer from inputs`);
    expect(
      () =>
        new GPUScalableRadiationFlowModel({
          ...props,
          output: {...props.output, status: {invalidInput: aliasedStatus}}
        })
    ).toThrow('logical byte ranges must not overlap');
  });

  it('accepts disjoint flow and status views in one alignment window', () => {
    const {graph, props} = makeProps();
    const storage = createTransientView(graph, 'outputs-shared', 'uint32', 12);
    const flows = graph.createDataView(storage.buffer, {format: 'float32', length: 9});
    const invalidInput = graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 36
    });
    const contributor = new GPUScalableRadiationFlowModel({
      ...props,
      output: {flows, status: {invalidInput}}
    });
    expect(() => graph.add(contributor)).not.toThrow();
  });

  it('preflights the larger scratch binding before adding nodes', () => {
    const {graph, props} = makeProps();
    Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 64});
    expect(() => new GPUScalableRadiationFlowModel(props).getCommandNodes(graph)).toThrow(
      `${id} zoneCount-derived tile population prefix needs 72 bytes in one binding (limit 64)`
    );
  });

  it.each([
    {
      limits: {maxStorageBuffersPerShaderStage: 4},
      error: 'output.flows required storage bindings must be at most 4'
    },
    {
      limits: {maxComputeWorkgroupSizeX: 4, maxComputeInvocationsPerWorkgroup: 4},
      error: 'zoneCount-derived tile workgroupSize must be at most 4'
    },
    {
      limits: {maxBufferSize: 64},
      error: 'zoneCount-derived tile population prefix byteLength must be at most 64'
    }
  ])('can retry graph.add after refusing $error', ({limits, error}) => {
    const {graph, props} = makeProps();
    const originalLimits = {...graph.device.limits};
    const contributor = new GPUScalableRadiationFlowModel(props);
    Object.assign(graph.device.limits, limits);
    expect(() => graph.add(contributor)).toThrow(`${id} ${error}`);
    Object.assign(graph.device.limits, originalLimits);
    expect(() => graph.add(contributor)).not.toThrow();
  });

  it('captures the binding identities, output presence and normalization at construction', () => {
    const {graph, props} = makeProps();
    props.normalization = 'finite-size';
    const {flows, status} = props.output;
    const originalPositions = props.positions;
    const contributor = new GPUScalableRadiationFlowModel(props);
    props.positions = createTransientView(graph, 'other-positions', 'float32x2', 2);
    props.normalization = 'none';
    props.output.flows = props.populations;
    delete props.output.status;
    expect(contributor.props.output.flows).toBe(flows);
    expect(contributor.props.output.status?.invalidInput).toBe(status?.invalidInput);
    expect(contributor.props.positions).toBe(originalPositions);
    expect(contributor.props.normalization).toBe('finite-size');
    const nodes = contributor.getCommandNodes(graph);
    const distance = nodes.find(node => node.id === `${id}-tile-0-distance-keys`);
    expect(
      distance?.resources?.some(use => 'buffer' in use && use.buffer === originalPositions)
    ).toBe(true);
    const publish = `${id}-tile-0-publish-flows`;
    const kernels = getParsedKernelSources(nodes.filter(node => node.id === publish));
    expect(kernels.constantsById.get(publish)).toMatchObject({ZONE_COUNT: 3, FINITE_SIZE: 1});
  });

  it('records merge and prefix stages for uneven runs and bounds the node count', () => {
    const {graph, props} = makeProps(257);
    const contributor = new GPUScalableRadiationFlowModel(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    const firstTile = `${id}-tile-0`;
    const lastTile = `${id}-tile-254`;
    expect(kernels.size).toBe(nodes.length);
    expect(kernels.get(`${firstTile}-merge-256`)).toContain('upperBoundSortedDistances');
    expect(kernels.get(`${firstTile}-prefix-256`)).toContain('rank >= PREFIX_STRIDE');
    expect(kernels.get(`${lastTile}-publish-flows`)).toContain('firstEqual - 1u');
    const constants = kernels.constantsById.get(`${lastTile}-publish-flows`);
    expect(constants).toMatchObject({ZONE_COUNT: 257, FIRST_ORIGIN: 254});
  });
});

describe('independent MOB-10 references', () => {
  it.each(
    RADIATION_GEOGRAPHIC_COINCIDENCE
  )('treats all three destinations as coincident at $name', fixture => {
    // With m=n=1, s=0, and T=6, each off-diagonal cell is 6 / 2 = 3.
    expect(computeRadiationRowReference(fixture, 0, 'none', 'great-circle')).toEqual([0, 3, 3]);
  });

  it('counts coincident opportunities and excludes the entire equal-distance shell', () => {
    // Origin 0 has m=2. Destination 3 is coincident; 1 and 2 each see only its 7 units;
    // destination 4 sees 3 + 5 + 7 = 15. Finite-size multiplies by 28 / 26.
    const expected = [0, 10 / 9, 100 / 63, 140 / 9, 110 / 119];
    const ordinary = computeRadiationRowReference(RADIATION_TIED_ZONES, 0, 'none');
    const corrected = computeRadiationRowReference(RADIATION_TIED_ZONES, 0, 'finite-size');
    expected.forEach((value, destination) => {
      expect(ordinary[destination]).toBeCloseTo(value, 12);
      expect(corrected[destination]).toBeCloseTo((14 / 13) * value, 12);
    });
  });

  it('pins the full boundary shell and the normalized directed product mean', () => {
    const {coordinates, weights, flows, neighborhoodSize, bandwidthRatio} = FLOW_MEAN_OVERSHOOT;
    const result = computeProductKernelFlowMeanReference(
      coordinates,
      weights,
      flows,
      neighborhoodSize,
      bandwidthRatio
    );
    expect(result.radii).toEqual([1, 0, 3]);
    const gaussianAtRadius = Math.exp(-0.5);
    const normalizedCenter = 1 / (1 + gaussianAtRadius);
    // Only M[1,0] is nonzero. Zone 1 appears in all origin neighborhoods; zone 0 is
    // in destination 0's neighborhood only. The diagonal estimate S[0,0] is included.
    const outerRows = 10 * gaussianAtRadius * normalizedCenter ** 2;
    [outerRows, 0, 0, 10 * normalizedCenter, 0, 0, outerRows, 0, 0].forEach((value, index) => {
      expect(result.smoothed[index]).toBeCloseTo(value, 12);
    });
  });

  it('uses the smoothing margin to include an opportunity just outside the chosen radius', () => {
    const {coordinates, weights, flows, neighborhoodSize, bandwidthRatio} =
      FLOW_MEAN_MEMBERSHIP_MARGIN;
    const result = computeProductKernelFlowMeanReference(
      coordinates,
      weights,
      flows,
      neighborhoodSize,
      bandwidthRatio
    );
    expect(result.radii).toEqual([1, 2 ** -22, 2 ** -22]);
    const nearWeight = Math.exp(-0.5);
    const marginWeight = Math.exp(-0.5 * (1 + 2 ** -22) ** 2);
    // Only M[2,2] is one, so S[0,0] is the square of zone 2's normalized kernel weight.
    expect(result.smoothed[0]).toBeCloseTo(
      (marginWeight / (1 + nearWeight + marginWeight)) ** 2,
      12
    );
  });
});
