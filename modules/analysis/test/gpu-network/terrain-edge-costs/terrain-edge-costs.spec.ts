// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/gpu-network-cost-matrix';
import {
  GPUNetworkCostWeights,
  getGPUNetworkCostWeightsParameterValues
} from '../../../src/gpu-network/network-cost-weights/index';
import {
  GPUTerrainEdgeCosts,
  type GPUTerrainEdgeCostsProps
} from '../../../src/gpu-network/terrain-edge-costs/index';
import {getGPULineSegmentizeParameterValues} from '../../../src/gpu-spatial-analysis/line-segmentize/line-segmentize-parameters';
import {getGPURasterSamplingParameterValues} from '../../../src/raster-analysis/raster-sampling/raster-sampling-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';
import {
  declareTerrainEdgeCostsOutputs,
  GRID,
  RAMP_LINES,
  RAMP_RINGS,
  RAMP_VALUES,
  sampleRamp,
  type TerrainPoint
} from './terrain-edge-cost-fixtures';
import {getTerrainEdgeCostsReference} from './terrain-edge-cost-reference';

const VALID_RAMP = Array<number>(GRID.width * GRID.height).fill(1);

function declareScene(
  device: Device,
  parts: readonly (readonly TerrainPoint[])[],
  options: {
    capacity: number;
    spacing: number;
    closedLines?: boolean;
    maximumPieceCount?: number;
    featureRows?: number[];
    method?: 'nearest' | 'bilinear';
    grid?: GPURasterMetadata;
    values?: readonly number[];
    paddedPositions?: boolean;
  }
) {
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  const grid = options.grid ?? GRID;
  const values = options.values ?? RAMP_VALUES;
  const offsets = [0];
  for (const part of parts) offsets.push(offsets[offsets.length - 1] + part.length);
  const coordinates = parts.flatMap(part => part.flatMap(point => [...point]));
  const inputPositions = input(
    'input-positions',
    'float32x2',
    options.paddedPositions ? [913, 913, ...coordinates, 913, 913] : coordinates
  );
  const positions = options.paddedPositions
    ? graph.createDataView(inputPositions.buffer, {
        format: 'float32x2',
        byteOffset: 8,
        length: coordinates.length / 2
      })
    : inputPositions;
  const paddedOutput = options.paddedPositions
    ? output('padded-profile-positions', 'float32x2', options.capacity + 2)
    : undefined;
  const outputViews = declareTerrainEdgeCostsOutputs(
    (name, format, length) =>
      name === 'positions' && paddedOutput
        ? graph.createDataView(paddedOutput.buffer, {format, byteOffset: 8, length})
        : output(name, format, length),
    parts.length,
    options.capacity
  );
  const bandValidity = input(
    'band-validity',
    'uint32',
    Array<number>(grid.width * grid.height).fill(1)
  );
  const bandValues = input(
    'ramp',
    'float32',
    values.map(value => value * 8 + 2)
  );
  const segmentizeParameters = input('spacing', 'float32', [
    ...getGPULineSegmentizeParameterValues({maximumSegmentLength: options.spacing})
  ]);
  const props: GPUTerrainEdgeCostsProps = {
    positions,
    lineOffsets: input('input-line-offsets', 'uint32', offsets),
    sourceFeatureRows: options.featureRows
      ? input('input-feature-rows', 'uint32', options.featureRows)
      : undefined,
    grid,
    closedLines: options.closedLines,
    maximumPieceCount: options.maximumPieceCount,
    elevation: {
      id: 'height',
      format: 'float32',
      scale: 0.125,
      offset: -0.25,
      validity: bandValidity,
      storage: {kind: 'buffer', values: bandValues}
    },
    segmentizeParameters,
    samplingParameters: input('sampling', 'float32', [
      ...getGPURasterSamplingParameterValues({method: options.method ?? 'nearest'}, grid)
    ]),
    output: outputViews
  };
  const read = async (view: GraphDataView) =>
    view === outputViews.positions && paddedOutput
      ? (await context.read(paddedOutput)).slice(2, -2)
      : context.read(view);
  const readPositionBacking = () => context.read(paddedOutput ?? outputViews.positions);
  return {
    ...context,
    read,
    readPositionBacking,
    props,
    bandValidity,
    bandValues,
    segmentizeParameters
  };
}

function expectFloats(
  actual: readonly number[],
  expected: readonly number[],
  column: string,
  tolerance = 1e-5
): void {
  expect(actual.length, column).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    const label = `${column}[${index}]`;
    if (Number.isNaN(value)) {
      expect(Number.isNaN(actual[index]), label).toBe(true);
    } else if (!Number.isFinite(value)) {
      expect(actual[index], label).toBe(value);
    } else {
      // Float32 arithmetic, segmented sums and a transcendental in the walking equation.
      expect(Number.isFinite(actual[index]), label).toBe(true);
      expect(Math.abs(actual[index] - value), label).toBeLessThanOrEqual(
        tolerance * Math.max(1, Math.abs(value))
      );
    }
  }
}

async function expectProfile(
  scene: ReturnType<typeof declareScene>,
  reference: ReturnType<typeof getTerrainEdgeCostsReference>,
  walkingTolerance?: number
) {
  const {
    read,
    props: {output}
  } = scene;
  const {vertexCount} = reference.status;
  expectFloats(
    (await read(output.positions)).slice(0, 2 * vertexCount),
    reference.positions,
    'positions'
  );
  for (const name of ['elevations', 'segmentGrades'] as const) {
    const values = await read(output[name]);
    expectFloats(values.slice(0, vertexCount), reference[name], name);
    expect(values.slice(vertexCount).every(Number.isNaN), `${name} tail`).toBe(true);
  }
  expect((await read(output.sourceEdgeRows)).slice(0, vertexCount)).toEqual(
    reference.sourceEdgeRows
  );
  expect(await read(output.validity)).toEqual([
    ...reference.validity,
    ...Array<number>(output.validity.length - vertexCount).fill(0)
  ]);
  for (const name of [
    'lineOffsets',
    'sourcePartRows',
    'sourceFeatureRows',
    'lineValidity'
  ] as const) {
    expect(await read(output[name]), name).toEqual(reference[name]);
  }
  for (const name of [
    'horizontalLength',
    'length3D',
    'ascent',
    'descent',
    'grade',
    'forwardCosts',
    'reverseCosts'
  ] as const) {
    expectFloats(
      await read(output[name]),
      reference[name],
      name,
      name === 'forwardCosts' || name === 'reverseCosts' ? walkingTolerance : undefined
    );
  }
  for (const name of Object.keys(reference.status) as (keyof typeof reference.status)[]) {
    expect(await read(output.status[name]), name).toEqual([reference.status[name]]);
  }
}

it('samples the ramp in both directions and never bridges a missing interior sample on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const featureRows = [12, 19, 12];
  const scene = declareScene(device, RAMP_LINES, {capacity: 20, spacing: 1, featureRows});
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(scene.props));
    const clean = getTerrainEdgeCostsReference(RAMP_LINES, 1, sampleRamp, {
      sourceFeatureRows: featureRows
    });
    scene.run();
    await expectProfile(scene, clean);

    const mask = VALID_RAMP.slice();
    mask[2 * GRID.width + 1] = 0;
    scene.write(scene.bandValidity, mask);
    scene.run();
    const missing = getTerrainEdgeCostsReference(
      RAMP_LINES,
      1,
      point => (point[0] === 1.5 && point[1] === 0.5 ? NaN : sampleRamp(point)),
      {sourceFeatureRows: featureRows}
    );
    await expectProfile(scene, missing);
    expect(missing.status.unresolvedCount).toBe(2);
    expect(missing.segmentGrades.slice(0, 5)).toEqual([NaN, NaN, 0.25, 0.25, NaN]);

    scene.write(scene.bandValidity, VALID_RAMP);
    scene.run();
    await expectProfile(scene, clean);
  } finally {
    scene.destroy();
  }
});

it.each([8, 6])('canonicalizes thirds before nearest sampling with capacity %i', async capacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parts = [
    [
      [0, 0.5],
      [3, 0.5]
    ],
    [
      [3, 0.5],
      [0, 0.5]
    ]
  ] as const;
  const scene = declareScene(device, parts, {
    capacity,
    spacing: 1,
    grid: {width: 13, height: 1, affine: [0.25, 0, 0, 0, -1, 1], pixelInterpretation: 'area'},
    values: Array<number>(13).fill(0)
  });
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(scene.props));
    const mask = Array<number>(13).fill(1);
    mask[4] = 0;
    scene.write(scene.bandValidity, mask);
    scene.run();
    const {output} = scene.props;
    const positions = await scene.read(output.positions);
    const eastings = positions.filter((_, word) => word % 2 === 0);
    expectFloats(eastings.slice(0, 4), [0, 1, 2, 3], 'eastings', 1e-6);
    expect(eastings.slice(4)).toEqual(
      eastings
        .slice(0, 4)
        .reverse()
        .slice(0, capacity - 4)
    );
    const belowBoundary = eastings[1] < 1;
    // The implementation's permitted division error can select either side of x=1.
    // In the first submission both orientations must take the same side.
    await expectProfile(
      scene,
      getTerrainEdgeCostsReference(parts, 1, ([east]) => (east === 1 && !belowBoundary ? NaN : 0), {
        capacity
      })
    );
    // Mask the adjacent cell on devices that put the canonical vertex on the lower side.
    if (belowBoundary) {
      mask[4] = 1;
      mask[3] = 0;
      scene.write(scene.bandValidity, mask);
      scene.run();
      await expectProfile(
        scene,
        getTerrainEdgeCostsReference(parts, 1, ([east]) => (east === 1 ? NaN : 0), {capacity})
      );
    }
    expect(await scene.read(output.validity)).toEqual([1, 0, 1, 1, 1, 1, 0, 1].slice(0, capacity));
    expect(await scene.read(output.forwardCosts)).toEqual([Infinity, Infinity]);
  } finally {
    scene.destroy();
  }
});

it('flags lost resolution at a large origin and clears the flag for representable spacing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const origin = 1_000_000;
  const parts = [
    [
      [origin, 0.5],
      [origin + 1, 0.5]
    ]
  ] as const;
  const scene = declareScene(device, parts, {
    spacing: 0.03125,
    capacity: 33,
    grid: {width: 2, height: 1, affine: [1, 0, origin, 0, -1, 1], pixelInterpretation: 'area'},
    values: [0, 0]
  });
  const {output} = scene.props;
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(scene.props));
    scene.run();
    const eastings = (await scene.read(output.positions)).filter((_, word) => word % 2 === 0);
    const runs = eastings.slice(1).map((east, vertex) => Math.abs(east - eastings[vertex]));
    expect(Math.max(...runs)).toBeGreaterThanOrEqual(0.0625);
    expect(await scene.read(output.status.vertexCount)).toEqual([33]);
    expect(await scene.read(output.status.overflow)).toEqual([0]);
    expect(await scene.read(output.status.unresolvedCount)).toEqual([0]);
    expect(await scene.read(output.status.approximation)).toEqual([1]);
    expect(await scene.read(output.status.complete)).toEqual([0]);
    scene.write(scene.segmentizeParameters, [
      ...getGPULineSegmentizeParameterValues({maximumSegmentLength: 1})
    ]);
    scene.run();
    expect(await scene.read(output.status.vertexCount)).toEqual([2]);
    expect(await scene.read(output.status.approximation)).toEqual([0]);
    expect(await scene.read(output.status.complete)).toEqual([1]);
  } finally {
    scene.destroy();
  }
});

it('measures a 3–4–12 leg using packed input and output positions with nonzero byte offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parts = [
    [
      [0.5, 0.5],
      [3.5, 4.5]
    ]
  ] as const;
  const values = Array<number>(25).fill(0);
  values[3] = 12;
  const scene = declareScene(device, parts, {
    spacing: 5,
    capacity: 2,
    grid: {width: 5, height: 5, affine: [1, 0, 0, 0, -1, 5], pixelInterpretation: 'area'},
    values,
    paddedPositions: true
  });
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(scene.props));
    scene.run();
    const {output} = scene.props;
    await expectProfile(
      scene,
      getTerrainEdgeCostsReference(parts, 5, ([east]) => (east === 3.5 ? 12 : 0))
    );
    expectFloats(await scene.read(output.horizontalLength), [5], 'horizontalLength');
    expectFloats(await scene.read(output.length3D), [13], 'length3D');
    expectFloats(await scene.read(output.grade), [2.4], 'grade');
    expect(await scene.readPositionBacking()).toEqual([913, 913, 0.5, 0.5, 3.5, 4.5, 913, 913]);
  } finally {
    scene.destroy();
  }
});

it.each([12, 10])('handles explicit and implicit ring closure with capacity %i', async capacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = declareScene(device, RAMP_RINGS, {
    capacity,
    spacing: 1,
    closedLines: true,
    featureRows: [7, 7],
    method: 'bilinear'
  });
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(scene.props));
    scene.run();
    await expectProfile(
      scene,
      getTerrainEdgeCostsReference(RAMP_RINGS, 1, sampleRamp, {
        closedLines: true,
        capacity,
        sourceFeatureRows: [7, 7]
      })
    );
    expect((await scene.read(scene.props.output.segmentGrades))[7]).toBeCloseTo(-0.125, 6);
    if (capacity === 10) {
      expect((await scene.read(scene.props.output.segmentGrades))[9]).toBeNaN();
      expect(await scene.read(scene.props.output.lineValidity)).toEqual([1, 0]);
    }
  } finally {
    scene.destroy();
  }
});

it('distinguishes a piece-cap approximation from vertex overflow and clears it on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parts = [RAMP_LINES[0]];
  const scene = declareScene(device, parts, {capacity: 8, spacing: 1, maximumPieceCount: 2});
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(scene.props));
    scene.run();
    await expectProfile(
      scene,
      getTerrainEdgeCostsReference(parts, 1, sampleRamp, {maximumPieceCount: 2})
    );
    scene.write(scene.segmentizeParameters, [
      ...getGPULineSegmentizeParameterValues({maximumSegmentLength: 2})
    ]);
    scene.run();
    await expectProfile(
      scene,
      getTerrainEdgeCostsReference(parts, 2, sampleRamp, {maximumPieceCount: 2})
    );
  } finally {
    scene.destroy();
  }
});

it('handles a long reduction, an empty part, duplicate vertices, and an out-of-bounds sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parts = [
    RAMP_LINES[0],
    [],
    [
      [1.5, 1.5],
      [1.5, 1.5]
    ],
    [
      [0.5, 0.5],
      [-0.5, 0.5]
    ]
  ] as const;
  const scene = declareScene(device, parts, {capacity: 650, spacing: 1 / 128, method: 'bilinear'});
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(scene.props));
    scene.run();
    // At the raster's left rim bilinear clamps to the first centre before leaving the extent.
    const reference = getTerrainEdgeCostsReference(parts, 1 / 128, ([east, north]) =>
      east < 0 ? NaN : sampleRamp([Math.max(0.5, east), north])
    );
    await expectProfile(scene, reference);
    expect(await scene.read(scene.props.output.lineValidity)).toEqual([1, 0, 1, 0]);
    expect(reference.status.vertexCount).toBe(644);
  } finally {
    scene.destroy();
  }
});

it('retains the finite direction and geometry when the opposite walking time exceeds float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parts = [
    [
      [0.5, 0.5],
      [1.5, 0.5]
    ],
    [
      [1.5, 0.5],
      [0.5, 0.5]
    ]
  ] as const;
  const scene = declareScene(device, parts, {capacity: 4, spacing: 1});
  const {read, props} = scene;
  const {output} = props;
  try {
    scene.graph.add(new GPUTerrainEdgeCosts(props));
    scene.write(
      scene.bandValues,
      RAMP_VALUES.map((_, index) => 25.5 * (index % GRID.width) * 8 + 2)
    );
    scene.run();
    const reference = getTerrainEdgeCostsReference(parts, 1, ([east]) => (east === 1.5 ? 25.5 : 0));
    // exp in the near-limit log-space branch has a larger permitted absolute ULP error.
    await expectProfile(scene, reference, 5e-5);
    expect(await read(output.lineValidity)).toEqual([1, 1]);
    expect((await read(output.forwardCosts))[0]).toBe(Infinity);
    expect((await read(output.reverseCosts))[1]).toBe(Infinity);
    const expectedDownhill = 0.6 * Math.exp(3.5 * 25.45);
    expectFloats([(await read(output.reverseCosts))[0]], [expectedDownhill], 'downhill', 5e-5);
    expect(await read(output.status.unresolvedCount)).toEqual([2]);
    expect(await read(output.status.complete)).toEqual([0]);
  } finally {
    scene.destroy();
  }
});

it('routes the directed ramp to GPUNetworkCostWeights and carries profile loss into completeness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = declareScene(device, RAMP_LINES.slice(0, 2), {capacity: 10, spacing: 1});
  const {graph, input, output, read} = scene;
  try {
    graph.add(new GPUTerrainEdgeCosts(scene.props));
    const matrixCosts = output('matrix-costs', 'float32', 4);
    const converged = output('routing-converged', 'uint32', 1);
    graph.add(
      new GPUNetworkCostMatrix({
        topology: {
          offsets: input('network-offsets', 'uint32', [0, 1, 2]),
          neighbors: input('network-neighbors', 'uint32', [1, 0]),
          weights: scene.props.output.forwardCosts
        },
        startNodes: input('start-nodes', 'uint32', [0, 1]),
        laneCount: 2,
        maximumIterations: 8,
        output: {costs: matrixCosts, status: {converged}}
      })
    );
    const costsComplete = output('certified-matrix', 'uint32', 1);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'certify-routing-and-profile',
        operation: 'terrain-edge-costs-test',
        variant: 'certify',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('converged', converged),
          getWGSLKernelBinding('profilesComplete', scene.props.output.status.complete),
          getWGSLKernelBinding('costsComplete', costsComplete, 'read_write')
        ],
        body: 'costsComplete[costsCompleteOffset] = converged[convergedOffset] & profilesComplete[profilesCompleteOffset];'
      })
    );
    const offsets = output('weights-offsets', 'uint32', 3);
    const neighbors = output('weights-neighbors', 'uint32', 4);
    const distances = output('weights-distances', 'float32', 4);
    const complete = output('weights-complete', 'uint32', 1);
    const parameters = input('weights-parameters', 'float32', [
      ...getGPUNetworkCostWeightsParameterValues({costLimit: 6})
    ]);
    graph.add(
      new GPUNetworkCostWeights({
        costs: matrixCosts,
        rowCount: 2,
        costsComplete,
        parameters,
        output: {
          offsets,
          neighbors,
          distances,
          weights: output('weights', 'float32', 4),
          status: {complete}
        }
      })
    );

    // Inbound search of the one-way uphill A -> B road uses B -> A adjacency with the
    // original uphill weight on the transposed edge. There is no physically traversable B -> A.
    const inboundCosts = output('inbound-costs', 'float32', 2);
    const inboundConverged = output('inbound-converged', 'uint32', 1);
    graph.add(
      new GPUNetworkCostMatrix({
        id: 'inbound-matrix',
        direction: 'target-to-start',
        topology: {
          offsets: input('transposed-offsets', 'uint32', [0, 0, 1]),
          neighbors: input('transposed-neighbors', 'uint32', [0]),
          weights: graph.createDataView(scene.props.output.forwardCosts.buffer, {
            format: 'float32',
            length: 1
          })
        },
        startNodes: input('inbound-start', 'uint32', [1]),
        maximumIterations: 8,
        output: {costs: inboundCosts, status: {converged: inboundConverged}}
      })
    );
    const inboundOffsets = output('inbound-offsets', 'uint32', 2);
    const inboundNeighbors = output('inbound-neighbors', 'uint32', 2);
    graph.add(
      new GPUNetworkCostWeights({
        id: 'inbound-weights',
        costs: inboundCosts,
        parameters,
        output: {
          offsets: inboundOffsets,
          neighbors: inboundNeighbors,
          weights: output('inbound-weight-values', 'float32', 2)
        }
      })
    );

    scene.run();
    expect(await read(converged)).toEqual([1]);
    expect(await read(complete)).toEqual([1]);
    expect(await read(offsets)).toEqual([0, 1, 3]);
    expect((await read(neighbors)).slice(0, 3)).toEqual([0, 0, 1]);
    expectFloats((await read(distances)).slice(0, 3), [0, 2.4 * Math.exp(0.7), 0], 'distances');
    expect(await read(inboundConverged)).toEqual([1]);
    expectFloats(await read(inboundCosts), [2.4 * Math.exp(1.05), 0], 'inboundCosts');
    expect(await read(inboundOffsets)).toEqual([0, 1]);
    expect((await read(inboundNeighbors)).slice(0, 1)).toEqual([1]);

    const mask = VALID_RAMP.slice();
    mask[2 * GRID.width + 2] = 0;
    scene.write(scene.bandValidity, mask);
    scene.run();
    expect(await read(converged)).toEqual([1]);
    expect(await read(complete)).toEqual([0]);
    expect(await read(offsets)).toEqual([0, 1, 2]);
    expect(await read(matrixCosts)).toEqual([0, Infinity, Infinity, 0]);
    expect(await read(inboundConverged)).toEqual([1]);
    expect(await read(inboundCosts)).toEqual([Infinity, 0]);
  } finally {
    scene.destroy();
  }
});

it('maps forward and reverse profile costs into independent CSR slots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = declareScene(device, RAMP_LINES, {capacity: 128, spacing: 0.5});
  const {graph, input, output, props, read} = scene;
  const weights = output('csr-weights', 'float32', 4);
  graph.add(
    new GPUTerrainEdgeCosts({
      ...props,
      edgeParts: input('csr-part-direction', 'uint32x2', [1, 1, 0, 0, 99, 0, 0, 2]),
      output: {...props.output, weights}
    })
  );
  try {
    scene.run();
    const forward = await read(props.output.forwardCosts);
    const reverse = await read(props.output.reverseCosts);
    expect(await read(weights)).toEqual([reverse[1], forward[0], Infinity, Infinity]);
  } finally {
    scene.destroy();
  }
});
