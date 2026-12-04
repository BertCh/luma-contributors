// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUPolygonAttributeBurn,
  type GPUPolygonAttributeBurnSource
} from '../../../src/raster-analysis/polygon-attribute-burn/index';
import {
  getGPUPolygonRasterizationParameterValues,
  GPUPolygonRasterization,
  GPU_POLYGON_RASTERIZATION_NO_ZONE,
  type GPUPolygonRasterizationProps
} from '../../../src/raster-analysis/polygon-rasterization/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BURN_ATTRIBUTES,
  BURN_GRID,
  BURN_MASK,
  burnPolygonAttributesOnCPU,
  createBurnPolygons
} from './polygon-attribute-burn-oracle';
import {createPolygons, type OraclePolygons} from './polygon-rasterization-oracle';

type Policy = GPUPolygonAttributeBurnSource['overlapPolicy'];
type FixtureProps = {
  grid: GPURasterMetadata;
  attributes: Float32Array;
  mask?: Uint32Array;
  source:
    | {
        policy: Policy;
        geometry: OraclePolygons;
        crossingCapacity: number;
        intersectionCoordinates?: GPUPolygonRasterizationProps['intersectionCoordinates'];
      }
    | {zones: Uint32Array; complete?: number};
};
type BandResult = {
  values: number[];
  validity: number[];
  complete: number;
  candidateOverflow: number;
};
type Fixture = {
  run(): Promise<BandResult>;
  write(name: string, values: Float32Array | Uint32Array): void;
};
type CompileFixture = (
  graph: GPUCommandGraph,
  allocated: readonly Buffer[]
) => ReturnType<GPUCommandGraph['compile']>;

function getPolygonFixtureProps(policy: Policy, crossingCapacity = 64): FixtureProps {
  return {
    grid: BURN_GRID,
    attributes: BURN_ATTRIBUTES,
    mask: BURN_MASK,
    source: {policy, geometry: createBurnPolygons(), crossingCapacity}
  };
}

async function withFixture(
  props: FixtureProps,
  test: (fixture: Fixture) => Promise<void>,
  compile: CompileFixture = graph => graph.compile()
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const allocated: Buffer[] = [];
  const inputs = new Map<string, Buffer>();
  let compiled: ReturnType<GPUCommandGraph['compile']> | undefined;
  try {
    const input = (name: string, values: Float32Array | Uint32Array, emptyWords = 1) => {
      const buffer =
        values.length > 0
          ? createInputBuffer(device, values)
          : createOutputBuffer(device, emptyWords);
      allocated.push(buffer);
      inputs.set(name, buffer);
      return buffer;
    };
    const destination = (length: number) => {
      const buffer = createOutputBuffer(device, length);
      allocated.push(buffer);
      return buffer;
    };
    const {grid} = props;
    const cellCount = grid.width * grid.height;
    const attributes = importGraphBuffer(
      graph,
      'attributes',
      input('attributes', props.attributes),
      'float32',
      props.attributes.length
    );
    const mask = props.mask
      ? importGraphBuffer(graph, 'mask', input('mask', props.mask), 'uint32', props.mask.length)
      : undefined;
    const values = destination(cellCount);
    const validity = destination(cellCount);
    const complete = destination(1);
    const candidateOverflow = destination(1);
    values.write(new Float32Array(cellCount).fill(-99));
    validity.write(new Uint32Array(cellCount).fill(2));
    const output = {
      values: importGraphBuffer(graph, 'values', values, 'float32'),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
      status: {
        complete: importGraphBuffer(graph, 'complete', complete, 'uint32'),
        candidateOverflow: importGraphBuffer(
          graph,
          'candidate-overflow',
          candidateOverflow,
          'uint32'
        )
      }
    };

    let source: GPUPolygonAttributeBurnSource;
    if ('zones' in props.source) {
      const certificate = props.source.complete;
      source = {
        overlapPolicy: 'lowest-feature-row',
        rasterization: {
          zones: importGraphBuffer(graph, 'zones', input('zones', props.source.zones), 'uint32'),
          status: {
            overflow: importGraphBuffer(
              graph,
              'overflow',
              input('overflow', new Uint32Array([0])),
              'uint32'
            ),
            complete:
              certificate === undefined
                ? undefined
                : importGraphBuffer(
                    graph,
                    'upstream-complete',
                    input('upstream-complete', new Uint32Array([certificate])),
                    'uint32'
                  )
          }
        }
      };
    } else {
      const {geometry, policy, crossingCapacity} = props.source;
      const parameters = importGraphBuffer(
        graph,
        'extent',
        input('extent', getGPUPolygonRasterizationParameterValues(grid)),
        'float32'
      );
      const polygons = {
        positions: importGraphBuffer(
          graph,
          'positions',
          input('positions', geometry.positions, 2),
          'float32x2',
          geometry.positions.length / 2
        ),
        featureOffsets: importGraphBuffer(
          graph,
          'feature-offsets',
          input('feature-offsets', geometry.featureOffsets),
          'uint32'
        ),
        polygonOffsets: importGraphBuffer(
          graph,
          'polygon-offsets',
          input('polygon-offsets', geometry.polygonOffsets),
          'uint32'
        ),
        ringOffsets: importGraphBuffer(
          graph,
          'ring-offsets',
          input('ring-offsets', geometry.ringOffsets),
          'uint32'
        )
      };
      if (policy === 'maximum') {
        source = {overlapPolicy: policy, polygons, parameters, crossingCapacity};
      } else {
        const rasterization = {
          zones: createTransientView(graph, 'zones', 'uint32', cellCount),
          status: {overflow: createTransientView(graph, 'crossing-overflow', 'uint32', 1)}
        };
        graph.add(
          new GPUPolygonRasterization({
            grid,
            ...polygons,
            parameters,
            crossingCapacity,
            intersectionCoordinates: props.source.intersectionCoordinates,
            output: rasterization
          })
        );
        source = {overlapPolicy: policy, rasterization};
      }
    }
    graph.add(new GPUPolygonAttributeBurn({grid, attributes, mask, source, output}));
    const execution = compile(graph, allocated);
    compiled = execution;
    await test({
      write: (name, data) => {
        const buffer = inputs.get(name);
        if (!buffer) throw new Error(`no fixture input named ${name}`);
        buffer.write(data);
      },
      run: async () => {
        submitGraph(device, execution);
        return {
          values: await readFloat32(values),
          validity: await readUint32(validity),
          complete: (await readUint32(complete))[0],
          candidateOverflow: (await readUint32(candidateOverflow))[0]
        };
      }
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of allocated) buffer.destroy();
    }
  }
}

it.each([
  'lowest-feature-row',
  'maximum'
] as const)('GPUPolygonAttributeBurn %s matches the rectangle oracle on a north-up grid', async policy => {
  await withFixture(getPolygonFixtureProps(policy), async fixture => {
    expect(await fixture.run()).toEqual({
      ...burnPolygonAttributesOnCPU(policy),
      complete: 1,
      candidateOverflow: 0
    });
    const missingFirst = new Float32Array([NaN, 12, 0, Infinity, 25, 100]);
    fixture.write('attributes', missingFirst);
    expect(await fixture.run()).toEqual({
      ...burnPolygonAttributesOnCPU(policy, missingFirst),
      complete: 1,
      candidateOverflow: 0
    });
  });
});

it('GPUPolygonAttributeBurn honors dense masks, live zone bounds and both upstream status words', async () => {
  const zones = new Uint32Array([0, GPU_POLYGON_RASTERIZATION_NO_ZONE]);
  const invalid = {values: [0, 0], validity: [0, 0], complete: 0, candidateOverflow: 0};
  const valid = {values: [7, 0], validity: [1, 0], complete: 1, candidateOverflow: 0};
  await withFixture(
    {
      grid: {...BURN_GRID, width: 2, height: 1},
      attributes: new Float32Array([7]),
      mask: new Uint32Array([1]),
      source: {zones, complete: 1}
    },
    async fixture => {
      expect(await fixture.run()).toEqual(valid);
      fixture.write('mask', new Uint32Array([0]));
      expect(await fixture.run()).toEqual({...invalid, complete: 1});
      fixture.write('mask', new Uint32Array([1]));
      fixture.write('zones', new Uint32Array([0, 1]));
      expect(await fixture.run()).toEqual(invalid);
      fixture.write('zones', zones);
      expect(await fixture.run()).toEqual(valid);

      fixture.write('upstream-complete', new Uint32Array([0]));
      expect(await fixture.run()).toEqual(invalid);
      fixture.write('upstream-complete', new Uint32Array([1]));
      expect(await fixture.run()).toEqual(valid);
      // The winning row and its attribute stay resident and unchanged while overflow is raised.
      fixture.write('overflow', new Uint32Array([1]));
      expect(await fixture.run()).toEqual({...invalid, candidateOverflow: 1});
      fixture.write('overflow', new Uint32Array([0]));
      expect(await fixture.run()).toEqual(valid);
    }
  );
});

it('GPUPolygonAttributeBurn reorders live attributes and clears and restores the maximum band on replay', async () => {
  await withFixture(getPolygonFixtureProps('maximum'), async fixture => {
    expect(await fixture.run()).toEqual({
      ...burnPolygonAttributesOnCPU('maximum'),
      complete: 1,
      candidateOverflow: 0
    });
    const reversed = new Float32Array([9, -8, 0, NaN, 25, 100]);
    fixture.write('attributes', reversed);
    expect(await fixture.run()).toEqual({
      ...burnPolygonAttributesOnCPU('maximum', reversed),
      complete: 1,
      candidateOverflow: 0
    });
    // A and B overlap at row 0, column 2. The larger negative B must win there.
    const negativeOverlap = new Float32Array([-7, -2, -4, NaN, 25, 100]);
    fixture.write('attributes', negativeOverlap);
    const negative = await fixture.run();
    expect(negative.values[2]).toBe(-2);
    expect(negative).toEqual({
      ...burnPolygonAttributesOnCPU('maximum', negativeOverlap),
      complete: 1,
      candidateOverflow: 0
    });

    // Both zero signs have the same priority. The original lowest feature row wins.
    const tied = new Float32Array([-0, 0, -4, -Infinity, 25, 100]);
    fixture.write('attributes', tied);
    const expected = {
      ...burnPolygonAttributesOnCPU('maximum', tied),
      complete: 1,
      candidateOverflow: 0
    };
    expect(await fixture.run()).toEqual(expected);

    const zeros = new Array<number>(BURN_GRID.width * BURN_GRID.height).fill(0);
    const invalid = {values: zeros, validity: zeros, complete: 0, candidateOverflow: 0};
    fixture.write('feature-offsets', new Uint32Array([0, 3, 2, 4, 5, 6, 6]));
    expect(await fixture.run()).toEqual(invalid);
    fixture.write('feature-offsets', createBurnPolygons().featureOffsets);
    fixture.write('extent', new Float32Array([10, 20, 0, -1]));
    expect(await fixture.run()).toEqual(invalid);
    fixture.write('extent', getGPUPolygonRasterizationParameterValues(BURN_GRID));
    expect(await fixture.run()).toEqual(expected);
  });
});

it.each([
  'lowest-feature-row',
  'maximum'
] as const)('GPUPolygonAttributeBurn %s retains the cell-center triangle after translation', async policy => {
  for (const originY of [0, 10000000]) {
    const grid: GPURasterMetadata = {
      width: 1,
      height: 1,
      affine: [1, 0, 0, 0, 1, originY],
      pixelInterpretation: 'area'
    };
    const geometry = createPolygons([
      [
        [
          [
            [0, originY],
            [2, originY + 1],
            [0, originY + 1]
          ]
        ]
      ]
    ]);
    // At local y = 0.5 the covered x interval is [0, 1), so the center x = 0.5 is inside.
    await withFixture(
      {
        grid,
        attributes: new Float32Array([7]),
        source: {policy, geometry, crossingCapacity: 2, intersectionCoordinates: 'raster-local'}
      },
      async fixture => {
        expect(await fixture.run()).toEqual({
          values: [7],
          validity: [1],
          complete: 1,
          candidateOverflow: 0
        });
      }
    );
  }
});

it('GPUPolygonRasterization retains default world-coordinate rounding at the right span edge', async () => {
  const grid: GPURasterMetadata = {
    width: 1,
    height: 1,
    affine: [1, 0, 1000, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const geometry = createPolygons([
    [
      [
        [
          [1000, 0],
          [1000.5, 0],
          [1000.50006103515625, 1]
        ]
      ]
    ]
  ]);
  // At y = 0.5 the raster-local right crossing is 0.5 + 2^-15, just beyond the center.
  // At x near 1000, round-to-nearest-even puts the world crossing at 1000.5, excluding it.
  for (const [policy, intersectionCoordinates, covered] of [
    ['lowest-feature-row', undefined, false],
    ['lowest-feature-row', 'raster-local', true],
    ['maximum', undefined, true]
  ] as const) {
    await withFixture(
      {
        grid,
        attributes: new Float32Array([7]),
        source: {policy, geometry, crossingCapacity: 2, intersectionCoordinates}
      },
      async fixture => {
        expect(await fixture.run()).toEqual({
          values: [covered ? 7 : 0],
          validity: [covered ? 1 : 0],
          complete: 1,
          candidateOverflow: 0
        });
      }
    );
  }
});

it('GPUPolygonAttributeBurn publishes a complete empty maximum tile and checks terminal offsets', async () => {
  await withFixture(
    {
      grid: {...BURN_GRID, width: 1, height: 1},
      attributes: new Float32Array(),
      source: {policy: 'maximum', crossingCapacity: 2, geometry: createPolygons([])}
    },
    async fixture => {
      const empty = {values: [0], validity: [0], complete: 1, candidateOverflow: 0};
      expect(await fixture.run()).toEqual(empty);
      fixture.write('ring-offsets', new Uint32Array([1]));
      expect(await fixture.run()).toEqual({...empty, complete: 0});
      fixture.write('ring-offsets', new Uint32Array([0]));
      expect(await fixture.run()).toEqual(empty);
    }
  );
});

it.each([
  'lowest-feature-row',
  'maximum'
] as const)('GPUPolygonAttributeBurn %s withholds the band after crossing overflow', async policy => {
  const zeros = new Array<number>(BURN_GRID.width * BURN_GRID.height).fill(0);
  await withFixture(getPolygonFixtureProps(policy, 2), async fixture => {
    expect(await fixture.run()).toEqual({
      values: zeros,
      validity: zeros,
      complete: 0,
      candidateOverflow: 1
    });
  });
});

it('the burn fixture releases all caller-owned buffers when compilation fails', async () => {
  const allocated: Buffer[] = [];
  await expect(
    withFixture(
      getPolygonFixtureProps('lowest-feature-row'),
      async () => {
        throw new Error('unexpected test execution after compilation failed');
      },
      (_graph, buffers) => {
        allocated.push(...buffers);
        throw new Error('injected compilation failure');
      }
    )
  ).rejects.toThrow('injected compilation failure');
  expect(allocated.length).toBeGreaterThan(0);
  expect(allocated.every(buffer => buffer.destroyed)).toBe(true);
});
