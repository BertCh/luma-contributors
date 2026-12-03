// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_ENDPOINT_TICKS,
  GPU_EMPTY_SPACE_SKIP_MISSING,
  GPUEmptySpaceSkipField,
  getGPUEmptySpaceSkipTraversalWGSL,
  type GPUEmptySpaceSkipFieldProps
} from '../../../src/raster-analysis/empty-space-skip/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeEmptySpaceSkipOracle,
  packVolumeOccupancy,
  tracePlainGridDDA,
  type GridRay,
  type GridShape
} from './empty-space-skip-oracle';

const MISSING = GPU_EMPTY_SPACE_SKIP_MISSING;
const GUARD = 0xface1234;

type Hit = ReturnType<typeof tracePlainGridDDA>;
type Frame = {
  directionalDistances: number[];
  chebyshevDistance: number[] | undefined;
  complete: number;
  traces: {plain: Hit; directional: Hit; box: Hit | undefined}[];
};
type Scene = {
  shape: GridShape;
  occupancy: Uint32Array;
  rasterValidity?: Uint32Array;
  volumeEvidence?: 'certificate' | 'authoritative';
  rays: readonly GridRay[];
  hasChebyshevDistance: boolean;
};
type Replay = (updates?: {occupancy?: Uint32Array; complete?: number}) => Promise<Frame>;
type AllocateFixtureBuffer = (create: () => Buffer) => Buffer;

async function withSkipField(
  scene: Scene,
  check: (submit: Replay) => Promise<void>,
  allocateFixtureBuffer: AllocateFixtureBuffer = create => create()
): Promise<void> {
  const {shape, occupancy, rasterValidity, volumeEvidence, rays, hasChebyshevDistance} = scene;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const directionCount = shape.length === 2 ? 4 : 6;
  const cellCount = occupancy.length;
  const fieldWords = directionCount * cellCount;
  const pack = (cells: Uint32Array): Uint32Array => {
    if (shape.length === 2) return cells;
    const words = packVolumeOccupancy(cells);
    // The larger volume fixture exercises a set padding bit. The singleton uses word zero.
    if (words.length > 1 && cellCount % 32 !== 0) words[words.length - 1] |= 0x80000000;
    return words;
  };
  const packed = pack(occupancy);
  const padded = new Uint32Array(packed.length + 2).fill(GUARD);
  padded.set(packed, 1);
  const runsPerRay = hasChebyshevDistance ? 3 : 2;
  const ownedBuffers: Buffer[] = [];
  const allocate = (create: () => Buffer): Buffer => {
    const buffer = allocateFixtureBuffer(create);
    ownedBuffers.push(buffer);
    return buffer;
  };
  const allocateInput = (values: Uint32Array | Int32Array) =>
    allocate(() => createInputBuffer(device, values));
  const allocateOutput = (length: number) => allocate(() => createOutputBuffer(device, length));
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const occupancyBuffer = allocateInput(padded);
    const validityBuffer = rasterValidity && allocateInput(rasterValidity);
    const certificateBuffer =
      volumeEvidence === 'certificate' ? allocateInput(Uint32Array.of(1)) : undefined;
    const directions = allocateOutput(fieldWords + 2);
    const boxDistances = hasChebyshevDistance ? allocateOutput(cellCount) : undefined;
    const status = allocateOutput(1);
    const rayBuffer = allocateInput(Int32Array.from(rays.flatMap(ray => ray.flat())));
    const hitBuffer = allocateOutput(rays.length * runsPerRay * 3);
    directions.write(new Uint32Array(fieldWords + 2).fill(GUARD));
    const occupancyHandle = graph.importBuffer(
      {id: 'occupancy', byteLength: occupancyBuffer.byteLength, usage: occupancyBuffer.usage},
      occupancyBuffer
    );
    const occupancyView = graph.createDataView(occupancyHandle, {
      format: 'uint32',
      length: packed.length,
      byteOffset: 4
    });
    const directionHandle = graph.importBuffer(
      {id: 'directions', byteLength: directions.byteLength, usage: directions.usage},
      directions
    );
    const directionView = graph.createDataView(directionHandle, {
      format: 'uint32',
      length: fieldWords,
      byteOffset: 4
    });
    const boxView =
      boxDistances && importGraphBuffer(graph, 'box-distances', boxDistances, 'uint32');
    const statusView = importGraphBuffer(graph, 'field-complete', status, 'uint32');
    const rayView = importGraphBuffer(graph, 'rays', rayBuffer, 'sint32');
    const hitView = importGraphBuffer(graph, 'trace-hits', hitBuffer, 'uint32');
    const input: GPUEmptySpaceSkipFieldProps['input'] =
      shape.length === 2
        ? {
            kind: 'raster',
            grid: {width: shape[0], height: shape[1]},
            band: {
              id: 'occupied',
              format: 'uint32',
              storage: {kind: 'buffer', values: occupancyView},
              validity:
                validityBuffer && importGraphBuffer(graph, 'validity', validityBuffer, 'uint32')
            }
          }
        : {
            kind: 'volume',
            dimensions: shape,
            occupancy: occupancyView,
            authoritative: volumeEvidence === 'authoritative' ? true : undefined,
            status: certificateBuffer
              ? {complete: importGraphBuffer(graph, 'source-complete', certificateBuffer, 'uint32')}
              : undefined
          };
    graph.add(
      new GPUEmptySpaceSkipField({
        input,
        output: {
          directionalDistances: directionView,
          chebyshevDistance: boxView,
          status: {complete: statusView}
        }
      })
    );
    const writeHit = (variable: string, offset: number) => /* wgsl */ `
  results[resultsOffset + word + ${offset}u] = ${variable}.cellIndex;
  results[resultsOffset + word + ${offset + 1}u] = ${variable}.iterationCount;
  results[resultsOffset + word + ${offset + 2}u] = ${variable}.complete;`;
    // In the box route run a separate directional-only kernel, since a WGSL module includes
    // exactly one version of the helper. The first kernel writes both plain and directional hits.
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'trace-grid-directional',
        operation: 'test-empty-space-skip',
        variant: 'directional',
        invocationCount: rays.length,
        bindings: [
          getWGSLKernelBinding('packedRays', rayView),
          getWGSLKernelBinding('directions', directionView),
          getWGSLKernelBinding('fieldComplete', statusView),
          getWGSLKernelBinding('results', hitView, 'read_write')
        ],
        declarations: /* wgsl */ `
fn emptySpaceSkipReadDirection(word: u32) -> u32 {
  return directions[directionsOffset + word];
}
${getGPUEmptySpaceSkipTraversalWGSL()}`,
        body: /* wgsl */ `
  let rayWord = packedRaysOffset + 6u * index;
  let start = vec3i(packedRays[rayWord], packedRays[rayWord + 1u], packedRays[rayWord + 2u]);
  let end = vec3i(packedRays[rayWord + 3u], packedRays[rayWord + 4u], packedRays[rayWord + 5u]);
  let dimensions = vec3u(${shape[0]}u, ${shape[1]}u, ${shape[2] ?? 1}u);
  let valid = fieldComplete[fieldCompleteOffset];
  let plain = traceEmptySpaceSkipField(start, end, dimensions, ${directionCount}u, valid, false);
  let directional = traceEmptySpaceSkipField(start, end, dimensions, ${directionCount}u, valid, true);
  let word = index * ${runsPerRay * 3}u;
  ${writeHit('plain', 0)}
  ${writeHit('directional', 3)}`
      })
    );
    if (boxView) {
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'trace-grid-box',
          operation: 'test-empty-space-skip',
          variant: 'box',
          invocationCount: rays.length,
          bindings: [
            getWGSLKernelBinding('packedRays', rayView),
            getWGSLKernelBinding('directions', directionView),
            getWGSLKernelBinding('boxDistances', boxView),
            getWGSLKernelBinding('fieldComplete', statusView),
            getWGSLKernelBinding('results', hitView, 'read_write')
          ],
          declarations: /* wgsl */ `
fn emptySpaceSkipReadDirection(word: u32) -> u32 {
  return directions[directionsOffset + word];
}
fn emptySpaceSkipReadChebyshev(cell: u32) -> u32 {
  return boxDistances[boxDistancesOffset + cell];
}
${getGPUEmptySpaceSkipTraversalWGSL(true)}`,
          body: /* wgsl */ `
  let rayWord = packedRaysOffset + 6u * index;
  let start = vec3i(packedRays[rayWord], packedRays[rayWord + 1u], packedRays[rayWord + 2u]);
  let end = vec3i(packedRays[rayWord + 3u], packedRays[rayWord + 4u], packedRays[rayWord + 5u]);
  let dimensions = vec3u(${shape[0]}u, ${shape[1]}u, ${shape[2] ?? 1}u);
  let word = index * 9u;
  let box = traceEmptySpaceSkipField(
    start, end, dimensions, ${directionCount}u, fieldComplete[fieldCompleteOffset], true
  );
  ${writeHit('box', 6)}`
        })
      );
    }
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    await check(async (updates = {}) => {
      if (updates.occupancy) occupancyBuffer.write(pack(updates.occupancy), 4);
      if (updates.complete !== undefined)
        certificateBuffer?.write(Uint32Array.of(updates.complete));
      submitGraph(device, compiledGraph);
      const [directionWords, boxWords, statusWords, hitWords] = await Promise.all([
        readUint32(directions),
        boxDistances ? readUint32(boxDistances) : undefined,
        readUint32(status),
        readUint32(hitBuffer)
      ]);
      expect(directionWords[0]).toBe(GUARD);
      expect(directionWords[fieldWords + 1]).toBe(GUARD);
      const hit = (word: number): Hit => ({
        cellIndex: hitWords[word],
        iterationCount: hitWords[word + 1],
        complete: hitWords[word + 2]
      });
      const traces = rays.map((_, index) => {
        const word = index * runsPerRay * 3;
        return {
          plain: hit(word),
          directional: hit(word + 3),
          box: boxDistances ? hit(word + 6) : undefined
        };
      });
      return {
        directionalDistances: directionWords.slice(1, fieldWords + 1),
        chebyshevDistance: boxWords,
        complete: statusWords[0],
        traces
      };
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of ownedBuffers) buffer.destroy();
    }
  }
}

function expectOracle(frame: Frame, scene: Scene, occupied = scene.occupancy): void {
  const effective = occupied.map((value, index) =>
    scene.rasterValidity?.[index] === 0 ? 1 : value
  );
  const expected = computeEmptySpaceSkipOracle(scene.shape, effective);
  expect(frame.complete).toBe(1);
  expect(frame.directionalDistances).toEqual(expected.directionalDistances);
  expect(frame.chebyshevDistance).toEqual(
    scene.hasChebyshevDistance ? expected.chebyshevDistance : undefined
  );
  for (const [index, ray] of scene.rays.entries()) {
    const target = tracePlainGridDDA(scene.shape, effective, ray);
    const {plain, directional, box} = frame.traces[index];
    expect(plain, `plain DDA ray ${index}`).toEqual(target);
    for (const result of box ? [directional, box] : [directional]) {
      expect(result.complete, `ray ${index} completeness`).toBe(1);
      expect(result.cellIndex, `ray ${index} hit`).toBe(target.cellIndex);
      expect(result.iterationCount, `ray ${index} inspected cells`).toBeLessThanOrEqual(
        target.iterationCount
      );
    }
  }
}

it('matches raster storage order across scan blocks and stops at a competing axis crossing', async () => {
  const shape = [263, 3] as const;
  const occupancy = new Uint32Array(789);
  occupancy[260] = 7;
  occupancy[263 + 40] = 1;
  const rasterValidity = new Uint32Array(789).fill(1);
  rasterValidity[2 * 263 + 103] = 0;
  const endpointLimit = GPU_EMPTY_SPACE_SKIP_MAXIMUM_ENDPOINT_TICKS;
  const rays: GridRay[] = [
    [
      [128, 128, 0],
      [263 * 256, 128, 0]
    ],
    [
      [263 * 256, 128, 0],
      [0, 128, 0]
    ],
    [
      [-128, 640, 0],
      [263 * 256, 640, 0]
    ],
    [
      [128, 128, 0],
      [262 * 256 + 128, 640, 0]
    ],
    [
      [-endpointLimit, -4096, 0],
      [endpointLimit, 4608, 0]
    ],
    [
      [260 * 256, 128, 0],
      [0, 128, 0]
    ],
    [
      [0, 128, 0],
      [260 * 256, 128, 0]
    ],
    [
      [0, 768, 0],
      [263 * 256, 768, 0]
    ],
    [
      [38 * 256 + 128, 64, 0],
      [45 * 256 + 128, 960, 0]
    ]
  ];
  const scene = {shape, occupancy, rasterValidity, rays, hasChebyshevDistance: true};
  await withSkipField(scene, async submit => {
    const frame = await submit();
    expectOracle(frame, scene);
    expect(frame.traces[0].plain).toEqual({cellIndex: 260, iterationCount: 261, complete: 1});
    expect(frame.traces[0].directional).toEqual({cellIndex: 260, iterationCount: 2, complete: 1});
    expect(frame.traces[2].directional.cellIndex).toBe(629);
    expect(frame.traces[4].directional.cellIndex).toBe(303);
    expect(frame.traces[6].directional.cellIndex).toBe(MISSING);
    expect(frame.traces[8].directional.cellIndex).toBe(303);

    const next = new Uint32Array(789);
    next[4] = 11;
    expectOracle(await submit({occupancy: next}), scene, next);
  });
});

it('carries the last row through the third level of the segmented scan', async () => {
  const width = 263;
  const height = 250;
  const occupancy = new Uint32Array(width * height);
  const seedCell = width * (height - 1);
  occupancy[seedCell] = 1;
  const scene = {
    shape: [width, height] as const,
    occupancy,
    rays: [
      [
        [0, 0, 0],
        [0, 0, 0]
      ]
    ] as const,
    hasChebyshevDistance: false
  };
  await withSkipField(scene, async submit => {
    const frame = await submit();
    expect(frame.complete).toBe(1);
    expect(frame.directionalDistances[4 * seedCell]).toBe(0);
    // The first cell of scan block 256 is 49 cells to the right of the seed in row 249.
    expect(frame.directionalDistances[4 * 65_535]).toBe(48);
    expect(frame.directionalDistances[4 * 65_536]).toBe(49);
    expect(frame.directionalDistances[4 * 65_537]).toBe(50);
  });
});

it('matches packed noncubic volumes and skips across true oblique corner events', async () => {
  const shape = [13, 9, 7] as const;
  const occupancy = new Uint32Array(819);
  for (const seed of [1, 13, 31, 32, 117, 786]) occupancy[seed] = 1;
  const rays: GridRay[] = [
    [
      [128, 128, 128],
      [1664, 1664, 1664]
    ],
    [
      [1792, 1792, 1792],
      [0, 0, 0]
    ],
    [
      [128, 128, -384],
      [128, 128, 1792]
    ],
    [
      [0, 640, 128],
      [3328, 640, 128]
    ],
    [
      [0, 2304, 128],
      [0, -1024, 128]
    ],
    [
      [0, 0, 1792],
      [3328, 2304, 1792]
    ],
    [
      [128, 128, 128],
      [1536, 1536, 1536]
    ],
    [
      [192, 2208, 32],
      [2816, 601, 1363]
    ],
    [
      [0, 0, 0],
      [0, 0, 0]
    ]
  ];
  const scene = {
    shape,
    occupancy,
    rays,
    hasChebyshevDistance: true,
    volumeEvidence: 'certificate' as const
  };
  await withSkipField(scene, async submit => {
    const first = await submit();
    expectOracle(first, scene);
    expect(first.traces[0].plain).toEqual({cellIndex: 786, iterationCount: 7, complete: 1});
    expect(first.traces[0].directional.iterationCount).toBe(7);
    expect(first.traces[0].box?.iterationCount).toBeLessThan(7);

    const failed = await submit({complete: 0});
    expect(failed.complete).toBe(0);
    expect(failed.directionalDistances).toEqual(Array(6 * 819).fill(0));
    expect(failed.chebyshevDistance).toEqual(Array(819).fill(0));
    for (const {plain, directional, box} of failed.traces) {
      for (const hit of [plain, directional, box]) {
        expect(hit).toEqual({cellIndex: MISSING, iterationCount: 0, complete: 0});
      }
    }

    const empty = new Uint32Array(819);
    const replay = await submit({complete: 1, occupancy: empty});
    expectOracle(replay, scene, empty);
    expect(replay.traces[0].box).toEqual({cellIndex: MISSING, iterationCount: 1, complete: 1});
  });
});

it('distinguishes an authoritative empty voxel from occupancy of unknown completeness', async () => {
  const scene = {
    shape: [1, 1, 1] as const,
    occupancy: Uint32Array.of(0),
    rays: [
      [
        [128, 128, 128],
        [128, 128, 128]
      ]
    ] as const,
    hasChebyshevDistance: true
  };
  await withSkipField(scene, async submit => {
    const frame = await submit();
    expect(frame.complete).toBe(0);
    expect(frame.directionalDistances).toEqual(Array(6).fill(0));
    expect(frame.chebyshevDistance).toEqual([0]);
    const unknown = {cellIndex: MISSING, iterationCount: 0, complete: 0};
    expect(frame.traces).toEqual([{plain: unknown, directional: unknown, box: unknown}]);
  });
  await withSkipField({...scene, volumeEvidence: 'authoritative'}, async submit => {
    const frame = await submit();
    expect(frame.complete).toBe(1);
    expect(frame.directionalDistances).toEqual(Array(6).fill(MISSING));
    expect(frame.chebyshevDistance).toEqual([MISSING]);
    const miss = {cellIndex: MISSING, iterationCount: 1, complete: 1};
    expect(frame.traces).toEqual([{plain: miss, directional: miss, box: miss}]);
  });
});

it('handles a singleton raster without box output and refuses an out-of-range query', async () => {
  const scene = {
    shape: [1, 1] as const,
    occupancy: Uint32Array.of(1),
    rays: [
      [
        [256, 128, 0],
        [-256, 128, 0]
      ],
      [
        [256, 128, 0],
        [512, 128, 0]
      ],
      [
        [128, 128, 0],
        [128, 128, 0]
      ]
    ] as const,
    hasChebyshevDistance: false
  };
  const outOfRange: GridRay = [
    [GPU_EMPTY_SPACE_SKIP_MAXIMUM_ENDPOINT_TICKS + 1, 128, 0],
    [0, 128, 0]
  ];
  await withSkipField({...scene, rays: [...scene.rays, outOfRange]}, async submit => {
    const frame = await submit();
    const outOfRangeTrace = frame.traces.pop();
    expectOracle(frame, scene);
    expect(outOfRangeTrace?.plain).toEqual({cellIndex: MISSING, iterationCount: 0, complete: 0});
    expect(outOfRangeTrace?.directional).toEqual(outOfRangeTrace?.plain);
  });
});

it('takes the direct Chebyshev route for one raster row', async () => {
  const scene = {
    shape: [5, 1] as const,
    occupancy: Uint32Array.of(0, 0, 0, 1, 0),
    rays: [
      [
        [0, 128, 0],
        [1280, 128, 0]
      ]
    ] as const,
    hasChebyshevDistance: true
  };
  await withSkipField(scene, async submit => {
    const frame = await submit();
    expectOracle(frame, scene);
    expect(frame.chebyshevDistance).toEqual([3, 2, 1, 0, 1]);
  });
});

it('destroys every earlier fixture buffer when the final allocation fails', async () => {
  const scene = {
    shape: [1, 1] as const,
    occupancy: Uint32Array.of(0),
    rasterValidity: Uint32Array.of(1),
    rays: [
      [
        [0, 0, 0],
        [0, 0, 0]
      ]
    ] as const,
    hasChebyshevDistance: true
  };
  const allocatedBuffers: Buffer[] = [];
  const allocationFailure = new Error('Injected hit buffer allocation failure');
  await expect(
    withSkipField(
      scene,
      async () => {
        throw new Error('Unexpected submission after the failed allocation');
      },
      create => {
        if (allocatedBuffers.length === 6) throw allocationFailure;
        const buffer = create();
        allocatedBuffers.push(buffer);
        return buffer;
      }
    )
  ).rejects.toBe(allocationFailure);
  expect(allocatedBuffers).toHaveLength(6);
  expect(allocatedBuffers.every(buffer => buffer.destroyed)).toBe(true);
});
