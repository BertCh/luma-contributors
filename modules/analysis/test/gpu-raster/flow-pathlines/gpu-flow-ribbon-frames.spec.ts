// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUFlowPathlinesParameterValues,
  GPUFlowPathlines
} from '../../../src/raster-analysis/flow-pathlines/index';
import {
  getGPUFlowRibbonFramesParameterValues,
  GPUFlowRibbonFrames
} from '../../../src/raster-analysis/flow-pathlines/ribbon-frames/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeRibbonFramesReference,
  makeQuarterTurnTrajectory,
  type RibbonPoint,
  type RibbonReference,
  type RibbonTrajectory
} from './flow-ribbon-frames-reference';

const COMPONENT_COUNTS = {
  float32: 1,
  float32x2: 2,
  float32x3: 3,
  float32x4: 4,
  uint32: 1,
  uint32x4: 4
};
type TestFormat = keyof typeof COMPONENT_COUNTS;

type RibbonReadback = Omit<RibbonReference, 'frames' | 'ribbonEdges' | 'validity'> & {
  frames: number[];
  ribbonEdges: number[];
  validity: number[];
};

function createTestGraph(device: Device, id: string) {
  const graph = new GPUCommandGraph(device, {id});
  const buffers: Buffer[] = [];
  const input = <Format extends TestFormat>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
  };
  const output = <Format extends TestFormat>(name: string, format: Format, length: number) => {
    const buffer = createOutputBuffer(device, length * COMPONENT_COUNTS[format]);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  return {graph, input, output, destroy: () => buffers.forEach(buffer => buffer.destroy())};
}

function makeRibbonOutputs(testGraph: ReturnType<typeof createTestGraph>, vertexCount: number) {
  const frames = testGraph.output('frames', 'float32x3', 3 * vertexCount);
  const ribbonEdges = testGraph.output('edges', 'float32x3', 2 * vertexCount);
  const validity = testGraph.output('ribbon-validity', 'uint32', vertexCount);
  const uncertainCount = testGraph.output('uncertain-count', 'uint32', 1);
  const unresolvedCount = testGraph.output('unresolved-count', 'uint32', 1);
  const approximation = testGraph.output('ribbon-approximation', 'uint32', 1);
  return {
    views: {
      frames: frames.view,
      ribbonEdges: ribbonEdges.view,
      validity: validity.view,
      status: {
        uncertainCount: uncertainCount.view,
        unresolvedCount: unresolvedCount.view,
        approximation: approximation.view
      }
    },
    async read(): Promise<RibbonReadback> {
      const [frameWords, edgeWords, validRows, uncertain, unresolved, approximate] =
        await Promise.all([
          readFloat32(frames.buffer),
          readFloat32(ribbonEdges.buffer),
          readUint32(validity.buffer),
          readUint32(uncertainCount.buffer),
          readUint32(unresolvedCount.buffer),
          readUint32(approximation.buffer)
        ]);
      return {
        frames: frameWords,
        ribbonEdges: edgeWords,
        validity: validRows,
        uncertainCount: uncertain[0],
        unresolvedCount: unresolved[0],
        approximation: approximate[0]
      };
    }
  };
}

function expectRibbonWords(actual: readonly number[], expected: Float32Array) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, word) => {
    if (Number.isNaN(value)) {
      expect(Number.isNaN(actual[word]), `word ${word}`).toBe(true);
    } else {
      expect(Number.isFinite(actual[word]), `word ${word}`).toBe(true);
      expect(Math.abs(actual[word] - value), `word ${word}`).toBeLessThanOrEqual(
        3e-5 * Math.max(1, Math.abs(value))
      );
    }
  });
}

function expectRibbon(actual: RibbonReadback, expected: RibbonReference) {
  expect(actual.validity).toEqual(Array.from(expected.validity));
  expect(actual.uncertainCount).toBe(expected.uncertainCount);
  expect(actual.unresolvedCount).toBe(expected.unresolvedCount);
  expect(actual.approximation).toBe(expected.approximation);
  expectRibbonWords(actual.frames, expected.frames);
  expectRibbonWords(actual.ribbonEdges, expected.ribbonEdges);
}

it('matches serial transport on straight, circular and helical paths and replays width and normal', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testGraph = createTestGraph(device, 'ribbon-curves');
  const samplesPerTrajectory = 97;
  const trajectories: RibbonTrajectory[] = [
    {
      positions: Array.from(
        {length: samplesPerTrajectory},
        (_, row): RibbonPoint => [row * 0.5, 2, 3]
      )
    },
    makeQuarterTurnTrajectory(samplesPerTrajectory, 0),
    makeQuarterTurnTrajectory(samplesPerTrajectory, 0.625)
  ];
  const width = 1.25;
  const initialNormal: RibbonPoint = [1, 1, 0.125];
  try {
    const {graph} = testGraph;
    const positions = testGraph.input(
      'positions',
      'float32x3',
      Float32Array.from(trajectories.flatMap(trajectory => trajectory.positions.flat()))
    );
    const parameters = testGraph.input(
      'shape',
      'float32',
      getGPUFlowRibbonFramesParameterValues({ribbonWidth: width, initialNormal})
    );
    const output = makeRibbonOutputs(testGraph, trajectories.length * samplesPerTrajectory);
    graph.add(
      new GPUFlowRibbonFrames({
        positions: positions.view,
        samplesPerTrajectory,
        parameters: parameters.view,
        output: output.views
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expectRibbon(
        await output.read(),
        computeRibbonFramesReference(trajectories, width, initialNormal)
      );

      const newWidth = 2.5;
      const newNormal: RibbonPoint = [0, 0, 2];
      parameters.buffer.write(
        getGPUFlowRibbonFramesParameterValues({ribbonWidth: newWidth, initialNormal: newNormal})
      );
      submitGraph(device, compiled);
      expectRibbon(
        await output.read(),
        computeRibbonFramesReference(trajectories, newWidth, newNormal)
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    testGraph.destroy();
  }
});

it('handles duplicate spans, both reversal routes, missing runs and sample-major XYZW replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testGraph = createTestGraph(device, 'ribbon-degenerate');
  const samplesPerTrajectory = 17;
  const nearRise = 2 ** -13;
  const cuspRise = 2 ** -22;
  const repeatedOrigin: RibbonPoint = [0, 0, 0];
  const stationary: RibbonPoint = [1, 1, 0];
  const trajectories: RibbonTrajectory[] = [
    {
      positions: [
        ...Array<RibbonPoint>(9).fill(repeatedOrigin),
        [1, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
        [2, 0, 0],
        [2, 1, 0],
        [2, 1, 0],
        [2, 1, 0],
        [2, 1, 0]
      ],
      mask: Array.from({length: samplesPerTrajectory}, (_, row) => (row === 15 ? 0 : 9))
    },
    {
      positions: [
        [0, 0, 0],
        [1, 0, 0],
        [0, nearRise, 0],
        [-1, nearRise, 0],
        [0, nearRise + cuspRise, 0],
        ...Array<RibbonPoint>(12).fill([1, nearRise + cuspRise, 0.25])
      ]
    },
    {
      positions: [
        [0, 0, 0],
        [0, 1, 0],
        [NaN, 1, 0],
        [0, 1, 0],
        ...Array<RibbonPoint>(13).fill(stationary)
      ]
    },
    {positions: Array<RibbonPoint>(samplesPerTrajectory).fill(stationary)}
  ];
  const vertexCount = trajectories.length * samplesPerTrajectory;
  const positions = new Float32Array(4 * vertexCount);
  const selection = new Uint32Array(vertexCount);
  for (let sample = 0; sample < samplesPerTrajectory; sample++) {
    for (const [trajectoryIndex, trajectory] of trajectories.entries()) {
      const inputRow = sample * trajectories.length + trajectoryIndex;
      positions.set([...trajectory.positions[sample], NaN], 4 * inputRow);
      selection[inputRow] = trajectory.mask?.[sample] ?? 1;
    }
  }
  const width = 0.75;
  const initialNormal: RibbonPoint = [0, 1, 0];
  try {
    const {graph} = testGraph;
    const mask = testGraph.input('mask', 'uint32', selection);
    const packedParameters = getGPUFlowRibbonFramesParameterValues({
      ribbonWidth: width,
      initialNormal
    });
    const parameters = testGraph.input('shape', 'float32', packedParameters);
    const output = makeRibbonOutputs(testGraph, vertexCount);
    graph.add(
      new GPUFlowRibbonFrames({
        positions: testGraph.input('positions', 'float32x4', positions).view,
        mask: mask.view,
        inputLayout: 'sample-major',
        samplesPerTrajectory,
        parameters: parameters.view,
        output: output.views
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const result = await output.read();
      expectRibbon(result, computeRibbonFramesReference(trajectories, width, initialNormal));
      expect(result.uncertainCount).toBe(3);
      expect(result.unresolvedCount).toBe(19);
      expect(result.frames.slice(0, 9)).toEqual(result.frames.slice(72, 81));

      parameters.buffer.write(Float32Array.of(NaN, ...initialNormal));
      submitGraph(device, compiled);
      expectRibbon(
        await output.read(),
        computeRibbonFramesReference(trajectories, NaN, initialNormal)
      );

      parameters.buffer.write(packedParameters);
      mask.buffer.write(new Uint32Array(vertexCount));
      submitGraph(device, compiled);
      const masked = trajectories.map(trajectory => ({
        ...trajectory,
        mask: Array<number>(samplesPerTrajectory).fill(0)
      }));
      expectRibbon(await output.read(), computeRibbonFramesReference(masked, width, initialNormal));
    } finally {
      compiled.destroy();
    }
  } finally {
    testGraph.destroy();
  }
});

it('normalizes a chord beyond float32 subtraction range and marks unrepresentable edges', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testGraph = createTestGraph(device, 'ribbon-large-coordinates');
  const trajectories: RibbonTrajectory[] = [
    {
      positions: [
        [-3e38, 0, 0],
        [3e38, 0, 0]
      ]
    },
    {
      positions: [
        [0, 0, 3e38],
        [1, 0, 3e38]
      ]
    }
  ];
  const initialNormal: RibbonPoint = [0, 0, 1];
  try {
    const {graph} = testGraph;
    const positions = testGraph.input(
      'positions',
      'float32x3',
      Float32Array.from(trajectories.flatMap(trajectory => trajectory.positions.flat()))
    );
    const parameters = testGraph.input(
      'shape',
      'float32',
      getGPUFlowRibbonFramesParameterValues({ribbonWidth: 2, initialNormal})
    );
    const output = makeRibbonOutputs(testGraph, 4);
    graph.add(
      new GPUFlowRibbonFrames({
        positions: positions.view,
        samplesPerTrajectory: 2,
        parameters: parameters.view,
        output: output.views
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expectRibbon(
        await output.read(),
        computeRibbonFramesReference(trajectories, 2, initialNormal)
      );
      parameters.buffer.write(
        getGPUFlowRibbonFramesParameterValues({ribbonWidth: 3e38, initialNormal})
      );
      submitGraph(device, compiled);
      expectRibbon(
        await output.read(),
        computeRibbonFramesReference(trajectories, 3e38, initialNormal)
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    testGraph.destroy();
  }
});

it('classifies two representable corners on opposite sides of the 180-degree fallback cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testGraph = createTestGraph(device, 'ribbon-cusp-threshold');
  const quantum = 2 ** -26;
  const getTrajectory = (height: number): RibbonTrajectory => ({
    positions: [
      [0, 0, 0],
      [1, 1, 1],
      [136 * quantum, 0, height]
    ]
  });
  try {
    const positions = testGraph.input(
      'positions',
      'float32x3',
      Float32Array.from(getTrajectory(quantum).positions.flat())
    );
    const parameters = testGraph.input(
      'shape',
      'float32',
      getGPUFlowRibbonFramesParameterValues({ribbonWidth: 2})
    );
    const output = makeRibbonOutputs(testGraph, 3);
    testGraph.graph.add(
      new GPUFlowRibbonFrames({
        positions: positions.view,
        samplesPerTrajectory: 3,
        parameters: parameters.view,
        output: output.views
      })
    );
    const compiled = testGraph.graph.compile();
    try {
      for (const [height, expected] of [
        [quantum, [1, 0, 1]],
        [-quantum, [0, 0, 0]]
      ] as const) {
        const trajectory = getTrajectory(height);
        positions.buffer.write(Float32Array.from(trajectory.positions.flat()));
        submitGraph(device, compiled);
        const result = await output.read();
        expect([result.uncertainCount, result.unresolvedCount, result.approximation]).toEqual(
          expected
        );
        expectRibbon(result, computeRibbonFramesReference([trajectory], 2));
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    testGraph.destroy();
  }
});

it('preserves the least-aligned axis across chord rounding and uses X for an actual X/Y tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testGraph = createTestGraph(device, 'ribbon-axis-selection');
  const trajectories: RibbonTrajectory[] = [
    {
      positions: [
        [-(2 ** -26), 0, 0],
        [1, 1, 2]
      ]
    },
    {
      positions: [
        [0, 0, 0],
        [1, 1, 2]
      ]
    }
  ];
  try {
    const positions = testGraph.input(
      'positions',
      'float32x3',
      Float32Array.from(trajectories.flatMap(trajectory => trajectory.positions.flat()))
    );
    const parameters = testGraph.input(
      'shape',
      'float32',
      getGPUFlowRibbonFramesParameterValues({ribbonWidth: 2})
    );
    const output = makeRibbonOutputs(testGraph, 4);
    testGraph.graph.add(
      new GPUFlowRibbonFrames({
        positions: positions.view,
        samplesPerTrajectory: 2,
        parameters: parameters.view,
        output: output.views
      })
    );
    const compiled = testGraph.graph.compile();
    try {
      submitGraph(device, compiled);
      const result = await output.read();
      expectRibbon(result, computeRibbonFramesReference(trajectories, 2));
      const inverseLength = 1 / Math.sqrt(30);
      expectRibbonWords(
        result.frames.slice(3, 6),
        Float32Array.of(-inverseLength, 5 * inverseLength, -2 * inverseLength)
      );
      expectRibbonWords(
        result.frames.slice(21, 24),
        Float32Array.of(5 * inverseLength, -inverseLength, -2 * inverseLength)
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    testGraph.destroy();
  }
});

it('reports subnormal hint and offset limits on replay while keeping supported boundary values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testGraph = createTestGraph(device, 'ribbon-subnormal-limits');
  const minimumNormal = 2 ** -126;
  const trajectory: RibbonTrajectory = {
    positions: [
      [0, 3 * minimumNormal, 3 * minimumNormal],
      [1, 3 * minimumNormal, 3 * minimumNormal]
    ]
  };
  try {
    const positions = testGraph.input(
      'positions',
      'float32x3',
      Float32Array.from(trajectory.positions.flat())
    );
    const parameters = testGraph.input(
      'shape',
      'float32',
      getGPUFlowRibbonFramesParameterValues({
        ribbonWidth: 2,
        initialNormal: [0, 0, minimumNormal]
      })
    );
    const output = makeRibbonOutputs(testGraph, 2);
    testGraph.graph.add(
      new GPUFlowRibbonFrames({
        positions: positions.view,
        samplesPerTrajectory: 2,
        parameters: parameters.view,
        output: output.views
      })
    );
    const compiled = testGraph.graph.compile();
    try {
      submitGraph(device, compiled);
      const normalHint = await output.read();
      expect(normalHint.validity).toEqual([1, 1]);
      expectRibbonWords(normalHint.frames.slice(3, 6), Float32Array.of(0, 0, 1));

      for (const [width, hint] of [
        [2, [0, 0, minimumNormal / 2]],
        [2 * minimumNormal, [0, 1, 1]]
      ] as const) {
        // Bypass the packer deliberately to test replay of raw parameter records.
        parameters.buffer.write(Float32Array.of(width, ...hint));
        submitGraph(device, compiled);
        const rejected = await output.read();
        expect(rejected.validity).toEqual([0, 0]);
        expect([rejected.uncertainCount, rejected.unresolvedCount, rejected.approximation]).toEqual(
          [0, 2, 0]
        );
        expectRibbon(rejected, computeRibbonFramesReference([trajectory], width, hint));
      }

      parameters.buffer.write(
        getGPUFlowRibbonFramesParameterValues({
          ribbonWidth: 2 * minimumNormal,
          initialNormal: [0, 1, 0]
        })
      );
      submitGraph(device, compiled);
      const axisAligned = await output.read();
      expect(axisAligned.validity).toEqual([1, 1]);
      expect(axisAligned.unresolvedCount).toBe(0);
      expect([axisAligned.ribbonEdges[1], axisAligned.ribbonEdges[4]]).toEqual([
        2 * minimumNormal,
        4 * minimumNormal
      ]);
    } finally {
      compiled.destroy();
    }
  } finally {
    testGraph.destroy();
  }
});

it('frames a GPUFlowPathlines accepted prefix while preserving its exact words and termination', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const testGraph = createTestGraph(device, 'ribbon-integrated-pathlines');
  const {graph, input, output} = testGraph;
  const trajectories: RibbonTrajectory[] = [
    {
      positions: [
        [0.5, 1.5, 0],
        [1.5, 1.5, 0],
        [2.5, 1.5, 0]
      ]
    },
    {
      positions: [
        [2.5, 1.5, 0],
        [3.5, 1.5, 0],
        [NaN, NaN, 0]
      ],
      mask: [1, 1, 0]
    }
  ];
  try {
    const positions = output('path-positions', 'float32x2', 6);
    const times = output('path-times', 'float32x2', 6);
    const validity = output('path-validity', 'uint32', 6);
    const traceDiagnostics = output('path-termination', 'uint32x4', 2);
    const approximation = output('path-approximation', 'uint32', 1);
    const trace = new GPUFlowPathlines({
      mode: 'pathline',
      grid: {width: 4, height: 3, affine: [1, 0, 0, 0, -1, 3], pixelInterpretation: 'area'},
      temporalContext: {
        axis: {kind: 'irregular'},
        encoding: 'float32-relative',
        unit: 'second',
        epoch: 0n
      },
      snapshotCount: 2,
      maximumIterations: 2,
      seeds: input('seeds', 'float32x2', Float32Array.of(0.5, 1.5, 2.5, 1.5)).view,
      parameters: input(
        'timing',
        'float32',
        getGPUFlowPathlinesParameterValues({
          snapshotTimes: [0, 4],
          startTime: 0,
          endTime: 4,
          timeStep: 1
        })
      ).view,
      velocityX: {
        id: 'east',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: input('east', 'float32', new Float32Array(24).fill(1)).view
        }
      },
      velocityY: {
        id: 'north',
        format: 'float32',
        storage: {kind: 'buffer', values: input('north', 'float32', new Float32Array(24)).view}
      },
      output: {
        positions: positions.view,
        times: times.view,
        validity: validity.view,
        traceDiagnostics: traceDiagnostics.view,
        status: {approximation: approximation.view}
      }
    });
    graph.add(trace);
    const ribbon = makeRibbonOutputs(testGraph, 6);
    graph.add(
      new GPUFlowRibbonFrames({
        positions: positions.view,
        mask: validity.view,
        samplesPerTrajectory: trace.slotsPerSeed,
        parameters: input(
          'shape',
          'float32',
          getGPUFlowRibbonFramesParameterValues({ribbonWidth: 1})
        ).view,
        output: ribbon.views
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      const [positionWords, timeWords, validityWords, diagnostics, approximationWords, result] =
        await Promise.all([
          readUint32(positions.buffer),
          readUint32(times.buffer),
          readUint32(validity.buffer),
          readUint32(traceDiagnostics.buffer),
          readUint32(approximation.buffer),
          ribbon.read()
        ]);
      const expectedPosition = new Uint32Array(
        Float32Array.of(0.5, 1.5, 1.5, 1.5, 2.5, 1.5, 2.5, 1.5, 3.5, 1.5, 0, 0).buffer
      );
      const expectedTime = new Uint32Array(
        Float32Array.of(0, 0, 1, 0, 2, 0, 0, 0, 1, 0, 0, 0).buffer
      );
      expectedPosition.fill(0x7fc00000, 10);
      expectedTime.fill(0x7fc00000, 10);
      expect(positionWords).toEqual(Array.from(expectedPosition));
      expect(timeWords).toEqual(Array.from(expectedTime));
      expect(validityWords).toEqual([1, 1, 1, 1, 1, 0]);
      expect(diagnostics).toEqual([4, 2, 1, 0, 1, 1, 0, 0]);
      expect(approximationWords).toEqual([1]);
      expectRibbon(result, computeRibbonFramesReference(trajectories, 1));
    } finally {
      compiled.destroy();
    }
  } finally {
    testGraph.destroy();
  }
});
