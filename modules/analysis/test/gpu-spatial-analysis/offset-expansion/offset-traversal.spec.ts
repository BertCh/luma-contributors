// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createRiverBend} from '../../../../../website/src/gpu/data/hydrography';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {CPUOffsetCurveComponentsOperation} from '../../../src/gpu-spatial-analysis/geometry-refinement/cpu-offset-curve-components-operation';
import {GPUOffsetCurveComponents} from '../../../src/gpu-spatial-analysis/geometry-refinement/gpu-offset-curve-components';
import {GPUOffsetCurveComponentsOperation} from '../../../src/gpu-spatial-analysis/geometry-refinement/gpu-offset-curve-components-operation';
import {createOffsetComponentAssemblyNodes} from '../../../src/gpu-spatial-analysis/geometry-refinement/offset-component-assembly';
import {GPUOffsetCurve} from '../../../src/gpu-spatial-analysis/outline-geometry/gpu-offset-curve';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createOracleFixture} from '../global-coordinates/output-oracle-fixture';
import {
  createOffsetSuccessorFixture,
  OFFSET_TRAVERSAL_EXPECTED,
  OFFSET_TRAVERSAL_INPUT,
  OFFSET_TRAVERSAL_OPERATION_PROPS,
  OFFSET_TRAVERSAL_STATUS,
  REDUCED_RIVER_VERTEX_COUNT,
  RIVER_OFFSET_OPTIONS
} from './offset-traversal-fixture';

it.each([
  {route: 'reference', segmentCapacity: 4, maximumIterations: 0},
  {route: 'reference', segmentCapacity: 4, maximumIterations: 3},
  {route: 'split dispatch', segmentCapacity: 16, maximumIterations: 1},
  {route: 'split dispatch', segmentCapacity: 16, maximumIterations: 3},
  {
    route: 'split dispatch without survivors',
    segmentCapacity: 16,
    maximumIterations: 0,
    noSurvivors: true
  },
  {route: 'wide workgroup', segmentCapacity: 2304, maximumIterations: 2},
  {route: 'wide workgroup', segmentCapacity: 2304, maximumIterations: 3}
])('matches the CPU offset operation on the $route route at budget $maximumIterations', async ({
  segmentCapacity,
  maximumIterations,
  noSurvivors
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = {...OFFSET_TRAVERSAL_OPERATION_PROPS, segmentCapacity, maximumIterations};
  // At separation zero both raw parts are inside the distance-one band and leave no work.
  const rawPositions = noSurvivors
    ? OFFSET_TRAVERSAL_INPUT.original.positions
    : OFFSET_TRAVERSAL_INPUT.raw.positions;
  const inputs = {
    originalPositions: {
      format: 'float32x2' as const,
      values: OFFSET_TRAVERSAL_INPUT.original.positions
    },
    originalOffsets: {
      format: 'uint32' as const,
      values: OFFSET_TRAVERSAL_INPUT.original.lineOffsets
    },
    rawPositions: {format: 'float32x2' as const, values: rawPositions},
    rawOffsets: {format: 'uint32' as const, values: OFFSET_TRAVERSAL_INPUT.raw.lineOffsets}
  };
  const outputs = Object.values(props.output);
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUOffsetCurveComponentsOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUOffsetCurveComponentsOperation(props)]
  });
  const expectedStatus = noSurvivors
    ? Array(8).fill(0)
    : OFFSET_TRAVERSAL_STATUS[maximumIterations];
  expect(Array.from(gpu['status'])).toEqual(expectedStatus);
  expect(gpu['status']).toEqual(cpu['status']);
  if (maximumIterations === 3) {
    for (const [port, expected] of Object.entries(OFFSET_TRAVERSAL_EXPECTED)) {
      expect(Array.from(gpu[port]), port).toEqual(expected);
      expect(gpu[port], port).toEqual(cpu[port]);
    }
  }
});

// The CPU evaluates cuts in float64. This planar-unit allowance covers the f32 shader's
// intermediate arithmetic for computed intersections, following the offset operation parity spec.
const RIVER_INTERSECTION_TOLERANCE = 2e-5;

function getVertexWordKeys(positions: Float32Array): string[] {
  const words = new Uint32Array(positions.buffer, positions.byteOffset, positions.length);
  return Array.from(
    {length: positions.length / 2},
    (_, vertex) => `${words[vertex * 2]}:${words[vertex * 2 + 1]}`
  );
}

type OffsetPolyline = {positions: Float32Array; sourceEdges: ArrayLike<number>};

// Each sample must advance along the comparison line on the same source edge. Checking both
// directions also catches a shortened or skipped span whose remaining vertices still match.
function expectOrderedOffsetCoverage(line: OffsetPolyline, reference: OffsetPolyline): void {
  let referenceEnd = 2;
  let fraction = 0;
  for (let end = 2; end < line.positions.length; end += 2) {
    const sourceEdge = line.sourceEdges[end / 2];
    for (const sample of [0.5, 1]) {
      const sampleX = (1 - sample) * line.positions[end - 2] + sample * line.positions[end];
      const sampleY = (1 - sample) * line.positions[end - 1] + sample * line.positions[end + 1];
      let matched = false;
      while (referenceEnd < reference.positions.length) {
        const startX = reference.positions[referenceEnd - 2];
        const startY = reference.positions[referenceEnd - 1];
        const edgeX = reference.positions[referenceEnd] - startX;
        const edgeY = reference.positions[referenceEnd + 1] - startY;
        const squaredLength = edgeX ** 2 + edgeY ** 2;
        if (sourceEdge === reference.sourceEdges[referenceEnd / 2] && squaredLength > 0) {
          const projection =
            ((sampleX - startX) * edgeX + (sampleY - startY) * edgeY) / squaredLength;
          const nextFraction = Math.max(fraction, Math.min(1, projection));
          const distance = Math.hypot(
            sampleX - startX - nextFraction * edgeX,
            sampleY - startY - nextFraction * edgeY
          );
          if (distance <= RIVER_INTERSECTION_TOLERANCE) {
            matched = true;
            fraction = nextFraction;
            break;
          }
        }
        referenceEnd += 2;
        fraction = 0;
      }
      expect(matched, `vertex ${end / 2}, fraction ${sample}, source edge ${sourceEdge}`).toBe(
        true
      );
    }
  }
}

it.each([
  REDUCED_RIVER_VERTEX_COUNT,
  24
])('matches the CPU operation on the %i-vertex Ohio River offset', async vertexCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOracleFixture(device);
  const options = RIVER_OFFSET_OPTIONS;
  const rawCount = vertexCount * options.rowsPerVertex;
  // Use the website's Natural Earth reach and sampling function in a fixed 3:2 viewport.
  const river = createRiverBend(1, vertexCount, {width: 1.5, height: 1});
  const originalPositions = Float32Array.from(river.flat());
  const original = {
    positions: fixture.input('float32x2', Array.from(originalPositions)),
    lineOffsets: fixture.input('uint32', [0, vertexCount])
  };
  const rawPositions = fixture.output('float32x2', rawCount);
  const raw = {
    positions: rawPositions.view,
    lineOffsets: fixture.input('uint32', [0, rawCount])
  };
  const positions = fixture.output('float32x2', options.vertexCapacity);
  const components = fixture.output('uint32x4', options.componentCapacity);
  const sourceEdges = fixture.output('uint32', options.vertexCapacity);
  const status = fixture.output('uint32x4', 2);
  let compiled: ReturnType<typeof fixture.graph.compile> | undefined;
  try {
    fixture.graph.add(
      new GPUOffsetCurve({
        ...original,
        joinStyle: 'round',
        quadSegments: options.quadSegments,
        insideTurns: 'buffer',
        parameters: fixture.input('float32', [options.distance, 5, 0, 0]),
        output: {positions: raw.positions}
      })
    );
    fixture.graph.add(
      new GPUOffsetCurveComponents({
        original,
        raw,
        distance: options.distance,
        tolerance: options.tolerance,
        rowsPerVertex: options.rowsPerVertex,
        segmentCapacity: options.segmentCapacity,
        intersectionCapacity: options.intersectionCapacity,
        output: {
          positions: positions.view,
          components: components.view,
          sourceEdges: sourceEdges.view,
          status: status.view
        }
      })
    );
    compiled = fixture.graph.compile();
    const encoder = device.createCommandEncoder({id: `offset-river-${vertexCount}`});
    const encodeStart = performance.now();
    compiled.encode(encoder, {parameters: undefined});
    performance.measure(`offset-river-${vertexCount}-host-encode`, {
      start: encodeStart,
      end: performance.now()
    });
    const commandBuffer = encoder.finish();
    const submitStart = performance.now();
    device.submit(commandBuffer);
    const words = await status.read();
    performance.measure(`offset-river-${vertexCount}-submit-to-status-readback`, {
      start: submitStart,
      end: performance.now()
    });
    const [writtenComponents, writtenVertices] = words;
    expect(writtenComponents).toBeGreaterThan(0);
    expect(writtenComponents).toBeLessThanOrEqual(options.componentCapacity);
    expect(writtenVertices).toBeLessThanOrEqual(options.vertexCapacity);
    expect(words.slice(4)).toEqual([0, 0, 0, 0]);
    expect(words.slice(2, 4)).toEqual([writtenComponents, writtenVertices]);

    const gpuRawPositions = Float32Array.from(await rawPositions.read());
    for (const coordinate of gpuRawPositions) {
      expect(Number.isFinite(coordinate) && coordinate !== 12345).toBe(true);
    }
    const props = {...OFFSET_TRAVERSAL_OPERATION_PROPS, ...options, lineCount: 1};
    const cpu = await runOperationGraph(device, {
      inputs: {
        originalPositions: {format: 'float32x2', values: originalPositions},
        originalOffsets: {format: 'uint32', values: Uint32Array.of(0, vertexCount)},
        rawPositions: {format: 'float32x2', values: gpuRawPositions},
        rawOffsets: {format: 'uint32', values: Uint32Array.of(0, rawCount)}
      },
      outputs: Object.values(props.output),
      operations: [new CPUOffsetCurveComponentsOperation(props)]
    });
    // Clip intersections can subdivide the same raw segment differently in f32 and f64.
    // Require the same component, ordered geometry and origin of every segment in both directions.
    const expectedVertexCount = cpu['status'][1];
    expect(Array.from(cpu['status'])).toEqual([
      1,
      expectedVertexCount,
      1,
      expectedVertexCount,
      0,
      0,
      0,
      0
    ]);
    expect(words).toEqual([1, writtenVertices, 1, writtenVertices, 0, 0, 0, 0]);
    expect((await components.read()).slice(0, 4)).toEqual([0, writtenVertices, 0, 0]);
    expect(Array.from(cpu['components'].subarray(0, 4))).toEqual([0, expectedVertexCount, 0, 0]);
    const expectedPositions = Float32Array.from(
      cpu['positions'].subarray(0, expectedVertexCount * 2)
    );
    const actualPositions = Float32Array.from(
      (await positions.read()).slice(0, writtenVertices * 2)
    );
    const actualSources = (await sourceEdges.read()).slice(0, writtenVertices);
    const expectedSources = cpu['sourceEdges'].subarray(0, expectedVertexCount);
    expect(actualSources[0]).toBe(expectedSources[0]);
    for (const endpoint of [0, 1]) {
      const actualStart = endpoint * (actualPositions.length - 2);
      const expectedStart = endpoint * (expectedPositions.length - 2);
      expect(
        Math.hypot(
          actualPositions[actualStart] - expectedPositions[expectedStart],
          actualPositions[actualStart + 1] - expectedPositions[expectedStart + 1]
        )
      ).toBeLessThanOrEqual(RIVER_INTERSECTION_TOLERANCE);
    }
    const rawWords = new Set(getVertexWordKeys(gpuRawPositions));
    const copiedEndpoints = (polyline: Float32Array, sources: ArrayLike<number>) =>
      getVertexWordKeys(polyline).flatMap((key, vertex) =>
        rawWords.has(key) ? [{key, source: sources[vertex]}] : []
      );
    const expectedEndpoints = copiedEndpoints(expectedPositions, expectedSources);
    expect(expectedEndpoints.length).toBeGreaterThan(0);
    expect(copiedEndpoints(actualPositions, actualSources)).toEqual(expectedEndpoints);

    const actualLine = {positions: actualPositions, sourceEdges: actualSources};
    const expectedLine = {positions: expectedPositions, sourceEdges: expectedSources};
    expectOrderedOffsetCoverage(actualLine, expectedLine);
    expectOrderedOffsetCoverage(expectedLine, actualLine);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  {fragmentCount: 129, maximumIterations: 128, expectedGate: 1},
  {fragmentCount: 129, maximumIterations: 129, expectedGate: 1},
  {fragmentCount: 129, maximumIterations: 192, expectedGate: 0},
  {fragmentCount: 0, maximumIterations: 192, expectedGate: 0}
])('wide traversal visits $fragmentCount fragments with budget $maximumIterations', async ({
  fragmentCount,
  maximumIterations,
  expectedGate
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOracleFixture(device);
  let compiled: ReturnType<typeof fixture.graph.compile> | undefined;
  try {
    const capacity = 68096; // Fixed above the 64-lane route.
    const fragments = new Float32Array(capacity * 4);
    const metadata = new Uint32Array(capacity * 4);
    for (let fragment = 0; fragment < fragmentCount; fragment++) {
      fragments.set([fragment, 1, fragment + 1, 1], fragment * 4);
      metadata.set([0, 1000 + fragment, 1, 0], fragment * 4);
    }
    const positions = fixture.output('float32x2', 130);
    const components = fixture.output('uint32x4', 1);
    const sourceEdges = fixture.output('uint32', 130);
    const status = fixture.output('uint32x4', 2);
    const gate = fixture.output('uint32', 1);
    const nodes = createOffsetComponentAssemblyNodes(fixture.graph, {
      id: 'wide-offset',
      capacity,
      maximumIterations,
      fragments: fixture.input('float32x4', Array.from(fragments)),
      metadata: fixture.input('uint32', Array.from(metadata)),
      output: {
        positions: positions.view,
        components: components.view,
        sourceEdges: sourceEdges.view,
        status: status.view
      }
    });
    const traversal = nodes.find(node => node.id === 'wide-offset-traversal');
    const indirect = traversal?.resources?.find(resource => resource.usage === 'indirect');
    if (!indirect || !('buffer' in indirect) || !('format' in indirect.buffer)) {
      throw new Error('wide traversal must have a GPU-written indirect view');
    }
    fixture.graph.add(nodes);
    fixture.graph.add(
      createWGSLKernelNode(fixture.graph, {
        id: 'wide-offset-observe-gate',
        operation: 'offset traversal test',
        invocationCount: 1,
        bindings: [
          {name: 'argumentsView', view: indirect.buffer, type: 'u32', access: 'read'},
          {name: 'result', view: gate.view, type: 'u32', access: 'read_write'}
        ],
        body: 'result[resultOffset] = argumentsView[argumentsViewOffset];'
      })
    );
    compiled = fixture.graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await gate.read()).toEqual([expectedGate]);
    if (fragmentCount === 0) {
      expect(await status.read()).toEqual(Array(8).fill(0));
    } else if (maximumIterations === 128) {
      // The 128th commit reaches vertex 128 without closing the chain. Row 128 is still live.
      expect(await status.read()).toEqual([0, 0, 0, 129, 0, 0, 1, 0]);
    } else {
      expect(await status.read()).toEqual([1, 130, 1, 130, 0, 0, 0, 0]);
      expect(await components.read()).toEqual([0, 130, 0, 0]);
      expect(await positions.read()).toEqual(
        Array.from({length: 130}, (_, vertex) => [vertex, 1]).flat()
      );
      expect(await sourceEdges.read()).toEqual(
        Array.from({length: 130}, (_, vertex) => 1000 + Math.max(0, vertex - 1))
      );
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  1024, 1025
])('qualifies the noding successor limit at %i raw slots', async successorStride => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOffsetSuccessorFixture(successorStride);
  const props = {...OFFSET_TRAVERSAL_OPERATION_PROPS, lineCount: 1, intersectionCapacity: 1};
  const inputs = {
    originalPositions: {format: 'float32x2' as const, values: fixture.original.positions},
    originalOffsets: {format: 'uint32' as const, values: fixture.original.lineOffsets},
    rawPositions: {format: 'float32x2' as const, values: fixture.raw.positions},
    rawOffsets: {format: 'uint32' as const, values: fixture.raw.lineOffsets}
  };
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: ['status'],
    operations: [new GPUOffsetCurveComponentsOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: ['status'],
    operations: [new CPUOffsetCurveComponentsOperation(props)]
  });
  expect(Array.from(cpu['status'])).toEqual([1, 4, 1, 4, 0, 0, 0, 0]);
  if (successorStride === 1024) {
    expect(gpu['status']).toEqual(cpu['status']);
  } else {
    // Two shared endpoint touches may enter the GPU pair list, which reserves just one row.
    expect(gpu['status'][5]).toBe(1);
  }
});
