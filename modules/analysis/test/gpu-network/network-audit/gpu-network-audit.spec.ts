// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import {expect, it, vi} from 'vitest';
import {
  importGraphBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUNetworkAudit,
  GPU_NETWORK_AUDIT_NONE,
  type GPUNetworkAuditNetwork
} from '../../../src/gpu-network/network-audit/index';
import {GPUNetworkNoding} from '../../../src/gpu-network/network-noding/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  AUDIT_FIXTURE,
  AUDIT_LITERAL_CASES,
  auditNetworkOnCPU,
  makeAuditStatus,
  type AuditEdge
} from './network-audit-oracle';

type AuditFrame = {
  nodeCount: number;
  edges: readonly AuditEdge[];
  preserved?: readonly number[];
};

type HarnessOptions = {
  maximumIterations?: number;
  withoutEquivalence?: boolean;
  sharedStatusBuffer?: boolean;
  live?: {nodes: number; edges: number};
};

function makeHarness(
  device: Device,
  frame: AuditFrame,
  capacity: number,
  options: HarnessOptions = {}
) {
  const buffers: Buffer[] = [];
  try {
    return allocateHarness(device, frame, capacity, options, buffers);
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function allocateHarness(
  device: Device,
  frame: AuditFrame,
  capacity: number,
  options: HarnessOptions,
  buffers: Buffer[]
) {
  const graph = new GPUCommandGraph(device);
  const {nodeCount, edges, preserved = []} = frame;
  const source = (name: string, values: Uint32Array) => {
    const buffer = createInputBuffer(device, values.length ? values : new Uint32Array(1));
    buffers.push(buffer);
    return {view: importGraphBuffer(graph, name, buffer, 'uint32', values.length), buffer};
  };
  const scalar = (name: string, value: number) => source(name, Uint32Array.of(value));
  const destination = <Format extends 'uint32' | 'uint32x3'>(
    name: string,
    format: Format,
    rows: number
  ) => {
    const words = Math.max(1, rows * (format === 'uint32x3' ? 3 : 1));
    const buffer = createOutputBuffer(device, words);
    buffers.push(buffer);
    buffer.write(new Uint32Array(words).fill(0xdecafbad));
    return {view: importGraphBuffer(graph, name, buffer, format, rows), buffer};
  };

  const lengths = Float32Array.from(edges, edge => edge.length);
  const lengthsBuffer = createInputBuffer(device, lengths.length ? lengths : new Float32Array(1));
  buffers.push(lengthsBuffer);
  const edgesInput = {
    fromNodes: source(
      'from',
      Uint32Array.from(edges, edge => edge.nodes[0])
    ).view,
    toNodes: source(
      'to',
      Uint32Array.from(edges, edge => edge.nodes[1])
    ).view,
    lengths: importGraphBuffer(graph, 'lengths', lengthsBuffer, 'float32', edges.length)
  };
  const edgeDirections = source(
    'directions',
    Uint32Array.from(edges, edge => edge.directions ?? 3)
  );
  const edgeGroups = options.withoutEquivalence
    ? undefined
    : source(
        'groups',
        Uint32Array.from(edges, edge => edge.equivalence ?? GPU_NETWORK_AUDIT_NONE)
      );
  const preservedNodes = source(
    'preserved',
    Uint32Array.from({length: nodeCount}, (_, node) => Number(preserved.includes(node)))
  );

  let network: GPUNetworkAuditNetwork = {nodeCount, edges: edgesInput};
  const live = options.live;
  const liveWords = live && {
    nodes: scalar('live-nodes', live.nodes),
    requiredNodes: scalar('required-nodes', live.nodes),
    nodesComplete: scalar('nodes-complete', 1),
    edges: scalar('live-edges', live.edges),
    requiredEdges: scalar('required-edges', live.edges),
    piecesComplete: scalar('pieces-complete', 1),
    pieceOverflow: scalar('piece-overflow', 0),
    candidateOverflow: scalar('candidate-overflow', 0),
    vertices: scalar('vertices', 2 * live.edges),
    requiredVertices: scalar('required-vertices', 2 * live.edges),
    buildOverflow: scalar('build-overflow', 0),
    uncertainPairs: scalar('uncertain-pairs', 0),
    buildComplete: scalar('build-complete', 1)
  };
  if (liveWords) {
    // Only the existing CSR's node capacity is needed. The audit obtains directed connectivity
    // from physical piece rows because noding emitted an undirected CSR.
    const dummyWeights = createInputBuffer(device, new Float32Array(2 * edges.length));
    buffers.push(dummyWeights);
    network = {
      edges: edgesInput,
      topology: {
        offsets: source('offsets', new Uint32Array(nodeCount + 1)).view,
        neighbors: source('neighbors', new Uint32Array(2 * edges.length)).view,
        weights: importGraphBuffer(graph, 'weights', dummyWeights, 'float32', 2 * edges.length)
      },
      nodes: {
        status: {
          count: liveWords.nodes.view,
          requiredCount: liveWords.requiredNodes.view,
          complete: liveWords.nodesComplete.view
        }
      },
      pieces: {
        status: {
          count: liveWords.edges.view,
          requiredCount: liveWords.requiredEdges.view,
          complete: liveWords.piecesComplete.view,
          overflow: liveWords.pieceOverflow.view,
          candidateOverflow: liveWords.candidateOverflow.view,
          vertexCount: liveWords.vertices.view,
          requiredVertexCount: liveWords.requiredVertices.view
        }
      },
      status: {
        overflow: liveWords.buildOverflow.view,
        uncertainCount: liveWords.uncertainPairs.view,
        complete: liveWords.buildComplete.view
      }
    };
  }

  const ids = destination('ids', 'uint32', capacity);
  const issueFlags = destination('issues', 'uint32', capacity);
  const relatedRows = destination('related', 'uint32', capacity);
  const degrees = destination('degrees', 'uint32x3', capacity);
  const sharedStatusBuffer = options.sharedStatusBuffer
    ? destination('shared-status', 'uint32', 65)
    : undefined;
  const status = makeAuditStatus(name => {
    if (sharedStatusBuffer && (name === 'overflow' || name === 'complete')) {
      return {
        buffer: sharedStatusBuffer.buffer,
        view: graph.createDataView(sharedStatusBuffer.view.buffer, {
          format: 'uint32',
          length: 1,
          byteOffset: name === 'overflow' ? 0 : 256
        })
      };
    }
    return destination(`status-${name}`, 'uint32', 1);
  });
  graph.add(
    new GPUNetworkAudit({
      network,
      edgeDirections: edgeDirections.view,
      edgeGroups: edgeGroups?.view,
      preservedNodes: preservedNodes.view,
      maximumIterations: options.maximumIterations ?? 12,
      output: {
        ids: ids.view,
        issueFlags: issueFlags.view,
        relatedRows: relatedRows.view,
        degrees: degrees.view,
        status: {
          count: status.count.view,
          requiredCount: status.requiredCount.view,
          overflow: status.overflow.view,
          complete: status.complete.view,
          converged: status.converged.view,
          iterationCount: status.iterationCount.view,
          iterationLimitReached: status.iterationLimitReached.view,
          invalidCount: status.invalidCount.view,
          inputIncomplete: status.inputIncomplete.view,
          unresolvedCount: status.unresolvedCount.view
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    liveWords,
    async run() {
      submitGraph(device, compiled, undefined);
      const statusValues = Object.fromEntries(
        await Promise.all(
          Object.entries(status).map(async ([name, port]) => [
            name,
            (await readPackedBuffer(port.buffer, port.view.byteOffset, 'uint32', 1))[0]
          ])
        )
      );
      const count = statusValues.count;
      const [allIds, allFlags, allRelated, allDegrees] = await Promise.all([
        readUint32(ids.buffer),
        readUint32(issueFlags.buffer),
        readUint32(relatedRows.buffer),
        readUint32(degrees.buffer)
      ]);
      return {
        status: statusValues,
        rows: allIds.slice(0, count).map((id, index) => ({
          id,
          issueFlags: allFlags[index],
          relatedRow: allRelated[index],
          degrees: allDegrees.slice(index * 3, index * 3 + 3)
        })),
        tail: [
          ...allIds.slice(count),
          ...allFlags.slice(count),
          ...allRelated.slice(count),
          ...allDegrees.slice(count * 3)
        ]
      };
    },
    destroy() {
      try {
        compiled.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

it('matches the independently enumerated physical, directed and component issues', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {nodeCount, edges, preserved} = AUDIT_FIXTURE;
  const reference = auditNetworkOnCPU(nodeCount, edges, preserved);
  const audit = makeHarness(device, AUDIT_FIXTURE, 16);
  try {
    const actual = await audit.run();
    expect(actual.rows).toEqual(reference.rows);
    expect(actual.status).toMatchObject({
      count: 13,
      requiredCount: 13,
      overflow: 0,
      complete: 1,
      converged: 1,
      iterationLimitReached: 0,
      invalidCount: 0,
      inputIncomplete: 0,
      unresolvedCount: 0
    });
    expect(actual.status.iterationCount).toBeGreaterThan(0);
    expect(actual.status.iterationCount).toBeLessThanOrEqual(12);
    expect(actual.tail).toEqual(Array<number>(18).fill(0xdecafbad));
  } finally {
    audit.destroy();
  }
});

it('keeps reverse one-way links separate and chooses the lower root when components tie', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const edges: AuditEdge[] = [
    {nodes: [0, 1], length: 1, directions: 1, equivalence: 0xfffffffe},
    {nodes: [1, 0], length: 1, directions: 2, equivalence: 0xfffffffe},
    {nodes: [1, 0], length: 1, directions: 1, equivalence: 0xfffffffe},
    {nodes: [0, 1], length: 1, directions: 1},
    {nodes: [2, 3], length: 2, directions: 2}
  ];
  for (const withoutEquivalence of [false, true]) {
    const audit = makeHarness(device, {nodeCount: 5, edges}, 12, {withoutEquivalence});
    try {
      const actual = await audit.run();
      const reference = auditNetworkOnCPU(
        5,
        withoutEquivalence ? edges.map(edge => ({...edge, equivalence: undefined})) : edges
      );
      expect(actual.rows).toEqual(reference.rows);
      expect(actual.status).toMatchObject({
        complete: 0,
        unresolvedCount: withoutEquivalence ? 3 : 2,
        converged: 1,
        invalidCount: 0
      });
    } finally {
      audit.destroy();
    }
  }
});

for (const fixture of AUDIT_LITERAL_CASES) {
  it(`matches the literal issue rows for ${fixture.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const audit = makeHarness(device, fixture, 8, {
      withoutEquivalence: fixture.unresolvedCount > 0
    });
    try {
      const actual = await audit.run();
      expect(actual.rows).toEqual(fixture.rows);
      expect(actual.status).toMatchObject({
        count: fixture.rows.length,
        requiredCount: fixture.rows.length,
        overflow: 0,
        complete: Number(fixture.invalidCount === 0 && fixture.unresolvedCount === 0),
        converged: 1,
        iterationLimitReached: 0,
        invalidCount: fixture.invalidCount,
        inputIncomplete: 0,
        unresolvedCount: fixture.unresolvedCount
      });
    } finally {
      audit.destroy();
    }
  });
}

it('publishes overflow and completeness into disjoint slices of one imported buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame: AuditFrame = {nodeCount: 2, edges: [{nodes: [0, 1], length: 1}]};
  const expected = auditNetworkOnCPU(frame.nodeCount, frame.edges).rows;
  for (const capacity of [1, 2]) {
    const audit = makeHarness(device, frame, capacity, {sharedStatusBuffer: true});
    try {
      const actual = await audit.run();
      expect(actual.rows).toEqual(expected.slice(0, capacity));
      expect(actual.status).toMatchObject({
        count: capacity,
        requiredCount: 2,
        overflow: Number(capacity === 1),
        complete: Number(capacity === 2),
        converged: 1,
        iterationLimitReached: 0,
        invalidCount: 0,
        inputIncomplete: 0,
        unresolvedCount: 0
      });
    } finally {
      audit.destroy();
    }
  }
});

it('clears completeness on exhaustion of one actual weak-component round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame: AuditFrame = {nodeCount: 2, edges: [{nodes: [0, 1], length: 1}]};
  const audit = makeHarness(device, frame, 2, {maximumIterations: 1});
  try {
    const actual = await audit.run();
    expect(actual.rows).toEqual(auditNetworkOnCPU(2, frame.edges, [], false).rows);
    expect(actual.status).toEqual({
      count: 2,
      requiredCount: 2,
      overflow: 0,
      complete: 0,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1,
      invalidCount: 0,
      inputIncomplete: 0,
      unresolvedCount: 0
    });
  } finally {
    audit.destroy();
  }
});

it('reports invalid live rows, preserves partial local evidence, and clamps zero and short outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const edges: AuditEdge[] = [
    {nodes: [0, 1], length: 2 ** -149},
    {nodes: [0, 0], length: -0},
    {nodes: [6, 1], length: 1},
    {nodes: [0, 1], length: -(2 ** -149)},
    {nodes: [0, 1], length: NaN},
    {nodes: [3, 3], length: Infinity},
    {nodes: [0, 1], length: 1, directions: 4},
    {nodes: [1, 2], length: 1, directions: 1}
  ];
  const reference = auditNetworkOnCPU(5, edges, [], false);
  for (const capacity of [0, 5, 12]) {
    const audit = makeHarness(device, {nodeCount: 5, edges}, capacity, {maximumIterations: 0});
    try {
      const actual = await audit.run();
      expect(actual.rows).toEqual(reference.rows.slice(0, capacity));
      expect(actual.status).toEqual({
        count: Math.min(capacity, reference.rows.length),
        requiredCount: reference.rows.length,
        overflow: Number(capacity < reference.rows.length),
        complete: 0,
        converged: 0,
        iterationCount: 0,
        iterationLimitReached: 1,
        invalidCount: 5,
        inputIncomplete: 0,
        unresolvedCount: 0
      });
    } finally {
      audit.destroy();
    }
  }
});

it('replays noding cardinality and loss scalars, ignoring stale tail slots each time', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const edges: AuditEdge[] = [
    {nodes: [0, 1], length: 1, directions: 1},
    {nodes: [1, 2], length: 1, directions: 1},
    {nodes: [2, 3], length: 1, directions: 1},
    {nodes: [0, 2], length: 2},
    {nodes: [5, 1], length: -1}
  ];
  const audit = makeHarness(device, {nodeCount: 6, edges}, 16, {live: {nodes: 4, edges: 3}});
  try {
    const first = await audit.run();
    expect(first.rows).toEqual(auditNetworkOnCPU(4, edges.slice(0, 3)).rows);
    expect(first.status).toMatchObject({complete: 1, invalidCount: 0, inputIncomplete: 0});

    const live = audit.liveWords!;
    for (const certificate of [live.buildComplete, live.nodesComplete, live.piecesComplete]) {
      certificate.buffer.write(Uint32Array.of(0));
      expect((await audit.run()).status).toMatchObject({
        complete: 0,
        converged: 1,
        overflow: 0,
        invalidCount: 0,
        inputIncomplete: 1
      });
      certificate.buffer.write(Uint32Array.of(1));
      expect((await audit.run()).status).toMatchObject({complete: 1, inputIncomplete: 0});
    }

    live.nodes.buffer.write(Uint32Array.of(3));
    live.requiredNodes.buffer.write(Uint32Array.of(3));
    live.edges.buffer.write(Uint32Array.of(2));
    live.requiredEdges.buffer.write(Uint32Array.of(2));
    live.vertices.buffer.write(Uint32Array.of(4));
    live.requiredVertices.buffer.write(Uint32Array.of(4));
    for (const loss of [
      live.candidateOverflow,
      live.uncertainPairs,
      live.buildOverflow,
      live.pieceOverflow
    ]) {
      loss.buffer.write(Uint32Array.of(1));
      const next = await audit.run();
      expect(next.rows).toEqual(auditNetworkOnCPU(3, edges.slice(0, 2)).rows);
      expect(next.status).toMatchObject({complete: 0, invalidCount: 0, inputIncomplete: 1});
      loss.buffer.write(Uint32Array.of(0));
    }
    live.requiredVertices.buffer.write(Uint32Array.of(5));
    expect((await audit.run()).status).toMatchObject({complete: 0, inputIncomplete: 1});
    live.requiredVertices.buffer.write(Uint32Array.of(4));
    const recovered = await audit.run();
    expect(recovered.status).toMatchObject({complete: 1, invalidCount: 0, inputIncomplete: 0});
    expect(recovered.rows).toEqual(auditNetworkOnCPU(3, edges.slice(0, 2)).rows);
  } finally {
    audit.destroy();
  }
});

it('releases every caller-owned buffer if graph addition or compilation fails', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const createBuffer = device.createBuffer.bind(device);
  const frame: AuditFrame = {nodeCount: 2, edges: [{nodes: [0, 1], length: 1}]};
  for (const step of ['add', 'compile'] as const) {
    const failure = new Error(`injected ${step} failure`);
    const allocated: Buffer[] = [];
    const destroyed = new Set<Buffer>();
    const bufferSpies: {mockRestore(): void}[] = [];
    const allocationSpy = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
      const buffer = createBuffer(props);
      allocated.push(buffer);
      const destroy = buffer.destroy.bind(buffer);
      bufferSpies.push(
        vi.spyOn(buffer, 'destroy').mockImplementation(() => {
          destroyed.add(buffer);
          destroy();
        })
      );
      return buffer;
    });
    const fail = () => {
      throw failure;
    };
    const graphSpy =
      step === 'add'
        ? vi.spyOn(GPUCommandGraph.prototype, 'add').mockImplementationOnce(fail)
        : vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementationOnce(fail);
    try {
      expect(() => makeHarness(device, frame, 2)).toThrow(failure);
      expect(allocated.length).toBeGreaterThan(0);
      expect(destroyed).toEqual(new Set(allocated));
    } finally {
      graphSpy.mockRestore();
      allocationSpy.mockRestore();
      for (const buffer of allocated) if (!destroyed.has(buffer)) buffer.destroy();
      for (const spy of bufferSpies) spy.mockRestore();
    }
  }
});

it('replays actual noding with a two-row overflow view and preserves the spare word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const port = <Format extends 'uint32' | 'float32' | 'float32x2' | 'uint32x3'>(
    name: string,
    format: Format,
    rows: number
  ) => {
    const buffer = createOutputBuffer(
      device,
      (rows * getGPUVectorFormatInfo(format).byteLength) / 4
    );
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, rows)};
  };
  const words = (name: string, rows: number) => port(name, 'uint32', rows).view;
  const pieceCapacity = 4;
  const nodeCapacity = 2;
  const spareWord = 0xdecafbad;
  try {
    const positions = port('input-positions', 'float32x2', 4);
    positions.buffer.write(Float32Array.of(0, 0, 4, 0, 0, 3, 4, 3));
    const lineOffsets = port('input-offsets', 'uint32', 3);
    const tolerance = port('tolerance', 'float32', 1);
    tolerance.buffer.write(Float32Array.of(0));
    const overflow = port('noding-overflow', 'uint32', 2);
    overflow.buffer.write(Uint32Array.of(7, spareWord));
    const network = {
      pieces: {
        geometry: {
          kind: 'lines' as const,
          positions: port('piece-positions', 'float32x2', 8).view,
          lineOffsets: words('piece-offsets', pieceCapacity + 1)
        },
        sourceFeatureRows: words('piece-features', pieceCapacity),
        status: {count: words('piece-count', 1), overflow: words('piece-overflow', 1)}
      },
      nodes: {
        positions: port('node-positions', 'float32x2', nodeCapacity).view,
        status: {count: words('node-count', 1)}
      },
      edges: {
        fromNodes: words('edge-starts', pieceCapacity),
        toNodes: words('edge-ends', pieceCapacity),
        lengths: port('edge-lengths', 'float32', pieceCapacity).view
      },
      topology: {
        offsets: words('csr-offsets', nodeCapacity + 1),
        neighbors: words('csr-neighbors', 2 * pieceCapacity),
        weights: port('csr-weights', 'float32', 2 * pieceCapacity).view
      },
      status: {overflow: overflow.view, uncertainCount: words('noding-uncertainty', 1)}
    };
    graph.add(
      new GPUNetworkNoding({
        lines: {kind: 'lines', positions: positions.view, lineOffsets: lineOffsets.view},
        intersectionCapacity: 8,
        tolerance: tolerance.view,
        output: network
      })
    );
    const capacity = nodeCapacity + pieceCapacity;
    const status = makeAuditStatus(name => port(`audit-${name}`, 'uint32', 1));
    const issueFlags = port('issue-flags', 'uint32', capacity);
    graph.add(
      new GPUNetworkAudit({
        network,
        maximumIterations: 4,
        output: {
          ids: words('issue-ids', capacity),
          issueFlags: issueFlags.view,
          relatedRows: words('issue-related', capacity),
          degrees: port('issue-degrees', 'uint32x3', capacity).view,
          status: {
            count: status.count.view,
            requiredCount: status.requiredCount.view,
            overflow: status.overflow.view,
            complete: status.complete.view,
            converged: status.converged.view,
            iterationCount: status.iterationCount.view,
            iterationLimitReached: status.iterationLimitReached.view,
            invalidCount: status.invalidCount.view,
            inputIncomplete: status.inputIncomplete.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const overflowExpected of [0, 1, 0]) {
        // With both disjoint roads live, four endpoints exceed the two-node capacity.
        lineOffsets.buffer.write(Uint32Array.of(0, 2, overflowExpected ? 4 : 2));
        submitGraph(device, compiled, undefined);
        expect(await readUint32(overflow.buffer)).toEqual([overflowExpected, spareWord]);
        expect(await readUint32(status.inputIncomplete.buffer)).toEqual([overflowExpected]);
        expect(await readUint32(status.complete.buffer)).toEqual([1 - overflowExpected]);
        if (overflowExpected === 0) {
          expect(await readUint32(status.count.buffer)).toEqual([2]);
          expect(await readUint32(issueFlags.buffer, 2)).toEqual([16, 16]);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

it('publishes complete fixed-point results for an empty graph and for isolated nodes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const nodeCount of [0, 3]) {
    const audit = makeHarness(device, {nodeCount, edges: []}, 3);
    try {
      const actual = await audit.run();
      expect(actual.rows).toEqual(auditNetworkOnCPU(nodeCount, []).rows);
      expect(actual.status).toEqual({
        count: nodeCount,
        requiredCount: nodeCount,
        overflow: 0,
        complete: 1,
        converged: 1,
        iterationCount: 0,
        iterationLimitReached: 0,
        invalidCount: 0,
        inputIncomplete: 0,
        unresolvedCount: 0
      });
    } finally {
      audit.destroy();
    }
  }
});
