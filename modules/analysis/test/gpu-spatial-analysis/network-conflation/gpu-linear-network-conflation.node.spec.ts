// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPULinearNetworkConflation,
  getGPULinearNetworkConflationParameterValues,
  type GPULinearNetworkConflationPairOutput,
  type GPULinearNetworkConflationParameters,
  type GPULinearNetworkConflationProps
} from '../../../src/gpu-spatial-analysis/network-conflation/index';
import {
  createNullWebGPUDevice,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {SOURCE_ROADS, TARGET_ROADS} from './network-conflation-fixtures';
import {conflateOnCPU, NO_MATCH, packNetwork, type Network} from './network-conflation-oracle';

type Format = 'float32' | 'float32x2' | 'uint32';
const ID = 'conflation-validation';

function conflate(source: Network, target: Network, options: GPULinearNetworkConflationParameters) {
  return conflateOnCPU(
    packNetwork(source),
    packNetwork(target),
    getGPULinearNetworkConflationParameterValues(options)
  );
}

function setup() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'conflation-node'});
  let viewCount = 0;
  const view = <ViewFormat extends Format>(format: ViewFormat, length: number) =>
    createTransientView(graph, `view-${viewCount++}`, format, length);
  const size = 3;
  const pairs: GPULinearNetworkConflationPairOutput = {
    targetSegmentRows: view('uint32', 4),
    sourceSegmentRows: view('uint32', 4),
    overlapLength: view('float32', 4),
    directionAgreement: view('float32', 4),
    maximumDeviation: view('float32', 4),
    status: {
      count: view('uint32', 1),
      requiredCount: view('uint32', 1),
      overflow: view('uint32', 1)
    }
  };
  const props: GPULinearNetworkConflationProps = {
    id: ID,
    source: {positions: view('float32x2', 10), lineOffsets: view('uint32', size + 1)},
    target: {positions: view('float32x2', 8), lineOffsets: view('uint32', size + 1)},
    parameters: view('float32', 3),
    candidateCapacity: 16,
    sourceAttribute: view('uint32', size),
    output: {
      matchedSourceRows: view('uint32', size),
      matchedLength: view('float32', size),
      coveredFraction: view('float32', size),
      matchedSourceInterval: view('float32x2', size),
      maximumDeviation: view('float32', size),
      validity: view('uint32', size),
      attribute: view('uint32', size),
      segmentPairs: pairs,
      status: {
        candidateOverflow: view('uint32', 1),
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        requiredCandidateCount: view('uint32', 1)
      }
    }
  };
  return {graph, props, view, pairs};
}

it('refuses malformed or incompatible layouts at construction with named limits', () => {
  const {props, view, pairs} = setup();
  const {source, target, output} = props;
  const cases: [Partial<GPULinearNetworkConflationProps>, RegExp][] = [
    [{candidateCapacity: 0}, /candidateCapacity.*\[1, 1048576\]/],
    [{candidateCapacity: 1048577}, /candidateCapacity.*\[1, 1048576\]/],
    [{candidateCapacity: 1.5}, /candidateCapacity.*integer/],
    [
      {source: {...source, positions: view('float32x2', 1048577)}},
      /source.positions.length.*1048576/
    ],
    [
      {target: {...target, lineOffsets: view('uint32', 0)}},
      /target.lineOffsets.length.*\[1, 65536\]/
    ],
    [{target: {...target, lineOffsets: view('uint32', 65537)}}, /target.lineOffsets.length.*65536/],
    [
      {
        source: {...source, positions: view('float32', 10) as unknown as GraphDataView<'float32x2'>}
      },
      /source.positions.*packed.*float32x2/
    ],
    [{parameters: view('float32', 2)}, /parameters.*3 rows/],
    [{output: {...output, validity: view('uint32', 2)}}, /output.validity.*3 rows/],
    [
      {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
      /output.status.complete.*1 rows/
    ],
    [{sourceAttribute: undefined}, /sourceAttribute and output.attribute.*both/],
    [{sourceAttribute: view('float32', 2)}, /sourceAttribute.*3 rows/],
    [{sourceAttribute: view('float32', 3)}, /output.attribute.*packed.*float32/],
    [
      {output: {...output, segmentPairs: {...pairs, sourceSegmentRows: view('uint32', 1)}}},
      /segmentPairs.sourceSegmentRows.*4 rows/
    ],
    [
      {output: {...output, segmentPairs: {...pairs, targetSegmentRows: view('uint32', 17)}}},
      /segmentPairs.targetSegmentRows.length.*\[1, 16\]/
    ],
    [
      {
        output: {...output, status: Object.assign({}, output.status, {overflow: view('uint32', 1)})}
      },
      /output.status.overflow.*no writer/
    ],
    [
      {
        output: {
          ...output,
          segmentPairs: {
            ...pairs,
            status: Object.assign({}, pairs.status, {complete: view('uint32', 1)})
          }
        }
      },
      /output.segmentPairs.status.complete.*no writer/
    ],
    [{output: {...output, matchedLength: props.parameters}}, /output.matchedLength.*parameters/],
    [
      {output: {...output, maximumDeviation: output.matchedLength}},
      /output.(matchedLength|maximumDeviation).*overlap/
    ],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /spatialContext.*does not support longitude-latitude/
    ]
  ];
  for (const [override, message] of cases) {
    const construct = () => new GPULinearNetworkConflation({...props, ...override});
    expect(construct).toThrow(ID);
    expect(construct).toThrow(message);
  }
});

it('refuses read-only and writable views of one storage buffer in the same dispatch', () => {
  const {graph, props, pairs, view} = setup();
  const buffer = view('uint32', 128).buffer;
  const first = graph.createDataView(buffer, {format: 'uint32', byteOffset: 0, length: 1});
  const second = graph.createDataView(buffer, {format: 'uint32', byteOffset: 256, length: 1});
  const pairRows = graph.createDataView(buffer, {format: 'uint32', byteOffset: 256, length: 4});
  const {output} = props;
  const cases: [Partial<typeof output>, RegExp][] = [
    [
      {status: {...output.status, invalidCount: first, complete: second}},
      /output.status.complete must not share a buffer with read-only output.status.invalidCount/
    ],
    [
      {status: {...output.status, requiredCandidateCount: first, candidateOverflow: second}},
      /output.status.candidateOverflow must not share a buffer with read-only output.status.requiredCandidateCount/
    ],
    [
      {segmentPairs: {...pairs, status: {...pairs.status, requiredCount: first, count: second}}},
      /output.segmentPairs.status.count must not share a buffer with read-only output.segmentPairs.status.requiredCount/
    ],
    [
      {
        segmentPairs: {
          ...pairs,
          targetSegmentRows: pairRows,
          status: {...pairs.status, count: first}
        }
      },
      /output.segmentPairs.targetSegmentRows must not share a buffer with read-only output.segmentPairs.status.count/
    ],
    [
      {
        status: {...output.status, complete: second},
        segmentPairs: {...pairs, status: {...pairs.status, overflow: first}}
      },
      /output.status.complete must not share a buffer with read-only output.segmentPairs.status.overflow/
    ]
  ];
  for (const [override, message] of cases) {
    expect(
      () => new GPULinearNetworkConflation({...props, output: {...output, ...override}})
    ).toThrow(message);
  }
});

it('packs the direction threshold and rejects invalid parameter values', () => {
  expect(getGPULinearNetworkConflationParameterValues({bufferDistance: 0})).toEqual(
    new Float32Array([0, 1, 0])
  );
  expect(
    getGPULinearNetworkConflationParameterValues({
      bufferDistance: 2,
      maximumDirectionAngle: Math.atan(0.5),
      ignoreDirection: true
    })
  ).toEqual(new Float32Array([2, 0.5, 1]));
  for (const bufferDistance of [-1, -Number.MIN_VALUE, Infinity, NaN, 2 ** 51]) {
    expect(() => getGPULinearNetworkConflationParameterValues({bufferDistance})).toThrow(
      /linear-network-conflation.*bufferDistance.*nonnegative|linear-network-conflation.*bufferDistance.*\[0,/
    );
  }
  for (const maximumDirectionAngle of [0, -1, Math.PI / 2, Infinity, NaN, Number.MIN_VALUE]) {
    expect(() =>
      getGPULinearNetworkConflationParameterValues({bufferDistance: 1, maximumDirectionAngle})
    ).toThrow(/linear-network-conflation.*maximumDirectionAngle.*\(0, pi\/2\)/);
  }
  expect(() =>
    getGPULinearNetworkConflationParameterValues({
      bufferDistance: 1,
      ignoreDirection: 'true' as unknown as boolean
    })
  ).toThrow(/linear-network-conflation.*ignoreDirection.*boolean/);
});

it('captures validated layouts and builds the indexed and parallel assignment stages within its budget', () => {
  const {graph, props, view} = setup();
  const contributor = new GPULinearNetworkConflation(props);
  const originalValidity = props.output.validity;
  props.output.validity = view('uint32', 1);
  props.output.status.complete = view('uint32', 2);
  props.source.positions = view('float32x2', 2);
  props.candidateCapacity = 1;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.startsWith(`${ID}-source-index-bvh`))).toBe(true);
  expect(nodes.filter(node => node.id.startsWith(`${ID}-prefix-end-`))).toHaveLength(4);
  expect(nodes.filter(node => node.id.startsWith(`${ID}-prefix-coverage-`))).toHaveLength(4);
  const featurePublication = nodes.find(node => node.id === `${ID}-publish-features`);
  expect(
    featurePublication?.resources?.some(use => 'buffer' in use && use.buffer === originalValidity)
  ).toBe(true);
  const pipelines = recordComputePipelines(nodes);
  for (const variant of ['score-pairs', 'new-coverage', 'nearest-deviation']) {
    const pipeline = pipelines.find(recorded => recorded.id === `${ID}-${variant}`);
    expect(pipeline).toBeDefined();
    expect(new WgslReflect(pipeline!.source).entry.compute.map(entry => entry.name)).toContain(
      'main'
    );
  }
  const score = pipelines.find(pipeline => pipeline.id === `${ID}-score-pairs`)?.source;
  expect(score).toContain('clipNonnegative');
  expect(score).toContain('orientSign(sourceStart, sourceEnd, targetStart)');
  expect(score).toContain('parameters[parametersOffset + 1u]');
  expect(pipelines.find(pipeline => pipeline.id === `${ID}-new-coverage`)?.source).toContain(
    'stationSpan(lower, upper)'
  );
  expect(pipelines.find(pipeline => pipeline.id === `${ID}-nearest-deviation`)?.source).toContain(
    'crossingDeviation'
  );
  expect(pipelines.find(pipeline => pipeline.id === `${ID}-break-ties`)?.source).toContain(
    'atomicMin'
  );
});

it('declares the maximum vertex and candidate shapes within the node estimate', () => {
  const {graph, props, view} = setup();
  const contributor = new GPULinearNetworkConflation({
    ...props,
    candidateCapacity: 2 ** 20,
    source: {
      positions: view('float32x2', 2 ** 20),
      lineOffsets: view('uint32', 65536)
    },
    sourceAttribute: undefined,
    target: {...props.target, positions: view('float32x2', 2 ** 20)},
    output: {...props.output, attribute: undefined}
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.filter(node => node.id.startsWith(`${ID}-prefix-end-`))).toHaveLength(20);
  expect(nodes.filter(node => node.id.startsWith(`${ID}-prefix-coverage-`))).toHaveLength(20);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
});

it('refuses a view from another graph before declaring any indexed work', () => {
  const {graph, props} = setup();
  const other = setup();
  const contributor = new GPULinearNetworkConflation({
    ...props,
    parameters: other.props.parameters
  });
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /conflation-validation.*views must belong to the target graph/
  );
});

it('matches parallel and differently split roads, keeps direction, and excludes crossings', () => {
  const {features, pairs, requiredCandidateCount} = conflate(SOURCE_ROADS, TARGET_ROADS, {
    bufferDistance: 1
  });
  expect(features.map(feature => feature.sourceRow)).toEqual([
    0,
    NO_MATCH,
    NO_MATCH,
    4,
    6,
    7,
    0,
    NO_MATCH,
    NO_MATCH
  ]);
  expect(features[0]).toEqual({
    sourceRow: 0,
    matchedLength: 6,
    coveredFraction: 1,
    matchedSourceInterval: [0.2, 0.8],
    maximumDeviation: 1,
    validity: 1
  });
  expect(features[3]).toEqual({
    sourceRow: 4,
    matchedLength: 7,
    coveredFraction: 0.7,
    matchedSourceInterval: [0, 1],
    maximumDeviation: 0.5,
    validity: 1
  });
  expect(features[4].matchedLength).toBe(11);
  expect(features[4].coveredFraction).toBeCloseTo(11 / 12, 12);
  expect(features[5].matchedLength).toBeCloseTo(Math.sqrt(68) / 2, 12);
  expect(features[5].matchedSourceInterval).toEqual([0.1, 0.5]);
  expect(features[5].maximumDeviation).toBe(1);
  expect(features[2].maximumDeviation).toBeNaN();
  expect(requiredCandidateCount).toBeGreaterThan(pairs.length);
});

it('folds opposite orientation when requested and preserves the signed diagnostic', () => {
  const result = conflate(SOURCE_ROADS, TARGET_ROADS, {
    bufferDistance: 1,
    ignoreDirection: true
  });
  expect(result.features[1]).toEqual({
    sourceRow: 2,
    matchedLength: 8,
    coveredFraction: 1,
    matchedSourceInterval: [0.1, 0.9],
    maximumDeviation: 0.5,
    validity: 1
  });
  expect(result.features[2].sourceRow).toBe(NO_MATCH);
  expect(
    result.pairs.some(pair => pair.overlapLength === 8 && pair.directionAgreement === -1)
  ).toBe(true);
  expect(
    conflate(SOURCE_ROADS, TARGET_ROADS, {
      bufferDistance: 1,
      maximumDirectionAngle: 0.2
    }).features[5].sourceRow
  ).toBe(NO_MATCH);
});

it('uses a strict float64 direction angle even when cosine rounds to one', () => {
  const source = [
    [
      [0, 0],
      [1, 0]
    ]
  ] as const;
  const target = [2 ** -29, 2 ** -28, 2 ** -27].map(
    rise =>
      [
        [0, 0],
        [1, rise]
      ] as const
  );
  const result = conflate(source, target, {
    bufferDistance: 1,
    maximumDirectionAngle: Math.atan(2 ** -28)
  });
  expect(result.features.map(feature => feature.sourceRow)).toEqual([0, NO_MATCH, NO_MATCH]);
});

it('separates projected pair length from target coverage and uses the nearest accepted leg', () => {
  const projected = conflate(
    [
      [
        [0, 0],
        [10, 0]
      ]
    ],
    [
      [
        [0, 0],
        [4, 3]
      ]
    ],
    {bufferDistance: 4}
  );
  expect(projected.pairs[0].overlapLength).toBe(4);
  expect(projected.features[0]).toMatchObject({matchedLength: 5, coveredFraction: 1});

  const hairpin = [
    [
      [0, 0],
      [10, 0],
      [10, 1],
      [0, 1]
    ]
  ] as const;
  const self = conflate(hairpin, hairpin, {bufferDistance: 1, ignoreDirection: true});
  expect(self.pairs.some(pair => pair.maximumDeviation === 1)).toBe(true);
  expect(self.features[0].maximumDeviation).toBe(0);

  const crossing = conflate(
    [
      [
        [0, 0],
        [10, 2],
        [10, 0],
        [0, 2]
      ]
    ],
    [
      [
        [0, 0],
        [10, 0]
      ]
    ],
    {bufferDistance: 3, ignoreDirection: true}
  );
  expect(crossing.features[0].maximumDeviation).toBeCloseTo(10 / Math.sqrt(104), 12);
});

it('retains one unit of overlap near the far endpoint and rejects determinant minus two', () => {
  const narrow = conflate(
    [
      [
        [-1, 0],
        [0, 0]
      ]
    ],
    [
      [
        [-(2 ** 26), 0],
        [0, 0]
      ]
    ],
    {bufferDistance: 0}
  );
  expect(narrow.features[0]).toMatchObject({
    sourceRow: 0,
    matchedLength: 1,
    matchedSourceInterval: [0, 1]
  });
  const offset = conflate(
    [
      [
        [0, 0],
        [16384, 16382]
      ]
    ],
    [
      [
        [8191, 8190],
        [16383, 16381]
      ]
    ],
    {bufferDistance: 0}
  );
  expect(offset.requiredCandidateCount).toBe(1);
  expect(offset.features[0].sourceRow).toBe(NO_MATCH);
});

it('uses flat endpoints for conflation coverage with a positive buffer', () => {
  const result = conflate(
    [
      [
        [0, 0],
        [10, 0]
      ]
    ],
    [
      [
        [9, 0],
        [11, 0]
      ]
    ],
    {bufferDistance: 1}
  );
  expect(result.features[0]).toMatchObject({matchedLength: 1, coveredFraction: 0.5});
});

function executeKernel(
  suffix: string,
  inputs: Record<string, Float32Array | Uint32Array>,
  candidateCapacity = 16
) {
  const {graph, props} = setup();
  const memory = createCPUGraphMemory();
  recordWGSLKernelNodes(graph);
  const id = `${ID}-${suffix}`;
  const node = new GPULinearNetworkConflation({
    ...props,
    candidateCapacity,
    output: {...props.output, segmentPairs: undefined}
  })
    .getCommandNodes(graph)
    .find(candidate => candidate.id === id)!;
  const {bindings} = getWGSLKernelNodeRecord(graph, id)!;
  const bindingView = (name: string) => bindings.find(binding => binding.name === name)!.view;
  for (const [name, values] of Object.entries(inputs)) memory.write(bindingView(name), values);
  executeCommandNodesOnCPU([node], memory);
  return {
    readUint32: (name: string) => Array.from(memory.readUint32(bindingView(name))),
    readFloat32: (name: string) => Array.from(memory.readFloat32(bindingView(name)))
  };
}

it('flags only the starts of unsupported short segments within a feature', () => {
  const small = 2 ** -80;
  const minimum = 2 ** -63;
  const {positions, lineOffsets} = packNetwork([
    [
      [0, 0],
      [small, 0],
      [small, -0]
    ],
    [[0, 0]],
    [
      [small, 0],
      [2 * minimum, 0],
      [2 * minimum, 0],
      [2 * minimum, 0],
      [2 * minimum, 0],
      [minimum, 0]
    ]
  ]);
  const {readUint32} = executeKernel('source-validate-geometry', {positions, lineOffsets});
  expect(readUint32('flags')).toEqual([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
});

it.each([
  [1, 5, 5],
  [0, 5, 5],
  [1, 1, 1]
])('measures an interval boundary with near distance %s and far distance %s', (near, far, expected) => {
  const capacity = 16;
  const sortedKeys = new Uint32Array(capacity).fill(NO_MATCH);
  sortedKeys.set([0, 0, 0]);
  const orderedSegments = new Uint32Array(2 * capacity).fill(NO_MATCH);
  orderedSegments.fill(0, 0, 6);
  const orderedFloat = (value: number) =>
    new Uint32Array(new Float32Array([value]).buffer)[0] + 0x80000000;
  const upperEnds = new Uint32Array(2 * capacity);
  upperEnds.set([
    orderedFloat(0),
    orderedFloat(0.3),
    orderedFloat(0),
    orderedFloat(1),
    orderedFloat(0),
    orderedFloat(1)
  ]);
  const scores = new Float32Array(
    [
      [0, 0, 0.3, 0, 0, 0, near, near, 1, 10, 3],
      [0, 0, 1, 0, 0, 0, far, far, 1, 10, 10],
      [0.7, 0, 1, 0, 0, 0, near, near, -1, 10, 3]
    ].flat()
  );
  const {readUint32, readFloat32} = executeKernel('nearest-deviation', {
    sortedKeys,
    sortedIndices: new Uint32Array([0, 1, 2]),
    orderedSegments,
    upperEnds,
    scores,
    winningRow: new Uint32Array([0])
  });
  expect(readFloat32('maximumDeviations')[0]).toBe(expected);
  expect(readUint32('featureUnresolved')[0]).toBe(0);
});

it.each([
  {
    source: [1, 4],
    targets: [
      [-2, 5],
      [-3, 5],
      [-4, 5]
    ]
  },
  // The dot and cross are separated by one even when their high words are identical.
  {
    source: [8191, 8192],
    targets: [
      [-1, 16384],
      [-1, 16383],
      [-1, 16382]
    ]
  }
] as const)('rejects the strict packed tangent boundary for $source', ({source, targets}) => {
  const segmentTable = (ends: Network[number]) => {
    const words = new Float32Array(
      ends.flatMap(([horizontal, vertical]) => {
        const length = Math.hypot(horizontal, vertical);
        return [0, 0, horizontal, vertical, 0, length, 0, length];
      })
    );
    return new Uint32Array(words.buffer);
  };
  const candidatePairs = new Uint32Array(32).fill(NO_MATCH);
  candidatePairs.set([0, 0, 1, 0, 2, 0]);
  const {readUint32} = executeKernel('score-pairs', {
    parameters: getGPULinearNetworkConflationParameterValues({bufferDistance: 5}),
    targetSegments: segmentTable(targets),
    sourceSegments: segmentTable([source]),
    candidatePairs
  });
  expect(readUint32('pairKeys').slice(0, 3)).toEqual([0, NO_MATCH, NO_MATCH]);
});

it('evaluates the packed positions and buffer distance in the float64 oracle', () => {
  const source: Network = [
    [
      [0, 1],
      [1, 1]
    ],
    [
      [10, 2],
      [11, 2]
    ]
  ];
  const target: Network = [
    [
      [0, 1 + 2 ** -26],
      [1, 1 + 2 ** -26]
    ],
    [
      [10, 1],
      [11, 1]
    ]
  ];
  expect(
    conflate(source, target, {bufferDistance: 0}).features.map(feature => feature.sourceRow)
  ).toEqual([0, NO_MATCH]);
  expect(
    conflate(source, target, {bufferDistance: 1 - 2 ** -26}).features.map(
      feature => feature.sourceRow
    )
  ).toEqual([0, 1]);
});

it('counts and writes the same in-buffer road at candidate capacity one', () => {
  const height = 500000;
  const outsideHeight = height + 0.03125;
  const leftMinima = new Float32Array(16).fill(1);
  const leftMaxima = new Float32Array(16);
  leftMinima.set([0, height]);
  leftMaxima.set([10, height]);
  const nodeMinima = new Float32Array(62).fill(1);
  const nodeMaxima = new Float32Array(62);
  // Two leaves of a 16-leaf tree and their shared ancestors. All other nodes are empty.
  for (const node of [0, 1, 3, 7]) {
    nodeMinima.set([0, height], 2 * node);
    nodeMaxima.set([10, outsideHeight], 2 * node);
  }
  nodeMinima.set([0, outsideHeight, 0, height], 30);
  nodeMaxima.set([10, outsideHeight, 10, height], 30);
  const leafIds = new Uint32Array(16).fill(NO_MATCH);
  leafIds.set([0, 2]);
  const inputs = {
    leftMinima,
    leftMaxima,
    nodeMinima,
    nodeMaxima,
    leafIds,
    marginRow: new Float32Array([0.02])
  };
  const count = executeKernel('probe-count-candidates', inputs, 1);
  expect(count.readUint32('leftCounts')).toEqual([1, 0, 0, 0, 0, 0, 0, 0]);
  const write = executeKernel(
    'probe-write-candidates',
    {...inputs, leftOffsets: new Uint32Array([0, 1, 1, 1, 1, 1, 1, 1])},
    1
  );
  expect(write.readUint32('candidatePairs')).toEqual([0, 2]);
});
