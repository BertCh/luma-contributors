// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {describe, expect, it, vi} from 'vitest';
import {
  createGPUComputationRecord,
  getGPUComputationRunId,
  getGPUComputationAdapter,
  parseGPUComputationNodeRef,
  formatGPUComputationNodeRef,
  createGPUComputationMetrics,
  createGPUComputationCaptures,
  validateGPUComputationRecord,
  validateGPUComputationSidecars
} from '../../src/computation-record/index';
import {
  computationRecordFixture as record,
  computationMetricsFixture as metrics,
  computationCapturesFixture as captures
} from './computation-record-fixture';

function replacePath<Value>(original: Value, path: string, value: unknown): Value {
  const copy = structuredClone(original);
  const segments = path.replace(/\[(\d+)\]/g, '.$1').split('.');
  let parent = copy as Record<string, unknown>;
  for (const segment of segments.slice(0, -1)) parent = parent[segment] as Record<string, unknown>;
  parent[segments[segments.length - 1]] = value;
  return copy;
}

describe('computation record validation', () => {
  it('accepts the complete fixture and its sidecars', () => {
    expect(validateGPUComputationRecord(record)).toEqual({valid: true, issues: []});
    expect(validateGPUComputationSidecars(record, {metrics: [metrics], captures})).toEqual({
      valid: true,
      issues: []
    });
  });
  it.each([
    ['schema', 'other'],
    ['id', undefined],
    ['runId', 4],
    ['executionId', ''],
    ['executionId', 4],
    ['implementationRevision', ''],
    ['graphs[1].resources[0].ownership', 'made-up'],
    ['graphs[1].resources[0].bytesKind', 'made-up'],
    ['createdAt', ''],
    ['adapter.backend', undefined],
    ['domains', {}],
    ['domains[0]', 1],
    ['graphs', null],
    ['graphs[1].id', 'intent'],
    ['graphs[1].id', 'bad:id'],
    ['graphs[1].domain', undefined],
    ['graphs[1].form', 'invalid'],
    ['graphs[1].nodes[1].id', 'init'],
    ['graphs[1].nodes[0].label', undefined],
    ['graphs[1].nodes[0].namespace', null],
    ['graphs[1].nodes[0].kind', undefined],
    ['graphs[1].nodes[0].reads', null],
    ['graphs[1].nodes[0].writes', {}],
    ['graphs[1].nodes[0].attrs', []],
    ['graphs[1].edges[0].from', 'missing'],
    ['graphs[1].edges[0].to', 'missing'],
    ['graphs[1].edges[0].kind', 'invalid'],
    ['graphs[1].nodes[0].derivedFrom[0]', 'invalid'],
    ['graphs[1].nodes[0].derivedFrom[0]', ':empty'],
    ['graphs[1].nodes[0].derivedFrom[0]', 'intent:'],
    ['graphs[1].nodes[0].derivedFrom[0]', 'absent:node'],
    ['graphs[1].nodes[0].derivedFrom[0]', 'intent:absent'],
    ['graphs[1].nodes[0].derivedFrom[0]', 'compiled:step:0'],
    ['graphs[1].nodes[0].source', 'missing'],
    ['graphs[1].nodes[1].formula', 'missing'],
    ['graphs[1].nodes[1].reads[0]', 'missing'],
    ['graphs[1].nodes[0].writes[0]', 'missing'],
    ['graphs[1].nodes[1].bindings[0].resource', 'missing'],
    ['graphs[1].resources[0].firstNode', 'missing'],
    ['graphs[1].resources[0].lastNode', 'missing'],
    ['graphs[1].resources[1].id', 'first'],
    ['graphs[1].nodes[1].loop.iteration', -1],
    ['graphs[1].nodes[1].loop.iteration', 0.5],
    ['graphs[1].nodes[1].loop.iteration', 2],
    ['graphs[1].nodes[1].loop.maximumIterations', -1],
    ['axes.axes[1].id', 'lane'],
    ['axes.keySpaces[1].id', 'invocation'],
    ['axes.relations[1].id', 'identity'],
    ['axes.axes[0].parent', 'missing'],
    ['axes.axes[0].keySpace', 'missing'],
    ['axes.relations[0].from', 'missing'],
    ['axes.relations[0].to', 'missing'],
    ['axes.relations[0].ref.function', undefined],
    ['graphs[1].nodes[1].datum.keySpace', 'missing'],
    ['graphs[1].nodes[1].datum.relation', 'missing'],
    ['decisions[0].chosen', 'missing'],
    ['workflow.invocations[0].graph', 'missing'],
    ['refs.sources[0].moduleId', undefined],
    ['refs.formulas[0].ascii', undefined],
    ['choices[0].stage', undefined]
  ])('reports the invalid field %s (%j)', (path, value) => {
    const report = validateGPUComputationRecord(replacePath(record, path, value));
    expect(report.valid).toBe(false);
    expect(report.issues).toContainEqual(expect.objectContaining({level: 'error', path}));
  });
  it.each([
    null,
    undefined,
    1,
    'text',
    [],
    {},
    {graphs: [null]}
  ])('never throws for malformed JSON %j', value => {
    expect(() => validateGPUComputationRecord(value)).not.toThrow();
    expect(validateGPUComputationRecord(value).valid).toBe(false);
  });
  it('rejects references to later forms', () => {
    const changed = replacePath(record, 'graphs[0].nodes[0].derivedFrom', ['compiled:init']);
    expect(validateGPUComputationRecord(changed).issues).toContainEqual(
      expect.objectContaining({path: 'graphs[0].nodes[0].derivedFrom[0]'})
    );
  });
  it('checks required strings in optional node metadata', () => {
    for (const [field, metadata, required] of [
      ['condition', {source: 'gpu', mode: 'indirect'}, 'id'],
      ['publication', {id: 'result'}, 'completeness']
    ] as const) {
      const changed = replacePath(record, `graphs[1].nodes[0].${field}`, metadata);
      expect(validateGPUComputationRecord(changed).issues).toContainEqual(
        expect.objectContaining({path: `graphs[1].nodes[0].${field}.${required}`})
      );
    }
  });
  it('checks inclusive alias lifetimes and their order', () => {
    const overlap = replacePath(record, 'graphs[1].resources[1].firstNode', 'step:0');
    expect(validateGPUComputationRecord(overlap).issues).toContainEqual(
      expect.objectContaining({path: 'graphs[1].resources[1].allocation'})
    );
    expect(
      validateGPUComputationRecord(replacePath(overlap, 'graphs[1].resources[1].retained', true))
        .valid
    ).toBe(true);
    expect(
      validateGPUComputationRecord(replacePath(record, 'graphs[1].resources[0].lastNode', 'init'))
        .valid
    ).toBe(true);
    expect(
      validateGPUComputationRecord(replacePath(record, 'graphs[1].resources[1].lastNode', 'init'))
        .issues
    ).toContainEqual(expect.objectContaining({path: 'graphs[1].resources[1].lastNode'}));
  });
  it('checks out-of-order reuse against every earlier lifetime of the same allocation', () => {
    const [first, second, output] = record.graphs[1].resources!;
    const changed = replacePath(record, 'graphs[1].resources', [
      second,
      {...first, id: 'isolated', allocation: 'another'},
      {...first, id: 'retained', retained: true},
      first,
      {...output, allocation: 'scratch', firstNode: 'step:0', lastNode: 'step:1'}
    ]);
    expect(validateGPUComputationRecord(changed).issues).toEqual(
      Array(2).fill({
        level: 'error',
        path: 'graphs[1].resources[4].allocation',
        message: 'Aliased resource lifetimes overlap'
      })
    );
  });
  it.each(['sources', 'formulas'] as const)('rejects duplicate refs in %s', table => {
    const changed = replacePath(record, `refs.${table}`, [
      record.refs[table][0],
      record.refs[table][0]
    ]);
    expect(validateGPUComputationRecord(changed).issues).toContainEqual(
      expect.objectContaining({path: `refs.${table}[1].id`})
    );
  });
  it.each([
    ['graphs[1].resources', undefined],
    ['refs.formulas[0].symbols[0].binding', undefined],
    ['axes.relations[1].ref', {function: 'identity'}]
  ])('warns without failing for %s', (path, value) => {
    const report = validateGPUComputationRecord(replacePath(record, path, value));
    expect(report.valid).toBe(true);
    expect(report.issues).toContainEqual(expect.objectContaining({level: 'warning', path}));
  });
});

describe('record construction and references', () => {
  const props = {
    id: record.id,
    adapter: record.adapter,
    domains: record.domains,
    graphs: record.graphs
  };
  it('separates executions while retaining deterministic run identity and explicit fixture identity', () => {
    const first = createGPUComputationRecord(props);
    const second = createGPUComputationRecord(props);
    expect(first.runId).toBe(second.runId);
    expect(first.executionId).toEqual(expect.any(String));
    expect(second.executionId).not.toBe(first.executionId);
    expect(createGPUComputationRecord({...props, executionId: 'fixture'}).executionId).toBe(
      'fixture'
    );
  });
  it('includes parameter values, choices, hardware and implementation revision in default run identity', () => {
    const base = {
      ...props,
      parameters: {radius: 1, threshold: 2},
      implementationRevision: 'before-fix'
    };
    const original = createGPUComputationRecord(base);
    expect(createGPUComputationRecord({...base, parameters: {threshold: 2, radius: 1}}).runId).toBe(
      original.runId
    );
    expect(
      createGPUComputationRecord({...base, parameters: {radius: 2, threshold: 2}}).runId
    ).not.toBe(original.runId);
    expect(
      createGPUComputationRecord({...base, implementationRevision: 'after-fix'}).runId
    ).not.toBe(original.runId);
    expect(
      createGPUComputationRecord({...base, adapter: {...base.adapter, description: 'other-device'}})
        .runId
    ).not.toBe(original.runId);
    expect(
      createGPUComputationRecord({
        ...base,
        choices: [{stage: 'fit', name: 'radius', value: 3, sweepable: true}]
      }).runId
    ).not.toBe(original.runId);
  });
  it('SEAM-113: dependency revisions distinguish runs and preserve explicit IDs and legacy records', () => {
    const inputs = {...props, graphs: []};
    const manifest = JSON.parse(
      readFileSync(new URL('../../../../package.json', import.meta.url), 'utf8')
    );
    const revision = `@luma.gl/graph@${manifest.devDependencies['@luma.gl/graph']}`;
    const first = createGPUComputationRecord({
      ...inputs,
      dependencyRevision: revision
    });
    const same = createGPUComputationRecord({
      ...inputs,
      dependencyRevision: revision
    });
    const changed = createGPUComputationRecord({
      ...inputs,
      dependencyRevision: '@luma.gl/graph@10.0.0'
    });
    expect(first.dependencyRevision).toBe(revision);
    expect(createGPUComputationRecord(inputs).dependencyRevision).toBe(first.dependencyRevision);
    expect(same.runId).toBe(first.runId);
    expect(same.executionId).not.toBe(first.executionId);
    expect(changed.runId).not.toBe(first.runId);
    expect(first.runId).toBe(
      getGPUComputationRunId({...inputs, dependencyRevision: first.dependencyRevision})
    );
    expect(
      getGPUComputationRunId({...inputs, dependencyRevision: changed.dependencyRevision})
    ).not.toBe(first.runId);
    expect(
      createGPUComputationRecord({
        ...inputs,
        dependencyRevision: changed.dependencyRevision,
        runId: 'explicit'
      }).runId
    ).toBe('explicit');
    expect(validateGPUComputationRecord(first).valid).toBe(true);
    const {dependencyRevision: omitted, ...legacy} = first;
    expect(validateGPUComputationRecord(legacy).valid).toBe(true);
    for (const value of ['', 16, null]) {
      expect(validateGPUComputationRecord({...first, dependencyRevision: value}).valid).toBe(false);
      expect(() =>
        createGPUComputationRecord({...inputs, dependencyRevision: value} as never)
      ).toThrow(/dependencyRevision/);
      expect(() => getGPUComputationRunId({...inputs, dependencyRevision: value} as never)).toThrow(
        /dependencyRevision/
      );
    }
  });
  it('documents the dependency revision used by default', () => {
    const guide = readFileSync(
      new URL('../../../../docs/api/computation-record.md', import.meta.url),
      'utf8'
    );
    const documented = guide.match(
      /defaulting to the concrete integration target\s+`([^`]+)`/
    )?.[1];
    expect(documented).toBe(createGPUComputationRecord({...props, graphs: []}).dependencyRevision);
  });
  it('fills defaults and preserves explicit identity', () => {
    const built = createGPUComputationRecord({...props, graphs: []});
    expect(built.axes).toEqual({axes: [], keySpaces: [], relations: []});
    expect(built.refs).toEqual({formulas: [], sources: []});
    expect(built.decisions).toEqual([]);
    expect(built.choices).toEqual([]);
    expect(built).not.toHaveProperty('workflow');
    expect(Number.isNaN(Date.parse(built.createdAt))).toBe(false);
    expect(built.runId).toMatch(/^run-[a-f0-9]{8}$/);
    expect(validateGPUComputationRecord(built).valid).toBe(true);
    expect(
      createGPUComputationRecord({...props, runId: 'explicit', createdAt: 'today'})
    ).toMatchObject({runId: 'explicit', createdAt: 'today'});
  });
  it('deduplicates graph and supplied sources, retains available text, rejects conflicts', () => {
    const source = record.refs.sources[0];
    const {text: sourceText, ...withoutText} = source;
    const built = createGPUComputationRecord({
      ...props,
      sources: [withoutText],
      graphs: [{graph: record.graphs[1], sources: [source, withoutText]}]
    });
    expect(built.refs.sources).toEqual([source]);
    expect(built.graphs).toEqual([record.graphs[1]]);
    expect(() =>
      createGPUComputationRecord({
        ...props,
        sources: [source, {...source, text: `${sourceText} different`}]
      })
    ).toThrow('Conflicting source text');
  });
  it.each([
    false,
    true
  ])('B3: bare and wrapped graphs retain original entry points (reverse=%s)', reverse => {
    const source = {
      id: 'wgsl:shared',
      language: 'wgsl' as const,
      moduleId: 'shared',
      hash: 'shared',
      entryPoint: 'left'
    };
    const text =
      '@compute @workgroup_size(1) fn left() {} @compute @workgroup_size(1) fn right() {}';
    const node = {
      id: 'node',
      label: 'node',
      namespace: '',
      kind: 'compute' as const,
      source: source.id,
      reads: [],
      writes: [],
      attrs: {}
    };
    const bare = {
      id: 'bare',
      form: 'compiled' as const,
      domain: 'gpu-core',
      nodes: [node],
      edges: [],
      resources: []
    };
    const wrapped = {
      graph: {...bare, id: 'wrapped'},
      sources: [{...source, text, entryPoint: 'right'}]
    };
    const built = createGPUComputationRecord({
      ...props,
      sources: [source],
      graphs: reverse ? [wrapped, bare] : [bare, wrapped]
    });
    expect(built.refs.sources).toHaveLength(1);
    expect(built.refs.sources[0].text).toBe(text);
    const decoded = Object.fromEntries(
      built.graphs.map(graph => [
        graph.id,
        graph.nodes[0].entryPoint ?? built.refs.sources[0].entryPoint
      ])
    );
    expect(decoded).toEqual({bare: 'left', wrapped: 'right'});
    expect(source.entryPoint).toBe('left');
    expect(wrapped.sources[0].entryPoint).toBe('right');
    expect(validateGPUComputationRecord(built).valid).toBe(true);
  });
  it('hashes structure, adapter, dataset and typed seed deterministically', () => {
    // The revision is pinned so the expected hash does not move when the default revision changes.
    const pinned = {...props, implementationRevision: 'analysis-2026-11-18-review-1'};
    const runId = getGPUComputationRunId(pinned);
    expect(runId).toBe('run-94bf9662');
    expect(createGPUComputationRecord(pinned).runId).toBe(runId);
    expect(getGPUComputationRunId({...pinned, graphs: [...props.graphs].reverse()})).not.toBe(
      runId
    );
    expect(getGPUComputationRunId({...pinned, graphs: [record.graphs[0]]})).not.toBe(runId);
    expect(
      getGPUComputationRunId({
        ...props,
        graphs: [
          {...record.graphs[0], nodes: [...record.graphs[0].nodes].reverse()},
          record.graphs[1]
        ]
      })
    ).not.toBe(runId);
    expect(
      getGPUComputationRunId({...props, adapter: {...props.adapter, backend: 'null'}})
    ).not.toBe(runId);
    expect(
      getGPUComputationRunId({...props, adapter: {...props.adapter, variant: 'other'}})
    ).not.toBe(runId);
    expect(getGPUComputationRunId({...props, datasetVersion: '2'})).not.toBe(runId);
    expect(getGPUComputationRunId({...props, seed: 1})).not.toBe(runId);
    expect(getGPUComputationRunId({...props, seed: 1})).not.toBe(
      getGPUComputationRunId({...props, seed: '1'})
    );
  });
  it('agrees across identity entry points when graph, node and choice getters change', () => {
    const graph = props.graphs[0];
    const node = graph.nodes[0];
    const choice = {stage: 'fit', name: 'radius', value: 1, sweepable: true};
    const makeInputs = () => {
      const getGraphId = vi.fn(() => 'changed-graph').mockReturnValueOnce(graph.id);
      const getNodeId = vi.fn(() => 'changed-node').mockReturnValueOnce(node.id);
      const nodeWithGetter = Object.defineProperty({...node}, 'id', {
        enumerable: true,
        get: getNodeId
      });
      const getGraphNodes = vi
        .fn((): typeof graph.nodes => [])
        .mockReturnValueOnce([nodeWithGetter, ...graph.nodes.slice(1)]);
      const getChoiceStage = vi.fn(() => 'changed-stage').mockReturnValueOnce(choice.stage);
      const getChoiceName = vi.fn(() => 'changed-name').mockReturnValueOnce(choice.name);
      const getChoiceValue = vi.fn(() => 2).mockReturnValueOnce(choice.value);
      const graphWithGetters = Object.defineProperties(
        {...graph},
        {
          id: {enumerable: true, get: getGraphId},
          nodes: {enumerable: true, get: getGraphNodes}
        }
      );
      const choices = [
        Object.defineProperties(
          {...choice},
          {
            stage: {enumerable: true, get: getChoiceStage},
            name: {enumerable: true, get: getChoiceName},
            value: {enumerable: true, get: getChoiceValue}
          }
        )
      ];
      return {
        inputs: {...props, graphs: [graphWithGetters], choices},
        getters: [
          getGraphId,
          getGraphNodes,
          getNodeId,
          getChoiceStage,
          getChoiceName,
          getChoiceValue
        ]
      };
    };

    const standalone = makeInputs();
    const runId = getGPUComputationRunId(standalone.inputs);
    const construction = makeInputs();
    const built = createGPUComputationRecord({
      ...construction.inputs,
      graphs: [{graph: construction.inputs.graphs[0], sources: []}]
    });

    for (const getter of [...standalone.getters, ...construction.getters]) {
      expect(getter).toHaveBeenCalledTimes(1);
    }
    expect(built.graphs[0].id).toBe(graph.id);
    expect(built.graphs[0].nodes[0].id).toBe(node.id);
    expect(built.choices).toEqual([choice]);
    expect(runId).toBe(getGPUComputationRunId({...props, graphs: [graph], choices: [choice]}));
    expect(built.runId).toBe(runId);
    expect(getGPUComputationRunId(built)).toBe(runId);
  });
  it('preserves ordinary graph, node, adapter and choice field order and presence', () => {
    const {id: nodeId, ...nodeMetadata} = props.graphs[0].nodes[0];
    const {id: graphId, ...graphMetadata} = props.graphs[0];
    const graph = {...graphMetadata, nodes: [{...nodeMetadata, id: nodeId}], id: graphId};
    const choices = [
      {
        alternatives: ['near', 'far'],
        name: 'distance',
        sweepable: true,
        value: 'near',
        stage: 'fit'
      },
      {alternatives: undefined, name: 'radius', sweepable: true, value: 1, stage: 'fit'},
      {name: 'count', sweepable: true, value: 2, stage: 'fit'}
    ];
    const built = createGPUComputationRecord({...props, graphs: [graph], choices});
    expect(JSON.stringify(built.graphs)).toBe(JSON.stringify([graph]));
    expect(JSON.stringify(built.adapter)).toBe(JSON.stringify(props.adapter));
    expect(JSON.stringify(built.choices)).toBe(JSON.stringify(choices));
    expect(Object.keys(built.choices[1])).toEqual(Object.keys(choices[1]));
    expect(Object.hasOwn(built.choices[1], 'alternatives')).toBe(true);
    expect(Object.hasOwn(built.choices[2], 'alternatives')).toBe(false);
  });
  it('snapshots adapter fields exposed by prototype getters once per call', () => {
    const plain = {...props.adapter, description: 'test renderer'};
    const getters = Object.entries(plain).map(
      ([field, value]) => [field, {get: vi.fn(() => value)}] as const
    );
    const adapter: typeof plain = Object.create(
      Object.defineProperties({}, Object.fromEntries(getters))
    );
    const inputs = {...props, graphs: []};
    const built = createGPUComputationRecord({...inputs, adapter});
    expect(built.adapter).toStrictEqual(plain);
    expect(validateGPUComputationRecord(built).valid).toBe(true);
    expect(built.runId).toBe(getGPUComputationRunId({...inputs, adapter: plain}));
    for (const [, {get}] of getters) expect(get).toHaveBeenCalledTimes(1);

    expect(getGPUComputationRunId({...inputs, adapter})).toBe(built.runId);
    for (const [, {get}] of getters) expect(get).toHaveBeenCalledTimes(2);

    expect(validateGPUComputationRecord({...built, adapter}).valid).toBe(true);
    for (const [, {get}] of getters) expect(get).toHaveBeenCalledTimes(3);
  });
  it('hashes and stores the parameters returned by a prototype getter', () => {
    const parameters = {radius: 1_500_000};
    const getParameters = vi.fn(() => parameters);
    const inputs: typeof props & {parameters: typeof parameters} = Object.assign(
      Object.create(Object.defineProperty({}, 'parameters', {get: getParameters})),
      props
    );
    const built = createGPUComputationRecord(inputs);
    expect(getParameters).toHaveBeenCalledTimes(1);
    expect(built.parameters).toStrictEqual(parameters);
    expect(built.runId).toBe(getGPUComputationRunId(inputs));
    expect(getParameters).toHaveBeenCalledTimes(2);
    expect(built.runId).toBe(getGPUComputationRunId(built));
  });
  it('reads an own adapter getter only once while constructing the record', () => {
    const getAdapter = vi.fn((): typeof props.adapter => {
      throw new Error('Unexpected second adapter read');
    });
    const adapter = {...props.adapter, driverBuild: 'test'};
    getAdapter.mockReturnValueOnce(adapter);
    const built = createGPUComputationRecord({
      ...props,
      get adapter() {
        return getAdapter();
      }
    });
    expect(getAdapter).toHaveBeenCalledTimes(1);
    expect(built.adapter).toStrictEqual(props.adapter);
    expect(built.runId).toBe(getGPUComputationRunId(built));
  });
  it('reads actual DeviceInfo field names without requiring a Device', () => {
    expect(
      getGPUComputationAdapter(
        {
          type: 'webgpu',
          info: {vendor: 'vendor', gpu: 'apple', gpuArchitecture: 'common-3', renderer: 'renderer'}
        },
        'portable'
      )
    ).toEqual({
      backend: 'webgpu',
      vendor: 'vendor',
      architecture: 'common-3',
      description: 'renderer',
      variant: 'portable'
    });
    expect(getGPUComputationAdapter({type: 'null', info: {}})).toEqual({backend: 'null'});
    expect(getGPUComputationAdapter({type: 'webgpu', info: {gpu: 'apple'}}).architecture).toBe(
      'apple'
    );
  });
  it('splits node refs only at the first colon', () => {
    expect(formatGPUComputationNodeRef('compiled', 'step:0')).toBe('compiled:step:0');
    expect(parseGPUComputationNodeRef('compiled:step:0')).toEqual({
      graph: 'compiled',
      node: 'step:0'
    });
    for (const invalid of ['', 'missing', ':node', 'graph:', ':'])
      expect(() => parseGPUComputationNodeRef(invalid)).toThrow();
  });
});

describe('metrics and captures', () => {
  it('rejects sidecars from another execution even with matching run, graph and node ids', () => {
    const first = createGPUComputationRecord({
      id: record.id,
      adapter: record.adapter,
      domains: record.domains,
      graphs: record.graphs
    });
    const second = createGPUComputationRecord({
      id: record.id,
      adapter: record.adapter,
      domains: record.domains,
      graphs: record.graphs
    });
    const firstMetrics = createGPUComputationMetrics({
      runId: first.runId,
      executionId: first.executionId,
      graph: metrics.graph,
      encoding: metrics.encoding,
      timing: {nodes: []}
    });
    const firstCaptures = createGPUComputationCaptures({
      runId: first.runId,
      executionId: first.executionId
    });
    expect(
      validateGPUComputationSidecars(first, {metrics: [firstMetrics], captures: firstCaptures})
        .valid
    ).toBe(true);
    const rejected = validateGPUComputationSidecars(second, {
      metrics: [firstMetrics],
      captures: firstCaptures
    });
    expect(rejected.valid).toBe(false);
    expect(rejected.issues.map(issue => issue.path)).toEqual([
      'metrics[0].executionId',
      'captures.executionId'
    ]);
    expect(
      validateGPUComputationSidecars(first, {captures: {...firstCaptures, executionId: undefined}})
        .valid
    ).toBe(false);
    expect(
      validateGPUComputationSidecars(record, {captures: {...captures, executionId: 'new'}}).valid
    ).toBe(false);
  });
  it('normalizes times, preserves CPU times and maps conditional outcomes', () => {
    const built = createGPUComputationMetrics({
      runId: record.runId,
      graph: 'compiled',
      encoding: metrics.encoding,
      adapter: record.adapter,
      series: metrics.series,
      counters: {init: {count: 4}},
      timing: {
        nodes: [
          {
            id: 'init',
            cpuEncodeTimeMilliseconds: 0.1,
            gpuBeginNanoseconds: 2000,
            gpuEndNanoseconds: 3000,
            passIndex: 0
          },
          {
            id: 'early',
            cpuEncodeTimeMilliseconds: 0.2,
            gpuBeginNanoseconds: 1000,
            gpuEndNanoseconds: 1500,
            condition: {outcome: 'executed'}
          },
          {id: 'skip', cpuEncodeTimeMilliseconds: 0, condition: {outcome: 'skipped'}},
          {id: 'gate', cpuEncodeTimeMilliseconds: 0, condition: {outcome: 'gpu-resolved'}},
          {id: 'indirect', cpuEncodeTimeMilliseconds: 0, condition: {outcome: 'indirect'}},
          {id: 'condition', cpuEncodeTimeMilliseconds: 0, condition: {}},
          {id: 'copy', cpuEncodeTimeMilliseconds: 0.1}
        ]
      }
    });
    expect(built.timebase).toBe('ns');
    expect(built.nodes['init']).toEqual({
      cpuEncodeMs: 0.1,
      gpuBegin: 1000,
      gpuEnd: 2000,
      passIndex: 0,
      counters: {count: 4}
    });
    expect(built.nodes['early']).toMatchObject({gpuBegin: 0, gpuEnd: 500, outcome: 'executed'});
    expect(built.nodes['skip']).toEqual({cpuEncodeMs: 0, outcome: 'skipped'});
    expect(built.nodes['gate'].outcome).toBe('indirect');
    expect(built.nodes['indirect'].outcome).toBe('indirect');
    expect(built.nodes['condition'].outcome).toBe('executed');
    expect(built.nodes['copy']).toEqual({cpuEncodeMs: 0.1});
    expect(built.adapter).toEqual(record.adapter);
    expect(built.series).toEqual(metrics.series);
    expect(
      createGPUComputationMetrics({
        runId: 'run',
        graph: 'graph',
        encoding: metrics.encoding,
        timing: {nodes: [{id: 'copy', cpuEncodeTimeMilliseconds: 1}]}
      }).nodes['copy']
    ).toEqual({cpuEncodeMs: 1});
    expect(createGPUComputationCaptures({runId: record.runId})).toEqual({
      schema: 'luma.computation-captures/1',
      runId: record.runId,
      snapshots: [],
      stamps: [],
      replays: []
    });
  });

  it('ROAD-111: distinguishes duration-only, measured zero and unavailable timing', () => {
    const build = (timing: Parameters<typeof createGPUComputationMetrics>[0]['timing']) =>
      createGPUComputationMetrics({
        runId: record.runId,
        graph: 'compiled',
        encoding: metrics.encoding,
        timing
      });
    const measured = build({
      nodes: [
        {id: 'init', cpuEncodeTimeMilliseconds: 0, gpuTimeMilliseconds: 2},
        {id: 'step:0', cpuEncodeTimeMilliseconds: 0, gpuTimeMilliseconds: 0},
        {id: 'done', cpuEncodeTimeMilliseconds: 0}
      ]
    });
    expect(measured.nodes['init']).toEqual({cpuEncodeMs: 0, gpuTimeMs: 2});
    expect(measured.nodes['step:0']).toEqual({cpuEncodeMs: 0, gpuTimeMs: 0});
    expect(measured.nodes['done']).toEqual({cpuEncodeMs: 0});
    const endpoints = build({
      nodes: [
        {
          id: 'init',
          cpuEncodeTimeMilliseconds: 0,
          gpuTimeMilliseconds: 2,
          gpuStartTimeMilliseconds: 10,
          gpuEndTimeMilliseconds: 12
        }
      ]
    });
    expect(endpoints.timebase).toBe('ms');
    expect(endpoints.nodes['init']).toEqual({cpuEncodeMs: 0, gpuTimeMs: 2, gpuBegin: 0, gpuEnd: 2});
    for (const duration of [0, 2]) {
      const sidecar = {...metrics, nodes: {init: {cpuEncodeMs: 0, gpuTimeMs: duration}}};
      expect(validateGPUComputationSidecars(record, {metrics: [sidecar]}).valid).toBe(true);
    }
    for (const duration of [-1, NaN, Infinity]) {
      expect(
        build({nodes: [{id: 'init', cpuEncodeTimeMilliseconds: 0, gpuTimeMilliseconds: duration}]})
          .nodes['init']
      ).not.toHaveProperty('gpuTimeMs');
      expect(
        validateGPUComputationSidecars(record, {
          metrics: [{...metrics, nodes: {init: {cpuEncodeMs: 0, gpuTimeMs: duration}}}]
        }).issues
      ).toContainEqual(expect.objectContaining({path: 'metrics[0].nodes["init"].gpuTimeMs'}));
    }
  });

  it('accepts published millisecond timings and externally inferred pass indices', () => {
    const built = createGPUComputationMetrics({
      runId: record.runId,
      graph: 'compiled',
      encoding: metrics.encoding,
      passIndices: {a: 0, b: 0},
      timing: {
        nodes: [
          {
            id: 'a',
            cpuEncodeTimeMilliseconds: 0.1,
            gpuStartTimeMilliseconds: 10,
            gpuEndTimeMilliseconds: 12
          },
          {
            id: 'b',
            cpuEncodeTimeMilliseconds: 0.1,
            gpuStartTimeMilliseconds: 12,
            gpuEndTimeMilliseconds: 13
          }
        ]
      }
    });
    expect(built.timebase).toBe('ms');
    expect(built.nodes['a']).toMatchObject({gpuBegin: 0, gpuEnd: 2, passIndex: 0});
    expect(built.nodes['b']).toMatchObject({gpuBegin: 2, gpuEnd: 3, passIndex: 0});
  });
  it.each([
    ['metrics[0].schema', 'other'],
    ['metrics[0].runId', 'other'],
    ['metrics[0].graph', 'missing'],
    ['metrics[0].nodes.init.gpuEnd', -1],
    ['captures.schema', 'other'],
    ['captures.runId', 'other'],
    ['captures.snapshots[0].graph', 'missing'],
    ['captures.snapshots[0].resource', 'missing'],
    ['captures.snapshots[0].afterNode', 'missing'],
    ['captures.snapshots[0].keySpace', 'missing'],
    ['captures.snapshots[0].values', [1, 2, 3]],
    ['captures.snapshots[0].components', 0]
  ])('reports sidecar error at %s', (path, value) => {
    const sidecars = replacePath({metrics: [metrics], captures}, path, value);
    const report = validateGPUComputationSidecars(record, sidecars);
    expect(report.valid).toBe(false);
    expect(report.issues).toContainEqual(
      expect.objectContaining({path: path.replace('.nodes.init.', '.nodes["init"].')})
    );
  });
  it('rejects unknown metrics node ids', () => {
    expect(
      validateGPUComputationSidecars(record, {
        metrics: [{...metrics, nodes: {missing: {cpuEncodeMs: 1}}}]
      }).issues
    ).toContainEqual(expect.objectContaining({path: 'metrics[0].nodes["missing"]'}));
  });
  it('accepts typed captures and resolves omitted graph within the record', () => {
    const typed = replacePath(captures, 'snapshots[0].values', new Float32Array([1, 2]));
    expect(
      validateGPUComputationSidecars(record, {
        captures: replacePath(typed, 'snapshots[0].graph', undefined)
      }).valid
    ).toBe(true);
    expect(validateGPUComputationSidecars(record, {}).valid).toBe(true);
  });
});
