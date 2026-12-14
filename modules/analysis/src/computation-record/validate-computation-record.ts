// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCaptureMetadataIssues, isMatchingCaptureArray} from './capture-value-validation';
import {snapshotCapture} from './capture-snapshot';
import {captureConstructionFields} from '../analysis-core/kernels/construction-snapshot';
import {
  getGPUComputationIdentityIssues,
  GPU_COMPUTATION_ADAPTER_FIELDS
} from './computation-identity-validation';
import {
  GPU_COMPUTATION_RECORD_SCHEMA,
  GPU_COMPUTATION_METRICS_SCHEMA,
  GPU_COMPUTATION_CAPTURES_SCHEMA
} from './computation-record-types';
import {parseGPUComputationNodeRef} from './computation-node-ref';
import type {
  GPUComputationRecord,
  GPUComputationMetrics,
  GPUComputationCaptures,
  GPUComputationCapture,
  GPUComputationGraph
} from './computation-record-types';

/** One diagnostic at a JSON-style record or sidecar path. */
export type GPUComputationValidationIssue = {
  level: 'error' | 'warning';
  path: string;
  message: string;
};
/** Validation succeeds when no error-level diagnostics were found. */
export type GPUComputationValidationReport = {
  valid: boolean;
  issues: readonly GPUComputationValidationIssue[];
};

type DataObject = Record<string, unknown>;

function isObject(value: unknown): value is DataObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function createValidator() {
  const issues: GPUComputationValidationIssue[] = [];
  const issue = (path: string, message: string, level: 'error' | 'warning' = 'error'): void => {
    issues.push({level, path, message});
  };
  const object = (value: unknown, path: string): DataObject => {
    if (isObject(value)) return value;
    issue(path, 'Expected an object');
    return {};
  };
  const array = (value: unknown, path: string): unknown[] => {
    if (Array.isArray(value)) return value;
    issue(path, 'Expected an array');
    return [];
  };
  const objects = (value: unknown, path: string): DataObject[] =>
    array(value, path).map((entry, index) => object(entry, `${path}[${index}]`));
  const strings = (value: DataObject, names: string[], path: string): void => {
    for (const name of names) {
      if (typeof value[name] !== 'string' || (name !== 'namespace' && value[name] === '')) {
        issue(
          path ? `${path}.${name}` : name,
          'Expected a string' + (name === 'namespace' ? '' : ' with content')
        );
      }
    }
  };
  // Keep the first occurrence so diagnostics on malformed duplicate IDs resolve consistently.
  const unique = (values: DataObject[], path: string): Map<unknown, number> => {
    const ids = new Map<unknown, number>();
    values.forEach((value, index) => {
      strings(value, ['id'], `${path}[${index}]`);
      if (ids.has(value['id'])) issue(`${path}[${index}].id`, 'Duplicate id');
      else ids.set(value['id'], index);
    });
    return ids;
  };
  const reference = (
    value: unknown,
    ids: Pick<ReadonlySet<unknown>, 'has'>,
    path: string
  ): void => {
    if (typeof value !== 'string' || !ids.has(value)) issue(path, 'Unknown reference');
  };
  return {
    issues,
    issue,
    object,
    array,
    objects,
    strings,
    unique,
    reference,
    report: (): GPUComputationValidationReport => ({
      valid: !issues.some(entry => entry.level === 'error'),
      issues
    })
  };
}

/** Validates JSON record structure and references without throwing on malformed input. */
export function validateGPUComputationRecord(record: unknown): GPUComputationValidationReport {
  const validator = createValidator();
  const {issue, object, array, objects, strings, unique, reference} = validator;
  // JSON input cannot have throwing accessors, but unknown callers may supply them.
  try {
    const root = object(record, '');
    if (root['schema'] !== GPU_COMPUTATION_RECORD_SCHEMA)
      issue('schema', 'Unsupported record schema');
    strings(root, ['id', 'runId', 'createdAt'], '');
    const adapter = captureConstructionFields(
      object(root['adapter'], 'adapter'),
      GPU_COMPUTATION_ADAPTER_FIELDS
    );
    for (const identityIssue of getGPUComputationIdentityIssues(
      {
        parameters: root['parameters'],
        choices: root['choices'],
        seed: root['seed'],
        datasetVersion: root['datasetVersion'],
        implementationRevision: root['implementationRevision'],
        dependencyRevision: root['dependencyRevision']
      },
      adapter
    ))
      issue(identityIssue.path, identityIssue.message);
    for (const field of ['executionId', 'implementationRevision', 'dependencyRevision']) {
      if (root[field] !== undefined) strings(root, [field], '');
    }
    strings(adapter, ['backend'], 'adapter');
    array(root['domains'], 'domains').forEach((domain, index) => {
      if (typeof domain !== 'string' || !domain)
        issue(`domains[${index}]`, 'Expected a domain string');
    });
    const graphs = objects(root['graphs'], 'graphs');
    const graphIds = unique(graphs, 'graphs');
    const nodesByGraph = graphs.map((graph, index) =>
      objects(graph['nodes'], `graphs[${index}].nodes`)
    );
    const nodeIdsByGraph = nodesByGraph.map((nodes, index) =>
      unique(nodes, `graphs[${index}].nodes`)
    );
    const axes = object(root['axes'], 'axes');
    const axisEntries = objects(axes['axes'], 'axes.axes');
    const keySpaces = objects(axes['keySpaces'], 'axes.keySpaces');
    const relations = objects(axes['relations'], 'axes.relations');
    const axisIds = unique(axisEntries, 'axes.axes');
    const keySpaceIds = unique(keySpaces, 'axes.keySpaces');
    const relationIds = unique(relations, 'axes.relations');
    axisEntries.forEach((axis, index) => {
      const path = `axes.axes[${index}]`;
      strings(axis, ['label', 'kind'], path);
      if (axis['parent'] !== undefined) reference(axis['parent'], axisIds, `${path}.parent`);
      if (axis['keySpace'] !== undefined)
        reference(axis['keySpace'], keySpaceIds, `${path}.keySpace`);
    });
    keySpaces.forEach((space, index) => strings(space, ['label'], `axes.keySpaces[${index}]`));
    relations.forEach((relation, index) => {
      const path = `axes.relations[${index}]`;
      strings(relation, ['kind', 'cardinality'], path);
      reference(relation['from'], keySpaceIds, `${path}.from`);
      reference(relation['to'], keySpaceIds, `${path}.to`);
      if (relation['ref'] !== undefined && relation['kind'] !== 'unknown') {
        const mapping = object(relation['ref'], `${path}.ref`);
        strings(
          mapping,
          relation['kind'] === 'function' ? ['function'] : ['layout', 'resource'],
          `${path}.ref`
        );
      }
      if (relation['kind'] === 'unknown' && relation['ref'] !== undefined)
        issue(`${path}.ref`, 'Unknown relations should not specify a mapping', 'warning');
    });
    const refs = object(root['refs'], 'refs');
    const formulas = objects(refs['formulas'], 'refs.formulas');
    const sources = objects(refs['sources'], 'refs.sources');
    const formulaIds = unique(formulas, 'refs.formulas');
    const sourceIds = unique(sources, 'refs.sources');
    sources.forEach((source, index) => {
      strings(source, ['language', 'moduleId', 'hash'], `refs.sources[${index}]`);
      if (formulaIds.has(source['id'])) issue(`refs.sources[${index}].id`, 'Duplicate ref id');
    });
    formulas.forEach((formula, index) => {
      const path = `refs.formulas[${index}]`;
      strings(formula, ['tex', 'ascii', 'derivation'], path);
      objects(formula['symbols'], `${path}.symbols`).forEach((symbol, symbolIndex) => {
        const symbolPath = `${path}.symbols[${symbolIndex}]`;
        strings(symbol, ['id', 'role'], symbolPath);
        if (symbol['binding'] === undefined)
          issue(`${symbolPath}.binding`, 'Formula symbol has no binding', 'warning');
      });
    });
    graphs.forEach((graph, graphIndex) => {
      const path = `graphs[${graphIndex}]`;
      strings(graph, ['domain'], path);
      if (typeof graph['id'] === 'string' && graph['id'].includes(':'))
        issue(`${path}.id`, 'Graph ids cannot contain a colon');
      if (!['intent', 'lowered', 'compiled', 'encoded'].includes(String(graph['form'])))
        issue(`${path}.form`, 'Invalid graph form');
      const nodes = nodesByGraph[graphIndex];
      const nodeIds = nodeIdsByGraph[graphIndex];
      const resources =
        graph['resources'] === undefined
          ? undefined
          : objects(graph['resources'], `${path}.resources`);
      const resourceIds = resources && unique(resources, `${path}.resources`);
      if (graph['form'] === 'compiled' && resources === undefined)
        issue(`${path}.resources`, 'Compiled graph has no resources', 'warning');
      nodes.forEach((node, nodeIndex) => {
        const nodePath = `${path}.nodes[${nodeIndex}]`;
        strings(node, ['label', 'namespace', 'kind'], nodePath);
        object(node['attrs'], `${nodePath}.attrs`);
        if (node['condition'] !== undefined) {
          strings(
            object(node['condition'], `${nodePath}.condition`),
            ['id', 'source', 'mode'],
            `${nodePath}.condition`
          );
        }
        if (node['publication'] !== undefined) {
          strings(
            object(node['publication'], `${nodePath}.publication`),
            ['id', 'completeness'],
            `${nodePath}.publication`
          );
        }
        for (const access of ['reads', 'writes']) {
          array(node[access], `${nodePath}.${access}`).forEach((resource, index) => {
            if (resourceIds) reference(resource, resourceIds, `${nodePath}.${access}[${index}]`);
            else if (typeof resource !== 'string')
              issue(`${nodePath}.${access}[${index}]`, 'Expected a resource id');
          });
        }
        if (node['bindings'] !== undefined)
          objects(node['bindings'], `${nodePath}.bindings`).forEach((binding, index) => {
            strings(binding, ['name', 'resource', 'access'], `${nodePath}.bindings[${index}]`);
            for (const field of ['bindingByteOffset', 'bindingByteLength']) {
              if (
                binding[field] !== undefined &&
                (!Number.isSafeInteger(binding[field]) || Number(binding[field]) < 0)
              )
                issue(
                  `${nodePath}.bindings[${index}].${field}`,
                  'Expected a nonnegative safe integer byte count'
                );
            }
            const bindingOffset = binding['bindingByteOffset'];
            const bindingLength = binding['bindingByteLength'];
            if (bindingOffset !== undefined && Number(bindingOffset) % 256 !== 0)
              issue(
                `${nodePath}.bindings[${index}].bindingByteOffset`,
                'Expected a 256-byte-aligned binding window'
              );
            if (bindingLength !== undefined && Number(bindingLength) <= 0)
              issue(
                `${nodePath}.bindings[${index}].bindingByteLength`,
                'Expected a positive binding window length'
              );
            const resourceIndex = resourceIds?.get(binding['resource']);
            const resource = resourceIndex === undefined ? undefined : resources?.[resourceIndex];
            if (
              resource?.['bytesKind'] === 'logical' &&
              typeof resource['bytes'] === 'number' &&
              typeof bindingOffset === 'number' &&
              typeof bindingLength === 'number' &&
              (bindingOffset > resource['bytes'] ||
                bindingLength > resource['bytes'] - bindingOffset)
            )
              issue(
                `${nodePath}.bindings[${index}]`,
                'Binding window exceeds the logical resource byte length'
              );
            if (resourceIds)
              reference(
                binding['resource'],
                resourceIds,
                `${nodePath}.bindings[${index}].resource`
              );
          });
        if (node['declaredBindings'] !== undefined)
          objects(node['declaredBindings'], `${nodePath}.declaredBindings`).forEach(
            (binding, index) => {
              const bindingPath = `${nodePath}.declaredBindings[${index}]`;
              strings(binding, ['name', 'type'], bindingPath);
              for (const field of ['group', 'location']) {
                if (field === 'group' && binding[field] === undefined) continue;
                if (!Number.isInteger(binding[field]) || Number(binding[field]) < 0)
                  issue(`${bindingPath}.${field}`, 'Expected a nonnegative integer');
              }
            }
          );
        if (node['entryPoint'] !== undefined && typeof node['entryPoint'] !== 'string')
          issue(`${nodePath}.entryPoint`, 'Expected a string');
        // Kernel facts are optional: records described without kernel facts omit all three.
        if (node['constants'] !== undefined)
          for (const [name, value] of Object.entries(
            object(node['constants'], `${nodePath}.constants`)
          )) {
            if (typeof value !== 'number' || !Number.isFinite(value))
              issue(`${nodePath}.constants.${name}`, 'Expected a finite number');
          }
        const isCount = (value: unknown, minimum: number) =>
          Number.isInteger(value) && Number(value) >= minimum;
        if (
          node['workgroupSize'] !== undefined &&
          !(
            Array.isArray(node['workgroupSize']) &&
            node['workgroupSize'].length === 3 &&
            node['workgroupSize'].every(size => isCount(size, 1))
          )
        )
          issue(`${nodePath}.workgroupSize`, 'Expected three positive integers');
        if (node['dispatch'] !== undefined) {
          const workgroups = object(node['dispatch'], `${nodePath}.dispatch`)['workgroups'];
          if (
            !(
              Array.isArray(workgroups) &&
              workgroups.length === 3 &&
              workgroups.every(count => isCount(count, 0))
            )
          )
            issue(`${nodePath}.dispatch.workgroups`, 'Expected three non-negative integers');
        }
        for (const [name, ids] of [
          ['source', sourceIds],
          ['formula', formulaIds]
        ] as const) {
          if (node[name] !== undefined) reference(node[name], ids, `${nodePath}.${name}`);
        }
        if (node['derivedFrom'] !== undefined)
          array(node['derivedFrom'], `${nodePath}.derivedFrom`).forEach((ref, index) => {
            const refPath = `${nodePath}.derivedFrom[${index}]`;
            try {
              if (typeof ref !== 'string') throw new Error();
              const parsed = parseGPUComputationNodeRef(ref);
              const originIndex = graphIds.get(parsed.graph);
              if (
                originIndex === undefined ||
                originIndex >= graphIndex ||
                !nodeIdsByGraph[originIndex].has(parsed.node)
              ) {
                issue(refPath, 'Expected a node in an earlier graph');
              }
            } catch {
              issue(refPath, 'Expected <graphId>:<nodeId>');
            }
          });
        if (node['loop'] !== undefined) {
          const loop = object(node['loop'], `${nodePath}.loop`);
          strings(loop, ['id'], `${nodePath}.loop`);
          if (!Number.isInteger(loop['iteration']) || Number(loop['iteration']) < 0)
            issue(`${nodePath}.loop.iteration`, 'Expected a non-negative integer');
          if (loop['maximumIterations'] !== undefined) {
            if (
              !Number.isInteger(loop['maximumIterations']) ||
              Number(loop['maximumIterations']) < 0
            )
              issue(`${nodePath}.loop.maximumIterations`, 'Expected a non-negative integer');
            else if (Number(loop['iteration']) >= Number(loop['maximumIterations']))
              issue(`${nodePath}.loop.iteration`, 'Iteration exceeds the loop bound');
          }
        }
        if (node['datum'] !== undefined) {
          const datum = object(node['datum'], `${nodePath}.datum`);
          reference(datum['keySpace'], keySpaceIds, `${nodePath}.datum.keySpace`);
          if (datum['relation'] !== undefined)
            reference(datum['relation'], relationIds, `${nodePath}.datum.relation`);
        }
      });
      objects(graph['edges'], `${path}.edges`).forEach((edge, index) => {
        const edgePath = `${path}.edges[${index}]`;
        reference(edge['from'], nodeIds, `${edgePath}.from`);
        reference(edge['to'], nodeIds, `${edgePath}.to`);
        if (
          !['dataflow', 'explicit', 'raw', 'war', 'waw', 'indirect'].includes(String(edge['kind']))
        )
          issue(`${edgePath}.kind`, 'Invalid edge kind');
      });
      const allocationLifetimes = new Map<
        unknown,
        {latestEnd: number; ranges: {first: number; last: number}[]}
      >();
      resources?.forEach((resource, index) => {
        const resourcePath = `${path}.resources[${index}]`;
        strings(resource, ['kind', 'ownership'], resourcePath);
        if (!['imported', 'transient', 'unknown'].includes(String(resource['ownership'])))
          issue(`${resourcePath}.ownership`, 'Invalid resource ownership');
        if (
          resource['bytesKind'] !== undefined &&
          !['logical', 'lower-bound', 'estimated', 'unavailable'].includes(
            String(resource['bytesKind'])
          )
        )
          issue(`${resourcePath}.bytesKind`, 'Invalid resource size precision');
        for (const endpoint of ['firstNode', 'lastNode']) {
          if (resource[endpoint] !== undefined)
            reference(resource[endpoint], nodeIds, `${resourcePath}.${endpoint}`);
        }
        const first = nodeIds.get(resource['firstNode']);
        const last = nodeIds.get(resource['lastNode']);
        if (first === undefined || last === undefined) return;
        if (first > last) issue(`${resourcePath}.lastNode`, 'Lifetime ends before it starts');
        const allocation = resource['allocation'];
        if (allocation === undefined || resource['retained']) return;
        const previous = allocationLifetimes.get(allocation);
        if (!previous) {
          allocationLifetimes.set(allocation, {latestEnd: last, ranges: [{first, last}]});
          return;
        }
        // Ordered, disjoint reuse needs no scan. For out-of-order declarations report
        // every intersecting pair, including resources that share an endpoint.
        if (first <= previous.latestEnd) {
          for (const range of previous.ranges) {
            if (first <= range.last && range.first <= last)
              issue(`${resourcePath}.allocation`, 'Aliased resource lifetimes overlap');
          }
        }
        previous.latestEnd = Math.max(previous.latestEnd, last);
        previous.ranges.push({first, last});
      });
    });
    objects(root['decisions'], 'decisions').forEach((decision, index) => {
      const path = `decisions[${index}]`;
      strings(decision, ['id', 'subject', 'kind', 'chosen'], path);
      const candidates = objects(decision['candidates'], `${path}.candidates`);
      candidates.forEach((candidate, candidateIndex) =>
        strings(candidate, ['id', 'reason'], `${path}.candidates[${candidateIndex}]`)
      );
      reference(
        decision['chosen'],
        new Set(candidates.map(candidate => candidate['id'])),
        `${path}.chosen`
      );
    });
    objects(root['choices'], 'choices').forEach((choice, index) =>
      strings(choice, ['stage', 'name'], `choices[${index}]`)
    );
    if (root['workflow'] !== undefined) {
      const workflow = object(root['workflow'], 'workflow');
      strings(workflow, ['id'], 'workflow');
      objects(workflow['invocations'], 'workflow.invocations').forEach((invocation, index) =>
        reference(invocation['graph'], graphIds, `workflow.invocations[${index}].graph`)
      );
    }
  } catch {
    issue('', 'Unable to read record data');
  }
  return validator.report();
}

function validateByteAccounting(
  value: unknown,
  path: string,
  nodeIds: ReadonlySet<string>,
  {issue, object}: ReturnType<typeof createValidator>
): void {
  const getByteCount = (counts: DataObject, field: string, countsPath: string) => {
    const count = counts[field];
    if (typeof count === 'number' && Number.isSafeInteger(count) && count >= 0) return count;
    issue(`${countsPath}.${field}`, 'Expected a nonnegative safe integer byte count');
    return undefined;
  };
  const storageFields = ['residentBytes', 'transientBytes'] as const;
  const accounting = object(value, path);
  const storagePath = `${path}.declaredStorage`;
  const storage = object(accounting['declaredStorage'], storagePath);
  const storageTotals = storageFields.map(field => getByteCount(storage, field, storagePath));
  const [residentTotal, transientTotal] = storageTotals;
  if (
    residentTotal !== undefined &&
    transientTotal !== undefined &&
    !Number.isSafeInteger(residentTotal + transientTotal)
  )
    issue(storagePath, 'Combined storage must be a safe integer byte count');
  for (const [id, node] of Object.entries(object(accounting['nodes'], `${path}.nodes`))) {
    const nodePath = `${path}.nodes[${JSON.stringify(id)}]`;
    if (!nodeIds.has(id)) issue(nodePath, 'Unknown node');
    const counts = object(node, nodePath);
    const [residentBytes, transientBytes] = storageFields.map((field, index) => {
      const count = getByteCount(counts, field, nodePath);
      const total = storageTotals[index];
      if (count !== undefined && total !== undefined && count > total)
        issue(`${nodePath}.${field}`, 'Node storage exceeds declared storage');
      return count;
    });
    const viewBytes = getByteCount(counts, 'viewBytes', nodePath);
    if (
      viewBytes !== undefined &&
      residentBytes !== undefined &&
      transientBytes !== undefined &&
      viewBytes > residentBytes + transientBytes
    )
      issue(`${nodePath}.viewBytes`, 'Declared view bytes exceed node backing capacity');
  }
  const hasNoStorage = residentTotal === 0 && transientTotal === 0;
  for (const category of ['declaredTransfers', 'observedTransfers'] as const) {
    const value = accounting[category];
    if (value === undefined) continue;
    const transferPath = `${path}.${category}`;
    const counts = object(value, transferPath);
    for (const field of ['uploadBytes', 'readbackBytes'] as const) {
      const count = getByteCount(counts, field, transferPath);
      if (hasNoStorage && count !== undefined && count > 0)
        issue(
          `${transferPath}.${field}`,
          'Expected zero transfer bytes with zero declared storage'
        );
    }
  }
}

/** Checks sidecar schemas, run identity, graph references, timestamps, bytes and capture dimensions. */
export function validateGPUComputationSidecars(
  record: GPUComputationRecord,
  sidecars: {
    metrics?: readonly GPUComputationMetrics[];
    captures?: GPUComputationCaptures;
  }
): GPUComputationValidationReport {
  const validator = createValidator();
  const {issue} = validator;
  for (const [index, metrics] of (sidecars.metrics ?? []).entries()) {
    const path = `metrics[${index}]`;
    if (metrics.schema !== GPU_COMPUTATION_METRICS_SCHEMA)
      issue(`${path}.schema`, 'Unsupported metrics schema');
    if (metrics.runId !== record.runId) issue(`${path}.runId`, 'Run id does not match');
    if (metrics.executionId !== record.executionId)
      issue(
        `${path}.executionId`,
        'Execution id does not match (including missing legacy identity)'
      );
    const graph = record.graphs.find(candidate => candidate.id === metrics.graph);
    if (!graph) issue(`${path}.graph`, 'Unknown graph');
    const nodeIds = new Set(graph?.nodes.map(node => node.id));
    const {byteAccounting} = metrics;
    if (byteAccounting !== undefined)
      validateByteAccounting(byteAccounting, `${path}.byteAccounting`, nodeIds, validator);
    for (const [id, node] of Object.entries(metrics.nodes)) {
      const nodePath = `${path}.nodes[${JSON.stringify(id)}]`;
      if (!nodeIds.has(id)) issue(nodePath, 'Unknown node');
      if (!Number.isFinite(node.cpuEncodeMs) || node.cpuEncodeMs < 0)
        issue(
          `${nodePath}.cpuEncodeMs`,
          'Expected a finite nonnegative CPU encode duration in milliseconds'
        );
      if (
        node.gpuTimeMs !== undefined &&
        (typeof node.gpuTimeMs !== 'number' ||
          !Number.isFinite(node.gpuTimeMs) ||
          node.gpuTimeMs < 0)
      )
        issue(
          `${nodePath}.gpuTimeMs`,
          'Expected a finite nonnegative GPU duration in milliseconds'
        );
      for (const field of ['gpuBegin', 'gpuEnd'] as const) {
        if (node[field] !== undefined && !Number.isFinite(node[field]))
          issue(`${nodePath}.${field}`, 'Expected a finite GPU endpoint');
      }
      if (node.gpuBegin !== undefined && node.gpuEnd !== undefined && node.gpuEnd < node.gpuBegin)
        issue(`${nodePath}.gpuEnd`, 'GPU end precedes begin');
    }
  }
  const captures = sidecars.captures;
  if (captures) {
    if (captures.schema !== GPU_COMPUTATION_CAPTURES_SCHEMA)
      issue('captures.schema', 'Unsupported captures schema');
    if (captures.runId !== record.runId) issue('captures.runId', 'Run id does not match');
    if (captures.executionId !== record.executionId)
      issue(
        'captures.executionId',
        'Execution id does not match (including missing legacy identity)'
      );
    const captureIds = new Set<string>();
    for (const category of ['snapshots', 'stamps', 'replays'] as const) {
      captures[category].forEach((input, index) => {
        const path = `captures.${category}[${index}]`;
        const capture = snapshotCapture(input);
        if (captureIds.has(capture.id)) issue(`${path}.id`, 'Duplicate capture id across sidecar');
        captureIds.add(capture.id);
        const graphs =
          capture.graph === undefined
            ? record.graphs
            : record.graphs.filter(graph => graph.id === capture.graph);
        if (!graphs.length && capture.graph !== undefined) issue(`${path}.graph`, 'Unknown graph');
        if (
          capture.resource !== undefined &&
          !graphs.some(graph => graph.resources?.some(resource => resource.id === capture.resource))
        )
          issue(`${path}.resource`, 'Unknown resource');
        if (
          capture.afterNode !== undefined &&
          !graphs.some(graph => graph.nodes.some(node => node.id === capture.afterNode))
        )
          issue(`${path}.afterNode`, 'Unknown node');
        const candidates = getCaptureGraphCandidates(record, capture);
        if (candidates.length === 0)
          issue(`${path}.graph`, 'No graph contains all capture references');
        else if (capture.graph === undefined && candidates.length !== 1)
          issue(`${path}.graph`, 'Ambiguous capture references; supply an explicit graph');
        if (
          capture.keySpace !== undefined &&
          !record.axes.keySpaces.some(space => space.id === capture.keySpace)
        )
          issue(`${path}.keySpace`, 'Unknown key space');
        const geometry = capture.geometry;
        if (
          geometry &&
          'featureKeySpace' in geometry &&
          geometry.featureKeySpace !== undefined &&
          !record.axes.keySpaces.some(space => space.id === geometry.featureKeySpace)
        )
          issue(`${path}.geometry.featureKeySpace`, 'Unknown key space');
        for (const entry of getCaptureMetadataIssues(capture))
          issue(`${path}.${entry.field}`, entry.message);
        if (!['f32', 'u32', 'i32'].includes(capture.elementType))
          issue(`${path}.elementType`, 'Expected f32, u32 or i32');
        if (!isMatchingCaptureArray(capture.values, capture.elementType))
          for (let lane = 0; lane < capture.values.length; lane++) {
            const value = capture.values[lane];
            if (
              typeof value !== 'number' ||
              (capture.elementType !== 'f32' &&
                (!Number.isInteger(value) ||
                  value < (capture.elementType === 'u32' ? 0 : -2147483648) ||
                  value > (capture.elementType === 'u32' ? 4294967295 : 2147483647)))
            ) {
              issue(
                `${path}.values[${lane}]`,
                'Expected a numeric lane representable by elementType'
              );
              break;
            }
          }
        const components = capture.components === undefined ? 1 : capture.components;
        if (!Number.isInteger(components) || components <= 0)
          issue(`${path}.components`, 'Expected a positive integer');
        else if (capture.values.length % components !== 0)
          issue(`${path}.values`, 'Values must contain whole components');
      });
    }
  }
  return validator.report();
}

/** Resolves all local capture references to one graph without modifying either input.
 * Returns undefined for absent, contradictory or ambiguous graph identities.
 */
export function resolveGPUComputationCaptureGraph(
  record: GPUComputationRecord,
  capture: Pick<GPUComputationCapture, 'graph' | 'resource' | 'afterNode'>
): GPUComputationGraph | undefined {
  const candidates = getCaptureGraphCandidates(record, capture);
  return candidates.length === 1 ? candidates[0] : undefined;
}

function getCaptureGraphCandidates(
  record: GPUComputationRecord,
  capture: Pick<GPUComputationCapture, 'graph' | 'resource' | 'afterNode'>
): readonly GPUComputationGraph[] {
  return record.graphs.filter(
    graph =>
      (capture.graph === undefined || graph.id === capture.graph) &&
      (capture.resource === undefined ||
        graph.resources?.some(resource => resource.id === capture.resource)) &&
      (capture.afterNode === undefined || graph.nodes.some(node => node.id === capture.afterNode))
  );
}
