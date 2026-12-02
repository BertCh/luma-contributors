// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_COMPUTATION_RECORD_SCHEMA} from './computation-record-types';
import {hashGPUComputationText} from './hash-computation-text';
import {mergeGPUComputationSourceRefs} from './merge-computation-source';
import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../analysis-core/kernels/construction-snapshot';
import {snapshotEnumerableFields} from './snapshot-enumerable-fields';
import {
  getGPUComputationIdentityIssues,
  GPU_COMPUTATION_ADAPTER_FIELDS,
  isGPUComputationParameterMap
} from './computation-identity-validation';
import type {
  GPUComputationGraph,
  GPUComputationSourceRef,
  GPUComputationAdapter,
  GPUComputationAxes,
  GPUComputationFormulaRef,
  GPUDecisionRecord,
  GPUAnalysisChoice,
  GPUWorkflowRecord,
  GPUComputationRecord,
  GPUComputationAttributes
} from './computation-record-types';

// Bump when analysis correctness changes invalidate comparisons with earlier captures.
const DEFAULT_IMPLEMENTATION_REVISION = 'analysis-2026-12-01-release-1';
// Concrete integration target in dev-docs/release-package.md, not the accepted peer range.
// Update alongside computational dependency upgrades; callers may supply a custom build revision.
const DEFAULT_DEPENDENCY_REVISION = '@luma.gl/graph@10.0.0';

/** A graph, optionally accompanied by the sources returned by its description. */
export type GPUComputationGraphInput =
  | GPUComputationGraph
  | {
      graph: GPUComputationGraph;
      sources: readonly GPUComputationSourceRef[];
    };

/** Structure and identity used to assemble one computation record. */
export type CreateGPUComputationRecordProps = {
  id: string;
  adapter: GPUComputationAdapter;
  domains: readonly string[];
  graphs: readonly GPUComputationGraphInput[];
  axes?: Partial<GPUComputationAxes>;
  formulas?: readonly GPUComputationFormulaRef[];
  sources?: readonly GPUComputationSourceRef[];
  decisions?: readonly GPUDecisionRecord[];
  choices?: readonly GPUAnalysisChoice[];
  workflow?: GPUWorkflowRecord;
  runId?: string;
  /** Unique execution identity; defaults to a random UUID. Supply explicitly for fixtures. */
  executionId?: string;
  /** Per-frame parameter values included in deterministic run identity. */
  parameters?: GPUComputationAttributes;
  /** Implementation revision; defaults to `analysis-2026-12-01-release-1`. Change after correctness fixes. */
  implementationRevision?: string;
  /** Concrete computational dependency revision; defaults to `@luma.gl/graph@10.0.0`. */
  dependencyRevision?: string;
  createdAt?: string;
  datasetVersion?: string;
  seed?: string | number;
};

/** Assembles a record, deduplicating sources by id; conflicting retained text throws. */
export function createGPUComputationRecord(
  props: CreateGPUComputationRecordProps
): GPUComputationRecord {
  const identity = snapshotIdentityFields(props);
  const graphInputs = identity.graphs.map(input =>
    'graph' in input ? {graph: input.graph, sources: input.sources} : {graph: input}
  );
  const graphs = graphInputs.map(({graph}) => snapshotGraph(graph, true));
  const choices = snapshotChoices(identity.choices, true);
  const snapshot = {...identity, graphs, choices};
  validateIdentity(snapshot, snapshot.adapter);
  const {adapter, datasetVersion, seed, parameters, implementationRevision, dependencyRevision} =
    snapshot;
  const sources = new Map<string, GPUComputationSourceRef>();
  const addSource = (source: GPUComputationSourceRef): void => {
    const previous = sources.get(source.id);
    const merged = previous ? mergeGPUComputationSourceRefs(previous, source) : {...source};
    // A shared default cannot represent a node whose entry point was unknown.
    // Keep the shared default unknown and restate known node entry points below.
    if (previous && (previous.entryPoint === undefined || source.entryPoint === undefined))
      delete merged.entryPoint;
    sources.set(source.id, merged);
  };
  const sourceRefs = props.sources ?? [];
  sourceRefs.forEach(addSource);
  for (const input of graphInputs) input.sources?.forEach(addSource);
  // Node entry points are stored only where they differ from the shared source ref; restate them
  // against the merged ref, which may come from another graph's first node.
  graphInputs.forEach((input, graphIndex) => {
    const described = new Map((input.sources ?? sourceRefs).map(source => [source.id, source]));
    for (const node of graphs[graphIndex].nodes) {
      const own = node.source === undefined ? undefined : described.get(node.source);
      const merged = node.source === undefined ? undefined : sources.get(node.source);
      if (!own || !merged) continue;
      const entryPoint = node.entryPoint ?? own.entryPoint;
      if (entryPoint === undefined || entryPoint === merged.entryPoint) delete node.entryPoint;
      else node.entryPoint = entryPoint;
    }
  });
  return structuredClone<GPUComputationRecord>({
    schema: GPU_COMPUTATION_RECORD_SCHEMA,
    id: props.id,
    ...(datasetVersion !== undefined && {datasetVersion}),
    ...(seed !== undefined && {seed}),
    runId: props.runId ?? getRunIdFromSnapshot(snapshot),
    executionId: props.executionId ?? globalThis.crypto.randomUUID(),
    implementationRevision,
    dependencyRevision,
    ...(parameters !== undefined && {parameters}),
    createdAt: props.createdAt ?? new Date().toISOString(),
    adapter,
    domains: props.domains,
    graphs,
    axes: {
      axes: props.axes?.axes ?? [],
      keySpaces: props.axes?.keySpaces ?? [],
      relations: props.axes?.relations ?? []
    },
    refs: {formulas: props.formulas ?? [], sources: [...sources.values()]},
    decisions: props.decisions ?? [],
    choices,
    ...(props.workflow !== undefined && {workflow: props.workflow})
  });
}

type GPUComputationRunIdProps = {
  graphs: readonly GPUComputationGraph[];
  adapter: GPUComputationAdapter;
  datasetVersion?: string;
  seed?: string | number;
  parameters?: GPUComputationAttributes;
  implementationRevision?: string;
  /** Concrete computational dependency revision; defaults to `@luma.gl/graph@10.0.0`. */
  dependencyRevision?: string;
  choices?: readonly GPUAnalysisChoice[];
};

type GraphIdentity = {
  id: GPUComputationGraph['id'];
  nodes: readonly Pick<GPUComputationGraph['nodes'][number], 'id'>[];
};
type ChoiceIdentity = Pick<GPUAnalysisChoice, 'stage' | 'name' | 'value' | 'alternatives'>;

function snapshotGraph(graph: GPUComputationGraph, includeMetadata: true): GPUComputationGraph;
function snapshotGraph(graph: GPUComputationGraph, includeMetadata: false): GraphIdentity;
function snapshotGraph(graph: GPUComputationGraph, includeMetadata: boolean): GraphIdentity {
  const snapshot = includeMetadata
    ? snapshotEnumerableFields(graph, ['id', 'nodes'], {includeDeclaredData: true})
    : captureConstructionFields(graph, ['id', 'nodes']);
  return {
    ...snapshot,
    nodes: snapshot.nodes.map(node => {
      if (!node || typeof node !== 'object') return node;
      return includeMetadata
        ? snapshotEnumerableFields(node, ['id'], {includeDeclaredData: true})
        : captureConstructionFields(node, ['id']);
    })
  };
}

function snapshotChoices(
  choices: readonly GPUAnalysisChoice[] | undefined,
  includeMetadata: true
): readonly GPUAnalysisChoice[];
function snapshotChoices(
  choices: readonly GPUAnalysisChoice[] | undefined,
  includeMetadata: false
): readonly ChoiceIdentity[];
function snapshotChoices(
  choices: readonly GPUAnalysisChoice[] | undefined,
  includeMetadata: boolean
): readonly ChoiceIdentity[] {
  if (choices === undefined) return [];
  if (!Array.isArray(choices)) return choices; // Let identity validation report malformed inputs.
  return (choices as readonly GPUAnalysisChoice[]).map(choice => {
    if (!choice || typeof choice !== 'object') return choice;
    const snapshot = includeMetadata
      ? snapshotEnumerableFields(choice, ['stage', 'name', 'value', 'alternatives'], {
          includeDeclaredData: true
        })
      : captureConstructionFields(choice, ['stage', 'name', 'value', 'alternatives']);
    const {alternatives} = snapshot;
    return Array.isArray(alternatives) ? {...snapshot, alternatives: [...alternatives]} : snapshot;
  });
}

function snapshotIdentityFields<Graph extends GPUComputationGraphInput>(
  props: Omit<GPUComputationRunIdProps, 'graphs'> & {graphs: readonly Graph[]}
) {
  const {
    graphs,
    adapter,
    parameters,
    seed,
    choices,
    datasetVersion,
    implementationRevision,
    dependencyRevision
  } = props;
  const enumerableAdapterFields = Object.keys(adapter).filter(
    (field): field is (typeof GPU_COMPUTATION_ADAPTER_FIELDS)[number] =>
      GPU_COMPUTATION_ADAPTER_FIELDS.some(declaredField => declaredField === field)
  );
  const adapterFields = new Set([...enumerableAdapterFields, ...GPU_COMPUTATION_ADAPTER_FIELDS]);
  return {
    graphs,
    adapter: captureConstructionFieldSubset(adapter, [...adapterFields]) as GPUComputationAdapter,
    parameters: isGPUComputationParameterMap(parameters) ? {...parameters} : parameters,
    seed,
    choices,
    datasetVersion,
    implementationRevision:
      implementationRevision === undefined
        ? DEFAULT_IMPLEMENTATION_REVISION
        : implementationRevision,
    dependencyRevision:
      dependencyRevision === undefined ? DEFAULT_DEPENDENCY_REVISION : dependencyRevision
  };
}

/** Hashes ordered graph/node ids, adapter, parameters, choices, revision, dataset and seed. */
export function getGPUComputationRunId(props: GPUComputationRunIdProps): string {
  const identity = snapshotIdentityFields(props);
  const snapshot = {
    ...identity,
    graphs: identity.graphs.map(graph => snapshotGraph(graph, false)),
    choices: snapshotChoices(identity.choices, false)
  };
  validateIdentity(snapshot, snapshot.adapter);
  return getRunIdFromSnapshot(snapshot);
}

function getRunIdFromSnapshot(
  props: Omit<GPUComputationRunIdProps, 'graphs' | 'choices'> & {
    graphs: readonly GraphIdentity[];
    choices: readonly ChoiceIdentity[];
  }
): string {
  const {adapter} = props;
  return `run-${hashGPUComputationText(
    JSON.stringify([
      props.graphs.map(graph => [graph.id, graph.nodes.map(node => node.id)]),
      [
        adapter.backend,
        adapter.variant ?? null,
        adapter.vendor ?? null,
        adapter.architecture ?? null,
        adapter.description ?? null
      ],
      props.datasetVersion ?? null,
      props.seed ?? null,
      props.implementationRevision,
      props.dependencyRevision,
      Object.entries(props.parameters ?? {}).sort(([first], [second]) =>
        first < second ? -1 : first > second ? 1 : 0
      ),
      props.choices.map(choice => [choice.stage, choice.name, choice.value])
    ])
  )}`;
}

function validateIdentity(...inputs: Parameters<typeof getGPUComputationIdentityIssues>): void {
  const issue = getGPUComputationIdentityIssues(...inputs)[0];
  if (issue) throw new Error(`computation-record ${issue.path}: ${issue.message}`);
}

/** Reads the DeviceInfo vendor, architecture (falling back to GPU family), and renderer. */
export function getGPUComputationAdapter(
  device: {
    type: string;
    info: {vendor?: string; renderer?: string; gpu?: string; gpuArchitecture?: string};
  },
  variant?: string
): GPUComputationAdapter {
  const architecture = device.info.gpuArchitecture ?? device.info.gpu;
  return {
    backend: device.type,
    ...(device.info.vendor !== undefined && {vendor: device.info.vendor}),
    ...(architecture !== undefined && {architecture}),
    ...(device.info.renderer !== undefined && {description: device.info.renderer}),
    ...(variant !== undefined && {variant})
  };
}
