// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAnalysisDataKindRecord,
  getGPUAnalysisNextOperators,
  getGPUAnalysisPortSuccessors,
  queryGPUAnalysisOperators,
  resolveGPUAnalysisOperatorKinds,
  type GPUAnalysisOperatorIdentity,
  type GPUAnalysisPortSuccessor,
  type GPUSpatialAnalysisDataKind
} from '@luma-contributors/analysis/catalog';
import {
  checkContributorContract,
  getContributorSignature,
  type ContributorContract,
  type ContributorDraft
} from '../workbench/draft';

export type PipelinePlanLink = {kind: GPUSpatialAnalysisDataKind} | {output: string; input: string};
export type PipelinePlanStage = {
  operator: GPUAnalysisOperatorIdentity;
  /** A handoff from the immediately preceding stage. Omit for independent inputs. */
  via?: PipelinePlanLink;
  draft?: ContributorDraft;
};
export type PipelinePlan = {version: 1; stages: readonly PipelinePlanStage[]};

export const MAX_PLAN_BYTES = 2 * 1024 * 1024;
const MAX_PLAN_STAGES = 128;
const MAX_DRAFT_FIELDS = 128;
const MAX_PLAN_DRAFT_FIELDS = 4096;
const MAX_DRAFT_TEXT_LENGTH = 4096;
const MAX_PLAN_DRAFT_TEXT_LENGTH = 256 * 1024;

function key(identity: GPUAnalysisOperatorIdentity) {
  return identity.package + ':' + identity.exportName;
}

export function label(kind: GPUSpatialAnalysisDataKind) {
  return getGPUAnalysisDataKindRecord(kind).label;
}

export const catalog = queryGPUAnalysisOperators({includeHelpers: true})
  .map(operator => {
    const {inputs, outputs} = resolveGPUAnalysisOperatorKinds(operator);
    const identity = {package: operator.package, exportName: operator.exportName};
    const family = operator.package.split('/').at(-1)!;
    const search = [
      operator.exportName,
      family,
      operator.summary,
      operator.primaryCapability,
      ...operator.tags,
      ...inputs,
      ...outputs,
      ...inputs.map(label),
      ...outputs.map(label)
    ]
      .join(' ')
      .toLowerCase();
    return {identity, family, operator, inputs, outputs, search, key: key(identity)};
  })
  .sort(
    (left, right) =>
      Number(left.operator.role === 'helper') - Number(right.operator.role === 'helper') ||
      left.identity.exportName.localeCompare(right.identity.exportName)
  );

type Entry = (typeof catalog)[number];
const entries = new Map(catalog.map(entry => [entry.key, entry]));

export type Connection = {port: GPUAnalysisPortSuccessor} | {kind: GPUSpatialAnalysisDataKind};
export type Choice = {entry: Entry; connection?: Connection};
export type Stage = Choice & {draft?: ContributorDraft};

// Use the same successor index for the picker and the parser, including helper exclusions.
const consumers = new Map<GPUSpatialAnalysisDataKind, Set<string>>();
function successors(kind: GPUSpatialAnalysisDataKind) {
  let names = consumers.get(kind);
  if (!names) {
    names = new Set(getGPUAnalysisNextOperators(kind).map(key));
    consumers.set(kind, names);
  }
  return names;
}

export function suggestions(producer: Entry): Choice[] {
  const audit = getGPUAnalysisPortSuccessors(producer.identity);
  const choices: Choice[] = [];
  if (audit.status === 'audited') {
    for (const port of audit.candidates) {
      const entry = entries.get(key(port.consumer));
      if (entry) choices.push({entry, connection: {port}});
    }
  }
  for (const kind of producer.outputs) {
    for (const consumer of successors(kind)) {
      const entry = entries.get(consumer);
      if (entry) choices.push({entry, connection: {kind}});
    }
  }
  return choices;
}

export function connectionKey(connection: Connection) {
  return JSON.stringify(via(connection));
}

export function describe(connection: Connection) {
  if ('kind' in connection) return 'Type · ' + label(connection.kind);
  const {producerPort, consumerPort} = connection.port;
  return 'Audited · ' + producerPort.name + ' → ' + consumerPort.name;
}

export function filterChoices(choices: Choice[], search: string, input: string, output: string) {
  const words = search.trim().toLowerCase().split(/\s+/);
  return choices.filter(
    ({entry, connection}) =>
      (!input || entry.inputs.some(kind => kind === input)) &&
      (!output || entry.outputs.some(kind => kind === output)) &&
      words.every(
        word =>
          entry.search.includes(word) ||
          (connection && describe(connection).toLowerCase().includes(word))
      )
  );
}

// Removing the producer breaks the next edge, even if the new neighbours share a kind.
export function removeStage<T extends Stage>(stages: T[], index: number): T[] {
  return stages
    .filter((_, position) => position !== index)
    .map((stage, position) => (position === index ? {...stage, connection: undefined} : stage));
}

// A link belongs to a particular pair of rows, even when the same operator occurs twice.
export function moveStage(stages: Stage[], from: number, to: number): Stage[] {
  const order = stages.map((_, index) => index);
  order.splice(to, 0, ...order.splice(from, 1));
  return order.map((original, index) =>
    order[index - 1] === original - 1
      ? stages[original]
      : {...stages[original], connection: undefined}
  );
}

function via(connection: Connection): PipelinePlanLink {
  if ('kind' in connection) return {kind: connection.kind};
  return {output: connection.port.producerPort.name, input: connection.port.consumerPort.name};
}

function copyDraft(draft: ContributorDraft): ContributorDraft {
  return {
    operator: {...draft.operator},
    overload: draft.overload,
    values: {...draft.values},
    bindings: {...draft.bindings},
    missing: [...draft.missing]
  };
}

export function toPlan(stages: readonly Stage[]): PipelinePlan {
  checkStageCount(stages.length);
  const budget = {fields: 0, text: 0};
  return {
    version: 1,
    stages: stages.map(({entry, connection, draft}) => {
      if (draft) checkDraftSize(draft.values, draft.bindings, draft.missing, budget);
      return {
        operator: {...entry.identity},
        ...(connection && {via: via(connection)}),
        ...(draft && {draft: copyDraft(draft)})
      };
    })
  };
}

export function exportPlan(stages: Stage[]) {
  return JSON.stringify(toPlan(stages), null, 2);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === null || prototype === Object.prototype;
}

function matches(value: unknown, expected: object) {
  return (
    isRecord(value) &&
    Object.keys(value).length === Object.keys(expected).length &&
    Object.entries(expected).every(
      ([name, item]) => Object.hasOwn(value, name) && value[name] === item
    )
  );
}

function isName(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

export function checkPlanByteLength(length: number) {
  if (length > MAX_PLAN_BYTES) throw new Error('Pipeline plan exceeds 2 MiB.');
}

function checkStageCount(length: number) {
  if (length > MAX_PLAN_STAGES) {
    throw new Error(`Pipeline plan can contain up to ${MAX_PLAN_STAGES} stages.`);
  }
}

function checkDraftSize(
  values: Record<string, unknown>,
  bindings: Record<string, unknown>,
  missing: unknown[],
  budget: {fields: number; text: number}
) {
  let draftFields = 0;
  function countFields(count: number) {
    draftFields += count;
    budget.fields += count;
    if (draftFields > MAX_DRAFT_FIELDS) {
      throw new Error(`Each stage draft can contain up to ${MAX_DRAFT_FIELDS} entries.`);
    }
    if (budget.fields > MAX_PLAN_DRAFT_FIELDS) {
      throw new Error(`Pipeline plan can contain up to ${MAX_PLAN_DRAFT_FIELDS} draft entries.`);
    }
  }
  function countText(value: unknown) {
    if (typeof value !== 'string') return;
    if (value.length > MAX_DRAFT_TEXT_LENGTH) {
      throw new Error(
        `Draft names and text can contain up to ${MAX_DRAFT_TEXT_LENGTH} characters.`
      );
    }
    budget.text += value.length;
    if (budget.text > MAX_PLAN_DRAFT_TEXT_LENGTH) {
      throw new Error(`Pipeline plan exceeds ${MAX_PLAN_DRAFT_TEXT_LENGTH} draft text characters.`);
    }
  }
  countFields(missing.length);
  for (const name of missing) countText(name);
  for (const group of [values, bindings]) {
    for (const name in group) {
      if (!Object.hasOwn(group, name)) continue;
      countFields(1);
      countText(name);
      countText(group[name]);
    }
  }
}

function isDraft(
  value: unknown,
  identity: GPUAnalysisOperatorIdentity,
  budget: {fields: number; text: number}
): value is ContributorDraft {
  if (!isRecord(value) || !matches(value['operator'], identity)) return false;
  const {overload, values, bindings, missing} = value;
  if (!isRecord(values) || !isRecord(bindings) || !Array.isArray(missing)) return false;
  checkDraftSize(values, bindings, missing, budget);
  return (
    Object.keys(value).length === 5 &&
    typeof overload === 'number' &&
    Number.isSafeInteger(overload) &&
    overload >= 0 &&
    Object.entries(values).every(
      ([name, item]) =>
        isName(name) &&
        (typeof item === 'string' || typeof item === 'boolean' || Number.isFinite(item))
    ) &&
    Object.entries(bindings).every(
      ([name, item]) =>
        isName(name) && !Object.hasOwn(values, name) && isName(item) && item === item.trim()
    ) &&
    Array.from(missing).every(isName) &&
    new Set(missing).size === missing.length
  );
}

export function connectionsBetween(producer: Entry, consumer: Entry): Connection[] {
  const connections: Connection[] = [];
  const audit = getGPUAnalysisPortSuccessors(producer.identity);
  if (audit.status === 'audited') {
    for (const port of audit.candidates) {
      if (key(port.consumer) === consumer.key) connections.push({port});
    }
  }
  for (const kind of producer.outputs) {
    if (successors(kind).has(consumer.key)) connections.push({kind});
  }
  return connections;
}

/** Enumerate the legal wire values, with named ports first. Never auto-select a link. */
export function getPipelineConnections(
  producer: GPUAnalysisOperatorIdentity,
  consumer: GPUAnalysisOperatorIdentity
): PipelinePlanLink[] {
  const source = entries.get(key(producer));
  const target = entries.get(key(consumer));
  if (!source || !target) throw new Error('Unknown pipeline operator.');
  return connectionsBetween(source, target).map(via);
}

// Exchange only names and draft data. Rebuild all port requirements from the current catalog.
export function importPlan(input: unknown): Stage[] {
  if (typeof input === 'string') {
    checkPlanByteLength(input.length);
    checkPlanByteLength(new TextEncoder().encode(input).byteLength);
  }
  const plan: unknown = typeof input === 'string' ? JSON.parse(input) : input;
  if (!isRecord(plan) || plan['version'] !== 1 || !Array.isArray(plan['stages'])) {
    throw new Error('Choose a version 1 pipeline plan.');
  }
  checkStageCount(plan['stages'].length);
  const budget = {fields: 0, text: 0};
  const stages: Stage[] = [];
  for (const item of plan['stages'] as unknown[]) {
    const position = 'Stage ' + (stages.length + 1);
    if (!isRecord(item)) throw new Error(position + ' must be an object.');
    const unknown = Object.keys(item).find(name => !['operator', 'via', 'draft'].includes(name));
    if (unknown !== undefined)
      throw new Error(position + ' has an unknown property “' + unknown.slice(0, 100) + '”.');
    const identity = item['operator'];
    const entry =
      isRecord(identity) &&
      typeof identity['package'] === 'string' &&
      typeof identity['exportName'] === 'string' &&
      identity['package'].length <= MAX_DRAFT_TEXT_LENGTH &&
      identity['exportName'].length <= MAX_DRAFT_TEXT_LENGTH &&
      entries.get(identity['package'] + ':' + identity['exportName']);
    if (!entry || !matches(identity, entry.identity))
      throw new Error(position + ' has an unknown operator.');
    const draft: unknown = item['draft'];
    if (draft !== undefined && !isDraft(draft, entry.identity, budget)) {
      throw new Error(
        position +
          ' has an invalid draft. Check the operator, signature index, scalar values, binding names and missing fields.'
      );
    }
    let connection: Connection | undefined;
    if (item['via'] !== undefined) {
      const previous = stages.at(-1);
      connection =
        previous &&
        connectionsBetween(previous.entry, entry).find(candidate =>
          matches(item['via'], via(candidate))
        );
      if (!connection) throw new Error(position + ' has an invalid connection.');
    }
    stages.push({entry, connection, draft: draft && copyDraft(draft)});
  }
  return stages;
}

/** Validate JSON or an in-memory plan and return a detached version 1 document. */
export function parsePipelinePlan(input: unknown): PipelinePlan {
  return toPlan(importPlan(input));
}

export type PipelinePlanIssue = {
  stageIndex: number;
  code:
    | 'unconnected'
    | 'kind-only'
    | 'companions'
    | 'conditions'
    | 'unchecked-draft'
    | 'invalid-draft'
    | 'missing-input'
    | 'unknown-binding';
  message: string;
};

export type PipelineInspectionOptions = {
  /** Return the current signatures, if known. */
  getContracts?: (
    operator: GPUAnalysisOperatorIdentity
  ) => readonly ContributorContract[] | undefined;
  /** Omit to collect binding names without checking availability. */
  bindingNames?: readonly string[];
};

export function inspectStages(stages: readonly Stage[], options: PipelineInspectionOptions) {
  const available = options.bindingNames && new Set(options.bindingNames);
  const bindings: {stageIndex: number; field: string; name: string}[] = [];
  const resolved = stages.map(({entry, connection, draft}, stageIndex) => {
    const issues: PipelinePlanIssue[] = [];
    function report(code: PipelinePlanIssue['code'], message: string) {
      issues.push({stageIndex, code, message});
    }
    if (!connection && stageIndex > 0)
      report('unconnected', 'Supply inputs separately or choose a link.');
    if (connection && 'kind' in connection) {
      report(
        'kind-only',
        'Verify ' + label(connection.kind) + ' quantities, layout and coordinates.'
      );
    }
    if (connection && 'port' in connection) {
      const {requiredCompanions, unresolvedConditions} = connection.port;
      if (requiredCompanions.length) {
        report(
          'companions',
          'Check additional inputs · ' + requiredCompanions.map(item => item.name).join(', ')
        );
      }
      if (unresolvedConditions.length) report('conditions', 'Review the named port conditions.');
    }
    const contracts = options.getContracts?.(entry.identity);
    const signature = contracts && getContributorSignature(entry.identity, contracts, draft);
    let missing: string[];
    if (draft && contracts?.length && !contracts[draft.overload]) {
      report('invalid-draft', 'Signature ' + (draft.overload + 1) + ' is unavailable.');
      missing = [];
    } else if (!signature) {
      report('unchecked-draft', 'Input signature not checked. No declared inputs are available.');
      missing = draft?.missing ?? [];
    } else {
      const {contract, unchecked} = signature;
      for (const message of unchecked) report('unchecked-draft', message);
      if (draft) {
        const checked = checkContributorContract(draft, contract);
        for (const error of checked.errors) report('invalid-draft', error);
        missing = checked.missing;
      } else {
        missing = contract.props.filter(field => !field.optional).map(field => field.name);
      }
    }
    if (missing.length) report('missing-input', 'Missing inputs · ' + missing.join(', '));
    for (const [field, name] of Object.entries(draft?.bindings ?? {})) {
      bindings.push({stageIndex, field, name});
      if (available && !available.has(name))
        report('unknown-binding', field + ' needs binding “' + name + '”.');
    }
    return {
      operator: entry.operator,
      inputs: entry.inputs,
      outputs: entry.outputs,
      connection,
      draft: draft && {...draft, missing},
      missing,
      issues
    };
  });
  return {stages: resolved, bindings, issues: resolved.flatMap(stage => stage.issues)};
}

export type PipelinePlanInspection = ReturnType<typeof inspectStages>;

/** Resolve against current catalog metadata. No imports of implementations or device access. */
export function inspectPipelinePlan(
  input: unknown,
  options: PipelineInspectionOptions = {}
): PipelinePlanInspection {
  return inspectStages(importPlan(input), options);
}
