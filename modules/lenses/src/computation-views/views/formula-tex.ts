// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveGPUComputationCaptureGraph,
  type GPUComputationCapture,
  type GPUComputationFormulaSymbol
} from '@luma-contributors/analysis/computation-record';
import type {LensRecord} from '../registry/view-registration';
import type {MarkProvenance} from '../types';
import {getAllCaptures, getCaptureProvenance, getCaptureValue} from './record-queries';
import {isUnknownCaptureValue} from './capture-missing-values';

/** Pass to KaTeX's `macros` option to retain symbol ids as HTML data attributes. */
export const FORMULA_TEX_MACROS: Readonly<Record<string, string>> = {
  '\\term': '\\htmlData{term=#1}{#2}'
};

/** KaTeX `trust` callback permitting only the class and data commands used by formula chips. */
export function isTrustedFormulaCommand(context: {command: string}): boolean {
  return context.command === '\\htmlClass' || context.command === '\\htmlData';
}

function readGroup(tex: string, start: number): {body: string; end: number} | undefined {
  if (tex[start] !== '{') return undefined;
  let depth = 1;
  for (let index = start + 1; index < tex.length; index++) {
    if (tex[index] === '\\') {
      index++;
    } else if (tex[index] === '{') {
      depth++;
    } else if (tex[index] === '}' && --depth === 0) {
      return {body: tex.slice(start + 1, index), end: index + 1};
    }
  }
  return undefined;
}

/** Lists tagged terms, including nested terms, with half-open offsets into the original TeX. */
export function listTexTerms(
  tex: string
): Array<{symbolId: string; body: string; start: number; end: number}> {
  const terms: ReturnType<typeof listTexTerms> = [];
  for (let start = 0; start < tex.length; start++) {
    if (tex[start] !== '\\') continue;
    if (!tex.startsWith('\\term{', start)) {
      start++;
      continue;
    }
    const identifier = readGroup(tex, start + 5);
    const body = identifier && readGroup(tex, identifier.end);
    if (!identifier || !body) continue;
    terms.push({symbolId: identifier.body, body: body.body, start, end: body.end});
    for (const nested of listTexTerms(body.body)) {
      terms.push({
        ...nested,
        start: nested.start + identifier.end + 1,
        end: nested.end + identifier.end + 1
      });
    }
    start = body.end - 1;
  }
  return terms;
}

function transformTerms(tex: string, values?: ReadonlyMap<string, string>): string {
  let output = '';
  let offset = 0;
  for (const term of listTexTerms(tex)) {
    if (term.start < offset) continue;
    const body = values?.get(term.symbolId) ?? transformTerms(term.body, values);
    output += tex.slice(offset, term.start) + (values ? `\\term{${term.symbolId}}{${body}}` : body);
    offset = term.end;
  }
  return output + tex.slice(offset);
}

/**
 * TeX for a substituted readback value. Outputs print bare; every other role is parenthesised so
 * juxtaposed products (`a x` → `(2)(3)`) and negative values stay unambiguous in the worked
 * example. Non-finite values print as words, never as a number.
 */
export function formatTexValue(value: number, role: GPUComputationFormulaSymbol['role']): string {
  const text = Number.isNaN(value)
    ? '\\text{NaN}'
    : !Number.isFinite(value)
      ? value > 0
        ? '\\infty'
        : '-\\infty'
      : Number.isInteger(value)
        ? String(value)
        : String(Number(value.toPrecision(6)));
  return role === 'output' ? text : `\\left(${text}\\right)`;
}

/** Substitutes term bodies while retaining wrappers for interactive symbol binding. */
export function substituteTexTerms(tex: string, values: ReadonlyMap<string, string>): string {
  return transformTerms(tex, values);
}

/** Removes term wrappers recursively for hosts without macro support. */
export function stripTexTerms(tex: string): string {
  return transformTerms(tex);
}

/** Resolves a declared symbol against graph resources and retained shader identifiers. */
export function resolveSymbolBinding(
  record: LensRecord,
  symbol: GPUComputationFormulaSymbol
):
  | {status: 'bound'; kind: 'resource' | 'wgsl' | 'scalar'; target: string; nodeIds: string[]}
  | {status: 'unbound'}
  | {status: 'unknown'; reason: string} {
  const binding = symbol.binding;
  if (!binding) return {status: 'unbound'};
  const kind = binding.startsWith('resource:')
    ? 'resource'
    : binding.startsWith('wgsl:')
      ? 'wgsl'
      : 'scalar';
  const target = kind === 'scalar' ? binding : binding.slice(binding.indexOf(':') + 1);
  const nodeIds: string[] = [];
  const sourceIds = new Set(
    kind === 'wgsl'
      ? record.refs.sources
          .filter(source => source.text?.match(/[A-Za-z_][A-Za-z_0-9]*/g)?.includes(target))
          .map(source => source.id)
      : []
  );
  let exists = kind === 'scalar' || sourceIds.size > 0;
  for (const graph of record.graphs) {
    if (kind === 'resource' && graph.resources?.some(resource => resource.id === target))
      exists = true;
    for (const node of graph.nodes) {
      const matches =
        kind === 'resource'
          ? node.reads.includes(target) || node.writes.includes(target)
          : kind === 'wgsl' &&
            (node.bindings?.some(candidate => candidate.name === target) ||
              (node.source !== undefined && sourceIds.has(node.source)));
      if (matches) {
        exists = true;
        nodeIds.push(`${graph.id}:${node.id}`);
      }
    }
  }
  return exists
    ? {status: 'bound', kind, target, nodeIds}
    : {status: 'unknown', reason: `${kind} ${target} not found in this record`};
}

/** Resolves a named output capture. An explicit undefined iteration selects the unnumbered frame. */
export function resolveFormulaOutputCapture(
  record: LensRecord,
  name: string,
  scope?: {graph?: string; iteration?: number}
) {
  const candidates = getAllCaptures(record).flatMap(capture => {
    if (capture.name !== name || capture.role !== 'output') return [];
    const graph = resolveGPUComputationCaptureGraph(record, capture);
    return graph && (scope?.graph === undefined || graph.id === scope.graph)
      ? [{capture, graph}]
      : [];
  });
  if (candidates.length === 0) return undefined;
  const [first] = candidates;
  if (
    scope?.graph === undefined &&
    candidates.some(
      ({graph, capture}) =>
        graph.id !== first.graph.id ||
        capture.resource !== first.capture.resource ||
        (capture.resource === undefined && capture.afterNode !== first.capture.afterNode)
    )
  )
    return undefined;

  const frame =
    scope && 'iteration' in scope
      ? (scope.iteration ?? Infinity)
      : Math.max(...candidates.map(({capture}) => capture.iteration ?? Infinity));
  const exact = candidates.filter(({capture}) => (capture.iteration ?? Infinity) === frame);
  const applicable = exact.length
    ? exact
    : candidates.filter(({capture}) => capture.iteration === undefined);
  return applicable.length === 1 ? applicable[0] : undefined;
}

/** Reads a previously resolved capture and preserves its provenance. */
export function getCapturedSymbolValue(
  record: LensRecord,
  capture: GPUComputationCapture,
  entity: number
) {
  const value = getCaptureValue(capture, entity);
  return value === undefined || isUnknownCaptureValue(record, capture, value, entity)
    ? undefined
    : {value, provenance: getCaptureProvenance(capture), captureId: capture.id};
}

/** Read a symbol only in one graph and applicable frame; ambiguous bindings stay unavailable. */
export function getSymbolValueAt(
  record: LensRecord,
  symbol: GPUComputationFormulaSymbol,
  entity: number,
  scope?: {graph: string; iteration?: number}
): {value: number; provenance: MarkProvenance; captureId: string} | undefined {
  if (symbol.binding?.startsWith('capture:')) {
    const resolved = resolveFormulaOutputCapture(
      record,
      symbol.binding.slice('capture:'.length),
      scope
    );
    return resolved && getCapturedSymbolValue(record, resolved.capture, entity);
  }
  const captures = getAllCaptures(record);
  const resource = symbol.binding?.startsWith('resource:') ? symbol.binding.slice(9) : undefined;
  const resourceCaptures = resource
    ? captures.filter(capture => capture.resource === resource)
    : [];
  let candidates = resourceCaptures.length
    ? resourceCaptures
    : captures.filter(capture => capture.name === symbol.id);
  const graphs = new Set(
    candidates.map(candidate => resolveGPUComputationCaptureGraph(record, candidate)?.id)
  );
  const graph = scope?.graph ?? (graphs.size === 1 ? [...graphs][0] : undefined);
  if (!graph) return undefined;
  candidates = candidates.filter(
    candidate => resolveGPUComputationCaptureGraph(record, candidate)?.id === graph
  );
  if (scope) {
    const exact = candidates.filter(candidate => candidate.iteration === scope.iteration);
    candidates = exact.length
      ? exact
      : candidates.filter(candidate => candidate.iteration === undefined);
  } else {
    const latest = Math.max(...candidates.map(candidate => candidate.iteration ?? Infinity));
    candidates = candidates.filter(candidate => (candidate.iteration ?? Infinity) === latest);
  }
  const capture = candidates.length === 1 ? candidates[0] : undefined;
  return capture && getCapturedSymbolValue(record, capture, entity);
}
