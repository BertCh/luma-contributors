// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis';
import {
  acceptsParameterValue,
  getParameterValueDomain,
  type ContributorParameter
} from './parameter-controls';
import type {ContributorFrame, ContributorPresentation} from './workbench';
import {captureSettings} from './workbench-tools';

const MAX_NOTEBOOK_BYTES = 8 * 1024 * 1024;
const MAX_NOTEBOOK_RUNS = 256;
const MAX_NOTEBOOK_TEXT_LENGTH = 512 * 1024;

export function checkNotebookByteLength(length: number) {
  if (length > MAX_NOTEBOOK_BYTES) throw new Error('Choose a notebook of at most 8 MiB.');
}

function checkNotebookTextBytes(text: string) {
  checkNotebookByteLength(text.length);
  checkNotebookByteLength(new TextEncoder().encode(text).length);
}

export function checkNotebookLimits(bookmarks: readonly unknown[]) {
  if (bookmarks.length > MAX_NOTEBOOK_RUNS) {
    throw new Error(`A notebook can contain up to ${MAX_NOTEBOOK_RUNS} runs.`);
  }
  let textLength = 0;
  for (const bookmark of bookmarks) {
    if (!isRecord(bookmark)) continue;
    for (const field of ['id', 'name', 'notes', 'readout', 'savedAt', 'title']) {
      const text = bookmark[field];
      if (typeof text === 'string') textLength += text.length;
    }
    if (textLength > MAX_NOTEBOOK_TEXT_LENGTH) {
      throw new Error(`Notebook run details exceed ${MAX_NOTEBOOK_TEXT_LENGTH} text code units.`);
    }
  }
}

/** A settings record and the scene's displayed text, with no GPU resources or user data bindings. */
export type ContributorBookmark = {
  /** Stable run identity. Legacy records without it acquire one when imported. */
  id?: string;
  name: string;
  notes: string;
  savedAt: string;
  operator: GPUAnalysisOperatorIdentity;
  title: string;
  scene?: {id: string; seed: number};
  parameters: readonly ContributorParameter[];
  values: Readonly<Record<string, number>>;
  readout?: string;
};

const instanceIds = new WeakMap<ContributorBookmark, string>();

function createBookmarkId() {
  return globalThis.crypto.getRandomValues(new Uint32Array(4)).join('-');
}

/** Distinguish legacy records and duplicate IDs supplied by a controlled host. */
export function getBookmarkInstanceId(bookmark: ContributorBookmark) {
  let id = instanceIds.get(bookmark);
  if (!id) {
    id = createBookmarkId();
    instanceIds.set(bookmark, id);
  }
  return id;
}

export function getBookmarkId(bookmark: ContributorBookmark) {
  return bookmark.id || getBookmarkInstanceId(bookmark);
}

export type NotebookEntry = {
  operator: GPUAnalysisOperatorIdentity;
  presentation?: ContributorPresentation;
};

function operatorKey(operator: unknown) {
  if (!isRecord(operator)) return undefined;
  const {package: packageName, exportName} = operator;
  return typeof packageName === 'string' && typeof exportName === 'string'
    ? JSON.stringify([packageName, exportName])
    : undefined;
}

export function indexNotebookEntries(entries: readonly NotebookEntry[]) {
  const index = new Map<string, NotebookEntry[]>();
  for (const entry of entries) {
    if (!entry.presentation?.renderLive) continue;
    const key = operatorKey(entry.operator);
    if (key === undefined) continue;
    const candidates = index.get(key);
    if (candidates) candidates.push(entry);
    else index.set(key, [entry]);
  }
  return index;
}

export function findNotebookEntry(value: unknown, index: ReturnType<typeof indexNotebookEntries>) {
  const key = isRecord(value) ? operatorKey(value['operator']) : undefined;
  return key === undefined ? undefined : index.get(key)?.find(entry => matchesScene(value, entry));
}

function copyParameters(presentation: ContributorPresentation) {
  return (presentation.parameters ?? []).map(parameter => {
    const {id, label, min, max, step, default: initial, unit, options} = parameter;
    return {
      id,
      label,
      min,
      max,
      step,
      default: initial,
      valueDomain: options?.length ? undefined : getParameterValueDomain(parameter),
      unit,
      options: options?.slice()
    };
  });
}

export function captureBookmark(
  {operator, presentation}: NotebookEntry,
  frame: ContributorFrame,
  name: string
): ContributorBookmark {
  if (!presentation?.renderLive || !frame.ready) throw new Error('Wait for a live example.');
  const parameters = copyParameters(presentation);
  const values = captureSettings(parameters, frame.values);
  const invalid = parameters.find(
    parameter => !acceptsParameterValue(parameter, values[parameter.id])
  );
  if (invalid)
    throw new Error(`Cannot save run. ${invalid.label} is outside the example's control contract.`);
  return {
    id: createBookmarkId(),
    name,
    notes: '',
    savedAt: new Date().toISOString(),
    operator: {package: operator.package, exportName: operator.exportName},
    title: presentation.title,
    scene: presentation.scene && {...presentation.scene},
    parameters,
    values,
    readout: frame.readout
  };
}

export function serializeContributorNotebook(bookmarks: readonly ContributorBookmark[]) {
  checkNotebookLimits(bookmarks);
  const text = JSON.stringify({type: 'luma-contributor-notebook', version: 1, bookmarks}, null, 2);
  checkNotebookTextBytes(text);
  return text;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Match the complete control contract. Never resolve modules, URLs or callbacks from a file. */
export function matchesScene(value: unknown, {operator, presentation}: NotebookEntry) {
  if (!isRecord(value) || !presentation?.renderLive) return false;
  const identity = value['operator'];
  const scene = value['scene'];
  if (
    !isRecord(identity) ||
    identity['package'] !== operator.package ||
    identity['exportName'] !== operator.exportName ||
    (presentation.scene
      ? !isRecord(scene) ||
        scene['id'] !== presentation.scene.id ||
        scene['seed'] !== presentation.scene.seed
      : scene !== undefined)
  )
    return false;
  const parameters = presentation.parameters ?? [];
  const saved = value['parameters'];
  const values = value['values'];
  return (
    Array.isArray(saved) &&
    saved.length === parameters.length &&
    isRecord(values) &&
    Object.keys(values).length === parameters.length &&
    parameters.every((parameter, index) => {
      const control: unknown = saved[index];
      const setting = values[parameter.id];
      const options = isRecord(control) ? control['options'] : undefined;
      return (
        isRecord(control) &&
        (['id', 'label', 'min', 'max', 'step', 'default', 'unit'] as const).every(
          key => control[key] === parameter[key]
        ) &&
        (parameter.options === undefined
          ? options === undefined
          : Array.isArray(options) &&
            options.length === parameter.options.length &&
            parameter.options.every((option, index) => option === options[index])) &&
        (control['valueDomain'] === undefined ||
          (!parameter.options?.length &&
            control['valueDomain'] === getParameterValueDomain(parameter))) &&
        Object.hasOwn(values, parameter.id) &&
        acceptsParameterValue(parameter, setting)
      );
    })
  );
}

export function parseContributorNotebook(
  text: string,
  entries: readonly NotebookEntry[],
  existing: readonly ContributorBookmark[] = []
): ContributorBookmark[] {
  checkNotebookTextBytes(text);
  const file: unknown = JSON.parse(text);
  if (
    !isRecord(file) ||
    file['type'] !== 'luma-contributor-notebook' ||
    file['version'] !== 1 ||
    !Array.isArray(file['bookmarks']) ||
    file['bookmarks'].length === 0
  ) {
    throw new Error('Choose a version 1 contributor notebook with saved runs.');
  }
  checkNotebookLimits(file['bookmarks']);
  const entryIndex = indexNotebookEntries(entries);
  const usedIds = new Set(existing.map(getBookmarkId));
  return file['bookmarks'].map((saved: unknown, index: number) => {
    const entry = findNotebookEntry(saved, entryIndex);
    if (!isRecord(saved) || !entry?.presentation)
      throw new Error('Run ' + (index + 1) + ' has unknown or incompatible example settings.');
    const name = saved['name'];
    const notes = saved['notes'];
    const savedAt = saved['savedAt'];
    const readout = saved['readout'];
    if (
      typeof name !== 'string' ||
      typeof notes !== 'string' ||
      typeof savedAt !== 'string' ||
      !Number.isFinite(Date.parse(savedAt)) ||
      (readout !== undefined && typeof readout !== 'string')
    ) {
      throw new Error('Invalid details for run ' + (index + 1) + '.');
    }
    // Rebuild the record from the local catalog. Only validated numbers and text survive.
    const {operator, presentation} = entry;
    const parameters = copyParameters(presentation);
    const savedId = saved['id'];
    const id =
      typeof savedId === 'string' && savedId && !usedIds.has(savedId)
        ? savedId
        : createBookmarkId();
    usedIds.add(id);
    return {
      id,
      name,
      notes,
      savedAt,
      readout,
      operator: {package: operator.package, exportName: operator.exportName},
      title: presentation.title,
      scene: presentation.scene && {...presentation.scene},
      parameters,
      values: captureSettings(parameters, saved['values'] as Record<string, number>)
    };
  });
}
