// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {assert} from '@luma.gl/core/api';
import type {
  CoordinatorWriter,
  KeySpaceId,
  LinkHeat,
  SelectionClause,
  SelectionResolution,
  ViewCoupling
} from '../types';
import {KeyRelationGraph, type KeyMappingResult, type KeyRelation} from './key-relations';
import type {
  GPUSelectionMaskResolutionResult,
  GPUSelectionMaskResolver
} from './mask-resolution/mask-resolution-types';
import {CPUSelectionBackend, type SelectionBackend} from './selection-backend';

/** Single-valued navigation variables stored independently of selection sets. */
export type CoordinatorParams = Record<string, string | number | boolean>;

/** Synchronous notifications; writer switches precede their changes. */
export type CoordinatorEvent =
  | {
      type: 'param';
      name: string;
      value: unknown;
      writer: CoordinatorWriter;
      origin?: string;
      heat: LinkHeat;
    }
  | {
      type: 'selection';
      selectionId: string;
      writer: CoordinatorWriter;
      origin?: string;
      heat: LinkHeat;
    }
  | {type: 'writer'; writer: CoordinatorWriter}
  | {type: 'coupling'; viewId: string; coupling: ViewCoupling}
  | {type: 'mapping'}
  | {type: 'record'; runId: string};

/** A labelled semantic action, excluding transient previews. */
export type CoordinatorAction = {
  sequence: number;
  label: string;
  writer: CoordinatorWriter;
  kind: 'param' | 'clause' | 'clear' | 'resolution' | 'record';
  time: number;
};

/** Ownership and attribution of one change; ifWriter guards delayed gestures. */
export type CoordinatorChangeOptions = {
  writer?: CoordinatorWriter;
  ifWriter?: CoordinatorWriter;
  origin?: string;
  heat?: LinkHeat;
  label?: string;
};

/** An empty selection is distinct from an active selection of zero keys. */
export type SelectionResolutionResult = KeyMappingResult | {status: 'empty'};

/** Destination row count and optional client view whose own clause is excluded. */
export type SelectionResolutionOptions = {viewId?: string; keyCount: number};

/** Mark coverage and an explicit count of selected keys that this view cannot show. */
export type HighlightResult =
  | {status: 'ok'; marks: Map<number, {covered: number; total: number}>; offView: {count: number}}
  | Exclude<SelectionResolutionResult, {status: 'ok'}>;

type KeySpaceMetadata = {
  keyCount?: number;
  fieldValues?: (field: string) => ArrayLike<number> | undefined;
};

/** Coordinates client-specific selections and navigation across linked views. */
export class LadderCoordinator {
  readonly id: string;
  private relations: KeyRelationGraph;
  private retainedRelations = new Map<
    string,
    {base?: KeyRelation; owners: Map<symbol, KeyRelation>}
  >();
  private retainedKeySpaces = new Map<
    KeySpaceId,
    {base?: KeySpaceMetadata; owners: Map<symbol, KeySpaceMetadata>}
  >();
  private backends: SelectionBackend[];
  private readonly maskBackend?: GPUSelectionMaskResolver;
  private now: () => number;
  private decoupleThresholdMs: number;
  private params = new Map<string, unknown>();
  private selections = new Map<
    string,
    {resolution: SelectionResolution; clauses: SelectionClause[]}
  >();
  private keySpaces = new Map<KeySpaceId, KeySpaceMetadata>();
  private writer: CoordinatorWriter = 'narrative';
  private listeners = new Set<{listener: (event: CoordinatorEvent) => void; viewId?: string}>();
  private couplings = new Map<string, ViewCoupling>();
  private staleViews = new Set<string>();
  private previews = new Set<string>();
  private actions: CoordinatorAction[] = [];
  private sequence = 0;
  private destroyed = false;

  constructor(
    props: {
      id?: string;
      relations?: KeyRelationGraph;
      backends?: SelectionBackend[];
      /** Borrowed resident resolver. Its owner handles GPU resource destruction. */
      maskBackend?: GPUSelectionMaskResolver;
      now?: () => number;
      decoupleThresholdMs?: number;
    } = {}
  ) {
    this.id = props.id ?? 'ladder';
    this.relations = props.relations ?? new KeyRelationGraph();
    this.backends = props.backends ?? [new CPUSelectionBackend()];
    this.maskBackend = props.maskBackend;
    this.now = props.now ?? Date.now;
    this.decoupleThresholdMs = props.decoupleThresholdMs ?? 100;
    this.defineSelection('hover', 'single');
    this.defineSelection('selection', 'single');
    this.defineSelection('filter', 'intersect');
  }

  /**
   * Adds declared key-space relations (from a record) to the page's relation graph, so clauses in
   * one key space link into views of another. Replaces the unowned relation with this id;
   * retained relations take precedence until their last owner releases them.
   */
  addRelations(relations: Iterable<KeyRelation>): void {
    this.assertAvailable();
    let changed = false;
    for (const relation of relations) {
      const retained = this.retainedRelations.get(relation.id);
      if (retained) retained.base = relation;
      else {
        this.relations.add(relation);
        changed = true;
      }
    }
    if (changed) this.emit({type: 'mapping'});
  }

  /** Removes unowned relations by id, preserving relations still retained by a mounted lens. */
  removeRelations(relationIds: Iterable<string>): void {
    this.assertAvailable();
    let changed = false;
    for (const relationId of relationIds) {
      const retained = this.retainedRelations.get(relationId);
      if (retained) retained.base = undefined;
      else {
        this.relations.remove(relationId);
        changed = true;
      }
    }
    if (changed) this.emit({type: 'mapping'});
  }

  /**
   * Retains a mounted lens's relations and returns an idempotent release handle. For a shared id,
   * the most recently retained mapping is active; releasing it restores a surviving owner's
   * mapping. Source-domain metadata shares the same ownership and precedence. The last release
   * restores unowned mappings/metadata. Effective changes notify subscribers once, after both
   * relations and domain metadata have been restored.
   */
  retainRelations(
    relations: Iterable<KeyRelation>,
    keySpaces: Iterable<KeySpaceMetadata & {id: KeySpaceId}> = []
  ): () => void {
    this.assertAvailable();
    const owner = Symbol('relation owner');
    const relationIds = new Set<string>();
    const keySpaceIds = new Set<KeySpaceId>();
    const existing = new Map(this.relations.list().map(relation => [relation.id, relation]));
    for (const relation of relations) {
      const retained = this.retainedRelations.get(relation.id) ?? {
        base: existing.get(relation.id),
        owners: new Map<symbol, KeyRelation>()
      };
      retained.owners.set(owner, relation);
      this.retainedRelations.set(relation.id, retained);
      this.relations.add(relation);
      relationIds.add(relation.id);
    }
    for (const {id, ...metadata} of keySpaces) {
      const retained = this.retainedKeySpaces.get(id) ?? {
        base: this.keySpaces.get(id),
        owners: new Map<symbol, KeySpaceMetadata>()
      };
      retained.owners.set(owner, metadata);
      this.retainedKeySpaces.set(id, retained);
      this.keySpaces.set(id, metadata);
      keySpaceIds.add(id);
    }
    if (relationIds.size || keySpaceIds.size) this.emit({type: 'mapping'});
    let released = false;
    return () => {
      if (released || this.destroyed) return;
      released = true;
      let changed = false;
      for (const relationId of relationIds) {
        const retained = this.retainedRelations.get(relationId)!;
        changed ||= [...retained.owners.keys()].at(-1) === owner;
        retained.owners.delete(owner);
        const remaining = [...retained.owners.values()].at(-1) ?? retained.base;
        if (remaining) this.relations.add(remaining);
        else this.relations.remove(relationId);
        if (!retained.owners.size) this.retainedRelations.delete(relationId);
      }
      for (const keySpaceId of keySpaceIds) {
        const retained = this.retainedKeySpaces.get(keySpaceId)!;
        changed ||= [...retained.owners.keys()].at(-1) === owner;
        retained.owners.delete(owner);
        const remaining = [...retained.owners.values()].at(-1) ?? retained.base;
        if (remaining) this.keySpaces.set(keySpaceId, remaining);
        else this.keySpaces.delete(keySpaceId);
        if (!retained.owners.size) this.retainedKeySpaces.delete(keySpaceId);
      }
      if (changed) this.emit({type: 'mapping'});
    };
  }

  /** Supplies unowned source-domain metadata; a retained owner's metadata takes precedence. */
  registerKeySpace(
    keySpace: KeySpaceId,
    keyCount: number,
    fieldValues?: (field: string) => ArrayLike<number> | undefined
  ): void {
    this.assertAvailable();
    const metadata = {keyCount, fieldValues};
    const retained = this.retainedKeySpaces.get(keySpace);
    if (retained) retained.base = metadata;
    else {
      this.keySpaces.set(keySpace, metadata);
      this.emit({type: 'mapping'});
    }
  }

  /** Reads a navigation variable. */
  getParam(name: string): unknown {
    return this.params.get(name);
  }

  /** Writes a navigation variable, returning false if a gesture no longer owns the store. */
  setParam(name: string, value: unknown, options: CoordinatorChangeOptions = {}): boolean {
    if (!this.acceptWriter(options)) return false;
    this.previews.delete(name);
    this.params.set(name, value);
    this.recordAction('param', options.label ?? `Set ${name}`);
    this.emitChange({
      type: 'param',
      name,
      value,
      writer: this.writer,
      origin: options.origin,
      heat: options.heat ?? 'warm'
    });
    return true;
  }

  /** Defines how source clauses combine. Updates preserve clauses and notify on resolution changes. */
  defineSelection(selectionId: string, resolution: SelectionResolution): void {
    this.assertAvailable();
    const selection = this.selections.get(selectionId);
    if (!selection) {
      this.selections.set(selectionId, {resolution, clauses: []});
      return;
    }
    if (selection.resolution === resolution) return;

    selection.resolution = resolution;
    this.recordAction('resolution', `Set ${selectionId} resolution to ${resolution}`);
    this.emitChange({type: 'selection', selectionId, writer: this.writer, heat: 'hot'});
  }

  /** Replaces a source's clause and makes it the most recent for single resolution. */
  addClause(
    selectionId: string,
    clause: SelectionClause,
    options: CoordinatorChangeOptions = {}
  ): boolean {
    if (!this.acceptWriter(options)) return false;
    const selection = this.getSelection(selectionId);
    selection.clauses = [
      ...selection.clauses.filter(previous => previous.source !== clause.source),
      cloneClause(clause)
    ];
    this.recordAction('clause', options.label ?? clause.label);
    this.emitChange({
      type: 'selection',
      selectionId,
      writer: this.writer,
      origin: options.origin,
      heat: options.heat ?? 'hot'
    });
    return true;
  }

  /** Clears one source, or every clause of this selection. */
  clearClauses(
    selectionId: string,
    source?: string,
    options: CoordinatorChangeOptions = {}
  ): boolean {
    if (!this.acceptWriter(options)) return false;
    const selection = this.getSelection(selectionId);
    selection.clauses =
      source === undefined ? [] : selection.clauses.filter(clause => clause.source !== source);
    this.recordAction(
      'clear',
      options.label ?? `Clear ${selectionId}${source === undefined ? '' : ` from ${source}`}`
    );
    this.emitChange({
      type: 'selection',
      selectionId,
      writer: this.writer,
      origin: options.origin,
      heat: options.heat ?? 'hot'
    });
    return true;
  }

  /** Returns a detached snapshot so clauses cannot change without an event. */
  getClauses(selectionId: string): readonly SelectionClause[] {
    return this.getSelection(selectionId).clauses.map(cloneClause);
  }

  /** Resolves applicable clauses, excluding a view's own source before composition. */
  resolve(
    selectionId: string,
    keySpace: KeySpaceId,
    options: SelectionResolutionOptions
  ): SelectionResolutionResult {
    this.assertAvailable();
    const {selection, clauses} = this.getApplicableClauses(selectionId, options.viewId);
    if (!clauses.length) return {status: 'empty'};
    let result: Set<number> | undefined;
    for (const clause of clauses) {
      const metadata = this.keySpaces.get(clause.keySpace);
      const keyCount =
        metadata?.keyCount ?? (clause.keySpace === keySpace ? options.keyCount : undefined);
      let keys: Set<number> | 'unknown';
      if (keyCount === undefined && clause.predicate.kind === 'keys') {
        // Explicit keys need no guessed source-domain extent; only small sets are CPU-owned.
        const backend = this.backends.find(candidate =>
          candidate.accepts(
            clause.keySpace,
            clause.predicate.kind === 'keys' ? clause.predicate.keys.length : 0
          )
        );
        keys = backend instanceof CPUSelectionBackend ? new Set(clause.predicate.keys) : 'unknown';
      } else {
        const backend =
          keyCount === undefined
            ? undefined
            : this.backends.find(candidate => candidate.accepts(clause.keySpace, keyCount));
        keys =
          backend instanceof CPUSelectionBackend && keyCount !== undefined
            ? backend.evaluate(clause, keyCount, metadata?.fieldValues)
            : 'unknown';
      }
      if (keys === 'unknown')
        return {status: 'unknown', reason: `CPU selection data unavailable for ${clause.keySpace}`};
      const mapped = this.relations.mapKeys(keys, clause.keySpace, keySpace);
      if (mapped.status !== 'ok') return mapped;
      if (!result) result = mapped.keys;
      else if (selection.resolution === 'union') for (const key of mapped.keys) result.add(key);
      else result = new Set([...result].filter(key => mapped.keys.has(key)));
    }
    return {status: 'ok', keys: result ?? new Set()};
  }

  /** Resolves the same applicable clauses into persistent GPU storage without reading keys. */
  resolveMask(
    selectionId: string,
    keySpace: KeySpaceId,
    options: SelectionResolutionOptions
  ): GPUSelectionMaskResolutionResult {
    this.assertAvailable();
    const {selection, clauses} = this.getApplicableClauses(selectionId, options.viewId);
    if (!clauses.length) return {status: 'empty'};
    if (!this.maskBackend) return {status: 'unknown', reason: 'GPU selection backend unavailable'};
    const targetKeyCount = this.keySpaces.get(keySpace)?.keyCount;
    if (targetKeyCount !== undefined && targetKeyCount !== options.keyCount) {
      return {
        status: 'unknown',
        reason: `GPU selection keyCount for "${keySpace}" must match its registered count ${targetKeyCount}`
      };
    }
    return this.maskBackend.resolveSelectionMask({
      selectionId,
      keySpace,
      viewId: options.viewId,
      keyCount: options.keyCount,
      resolution: selection.resolution,
      clauses: clauses.map(clause => ({
        clause: cloneClause(clause),
        keyCount: this.keySpaces.get(clause.keySpace)?.keyCount,
        path: this.relations.findPath(clause.keySpace, keySpace)?.map(({relation, direction}) => {
          const [from, to] =
            direction === 'forward' ? [relation.from, relation.to] : [relation.to, relation.from];
          return {
            relation,
            from,
            to,
            fromKeyCount: this.keySpaces.get(from)?.keyCount,
            toKeyCount: this.keySpaces.get(to)?.keyCount,
            unavailableReason: relation.available
              ? undefined
              : (relation.reason ?? `Relation ${relation.id} was not captured`)
          };
        })
      }))
    });
  }

  /** Highlights the image of selected keys, retaining partial coverage and off-view counts. */
  highlight(
    selectionId: string,
    view: {
      viewId: string;
      keySpace: KeySpaceId;
      keyCount: number;
      markRelation?: KeyRelation;
      visibleKeys?: ReadonlySet<number> | readonly number[];
    }
  ): HighlightResult {
    const resolved = this.resolve(selectionId, view.keySpace, view);
    if (resolved.status !== 'ok') return resolved;
    const relation = view.markRelation;
    if (relation && relation.from !== view.keySpace) return {status: 'unlinked'};
    if (relation && !relation.available)
      return {
        status: 'unknown',
        reason: relation.reason ?? `Relation ${relation.id} was not captured`
      };
    const visibleKeys = view.visibleKeys === undefined ? undefined : new Set(view.visibleKeys);
    const marks = new Map<number, {covered: number; total: number}>();
    const issue = relation?.getCoverageIssue?.(resolved.keys, 'forward');
    if (issue) return {status: 'unknown', reason: issue};
    let offViewCount = 0;
    for (const key of resolved.keys) {
      if (visibleKeys && !visibleKeys.has(key)) {
        offViewCount++;
        continue;
      }
      const image = relation
        ? relation.forward([key])
        : new Set(key >= 0 && key < view.keyCount ? [key] : []);
      const inverseIssue = relation?.getCoverageIssue?.(image, 'inverse');
      if (inverseIssue) return {status: 'unknown', reason: inverseIssue};
      if (!image.size) offViewCount++;
      for (const mark of image) {
        const coverage = marks.get(mark) ?? {
          covered: 0,
          total: relation ? (relation.preimageSize?.(mark) ?? relation.inverse([mark]).size) : 1
        };
        coverage.covered++;
        marks.set(mark, coverage);
      }
    }
    return {status: 'ok', marks, offView: {count: offViewCount}};
  }

  /**
   * Adds the preimage of picked marks as a key clause owned by the view.
   * Returns the accepted clause, or `undefined` when `ifWriter` no longer matches the current writer.
   */
  pick(
    selectionId: string,
    view: {viewId: string; keySpace: KeySpaceId; markRelation?: KeyRelation},
    markKeys: readonly number[],
    options: CoordinatorChangeOptions & {additive?: boolean} = {}
  ): SelectionClause | undefined {
    this.assertAvailable();
    // Discard a delayed gesture before validating its relation, so a stale pick cannot throw.
    if (options.ifWriter !== undefined && options.ifWriter !== this.writer) return undefined;
    const relation = view.markRelation;
    // A pick cannot claim keys from an uncaptured relation or a different domain.
    assert(!relation || (relation.available && relation.from === view.keySpace));
    const issue = relation?.getCoverageIssue?.(new Set(markKeys), 'inverse');
    if (issue) throw new Error(`Cannot pick through incomplete relation: ${issue}`);
    const keys = relation ? relation.inverse(markKeys) : new Set(markKeys);
    if (options.additive) {
      const previous = this.getClauses(selectionId).find(
        clause => clause.source === view.viewId && clause.keySpace === view.keySpace
      );
      if (previous?.predicate.kind === 'keys')
        for (const key of previous.predicate.keys) keys.add(key);
    }
    const clause: SelectionClause = {
      source: view.viewId,
      keySpace: view.keySpace,
      predicate: {kind: 'keys', keys: [...keys]},
      label: options.label ?? `Pick ${markKeys.join(', ')}`
    };
    const accepted = this.addClause(selectionId, clause, {
      ...options,
      origin: options.origin ?? view.viewId
    });
    return accepted ? clause : undefined;
  }

  /** Reads the current gesture owner. */
  getWriter(): CoordinatorWriter {
    return this.writer;
  }

  /** Switches gesture owner and emits the switch before any subsequent change. */
  setWriter(writer: CoordinatorWriter): void {
    this.assertAvailable();
    if (this.writer === writer) return;
    this.writer = writer;
    this.emit({type: 'writer', writer});
  }

  /** Subscribes without echoing changes back to their originating view. */
  subscribe(
    listener: (event: CoordinatorEvent) => void,
    options: {viewId?: string} = {}
  ): () => void {
    this.assertAvailable();
    const subscription = {listener, viewId: options.viewId};
    this.listeners.add(subscription);
    return () => {
      this.listeners.delete(subscription);
    };
  }

  /** Marks dependent views stale until a new record arrives. */
  markStale(viewIds: readonly string[]): void {
    this.assertAvailable();
    for (const viewId of viewIds) {
      this.staleViews.add(viewId);
      if (this.getCoupling(viewId) !== 'decoupled') this.setCoupling(viewId, 'stale');
    }
  }

  /** Installs the new record and clears stale state, retaining explicit decoupling. */
  setRecord(runId: string): void {
    this.assertAvailable();
    this.staleViews.clear();
    for (const [viewId, coupling] of this.couplings)
      if (coupling === 'stale') this.setCoupling(viewId, 'linked');
    this.recordAction('record', `Record ${runId}`);
    this.emit({type: 'record', runId});
  }

  /** Decouples slow hot updates; fast reports do not silently relink a decoupled view. */
  reportUpdate(viewId: string, durationMs: number): ViewCoupling {
    this.assertAvailable();
    if (durationMs > this.decoupleThresholdMs) this.setCoupling(viewId, 'decoupled');
    else if (!this.couplings.has(viewId)) this.couplings.set(viewId, 'linked');
    return this.getCoupling(viewId);
  }

  /** Reads a view's coupling status. */
  getCoupling(viewId: string): ViewCoupling {
    return this.couplings.get(viewId) ?? 'linked';
  }

  /** Relinks after an explicit update request; stale evidence still requires a new record. */
  requestUpdate(viewId: string): void {
    this.assertAvailable();
    this.setCoupling(viewId, this.staleViews.has(viewId) ? 'stale' : 'linked');
  }

  /** Publishes a hot preview without adding an action-log entry. */
  previewParam(name: string, value: unknown, options: CoordinatorChangeOptions = {}): boolean {
    if (!this.acceptWriter(options)) return false;
    this.params.set(name, value);
    this.previews.add(name);
    this.emitChange({
      type: 'param',
      name,
      value,
      writer: this.writer,
      origin: options.origin,
      heat: 'hot'
    });
    return true;
  }

  /** Commits the most recent preview as one warm semantic action. */
  commitParam(name: string, options: CoordinatorChangeOptions = {}): boolean {
    if (!this.previews.has(name)) return false;
    return this.setParam(name, this.params.get(name), {...options, heat: 'warm'});
  }

  /** Returns a detached snapshot of the last 500 semantic actions. */
  getActionLog(): readonly CoordinatorAction[] {
    return this.actions.map(action => ({...action}));
  }

  /** Releases subscriptions and CPU state. */
  destroy(): void {
    for (const [relationId, retained] of this.retainedRelations) {
      if (retained.base) this.relations.add(retained.base);
      else this.relations.remove(relationId);
    }
    this.retainedRelations.clear();
    this.retainedKeySpaces.clear();
    this.listeners.clear();
    this.params.clear();
    this.selections.clear();
    this.keySpaces.clear();
    this.couplings.clear();
    this.staleViews.clear();
    this.previews.clear();
    this.actions = [];
    this.destroyed = true;
  }

  private assertAvailable(): void {
    // Destroyed coordinators cannot participate in later gestures.
    assert(!this.destroyed);
  }

  private getSelection(selectionId: string) {
    const selection = this.selections.get(selectionId);
    // Custom selections must declare their resolution before use.
    assert(selection);
    return selection;
  }

  private getApplicableClauses(selectionId: string, viewId?: string) {
    const selection = this.getSelection(selectionId);
    const applicable = selection.clauses.filter(
      clause =>
        clause.source !== viewId &&
        (!clause.clients || viewId === undefined || clause.clients.includes(viewId))
    );
    return {
      selection,
      clauses: selection.resolution === 'single' ? applicable.slice(-1) : applicable
    };
  }

  private acceptWriter(options: CoordinatorChangeOptions): boolean {
    this.assertAvailable();
    if (options.ifWriter !== undefined && options.ifWriter !== this.writer) return false;
    if (options.writer !== undefined) this.setWriter(options.writer);
    return true;
  }

  private recordAction(kind: CoordinatorAction['kind'], label: string): void {
    this.actions.push({
      sequence: ++this.sequence,
      kind,
      label,
      writer: this.writer,
      time: this.now()
    });
    if (this.actions.length > 500) this.actions.shift();
  }

  private emitChange(event: Extract<CoordinatorEvent, {type: 'param' | 'selection'}>): void {
    if (event.heat === 'warm') {
      const dependentViews = new Set(this.couplings.keys());
      for (const {viewId} of this.listeners) if (viewId !== undefined) dependentViews.add(viewId);
      if (event.origin !== undefined) dependentViews.delete(event.origin);
      this.markStale([...dependentViews]);
    }
    this.emit(event);
  }

  private setCoupling(viewId: string, coupling: ViewCoupling): void {
    if (this.getCoupling(viewId) === coupling) return;
    this.couplings.set(viewId, coupling);
    this.emit({type: 'coupling', viewId, coupling});
  }

  private emit(event: CoordinatorEvent): void {
    for (const {listener, viewId} of [...this.listeners]) {
      if ('origin' in event && event.origin !== undefined && event.origin === viewId) continue;
      listener(event);
    }
  }
}

const pageCoordinators = new Map<string, LadderCoordinator>();

/** Shares one coordinator per bind name in this JavaScript realm. */
export function getPageCoordinator(bindName: string): LadderCoordinator {
  let coordinator = pageCoordinators.get(bindName);
  if (!coordinator) {
    coordinator = new LadderCoordinator({id: bindName});
    pageCoordinators.set(bindName, coordinator);
  }
  return coordinator;
}

/** Destroys shared coordinators and resets the realm cache for tests. */
export function resetPageCoordinators(): void {
  for (const coordinator of pageCoordinators.values()) coordinator.destroy();
  pageCoordinators.clear();
}

function cloneClause(clause: SelectionClause): SelectionClause {
  const predicate = clause.predicate;
  return {
    ...clause,
    clients: clause.clients && [...clause.clients],
    predicate:
      predicate.kind === 'keys'
        ? {...predicate, keys: [...predicate.keys]}
        : predicate.kind === 'range'
          ? {...predicate, range: [...predicate.range]}
          : {...predicate}
  };
}
