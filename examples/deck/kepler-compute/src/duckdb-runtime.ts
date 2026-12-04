// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {
  createKeplerDuckDBExecutor,
  type KeplerArrowDataset,
  type KeplerComputeSession,
  type KeplerDatasetReference,
  type KeplerDatasetLease,
  type KeplerDatasetSnapshot,
  type KeplerDuckDBConnection,
  type KeplerDuckDBResult,
  type KeplerMemoryReservation
} from '@luma-contributors/kepler';

import {materializeResidentRows} from './resident-materialization';
import {
  foldResidentSqlIdentifier,
  getResidentSqlRelations,
  registerResidentSqlActiveSource
} from './resident-sql-relations';

export const DEFAULT_DUCKDB_SQL = `SELECT category, CAST(AVG(value) AS FLOAT) AS value,
  CAST(COUNT(*) AS INTEGER) AS count
FROM observations GROUP BY category ORDER BY category`;

export type OwnedDuckDBConnection = KeplerDuckDBConnection & {destroy(): Promise<void>};
type DuckDBSqlConnection = OwnedDuckDBConnection & {
  getTableNames(sql: string): Promise<readonly string[]>;
};
export type DuckDBConnectionFactory = () => Promise<DuckDBSqlConnection>;
export type DuckDBRuntimeStatus = 'disabled' | 'starting' | 'ready' | 'busy' | 'closed';
type DuckDBRelationSnapshot = Readonly<KeplerDatasetReference & {name: string}>;
/** Borrowed CPU Arrow result. Revalidate this identity before publishing an asynchronous preview. */
export type DuckDBResultSnapshot = {
  readonly generation: number;
  readonly source: Readonly<KeplerDatasetReference>;
  readonly relations: readonly DuckDBRelationSnapshot[];
  readonly table: arrow.Table;
  readonly sql: string;
};

/** Optional CPU SQL complement. Every Arrow exchange and GPU upload is an explicit operation. */
export class DuckDBRuntime {
  private readonly session: KeplerComputeSession;
  private readonly source: KeplerDatasetLease<KeplerArrowDataset>;
  private readonly releaseActiveSource: () => void;
  private readonly factory: DuckDBConnectionFactory;
  private connection?: DuckDBSqlConnection;
  private executor?: ReturnType<typeof createKeplerDuckDBExecutor>;
  private result?: KeplerDuckDBResult;
  private resultSnapshot?: DuckDBResultSnapshot;
  private generation = 0;
  private resultReservation?: KeplerMemoryReservation;
  private imported?: KeplerDatasetSnapshot<KeplerArrowDataset>;
  private pending?: Promise<unknown>;
  private listeners = new Set<() => void>();
  private closed = false;
  private destruction?: Promise<void>;
  private currentStatus: DuckDBRuntimeStatus = 'disabled';
  private currentError = '';
  private registered = false;
  private readonly registeredRelations = new Map<string, DuckDBRelationSnapshot>();
  private sourceArrowBytes = 0;
  private resultArrowBytes = 0;
  private uploadedBytes = 0;
  private uploads = 0;

  constructor(props: {
    session: KeplerComputeSession;
    datasetId: string;
    createConnection?: DuckDBConnectionFactory;
  }) {
    this.session = props.session;
    this.source = props.session.registry.acquireDataset<KeplerArrowDataset>(props.datasetId);
    this.releaseActiveSource = registerResidentSqlActiveSource(this.session, {
      datasetId: this.source.dataset.id,
      revision: this.source.dataset.revision
    });
    this.factory = props.createConnection ?? createBrowserDuckDBConnection;
  }

  get status(): DuckDBRuntimeStatus {
    return this.currentStatus;
  }
  get error(): string {
    return this.currentError;
  }
  get sourceRegistered(): boolean {
    return this.registered;
  }
  get sourceRevision(): number {
    return this.source.dataset.revision;
  }
  get resultInfo() {
    return (
      this.currentResult &&
      this.result && {
        generation: this.generation,
        rowCount: this.result.rowCount,
        columns: this.result.columns
      }
    );
  }
  /** Reading CPU Arrow never normalizes or uploads it. */
  get resultArrowTable(): arrow.Table | undefined {
    return this.currentResult?.table;
  }
  get resultGeneration(): number {
    return this.generation;
  }
  get currentResult(): DuckDBResultSnapshot | undefined {
    return this.resultSnapshot && this.isResultCurrent(this.resultSnapshot)
      ? this.resultSnapshot
      : undefined;
  }
  isResultCurrent(result: DuckDBResultSnapshot): boolean {
    return (
      !this.pending &&
      this.resultSnapshot === result &&
      this.isSourceCurrent() &&
      !this.findStaleRelation(result.relations)
    );
  }
  get importedDataset() {
    return this.currentResult ? this.imported : undefined;
  }
  get statistics() {
    return {
      ...this.executor?.statistics,
      sourceArrowBytes: this.sourceArrowBytes,
      resultArrowBytes: this.resultArrowBytes,
      uploadedBytes: this.uploadedBytes,
      uploads: this.uploads,
      retainedResultBytes: this.resultReservation?.byteLength ?? 0
    };
  }
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  initialize(): Promise<void> {
    return this.perform(async () => {
      if (this.connection) return;
      this.currentStatus = 'starting';
      this.notify();
      const connection = await this.factory();
      if (this.closed) {
        await connection.destroy();
        return;
      }
      this.connection = connection;
      this.executor = createKeplerDuckDBExecutor(connection);
    });
  }

  /** Registers retained CPU Arrow, never reads GPU buffers or automatically mirrors filters. */
  registerSource(): Promise<void> {
    return this.perform(async () => {
      this.assertSourceCurrent();
      if (!this.executor) throw new Error('Enable DuckDB first');
      if (this.registered) return;
      const source = this.source.dataset;
      const relations = getResidentSqlRelations(this.session);
      const name =
        relations.get('observations')?.dataset === source
          ? 'observations'
          : foldResidentSqlIdentifier(source.id);
      const relation = relations.get(name);
      if (relation?.dataset === source) await this.registerRelation(name, relation.name, source);
      this.registered = true;
    });
  }

  /**
   * Installs the same bindings as GPU SQL, including Arrow-only sources.
   * An already installed name must keep both its dataset identity and its revision.
   */
  private async registerReferencedRelations(
    sql: string
  ): Promise<readonly DuckDBRelationSnapshot[]> {
    let names: readonly string[];
    try {
      names = await this.connection!.getTableNames(sql);
    } catch {
      // DuckDB cannot statically bind some table functions, including computed query_table names.
      // Any installed relation could be used when the original statement runs.
      names = [...this.registeredRelations.keys()];
    }
    if (this.closed) return [];
    this.assertSourceCurrent();
    const relations = getResidentSqlRelations(this.session);
    const referenced: DuckDBRelationSnapshot[] = [];
    for (const name of new Set(names.map(foldResidentSqlIdentifier))) {
      const relation = relations.get(name);
      const registered = this.registeredRelations.get(name);
      if (registered) {
        if (!matchesRelation(registered, relation?.dataset)) throw staleRelation(name);
        referenced.push(registered);
      } else if (relation) {
        referenced.push(await this.registerRelation(name, relation.name, relation.dataset));
      }
    }
    return Object.freeze(referenced);
  }

  private findStaleRelation(
    bindings: readonly DuckDBRelationSnapshot[]
  ): DuckDBRelationSnapshot | undefined {
    if (!bindings.length) return undefined;
    const relations = getResidentSqlRelations(this.session);
    return bindings.find(
      binding => !matchesRelation(binding, relations.get(binding.name)?.dataset)
    );
  }

  private assertRelationsCurrent(bindings: readonly DuckDBRelationSnapshot[]): void {
    const stale = this.findStaleRelation(bindings);
    if (stale) throw staleRelation(stale.name);
  }

  private async registerRelation(
    name: string,
    registrationName: string,
    dataset: KeplerDatasetSnapshot<KeplerArrowDataset>
  ): Promise<DuckDBRelationSnapshot> {
    const assertDatasetCurrent = () => {
      this.assertSourceCurrent();
      if (this.session.registry.getDataset(dataset.id) !== dataset)
        throw new Error(`DuckDB source ${name} is stale or unavailable`);
    };
    assertDatasetCurrent();
    if (dataset.value.resident) {
      const fields = new Set(dataset.value.source.schema.fields.map(field => field.name));
      const missingSpans = Object.keys(dataset.value.timeSpanColumns ?? {}).filter(
        column => !fields.has(column)
      );
      if (missingSpans.length) {
        throw new Error(
          `DuckDB cannot register lazy relation "${registrationName}": its Arrow schema omits retained time spans ${JSON.stringify(missingSpans)}`
        );
      }
    }
    // Page resident output into its accounted Arrow view before handing over the record batches.
    await materializeResidentRows(dataset.value, undefined, {assertCurrent: assertDatasetCurrent});
    assertDatasetCurrent();
    if (getResidentSqlRelations(this.session).get(name)?.dataset !== dataset)
      throw new Error(`DuckDB source ${name} is stale or unavailable`);
    const transferBytes = arrow.tableToIPC(dataset.value.source, 'stream').byteLength;
    const binding = Object.freeze({
      name,
      datasetId: dataset.id,
      revision: dataset.revision
    });
    await this.executor!.registerArrowResult(registrationName, dataset.value.source, binding);
    this.registeredRelations.set(name, binding);
    this.sourceArrowBytes += transferBytes;
    this.assertSourceCurrent();
    this.assertRelationsCurrent([binding]);
    return binding;
  }

  runSql(sql: string): Promise<void> {
    return this.perform(async () => {
      this.assertSourceCurrent();
      if (!this.executor || !this.registered)
        throw new Error('Register the source Arrow table first');
      const relations = await this.registerReferencedRelations(sql);
      if (this.closed) return;
      this.assertSourceCurrent();
      this.assertRelationsCurrent(relations);
      const result = await this.executor.execute({kind: 'sql', sql});
      if (this.closed) return;
      this.assertSourceCurrent();
      this.assertRelationsCurrent(relations);
      const retainedBytes = getRetainedArrowBytes(result.table);
      const transferBytes = arrow.tableToIPC(result.table, 'stream').byteLength;
      const reservation = this.session.registry.reserveMemory(retainedBytes, 'cpu', 'output');
      this.resultReservation?.release();
      this.resultReservation = reservation;
      this.result = result;
      this.resultSnapshot = Object.freeze({
        generation: this.generation,
        source: Object.freeze({
          datasetId: this.source.dataset.id,
          revision: this.source.dataset.revision
        }),
        relations,
        table: result.table,
        sql
      });
      this.resultArrowBytes += transferBytes;
    }, true);
  }

  /** SQL stays CPU Arrow until this explicit normalization/upload. Full result upload is visible. */
  importResult(expectedGeneration = this.generation): KeplerDatasetSnapshot<KeplerArrowDataset> {
    this.assertSourceCurrent();
    if (this.pending) throw new Error('Wait for the current SQL operation');
    if (!this.resultSnapshot) throw new Error('Run SQL before importing its result');
    if (expectedGeneration !== this.generation) throw new Error('SQL result generation is stale');
    const stale = this.findStaleRelation(this.resultSnapshot.relations);
    if (stale) throw new Error(`SQL result is stale because table ${stale.name} changed`);
    if (this.imported && this.session.registry.getDataset(this.imported.id) === this.imported)
      return this.imported;
    const dataset = this.session.importArrowDataset({
      id: `${this.source.dataset.id}-sql-result`,
      table: this.resultSnapshot.table
    });
    this.imported = dataset;
    this.uploadedBytes += dataset.value.uploadedBufferBytes;
    this.uploads++;
    // The resident dataset now accounts for the same retained Arrow buffers.
    this.resultReservation?.release();
    this.resultReservation = undefined;
    this.notify();
    return dataset;
  }

  /** A bounded CPU preview of an explicit SQL result; no GPU readback occurs here. */
  previewRows(limit = 8): readonly Record<string, unknown>[] {
    const table = this.resultArrowTable;
    if (!table) return [];
    return Array.from({length: Math.min(Math.max(0, limit), 16, table.numRows)}, (_, index) => {
      const row: Record<string, unknown> = {};
      for (const field of table.schema.fields.slice(0, 8))
        row[field.name] = table.getChild(field.name)?.get(index);
      return row;
    });
  }

  destroy(): Promise<void> {
    if (this.destruction) return this.destruction;
    this.closed = true;
    this.releaseActiveSource();
    this.generation++;
    this.resultSnapshot = undefined;
    this.currentStatus = 'closed';
    this.listeners.clear();
    this.destruction = (async () => {
      await this.pending?.catch(() => {});
      try {
        await this.connection?.destroy();
      } finally {
        this.resultReservation?.release();
        this.resultReservation = undefined;
        this.result = undefined;
        await this.source.release();
      }
    })();
    return this.destruction;
  }

  private perform(operation: () => Promise<void>, replaceResult = false): Promise<void> {
    if (this.closed) return Promise.reject(new Error('DuckDB runtime is closed'));
    if (this.pending) return Promise.reject(new Error('DuckDB operation already running'));
    this.currentStatus = 'busy';
    this.currentError = '';
    if (replaceResult) {
      this.generation++;
      this.resultSnapshot = undefined;
      this.result = undefined;
      this.imported = undefined;
      this.resultReservation?.release();
      this.resultReservation = undefined;
    }
    const pending = Promise.resolve()
      .then(operation)
      .catch(error => {
        if (!this.closed)
          this.currentError = error instanceof Error ? error.message : String(error);
        throw error;
      })
      .finally(() => {
        this.pending = undefined;
        if (!this.closed) this.currentStatus = this.connection ? 'ready' : 'disabled';
        this.notify();
      });
    this.pending = pending;
    this.notify();
    return pending;
  }
  private assertSourceCurrent(): void {
    if (!this.isSourceCurrent()) throw new Error('DuckDB source is stale or unavailable');
  }
  private isSourceCurrent(): boolean {
    return (
      !this.closed &&
      this.source.isValid() &&
      this.session.registry.getDataset(this.source.dataset.id)?.revision ===
        this.source.dataset.revision
    );
  }
  private notify(): void {
    for (const listener of this.listeners) listener();
  }
}

/** Lazy local assets: opening the map does not instantiate or download DuckDB-WASM. */
export async function createBrowserDuckDBConnection(): Promise<DuckDBSqlConnection> {
  const [{AsyncDuckDB, VoidLogger}, {default: mainModule}, {default: workerUrl}] =
    await Promise.all([
      import('@duckdb/duckdb-wasm'),
      import('@duckdb/duckdb-wasm/dist/duckdb-eh.wasm?url'),
      import('@duckdb/duckdb-wasm/dist/duckdb-browser-eh.worker.js?url')
    ]);
  const worker = new Worker(workerUrl);
  const database = new AsyncDuckDB(new VoidLogger(), worker);
  const destroyDatabase = async () => {
    try {
      await database.terminate();
    } finally {
      worker.terminate();
    }
  };
  try {
    await database.instantiate(mainModule);
    await database.open({});
    const connection = await database.connect();
    return {
      query: sql => connection.query(sql),
      getTableNames: sql => connection.getTableNames(sql),
      insertArrowTable: (table, options) =>
        connection.insertArrowFromIPCStream(arrow.tableToIPC(table, 'stream'), {
          ...options,
          create: true
        }),
      async destroy() {
        try {
          await connection.close();
        } finally {
          await destroyDatabase();
        }
      }
    };
  } catch (error) {
    await destroyDatabase();
    throw error;
  }
}

function matchesRelation(
  binding: DuckDBRelationSnapshot,
  dataset: KeplerDatasetSnapshot<KeplerArrowDataset> | undefined
): boolean {
  return dataset?.id === binding.datasetId && dataset.revision === binding.revision;
}

function staleRelation(name: string): Error {
  return new Error(`Table ${name} changed after DuckDB registered it; reload the explorer`);
}

function getRetainedArrowBytes(table: arrow.Table): number {
  const buffers = new Set<ArrayBufferLike>();
  const visit = (data: arrow.Data) => {
    for (const buffer of [data.values, data.valueOffsets, data.nullBitmap, data.typeIds])
      if (buffer) buffers.add(buffer.buffer);
    for (const child of data.children) visit(child);
    for (const dictionary of data.dictionary?.data ?? []) visit(dictionary);
  };
  for (const batch of table.batches) visit(batch.data);
  return [...buffers].reduce((total, buffer) => total + buffer.byteLength, 0);
}
