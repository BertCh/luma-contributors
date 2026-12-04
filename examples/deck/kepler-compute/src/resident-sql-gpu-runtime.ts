// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SqlExecutionRefusal} from './sql-backend-router';
import {
  executeResidentSqlWideAggregate,
  planResidentSqlWideAggregate,
  type ResidentSqlWideAggregate
} from './resident-sql-wide-aggregate';
import {
  estimateTimeColumnByteLength,
  isResidentSqlTimeColumn,
  readResidentSqlTimeColumn
} from './resident-sql-time-columns';
import {
  makeArrowTableFromGPUAnalyticsTable,
  type ArrowTableFromGPUAnalyticsTableProps
} from '@luma.gl/graph/arrow';
import type {GPUTypeMap} from '@luma.gl/graph/gpu-tables';
import {Buffer} from '@luma.gl/core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {CompiledGPUDataFrameJoin, GPUDataFrame} from '@luma.gl/graph/gpu-dataframe';
import {GPUCommandGraph, GPUGather, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {GPUSQLContext, type GPUSQLQuery} from '@luma.gl/graph/gpu-sql';
import {
  estimateKeplerResidentRowCacheByteLength,
  type KeplerArrowDataset,
  type KeplerComputeSession,
  type KeplerDatasetSnapshot,
  type KeplerResidentColumnSchema
} from '@luma-contributors/kepler';
import {
  filterResidentSqlDenseGroups,
  inlineResidentSqlCtes,
  planResidentSqlBatchGathers,
  planResidentSqlMaterialization,
  RESIDENT_SQL_FORMATS,
  type ResidentSqlBatchGather
} from './resident-sql-plan';
import type {SqlPlanner} from './sql-backend-router';
import {foldResidentSqlIdentifier, getResidentSqlRelations} from './resident-sql-relations';
import {
  findResidentSqlDistinctKeys,
  MAXIMUM_RESIDENT_SQL_DISTINCT_VALUES,
  makeResidentSqlValueDictionary,
  type ResidentSqlValueDictionary
} from './resident-sql-distinct';
import {executeResidentJoin} from './resident-join-runtime';
import {
  assembleSqlFrame,
  buildResidentSqlDerivedFrame,
  estimateResidentSqlDerivedByteLength,
  makeResidentSqlDerivedPlanningFrame,
  type ResidentSqlDerivedFrame
} from './resident-sql-derived';
import {
  DEFAULT_RESIDENT_SQL_JOIN_POLICY,
  makeResidentSqlJoinSource,
  parseResidentSqlJoin,
  planResidentSqlJoin,
  readResidentSqlJoinPolicyDirective,
  type ResidentSqlJoinPlan,
  type ResidentSqlJoinPolicy,
  type ResidentSqlJoinSource
} from './resident-sql-join';
import {RESIDENT_JOIN_COMPOSITE_MATCH_COLUMN} from './resident-join-composite-key';
import {rankResidentJoinCompositeKeyPlan} from './resident-join-composite-rank';
import {
  parseResidentSqlCompose,
  planResidentSqlCompose,
  type ResidentSqlComposedPlan,
  type ResidentSqlComposeStatement
} from './resident-sql-compose';
import {
  makeResidentSqlAggregateTailSql,
  splitResidentSqlAggregateTail,
  type ResidentSqlAggregateTail
} from './resident-sql-aggregate-tail';
import {
  decodeResidentSqlIdentifier,
  getResidentSqlIdentifierParts,
  quoteResidentSqlIdentifier,
  RESIDENT_SQL_HIDDEN_PREFIX,
  resolveResidentSqlReadableColumn,
  rewriteResidentSql,
  rewriteResidentSqlBetween,
  tokenizeResidentSql,
  type ResidentSqlTableInfo
} from './resident-sql-strings';

/** Join executor errors that depend on the data and are answered correctly by DuckDB. */
const RESIDENT_SQL_JOIN_REFUSAL_PATTERN =
  /^Join (produced no rows|Float32 keys must|output exceeds|key has an invalid)/;

const STORAGE_USAGE = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST | Buffer.VERTEX;

/** Statement planning over registered frames; the one method the runtime needs from GPUSQLContext. */
export type ResidentSqlContext = Pick<GPUSQLContext, 'query'>;

const GPU_SQL_IDENTIFIER = /^[A-Za-z_][A-Za-z0-9_]*$/;

/**
 * Gives every dataset id that is not a bare identifier its own unique internal table name, so ids
 * that sanitize alike (for example "a-b" and "a b") never share a table. Keys are lowercased ids.
 */
export function assignResidentSqlTableNames(names: readonly string[]): Map<string, string> {
  const usedNames = new Set(
    names.filter(name => GPU_SQL_IDENTIFIER.test(name)).map(name => name.toLowerCase())
  );
  const quotedToBare = new Map<string, string>();
  for (const name of names) {
    if (GPU_SQL_IDENTIFIER.test(name)) continue;
    const sanitized = name.replace(/[^A-Za-z0-9_]/g, '_');
    const base = GPU_SQL_IDENTIFIER.test(sanitized) ? sanitized : `table_${sanitized}`;
    let bare = base;
    for (let suffix = 2; usedNames.has(bare.toLowerCase()); suffix++) bare = `${base}_${suffix}`;
    usedNames.add(bare.toLowerCase());
    quotedToBare.set(foldResidentSqlIdentifier(name), bare);
  }
  return quotedToBare;
}

/**
 * Published GPUSQLContext accepts only bare identifier table names, while resident datasets are
 * named by their ids ("resident-observations"). Tables are registered under their bare identifier
 * form, and SQL references to their ids are rewritten to those registered names.
 */
export function createResidentSqlContext(
  tables: Readonly<Record<string, GPUDataFrame>>
): ResidentSqlContext {
  const registered: Record<string, GPUDataFrame> = Object.create(null);
  const quotedToBare = assignResidentSqlTableNames(Object.keys(tables));
  const internalNames = new Set(Array.from(quotedToBare.values(), name => name.toLowerCase()));
  for (const [name, frame] of Object.entries(tables))
    registered[
      GPU_SQL_IDENTIFIER.test(name) ? name : quotedToBare.get(foldResidentSqlIdentifier(name))!
    ] = frame;
  const context = new GPUSQLContext(registered);
  return {
    query: (sql, options) => {
      // The resident planner supports line comments, including join policy directives.
      const statement = sql.replace(/"(?:[^"]|"")*"|'(?:[^']|'')*'|--[^\r\n]*/g, token =>
        token.startsWith('--') ? ' '.repeat(token.length) : token
      );
      const text = rewriteQuotedResidentTableNames(statement, quotedToBare, name => {
        if (internalNames.has(name) && !Object.hasOwn(tables, name))
          throw new SqlExecutionRefusal(`No GPU SQL relation named "${name}"`);
      });
      const query = context.query(text, options);
      return query.explain().execution === 'dense-grouping'
        ? context.query(filterResidentSqlDenseGroups(text), options)
        : query;
    }
  };
}

/**
 * Rewrites dataset ids to their internal names where they name a table, and quotes keyword-shaped
 * table names. Column identifiers, output aliases and string literals keep their text.
 */
export function rewriteQuotedResidentTableNames(
  sql: string,
  quotedToBare: ReadonlyMap<string, string>,
  checkSourceName?: (name: string) => void
): string {
  let tokens: ReturnType<typeof tokenizeResidentSql>;
  try {
    tokens = tokenizeResidentSql(sql);
  } catch {
    return sql;
  }
  const edits: {start: number; end: number; text: string}[] = [];
  const rewritePart = (part: string, start: number) => {
    const text = part.startsWith('"')
      ? quotedToBare.get(foldResidentSqlIdentifier(decodeResidentSqlIdentifier(part)))
      : quoteResidentSqlIdentifier(part);
    if (text && text !== part) edits.push({start, end: start + part.length, text});
  };
  tokens.forEach((token, index) => {
    if (token.kind !== 'word') return;
    const parts = getResidentSqlIdentifierParts(token.text);
    const [first, second] = parts;
    if (!first) return;
    const previous = tokens[index - 1];
    const followsTableKeyword = previous?.kind === 'word' && /^(from|join)$/i.test(previous.text);
    // GPUSQL's internal names must not silently bind a different or absent logical relation.
    if (followsTableKeyword)
      checkSourceName?.(foldResidentSqlIdentifier(decodeResidentSqlIdentifier(first)));
    if (second !== undefined) {
      rewritePart(first, token.start);
      if (followsTableKeyword || !second.startsWith('"'))
        rewritePart(second, token.end - second.length);
    } else if (followsTableKeyword) {
      rewritePart(first, token.start);
    }
  });
  let result = '';
  let cursor = 0;
  for (const edit of edits.sort((a, b) => a.start - b.start)) {
    result += sql.slice(cursor, edit.start) + edit.text;
    cursor = edit.end;
  }
  return result + sql.slice(cursor);
}

const SQL_SOURCE_ALIAS_STOP =
  /^(WHERE|JOIN|INNER|LEFT|RIGHT|FULL|OUTER|SEMI|ANTI|CROSS|ON|USING|GROUP|HAVING|ORDER|LIMIT|OFFSET|UNION)$/i;

type ExcludedColumns = ReadonlyMap<string, string>;

/** Binds qualified references before derived columns exist and collects unqualified diagnostics. */
function getExcludedColumnReasons(
  text: string,
  excludedByTable: ReadonlyMap<string, ExcludedColumns>
): {required?: string; named?: string} {
  if (!excludedByTable.size) return {};
  const tokens = tokenizeResidentSql(text);
  const keyword = (index: number) =>
    tokens[index]?.kind === 'word' ? tokens[index].text.toUpperCase() : '';
  const identifier = (index: number) =>
    foldResidentSqlIdentifier(decodeResidentSqlIdentifier(tokens[index].text));
  const branches = [];
  let branchStart = 0;
  let depth = 0;
  for (const [index, token] of tokens.entries()) {
    if (token.text === '(') depth++;
    else if (token.text === ')') depth--;
    else if (depth === 0 && keyword(index) === 'UNION' && keyword(index + 1) === 'ALL') {
      branches.push([branchStart, index]);
      branchStart = index + 2;
    }
  }
  branches.push([branchStart, tokens.length]);

  let named: string | undefined;
  for (const [start, end] of branches) {
    const wildcardQualifiers = new Set<string>();
    const sources: {table: string; alias?: string; leftOnlyJoin: boolean}[] = [];
    let projection = keyword(start) === 'SELECT';
    depth = 0;
    for (let index = start + 1; index < end; index++) {
      const token = tokens[index];
      if (token.text === '(') depth++;
      else if (token.text === ')') depth--;
      if (depth !== 0) continue;
      const word = keyword(index);
      if (
        (word === 'FROM' || word === 'JOIN') &&
        tokens[index - 1]?.text !== '.' &&
        tokens[index + 1]?.kind === 'word'
      ) {
        projection = false;
        const explicitAlias = keyword(index + 2) === 'AS';
        const aliasIndex = index + (explicitAlias ? 3 : 2);
        const aliasToken = tokens[aliasIndex];
        const alias =
          aliasIndex < end &&
          aliasToken?.kind === 'word' &&
          (explicitAlias || !SQL_SOURCE_ALIAS_STOP.test(aliasToken.text))
            ? identifier(aliasIndex)
            : undefined;
        sources.push({
          table: identifier(index + 1),
          alias,
          leftOnlyJoin: word === 'JOIN' && /^(SEMI|ANTI)$/.test(keyword(index - 1))
        });
      } else if (projection && (index === start + 1 || tokens[index - 1].text === ',')) {
        if (token.text === '*') wildcardQualifiers.add('');
        else if (
          token.kind === 'word' &&
          tokens[index + 1]?.text === '.' &&
          tokens[index + 2]?.text === '*'
        )
          wildcardQualifiers.add(identifier(index));
      }
    }
    const names = new Set<string>();
    const qualifiedColumns = new Map<string, Set<string>>();
    for (let index = start; index < end; index++) {
      const token = tokens[index];
      if (token.kind !== 'word') continue;
      const parts = getResidentSqlIdentifierParts(token.text).map(part =>
        foldResidentSqlIdentifier(decodeResidentSqlIdentifier(part))
      );
      for (const part of parts) names.add(part);
      const [qualifier, column] =
        parts.length === 1 && tokens[index + 1]?.text === '.' && tokens[index + 2]?.kind === 'word'
          ? [parts[0], identifier(index + 2)]
          : parts;
      if (!column) continue;
      const columns = qualifiedColumns.get(qualifier) ?? new Set<string>();
      columns.add(column);
      qualifiedColumns.set(qualifier, columns);
    }
    for (const {table, alias, leftOnlyJoin} of sources) {
      for (const [column, reason] of excludedByTable.get(table) ?? []) {
        if (
          (wildcardQualifiers.has('') && !leftOnlyJoin) ||
          wildcardQualifiers.has(table) ||
          (alias && wildcardQualifiers.has(alias)) ||
          qualifiedColumns.get(alias ?? table)?.has(foldResidentSqlIdentifier(column))
        )
          return {required: reason, named};
        if (names.has(foldResidentSqlIdentifier(column))) named ??= reason;
      }
    }
  }
  return {named};
}

export type ResidentSqlRegistration = {
  /** Tables the planner can see right now, with the reason a dataset was left out. */
  readonly tables: readonly {
    name: string;
    datasetId: string;
    columnCount: number;
  }[];
  readonly skipped: readonly {datasetId: string; reason: string}[];
};

export type ResidentSqlExecution = {
  readonly dataset: KeplerDatasetSnapshot<KeplerArrowDataset>;
  readonly rowCount: number;
  /** resident: produced on the GPU and adopted; arrow: bounded readback and upload. */
  readonly materialization: 'resident' | 'arrow';
  /** Why the result was read back instead of staying GPU-resident. */
  readonly fallbackReason?: string;
  /** Join results are registered before publication; commit once the host attached them. */
  readonly commit?: () => void;
  /** Rolls back a join result the host failed to attach. */
  readonly discard?: () => Promise<void>;
};

/** A statement planned for the GPU: a GPUSQL dataframe plan or a resident join plan. */
export type ResidentSqlQuery =
  | {
      readonly kind: 'dataframe';
      readonly sql: string;
      readonly query: GPUSQLQuery;
      /** Derived string/CAST columns the plan reads; freed after execution. */
      readonly derived: ResidentSqlDerivedFrame | null;
      readonly release: () => void;
      /** Field metadata of visible derived columns (epoch-second time columns). */
      readonly columnMetadata?: Readonly<Record<string, Readonly<Record<string, string>>>>;
      /** ORDER BY / LIMIT of an aggregate: a second stage over the aggregate's resident result. */
      readonly tail?: ResidentSqlAggregateTail;
      /** Group keys given a dense stand-in dictionary; their codes are the values, so no labels publish. */
      readonly syntheticDictionaryColumns?: ReadonlySet<string>;
      /**
       * CAST(numeric AS VARCHAR) needs a GPU distinct pass before its labels exist. The plan above
       * validates with a placeholder; execution awaits this to get the resolved plan.
       */
      readonly refine?: () => Promise<Extract<ResidentSqlQuery, {kind: 'dataframe'}>>;
    }
  | {
      readonly kind: 'join';
      readonly sql: string;
      readonly joinPlan: ResidentSqlJoinPlan;
    }
  | {
      /** A join plus WHERE/GROUP BY/ORDER BY/LIMIT/expressions: join stage, then the outer query. */
      readonly kind: 'composed';
      readonly sql: string;
      readonly composed: ResidentSqlComposedPlan;
      /** Intermediate columns that can hold NULL; the rest drop their validity vectors. */
      readonly nullableColumns: ReadonlySet<string>;
    }
  | {
      /** Exact Int64/Uint64 COUNT/SUM/MIN/MAX on the wide-word GPU kernels. */
      readonly kind: 'wide-aggregate';
      readonly sql: string;
      readonly wide: ResidentSqlWideAggregate;
    };

/** Tables one statement is planned against: the registry, or a composed join's intermediate. */
export type ResidentSqlScope = {
  readonly context: ResidentSqlContext;
  readonly tables: Readonly<Record<string, GPUDataFrame>>;
  /** Lower-case table name to its frame, row count and column info. */
  findEntry(name: string):
    | {
        readonly frame: GPUDataFrame;
        readonly rowCount: number;
        readonly info: ResidentSqlTableInfo;
      }
    | undefined;
};

type Registered = {
  readonly frame: GPUDataFrame;
  readonly datasetId: string;
  readonly revision: number;
  readonly rowCount: number;
  readonly info: ResidentSqlTableInfo;
  readonly joinSource: ResidentSqlJoinSource;
};

/**
 * Registers resident Kepler datasets with the GPU SQL planner and executes planned statements
 * on the GPU. Filters, joins (per source batch, chunk boundaries preserved), global sorts and
 * dense aggregates stay GPU-resident (`adoptResidentDataset`, only tiny row counts are read);
 * results with non-resident column formats fall back to a bounded Arrow readback with a reason.
 */
export class ResidentSqlGpuRuntime {
  readonly session: KeplerComputeSession;
  private context: ResidentSqlContext | null = null;
  private registered: Registered[] = [];
  private signature = '';
  private registration: ResidentSqlRegistration = {tables: [], skipped: []};
  private resultSequence = 0;
  private tables: Record<string, GPUDataFrame> = Object.create(null);
  private registeredByName = new Map<string, Registered>();
  private excludedByTable = new Map<string, ExcludedColumns>();
  private pendingRelease: (() => void) | null = null;
  /** Distinct-value dictionaries of numeric columns for CAST to VARCHAR, per resident frame. */
  private valueDictionaries = new WeakMap<GPUDataFrame, Map<string, ResidentSqlValueDictionary>>();
  /** Dense group counts (largest value + 1) of uint32 GROUP BY keys without a dictionary. */
  private denseGroupCounts = new WeakMap<GPUDataFrame, Map<string, number>>();
  private joinPolicy: ResidentSqlJoinPolicy = DEFAULT_RESIDENT_SQL_JOIN_POLICY;
  /** Stable planner whose context is refreshed against the registry on every statement. */
  readonly planner: SqlPlanner<ResidentSqlQuery> = {
    query: sql => this.planStatement(sql)
  };

  constructor(session: KeplerComputeSession) {
    this.session = session;
  }

  /** Default duplicate-key and naming policy for SQL joins; `-- luma:` directives override it. */
  setJoinPolicy(policy: Partial<ResidentSqlJoinPolicy>): void {
    this.joinPolicy = {...DEFAULT_RESIDENT_SQL_JOIN_POLICY, ...policy};
  }

  /** Plans one statement: resident join, string/CAST rewrite plus GPUSQL, or plain GPUSQL. */
  private planStatement(sql: string): ResidentSqlQuery {
    const relations = getResidentSqlRelations(this.session);
    this.refresh(relations);
    // A planned but never executed statement must not hold derived scratch.
    this.pendingRelease?.();
    this.pendingRelease = null;
    const inlined = inlineResidentSqlCtes(sql, name =>
      relations.get(name)?.dataset.value.source.schema.fields.map(field => field.name)
    );
    if (tokenizeResidentSql(inlined)[0]?.text.toUpperCase() === 'WITH')
      throw new SqlExecutionRefusal('CTE source bindings require DuckDB for this statement');
    const text = rewriteResidentSqlBetween(inlined);
    const reasons = getExcludedColumnReasons(text, this.excludedByTable);
    if (reasons.required) throw new SqlExecutionRefusal(reasons.required);
    try {
      return this.planRegisteredStatement(sql, text);
    } catch (error) {
      if (reasons.named) throw new SqlExecutionRefusal(reasons.named);
      throw error;
    }
  }

  private planRegisteredStatement(sql: string, text: string): ResidentSqlQuery {
    if (!this.context) throw new Error('No resident dataset has columns GPU SQL can read');
    const wide = planResidentSqlWideAggregate(
      this.session,
      text,
      name => this.registeredByName.get(name)?.datasetId
    );
    if (wide) return {kind: 'wide-aggregate', sql, wide};
    const join = parseResidentSqlJoin(text);
    if (join && !('reason' in join)) {
      const joinPlan = planResidentSqlJoin({
        statement: join,
        findSource: name => this.registeredByName.get(name)?.joinSource,
        policy: {...this.joinPolicy, ...readResidentSqlJoinPolicyDirective(sql)},
        resultId: `sql-gpu-result-${++this.resultSequence}`
      });
      return {kind: 'join', sql, joinPlan};
    }
    const composeStatement = parseResidentSqlCompose(text);
    if (composeStatement && !('reason' in composeStatement))
      return this.planComposed(sql, composeStatement);
    const reason = composeStatement
      ? composeStatement.reason
      : join && 'reason' in join
        ? join.reason
        : undefined;
    try {
      return this.planDataframe(sql, text);
    } catch (error) {
      if (reason && error instanceof Error && !(error instanceof SqlExecutionRefusal))
        throw new Error(`${error.message} (${reason})`);
      throw error;
    }
  }

  /** Plans the join stage and checks the outer statement's structure without touching the GPU. */
  private planComposed(sql: string, statement: ResidentSqlComposeStatement): ResidentSqlQuery {
    const composed = planResidentSqlCompose({
      statement,
      findSource: name => this.registeredByName.get(name)?.joinSource,
      policy: {...this.joinPolicy, ...readResidentSqlJoinPolicyDirective(sql)},
      resultId: `sql-gpu-join-${++this.resultSequence}`
    });
    // Column formats and dictionaries of the intermediate follow its source columns.
    const {plan} = composed.joinPlan;
    const sources = {
      left: this.registered.find(entry => entry.datasetId === plan.left.datasetId),
      right: this.registered.find(entry => entry.datasetId === plan.right.datasetId)
    };
    const columns: Record<string, ResidentSqlTableInfo['columns'][string]> = Object.create(null);
    const vectors: Record<string, GPUVector> = Object.create(null);
    const validity: Record<string, GPUVector<'uint32'>> = Object.create(null);
    const dictionaries: Record<string, readonly unknown[]> = Object.create(null);
    // Planning needs only names, formats and nullability; one-row views keep row counts equal.
    const nullableColumns = new Set<string>();
    const sideMayBeNull = (side: 'left' | 'right') =>
      side === 'left'
        ? composed.joinType === 'RIGHT' || composed.joinType === 'FULL'
        : composed.joinType === 'LEFT' ||
          composed.joinType === 'FULL' ||
          composed.joinType === 'ANTI';
    const asPlanningVector = (vector: GPUVector, name: string, format = vector.format) =>
      new GPUVector({
        name,
        type: 'data',
        format,
        ownsData: false,
        data: [
          new GPUData({
            format,
            buffer: vector.data[0].buffer,
            byteOffset: vector.data[0].length ? vector.data[0].byteOffset : 0,
            length: 1,
            ownsBuffer: false
          })
        ]
      } as never) as GPUVector;
    for (const output of composed.joinPlan.outputs) {
      const source =
        sources[(output.side === 'left') !== composed.joinPlan.swapped ? 'left' : 'right']!;
      columns[output.name] = source.info.columns[output.sourceColumn];
      const sourceVector = source.frame.table.gpuVectors[output.sourceColumn] as GPUVector;
      vectors[output.name] = asPlanningVector(sourceVector, output.name);
      const sourceValidity = getOwnMetadata(
        source.frame.validity,
        output.sourceColumn
      ) as GPUVector<'uint32'>;
      if (sourceValidity || sideMayBeNull(output.side)) {
        nullableColumns.add(output.name);
        validity[output.name] = asPlanningVector(
          sourceValidity ?? sourceVector,
          `${output.name}-validity`,
          'uint32'
        ) as GPUVector<'uint32'>;
      }
      const dictionary = getOwnMetadata(source.frame.dictionaries, output.sourceColumn);
      if (dictionary) dictionaries[output.name] = dictionary as readonly unknown[];
    }
    if (composed.compositeKey && composed.outerSql !== composed.exactOuterSql) {
      const [firstName] = Object.keys(vectors);
      columns[RESIDENT_JOIN_COMPOSITE_MATCH_COLUMN] = {format: 'uint32'};
      vectors[RESIDENT_JOIN_COMPOSITE_MATCH_COLUMN] = asPlanningVector(
        vectors[firstName],
        RESIDENT_JOIN_COMPOSITE_MATCH_COLUMN,
        'uint32'
      );
    }
    const info: ResidentSqlTableInfo = {name: composed.tableName, columns};
    // An aggregate's ORDER BY / LIMIT run as a second stage; validate the aggregate itself here.
    const aggregateText =
      splitResidentSqlAggregateTail(composed.outerSql)?.aggregateSql ?? composed.outerSql;
    const rewrite = rewriteResidentSql(aggregateText, name =>
      foldResidentSqlIdentifier(name) === composed.tableName ? info : undefined
    );
    // Derived columns are built at execution; their statements are parsed then.
    if (!rewrite || !rewrite.derived.length) {
      const frame = assembleSqlFrame(vectors, validity, dictionaries);
      createResidentSqlContext({[composed.tableName]: frame}).query(
        rewrite ? rewrite.sql : aggregateText
      );
    }
    return {kind: 'composed', sql, composed, nullableColumns};
  }

  /** Runs the join into an intermediate dataset, then the outer query over it; frees both. */
  private async executeComposed(
    planned: Extract<ResidentSqlQuery, {kind: 'composed'}>
  ): Promise<ResidentSqlExecution> {
    const {session} = this;
    const {composed} = planned;
    const {plan} = composed.joinPlan;
    const getCurrentSources = () => {
      const left = session.registry.getDataset<KeplerArrowDataset>(plan.left.datasetId);
      const right = session.registry.getDataset<KeplerArrowDataset>(plan.right.datasetId);
      if (
        !left ||
        left.revision !== plan.left.revision ||
        left.rowCount !== plan.left.rowCount ||
        !right ||
        right.revision !== plan.right.revision ||
        right.rowCount !== plan.right.rowCount
      )
        throw new SqlExecutionRefusal('Resident SQL join sources changed after planning');
      return {left, right};
    };
    getCurrentSources();
    // The registration signature names every relation, dataset ID and revision.
    const revisions = this.signature;
    const registered = this.registered.slice();
    // Numeric multi-column keys become exact ranks when they fit; otherwise an INNER join runs
    // hashed and verified, and every other join type is answered by DuckDB.
    let compositeKey = composed.compositeKey;
    let outerSql = composed.exactOuterSql;
    if (compositeKey && !compositeKey.exact) {
      const ranked = await rankResidentJoinCompositeKeyPlan({
        device: session.device,
        plan: compositeKey,
        getColumn: (side, column) => {
          const source = getCurrentSources()[side];
          return {
            vector: source.value.columns[column] as GPUVector,
            validity: getOwnMetadata(source.value.analytics.validity, column) as
              | GPUVector<'uint32'>
              | undefined
          };
        }
      });
      if (ranked) compositeKey = ranked;
      else {
        const sameFormats = compositeKey.components.every(
          component => component.leftFormat === component.rightFormat
        );
        if (
          composed.joinType !== 'INNER' ||
          composed.joinPlan.plan.duplicateRightMatches !== 'all' ||
          !sameFormats
        )
          throw new SqlExecutionRefusal(
            'Numeric multi-column join keys have too many distinct values to rank exactly on the GPU'
          );
        outerSql = composed.outerSql;
      }
    }
    getCurrentSources();
    const joined = await executeResidentJoin({
      session,
      plan,
      ...(compositeKey ? {compositeKey} : {}),
      isCurrent: () =>
        registered.every(
          entry => session.registry.getDataset(entry.datasetId)?.revision === entry.revision
        ) && revisions === this.signature
    });
    try {
      const joinedValue = joined.dataset.value;
      // Columns that cannot be NULL skip their validity vector, which saves shader bindings.
      const frame = makeSqlFrame({
        columns: joinedValue.columns,
        prepared: joinedValue.prepared,
        analytics: {
          validity: Object.fromEntries(
            Object.entries(joinedValue.analytics.validity).filter(([name]) =>
              planned.nullableColumns.has(name)
            )
          )
        }
      } as unknown as KeplerArrowDataset);
      if (typeof frame === 'string') throw new Error(frame);
      const entry = {
        frame,
        rowCount: joined.rowCount,
        info: makeSqlTableInfo(composed.tableName, frame)
      };
      const tables = {[composed.tableName]: frame};
      const outer = this.planDataframe(outerSql, outerSql, {
        context: createResidentSqlContext(tables),
        tables,
        findEntry: name => (name === composed.tableName ? entry : undefined)
      });
      if (outer.kind !== 'dataframe')
        throw new Error('Composed join outer query is not a dataframe');
      let outerCurrent = outer;
      try {
        while (outerCurrent.refine) outerCurrent = await outerCurrent.refine();
        return await this.executeStages(outerCurrent, [
          {datasetId: joined.dataset.id, revision: joined.dataset.revision}
        ]);
      } finally {
        outerCurrent.release();
        if (this.pendingRelease === outerCurrent.release) this.pendingRelease = null;
      }
    } finally {
      await joined.destroy();
    }
  }

  /** The registered datasets as one planning scope (composed joins plan over a temporary scope). */
  private getSqlScope(): ResidentSqlScope {
    return {
      context: this.context!,
      tables: this.tables,
      findEntry: name => this.registeredByName.get(name)
    };
  }

  private planDataframe(
    sql: string,
    text: string,
    scope: ResidentSqlScope = this.getSqlScope()
  ): ResidentSqlQuery {
    const {context} = scope;
    const tail = splitResidentSqlAggregateTail(text);
    if (tail && (tail.orderBy || tail.limit !== undefined)) {
      const withTail = (
        planned: Extract<ResidentSqlQuery, {kind: 'dataframe'}>
      ): Extract<ResidentSqlQuery, {kind: 'dataframe'}> => {
        const {refine} = planned;
        return {
          ...planned,
          tail,
          ...(refine
            ? {
                refine: async () => withTail(await refine())
              }
            : {})
        };
      };
      const aggregate = this.planDataframe(sql, tail.aggregateSql, scope);
      return aggregate.kind === 'dataframe' ? withTail(aggregate) : aggregate;
    }
    const denseKey = this.findDenseGroupKey(text, scope);
    if (denseKey) return this.planDenseGroupKey(sql, text, scope, denseKey);
    const rewrite = rewriteResidentSql(text, name => scope.findEntry(name)?.info, {
      resolveValueDictionary: (columnName, tableName) => {
        const frame = scope.findEntry(foldResidentSqlIdentifier(tableName))?.frame;
        return frame ? this.valueDictionaries.get(frame)?.get(columnName) : undefined;
      }
    });
    if (!rewrite)
      return {kind: 'dataframe', sql, query: context.query(text), derived: null, release: () => {}};
    const metadata = Object.keys(rewrite.columnMetadata).length
      ? {columnMetadata: rewrite.columnMetadata}
      : {};
    const pendingColumns = rewrite.pendingValueColumns;
    const refine = (planned: () => void) =>
      pendingColumns.length
        ? {
            refine: async () => {
              planned();
              const entryToResolve = scope.findEntry(foldResidentSqlIdentifier(rewrite.tableName))!;
              let cache = this.valueDictionaries.get(entryToResolve.frame);
              if (!cache) {
                cache = new Map();
                this.valueDictionaries.set(entryToResolve.frame, cache);
              }
              for (const columnName of pendingColumns) {
                const vector = entryToResolve.frame.table.gpuVectors[columnName] as GPUVector;
                const format = vector.format as 'float32' | 'sint32' | 'uint32';
                const keys = await findResidentSqlDistinctKeys({
                  device: this.session.device,
                  vector,
                  validity: getOwnMetadata(entryToResolve.frame.validity, columnName) as
                    | GPUVector<'uint32'>
                    | undefined,
                  format
                });
                cache.set(columnName, makeResidentSqlValueDictionary(format, keys));
              }
              const resolved = this.planDataframe(sql, text, scope);
              if (resolved.kind !== 'dataframe') throw new Error('Refined SQL is not a dataframe');
              return resolved;
            }
          }
        : {};
    if (!rewrite.derived.length)
      return {
        kind: 'dataframe',
        sql,
        query: context.query(rewrite.sql),
        derived: null,
        release: () => {},
        ...metadata,
        ...refine(() => {})
      };
    const entry = scope.findEntry(foldResidentSqlIdentifier(rewrite.tableName))!;
    const withDerivedFrame = (derivedFrame: GPUDataFrame) => {
      const frames = {...scope.tables};
      for (const [name, frame] of Object.entries(scope.tables))
        if (frame === entry.frame) frames[name] = derivedFrame;
      return createResidentSqlContext(frames);
    };
    // With excluded columns, bind the rewritten statement against its final schema before
    // constructing any derived GPU columns. The stand-in columns only borrow source buffers.
    if (this.excludedByTable.has(foldResidentSqlIdentifier(rewrite.tableName)))
      withDerivedFrame(makeResidentSqlDerivedPlanningFrame(entry.frame, rewrite.derived)).query(
        rewrite.sql
      );
    const reservation = this.session.registry.reserveMemory(
      estimateResidentSqlDerivedByteLength(rewrite.derived, entry.rowCount),
      'gpu',
      'scratch'
    );
    let derived: ResidentSqlDerivedFrame | null = null;
    try {
      derived = buildResidentSqlDerivedFrame({
        device: this.session.device,
        base: entry.frame,
        specs: rewrite.derived
      });
      const query = withDerivedFrame(derived.frame).query(rewrite.sql);
      const built = derived;
      let released = false;
      const release = () => {
        if (released) return;
        released = true;
        built.destroy();
        reservation.release();
      };
      this.pendingRelease = release;
      return {
        kind: 'dataframe',
        sql,
        query,
        derived: built,
        release,
        ...metadata,
        ...refine(release)
      };
    } catch (error) {
      derived?.destroy();
      reservation.release();
      throw error;
    }
  }

  getRegistration(): ResidentSqlRegistration {
    this.refresh();
    return this.registration;
  }

  /** Rebuilds frames only when the set of dataset revisions changed. */
  private refresh(relations = getResidentSqlRelations(this.session)): void {
    const signature = JSON.stringify(
      Array.from(relations.values(), ({name, dataset}) => [name, dataset.id, dataset.revision])
    );
    if (signature === this.signature) return;
    this.signature = signature;
    this.registered = [];
    this.registeredByName = new Map();
    this.excludedByTable = new Map();
    const tables: Record<string, GPUDataFrame> = Object.create(null);
    const registeredTables: {name: string; datasetId: string; columnCount: number}[] = [];
    const skipped: {datasetId: string; reason: string}[] = [];
    const namesByDataset = new Map<KeplerDatasetSnapshot<KeplerArrowDataset>, string[]>();
    for (const {name, dataset} of relations.values()) {
      const names = namesByDataset.get(dataset) ?? [];
      names.push(name);
      namesByDataset.set(dataset, names);
    }
    for (const [snapshot, names] of namesByDataset) {
      const excluded = new Map<string, string>();
      const built = makeSqlFrame(snapshot.value, excluded);
      if (excluded.size)
        for (const name of names)
          this.excludedByTable.set(foldResidentSqlIdentifier(name), excluded);
      if (typeof built === 'string') {
        skipped.push({datasetId: snapshot.id, reason: built});
        continue;
      }
      const source = makeResidentSqlJoinSource(snapshot);
      // Keep names for binding and ambiguity checks. Missing storage disqualifies keys/payloads.
      const joinSource = excluded.size
        ? {
            ...source,
            metadata: {
              ...source.metadata,
              columns: Object.fromEntries(
                Object.entries(source.metadata.columns).filter(([name]) => !excluded.has(name))
              )
            }
          }
        : source;
      const registeredEntry: Registered = {
        frame: built,
        datasetId: snapshot.id,
        revision: snapshot.revision,
        rowCount: snapshot.rowCount,
        info: {
          ...makeSqlTableInfo(snapshot.id, built),
          sourceColumnNames: snapshot.value.source.schema.fields.map(field => field.name)
        },
        joinSource
      };
      this.registered.push(registeredEntry);
      for (const name of names) {
        tables[foldResidentSqlIdentifier(name)] = built;
        this.registeredByName.set(foldResidentSqlIdentifier(name), registeredEntry);
        registeredTables.push({name, datasetId: snapshot.id, columnCount: built.numCols});
      }
    }
    this.registration = {tables: registeredTables, skipped};
    this.tables = tables;
    this.context = registeredTables.length ? createResidentSqlContext(tables) : null;
  }

  /** Runs a planned statement and publishes its result as a resident dataset. */
  async execute(planned: ResidentSqlQuery): Promise<ResidentSqlExecution> {
    try {
      return await this.executePlanned(planned);
    } catch (error) {
      // Data-dependent join limits mean the GPU cannot give the exact SQL result; DuckDB can.
      if (error instanceof Error && RESIDENT_SQL_JOIN_REFUSAL_PATTERN.test(error.message))
        throw new SqlExecutionRefusal(error.message.split('.')[0]);
      throw error;
    }
  }

  private async executePlanned(planned: ResidentSqlQuery): Promise<ResidentSqlExecution> {
    if (planned.kind === 'join') return this.executeJoin(planned);
    if (planned.kind === 'composed') return this.executeComposed(planned);
    if (planned.kind === 'wide-aggregate')
      return executeResidentSqlWideAggregate(
        this.session,
        planned.wide,
        `sql-gpu-result-${++this.resultSequence}`
      );
    let current = planned;
    try {
      while (current.refine) current = await current.refine();
      return await this.executeStages(current);
    } finally {
      current.release();
      if (this.pendingRelease === current.release) this.pendingRelease = null;
    }
  }

  private async executeJoin(
    planned: Extract<ResidentSqlQuery, {kind: 'join'}>
  ): Promise<ResidentSqlExecution> {
    const {session} = this;
    const {plan} = planned.joinPlan;
    // The registration signature names every relation, dataset ID and revision.
    const revisions = this.signature;
    const result = await executeResidentJoin({
      session,
      plan,
      isCurrent: () =>
        this.registered.every(
          entry => session.registry.getDataset(entry.datasetId)?.revision === entry.revision
        ) && revisions === this.signature
    });
    return {
      dataset: result.dataset,
      rowCount: result.rowCount,
      materialization: result.dataset.value.resident ? 'resident' : 'arrow',
      ...(result.dataset.value.resident
        ? {}
        : {fallbackReason: 'join result is small enough to be validated on the CPU and adopted'}),
      commit: () => result.transfer(),
      discard: () => result.destroy()
    };
  }

  /** A single GROUP BY key that is a uint32 column without a dictionary (dense grouping needs a count). */
  private findDenseGroupKey(
    text: string,
    scope: ResidentSqlScope
  ): {tableName: string; column: string} | null {
    const tokens = tokenizeResidentSql(text);
    const wordAt = (index: number) =>
      tokens[index]?.kind === 'word' ? tokens[index].text.toUpperCase() : '';
    const groupIndex = tokens.findIndex(
      (token, index) =>
        token.kind === 'word' && wordAt(index) === 'GROUP' && wordAt(index + 1) === 'BY'
    );
    const fromIndex = tokens.findIndex((_, index) => wordAt(index) === 'FROM');
    if (groupIndex < 0 || fromIndex < 0 || tokens[groupIndex + 2]?.kind !== 'word') return null;
    if (tokens[groupIndex + 3]?.text === ',') return null;
    const entry = scope.findEntry(
      foldResidentSqlIdentifier(decodeResidentSqlIdentifier(tokens[fromIndex + 1].text))
    );
    if (!entry) return null;
    const parts = getResidentSqlIdentifierParts(tokens[groupIndex + 2].text);
    if (!parts.length) return null;
    const column = resolveResidentSqlReadableColumn(
      entry.info,
      decodeResidentSqlIdentifier(parts[parts.length - 1])
    );
    const info = column ? entry.info.columns[column] : undefined;
    return column && info?.format === 'uint32' && !info.dictionary
      ? {
          tableName: foldResidentSqlIdentifier(
            decodeResidentSqlIdentifier(tokens[fromIndex + 1].text)
          ),
          column
        }
      : null;
  }

  /**
   * Dense grouping needs the number of group slots. For a uint32 key without a dictionary that is
   * the largest value plus one, found with the GPU distinct pass at execution (`refine`); planning
   * validates with a one-slot stand-in. Values above the distinct-value bound go to DuckDB.
   */
  private planDenseGroupKey(
    sql: string,
    text: string,
    scope: ResidentSqlScope,
    key: {tableName: string; column: string}
  ): ResidentSqlQuery {
    const entry = scope.findEntry(key.tableName)!;
    const known = this.denseGroupCounts.get(entry.frame)?.get(key.column);
    const frame = entry.frame;
    const vectors: Record<string, GPUVector> = Object.create(null);
    for (const [name, vector] of Object.entries(frame.table.gpuVectors))
      if (vector) vectors[name] = vector as GPUVector;
    const validity = frame.validity as Record<string, GPUVector<'uint32'>>;
    const dictionaries = {
      ...(frame.dictionaries as Record<string, readonly unknown[]>),
      [key.column]: new Array<string>(known ?? 1).fill('')
    };
    const swapped = assembleSqlFrame(vectors, validity, dictionaries);
    const tables = {...scope.tables};
    for (const [name, candidate] of Object.entries(scope.tables))
      if (candidate === frame) tables[name] = swapped;
    const swappedInfo = {
      ...entry.info,
      columns: {
        ...entry.info.columns,
        [key.column]: {
          ...entry.info.columns[key.column],
          dictionary: dictionaries[key.column] as string[]
        }
      }
    };
    const planned = this.planDataframe(sql, text, {
      context: createResidentSqlContext(tables),
      tables,
      findEntry: name =>
        name === key.tableName
          ? {...entry, frame: swapped, info: swappedInfo}
          : scope.findEntry(name)
    });
    if (planned.kind !== 'dataframe') return planned;
    const synthetic = new Set([key.column]);
    if (known !== undefined) return {...planned, syntheticDictionaryColumns: synthetic};
    return {
      ...planned,
      syntheticDictionaryColumns: synthetic,
      refine: async () => {
        planned.release();
        if (this.pendingRelease === planned.release) this.pendingRelease = null;
        const keys = await findResidentSqlDistinctKeys({
          device: this.session.device,
          vector: frame.table.gpuVectors[key.column] as GPUVector,
          validity: getOwnMetadata(frame.validity, key.column) as GPUVector<'uint32'> | undefined,
          format: 'uint32'
        });
        const groupCount = keys.reduce((largest, value) => Math.max(largest, value), 0) + 1;
        // Beyond the distinct bound a dense slot per value is not worth it; DuckDB answers.
        if (groupCount > MAXIMUM_RESIDENT_SQL_DISTINCT_VALUES)
          throw new SqlExecutionRefusal('GROUP BY key values are too large for dense GPU grouping');
        const counts = this.denseGroupCounts.get(frame) ?? new Map<string, number>();
        this.denseGroupCounts.set(frame, counts);
        counts.set(key.column, groupCount);
        const resolved = this.planDataframe(sql, text, scope);
        if (resolved.kind !== 'dataframe') throw new Error('Refined SQL is not a dataframe');
        return resolved;
      }
    };
  }

  /** Runs a planned dataframe, then its ORDER BY / LIMIT second stage when it has one. */
  private async executeStages(
    planned: Extract<ResidentSqlQuery, {kind: 'dataframe'}>,
    sources?: readonly {datasetId: string; revision: number}[]
  ): Promise<ResidentSqlExecution> {
    const first = await this.executeDataframe(
      planned.query,
      sources,
      planned.columnMetadata,
      planned.syntheticDictionaryColumns
    );
    if (!planned.tail) return first;
    const {session} = this;
    const tableName = 'luma_sql_aggregated';
    try {
      const frame = makeSqlFrame(first.dataset.value);
      if (typeof frame === 'string') throw new SqlExecutionRefusal(frame);
      const tables = {[tableName]: frame};
      const entry = {
        frame,
        rowCount: first.rowCount,
        info: makeSqlTableInfo(tableName, frame)
      };
      const tailSql = makeResidentSqlAggregateTailSql(planned.tail, tableName);
      let outer: ResidentSqlQuery;
      try {
        outer = this.planDataframe(tailSql, tailSql, {
          context: createResidentSqlContext(tables),
          tables,
          findEntry: name => (name === tableName ? entry : undefined)
        });
      } catch (error) {
        throw new SqlExecutionRefusal(error instanceof Error ? error.message : String(error));
      }
      if (outer.kind !== 'dataframe') throw new Error('Aggregate ordering is not a dataframe');
      try {
        return await this.executeDataframe(
          outer.query,
          [{datasetId: first.dataset.id, revision: first.dataset.revision}],
          planned.columnMetadata
        );
      } finally {
        outer.release();
        if (this.pendingRelease === outer.release) this.pendingRelease = null;
      }
    } finally {
      // The unordered aggregate is scratch: the ordered result was gathered into new buffers.
      if (session.registry.getDataset(first.dataset.id)?.revision === first.dataset.revision) {
        const fence = session.device.createFence();
        try {
          await session.removeDataset(
            first.dataset.id,
            Promise.race([fence.signaled, session.device.lost])
          );
        } finally {
          fence.destroy();
        }
      }
    }
  }

  private async executeDataframe(
    query: GPUSQLQuery,
    sources?: readonly {datasetId: string; revision: number}[],
    columnMetadata?: Readonly<Record<string, Readonly<Record<string, string>>>>,
    syntheticDictionaryColumns?: ReadonlySet<string>
  ): Promise<ResidentSqlExecution> {
    const {session} = this;
    const device = session.device;
    const registered = sources ?? this.registered.slice();
    const request = session.registry.beginRequest(
      `resident-sql:${++this.resultSequence}`,
      registered.map(entry => entry.datasetId)
    );
    const isCurrent = () =>
      !request.signal.aborted &&
      !session.deviceLost &&
      registered.every(
        entry => session.registry.getDataset(entry.datasetId)?.revision === entry.revision
      );
    const graph = new GPUCommandGraph<Record<string, number | boolean | null>>(device, {
      id: `resident-sql-${this.resultSequence}`
    });
    const compiled = query.compile(graph);
    const retained = new Set<Buffer>();
    const scratch: Buffer[] = [];
    let gpuReservation: {release(): void; isActive: boolean} | undefined;
    let cpuReservation: {release(): void; isActive: boolean} | undefined;
    let adopted = false;
    try {
      const encoder = device.createCommandEncoder({id: 'resident-sql-encode'});
      compiled.encode(encoder);
      device.submit(encoder.finish());
      const resultId = `sql-gpu-result-${this.resultSequence}`;
      const readCount = async (data: GPUData): Promise<number> => {
        const bytes = await getBuffer(data).readAsync(data.byteOffset, 4);
        return new Uint32Array(bytes.buffer, bytes.byteOffset, 1)[0];
      };
      const plan = planResidentSqlMaterialization(compiled, query.explain());
      const readbackArrow = async (reason: string): Promise<ResidentSqlExecution> => {
        // Explicit, bounded Arrow readback; the reason is surfaced to the host.
        const table = await materializeResidentSqlArrow({
          table: compiled.table,
          validity: compiled.validity,
          dictionaries: compiled.dictionaries as Record<string, readonly string[]>,
          ...(plan.kind === 'batches'
            ? {
                rowIndices: plan.rowIndices,
                selectedCounts: plan.selectedCounts
              }
            : plan.kind === 'global-sort'
              ? {
                  globalRowIndices: plan.globalRowIndices,
                  globalSelectedCount: plan.globalSelectedCount
                }
              : {})
        });
        if (!isCurrent()) throw new Error('SQL sources changed during execution');
        if (!table.numRows)
          throw new SqlExecutionRefusal('SQL produced no rows; resident results need one row');
        const dataset = session.importArrowDataset({id: resultId, table});
        adopted = true;
        return {dataset, rowCount: table.numRows, materialization: 'arrow', fallbackReason: reason};
      };
      if (compiled instanceof CompiledGPUDataFrameJoin) {
        // Join output capacity exceeded or right keys not unique: results would be incomplete.
        const flags = await Promise.all([
          ...compiled.overflows.data.map(readCount),
          readCount(compiled.contractViolation.data[0])
        ]);
        if (flags.some(Boolean))
          throw new SqlExecutionRefusal('GPU join exceeded its bounds or right keys repeat');
      }
      if (plan.readbackReason) return await readbackArrow(plan.readbackReason);
      let gathers: readonly ResidentSqlBatchGather[];
      let rowCount: number;
      if (plan.kind === 'dense') {
        gathers = [{sourceChunkIndex: 0, rowCount: plan.rowCount}];
        rowCount = plan.rowCount;
      } else if (plan.kind === 'global-sort') {
        const count = await readCount(plan.globalSelectedCount.data[0]);
        gathers = count ? [{sourceChunkIndex: null, rowCount: count}] : [];
        rowCount = count;
      } else {
        const counts = await Promise.all(plan.selectedCounts.data.map(readCount));
        ({gathers, rowCount} = planResidentSqlBatchGathers(counts));
      }
      if (!isCurrent()) throw new Error('SQL sources changed during execution');
      if (!rowCount)
        throw new SqlExecutionRefusal('SQL produced no rows; resident results need one row');
      // Derived helper columns (masks, ranks, hidden casts) never reach the published result.
      const names = compiled.table.schema.fields
        .map(field => field.name)
        .filter(name => !name.startsWith(RESIDENT_SQL_HIDDEN_PREFIX));
      if (!names.length) throw new Error('SQL selected no output columns');
      const schema: KeplerResidentColumnSchema[] = [];
      for (const name of names) {
        const vector = compiled.table.gpuVectors[name];
        const dictionary = syntheticDictionaryColumns?.has(name)
          ? undefined
          : getOwnMetadata(compiled.dictionaries, name);
        const labels = Array.isArray(dictionary)
          ? dictionary
          : (dictionary as {values?: readonly unknown[]} | undefined)?.values;
        const metadata = columnMetadata && getOwnMetadata(columnMetadata, name);
        schema.push({
          name,
          format: vector!.format as KeplerResidentColumnSchema['format'],
          ...(labels ? {dictionary: labels.map(String)} : {}),
          ...(metadata ? {metadata} : {})
        });
      }
      const timeNames = schema
        .filter(entry => entry.format === 'sint32' && isResidentSqlTimeColumn(entry.metadata))
        .map(entry => entry.name);
      const timeBytes = timeNames.length * estimateTimeColumnByteLength(rowCount);
      cpuReservation = session.registry.reserveMemory(
        estimateKeplerResidentRowCacheByteLength(
          schema,
          gathers.map(gather => gather.rowCount)
        ) + timeBytes,
        'cpu',
        'readback'
      );
      const outputBytes = rowCount * 4 * names.length * 2 + 65536 * gathers.length + timeBytes;
      gpuReservation = session.registry.reserveMemory(outputBytes, 'gpu', 'scratch');
      const gatherGraph = new GPUCommandGraph<undefined>(device, {
        id: `resident-sql-gather-${this.resultSequence}`
      });
      const bufferHandles = new Map<Buffer, ReturnType<typeof gatherGraph.importBuffer>>();
      const outputResourceIds = new Set<string>();
      const importShared = (buffer: Buffer, label: string) => {
        let handle = bufferHandles.get(buffer);
        if (!handle) {
          handle = gatherGraph.importBuffer(
            {id: label, usage: buffer.usage, byteLength: buffer.byteLength},
            buffer
          );
          bufferHandles.set(buffer, handle);
        }
        return handle;
      };
      const useCopy = plan.kind === 'dense';
      const copyEncoder = device.createCommandEncoder({id: 'resident-sql-copy'});
      let nodeIndex = 0;
      const gatherInto = <Format extends 'float32' | 'sint32' | 'uint32'>(
        label: string,
        source: GPUVector<Format>,
        format: Format
      ): GPUVector<Format> => {
        const importedSource = useCopy
          ? null
          : gatherGraph.importGPUVector(`sql-source-${nodeIndex}`, source);
        const chunks = gathers.map((gather, gatherIndex) => {
          const output = device.createBuffer({
            id: `sql-output-${label}-${gatherIndex}`,
            byteLength: Math.max(4, gather.rowCount * 4),
            usage: STORAGE_USAGE
          });
          scratch.push(output);
          retained.add(output);
          if (useCopy) {
            // Planning checked borrowed inputs; computed columns already use packed words.
            const sourceData = source.data[0];
            copyEncoder.copyBufferToBuffer({
              sourceBuffer: getBuffer(sourceData),
              sourceOffset: sourceData.byteOffset,
              destinationBuffer: output,
              size: gather.rowCount * 4
            });
          } else {
            const indexData =
              plan.kind === 'global-sort'
                ? plan.globalRowIndices.data[0]
                : plan.rowIndices.data[gather.sourceChunkIndex!];
            const indexView: GraphDataView<'uint32'> = gatherGraph.createDataView(
              importShared(getBuffer(indexData), `sql-row-indices-${gatherIndex}`),
              {format: 'uint32', length: gather.rowCount, byteOffset: indexData.byteOffset}
            );
            const gatherNodeIndex = nodeIndex++;
            const legacyId = `sql-out-${label}-${gatherIndex}`;
            // The ordinal form has no label separator, so it cannot match any legacy ID.
            const outputId = outputResourceIds.has(legacyId)
              ? `sql-out-${gatherNodeIndex}`
              : legacyId;
            outputResourceIds.add(outputId);
            gatherGraph.add(
              new GPUGather({
                id: `sql-gather-${gatherNodeIndex}`,
                // Row indices are global source-row ids, so every batch gathers from the whole vector.
                source: importedSource!,
                indices: indexView,
                output: gatherGraph.createDataView(importShared(output, outputId), {
                  format,
                  length: gather.rowCount
                })
              })
            );
          }
          return new GPUData({
            format,
            buffer: output,
            length: gather.rowCount,
            ownsBuffer: false
          });
        });
        nodeIndex++;
        return new GPUVector({name: label, format, type: 'data', ownsData: true, data: chunks});
      };
      const columns: Record<string, GPUVector<'float32' | 'sint32' | 'uint32'>> = Object.create(
        null
      );
      const validity: Record<string, GPUVector<'uint32'>> = Object.create(null);
      for (const entry of schema) {
        const source = compiled.table.gpuVectors[entry.name] as GPUVector<
          'float32' | 'sint32' | 'uint32'
        >;
        columns[entry.name] = gatherInto(entry.name, source, entry.format);
        const sourceValidity = getOwnMetadata(compiled.validity, entry.name);
        if (sourceValidity)
          validity[entry.name] = gatherInto(`${entry.name}-validity`, sourceValidity, 'uint32');
      }
      if (!useCopy) {
        const gathered = gatherGraph.compile();
        gathered.encode(copyEncoder, {parameters: undefined});
        device.submit(copyEncoder.finish());
        const fence = device.createFence();
        await Promise.race([fence.signaled, device.lost]);
        fence.destroy();
        gathered.destroy();
      } else {
        device.submit(copyEncoder.finish());
        const fence = device.createFence();
        await Promise.race([fence.signaled, device.lost]);
        fence.destroy();
      }
      if (!isCurrent()) throw new Error('SQL sources changed during execution');
      // Time columns also get exact time words (bounded 8-byte-per-row readback) so the host can
      // type them as Kepler timestamp fields for the time filter and charts.
      const timeColumns: Record<
        string,
        Awaited<ReturnType<typeof readResidentSqlTimeColumn>>
      > = Object.create(null);
      for (const name of timeNames)
        timeColumns[name] = await readResidentSqlTimeColumn(
          name,
          columns[name] as GPUVector<'sint32'>,
          validity[name]
        );
      if (!isCurrent()) throw new Error('SQL sources changed during execution');
      const dataset = session.adoptResidentDataset({
        id: resultId,
        schema,
        columns,
        validity,
        ...(timeNames.length ? {timeColumns} : {}),
        schemaMetadata: {'luma.gl.sql': query.sql},
        request,
        cpuReservation: cpuReservation as never,
        gpuReservation: gpuReservation as never,
        destroy: () => {
          for (const buffer of retained) buffer.destroy();
        }
      });
      if (!dataset) throw new Error('SQL result was superseded before publication');
      adopted = true;
      return {dataset, rowCount, materialization: 'resident'};
    } finally {
      compiled.destroy();
      if (!adopted) {
        for (const buffer of scratch) buffer.destroy();
        gpuReservation?.release();
        cpuReservation?.release();
      }
      await session.registry.finishRequest(request);
    }
  }

  destroy(): void {
    this.pendingRelease?.();
    this.pendingRelease = null;
    this.registered = [];
    this.context = null;
    this.signature = '';
  }
}

function getBuffer(data: GPUData): Buffer {
  return data.buffer instanceof Buffer ? data.buffer : data.buffer.buffer;
}

/** Wraps a resident dataset's prepared scalar columns as a borrowed GPU dataframe, or a reason. */
function makeSqlFrame(
  source: KeplerArrowDataset,
  excluded = new Map<string, string>()
): GPUDataFrame | string {
  const vectors: Record<string, GPUVector> = Object.create(null);
  const validity: Record<string, GPUVector<'uint32'>> = Object.create(null);
  const dictionaries: Record<string, readonly unknown[]> = Object.create(null);
  for (const name of Object.keys(source.timeSpanColumns ?? {})) {
    excluded.set(
      name,
      `Column "${name}" contains Arrow durations or intervals unsupported by GPU SQL`
    );
  }
  for (const [name, vector] of Object.entries(source.columns)) {
    if (!vector) continue;
    const columnValidity = getOwnMetadata(source.analytics.validity, name);
    const unaligned = vector.data.some(chunk => chunk.byteOffset % 4 !== 0)
      ? 'values'
      : columnValidity?.data.some(chunk => chunk.byteOffset % 4 !== 0)
        ? 'validity'
        : undefined;
    if (unaligned) {
      excluded.set(name, `Column "${name}" ${unaligned} must be uint32-aligned`);
      continue;
    }
    if (!RESIDENT_SQL_FORMATS.has(vector.format ?? '')) continue;
    vectors[name] = new GPUVector({
      name,
      type: 'data',
      format: vector.format,
      data: vector.data,
      ownsData: false
    });
    if (columnValidity) validity[name] = columnValidity;
    const dictionary = getOwnMetadata(source.prepared.dictionaries, name);
    if (dictionary) dictionaries[name] = dictionary.values;
  }
  if (!Object.keys(vectors).length)
    return excluded.values().next().value ?? 'No scalar resident columns';
  return assembleSqlFrame(vectors, validity, dictionaries);
}

/** Column formats and dictionary labels of a frame, for string and CAST planning. */
function makeSqlTableInfo(name: string, frame: GPUDataFrame): ResidentSqlTableInfo {
  const columns: Record<string, ResidentSqlTableInfo['columns'][string]> = Object.create(null);
  for (const columnName of frame.columnNames) {
    const entry = getOwnMetadata(frame.dictionaries, columnName) as
      | readonly unknown[]
      | {readonly values?: readonly unknown[]}
      | undefined;
    const dictionary = Array.isArray(entry)
      ? entry
      : (entry as {values?: readonly unknown[]} | undefined)?.values;
    columns[columnName] = {
      format: frame.table.gpuVectors[columnName]!.format as 'float32' | 'sint32' | 'uint32',
      ...(dictionary ? {dictionary: dictionary.map(String)} : {})
    };
  }
  return {name, columns};
}

/** Executor for the native SQL explorer: runs on the GPU, then hands the result to the host. */
export function makeNativeSqlGpuExecutor(
  runtime: ResidentSqlGpuRuntime,
  publish: (execution: ResidentSqlExecution) => void | Promise<void>
) {
  let lastDescription = '';
  return {
    planner: runtime.planner,
    describeTables: () => runtime.getRegistration(),
    describeLastResult: () => lastDescription,
    async execute(query: ResidentSqlQuery): Promise<number> {
      const execution = await runtime.execute(query);
      lastDescription =
        execution.materialization === 'resident'
          ? 'GPU-resident'
          : `bounded readback: ${execution.fallbackReason ?? 'unspecified'}`;
      try {
        await publish(execution);
        execution.commit?.();
      } catch (error) {
        await execution.discard?.();
        throw error;
      }
      return execution.rowCount;
    }
  };
}

const SQL_RUNTIMES = new WeakMap<KeplerComputeSession, ResidentSqlGpuRuntime>();

/** One GPU SQL runtime per compute session, so frames survive host re-renders. */
export function getResidentSqlGpuRuntime(session: KeplerComputeSession): ResidentSqlGpuRuntime {
  let runtime = SQL_RUNTIMES.get(session);
  if (!runtime) {
    runtime = new ResidentSqlGpuRuntime(session);
    SQL_RUNTIMES.set(session, runtime);
  }
  return runtime;
}

/** Preserve own metadata keys, including empty maps, at the published Arrow boundary. */
export function materializeResidentSqlArrow<T extends GPUTypeMap>(
  props: ArrowTableFromGPUAnalyticsTableProps<T>
) {
  return makeArrowTableFromGPUAnalyticsTable<T>({
    ...props,
    validity: Object.assign(Object.create(null), props.validity),
    dictionaries: Object.assign(Object.create(null), props.dictionaries)
  });
}

/** User field names must never resolve inherited object properties as metadata. */
function getOwnMetadata<Value>(
  map: Readonly<Record<string, Value>>,
  name: string
): Value | undefined {
  return Object.hasOwn(map, name) ? map[name] : undefined;
}
