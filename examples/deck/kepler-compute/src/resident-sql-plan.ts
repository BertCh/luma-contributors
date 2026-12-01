// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {foldResidentSqlIdentifier, resolveResidentSqlColumnName} from './resident-sql-relations';
import type {GPUVector} from '@luma.gl/graph/gpu-data';
import {
  CompiledGPUDataFrameAggregation,
  CompiledGPUDataFrameGlobalSort,
  CompiledGPUDataFrameGroupedAggregation,
  CompiledGPUDataFrameJoin,
  CompiledGPUDataFrameUnionAll,
  type CompiledGPUDataFrameQuery
} from '@luma.gl/graph/gpu-dataframe';
import type {GPUSQLExplanation} from '@luma.gl/graph/gpu-sql';
import {
  applyResidentSqlEdits,
  decodeResidentSqlIdentifier,
  tokenizeResidentSql,
  type ResidentSqlToken
} from './resident-sql-strings';

/** Scalar storage formats a resident Kepler dataset can adopt. */
export const RESIDENT_SQL_FORMATS: ReadonlySet<string> = new Set(['float32', 'sint32', 'uint32']);

/** How a compiled GPUSQL plan's output reaches a resident dataset. */
export type ResidentSqlMaterializationPlan =
  /** Compacted row ids addressing the result table, with one index chunk per batch. */
  (
    | {
        readonly kind: 'batches';
        readonly rowIndices: GPUVector<'uint32'>;
        readonly selectedCounts: GPUVector<'uint32'>;
      }
    /** Globally ordered row ids addressing the whole result table. */
    | {
        readonly kind: 'global-sort';
        readonly globalRowIndices: GPUVector<'uint32'>;
        readonly globalSelectedCount: GPUVector<'uint32'>;
      }
    /** Aggregate result columns with every row already live. */
    | {readonly kind: 'dense'; readonly rowCount: number}
  ) & {readonly readbackReason?: string};

/**
 * Aggregate selection vectors address the input unless the compiler emitted a result selection.
 * Observed groups always have a result selection. Dense groups and singleton aggregates get one
 * when the SQL has a terminal predicate or page. Prefer global ordering when it is available.
 */
export function planResidentSqlMaterialization(
  compiled: CompiledGPUDataFrameQuery,
  explanation: Pick<GPUSQLExplanation, 'execution' | 'having' | 'page'>
): ResidentSqlMaterializationPlan {
  const rows = planResidentSqlResultRows(compiled, explanation);
  for (const field of compiled.table.schema.fields) {
    const vector = compiled.table.gpuVectors[field.name];
    if (!vector || !RESIDENT_SQL_FORMATS.has(vector.format ?? ''))
      return {...rows, readbackReason: `column "${field.name}" has no resident storage format`};
    const columnValidity = Object.hasOwn(compiled.validity, field.name)
      ? compiled.validity[field.name]
      : undefined;
    if (columnValidity && columnValidity.data.length !== vector.data.length)
      return {...rows, readbackReason: `column "${field.name}" validity is batched differently`};
  }
  return rows;
}

function planResidentSqlResultRows(
  compiled: CompiledGPUDataFrameQuery,
  explanation: Pick<GPUSQLExplanation, 'execution' | 'having' | 'page'>
): ResidentSqlMaterializationPlan {
  if (
    compiled instanceof CompiledGPUDataFrameGlobalSort ||
    compiled instanceof CompiledGPUDataFrameGroupedAggregation ||
    compiled instanceof CompiledGPUDataFrameUnionAll ||
    compiled instanceof CompiledGPUDataFrameJoin
  ) {
    const {globalRowIndices, globalSelectedCount} = compiled;
    if (globalRowIndices && globalSelectedCount)
      return {kind: 'global-sort', globalRowIndices, globalSelectedCount};
  }
  const hasResultSelection =
    explanation.execution === 'observed-grouping' || explanation.having || explanation.page;
  if (
    !hasResultSelection &&
    (compiled instanceof CompiledGPUDataFrameAggregation ||
      compiled instanceof CompiledGPUDataFrameGroupedAggregation)
  )
    return {kind: 'dense', rowCount: compiled.table.numRows};
  return {
    kind: 'batches',
    rowIndices: compiled.rowIndices,
    selectedCounts: compiled.selectedCounts
  };
}

/** Filters unoccupied dictionary slots before native HAVING, ordering and pagination. */
export function filterResidentSqlDenseGroups(sql: string): string {
  let havingEnd: number | undefined;
  let tailStart = sql.length;
  for (const token of getResidentSqlTopLevelTokens(tokenizeResidentSql(sql))) {
    const word = token.text.toUpperCase();
    if (word === 'HAVING') havingEnd = token.end;
    if (word === 'ORDER' || word === 'LIMIT' || word === 'OFFSET' || word === ';') {
      tailStart = token.start;
      break;
    }
  }
  const presence = 'COUNT(*) > 0';
  const prefix = sql.slice(0, havingEnd ?? tailStart).trimEnd();
  const predicate =
    havingEnd === undefined
      ? ` HAVING ${presence}`
      : ` ${presence} AND (${sql.slice(havingEnd, tailStart).trim()})`;
  const tail = sql.slice(tailStart);
  return `${prefix}${predicate}${tail && ` ${tail}`}`;
}

export type ResidentSqlBatchGather = {
  /** Source chunk the batch gathers from, or null when indices address the whole column. */
  readonly sourceChunkIndex: number | null;
  readonly rowCount: number;
};

/**
 * Turns per-batch selected counts into gathers. Empty batches are dropped (a resident chunk needs
 * at least one row); every non-empty batch keeps its own output chunk.
 */
export function planResidentSqlBatchGathers(counts: readonly number[]): {
  readonly gathers: readonly ResidentSqlBatchGather[];
  readonly rowCount: number;
} {
  const gathers: ResidentSqlBatchGather[] = [];
  let rowCount = 0;
  counts.forEach((count, sourceChunkIndex) => {
    if (!count) return;
    gathers.push({sourceChunkIndex, rowCount: count});
    rowCount += count;
  });
  return {gathers, rowCount};
}

const SIMPLE_IDENTIFIER = '(?:"(?:[^"]|"")*"|[A-Za-z_][A-Za-z0-9_]*)';
const SIMPLE_IDENTIFIER_PATTERN = new RegExp(`^${SIMPLE_IDENTIFIER}$`);
const CTE_BODY_PATTERN = new RegExp(
  `^\\s*SELECT\\s+(\\*|${SIMPLE_IDENTIFIER}(?:\\s*,\\s*${SIMPLE_IDENTIFIER})*)\\s+FROM\\s+(${SIMPLE_IDENTIFIER})(?:\\s+WHERE\\s+([\\s\\S]+?))?\\s*;?\\s*$`,
  'i'
);
const CLAUSE_KEYWORDS = new Set(['GROUP', 'HAVING', 'ORDER', 'LIMIT', 'OFFSET', ';']);
const PROJECTED_CTE_SYNTAX =
  /^(SELECT|DISTINCT|FROM|WHERE|AND|OR|NOT|IS|NULL|TRUE|FALSE|GROUP|BY|HAVING|ORDER|ASC|DESC|NULLS|FIRST|LAST|LIMIT|OFFSET)$/i;

function getResidentSqlTopLevelTokens(tokens: readonly ResidentSqlToken[]): ResidentSqlToken[] {
  let depth = 0;
  return tokens.filter(token => {
    if (token.text === '(') depth++;
    else if (token.text === ')') depth--;
    return depth === 0 && token.text !== ')';
  });
}

/** Finds the index of the parenthesis closing the one opened at `start`, skipping quoted text. */
function findClosingParenthesis(sql: string, start: number): number {
  let depth = 0;
  let quote = '';
  for (let index = start; index < sql.length; index++) {
    const character = sql[index];
    if (quote) {
      if (character === quote) quote = '';
    } else if (character === "'" || character === '"') quote = character;
    else if (character === '(') depth++;
    else if (character === ')' && --depth === 0) return index;
  }
  return -1;
}

type SimpleCte = {columns: ReadonlySet<string> | null; base: string; predicate?: string};

/** Resolves the target's source in its CTE scope before substituting any physical table names. */
function mergeSimpleCte(target: string, scope: ReadonlyMap<string, SimpleCte>): string | null {
  let allTokens: ResidentSqlToken[];
  try {
    allTokens = tokenizeResidentSql(target);
  } catch {
    return null;
  }
  // These shapes can introduce additional sources or scopes we cannot resolve here.
  if (
    allTokens.some(
      (token, index) =>
        (index !== 0 && /^(WITH|SELECT|UNION|INTERSECT|EXCEPT|JOIN)$/i.test(token.text)) ||
        (token.text === ';' && index !== allTokens.length - 1)
    )
  )
    return null;
  const tokens = getResidentSqlTopLevelTokens(allTokens);
  const fromIndex = tokens.findIndex(token => token.text.toUpperCase() === 'FROM');
  const from = tokens[fromIndex + 1];
  if (fromIndex < 0 || from?.kind !== 'word' || !SIMPLE_IDENTIFIER_PATTERN.test(from.text))
    return null;
  const trailing = tokens.slice(fromIndex + 2);
  const next = trailing[0]?.text.toUpperCase();
  if (next && next !== 'WHERE' && !CLAUSE_KEYWORDS.has(next)) return null;
  const cte = scope.get(foldResidentSqlIdentifier(decodeResidentSqlIdentifier(from.text)));
  if (!cte) return target;
  // Qualifiers and projected-away columns must not acquire a new binding in the physical table.
  const expressions = allTokens.filter(token => token !== from);
  if (
    expressions.some(
      token =>
        token.text === '.' ||
        (token.kind === 'word' && !SIMPLE_IDENTIFIER_PATTERN.test(token.text)) ||
        (cte.columns &&
          (token.text === '*' ||
            (token.kind === 'word' &&
              !PROJECTED_CTE_SYNTAX.test(token.text) &&
              !cte.columns.has(
                foldResidentSqlIdentifier(decodeResidentSqlIdentifier(token.text))
              ))))
    )
  )
    return null;
  const edits = [{start: from.start, end: from.end, text: cte.base}];
  if (cte.predicate) {
    const where = next === 'WHERE' ? trailing[0] : undefined;
    const end =
      trailing.find(token => CLAUSE_KEYWORDS.has(token.text.toUpperCase()))?.start ?? target.length;
    if (where) {
      const predicate = target.slice(where.end, end).trim();
      edits.push({
        start: where.end,
        end,
        text: ` (${cte.predicate}) AND (${predicate}) `
      });
    } else {
      edits.push({start: from.end, end: from.end, text: ` WHERE ${cte.predicate}`});
    }
  }
  return applyResidentSqlEdits(target, edits);
}

/**
 * Inlines non-recursive CTEs of the form `name AS (SELECT * | columns FROM table [WHERE p])`
 * into single-source SELECTs. Keeps the original statement when source binding or projection
 * cannot be preserved.
 */
export function inlineResidentSqlCtes(
  sql: string,
  findSourceColumns: (name: string) => readonly string[] | undefined
): string {
  const withMatch = /^\s*WITH\s+/i.exec(sql);
  if (!withMatch || /^\s*WITH\s+RECURSIVE\b/i.test(sql)) return sql;
  // Comments can change the boundary of a predicate as it is moved into the outer statement.
  if (
    sql
      .match(/"(?:[^"]|"")*"|'(?:[^']|'')*'|--|\/\*/g)
      ?.some(token => token.length === 2 && (token === '--' || token === '/*'))
  )
    return sql;
  let position = withMatch[0].length;
  const definitions: {name: string; body: string}[] = [];
  while (true) {
    const header = new RegExp(`^(${SIMPLE_IDENTIFIER})\\s+AS\\s*\\(`, 'i').exec(
      sql.slice(position)
    );
    if (!header) return sql;
    const open = position + header[0].length - 1;
    const close = findClosingParenthesis(sql, open);
    if (close < 0) return sql;
    definitions.push({name: header[1], body: sql.slice(open + 1, close)});
    position = close + 1;
    const separator = /^\s*,\s*/.exec(sql.slice(position));
    if (!separator) break;
    position += separator[0].length;
  }
  const main = sql.slice(position);
  if (!/^\s*SELECT\b/i.test(main)) return sql;
  const scope = new Map<string, SimpleCte>();
  for (const definition of definitions) {
    const name = foldResidentSqlIdentifier(decodeResidentSqlIdentifier(definition.name));
    if (scope.has(name)) return sql;
    const body = mergeSimpleCte(definition.body, scope);
    const match = body && CTE_BODY_PATTERN.exec(body);
    if (!match) return sql;
    const predicate = match[3]?.trim();
    if (
      predicate &&
      getResidentSqlTopLevelTokens(tokenizeResidentSql(predicate)).some(token =>
        CLAUSE_KEYWORDS.has(token.text.toUpperCase())
      )
    )
      return sql;
    const base = match[2];
    const sourceColumns = findSourceColumns(
      foldResidentSqlIdentifier(decodeResidentSqlIdentifier(base))
    );
    if (!sourceColumns) return sql;
    const wildcard = match[1] === '*';
    const projection = wildcard
      ? sourceColumns
      : tokenizeResidentSql(match[1])
          .filter(token => token.kind === 'word')
          .map(token => decodeResidentSqlIdentifier(token.text));
    const columns = new Set(projection.map(foldResidentSqlIdentifier));
    // DuckDB renames duplicates in a CTE and binds even projected columns the outer SELECT drops.
    if (
      columns.size !== projection.length ||
      (!wildcard && projection.some(column => !resolveResidentSqlColumnName(sourceColumns, column)))
    )
      return sql;
    scope.set(name, {columns: wildcard ? null : columns, base, predicate});
  }
  return mergeSimpleCte(main, scope)?.trim() ?? sql;
}
