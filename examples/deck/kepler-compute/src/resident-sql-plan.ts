// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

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
const CTE_BODY_PATTERN = new RegExp(
  `^\\s*SELECT\\s+(\\*|${SIMPLE_IDENTIFIER}(?:\\s*,\\s*${SIMPLE_IDENTIFIER})*)\\s+FROM\\s+(${SIMPLE_IDENTIFIER})(?:\\s+WHERE\\s+([\\s\\S]+?))?\\s*;?\\s*$`,
  'i'
);
const CLAUSE_KEYWORDS = new Set(['GROUP', 'ORDER', 'LIMIT', ';']);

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

type SimpleCte = {name: string; star: boolean; base: string; predicate?: string};

/** Splices one simple CTE into a SELECT, or returns null when it cannot be merged exactly. */
function mergeSimpleCte(target: string, cte: SimpleCte): string | null {
  const name = cte.name.toLowerCase();
  let allTokens: ResidentSqlToken[];
  try {
    allTokens = tokenizeResidentSql(target);
  } catch {
    return null;
  }
  if (
    allTokens.some((token, index) => {
      const text = token.text.toLowerCase();
      return text.startsWith(`${name}.`) || (text === name && allTokens[index + 1]?.text === '.');
    })
  )
    return null;
  if (cte.star === false && /^\s*SELECT\s+\*/i.test(target)) return null;
  const tokens = getResidentSqlTopLevelTokens(allTokens);
  const findReference = (keyword: string) => {
    const index = tokens.findIndex(
      (token, index) =>
        token.text.toUpperCase() === keyword && tokens[index + 1]?.text.toLowerCase() === name
    );
    return index < 0 ? undefined : tokens[index + 1];
  };
  const from = findReference('FROM');
  const join = findReference('JOIN');
  // A filtered CTE on the join side would change which right rows match.
  if (join && cte.predicate) return null;
  const edits = [from, join].flatMap(token =>
    token ? [{start: token.start, end: token.end, text: cte.base}] : []
  );
  if (from && cte.predicate) {
    const trailing = tokens.filter(token => token.start >= from.end);
    const where = trailing.find(token => token.text.toUpperCase() === 'WHERE');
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
      const start = from.end + target.slice(from.end, end).trimEnd().length;
      edits.push({start, end, text: ` WHERE ${cte.predicate} `});
    }
  }
  return applyResidentSqlEdits(target, edits);
}

/**
 * Inlines non-recursive CTEs of the form `name AS (SELECT * | columns FROM table [WHERE p])` into
 * the statements that use them, so GPU planning sees a plain SELECT. CTEs with expressions,
 * aliases, aggregates, joins, ordering or limits, recursive CTEs, and qualified references to the
 * CTE name are left alone, so the statement keeps its original text and routes as before.
 */
export function inlineResidentSqlCtes(sql: string): string {
  const withMatch = /^\s*WITH\s+/i.exec(sql);
  if (!withMatch || /^\s*WITH\s+RECURSIVE\b/i.test(sql)) return sql;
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
  let main = sql.slice(position);
  if (!/^\s*SELECT\b/i.test(main)) return sql;
  const bodies = definitions.map(definition => definition.body);
  for (let index = 0; index < definitions.length; index++) {
    const match = CTE_BODY_PATTERN.exec(bodies[index]);
    if (!match) return sql;
    const cte: SimpleCte = {
      name: definitions[index].name,
      star: match[1] === '*',
      base: match[2],
      ...(match[3] ? {predicate: match[3].trim()} : {})
    };
    for (let later = index + 1; later < bodies.length; later++) {
      const merged = mergeSimpleCte(bodies[later], cte);
      if (merged === null) return sql;
      bodies[later] = merged;
    }
    const mergedMain = mergeSimpleCte(main, cte);
    if (mergedMain === null) return sql;
    main = mergedMain;
  }
  return main.trim();
}
