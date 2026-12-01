// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {inlineResidentSqlCtes as inlineCtesForSchema} from '../../../examples/deck/kepler-compute/src/resident-sql-plan';

function inlineResidentSqlCtes(sql: string): string {
  return inlineCtesForSchema(sql, name =>
    name === 'trips' || name === 'other'
      ? ['a', 'b', 'fare', 'order', 'where', 'said "order"', 'limit']
      : undefined
  );
}

test('inlines a simple filtered CTE into the main SELECT', () => {
  expect(
    inlineResidentSqlCtes('WITH t AS (SELECT * FROM trips WHERE fare > 5) SELECT a, b FROM t')
  ).toBe('SELECT a, b FROM trips WHERE fare > 5');
});

test('combines CTE and outer predicates and keeps trailing clauses', () => {
  expect(
    inlineResidentSqlCtes(
      'WITH t AS (SELECT a, b FROM trips WHERE a > 1) SELECT a FROM t WHERE b < 3 ORDER BY a LIMIT 5'
    )
  ).toBe('SELECT a FROM trips WHERE (a > 1) AND (b < 3) ORDER BY a LIMIT 5');
});

test('quoted column names stay intact when a CTE predicate is inlined', () => {
  expect(
    inlineResidentSqlCtes(
      'WITH t AS (SELECT * FROM trips WHERE "order" > 5) SELECT "where", "said ""order""" FROM t WHERE "limit" < 3 ORDER BY "said ""order"""'
    )
  ).toBe(
    'SELECT "where", "said ""order""" FROM trips WHERE ("order" > 5) AND ("limit" < 3) ORDER BY "said ""order"""'
  );
});

test('chains CTEs', () => {
  expect(
    inlineResidentSqlCtes(
      'WITH x AS (SELECT * FROM trips WHERE a > 1), y AS (SELECT * FROM x WHERE b > 2) SELECT a FROM y'
    )
  ).toBe('SELECT a FROM trips WHERE (a > 1) AND (b > 2)');
});

test('binds quoted CTE names, including escaped quotes, before removing the definitions', () => {
  expect(inlineResidentSqlCtes('WITH "q""u" AS (SELECT * FROM trips) SELECT * FROM "Q""U"')).toBe(
    'SELECT * FROM trips'
  );
  expect(
    inlineResidentSqlCtes(
      'WITH q AS (SELECT * FROM trips), "p" AS (SELECT * FROM "Q") SELECT * FROM p'
    )
  ).toBe('SELECT * FROM trips');
  expect(inlineResidentSqlCtes('WITH "É" AS (SELECT * FROM trips) SELECT * FROM "é"')).toBe(
    'SELECT * FROM "é"'
  );
});

test('keeps an earlier definition bound to its physical source when a later CTE shadows it', () => {
  expect(
    inlineResidentSqlCtes(
      'WITH first AS (SELECT * FROM other), other AS (SELECT * FROM trips) SELECT * FROM first'
    )
  ).toBe('SELECT * FROM other');
});

test('leaves unsupported shapes unchanged', () => {
  for (const sql of [
    'WITH RECURSIVE t AS (SELECT * FROM trips) SELECT a FROM t',
    'WITH t AS (SELECT a + 1 AS c FROM trips) SELECT c FROM t',
    'WITH t AS (SELECT a FROM trips GROUP BY a) SELECT a FROM t',
    'WITH t AS (SELECT a FROM trips) SELECT t.a FROM t',
    'WITH t AS (SELECT a FROM trips) SELECT * FROM t',
    'WITH t AS (SELECT a FROM trips) SELECT "T".a FROM "T"',
    'WITH t AS (SELECT * FROM trips) SELECT * FROM (SELECT * FROM "T")',
    'WITH t AS (SELECT a FROM trips) SELECT b FROM "T"',
    'SELECT a FROM trips'
  ])
    expect(inlineResidentSqlCtes(sql)).toBe(sql);
});
