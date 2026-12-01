// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {expect, it} from 'vitest';
import {
  ANALYSIS_DOC_PAGES,
  getSidebarPageIssues,
  readDocPage,
  REPOSITORY_ROOT
} from './doc-program';
import {DOCUMENTED_PAGE_HEADINGS} from './documented-page-headings';

type SidebarItem = string | {label: string; items: SidebarItem[]};

it('publishes the analysis model as a starting point in the root API navigation', () => {
  const navigation = JSON.parse(
    readFileSync(join(REPOSITORY_ROOT, 'docs/table-of-contents.json'), 'utf8')
  ) as SidebarItem[];
  const analysis = navigation.find(
    item => typeof item !== 'string' && item.label === '@luma-contributors/analysis'
  );
  const start = typeof analysis === 'object' ? analysis.items[0] : undefined;

  expect(start).toMatchObject({
    label: 'Start and choose',
    items: expect.arrayContaining(['api/model'])
  });
  expect(readDocPage('README.md')).toContain('](./model.md)');
  expect(ANALYSIS_DOC_PAGES).toContain('model.md');
  expect(getSidebarPageIssues().filter(issue => issue.startsWith('model.md:'))).toEqual([]);
  expect(DOCUMENTED_PAGE_HEADINGS['model.md']).toEqual([]);
});
