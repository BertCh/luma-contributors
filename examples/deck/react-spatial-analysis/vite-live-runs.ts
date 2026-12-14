// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {stat} from 'node:fs/promises';
import {dirname} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {normalizePath, type Plugin} from 'vite';
import type {LiveRunEntry} from './src/live-runs.ts';

const ENTRIES_DIRECTORY = normalizePath(
  fileURLToPath(new URL('../../../website/src/catalog/entries', import.meta.url))
);

/** Keep the website's code samples, property tables and other page details out of the example. */
export function liveRunsPlugin(): Plugin {
  return {
    name: 'react-spatial-analysis-live-runs',
    async load(id) {
      if (!id.endsWith('.ts?live-run')) return null;
      const file = id.split('?')[0];
      if (dirname(file) !== ENTRIES_DIRECTORY) return null;

      // The authored groups have only type imports. Node can load them directly. Include the
      // revision so a dev-server edit reads the new group instead of Node's cached module.
      const url = pathToFileURL(file);
      url.searchParams.set('revision', String((await stat(file)).mtimeMs));
      const {entries}: {entries: LiveRunEntry[]} = await import(url.href);
      const summaries = entries.map(
        ({id, importPath, symbol, title, summary, explanation, preview}): LiveRunEntry => ({
          id,
          importPath,
          symbol,
          title,
          summary,
          explanation,
          preview
        })
      );
      return `export const entries = ${JSON.stringify(summaries)};`;
    }
  };
}
