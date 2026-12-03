// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {join} from 'node:path';
import {BIXI_FLOWS_ID} from './bixi-flows.mjs';
import {prepareShowcaseBixiFlows} from './fetch-data.mjs';

const DATA_PATH = `data/${BIXI_FLOWS_ID}/`;

/** Prepare before serving or emitting the existing dataset URLs. */
export function deliverBixiFlows() {
  return {
    name: 'showcase-bixi-flow-delivery',
    enforce: 'pre',
    configureServer(server) {
      const fixturesOnly = process.env['SHOWCASE_SKIP_DISPLAY_PREPARATION'] === '1';
      const publishedDirectory = server.config.publicDir
        ? join(server.config.publicDir, DATA_PATH)
        : undefined;
      let preparation;
      function prepare() {
        preparation ??= prepareShowcaseBixiFlows({
          publishedDirectory,
          allowProvider: !fixturesOnly
        }).catch(failure => {
          if (!fixturesOnly) {
            server.config.logger.error(`${BIXI_FLOWS_ID} preparation failed: ${failure.message}`);
          }
          return {failure};
        });
        return preparation;
      }
      // Start preparing for the first BIXI request without delaying unrelated scenes.
      if (!fixturesOnly) void prepare();
      const prefix = `${server.config.base}${DATA_PATH}`;
      server.middlewares.use(async (request, response, next) => {
        const pathname = request.url?.split('?')[0];
        if (!pathname?.startsWith(prefix)) return next();
        const filename = pathname.slice(prefix.length);
        if (!/^[A-Za-z]+\.bin$/.test(filename)) return next();
        const prepared = await prepare();
        if ('failure' in prepared) {
          response.statusCode = fixturesOnly ? 503 : 502;
          response.end(`${BIXI_FLOWS_ID} preparation failed: ${prepared.failure.message}`);
          return;
        }
        const bytes = prepared.columns.get(filename);
        if (!bytes) {
          response.statusCode = 404;
          response.end(`${BIXI_FLOWS_ID}: unknown column ${filename}`);
          return;
        }
        response.setHeader('Content-Type', 'application/octet-stream');
        response.setHeader('Content-Length', bytes.length);
        response.end(request.method === 'HEAD' ? undefined : bytes);
      });
    },
    async generateBundle() {
      const {columns} = await prepareShowcaseBixiFlows();
      for (const [filename, bytes] of columns) {
        this.emitFile({type: 'asset', fileName: `${DATA_PATH}${filename}`, source: bytes});
      }
    }
  };
}
