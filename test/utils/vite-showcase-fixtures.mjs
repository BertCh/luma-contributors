// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isManagedShowcaseDataset, readShowcaseFixtureResponse} from './showcase-fixtures.mjs';

export function serveShowcaseFixtures() {
  return {
    name: 'showcase-test-fixtures',
    configureServer(server) {
      server.middlewares.use('/data', async (request, response, next) => {
        const [pathname] = request.url.split('?');
        const match = /^\/([^/]+)\/([^/]+)$/.exec(pathname);
        if (!match || !isManagedShowcaseDataset(match[1])) return next();

        const [, datasetId, file] = match;
        try {
          const fixture = await readShowcaseFixtureResponse(datasetId, file);
          response.setHeader('Content-Type', fixture.contentType);
          response.end(fixture.body);
        } catch (error) {
          response.statusCode = error.code && error.code !== 'ENOENT' ? 500 : 404;
          response.end(`Showcase fixture ${datasetId}/${file}: ${error.message}`);
        }
      });
    }
  };
}
