// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import type {Plugin} from 'vite';
import {deliverBixiFlows} from '../../../scripts/data-cache/bixi-flow-delivery.mjs';
import {createExampleViteConfig} from '../../vite.config.shared';
import {prepareSentinelDisplay, readPreparedAsset} from './scripts/prepare-sentinel-display.mjs';
import {DISPLAY_DELIVERY_PATH} from './src/data/remote/display-delivery';

/** Identifies the emitted code, including the compiled graph package actually bundled. */
function recordBuildEvidence(): Plugin {
  return {
    name: 'showcase-build-evidence',
    writeBundle(options, bundle) {
      const files = Object.keys(bundle)
        .sort()
        .map(fileName => {
          const content = readFileSync(join(options.dir!, fileName));
          return {
            fileName,
            bytes: Buffer.byteLength(content),
            sha256: createHash('sha256').update(content).digest('hex')
          };
        });
      writeFileSync(
        join(options.dir!, 'build-evidence.json'),
        `${JSON.stringify(
          {
            schemaVersion: 1,
            builtAt: new Date().toISOString(),
            bundleSha256: createHash('sha256').update(JSON.stringify(files)).digest('hex'),
            scope: 'Emitted chunks and assets; public dataset files use their dataset manifests.',
            files
          },
          null,
          2
        )}\n`
      );
    }
  };
}

/** Prepare before development serving, or emit separate files for static hosting. */
function deliverSentinelDisplay(): Plugin {
  return {
    name: 'showcase-display-delivery',
    async configureServer(server) {
      const prefix = `${server.config.base}${DISPLAY_DELIVERY_PATH}/`;
      const failures = new Map<string, Error>();
      const skipPreparation = process.env['SHOWCASE_SKIP_DISPLAY_PREPARATION'] === '1';
      const deliveries = skipPreparation
        ? {}
        : await prepareSentinelDisplay({
            onDatasetError(dataset, error) {
              failures.set(dataset, error);
              server.config.logger.error(error.message);
            }
          });
      server.middlewares.use(async (request, response, next) => {
        if (!request.url?.startsWith(prefix)) return next();
        const name = request.url.slice(prefix.length).split('?')[0];
        const dataset = name.split('/')[0];
        try {
          const failure = failures.get(dataset);
          if (failure) throw failure;
          const delivery = Object.hasOwn(deliveries, dataset) && deliveries[dataset];
          const asset = delivery && Object.hasOwn(delivery.assets, name) && delivery.assets[name];
          if (!delivery || !asset) {
            response.statusCode = skipPreparation ? 503 : 404;
            response.end(`Showcase display asset unavailable: ${name}`);
            return;
          }
          const bytes = await readPreparedAsset(delivery.directory, name, asset);
          response.setHeader(
            'Content-Type',
            name.endsWith('.png') ? 'image/png' : 'application/octet-stream'
          );
          response.setHeader('Content-Length', bytes.byteLength);
          response.end(bytes);
        } catch (error) {
          server.config.logger.error(String(error));
          response.statusCode = 502;
          response.end(String(error));
        }
      });
    },
    async generateBundle() {
      const deliveries = await prepareSentinelDisplay();
      for (const {directory, assets} of Object.values(deliveries)) {
        for (const [name, asset] of Object.entries(assets)) {
          this.emitFile({
            type: 'asset',
            fileName: `${DISPLAY_DELIVERY_PATH}/${name}`,
            source: await readPreparedAsset(directory, name, asset)
          });
        }
      }
    }
  };
}

const websiteBaseUrl = process.env['WEBSITE_BASE_URL'] || '/';

export default createExampleViteConfig({
  config: {
    // examples/deck/arrow-deck.ts and deck-example-device.ts sit outside this example; resolve their
    // deck.gl imports to this example's deck.gl 9.4 rather than the root copy kepler-compute hoists.
    resolve: {dedupe: ['@deck.gl/core', '@deck.gl/layers']},
    base: websiteBaseUrl,
    build: {
      rolldownOptions: {
        input: {
          showcase: fileURLToPath(new URL('./index.html', import.meta.url)),
          radiantCourtyard: fileURLToPath(
            new URL('./src/scenes/radiant-courtyard/index.html', import.meta.url)
          ),
          earthSimulator: fileURLToPath(new URL('./earth-simulator/index.html', import.meta.url))
        }
      }
    },
    plugins: [deliverSentinelDisplay(), deliverBixiFlows(), recordBuildEvidence()],
    server: {port: 5312, strictPort: true, open: false}
  }
});
