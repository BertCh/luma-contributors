// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {playwright} from '@vitest/browser-playwright';
import {defineConfig} from 'vitest/config';
import {getVerificationBrowserConfiguration} from '../../../scripts/verification-policy.mjs';
import {getModuleAliases, getModuleImportPaths} from '../../vite.config.shared';

const browser = getVerificationBrowserConfiguration();
const example = fileURLToPath(new URL('.', import.meta.url));
const repository = fileURLToPath(new URL('../../..', import.meta.url));

export default defineConfig({
  root: example,
  resolve: {alias: getModuleAliases(), dedupe: getModuleImportPaths()},
  optimizeDeps: {exclude: [...getModuleImportPaths(), '@loaders.gl/images/image']},
  server: {fs: {allow: [repository]}},
  test: {
    fileParallelism: false,
    projects: [
      {
        extends: true,
        test: {name: 'node', include: ['test/**/*.node.spec.ts'], allowOnly: false}
      },
      {
        extends: true,
        test: {
          name: 'headless',
          include: ['test/**/*.spec.ts'],
          exclude: ['test/**/*.node.spec.ts'],
          allowOnly: false,
          browser: {
            enabled: true,
            headless: true,
            provider: playwright({
              launchOptions: {channel: browser.channel, args: browser.launchArguments}
            }),
            instances: [{browser: 'chromium'}]
          }
        }
      }
    ]
  }
});
