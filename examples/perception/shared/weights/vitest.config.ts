// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {fileURLToPath} from 'node:url';
import {playwright} from '@vitest/browser-playwright';
import {defineConfig} from 'vitest/config';
import {getModuleAliases} from '../../../vite.config.shared';

export default defineConfig({
  root: fileURLToPath(new URL('.', import.meta.url)),
  resolve: {alias: getModuleAliases()},
  test: {
    projects: [
      {extends: true, test: {name: 'node', include: ['*.node.spec.ts'], allowOnly: false}},
      {
        extends: true,
        test: {
          name: 'headless',
          include: ['perception-weight-cache.spec.ts'],
          allowOnly: false,
          browser: {
            enabled: true,
            provider: playwright(),
            instances: [{browser: 'chromium', headless: true}]
          }
        }
      }
    ]
  }
});
