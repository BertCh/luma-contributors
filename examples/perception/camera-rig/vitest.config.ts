// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {playwright} from '@vitest/browser-playwright';
import {defineConfig} from 'vitest/config';
import {getVerificationBrowserConfiguration} from '../../../scripts/verification-policy.mjs';
import {getModuleAliases} from '../../vite.config.shared';

const browserConfiguration = getVerificationBrowserConfiguration();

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
          include: ['replay.spec.ts'],
          allowOnly: false,
          fileParallelism: false,
          browser: {
            enabled: true,
            provider: playwright({
              launchOptions: {
                channel: browserConfiguration.channel,
                args: browserConfiguration.launchArguments
              }
            }),
            instances: [{browser: 'chromium', headless: true}]
          }
        }
      }
    ]
  }
});
