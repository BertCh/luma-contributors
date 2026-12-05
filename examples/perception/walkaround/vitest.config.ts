// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {playwright} from '@vitest/browser-playwright';
import {defineConfig} from 'vitest/config';
import {getModuleAliases, getModuleImportPaths} from '../../vite.config.shared';

const paths = 'examples/perception/walkaround';
const nodeSpec = `${paths}/walkaround.node.spec.ts`;

export default defineConfig({
  resolve: {alias: getModuleAliases(), dedupe: getModuleImportPaths()},
  optimizeDeps: {exclude: getModuleImportPaths()},
  test: {
    projects: [
      {extends: true, test: {name: 'walkaround-node', include: [nodeSpec], allowOnly: false}},
      {
        extends: true,
        test: {
          name: 'walkaround-headless',
          include: [`${paths}/walkaround.spec.ts`],
          fileParallelism: false,
          allowOnly: false,
          browser: {
            enabled: true,
            headless: true,
            provider: playwright({
              launchOptions: {args: ['--enable-unsafe-webgpu']}
            }),
            instances: [{browser: 'chromium'}]
          }
        }
      }
    ]
  }
});
