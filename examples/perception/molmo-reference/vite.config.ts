// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {playwright} from '@vitest/browser-playwright';
import {defineConfig} from 'vitest/config';

export default defineConfig({
  root: fileURLToPath(new URL('.', import.meta.url)),
  base: './',
  server: {fs: {allow: [fileURLToPath(new URL('../../..', import.meta.url))]}},
  test: {
    projects: [
      {extends: true, test: {name: 'node', include: ['*.node.spec.ts'], allowOnly: false}},
      {
        extends: true,
        test: {
          name: 'headless',
          include: ['*.spec.ts'],
          exclude: ['*.node.spec.ts'],
          allowOnly: false,
          browser: {
            enabled: true,
            headless: true,
            provider: playwright({
              launchOptions: {
                channel: 'chromium',
                args: [
                  '--enable-unsafe-webgpu',
                  '--ignore-gpu-blocklist',
                  ...(process.env['CI'] && process.platform === 'linux'
                    ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
                    : [])
                ]
              }
            }),
            instances: [{browser: 'chromium'}]
          }
        }
      }
    ]
  }
});
