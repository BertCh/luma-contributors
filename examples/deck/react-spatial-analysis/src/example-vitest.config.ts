// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {defineConfig} from 'vitest/config';
import {getModuleAliases} from '../../../vite.config.shared.ts';

export default defineConfig({
  root: fileURLToPath(new URL('../', import.meta.url)),
  resolve: {alias: getModuleAliases(), dedupe: ['react', 'react-dom']},
  test: {
    name: 'node',
    include: ['src/*.node.spec.ts'],
    environment: 'node',
    maxWorkers: 1,
    allowOnly: false
  }
});
