// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {createExampleViteConfig} from '../../../../../vite.config.shared';

export default createExampleViteConfig({
  config: {
    root: fileURLToPath(new URL('.', import.meta.url)),
    base: './',
    server: {open: false}
  }
});
