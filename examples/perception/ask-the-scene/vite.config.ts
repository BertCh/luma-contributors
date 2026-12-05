// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createExampleViteConfig} from '../../vite.config.shared';

export default createExampleViteConfig({
  websiteExampleName: 'ask-the-scene',
  config: {optimizeDeps: {exclude: ['@loaders.gl/images/image']}}
});
