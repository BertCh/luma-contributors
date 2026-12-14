// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUVectorWGSLLayout,
  type GPUVectorWGSLFormat,
  type GPUVectorWGSLLayout
} from '@luma.gl/graph/api';

// Kernel bindings address scalar words, including the three consecutive words of a packed vec3.
// Cache the twelve supported layouts so repeated dispatches don't rebuild shader block layouts.
const wordLayouts = new Map<string, Readonly<GPUVectorWGSLLayout>>();

function isAnalysisWordFormat(format: string): format is GPUVectorWGSLFormat {
  return typeof format === 'string' && /^(?:float32|sint32|uint32)(?:x[234])?$/.test(format);
}

/** Layout for packed analysis ports. List and subword formats require a different accessor. @internal */
export function getAnalysisWordLayout(format: string): Readonly<GPUVectorWGSLLayout> | undefined {
  const cached = wordLayouts.get(format);
  if (cached) return cached;
  if (!isAnalysisWordFormat(format)) return undefined;
  const layout = Object.freeze(getGPUVectorWGSLLayout(format));
  wordLayouts.set(format, layout);
  return layout;
}
