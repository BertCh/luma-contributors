// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Keep full entry URLs working and let an explicit base mount the example at a site path. */
export function resolveExampleUrl(entryUrl, basePath) {
  const exampleUrl = new URL(entryUrl);
  if (basePath !== undefined) {
    if (!basePath.startsWith('/') || basePath.startsWith('//') || /[?#\\]/.test(basePath)) {
      throw new Error('--base must be an absolute site path, such as /example/.');
    }
    exampleUrl.pathname = basePath.endsWith('/') ? basePath : `${basePath}/`;
  }
  return exampleUrl;
}
