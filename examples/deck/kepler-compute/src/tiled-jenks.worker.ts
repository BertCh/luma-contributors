// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NativeJenksWorkerResponse, TiledJenksWorkerMessage} from './native-jenks-breaks';
import {computeTiledJenksBreaks} from './tiled-jenks-breaks';

const controller = new AbortController();
self.onmessage = async (event: MessageEvent<TiledJenksWorkerMessage>) => {
  if ('cancel' in event.data) {
    controller.abort();
    return;
  }
  let response: NativeJenksWorkerResponse;
  try {
    response = {breaks: await computeTiledJenksBreaks(event.data, controller.signal)};
  } catch (error) {
    response = {error: error instanceof Error ? error.message : String(error)};
  }
  // Terminal acknowledgement: the GPU fence has settled and the resources have been destroyed.
  self.postMessage(response);
};
