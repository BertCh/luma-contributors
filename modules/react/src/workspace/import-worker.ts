// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readImport, type ImportRequest, type ImportResponse} from './import-file';

function send(response: ImportResponse) {
  self.postMessage(response);
}

self.onmessage = async ({data}: MessageEvent<ImportRequest>) => {
  try {
    const preview = await readImport(data, (fraction, message) => send({fraction, message}));
    send({fraction: 0.92, message: 'Preparing preview'});
    // Remapping rereads the File. Do not clone a second copy of every row into the UI.
    if (preview.table) preview.table.data = preview.table.data.slice(0, 5);
    send({preview});
  } catch (error) {
    send({error: error instanceof Error ? error.message : String(error)});
  }
};
