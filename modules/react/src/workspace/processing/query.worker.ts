// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runProjectedQuery} from './query-engine';
import type {ProjectedQueryRequest} from './query-schema';

self.onmessage = ({data}: {data: ProjectedQueryRequest}) => {
  try {
    self.postMessage({dataset: runProjectedQuery(data)});
  } catch (error) {
    self.postMessage({error: error instanceof Error ? error.message : String(error)});
  }
};
