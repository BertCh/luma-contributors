// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {parseArguments, runVerificationWorker} from './verify-runs.mjs';

try {
  process.exit(await runVerificationWorker(parseArguments(process.argv.slice(2))));
} catch (error) {
  console.error(error.message);
  process.exit(1);
}
