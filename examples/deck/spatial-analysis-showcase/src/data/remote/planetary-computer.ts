// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fetchValidated} from './fetch-cache';
import {PLANETARY_COMPUTER} from './providers';

const TOKEN_EXPIRY_MARGIN_MS = 60_000;
const tokens = new Map<string, {token: string; expiry: number}>();

/** Fetches an anonymous collection SAS and keeps it in memory until shortly before expiry. */
export async function getPlanetaryComputerToken(
  collection = 'esa-worldcover',
  signal?: AbortSignal
): Promise<string> {
  signal?.throwIfAborted();
  const cached = tokens.get(collection);
  if (cached && Date.now() + TOKEN_EXPIRY_MARGIN_MS < cached.expiry) return cached.token;

  const url = `${PLANETARY_COMPUTER.tokenUrl}/${encodeURIComponent(collection)}`;
  const {token, expiry} = await fetchValidated(
    PLANETARY_COMPUTER.name,
    url,
    signal,
    async response => {
      const result = (await response.json()) as {token?: string; 'msft:expiry'?: string};
      const expiry = Date.parse(result?.['msft:expiry'] ?? '');
      if (typeof result?.token !== 'string' || !result.token || !(expiry > Date.now())) {
        throw new Error('invalid or expired SAS token');
      }
      return {token: result.token, expiry};
    },
    {redirect: 'error'}
  );
  tokens.set(collection, {token, expiry});
  return token;
}
