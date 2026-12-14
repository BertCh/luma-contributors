// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {loadEnv, type Plugin} from 'vite';
import {
  LOCAL_ASSISTANT_PATH,
  requestSuggestion
} from '../../../modules/react/src/workspace/processing/openai-request.ts';

/** Only the loopback development server in staging mode may use the environment key. */
export function localAssistantPlugin(): Plugin {
  let token: string | undefined;
  return {
    name: 'atlas-local-assistant',
    apply: (_config, environment) =>
      environment.command === 'serve' && !environment.isPreview && environment.mode === 'staging',
    config(config) {
      const host = config.server?.host ?? 'localhost';
      if (host !== 'localhost' && host !== '127.0.0.1' && host !== '::1') return;
      const directory = fileURLToPath(new URL('.', import.meta.url));
      token = loadEnv('staging', directory, 'OPENAI_API_KEY')['OPENAI_API_KEY']?.trim();
      return token ? {define: {__ATLAS_LOCAL_OPENAI__: 'true'}} : undefined;
    },
    configureServer(server) {
      if (!token) return;
      const key = token;
      server.middlewares.use(LOCAL_ASSISTANT_PATH, async (request, response) => {
        const {host, origin} = request.headers;
        const protocol = server.config.server.https ? 'https' : 'http';
        const address = request.socket.remoteAddress;
        response.setHeader('Cache-Control', 'no-store');
        if (
          (address !== '127.0.0.1' && address !== '::1' && address !== '::ffff:127.0.0.1') ||
          !host ||
          !/^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/.test(host) ||
          origin !== protocol + '://' + host ||
          request.method !== 'POST' ||
          request.headers['content-type'] !== 'application/json'
        ) {
          response.writeHead(403).end();
          return;
        }

        const controller = new AbortController();
        response.on('close', () => controller.abort());
        try {
          let body = '';
          request.setEncoding('utf8');
          for await (const chunk of request) {
            body += chunk;
            if (body.length > 256 * 1024) {
              response.writeHead(413).end();
              return;
            }
          }
          const {question, input, observations, history} = JSON.parse(body);
          if (
            typeof question !== 'string' ||
            !question.trim() ||
            question.length > 2000 ||
            !input ||
            !Array.isArray(observations) ||
            !Array.isArray(history) ||
            history.length > 8 ||
            observations.length > 12
          ) {
            response.writeHead(400).end();
            return;
          }
          // Rebuild the fixed model request. No URLs, headers or API options come from the client.
          const result = await requestSuggestion(
            {question, input, observations, history},
            key,
            controller.signal
          );
          if (!result.ok) {
            response.writeHead(result.status).end();
            return;
          }
          const text = await result.text();
          response.writeHead(200, {'Content-Type': 'application/json'}).end(text);
        } catch (error) {
          response.writeHead(error instanceof SyntaxError ? 400 : 502).end();
        }
      });
    }
  };
}
