// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {loadMolmoReferenceAnswer, loadMolmoReferenceManifest} from './reference-loader';
import {
  getMolmoReferencePinhole,
  selectMolmoReferenceCamera,
  selectMolmoReferenceQuestion
} from './reference-evaluation';
import {createTrackMaskReplay} from './track-mask-replay';
import {
  SYNTHETIC_ANSWER,
  SYNTHETIC_HEIGHT,
  SYNTHETIC_MASK,
  SYNTHETIC_WIDTH
} from './synthetic-fixture';

const fileInput = document.querySelector<HTMLInputElement>('#answer-file')!;
const manifestInput = document.querySelector<HTMLInputElement>('#manifest-file')!;
const evaluationButton = document.querySelector<HTMLButtonElement>('#track-mask-replay')!;
const evaluationOutput = document.querySelector<HTMLElement>('#track-mask-result')!;
const replayButton = document.querySelector<HTMLButtonElement>('#replay')!;
const status = document.querySelector<HTMLElement>('#status')!;
const output = document.querySelector<HTMLElement>('#answer')!;
const scene = document.querySelector<HTMLElement>('#scene')!;
const canvas = document.querySelector<HTMLCanvasElement>('#box')!;
canvas.width = SYNTHETIC_WIDTH;
canvas.height = SYNTHETIC_HEIGHT;
const context = canvas.getContext('2d')!;

for (const [row, pixels] of SYNTHETIC_MASK.entries()) {
  for (const [column, foreground] of pixels.entries()) {
    context.fillStyle = foreground ? '#d63a42' : '#29343a';
    context.fillRect(column, row, 1, 1);
  }
}

let currentLoad = 0;

async function displayAnswer(file: File, manifestFile?: File): Promise<void> {
  const loadNumber = ++currentLoad;
  scene.hidden = true;
  output.textContent = '';
  status.textContent = `Reading ${file.name}…`;
  try {
    const manifest = manifestFile && (await loadMolmoReferenceManifest(manifestFile));
    const entry =
      manifest &&
      manifest.entries.find(candidate => candidate.answer.split('/').at(-1) === file.name);
    if (manifest && !entry) throw new Error('The manifest has no entry for this grounding file.');
    const answer = await loadMolmoReferenceAnswer(file, entry);
    const camera = entry && selectMolmoReferenceCamera(entry, answer);
    const questions = entry
      ? entry.questions.map((question, index) => ({
          capability: question.capability,
          status: question.status,
          ...(question.error && {error: question.error}),
          ...(question.tokenLimitReached && {tokenLimitReached: true}),
          media: question.media.map(media => {
            const selected = selectMolmoReferenceQuestion(entry, answer, index, media);
            return {name: media, index: selected.mediaIndex, complete: selected.complete};
          })
        }))
      : undefined;
    if (loadNumber !== currentLoad) return;
    status.textContent = `${file.name} passed the spatial query reader.`;
    output.textContent = JSON.stringify(
      entry && camera
        ? {
            media: entry.media,
            questions,
            camera: {
              ...camera,
              pinholes: camera.complete
                ? camera.predictions.map(prediction =>
                    getMolmoReferencePinhole(prediction, entry.width, entry.height)
                  )
                : []
            },
            answer
          }
        : answer,
      null,
      2
    );
  } catch (error) {
    if (loadNumber !== currentLoad) return;
    status.textContent = `${file.name}: ${error instanceof Error ? error.message : String(error)}`;
  }
}

function showReplay(): void {
  void displayAnswer(
    new File([JSON.stringify(SYNTHETIC_ANSWER)], 'synthetic-box.json', {type: 'application/json'})
  );
  scene.hidden = false;
  fileInput.value = '';
  manifestInput.value = '';
}

function displaySelection(): void {
  const file = fileInput.files?.[0];
  if (file) void displayAnswer(file, manifestInput.files?.[0]);
}

async function showTrackMaskReplay(): Promise<void> {
  evaluationButton.disabled = true;
  evaluationOutput.textContent = 'Running the synthetic track and mask evaluation…';
  try {
    const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
    try {
      const replay = createTrackMaskReplay(device);
      try {
        const result = await replay.run();
        if (result.masksCertified !== 1 || result.hota === undefined) {
          throw new Error('The replay did not produce complete evaluation results.');
        }
        evaluationOutput.textContent =
          `Mask IoU by ID — ${result.trackIds[0]}: ${result.maskIoU[0].toFixed(3)}, ` +
          `${result.trackIds[2]}: ${result.maskIoU[1].toFixed(3)}. Point-distance HOTA ${result.hota.hota.toFixed(3)}.`;
      } finally {
        replay.destroy();
      }
    } finally {
      device.destroy();
    }
  } catch (error) {
    evaluationOutput.textContent = error instanceof Error ? error.message : String(error);
  } finally {
    evaluationButton.disabled = false;
  }
}

fileInput.addEventListener('change', displaySelection);
manifestInput.addEventListener('change', displaySelection);
replayButton.addEventListener('click', showReplay);
evaluationButton.addEventListener('click', () => void showTrackMaskReplay());
showReplay();
