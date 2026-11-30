// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LabOrbit, LabSize} from './lab-camera';
import type {LabLensId} from './lab-lenses';
import type {LabSettings} from './lab-pipeline';
import type {LabPosition, LabScene} from './lab-scene';

export function element<ElementType extends HTMLElement>(id: string): ElementType {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing lab element ${id}.`);
  return found as ElementType;
}

function rangeControl(
  label: string,
  value: number,
  minimum: number,
  maximum: number,
  step: number,
  unit: string,
  change: (value: number) => void
): HTMLLabelElement {
  const row = document.createElement('label');
  row.className = 'control';
  const caption = document.createElement('span');
  caption.textContent = label;
  const output = document.createElement('output');
  const input = document.createElement('input');
  input.type = 'range';
  input.setAttribute('aria-label', label);
  input.min = String(minimum);
  input.max = String(maximum);
  input.step = String(step);
  input.value = String(value);
  const show = (number: number) => {
    output.value = `${Number(number.toFixed(3))}${unit}`;
  };
  show(value);
  input.addEventListener('input', () => {
    show(input.valueAsNumber);
    change(input.valueAsNumber);
  });
  row.append(caption, output, input);
  return row;
}

export function setUpParameters(
  scene: LabScene,
  lens: LabLensId,
  settings: LabSettings,
  change: (settings: Partial<LabSettings>) => void
): void {
  const controls = element('controls');
  const fieldset = document.createElement('fieldset');
  const opacity = (label: string, key: 'minimumOpacity' | 'firstSurfaceOpacity') =>
    rangeControl(label, settings[key], 0, 1, 0.001, '', value => change({[key]: value}));
  fieldset.append(
    opacity('Minimum opacity', 'minimumOpacity'),
    opacity('First-surface opacity', 'firstSurfaceOpacity')
  );
  if (lens === 'elevation') {
    fieldset.append(
      rangeControl('Sun azimuth from north', settings.sunAzimuth, 0, 359, 1, '°', value =>
        change({sunAzimuth: value})
      ),
      rangeControl('Sun altitude', settings.sunAltitude, 0, 90, 1, '°', value =>
        change({sunAltitude: value})
      )
    );
  }
  if (lens === 'section') {
    fieldset.append(
      rangeControl(
        'Line offset',
        settings.sectionPosition * scene.extent.halfWidth,
        -scene.extent.halfWidth,
        scene.extent.halfWidth,
        0.05,
        ' m',
        value => change({sectionPosition: value / scene.extent.halfWidth})
      ),
      rangeControl('Azimuth from north', settings.sectionAzimuth, 0, 359, 1, '°', value =>
        change({sectionAzimuth: value})
      )
    );
  }
  if (lens === 'viewshed' || lens === 'lidar') {
    const key = lens === 'viewshed' ? 'observer' : 'lidarPosition';
    const replace = (axis: number, value: number) => {
      const position = [...settings[key]] as [number, number, number];
      const height = position[2] - scene.groundElevation(position[0], position[1]);
      position[axis] = value;
      if (lens === 'viewshed' && axis < 2) {
        position[2] = height + scene.groundElevation(position[0], position[1]);
      }
      change({[key]: position});
    };
    const {east, north, halfWidth, bottom, top} = scene.extent;
    const step = scene.kind === 'worked' ? 0.05 : 0.5;
    fieldset.append(
      rangeControl(
        lens === 'viewshed' ? 'Observer east' : 'Scanner east',
        settings[key][0],
        east - halfWidth,
        east + halfWidth,
        step,
        ' m',
        value => replace(0, value)
      ),
      rangeControl(
        lens === 'viewshed' ? 'Observer north' : 'Scanner north',
        settings[key][1],
        north - halfWidth,
        north + halfWidth,
        step,
        ' m',
        value => replace(1, value)
      ),
      rangeControl(
        lens === 'viewshed' ? 'Observer height above ground' : 'Scanner elevation',
        lens === 'viewshed'
          ? settings.observer[2] - scene.groundElevation(settings.observer[0], settings.observer[1])
          : settings[key][2],
        lens === 'viewshed' ? step : bottom,
        lens === 'viewshed' ? top - bottom : top,
        step,
        ' m',
        value =>
          replace(
            2,
            lens === 'viewshed'
              ? value + scene.groundElevation(settings.observer[0], settings.observer[1])
              : value
          )
      )
    );
    if (lens === 'lidar') {
      fieldset.append(
        rangeControl(
          'Scanner minimum range',
          settings.lidarMinimumRange,
          0,
          scene.extent.halfWidth,
          step,
          ' m',
          value => change({lidarMinimumRange: value})
        ),
        rangeControl('Scanner yaw', settings.lidarYaw, -180, 180, 1, '°', value =>
          change({lidarYaw: value})
        ),
        rangeControl('Scanner tilt', settings.lidarPitch, -45, 45, 1, '°', value =>
          change({lidarPitch: value})
        )
      );
    }
  }
  controls.replaceChildren(fieldset);
}

export function listenToOrbit(
  canvas: HTMLCanvasElement,
  getOrbit: () => LabOrbit,
  change: (orbit: LabOrbit) => void,
  getScene: () => LabScene,
  hover: (column: number, row: number) => void
): void {
  let drag: {pointer: number; x: number; y: number; pan: boolean} | undefined;
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 && event.button !== 2) return;
    canvas.setPointerCapture(event.pointerId);
    drag = {
      pointer: event.pointerId,
      x: event.clientX,
      y: event.clientY,
      pan: event.shiftKey || event.button === 2
    };
  });
  canvas.addEventListener('lostpointercapture', () => {
    drag = undefined;
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag || drag.pointer !== event.pointerId) {
      const rectangle = canvas.getBoundingClientRect();
      hover(
        (event.clientX - rectangle.left) / rectangle.width,
        (event.clientY - rectangle.top) / rectangle.height
      );
      return;
    }
    const deltaX = event.clientX - drag.x;
    const deltaY = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    const orbit = getOrbit();
    if (drag.pan) {
      const scale = (0.8 * orbit.distance) / canvas.clientHeight;
      const right = [-Math.sin(orbit.azimuth), Math.cos(orbit.azimuth)] as const;
      const target: LabPosition = [
        orbit.target[0] - deltaX * scale * right[0],
        orbit.target[1] - deltaX * scale * right[1],
        orbit.target[2] + deltaY * scale
      ];
      change({...orbit, target});
    } else {
      change({
        ...orbit,
        azimuth: orbit.azimuth - deltaX * 0.008,
        elevation: Math.min(1.49, Math.max(-1.35, orbit.elevation + deltaY * 0.008))
      });
    }
  });
  canvas.addEventListener(
    'wheel',
    event => {
      event.preventDefault();
      const orbit = getOrbit();
      const halfWidth = getScene().extent.halfWidth;
      change({
        ...orbit,
        distance: Math.max(
          halfWidth * 0.14,
          Math.min(halfWidth * 7, orbit.distance * Math.exp(event.deltaY * 0.0015))
        )
      });
    },
    {passive: false}
  );
}

export function listenToDivider(
  divider: HTMLElement,
  stage: HTMLElement,
  getSplit: () => number,
  change: (value: number) => void
): void {
  const position = (event: PointerEvent) => {
    const bounds = stage.getBoundingClientRect();
    change((event.clientX - bounds.left) / bounds.width);
  };
  divider.addEventListener('pointerdown', event => {
    divider.setPointerCapture(event.pointerId);
    position(event);
  });
  divider.addEventListener('pointermove', event => {
    if (divider.hasPointerCapture(event.pointerId)) position(event);
  });
  divider.addEventListener('keydown', event => {
    const moves: Record<string, number> = {
      ArrowLeft: getSplit() - 0.025,
      ArrowRight: getSplit() + 0.025,
      Home: 0,
      End: 1
    };
    if (!Object.hasOwn(moves, event.key)) return;
    event.preventDefault();
    change(moves[event.key]);
  });
}

export function getRasterSize(canvasSize: LabSize, maximumAxis: number): LabSize {
  const scale = Math.min(1, maximumAxis / Math.max(canvasSize.width, canvasSize.height));
  return {
    width: Math.max(1, Math.round(canvasSize.width * scale)),
    height: Math.max(1, Math.round(canvasSize.height * scale))
  };
}

// Conservative per-pixel allowance for packed output and per-pixel scratch bindings.
const RASTER_BINDING_BYTES_PER_PIXEL = 32;

/** Preserve the stage aspect ratio within both the axis cap and the storage binding budget. */
export function getAnalysisRasterSize(
  canvasSize: LabSize,
  maximumAxis: number,
  maximumBindingBytes: number
): LabSize {
  const maximumPixels = Math.max(
    1,
    Math.floor(maximumBindingBytes / RASTER_BINDING_BYTES_PER_PIXEL)
  );
  const size = getRasterSize(canvasSize, maximumAxis);
  if (size.width * size.height <= maximumPixels) return size;
  const scale = Math.sqrt(maximumPixels / (size.width * size.height));
  const width = Math.min(maximumPixels, Math.max(1, Math.floor(size.width * scale)));
  return {
    width,
    height: Math.min(
      Math.floor(maximumPixels / width),
      Math.max(1, Math.floor(size.height * scale))
    )
  };
}
