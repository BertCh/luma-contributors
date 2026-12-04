import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./distance-field-kernels-Kf4gq57g.js";import{l as n}from"./raster-grid-004g_EJ0.js";import{D as r,M as i,N as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as d}from"./raster-band-utils-CSuUYOxG.js";import{t as f}from"./gpu-distance-field-DyDU_qS8.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{d as m,n as h}from"./construction-snapshot-DoJVhTks.js";import{i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as _}from"./raster-storage-preflight-7PdhsIKy.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{d as y,o as b,s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./gpu-raster-grid-Czdi1kaA.js";import{n as T}from"./define-run-CmSjKmXo.js";import{o as E}from"./pointer-overlay-BrluZLp7.js";import{Bt as D}from"./entry-preview-BpX85BBF.js";var O=`spline-trajectory-fit`,k=2**22,A=65536,j=.00390625,M=9.5367431640625e-7,N=4096;function P(t,r,i){e(t,Array.isArray(r?.affine),`grid.affine must contain six finite values`);let{localOrigin:a,cellCount:s}=n(t,{grid:r,cellSizeMode:i.cellSizeMode,localOrigin:i.localOrigin});e(t,(i.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be uniform`),o(t,`grid.width`,r.width,2,k/2),o(t,`grid.height`,r.height,2,k/2),o(t,`grid cells`,s,4,k),e(t,r.affine[1]===0&&r.affine[3]===0,`grid.affine must be axis-aligned`);let[c,,l,,d,f]=r.affine,p=r.pixelInterpretation===`area`?.5:0,m=Math.fround(l-a[0]+p*c),h=Math.fround(f-a[1]+p*d),g=Math.fround(l-a[0]+(r.width-1+p)*c),_=Math.fround(f-a[1]+(r.height-1+p)*d);for(let[e,n,i,a]of[[`column`,m,g,r.width],[`row`,h,_,r.height]]){let r=Math.max(Math.abs(n),Math.abs(i));u(t,`grid.affine ${e} center magnitude relative to localOrigin`,r,0,A);let o=Math.fround(Math.fround(i-n)/(a-1));u(t,`grid.affine ${e} cell size`,Math.abs(o),Math.max(j,r*M),A)}return Float32Array.of(m,h,g,_)}function F(e,t,n=new Float32Array(8)){d(O,n,8);let{minimumClearance:r,smoothnessWeight:i=.1,stepSize:a=.125,tolerance:o=1e-4}=e;return u(O,`minimumClearance`,r,M,A),u(O,`smoothnessWeight`,i,0,N),u(O,`stepSize`,a,M,16),u(O,`tolerance`,o,0,A),n.set(P(O,t,e)),n.set([r,i,a,o],4),n}var I=`
const USABLE: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const MOVED: u32 = 2u;
const CONVERGED: u32 = 3u;
`,L=`
${S}
const MAXIMUM_MAGNITUDE: f32 = ${A}.0;
const MINIMUM_CELL_SIZE: f32 = ${j};
const MINIMUM_STEP: f32 = ${M};
const MAXIMUM_STEP: f32 = 16.0;
const MAXIMUM_SMOOTHNESS_WEIGHT: f32 = ${N}.0;

fn getSetting(word: u32) -> f32 {
  return settings[settingsOffset + word];
}
fn getFirstCenter() -> vec2<f32> {
  return vec2<f32>(getSetting(0u), getSetting(1u));
}
fn getLastCenter() -> vec2<f32> {
  return vec2<f32>(getSetting(2u), getSetting(3u));
}
fn getGridMaximum() -> vec2<f32> {
  return vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u));
}
fn getCellStep() -> vec2<f32> {
  return (getLastCenter() - getFirstCenter()) / getGridMaximum();
}
fn projectControl(point: vec2<f32>) -> vec2<f32> {
  return clamp(point, min(getFirstCenter(), getLastCenter()), max(getFirstCenter(), getLastCenter()));
}
fn boundedValue(value: f32, lower: f32, upper: f32) -> bool {
  return isFiniteValue(value) && value >= lower && value <= upper;
}
fn usableSettings() -> bool {
  let firstCenter = getFirstCenter();
  let lastCenter = getLastCenter();
  let magnitude = max(abs(firstCenter), abs(lastCenter));
  let step = abs(getCellStep());
  return boundedValue(firstCenter.x, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(firstCenter.y, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(lastCenter.x, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(lastCenter.y, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(step.x, max(MINIMUM_CELL_SIZE, magnitude.x * MINIMUM_STEP), MAXIMUM_MAGNITUDE) &&
    boundedValue(step.y, max(MINIMUM_CELL_SIZE, magnitude.y * MINIMUM_STEP), MAXIMUM_MAGNITUDE) &&
    boundedValue(getSetting(4u), MINIMUM_STEP, MAXIMUM_MAGNITUDE) &&
    boundedValue(getSetting(5u), 0.0, MAXIMUM_SMOOTHNESS_WEIGHT) &&
    boundedValue(getSetting(6u), MINIMUM_STEP, MAXIMUM_STEP) &&
    boundedValue(getSetting(7u), 0.0, MAXIMUM_MAGNITUDE);
}
`,R=`
fn loadControl(index: u32) -> vec2<f32> {
  let word = controlsOffset + POSITION_WORDS * index;
  return vec2<f32>(controls[word], controls[word + 1u]);
}
`,z=`
struct SplineBasis {
  weights: vec4<f32>,
  slopes: vec4<f32>,
  curvatures: vec4<f32>,
};
struct SplinePoint {
  position: vec2<f32>,
  slope: vec2<f32>,
  curvature: vec2<f32>,
};
fn getSpanCount() -> u32 {
  return CONTROL_COUNT - 3u;
}
fn getSpan(sampleIndex: u32) -> u32 {
  return min(sampleIndex / SAMPLES_PER_SPAN, getSpanCount() - 1u);
}
fn getKnot(knotIndex: u32) -> f32 {
  return f32(clamp(i32(knotIndex) - 3, 0, i32(getSpanCount())));
}

// Cox–de Boor recurrence on the four controls supported by this span. Differentiate each
// linear factor by the product rule. Repeated end knots have zero-width terms and vanish.
fn getBasis(sampleIndex: u32, span: u32) -> SplineBasis {
  let coordinate = f32(sampleIndex) / f32(SAMPLES_PER_SPAN);
  var lower = SplineBasis(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0), vec4<f32>(0.0));
  for (var degree = 1u; degree <= 3u; degree++) {
    var current = SplineBasis(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var lane = 0u; lane < 4u; lane++) {
      let knotIndex = span + lane;
      let firstKnot = getKnot(knotIndex);
      let lastKnot = getKnot(knotIndex + degree);
      let width = lastKnot - firstKnot;
      if (width > 0.0) {
        let weight = (coordinate - firstKnot) / width;
        current.weights[lane] = weight * lower.weights[lane];
        current.slopes[lane] = weight * lower.slopes[lane] + lower.weights[lane] / width;
        current.curvatures[lane] = weight * lower.curvatures[lane] + 2.0 * lower.slopes[lane] / width;
      }
      if (lane < 3u) {
        let nextKnot = getKnot(knotIndex + 1u);
        let endKnot = getKnot(knotIndex + degree + 1u);
        let nextWidth = endKnot - nextKnot;
        if (nextWidth > 0.0) {
          let nextLane = lane + 1u;
          let weight = (endKnot - coordinate) / nextWidth;
          current.weights[lane] += weight * lower.weights[nextLane];
          current.slopes[lane] += weight * lower.slopes[nextLane] - lower.weights[nextLane] / nextWidth;
          current.curvatures[lane] += weight * lower.curvatures[nextLane] - 2.0 * lower.slopes[nextLane] / nextWidth;
        }
      }
    }
    lower = current;
  }
  return lower;
}

fn evaluateSpline(span: u32, basis: SplineBasis) -> SplinePoint {
  let anchor = loadControl(span);
  var result = SplinePoint(anchor, vec2<f32>(0.0), vec2<f32>(0.0));
  // Partition of unity and the zero sums of its derivatives let us use local differences.
  for (var lane = 1u; lane < 4u; lane++) {
    let delta = loadControl(span + lane) - anchor;
    result.position += basis.weights[lane] * delta;
    result.slope += basis.slopes[lane] * delta;
    result.curvature += basis.curvatures[lane] * delta;
  }
  return result;
}
fn evaluateSplineSample(sampleIndex: u32, sampleCount: u32) -> SplinePoint {
  let span = getSpan(sampleIndex);
  var point = evaluateSpline(span, getBasis(sampleIndex, span));
  if (sampleIndex == 0u) {
    point.position = loadControl(0u);
  } else if (sampleIndex + 1u == sampleCount) {
    point.position = loadControl(CONTROL_COUNT - 1u);
  }
  return point;
}
`;function B(e){return`
struct ClearanceTile {
  corners: vec4<f32>,
  usable: bool,
};
fn toRaster(point: vec2<f32>) -> vec2<f32> {
  return ((point - getFirstCenter()) / (getLastCenter() - getFirstCenter())) * getGridMaximum();
}
fn getTileIndex(pixel: vec2<f32>) -> vec2<u32> {
  return min(vec2<u32>(floor(pixel)), vec2<u32>(WIDTH - 2u, HEIGHT - 2u));
}
fn readTile(cell: vec2<u32>) -> ClearanceTile {
  let first = cell.y * WIDTH + cell.x;
  let offsets = vec4<u32>(first, first + 1u, first + WIDTH, first + WIDTH + 1u);
  let corners = vec4<f32>(
    clearance[clearanceOffset + offsets.x], clearance[clearanceOffset + offsets.y],
    clearance[clearanceOffset + offsets.z], clearance[clearanceOffset + offsets.w]
  );
  let usable =
    boundedValue(corners.x, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(corners.y, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(corners.z, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(corners.w, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE)
    ${e?`&&
    clearanceValidity[clearanceValidityOffset + offsets.x] != 0u &&
    clearanceValidity[clearanceValidityOffset + offsets.y] != 0u &&
    clearanceValidity[clearanceValidityOffset + offsets.z] != 0u &&
    clearanceValidity[clearanceValidityOffset + offsets.w] != 0u`:``};
  return ClearanceTile(corners, usable);
}
fn interpolateClearance(corners: vec4<f32>, fraction: vec2<f32>) -> f32 {
  return mix(mix(corners.x, corners.y, fraction.x), mix(corners.z, corners.w, fraction.x), fraction.y);
}
fn clearanceGradient(corners: vec4<f32>, fraction: vec2<f32>) -> vec2<f32> {
  let pixelGradient = vec2<f32>(
    mix(corners.y - corners.x, corners.w - corners.z, fraction.y),
    mix(corners.z - corners.x, corners.w - corners.y, fraction.x)
  );
  return pixelGradient / getCellStep();
}
`}var V=`
// Each interval stays inside one knot span. Hermite endpoint data determines its exact cubic
// Bézier hull in real arithmetic. Padding expands the box for float32 evaluation of the hull.
fn intervalIsClear(first: SplinePoint, last: SplinePoint) -> bool {
  let tangentScale = 1.0 / (3.0 * f32(SAMPLES_PER_SPAN));
  let firstPixel = toRaster(first.position);
  let lastPixel = toRaster(last.position);
  let innerFirst = firstPixel + (first.slope / getCellStep()) * tangentScale;
  let innerLast = lastPixel - (last.slope / getCellStep()) * tangentScale;
  let worldMagnitude = max(abs(getFirstCenter()), abs(getLastCenter()));
  let padding = max(vec2<f32>(1.0), worldMagnitude / abs(getCellStep())) * 0.00000095367431640625;
  // The global control polygon already bounds the curve inside the raster.
  let lower = clamp(min(min(firstPixel, lastPixel), min(innerFirst, innerLast)) - padding,
    vec2<f32>(0.0), getGridMaximum());
  let upper = clamp(max(max(firstPixel, lastPixel), max(innerFirst, innerLast)) + padding,
    vec2<f32>(0.0), getGridMaximum());
  let firstTile = getTileIndex(lower);
  let lastTile = getTileIndex(upper);
  if (any(lastTile - firstTile >= vec2<u32>(4u))) {
    return false;
  }
  let minimumClearance = getSetting(4u);
  // A bilinear polynomial on an axis-aligned subrectangle has its minimum at a corner.
  for (var row = firstTile.y; row <= lastTile.y; row++) {
    for (var column = firstTile.x; column <= lastTile.x; column++) {
      let cell = vec2<u32>(column, row);
      let tile = readTile(cell);
      if (!tile.usable) { return false; }
      if (all(tile.corners >= vec4<f32>(minimumClearance))) {
        continue;
      }
      let origin = vec2<f32>(cell);
      let low = max(lower - origin, vec2<f32>(0.0));
      let high = min(upper - origin, vec2<f32>(1.0));
      let minimum = min(
        min(interpolateClearance(tile.corners, low), interpolateClearance(tile.corners, high)),
        min(interpolateClearance(tile.corners, vec2<f32>(low.x, high.y)),
          interpolateClearance(tile.corners, vec2<f32>(high.x, low.y)))
      );
      // Three float32 linear interpolations make one bilinear value. Allow 32 * 2^-23 of
      // the largest input magnitude for their rounded differences, products and sums,
      // including rounding the lower bound itself. Near-threshold tiles remain unresolved.
      let magnitudes = abs(tile.corners);
      let scale = max(minimumClearance,
        max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w)));
      let lowerBound = minimum - scale * 0.000003814697265625;
      if (lowerBound < minimumClearance) { return false; }
    }
  }
  return true;
}
`,H=`
${C}
fn storeSample(sampleIndex: u32, point: SplinePoint, residual: f32, usable: bool) {
  let scale = f32(getSpanCount());
  let word = resultsOffset + RESULT_WORDS * sampleIndex;
  results[word] = point.position.x;
  results[word + 1u] = point.position.y;
  results[word + 2u] = point.slope.x * scale;
  results[word + 3u] = point.slope.y * scale;
  results[word + 4u] = (point.curvature.x * scale) * scale;
  results[word + 5u] = (point.curvature.y * scale) * scale;
  results[word + 6u] = residual;
  results[word + 7u] = select(0.0, 1.0, usable);
}
`,U=`GPUSplineTrajectoryFit`;function W(e,t){let{id:n,width:r,height:i,sampleCount:a,samplesPerSpan:o,maximumIterations:s,initialControlPoints:c,clearanceValues:l,clearanceValidity:u,clearanceComplete:d,parameters:f,output:p}=t,h=c.length,g=a-1,_=[],S=y,w=(t,r)=>{_.push(x(e,{...r,id:`${n}-${t}`,operation:U}))},T=m(e,`${n}-controls`,`float32x2`,h),E=m(e,`${n}-state`,`uint32`,4),D=m(e,`${n}-sample-results`,`float32x4`,a*2),O=m(e,`${n}-interval-flags`,`uint32`,g),k=m(e,`${n}-unresolved`,`uint32`,1),A=S(`settings`,f),j=S(`controls`,T),M=S(`controls`,T,`read_write`),N=S(`state`,E),P=S(`state`,E,`read_write`),F=[S(`clearance`,l),...u?[S(`clearanceValidity`,u)]:[]],W=s>0&&b(e,{id:`${n}-iteration-dispatch`,operation:U,shapes:[[a],[h]]}),G=`override WIDTH: u32; override HEIGHT: u32;`,K=`override CONTROL_COUNT: u32; const POSITION_WORDS: u32 = 2u;`,q=`override SAMPLES_PER_SPAN: u32;`,J=`const TERMS_WORDS: u32 = 12u;`,Y=`const RESULT_WORDS: u32 = 8u;`,X={WIDTH:r,HEIGHT:i,CONTROL_COUNT:h},Z={...X,SAMPLES_PER_SPAN:o},Q=G+K+q+L+R+z+B(!!u);if(w(`initialize`,{invocationCount:1,bindings:[A,S(`initial`,c),M,P,...d?[S(`clearanceComplete`,d)]:[],...W?[W.binding]:[]],declarations:G+K+L+I,constants:X,body:`
      state[stateOffset + USABLE] = 0u;
      state[stateOffset + ITERATION_COUNT] = 0u;
      state[stateOffset + MOVED] = 0u;
      state[stateOffset + CONVERGED] = 0u;
      ${W?W.armWGSL+W.disarmWGSL:``}
      if (!usableSettings() ${d?`|| clearanceComplete[clearanceCompleteOffset] != 1u`:``}) {
        return;
      }
      // The control polygon has at most 32 entries. The state is committed only after
      // validating the complete polygon and preserving both endpoint coordinates.
      for (var controlIndex = 0u; controlIndex < CONTROL_COUNT; controlIndex++) {
        let word = POSITION_WORDS * controlIndex;
        let point = vec2<f32>(initial[initialOffset + word], initial[initialOffset + word + 1u]);
        if (!isFiniteValue(point.x) || !isFiniteValue(point.y)) { return; }
        let projected = projectControl(point);
        let endpoint = controlIndex == 0u || controlIndex + 1u == CONTROL_COUNT;
        if (endpoint && any(point != projected)) { return; }
        let stored = select(projected, point, endpoint);
        controls[controlsOffset + word] = stored.x;
        controls[controlsOffset + word + 1u] = stored.y;
      }
      state[stateOffset + USABLE] = 1u;
      ${W?W.armWGSL:``}
    `}),W){let t=m(e,`${n}-sample-terms`,`float32x4`,a*3),r=S(`terms`,t),i=S(`terms`,t,`read_write`);for(let e=0;e<s;e++)w(`objective-terms-${e}`,{invocationCount:a,...W.getGate(0),bindings:[A,j,...F,i],declarations:Q+J,constants:Z,body:`
          let span = getSpan(index);
          let basis = getBasis(index, span);
          var point = evaluateSpline(span, basis);
          if (index == 0u) {
            point.position = loadControl(0u);
          } else if (index + 1u == INVOCATION_COUNT) {
            point.position = loadControl(CONTROL_COUNT - 1u);
          }
          let pixel = clamp(toRaster(point.position), vec2<f32>(0.0), getGridMaximum());
          let cell = getTileIndex(pixel);
          let tile = readTile(cell);
          var penaltyGradient = vec2<f32>(0.0);
          if (tile.usable) {
            let fraction = pixel - vec2<f32>(cell);
            let residual = max(0.0, getSetting(4u) - interpolateClearance(tile.corners, fraction));
            penaltyGradient = -residual * clearanceGradient(tile.corners, fraction);
          }
          let smoothnessGradient = getSetting(5u) * point.curvature;
          let word = termsOffset + TERMS_WORDS * index;
          terms[word] = penaltyGradient.x;
          terms[word + 1u] = penaltyGradient.y;
          terms[word + 2u] = smoothnessGradient.x;
          terms[word + 3u] = smoothnessGradient.y;
          for (var lane = 0u; lane < 4u; lane++) {
            terms[word + 4u + lane] = basis.weights[lane];
            terms[word + 8u + lane] = basis.curvatures[lane];
          }
        `}),w(`project-controls-${e}`,{invocationCount:h,...W.getGate(1),bindings:[A,M,r,S(`state`,E,`atomic`)],declarations:G+K+q+L+R+I+J,constants:Z,body:`
          if (index == 0u || index + 1u == CONTROL_COUNT) { return; }
          let spanCount = CONTROL_COUNT - 3u;
          let firstSpan = index - min(index, 3u);
          let lastSpan = min(index, spanCount - 1u);
          let firstSample = firstSpan * SAMPLES_PER_SPAN;
          let stopSample = (lastSpan + 1u) * SAMPLES_PER_SPAN + u32(lastSpan + 1u == spanCount);
          var gradient = vec2<f32>(0.0);
          // At most four knot spans (65 samples). Gather only this control's support.
          for (var sampleIndex = firstSample; sampleIndex < stopSample; sampleIndex++) {
            let span = min(sampleIndex / SAMPLES_PER_SPAN, spanCount - 1u);
            let lane = index - span;
            let word = termsOffset + TERMS_WORDS * sampleIndex;
            let clearanceTerm = vec2<f32>(terms[word], terms[word + 1u]);
            let curvatureTerm = vec2<f32>(terms[word + 2u], terms[word + 3u]);
            gradient += terms[word + 4u + lane] * clearanceTerm +
              terms[word + 8u + lane] * curvatureTerm;
          }
          gradient /= f32(spanCount * SAMPLES_PER_SPAN + 1u);
          let current = loadControl(index);
          let next = projectControl(current - getSetting(6u) * gradient);
          let word = controlsOffset + POSITION_WORDS * index;
          controls[word] = next.x;
          controls[word + 1u] = next.y;
          if (length(next - current) > getSetting(7u)) {
            atomicOr(&state[stateOffset + MOVED], 1u);
          }
        `}),w(`advance-${e}`,{invocationCount:1,bindings:[P,W.binding],declarations:I,body:`
          if (state[stateOffset + USABLE] == 0u || state[stateOffset + CONVERGED] != 0u) { return; }
          state[stateOffset + ITERATION_COUNT] += 1u;
          if (state[stateOffset + MOVED] == 0u) {
            state[stateOffset + CONVERGED] = 1u;
            ${W.disarmWGSL}
          }
          state[stateOffset + MOVED] = 0u;
        `})}w(`assess-clearance`,{invocationCount:a,bindings:[A,j,N,...F,S(`results`,D,`read_write`),S(`intervalFlags`,O,`read_write`)],declarations:Q+I+Y+V+H,constants:Z,body:`
      let hasInterval = index + 1u < INVOCATION_COUNT;
      if (state[stateOffset + USABLE] == 0u) {
        let missing = vec2<f32>(getNaN());
        storeSample(index, SplinePoint(missing, missing, missing), getNaN(), false);
        if (hasInterval) { intervalFlags[intervalFlagsOffset + index] = 1u; }
        return;
      }
      let point = evaluateSplineSample(index, INVOCATION_COUNT);
      let pixel = clamp(toRaster(point.position), vec2<f32>(0.0), getGridMaximum());
      let cell = getTileIndex(pixel);
      let tile = readTile(cell);
      var residual = getNaN();
      if (tile.usable) {
        residual = max(0.0, getSetting(4u) - interpolateClearance(tile.corners, pixel - vec2<f32>(cell)));
      }
      storeSample(index, point, residual, tile.usable);
      if (hasInterval) {
        let last = evaluateSplineSample(index + 1u, INVOCATION_COUNT);
        intervalFlags[intervalFlagsOffset + index] = u32(!intervalIsClear(point, last));
      }
    `}),_.push(...new v({id:`${n}-count-unresolved`,input:O,output:k,operation:`sum`}).getCommandNodes(e)),w(`publish-controls`,{invocationCount:h,bindings:[j,N,S(`controlPoints`,p.controlPoints,`read_write`)],declarations:I+`const POSITION_WORDS: u32 = 2u;`+R+C,body:`
      var point = vec2<f32>(getNaN());
      if (state[stateOffset + USABLE] == 1u) { point = loadControl(index); }
      let word = controlPointsOffset + POSITION_WORDS * index;
      controlPoints[word] = point.x;
      controlPoints[word + 1u] = point.y;
    `}),w(`publish-samples`,{invocationCount:a,bindings:[S(`results`,D),S(`positions`,p.positions,`read_write`),S(`derivatives`,p.derivatives,`read_write`),S(`secondDerivatives`,p.secondDerivatives,`read_write`),S(`residuals`,p.constraintResiduals,`read_write`),S(`validity`,p.validity,`read_write`)],declarations:Y,body:`
      let word = resultsOffset + RESULT_WORDS * index;
      let destination = 2u * index;
      positions[positionsOffset + destination] = results[word];
      positions[positionsOffset + destination + 1u] = results[word + 1u];
      derivatives[derivativesOffset + destination] = results[word + 2u];
      derivatives[derivativesOffset + destination + 1u] = results[word + 3u];
      secondDerivatives[secondDerivativesOffset + destination] = results[word + 4u];
      secondDerivatives[secondDerivativesOffset + destination + 1u] = results[word + 5u];
      residuals[residualsOffset + index] = results[word + 6u];
      validity[validityOffset + index] = u32(results[word + 7u]);
    `});let{status:$}=p;return w(`publish-status`,{invocationCount:1,bindings:[N,S(`unresolved`,k),S(`iterationCountOut`,$.iterationCount,`read_write`),S(`convergedOut`,$.converged,`read_write`),S(`limitOut`,$.iterationLimitReached,`read_write`),S(`unresolvedOut`,$.unresolvedCount,`read_write`),S(`completeOut`,$.complete,`read_write`),S(`approximationOut`,$.approximation,`read_write`)],declarations:I,body:`
      let usable = state[stateOffset + USABLE] == 1u;
      let count = state[stateOffset + ITERATION_COUNT];
      let converged = state[stateOffset + CONVERGED];
      let unfinished = unresolved[unresolvedOffset];
      iterationCountOut[iterationCountOutOffset] = count;
      convergedOut[convergedOutOffset] = converged;
      limitOut[limitOutOffset] = u32(usable && converged == 0u && count == ${s}u);
      unresolvedOut[unresolvedOutOffset] = unfinished;
      completeOut[completeOutOffset] = u32(usable && unfinished == 0u);
      approximationOut[approximationOutOffset] = 1u;
    `}),_}var G=`spline-trajectory-fit`,K=[`iterationCount`,`converged`,`iterationLimitReached`,`unresolvedCount`,`complete`,`approximation`],q=3,J=class{id;sampleCount;estimatedCommandNodeCount;plan;views;constructor(t){e(G,typeof t==`object`&&!!t&&!Array.isArray(t),`props must be a record of spline trajectory fit inputs and outputs`);let n=h(t,[`id`,`spatialContext`,`grid`,`cellSizeMode`,`localOrigin`,`clearance`,`clearanceStatus`,`initialControlPoints`,`parameters`,`samplesPerSpan`,`maximumIterations`,`output`]),r=n.id??G;this.id=r,p(`${r} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`,`meters`],measure:`distance`}),e(r,n.grid!==null&&typeof n.grid==`object`&&!Array.isArray(n.grid),`grid must be a raster metadata record with width, height, affine and pixelInterpretation`);let u=h(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`]);P(r,u,{cellSizeMode:n.cellSizeMode,localOrigin:n.localOrigin});let{width:d,height:f}=u,{initialControlPoints:m,parameters:_}=n;s(m,[`float32x2`],`${r} initialControlPoints`,r),o(r,`initialControlPoints.length`,m.length,4,32),s(_,[`float32`],`${r} parameters`,r),o(r,`parameters.length`,_.length,8);let v=n.samplesPerSpan??8,y=n.maximumIterations??64;o(r,`samplesPerSpan`,v,1,16),o(r,`maximumIterations`,y,0,128),e(r,m.length>4||v>=2||y===0,`samplesPerSpan must be at least 2 for four initialControlPoints and positive maximumIterations`);let b=(m.length-3)*v+1;this.sampleCount=b,this.estimatedCommandNodeCount=5+3*y+q,c(r,this.estimatedCommandNodeCount),e(r,n.clearance!==null&&typeof n.clearance==`object`&&!Array.isArray(n.clearance),`clearance must be a float32 buffer band`);let x=h(n.clearance,[`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);e(r,x.format===`float32`&&x.storage?.kind===`buffer`,`clearance must be a float32 buffer band`),e(r,(x.scale??1)===1&&(x.offset??0)===0,`clearance scale and offset must be 1 and 0`),e(r,x.noDataValue===void 0,`clearance.noDataValue must be omitted; use clearance.validity or nonfinite values for no-data`);let S=x.storage.values,C=x.validity;s(S,[`float32`],`${r} clearance.storage.values`,r),a(r,`clearance.storage.values`,S,d*f),C!==void 0&&(s(C,[`uint32`],`${r} clearance.validity`,r),a(r,`clearance.validity`,C,d*f));let w;n.clearanceStatus!==void 0&&(e(r,n.clearanceStatus!==null&&typeof n.clearanceStatus==`object`,`clearanceStatus must contain only complete`),i(r,n.clearanceStatus,[`complete`],()=>`clearanceStatus must contain only complete`),w=n.clearanceStatus.complete,s(w,[`uint32`],`${r} clearanceStatus.complete`,r),a(r,`clearanceStatus.complete`,w,1)),e(r,n.output!==null&&typeof n.output==`object`&&!Array.isArray(n.output),`output must be a record of caller-owned control, sample and status views`);let T=h(n.output,[`controlPoints`,`positions`,`derivatives`,`secondDerivatives`,`constraintResiduals`,`validity`,`status`]);e(r,T.status!==null&&typeof T.status==`object`,`output.status must contain iterationCount, converged, iterationLimitReached, unresolvedCount, complete and approximation`),i(r,T.status,K,()=>`output.status supports only iterationCount, converged, iterationLimitReached, unresolvedCount, complete and approximation`);let E=h(T.status,K),D=Object.freeze({...T,status:E}),O={controlPoints:D.controlPoints,positions:D.positions,derivatives:D.derivatives,secondDerivatives:D.secondDerivatives,constraintResiduals:D.constraintResiduals,validity:D.validity,...E};for(let[e,t,n,i]of[[`output.controlPoints`,D.controlPoints,`float32x2`,m.length],[`output.positions`,D.positions,`float32x2`,b],[`output.derivatives`,D.derivatives,`float32x2`,b],[`output.secondDerivatives`,D.secondDerivatives,`float32x2`,b],[`output.constraintResiduals`,D.constraintResiduals,`float32`,b],[`output.validity`,D.validity,`uint32`,b],...K.map(e=>[`output.status.${e}`,E[e],`uint32`,1])])s(t,[n],`${r} ${e}`,r),a(r,e,t,i);let k={initialControlPoints:m,parameters:_,clearanceValues:S,clearanceValidity:C,clearanceComplete:w};l(r,O,k),g(r,O),this.views=[...Object.values(k),...Object.values(O)],this.plan={id:r,width:d,height:f,samplesPerSpan:v,sampleCount:b,maximumIterations:y,...k,output:D}}getCommandNodes(e){let{id:t,views:n,plan:i}=this;return r(t,e,n),_(e,t,n,{"control points":i.initialControlPoints.length*8,"sample terms":i.maximumIterations>0?i.sampleCount*48:0,"sample results":i.sampleCount*32,"interval flags":(i.sampleCount-1)*4,"interval reduction":12,"iteration state":16,"iteration dispatch":i.maximumIterations>0?24:0}),W(e,i)}},Y=24,X=16,Z=17,Q=T({parameters:D,caption:`Drag a seed control in the synthetic corridor. Dots mark sampled clearance deficits.`,createInputs:({world:e})=>{let t=E(Math.round(Y*e.width),4,48),n=e.width/t,r=e.height/Y,i=w({width:t,height:Y,cellSize:[n,r],origin:[0,e.height]}),a=Float32Array.of(e.width*.14,.53,e.width*.37,.06,e.width*.63,.06,e.width*.86,.53);return{grid:i,horizontalCellSize:n,verticalCellSize:r,seedControls:a,restControl:[a[2],a[3]]}},build(e,{grid:n,seedControls:r}){let i=n.width*n.height,a=Uint32Array.from({length:i},(e,t)=>Number(t<n.width||t>=i-n.width)),o=e.allocate(`clearance`,`float32`,i);e.graph.add(new f({grid:n,seedMask:e.upload(`wall-seeds`,`uint32`,a).view,parameters:e.upload(`distance-settings`,`float32`,t({},n)).view,output:{distances:o.view}}));let s=e.upload(`initial-controls`,`float32x2`,r),c=e.allocate(`fit-settings`,`float32`,8),l=e.allocate(`positions`,`float32x2`,Z),u=e.allocate(`residuals`,`float32`,Z),d=e.allocate(`unresolved-count`,`uint32`,1),p=e.upload(`path-ids`,`uint32`,Uint32Array.from({length:Z},(e,t)=>t));return e.graph.add(new J({grid:n,clearance:{id:`wall-clearance`,format:`float32`,storage:{kind:`buffer`,values:o.view}},initialControlPoints:s.view,parameters:c.view,samplesPerSpan:X,maximumIterations:20,output:{controlPoints:e.allocate(`fitted-controls`,`float32x2`,s.length).view,positions:l.view,derivatives:e.allocate(`derivatives`,`float32x2`,Z).view,secondDerivatives:e.allocate(`second-derivatives`,`float32x2`,Z).view,constraintResiduals:u.view,validity:e.allocate(`sample-validity`,`uint32`,Z).view,status:{iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit`,`uint32`,1).view,unresolvedCount:d.view,complete:e.allocate(`complete`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{clearance:o,initialControls:s,positions:l,residuals:u,unresolvedCount:d,pathIds:p},update({minimumClearance:e,smoothnessWeight:t}){s.write(r),c.write(F({minimumClearance:e,smoothnessWeight:t,stepSize:.22},n))}}},interaction:{kind:`drag`,hint:`drag a control`,rest:({inputs:e,toUnit:t})=>t(e.restControl),resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let{seedControls:a,horizontalCellSize:o,verticalCellSize:s}=t,c=Math.fround(E(e.x,o/2,r.width-o/2)),l=Math.fround(E(e.y,s/2,r.height-s/2)),u=a[2]!==c||a[3]!==l;a[2]=c,a[3]=l;let d=i(n.unresolvedCount)?.[0];return{rerun:u,glyphs:[{shape:`crosshair`,at:[c,l]}],readout:u||d===void 0?`Checking corridor clearance`:`${d} unresolved intervals`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.clearance,columns:e.grid.width,rows:Y,range:[0,.5],bands:10},{layer:`dots`,context:!0,positions:t.initialControls,radius:3},{layer:`paths`,nodes:t.positions,ids:t.pathIds,count:Z,radius:3,color:[1,.9,.46,1]},{layer:`dots`,positions:t.positions,values:t.residuals,range:[0,.22],fade:!0,radius:5}]});export{Q as default};