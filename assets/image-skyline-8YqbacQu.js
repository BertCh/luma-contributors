import{C as e,D as t,N as n,O as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as l}from"./dist-DkmyNt-b.js";import{n as u,t as d}from"./gpu-convolution-BXEv7yJW.js";import{d as f,g as p,n as m,r as h}from"./construction-snapshot-DoJVhTks.js";import{r as g}from"./analysis-validation-error-CvcPbFHS.js";import{i as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{t as y}from"./gpu-scan-DYqXBYCv.js";import{t as b}from"./gpu-segmented-reduction-CKOHljCl.js";import{o as x,s as S,t as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as w}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as T}from"./gpu-sort-DJW-ayr2.js";import{n as E}from"./dense-solve-wgsl-TACaV1qx.js";import{p as D}from"./wgsl-common-BKrfDSni.js";import{n as O}from"./define-run-CmSjKmXo.js";import{o as k,r as A,s as j}from"./gestures-1xRYRQUE.js";import{hs as M}from"./entry-preview-BpX85BBF.js";var N=8388607;function P(e,t={}){let n=`image-skyline`,{width:r,height:a}=e;i(n,`grid.width`,r,1,4294967295),i(n,`grid.height`,a,1,N);let{belowBand:o=Math.min(a,Math.max(8,Math.round(a*.15))),aboveBand:s=Math.min(a,Math.max(8,Math.round(a*.2))),edgeWeight:l=60,jumpCost:u=2,jumpCap:d=80,minimumConfidence:f=.1,fitTolerance:p=1e-5}=t;i(n,`parameters.belowBand`,o,0,a),i(n,`parameters.aboveBand`,s,0,a);let m=2**125/(r*a);return c(n,`parameters.edgeWeight`,l,0,m),c(n,`parameters.jumpCost`,u,0,m),c(n,`parameters.jumpCap`,d,0,m),c(n,`parameters.minimumConfidence`,f,0,1),c(n,`parameters.fitTolerance`,p,0,1),Float32Array.of(o,s,l,u,d,f,p)}var F=`
override WIDTH: u32;
override HEIGHT: u32;
override STATES_PER_COLUMN: u32;
override PROBABILITY_SCALE: u32;
`,ee=`
  let column = index / STATES_PER_COLUMN;
  let row = index % STATES_PER_COLUMN;
  var probability = 0u;
  if (row < HEIGHT) {
    probability = u32(floor(clamp(sky[skyOffset + row * WIDTH + column], 0.0, 1.0) *
      f32(PROBABILITY_SCALE) + 0.5));
  }
  probabilityWords[probabilityWordsOffset + index] = probability;
  segmentFlags[segmentFlagsOffset + index] = u32(row == 0u);
`,te=`
  let column = index / STATES_PER_COLUMN;
  let row = index % STATES_PER_COLUMN;
  var value = 0.0;
  if (row > 2u && row < HEIGHT) { value = min(edge[edgeOffset + row * WIDTH + column], 0.35); }
  cappedEdges[cappedEdgesOffset + index] = value;
  if (index <= WIDTH) { columnOffsets[columnOffsetsOffset + index] = index * STATES_PER_COLUMN; }
`,ne=`
  let columnStart = index - index % STATES_PER_COLUMN;
  let column = columnStart / STATES_PER_COLUMN;
  let row = index - columnStart;
  let belowBand = u32(parameters[parametersOffset + BELOW_BAND]);
  let aboveBand = u32(parameters[parametersOffset + ABOVE_BAND]);
  let aboveRow = row - min(row, aboveBand);
  let belowRow = min(HEIGHT, row + belowBand);
  let prefixStart = prefixOffset + columnStart;
  let skyBefore = prefix[prefixStart + row];
  let skyBelow = prefix[prefixStart + belowRow] - skyBefore;
  let nonSkyBefore = row * PROBABILITY_SCALE - skyBefore;
  let nonSkyFarAbove = aboveRow * PROBABILITY_SCALE - prefix[prefixStart + aboveRow];
  let aboveCost = f32(nonSkyBefore - nonSkyFarAbove) + 0.2 * f32(nonSkyFarAbove);
  // A constant per column cancels for every path. Keep the band and edge terms separate
  // so the recurrence can add each with its own rounding correction.
  let edgeDeficit = peakEdges[peakEdgesOffset + column] - cappedEdges[cappedEdgesOffset + index];
  unary[unaryOffset + 2u * index] = parameters[parametersOffset + EDGE_WEIGHT] * edgeDeficit;
  unary[unaryOffset + 2u * index + 1u] = (aboveCost + f32(skyBelow)) / f32(PROBABILITY_SCALE);
`,re=`${w}
// Renormalize the leading cost and its signed correction after each scalar addition.
// Normalized pairs can be ordered by the leading word and then the correction.
fn addSkylineCost(cost: vec2<f32>, value: f32) -> vec2<f32> {
  let sum = cost.x + value;
  let correction = cost.y + getAdditionRoundingError(cost.x, value, sum);
  let head = sum + correction;
  return vec2<f32>(head, getAdditionRoundingError(sum, correction, head));
}

fn isCheaper(first: vec2<f32>, second: vec2<f32>) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

fn previousCost(row: u32) -> vec2<f32> {
  let offset = previousOffset + 2u * row;
  return vec2<f32>(previous[offset], previous[offset + 1u]);
}
`,ie=`
fn storeCost(row: u32, columnState: u32, priorCost: vec2<f32>) {
  let offset = unaryOffset + 2u * columnState;
  let cost = addSkylineCost(addSkylineCost(priorCost, unary[offset]), unary[offset + 1u]);
  current[currentOffset + 2u * row] = cost.x;
  current[currentOffset + 2u * row + 1u] = cost.y;
}
`,ae=`
override COLUMN: u32;
override STATES_PER_COLUMN: u32;
override MAXIMUM_ROW_STEP: u32;
`,oe=`
  let columnState = COLUMN * STATES_PER_COLUMN + index;
  if (COLUMN == 0u) {
    storeCost(index, columnState, vec2<f32>(0.0));
    return;
  }
  let jumpCost = parameters[parametersOffset + JUMP_COST];
  let jumpCap = parameters[parametersOffset + JUMP_CAP];
  var best = previousCost(index);
  var predecessor = index;
  let above = min(index, MAXIMUM_ROW_STEP);
  let below = min(STATES_PER_COLUMN - 1u - index, MAXIMUM_ROW_STEP);
  for (var distance = 1u; distance <= max(above, below); distance++) {
    let penalty = min(jumpCap, jumpCost * f32(distance));
    if (distance <= above) {
      let candidate = addSkylineCost(previousCost(index - distance), penalty);
      if (isCheaper(candidate, best)) { best = candidate; predecessor = index - distance; }
    }
    if (distance <= below) {
      let candidate = addSkylineCost(previousCost(index + distance), penalty);
      if (isCheaper(candidate, best)) { best = candidate; predecessor = index + distance; }
    }
  }
  storeCost(index, columnState, best);
  backpointers[backpointersOffset + columnState] = predecessor;
`,se=`
// The rows are on the same side of the eventual destination. Only the farther
// row pays for the difference in distance when comparing directional scores.
fn preferredRangeRow(first: u32, second: u32, slope: f32, preferLargerRow: bool) -> u32 {
  let lower = min(first, second);
  let upper = max(first, second);
  let nearer = select(lower, upper, preferLargerRow);
  let farther = select(upper, lower, preferLargerRow);
  let fartherCost = addSkylineCost(previousCost(farther), slope * f32(upper - lower));
  return select(nearer, farther, isCheaper(fartherCost, previousCost(nearer)));
}

// Each record holds tilted and untilted minima for ranges ending and starting at a row.
fn joinRanges(row: u32, shift: u32, statesPerColumn: u32, slope: f32) -> vec4<u32> {
  let middle = minimaOffset + 4u * row;
  let left = minimaOffset + 4u * (row - min(row, shift));
  let right = minimaOffset + 4u * (row + min(statesPerColumn - 1u - row, shift));
  return vec4<u32>(
    preferredRangeRow(minima[middle], minima[left], slope, true),
    preferredRangeRow(minima[middle + 1u], minima[left + 1u], 0.0, true),
    preferredRangeRow(minima[middle + 2u], minima[right + 2u], slope, false),
    preferredRangeRow(minima[middle + 3u], minima[right + 3u], 0.0, false)
  );
}
`,ce=`
  let columnState = COLUMN * STATES_PER_COLUMN + index;
  let jumpCost = parameters[parametersOffset + JUMP_COST];
  let jumpCap = parameters[parametersOffset + JUMP_CAP];
  let candidates = joinRanges(index, FINAL_SHIFT, STATES_PER_COLUMN, jumpCost);
  var best = previousCost(index);
  var predecessor = index;
  var bestDistance = 0u;
  for (var option = 0u; option < 4u; option++) {
    let candidate = candidates[option];
    let distance = max(index, candidate) - min(index, candidate);
    let cost = addSkylineCost(previousCost(candidate), min(jumpCap, jumpCost * f32(distance)));
    let earlierTie = distance < bestDistance || (distance == bestDistance && candidate < predecessor);
    if (isCheaper(cost, best) || (all(cost == best) && earlierTie)) {
      best = cost;
      predecessor = candidate;
      bestDistance = distance;
    }
  }
  storeCost(index, columnState, best);
  backpointers[backpointersOffset + columnState] = predecessor;
`,le=`
  var row = finalRow[finalRowOffset];
  if (END_COLUMN != WIDTH - 1u) { row = boundary[boundaryOffset + END_COLUMN + 1u]; }
  for (var offset = 0u; offset < 64u; offset++) {
    if (offset > END_COLUMN - FIRST_COLUMN) { break; }
    let column = END_COLUMN - offset;
    if (column < WIDTH - 1u) {
      row = backpointers[backpointersOffset + (column + 1u) * STATES_PER_COLUMN + row];
    }
    boundary[boundaryOffset + column] = row;
  }
`,ue=`
  let row = boundary[boundaryOffset + index];
  let rawOffset = rawColumnsOffset + 2u * index;
  const WINDOW = 12u;
  rawColumns[rawOffset] = -1.0;
  rawColumns[rawOffset + 1u] = 0.0;
  if (row < WINDOW + 2u || row + WINDOW > HEIGHT) { return; }
  let pixel = row * WIDTH + index;
  let edgeAbove = edge[edgeOffset + pixel - WIDTH];
  let edgeAtBoundary = edge[edgeOffset + pixel];
  let edgeBelow = edge[edgeOffset + pixel + WIDTH];
  let concavity = (edgeAtBoundary - edgeAbove) + (edgeAtBoundary - edgeBelow);
  let edgeScale = max(edgeAtBoundary, max(edgeAbove, edgeBelow));
  // Eight float32 epsilons leave a margin for rounding in the three edge samples.
  const CURVATURE_RELATIVE_FLOOR = 1.0 / 1048576.0;
  var displacement = 0.0;
  if (concavity > CURVATURE_RELATIVE_FLOOR * edgeScale) {
    displacement = clamp(0.5 * (edgeBelow - edgeAbove) / concavity, -0.5, 0.5);
  }
  var above = 0.0;
  var below = 0.0;
  for (var distance = 3u; distance < WINDOW + 3u; distance++) {
    above += sky[skyOffset + (row - distance) * WIDTH + index];
    below += sky[skyOffset + min(HEIGHT - 1u, row + distance - 2u) * WIDTH + index];
  }
  let contrast = smoothstep(0.03, 0.15, edgeAtBoundary);
  let darkening = 0.2 + 0.8 * smoothstep(-0.02, 0.03, polarity[polarityOffset + pixel]);
  rawColumns[rawOffset] = f32(row) + displacement;
  rawColumns[rawOffset + 1u] = contrast * darkening *
    smoothstep(0.3, 0.8, above / f32(WINDOW)) * (1.0 - below / f32(WINDOW));
`,de=`
override WIDTH: u32;
override MEDIAN_RADIUS: u32;
override MINIMUM_RISE: f32;
fn hasSpikeEvidence(column: u32) -> bool {
  return rawColumns[rawColumnsOffset + 2u * column + 1u] > 0.05;
}
`,fe=`
  spikes[spikesOffset + index] = 0u;
  if (!hasSpikeEvidence(index)) { return; }
  let first = index - min(index, MEDIAN_RADIUS);
  let end = min(WIDTH, index + MEDIAN_RADIUS + 1u);
  var lower = 0xffffffffu;
  var upper = 0u;
  var count = 0u;
  for (var column = first; column < end; column++) {
    if (hasSpikeEvidence(column)) {
      let bits = bitcast<u32>(rawColumns[rawColumnsOffset + 2u * column]);
      lower = min(lower, bits);
      upper = max(upper, bits);
      count++;
    }
  }
  let row = rawColumns[rawColumnsOffset + 2u * index];
  if (bitcast<f32>(upper) - row <= MINIMUM_RISE) { return; }
  for (var step = 0u; step < 32u; step++) {
    if (lower == upper) { break; }
    let pivot = lower + (upper - lower) / 2u;
    var noGreater = 0u;
    for (var column = first; column < end; column++) {
      if (hasSpikeEvidence(column) && bitcast<u32>(rawColumns[rawColumnsOffset + 2u * column]) <= pivot) {
        noGreater++;
      }
    }
    if (noGreater > count / 2u) { upper = pivot; } else { lower = pivot + 1u; }
  }
  spikes[spikesOffset + index] = u32(bitcast<f32>(lower) - row > MINIMUM_RISE);
`,pe=`
  var rejectedSpike = false;
  if (spikes[spikesOffset + index] != 0u) {
    var runLength = 1u;
    let left = min(index, MAXIMUM_SPIKE_WIDTH);
    let right = min(WIDTH - 1u - index, MAXIMUM_SPIKE_WIDTH);
    for (var distance = 1u; distance <= left; distance++) {
      if (spikes[spikesOffset + index - distance] == 0u) { break; }
      runLength++;
    }
    for (var distance = 1u; distance <= right; distance++) {
      if (spikes[spikesOffset + index + distance] == 0u) { break; }
      runLength++;
    }
    rejectedSpike = runLength <= MAXIMUM_SPIKE_WIDTH;
  }
`,I=`
const BELOW_BAND = 0u;
const ABOVE_BAND = 1u;
const EDGE_WEIGHT = 2u;
const JUMP_COST = 3u;
const JUMP_CAP = 4u;
const MINIMUM_CONFIDENCE = 5u;
const FIT_TOLERANCE = 6u;
`,L=`
const ACTIVE_FIT = 0u;
const VALID_MODEL = 1u;
const ITERATION_COUNT = 2u;
const FAILED_TO_CONVERGE = 3u;
const LIMIT_REACHED = 4u;
const INVALID_COUNT = 5u;
`,me=`
override SAMPLE_COUNT: u32;
override SAMPLE_COLUMNS: u32;
override GROUP_COUNT: u32;
override SAMPLE_STEP: u32;
override IS_REFIT: u32;
override IS_REWEIGHT: u32;
const STATISTIC_COUNT = 62u;
const FIT_LANES = 64u;
var<workgroup> statisticTiles: array<f32, 3968>;
`,he=`
  let lane = localInvocationIndex;
  let tileIndex = index / FIT_LANES;
  var statistics: array<f32, STATISTIC_COUNT>;
  if (index < SAMPLE_COUNT) {
    let column = (index % SAMPLE_COLUMNS) * SAMPLE_STEP;
    let row = (index / SAMPLE_COLUMNS) * SAMPLE_STEP;
    let pixel = row * WIDTH + column;
    let fromTop = 1.0 - f32(row) / f32(HEIGHT);
    let fromTopSquared = fromTop * fromTop;
    var weight = prior[priorOffset + pixel] * fromTopSquared * fromTopSquared * fromTopSquared;
    if (IS_REFIT == 1u) {
      let distance = i32(previousBoundary[previousBoundaryOffset + column]) - i32(row);
      let aboveBand = i32(parameters[parametersOffset + ABOVE_BAND]);
      weight = select(0.0, (0.2 + prior[priorOffset + pixel]) *
        select(0.2, 1.0, distance < aboveBand), distance > 4);
    }
    if (weight > 0.0) {
      let horizontal = f32(column) / f32(WIDTH) - 0.5;
      let vertical = f32(row) / f32(HEIGHT) - 0.5;
      let verticalSquared = vertical * vertical;
      let basis = array<f32, 8>(1.0, horizontal, vertical, horizontal * horizontal,
        horizontal * vertical, verticalSquared, verticalSquared * vertical,
        horizontal * verticalSquared);
      let colour = imageColour(pixel);
      if (IS_REWEIGHT == 1u) {
        var prediction = vec3<f32>(0.0);
        for (var term = 0u; term < 8u; term++) {
          prediction += basis[term] * vec3<f32>(
            model[modelOffset + term], model[modelOffset + 8u + term], model[modelOffset + 16u + term]);
        }
        let residual = colour - prediction;
        let squaredResidual = dot(residual, residual);
        let sigma = model[modelOffset + 24u];
        weight /= 1.0 + squaredResidual / (sigma * sigma);
        statistics[61] = weight * squaredResidual;
      }
      statistics[60] = weight;
      var statistic = 0u;
      for (var rowTerm = 0u; rowTerm < 8u; rowTerm++) {
        for (var columnTerm = rowTerm; columnTerm < 8u; columnTerm++) {
          statistics[statistic] = weight * basis[rowTerm] * basis[columnTerm];
          statistic++;
        }
        for (var channel = 0u; channel < 3u; channel++) {
          statistics[36u + 8u * channel + rowTerm] = weight * basis[rowTerm] * colour[channel];
        }
      }
    }
  }
  for (var statistic = 0u; statistic < STATISTIC_COUNT; statistic++) {
    statisticTiles[statistic * FIT_LANES + lane] = statistics[statistic];
  }
  workgroupBarrier();
  for (var stride = FIT_LANES / 2u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      for (var statistic = 0u; statistic < STATISTIC_COUNT; statistic++) {
        let entry = statistic * FIT_LANES + lane;
        statisticTiles[entry] += statisticTiles[entry + stride];
      }
    }
    workgroupBarrier();
  }
  if (tileIndex < GROUP_COUNT && lane < STATISTIC_COUNT) {
    partials[partialsOffset + tileIndex * STATISTIC_COUNT + lane] = statisticTiles[lane * FIT_LANES];
  }
`,ge=`
  const STATISTIC_COUNT = 62u;
  const FIT_LANES = 64u;
  let statistic = index % STATISTIC_COUNT;
  let start = (index / STATISTIC_COUNT) * FIT_LANES;
  let length = min(FIT_LANES, SOURCE_LENGTH - start);
  var total = 0.0;
  for (var offset = 0u; offset < length; offset++) {
    total += partials[partialsOffset + (start + offset) * STATISTIC_COUNT + statistic];
  }
  merged[mergedOffset + index] = total;
`,_e=L+I+D+E(8)+`
override LAST_ITERATION: u32;
fn stopFit(failed: bool, exhausted: bool) {
  state[stateOffset + ACTIVE_FIT] = 0u;
  state[stateOffset + FAILED_TO_CONVERGE] |= u32(failed);
  state[stateOffset + LIMIT_REACHED] |= u32(exhausted);
}
`,ve=`
  if (state[stateOffset + ACTIVE_FIT] == 0u) { return; }
  state[stateOffset + ITERATION_COUNT] += 1u;
  let weightSum = totals[totalsOffset + 60u];
  if (weightSum < 20.0) {
    stopFit(true, false);
    return;
  }
  var matrix: array<f32, 64>;
  var statistic = 0u;
  for (var column = 0u; column < 8u; column++) {
    for (var row = column; row < 8u; row++) {
      matrix[row * 8u + column] = totals[totalsOffset + statistic];
      statistic++;
    }
    matrix[column * 8u + column] += 1e-3 * weightSum;
  }
  var factorization = factorDenseCholesky_8(&matrix, 8u, false, 0.0);
  if (factorization.status != 0u) {
    stopFit(true, false);
    return;
  }
  var coefficients: array<f32, 24>;
  for (var channel = 0u; channel < 3u; channel++) {
    var vector: array<f32, 8>;
    for (var term = 0u; term < 8u; term++) {
      vector[term] = totals[totalsOffset + 36u + channel * 8u + term];
    }
    if (!solveDenseCholesky_8(&matrix, &factorization, &vector)) {
      stopFit(true, false);
      return;
    }
    for (var term = 0u; term < 8u; term++) {
      coefficients[channel * 8u + term] = vector[term];
    }
  }
  let hadModel = state[stateOffset + VALID_MODEL] != 0u;
  let sigma = select(0.1, clamp(sqrt(totals[totalsOffset + 61u] / weightSum), 0.015, 0.05), hadModel);
  var change = abs(sigma - model[modelOffset + 24u]);
  var coefficientScale = 1.0;
  for (var term = 0u; term < 24u; term++) {
    change = max(change, abs(coefficients[term] - model[modelOffset + term]));
    coefficientScale = max(coefficientScale, abs(coefficients[term]));
    model[modelOffset + term] = coefficients[term];
  }
  model[modelOffset + 24u] = sigma;
  state[stateOffset + VALID_MODEL] = 1u;
  let converged = hadModel && change <= parameters[parametersOffset + FIT_TOLERANCE] * coefficientScale;
  if (converged || LAST_ITERATION == 1u) {
    stopFit(!converged, !converged);
  }
`,ye=`
  if (state[stateOffset + VALID_MODEL] == 0u) {
    sky[skyOffset + index] = fallback[fallbackOffset + index];
    return;
  }
  let horizontal = f32(index % WIDTH) / f32(WIDTH) - 0.5;
  let vertical = f32(index / WIDTH) / f32(HEIGHT) - 0.5;
  let verticalSquared = vertical * vertical;
  var predicted = vec3<f32>(0.0);
  for (var channel = 0u; channel < 3u; channel++) {
    let base = modelOffset + channel * 8u;
    let intercept = model[base] + model[base + 2u] * vertical +
      model[base + 5u] * verticalSquared + model[base + 6u] * verticalSquared * vertical;
    let linear = model[base + 1u] + model[base + 4u] * vertical + model[base + 7u] * verticalSquared;
    predicted[channel] = intercept + horizontal * (linear + horizontal * model[base + 3u]);
  }
  let colour = imageColour(index);
  let difference = colour - predicted;
  let luminanceDifference = (difference.r + difference.g + difference.b) / 3.0;
  let chroma = difference - vec3<f32>(luminanceDifference);
  let brightest = max(colour.r, max(colour.g, colour.b));
  let saturation = (brightest - min(colour.r, min(colour.g, colour.b))) / max(brightest, 1e-10);
  let predictedBrightest = max(0.001, max(predicted.r, max(predicted.g, predicted.b)));
  let predictedSaturation = (predictedBrightest - min(predicted.r, min(predicted.g, predicted.b))) /
    predictedBrightest;
  let sigma = 2.0 * model[modelOffset + 24u];
  var probability = exp(-(luminanceDifference * luminanceDifference + dot(chroma, chroma)) /
    (sigma * sigma));
  let cloud = smoothstep(0.0, 0.08, predictedSaturation - saturation) * smoothstep(0.45, 0.6, brightest);
  if (luminanceDifference > 0.0) {
    probability = max(probability, max(cloud, 0.2));
  } else {
    probability = max(probability, cloud * (1.0 - smoothstep(0.08, 0.2, -luminanceDifference)));
  }
  let green = smoothstep(0.0, 0.06, colour.g - colour.b);
  let smoothness = 1.0 - smoothstep(0.03, 0.1, textureValues[textureValuesOffset + index]);
  sky[skyOffset + index] = probability * smoothness * (1.0 - green);
`,R=64,z=`
override WIDTH: u32;
override JUMP_TOLERANCE: f32;
fn sameRun(left: u32, right: u32) -> bool {
  let first = rawColumns[rawColumnsOffset + 2u * left];
  let second = rawColumns[rawColumnsOffset + 2u * right];
  return (first < 0.0 && second < 0.0) ||
    (first >= 0.0 && second >= 0.0 && abs(first - second) <= JUMP_TOLERANCE);
}
`,B=`
  let base = runsOffset + 3u * index;
  var first = runs[base];
  var last = runs[base + 1u];
  var top = bitcast<f32>(runs[base + 2u]);
  if (first > 0u && sameRun(first - 1u, first)) {
    let neighbour = runsOffset + 3u * (first - 1u);
    first = runs[neighbour];
    top = min(top, bitcast<f32>(runs[neighbour + 2u]));
  }
  if (last + 1u < WIDTH && sameRun(last, last + 1u)) {
    let neighbour = runsOffset + 3u * (last + 1u);
    last = runs[neighbour + 1u];
    top = min(top, bitcast<f32>(runs[neighbour + 2u]));
  }
  let destinationBase = destinationOffset + 3u * index;
  destination[destinationBase] = first;
  destination[destinationBase + 1u] = last;
  destination[destinationBase + 2u] = bitcast<u32>(top);
`,V=`
  let base = runsOffset + 3u * index;
  let first = runs[base];
  let last = runs[base + 1u];
  let top = bitcast<f32>(runs[base + 2u]);
  let row = rawColumns[rawColumnsOffset + 2u * index];
  let length = f32(last - first + 1u);
  var weight = 0.0;
  if (row >= 0.0) {
    var factor = smoothstep(0.01 * f32(WIDTH), 0.06 * f32(WIDTH), length);
    var tallerThanLeft = true;
    var tallerThanRight = true;
    if (first > 0u) {
      let neighbour = rawColumns[rawColumnsOffset + 2u * (first - 1u)];
      tallerThanLeft = neighbour < 0.0 || neighbour - top > 0.03 * f32(HEIGHT);
    }
    if (last + 1u < WIDTH) {
      let neighbour = rawColumns[rawColumnsOffset + 2u * (last + 1u)];
      tallerThanRight = neighbour < 0.0 || neighbour - top > 0.03 * f32(HEIGHT);
    }
    if (length < 0.12 * f32(WIDTH) && tallerThanLeft && tallerThanRight) { factor = 0.0; }
    weight = rawColumns[rawColumnsOffset + 2u * index + 1u] * factor;
  }
  continuity[continuityOffset + index] = weight;
  let eligible = row >= 0.0 && weight > 0.0 && weight >= parameters[parametersOffset + MINIMUM_CONFIDENCE];
  medianKeys[medianKeysOffset + index] = select(0xffffffffu, bitcast<u32>(row), eligible);
`,H=`
override WIDTH: u32;
override HEIGHT: u32;
override TREND_RADIUS: u32;
const MISSING_ROW = 0xffffffffu;

fn globalTrend() -> u32 {
  var first = 0u;
  var end = WIDTH;
  for (var step = 0u; step < 32u && first < end; step++) {
    let middle = first + (end - first) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] == MISSING_ROW) { end = middle; }
    else { first = middle + 1u; }
  }
  if (first == 0u) { return MISSING_ROW; }
  return sortedKeys[sortedKeysOffset + first / 2u];
}

fn localTrend(column: u32, row: f32) -> u32 {
  let first = column - min(column, TREND_RADIUS);
  let end = min(WIDTH, column + TREND_RADIUS + 1u);
  var count = 0u;
  var lower = MISSING_ROW;
  var upper = 0u;
  for (var neighbour = first; neighbour < end; neighbour++) {
    let key = medianKeys[medianKeysOffset + neighbour];
    if (key != MISSING_ROW) {
      count++;
      lower = min(lower, key);
      upper = max(upper, key);
    }
  }
  if (2u * count <= TREND_RADIUS) { return globalTrend(); }
  // The trend cannot attenuate the column when even the highest sample is within 5% of image height.
  if ((bitcast<f32>(upper) - row) / f32(HEIGHT) <= 0.05) { return upper; }
  for (var step = 0u; step < 32u && lower < upper; step++) {
    let pivot = lower + (upper - lower) / 2u;
    var noGreater = 0u;
    for (var neighbour = first; neighbour < end; neighbour++) {
      noGreater += u32(medianKeys[medianKeysOffset + neighbour] <= pivot);
    }
    if (noGreater > count / 2u) { upper = pivot; } else { lower = pivot + 1u; }
  }
  return lower;
}
`,U=`
  let offset = rawColumnsOffset + 2u * index;
  var row = rawColumns[offset];
  var weight = continuity[continuityOffset + index];
  let threshold = parameters[parametersOffset + MINIMUM_CONFIDENCE];
  if (row >= 0.0 && weight > 0.0 && weight >= threshold) {
    let trend = localTrend(index, row);
    if (trend != MISSING_ROW) {
      let rise = (bitcast<f32>(trend) - row) / f32(HEIGHT);
      weight *= 1.0 - smoothstep(0.05, 0.12, rise);
    }
  }
  if (row < 0.0 || weight <= 0.0 || weight < threshold) {
    row = -1.0;
    weight = 0.0;
  }
  filtered[filteredOffset + 2u * index] = row;
  filtered[filteredOffset + 2u * index + 1u] = weight;
`;function be(e,t){let{graph:n,kernel:r,nodes:i,bindFloat:a,bindUint:o}=e,{id:s,width:c,height:l,rawColumns:u,parameters:d,state:p,output:m}=t,h=a(`parameters`,d),g=a(`rawColumns`,u),_=Math.ceil(Math.log2(c)),v=[f(n,`${s}-runs-even`,`uint32`,3*c),..._?[f(n,`${s}-runs-odd`,`uint32`,3*c)]:[]];r(`init-runs`,{invocationCount:c,bindings:[g,o(`destination`,v[0],!0)],body:`
      let base = destinationOffset + 3u * index;
      destination[base] = index;
      destination[base + 1u] = index;
      destination[base + 2u] = bitcast<u32>(rawColumns[rawColumnsOffset + 2u * index]);
    `});for(let e=0;e<_;e++)r(`join-runs-${e}`,{invocationCount:c,bindings:[g,o(`runs`,v[e%2]),o(`destination`,v[1-e%2],!0)],declarations:z,constants:{WIDTH:c,JUMP_TOLERANCE:Math.max(3,.012*l)},body:B});let y=f(n,`${s}-continuity`,`float32`,c),b=f(n,`${s}-trend-keys`,`uint32`,c);r(`weigh-runs`,{invocationCount:c,bindings:[g,o(`runs`,v[_%2]),h,a(`continuity`,y,!0),o(`medianKeys`,b,!0)],declarations:I+`override WIDTH: u32; override HEIGHT: u32;`,constants:{WIDTH:c,HEIGHT:l},body:V});let x=f(n,`${s}-sorted-trend-keys`,`uint32`,c),S=f(n,`${s}-sorted-trend-payload`,`uint32`,c);i.push(...new T({id:`${s}-sort-trend`,keys:b,values:b,outputKeys:x,outputValues:S,algorithm:`bitonic`}).getCommandNodes(n));let C=f(n,`${s}-filtered-columns`,`float32`,2*c);r(`weigh-trend`,{invocationCount:c,bindings:[g,a(`continuity`,y),o(`medianKeys`,b),o(`sortedKeys`,x),h,a(`filtered`,C,!0)],declarations:I+H,constants:{WIDTH:c,HEIGHT:l,TREND_RADIUS:Math.min(R,Math.round(.1*c))},body:U});let w=f(n,`${s}-spikes`,`uint32`,c),E=Math.min(R/2,Math.max(2,Math.round(.02*c)));r(`flag-spikes`,{invocationCount:c,bindings:[a(`rawColumns`,C),o(`spikes`,w,!0)],declarations:de,constants:{WIDTH:c,MEDIAN_RADIUS:Math.min(R,Math.max(2*E,Math.round(.04*c))),MINIMUM_RISE:Math.max(3,.01*l)},body:fe}),r(`publish-columns`,{invocationCount:c,bindings:[o(`state`,p),a(`rawColumns`,C),o(`spikes`,w),{name:`skylineRow`,view:m.skylineRow,type:`u32`,access:`read_write`},a(`confidence`,m.confidence,!0),...m.validity?[o(`validity`,m.validity,!0)]:[]],declarations:L+`
      override WIDTH: u32;
      override MAXIMUM_SPIKE_WIDTH: u32;
    `,constants:{WIDTH:c,MAXIMUM_SPIKE_WIDTH:E},body:`
      ${pe}
      let row = rawColumns[rawColumnsOffset + 2u * index];
      let weight = rawColumns[rawColumnsOffset + 2u * index + 1u];
      let usable = state[stateOffset + INVALID_COUNT] == 0u && row >= 0.0 && !rejectedSpike;
      skylineRow[skylineRowOffset + index] = select(0x7fc00000u, bitcast<u32>(row), usable);
      confidence[confidenceOffset + index] = select(0.0, weight, usable);
      ${m.validity?`validity[validityOffset + index] = u32(usable);`:``}
    `})}var xe=`
override WIDTH: u32;
override HEIGHT: u32;
override PIXEL_COUNT: u32;
`,Se=`
  let pixel = image[imageOffset + index];
  colours[coloursOffset + index] = f32(pixel & 255u) / 255.0;
  colours[coloursOffset + PIXEL_COUNT + index] = f32((pixel >> 8u) & 255u) / 255.0;
  colours[coloursOffset + 2u * PIXEL_COUNT + index] = f32((pixel >> 16u) & 255u) / 255.0;
`,Ce=`
  let pixel = index % PIXEL_COUNT;
  let plane = index - pixel;
  let column = pixel % WIDTH;
  let row = pixel / WIDTH;
  let coordinate = select(column, row, VERTICAL);
  let lastCoordinate = select(WIDTH, HEIGHT, VERTICAL) - 1u;
  let firstPixel = select(plane + row * WIDTH, plane + column, VERTICAL);
  let stride = select(1u, WIDTH, VERTICAL);
  let firstCopies = RADIUS - min(RADIUS, coordinate);
  let lastCopies = RADIUS - min(RADIUS, lastCoordinate - coordinate);
  let first = source[sourceOffset + firstPixel];
  let last = source[sourceOffset + firstPixel + lastCoordinate * stride];
  destination[destinationOffset + index] =
    (sums[sumsOffset + index] + f32(firstCopies) * first + f32(lastCopies) * last) /
    f32(2u * RADIUS + 1u);
`,W=`
const LUMINANCE_WEIGHTS = vec3<f32>(0.3, 0.59, 0.11);
`,we=`
fn imageColour(pixel: u32) -> vec3<f32> {
  return vec3<f32>(
    colours[coloursOffset + pixel],
    colours[coloursOffset + PIXEL_COUNT + pixel],
    colours[coloursOffset + 2u * PIXEL_COUNT + pixel]
  );
}
`,Te=`
  let column = index % WIDTH;
  let row = index / WIDTH;
  var magnitude = 0.0;
  if (column > 0u && column + 1u < WIDTH && row > 0u && row + 1u < HEIGHT) {
    let horizontal = dot(LUMINANCE_WEIGHTS, imageColour(index + 1u) - imageColour(index - 1u));
    let vertical = dot(LUMINANCE_WEIGHTS, imageColour(index + WIDTH) - imageColour(index - WIDTH));
    magnitude = length(vec2<f32>(horizontal, vertical));
  }
  gradient[gradientOffset + index] = magnitude;
`,Ee=`
  let row = index / WIDTH;
  var signedStep = 0.0;
  var magnitude = 0.0;
  if (row >= 3u && row + 2u < HEIGHT) {
    let above = imageColour(index - WIDTH) + imageColour(index - 2u * WIDTH) +
      imageColour(index - 3u * WIDTH);
    let below = imageColour(index) + imageColour(index + WIDTH) + imageColour(index + 2u * WIDTH);
    let difference = (above - below) / 3.0;
    signedStep = dot(LUMINANCE_WEIGHTS, difference);
    magnitude = length(difference) * select(0.4, 1.0, signedStep > 0.0);
  }
  edge[edgeOffset + index] = magnitude;
  polarity[polarityOffset + index] = signedStep;
`,G=`
  let colour = imageColour(index);
  let luminance = dot(LUMINANCE_WEIGHTS, colour);
  let brightest = max(colour.r, max(colour.g, colour.b));
  let darkest = min(colour.r, min(colour.g, colour.b));
  let saturation = (brightest - darkest) / max(brightest, 1e-10);
  let textureValue = textureValues[textureValuesOffset + index];
  let blue = smoothstep(0.02, 0.12, colour.b - colour.r) *
    smoothstep(-0.02, 0.04, colour.b - colour.g);
  let blueSky = blue * smoothstep(0.15, 0.4, luminance);
  let cloud = smoothstep(0.5, 0.7, luminance) * (1.0 - smoothstep(0.15, 0.3, saturation)) *
    (1.0 - smoothstep(0.04, 0.12, textureValue));
  let green = smoothstep(0.0, 0.06, colour.g - colour.b);
  let smoothness = 1.0 - smoothstep(0.015, 0.05, textureValue);
  prior[priorOffset + index] = max(blueSky * smoothness, cloud) * (1.0 - green);
`;function De(e,t){let{graph:n,nodes:r,kernel:i,bindFloat:a,bindUint:o}=e,{id:s,width:c,height:l,pixelCount:u,image:p}=t,m={WIDTH:c,HEIGHT:l,PIXEL_COUNT:u},h=(e,t)=>f(n,`${s}-${e}`,`float32`,t),g=h(`unpacked`,3*u),_=h(`smooth-colours`,3*u),v=h(`edge`,u),y=h(`edge-polarity`,u),b=h(`prior`,u),x=h(`box-taps`,7);r.push(C(n,{id:`${s}-fill-box-taps`,operation:s,view:x,type:`f32`,value:`1.0`})),i(`unpack`,{invocationCount:u,declarations:`override PIXEL_COUNT: u32;`,constants:{PIXEL_COUNT:u},bindings:[o(`image`,p.values),a(`colours`,g,!0)],body:Se});function S(e,t,o,f,p,g=h(e,p*u)){let _=2*o+1,v=n.createDataView(x.buffer,{format:`float32`,length:_}),y=h(`${e}-sums`,g.length),b={kernel:v,width:c,kernelWidth:f?1:_,kernelHeight:f?_:1,strategy:`direct`,boundary:`zero`};if(f&&p>1)for(let i=0;i<p;i++){let a=i*u*Float32Array.BYTES_PER_ELEMENT;r.push(...new d({...b,id:`${s}-${e}-sum-${i}`,height:l,input:n.createDataView(t.buffer,{format:`float32`,length:u,byteOffset:a}),output:n.createDataView(y.buffer,{format:`float32`,length:u,byteOffset:a})}).getCommandNodes(n))}else r.push(...new d({...b,id:`${s}-${e}-sum`,height:l*p,input:t,output:y}).getCommandNodes(n));return i(`${e}-clamp-border`,{invocationCount:g.length,bindings:[a(`source`,t),a(`sums`,y),a(`destination`,g,!0)],declarations:xe+`override RADIUS: u32; override VERTICAL: bool;`,constants:{...m,RADIUS:o,VERTICAL:Number(f)},body:Ce}),g}S(`colour-vertical`,S(`colour-horizontal`,g,1,!1,3),1,!0,3,_);let w=h(`gradient`,u),T=xe+we+W;i(`gradient`,{invocationCount:u,bindings:[a(`colours`,_),a(`gradient`,w,!0)],declarations:T,constants:m,body:Te});let E=S(`texture-vertical`,S(`texture-horizontal`,w,3,!1,1),3,!0,1);return i(`vertical-edge`,{invocationCount:u,bindings:[a(`colours`,S(`edge-horizontal`,g,2,!1,3)),a(`edge`,v,!0),a(`polarity`,y,!0)],declarations:T,constants:m,body:Ee}),i(`sky-prior`,{invocationCount:u,bindings:[a(`colours`,_),a(`textureValues`,E),a(`prior`,b,!0)],declarations:`override PIXEL_COUNT: u32;`+we+W,constants:{PIXEL_COUNT:u},body:G}),{colours:_,textureValues:E,edge:v,polarity:y,prior:b}}var Oe=`GPUImageSkyline`,ke=64;function K(e,t,n=!1){return{name:e,view:t,type:`f32`,access:n?`read_write`:`read`}}function q(e,t,n=!1){return{name:e,view:t,type:`u32`,access:n?`read_write`:`read`}}function Ae(e,t){let n=[];return{graph:e,nodes:n,kernel:(r,i)=>{n.push(S(e,{id:`${t}-${r}`,operation:Oe,workgroupSize:ke,...i}))},bindFloat:K,bindUint:q}}function je(e,t){let{id:n,image:r,width:i,height:a,pixelCount:o,statesPerColumn:s,stateCount:c,maximumRowStep:u,rangeMinimumLevels:d,maximumIterations:p,sampleColumns:m,sampleCount:h,fitLevelLengths:g,dispatchTableLength:_,probabilityScale:S,parameters:C,output:w}=t,T=Ae(e,n),{nodes:E,kernel:D}=T,O=(t,r)=>f(e,`${n}-${t}`,`float32`,r),k=(t,r)=>f(e,`${n}-${t}`,`uint32`,r),A=K(`parameters`,C),j={WIDTH:i,HEIGHT:a,PIXEL_COUNT:o},M={WIDTH:i,HEIGHT:a,STATES_PER_COLUMN:s,PROBABILITY_SCALE:S},N=xe+we,{colours:P,textureValues:de,edge:fe,polarity:pe,prior:R}=De(T,t),z=k(`fit-state`,6),B=q(`state`,z),V=q(`state`,z,!0),H=r.validity,U=H&&k(`invalid-pixel-count`,1);if(H&&U){let t=k(`invalid-pixel-flags`,o);D(`invalid-pixel-flags`,{invocationCount:o,bindings:[q(`validity`,H),q(`invalidFlags`,t,!0)],body:`invalidFlags[invalidFlagsOffset + index] = u32(validity[validityOffset + index] == 0u);`}),E.push(...new v({id:`${n}-count-invalid`,input:t,output:U,operation:`sum`}).getCommandNodes(e))}D(`reset-fit-status`,{invocationCount:1,bindings:[V,...U?[q(`invalidCount`,U)]:[]],declarations:L,body:`
      state[stateOffset + ITERATION_COUNT] = 0u;
      let invalid = ${U?`invalidCount[invalidCountOffset]`:`0u`};
      let exhausted = u32(${p===0} && invalid == 0u);
      state[stateOffset + FAILED_TO_CONVERGE] = exhausted;
      state[stateOffset + LIMIT_REACHED] = exhausted;
      state[stateOffset + INVALID_COUNT] = invalid;
    `});let Se=k(`column-probabilities`,c),Ce=k(`column-starts`,c),W=k(`column-prefix`,c),Te=O(`unary`,2*c),Ee=[O(`even-costs`,2*s),O(`odd-costs`,2*s)],G=d?[k(`even-range-minima`,4*s),k(`odd-range-minima`,4*s)]:void 0,je=k(`backpointers`,c),J=O(`terminal-words`,s),Y=O(`minimum-cost-head`,1),Me=O(`minimum-cost-correction`,1),Ne=k(`terminal-candidates`,s),X=k(`final-row`,1),Pe=O(`capped-edges`,c),Z=k(`edge-column-offsets`,i+1),Q=O(`peak-edges`,i);D(`capped-edges`,{invocationCount:c,bindings:[K(`edge`,fe),K(`cappedEdges`,Pe,!0),q(`columnOffsets`,Z,!0)],declarations:`override WIDTH: u32; override HEIGHT: u32; override STATES_PER_COLUMN: u32;`,constants:{WIDTH:i,HEIGHT:a,STATES_PER_COLUMN:s},body:te}),E.push(...new b({id:`${n}-peak-edges`,input:Pe,segmentOffsets:Z,output:Q,operation:`max`}).getCommandNodes(e));function $(t,r){D(`${t}-prefix-input`,{invocationCount:c,bindings:[K(`sky`,r),q(`probabilityWords`,Se,!0),q(`segmentFlags`,Ce,!0)],declarations:F,constants:M,body:ee}),E.push(...new y({id:`${n}-${t}-prefix`,input:Se,output:W,segmentFlags:Ce}).getCommandNodes(e)),D(`${t}-unary`,{invocationCount:c,bindings:[q(`prefix`,W),K(`cappedEdges`,Pe),K(`peakEdges`,Q),A,K(`unary`,Te,!0)],declarations:F+I,constants:M,body:ne});for(let e=0;e<i;e++){let n=e===0?Te:Ee[1-e%2],r=e>0&&G!==void 0;if(r){let r=`${t}-viterbi-range-${e}`;D(`${r}-init`,{invocationCount:s,bindings:[q(`destination`,G[0],!0)],body:`
            for (var entry = 0u; entry < 4u; entry++) {
              destination[destinationOffset + 4u * index + entry] = index;
            }
          `});for(let e=0;e<d;e++)D(`${r}-merge-${e}`,{invocationCount:s,bindings:[K(`previous`,n),A,q(`minima`,G[e%2]),q(`destination`,G[1-e%2],!0)],declarations:I+re+se+`override STATES_PER_COLUMN: u32; override SHIFT: u32;`,constants:{STATES_PER_COLUMN:s,SHIFT:2**e},body:`
              let choices = joinRanges(index, SHIFT, STATES_PER_COLUMN, parameters[parametersOffset + JUMP_COST]);
              for (var entry = 0u; entry < 4u; entry++) {
                destination[destinationOffset + 4u * index + entry] = choices[entry];
              }
            `})}D(`${t}-viterbi-${e}`,{invocationCount:s,bindings:[K(`unary`,Te),A,K(`previous`,n),...r?[q(`minima`,G[d%2])]:[],K(`current`,Ee[e%2],!0),q(`backpointers`,je,!0)],declarations:I+re+ie+(r?se+`override COLUMN: u32; override STATES_PER_COLUMN: u32; override FINAL_SHIFT: u32;`:ae),constants:{COLUMN:e,STATES_PER_COLUMN:s,...r?{FINAL_SHIFT:u+1-2**d}:{MAXIMUM_ROW_STEP:u}},body:r?ce:oe})}let a=Ee[(i-1)%2];D(`${t}-terminal-heads`,{invocationCount:s,bindings:[K(`costs`,a),K(`words`,J,!0)],body:`words[wordsOffset + index] = costs[costsOffset + 2u * index];`});function o(r,i){E.push(...new v({id:`${n}-${t}-terminal-${r}`,input:J,output:i,operation:`min`}).getCommandNodes(e))}o(`minimum-head`,Y),D(`${t}-terminal-corrections`,{invocationCount:s,bindings:[K(`costs`,a),K(`minimumHead`,Y),K(`words`,J,!0)],body:`
        let offset = costsOffset + 2u * index;
        words[wordsOffset + index] = select(bitcast<f32>(0x7f7fffffu), costs[offset + 1u],
          costs[offset] == minimumHead[minimumHeadOffset]);
      `}),o(`minimum-correction`,Me),D(`${t}-terminal-candidates`,{invocationCount:s,bindings:[K(`costs`,a),K(`minimumHead`,Y),K(`minimumCorrection`,Me),q(`candidates`,Ne,!0)],body:`
        let offset = costsOffset + 2u * index;
        let cheapest = costs[offset] == minimumHead[minimumHeadOffset] &&
          costs[offset + 1u] == minimumCorrection[minimumCorrectionOffset];
        candidates[candidatesOffset + index] = select(0xffffffffu, index, cheapest);
      `}),E.push(...new v({id:`${n}-${t}-terminal-row`,input:Ne,output:X,operation:`min`}).getCommandNodes(e));let l=k(`${t}-boundary`,i);for(let e=i-1;e>=0;e-=64)D(`${t}-backtrack-${e}`,{invocationCount:1,bindings:[q(`finalRow`,X),q(`backpointers`,je),q(`boundary`,l,!0)],declarations:`
          override WIDTH: u32;
          override STATES_PER_COLUMN: u32;
          override END_COLUMN: u32;
          override FIRST_COLUMN: u32;
        `,constants:{WIDTH:i,STATES_PER_COLUMN:s,END_COLUMN:e,FIRST_COLUMN:Math.max(0,e-64+1)},body:le});return l}function Fe(){let t=O(`model`,25),r=g.map((e,t)=>O(`fit-level-${t}`,e*62)),i=x(e,{id:`${n}-fit-dispatch-template`,operation:Oe,shapes:[[g[0]*64,64],...g.slice(1).map(e=>[e*62,ke]),[1,ke]]}),a=i.view.length;D(`fit-dispatch-template`,{invocationCount:1,bindings:[i.binding],body:i.armWGSL});let s=[`even`,`odd`].map(t=>f(e,`${n}-${t}-fit-dispatch`,`uint32`,_,l.STORAGE|l.INDIRECT)),c=q(`dispatchTemplate`,i.view);function u(t){let n=s[t%2],r=Math.floor(t/2)*64*Uint32Array.BYTES_PER_ELEMENT;return e.createDataView(n.buffer,{format:`uint32`,length:a,byteOffset:r})}function d(e,i){D(`${e}-begin-fit`,{invocationCount:_,bindings:[V,K(`model`,t,!0),c,q(`evenDispatch`,s[0],!0),q(`oddDispatch`,s[1],!0)],declarations:L+`override DISPATCH_WORDS: u32;`,constants:{DISPATCH_WORDS:a},body:`
          let shouldFit = state[stateOffset + INVALID_COUNT] == 0u;
          var argument = 0u;
          if (shouldFit && index < DISPATCH_WORDS) {
            argument = dispatchTemplate[dispatchTemplateOffset + index];
          }
          evenDispatch[evenDispatchOffset + index] = argument;
          oddDispatch[oddDispatchOffset + index] = 0u;
          if (index == 0u) {
            state[stateOffset + ACTIVE_FIT] = u32(shouldFit);
            state[stateOffset + VALID_MODEL] = 0u;
            for (var term = 0u; term < 25u; term++) { model[modelOffset + term] = 0.0; }
          }
        `});for(let o=0;o<p;o++){let s=`${e}-fit-${o}`,l=u(o),d=o===p-1,f=d?void 0:u(o+1),_=e=>({condition:{id:`${n}-${s}-dispatch-${e}`,source:`gpu`,mode:`indirect`,buffer:l.buffer,byteOffset:l.byteOffset+3*e*Uint32Array.BYTES_PER_ELEMENT},extraResources:[{buffer:l,usage:`indirect`}]});D(`${s}-accumulate`,{..._(0),invocationCount:g[0]*64,workgroupSize:64,guardIndex:!1,bindings:[K(`colours`,P),K(`prior`,R),q(`previousBoundary`,i??z),A,K(`model`,t),K(`partials`,r[0],!0)],declarations:N+I+me,constants:{...j,SAMPLE_COUNT:h,SAMPLE_COLUMNS:m,GROUP_COUNT:g[0],SAMPLE_STEP:4,IS_REFIT:Number(!!i),IS_REWEIGHT:Number(o>0)},body:he});for(let e=1;e<r.length;e++)D(`${s}-reduce-${e}`,{..._(e),invocationCount:r[e].length,bindings:[K(`partials`,r[e-1]),K(`merged`,r[e],!0)],declarations:`override SOURCE_LENGTH: u32;`,constants:{SOURCE_LENGTH:g[e-1]},body:ge});D(`${s}-solve`,{..._(g.length),invocationCount:1,bindings:[K(`totals`,r[r.length-1]),K(`model`,t,!0),V,A,...f?[c,q(`nextDispatch`,f,!0)]:[]],declarations:_e+`fn solveSkyModel() { ${ve} }`+(f?`override DISPATCH_WORDS: u32;`:``),constants:{LAST_ITERATION:Number(d),...f?{DISPATCH_WORDS:a}:{}},body:`
            solveSkyModel();
            ${f?`
            if (state[stateOffset + ACTIVE_FIT] != 0u) {
              for (var word = 0u; word < DISPATCH_WORDS; word++) {
                nextDispatch[nextDispatchOffset + word] = dispatchTemplate[dispatchTemplateOffset + word];
              }
            }
            `:``}
          `})}}function v(e,n,r){d(e,r);let i=O(`${e}-sky`,o);return D(`${e}-probability`,{invocationCount:o,bindings:[K(`colours`,P),K(`textureValues`,de),K(`model`,t),B,K(`fallback`,n),K(`sky`,i,!0)],declarations:N+L,constants:j,body:ye}),{sky:i,boundary:$(e,i)}}let y=v(`seed`,R);return v(`refit`,y.sky,y.boundary)}let{sky:Ie,boundary:Le}=p===0?{sky:R,boundary:$(`prior`,R)}:Fe(),Re=O(`raw-columns`,2*i);D(`subpixel-columns`,{invocationCount:i,bindings:[q(`boundary`,Le),K(`sky`,Ie),K(`edge`,fe),K(`polarity`,pe),K(`rawColumns`,Re,!0)],declarations:`override WIDTH: u32; override HEIGHT: u32;`,constants:{WIDTH:i,HEIGHT:a},body:ue}),be(T,{id:n,width:i,height:a,rawColumns:Re,parameters:C,state:z,output:w}),D(`publish-mask`,{invocationCount:o,bindings:[B,q(`boundary`,Le),q(`skyMask`,w.skyMask,!0),...w.skyProbability?[K(`sky`,Ie),K(`skyProbability`,w.skyProbability,!0)]:[]],declarations:L+`override WIDTH: u32;`,constants:{WIDTH:i},body:`
      let complete = state[stateOffset + INVALID_COUNT] == 0u;
      let row = index / WIDTH;
      let column = index % WIDTH;
      skyMask[skyMaskOffset + index] = u32(complete && row < boundary[boundaryOffset + column]);
      ${w.skyProbability?`skyProbability[skyProbabilityOffset + index] = select(0.0, sky[skyOffset + index], complete);`:``}
    `});let ze=w.status,Be=[],Ve=[];for(let[e,t]of[[`complete`,`u32(state[stateOffset + INVALID_COUNT] == 0u)`],[`iterationCount`,`state[stateOffset + ITERATION_COUNT]`],[`converged`,`u32(state[stateOffset + INVALID_COUNT] == 0u && state[stateOffset + FAILED_TO_CONVERGE] == 0u)`],[`iterationLimitReached`,`state[stateOffset + LIMIT_REACHED]`],[`invalidCount`,`state[stateOffset + INVALID_COUNT]`],[`approximation`,`u32(state[stateOffset + INVALID_COUNT] == 0u)`]]){let n=ze?.[e];n&&(Be.push(q(e,n,!0)),Ve.push(`${e}[${e}Offset] = ${t};`))}return Be.length&&D(`publish-status`,{invocationCount:1,bindings:[B,...Be],declarations:L,body:Ve.join(`
`)}),E}var J=[`complete`,`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`approximation`],Y=4294967295,Me=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=Ne(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){let{id:n,device:r,namedInputs:i,namedOutputs:a,requiredScratchBindingBytes:o}=this.plan;return g(n,e.device===r&&e.device.limits.maxStorageBufferBindingSize>=o,`device must match the target graph device and support a ${o}-byte scratch binding`),t(n,e,[...Object.values(i),...Object.values(a)]),je(e,this.plan)}};function Ne(e){let t=m(e,[`id`,`device`,`grid`,`image`,`parameters`,`maximumRowStep`,`maximumIterations`,`output`]),n=t.id??`image-skyline`,{device:a,parameters:c}=t;g(n,a?.type===`webgpu`,`device must support WebGPU`),g(n,!!t.grid,`grid must supply width and height`);let{width:l,height:u}=m(t.grid,[`width`,`height`]);i(n,`grid.width`,l,1,Y),i(n,`grid.height`,u,1,N);let d=l*u,f=u+1,p=l*f;r(n,`grid RGB element count`,3*d,Y),r(n,`grid Viterbi cost word count`,2*p,Y);let v=t.maximumRowStep??Math.min(40,u);i(n,`maximumRowStep`,v,0,u);let y=v>64&&l>1?Math.floor(Math.log2(v+1)):0,b=t.maximumIterations??4;i(n,`maximumIterations`,b,0,Y);let x=Math.ceil(l/4),S=x*Math.ceil(u/4),C=b?[Math.ceil(S/64)]:[];for(;C[C.length-1]>1;)C.push(Math.ceil(C[C.length-1]/64));g(n,!!t.image,`image must supply a packed uint32 buffer band`);let w=m(t.image,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);g(n,w.format===`uint32`&&w.storage?.kind===`buffer`,`image must be a packed uint32 buffer band`),g(n,w.noDataValue===void 0,`image.noDataValue must be omitted; use image.validity`),g(n,w.scale===void 0||w.scale===1,`image.scale must be 1 or omitted`),g(n,w.offset===void 0||w.offset===0,`image.offset must be 0 or omitted`);let{values:T}=m(w.storage,[`values`]),E={values:T,validity:w.validity};X(n,a,`image.storage.values`,T,`uint32`,d),E.validity!==void 0&&X(n,a,`image.validity`,E.validity,`uint32`,d),X(n,a,`parameters`,c,`float32`,7),g(n,!!t.output,`output must supply skylineRow, confidence and skyMask views`);let D=m(t.output,[`skylineRow`,`confidence`,`skyMask`,`skyProbability`,`validity`,`status`]),O=D.status;g(n,O===void 0||typeof O==`object`&&!!O&&!Array.isArray(O),`output.status must map supported names to scalar views`);let k=O&&h(n,O,J),A={};for(let[e,t,r,i]of[[`skylineRow`,`float32`,l,!1],[`confidence`,`float32`,l,!1],[`skyMask`,`uint32`,d,!1],[`skyProbability`,`float32`,d,!0],[`validity`,`uint32`,l,!0]]){let o=D[e];i&&o===void 0||(X(n,a,`output.${e}`,o,t,r),A[`output.${e}`]=o)}for(let e of J){let t=k?.[e];t!==void 0&&(X(n,a,`output.status.${e}`,t,`uint32`,1),A[`output.status.${e}`]=t)}let j={"image.storage.values":T,"image.validity":E.validity,parameters:c};_(n,A,{strictAlignedBindings:!0}),s(n,A,j);let M=Math.ceil(Math.log2(l)),P=l<=256?1:2+M*(M+1)/2,F=14+l+(y?(l-1)*(1+y):0)+18+Math.ceil(l/64),ee=b?1+2*(F+2+b*(C.length+1)):F,te=28+M+P+Number(!!E.validity)*7+ee;o(n,te);let ne=Math.ceil(b/2)*64;return{id:n,device:a,image:E,parameters:c,width:l,height:u,statesPerColumn:f,stateCount:p,pixelCount:d,maximumRowStep:v,rangeMinimumLevels:y,maximumIterations:b,sampleColumns:x,sampleCount:S,fitLevelLengths:C,dispatchTableLength:ne,requiredScratchBindingBytes:Pe(n,a,l,u,[[`grid RGB scratch`,3*d],[`grid Viterbi scratch`,2*p],[`grid fit partials`,(C[0]??0)*62],[`grid Viterbi range minima`,y?4*f:0],[`fit indirect arguments`,ne],[`detector fixed scratch`,32]],ne),probabilityScale:2**Math.floor(Math.log2(Math.min(2**20,Math.floor(Y/u)))),output:{...D,status:k},namedInputs:j,namedOutputs:A,estimatedCommandNodeCount:te}}function X(t,i,o,s,c,u){g(t,s!=null,`${o} must supply a packed ${c} view`),a(s,[c],`${t} ${o}`,t),n(t,o,s,u),g(t,(s.buffer.usage&l.STORAGE)!==0,`${o} buffer usage must include Buffer.STORAGE`);let d=(p(s)+s.length)*Uint32Array.BYTES_PER_ELEMENT;e(i,t,o,d,`reduce the bound view length`),r(t,`${o} buffer bytes`,s.buffer.byteLength,i.limits.maxBufferSize,`device.limits.maxBufferSize`)}function Pe(t,n,i,a,o,s){let{limits:c}=n;g(t,c.maxStorageBuffersPerShaderStage>=7,`device.limits.maxStorageBuffersPerShaderStage must be at least 7`),g(t,s===0||c.maxComputeWorkgroupStorageSize>=15872,`device.limits.maxComputeWorkgroupStorageSize must be at least 15872`);let l=0;for(let[i,a]of o){let o=a*Uint32Array.BYTES_PER_ELEMENT;e(n,t,i,o,`reduce grid dimensions`),l=Math.max(l,o),r(t,`${i} bytes`,o,c.maxBufferSize,`device.limits.maxBufferSize`)}let d=u(n,{width:i,height:3*a,kernelWidth:7,kernelHeight:1,strategy:`direct`,boundary:`zero`});g(t,d.supported,`grid box convolution must fit device limits: ${d.reason??`unsupported`}`);let f=Math.max(i*(a+1),3*i*a,s);return r(t,`grid dispatch workgroups`,Math.max(i,Math.ceil(f/64)),c.maxComputeWorkgroupsPerDimension**3,`device.limits.maxComputeWorkgroupsPerDimension cubed`),l}var Z={width:61,height:41},Q={columns:Z.width,rows:Z.height},$=Z.width*Z.height,Fe=O({parameters:M,createInputs({random:e,world:t}){let n=new Uint32Array($),r=new Float32Array(4*$);for(let t=0;t<Z.height;t++)for(let i=0;i<Z.width;i++){let a=Math.round(25+4*Math.sin(i/7)+2*Math.cos(i/12)-9*Math.exp(-(((i-39)/2.3)**2))),o=Math.round(68*Math.exp(-(((i-23)/11)**2+((t-8)/3.5)**2))),s=Math.round(6*(e()-.5)),c=t<a+4+2*Math.sin(i/11),[l,u,d]=(t<a?[83+t/2+o,141+t/2+o*.6,199+t/4+o*.2]:c?[98,114,117]:[35+t/4,53+t/3+i%4,34+t/3]).map(e=>Math.round(e+s)),f=t*Z.width+i;n[f]=255<<24|d<<16|u<<8|l,r.set([(l/255)**2.2,(u/255)**2.2,(d/255)**2.2,1],4*f)}return{pixels:n,colors:r,world:t}},build(e,{pixels:t,colors:n}){let r=e.upload(`photo`,`uint32`,t),i=e.allocate(`settings`,`float32`,7),a=e.allocate(`skyline`,`float32`,Z.width),o=e.allocate(`confidence`,`float32`,Z.width),s=e.allocate(`sky-mask`,`uint32`,$);return e.graph.add(new Me({device:e.device,grid:Z,image:{id:`photo`,format:`uint32`,storage:{kind:`buffer`,values:r.view}},parameters:i.view,output:{skylineRow:a.view,confidence:o.view,skyMask:s.view}})),{outputs:{skyline:a,confidence:o,skyMask:s,colors:e.upload(`colors`,`float32x4`,n)},update:({jumpCost:e,minimumConfidence:t})=>i.write(P(Z,{jumpCost:e,minimumConfidence:t}))}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.skyline.buffer.readAsync(),i=new Float32Array(r.buffer,r.byteOffset,Z.width),a=[];for(let t=1;t<Z.width;t++){let n=i[t-1],r=i[t];Number.isFinite(n)&&Number.isFinite(r)&&a.push((t-.5)/Z.width*e.world.width,1-n/Z.height,(t+.5)/Z.width*e.world.width,1-r/Z.height)}return a.length?n(`skyline-segments`,`float32x4`,Float32Array.from(a)):void 0},interaction:{kind:`swipe`,hint:`compare sky mask`,rest:[.5,.5],resolve(e,{outputs:t,peek:n,world:r}){let{column:i}=A(Q,r,e),a=n(t.skyline)?.[i],o=n(t.confidence)?.[i];return j(e,a!==void 0&&Number.isFinite(a)&&o!==void 0?`Row ${a.toFixed(1)} px · ${Math.round(o*100)}%`:`Photo / detected sky`)}},draw:({outputs:e,interaction:t,world:n,extra:r,theme:i})=>[{layer:`image`,context:!0,colors:e.colors,...Q,smoothing:!0},{layer:`raster`,values:e.skyMask,...Q,categories:[[i.background[0],i.background[1],i.background[2]],i.categories[0]],alpha:.46,clip:{side:`right`,x:k(t,n)}},...r?[{layer:`lines`,segments:r}]:[]]});export{Fe as default};