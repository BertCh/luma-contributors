import{i as e,n as t,t as n}from"./gpu-adam-step-DXERoAHf.js";import{i as r,n as i,r as a}from"./splat-training-parameters-D_ksldL_.js";import{b as o}from"./spatial-context-DmS4L1rK.js";import{d as s,n as c,r as l}from"./construction-snapshot-DoJVhTks.js";import{a as u,i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as f,N as p,O as m,P as h,_ as g,j as _,v}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as y}from"./splat-frame-port-TZgT9z1c.js";import{t as b}from"./gpu-reduction-3lRYdrui.js";import{t as x}from"./gpu-sort-DJW-ayr2.js";import{r as S}from"./analysis-validation-error-CvcPbFHS.js";import{t as C}from"./gpu-fitting-gradient-sums-oUjbBfEA.js";import{a as w,p as T,r as E}from"./wgsl-common-BKrfDSni.js";import{d as D,s as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as k}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as A}from"./define-run-CmSjKmXo.js";import{a as j}from"./pointer-overlay-BrluZLp7.js";import{r as M}from"./graph-k_NDdRny.js";import{hr as N}from"./entry-preview-BpX85BBF.js";var P=`
const WEIGHT_LENGTH: u32 = 9u;
const PROJECTED_LENGTH: u32 = 10u;
const PARTIAL_LENGTH: u32 = 12u;
const TILE_SIZE: u32 = 8u;
const SUPPORT_SIGMA: f32 = 4.0;
const MISSING_SLOT: u32 = 0xffffffffu;
`,ee=`
${P}
${w}
${T}

fn inMagnitude(value: f32, limit: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= limit;
}
`,te=`
  let firstWord = weightsOffset + index * WEIGHT_LENGTH;
  let color = vec3f(weights[firstWord], weights[firstWord + 1u], weights[firstWord + 2u]);
  let logit = weights[firstWord + 3u];
  let mean = vec2f(weights[firstWord + 4u], weights[firstWord + 5u]);
  let logDiagonalX = weights[firstWord + 6u];
  let skew = weights[firstWord + 7u];
  let logDiagonalY = weights[firstWord + 8u];
  let depth = depths[depthsOffset + index];
  let valid = isFiniteValue(depth) &&
    inMagnitude(color.x, 16.0) &&
    inMagnitude(color.y, 16.0) &&
    inMagnitude(color.z, 16.0) &&
    inMagnitude(logit, 32.0) &&
    inMagnitude(mean.x, ${i}.0) &&
    inMagnitude(mean.y, ${i}.0) &&
    inMagnitude(logDiagonalX, 3.0) &&
    inMagnitude(skew, 16.0) &&
    inMagnitude(logDiagonalY, 3.0);
  indices[indicesOffset + index] = index;
  invalidSplats[invalidSplatsOffset + index] = select(1u, 0u, valid);
  if (!valid) {
    depthKeys[depthKeysOffset + index] = 0xffffffffu;
    return;
  }
  // Signed zeros are equal depths and must retain source order.
  let depthIsZero = (bitcast<u32>(depth) & 0x7fffffffu) == 0u;
  depthKeys[depthKeysOffset + index] = select(getOrderedKey(depth), 0x80000000u, depthIsZero);
  let opacityTail = exp(-abs(logit));
  let opacityDivisor = 1.0 + opacityTail;
  let smallProbability = opacityTail / opacityDivisor;
  // Subtract the positive branch's complement so it can survive rounding of the divisor to one.
  let opacity = select(smallProbability, 1.0 - smallProbability, logit >= 0.0);
  let row = projectedOffset + index * PROJECTED_LENGTH;
  projected[row] = color.x;
  projected[row + 1u] = color.y;
  projected[row + 2u] = color.z;
  projected[row + 3u] = opacity;
  projected[row + 4u] = mean.x;
  projected[row + 5u] = mean.y;
  projected[row + 6u] = exp(logDiagonalX);
  projected[row + 7u] = skew;
  projected[row + 8u] = exp(logDiagonalY);
  // Equivalent to opacity * (1 - opacity), including when computed opacity rounds to one.
  projected[row + 9u] = opacityTail / (opacityDivisor * opacityDivisor);
  let stagedWord = adamWeightsOffset + index * WEIGHT_LENGTH;
  for (var component = 0u; component < WEIGHT_LENGTH; component++) {
    adamWeights[stagedWord + component] = weights[firstWord + component];
  }
`,F=`
struct TrainingSplat {
  color: vec3f,
  opacity: f32,
  mean: vec2f,
  cholesky: vec3f,
  opacitySlope: f32,
}

fn readTrainingSplat(row: u32) -> TrainingSplat {
  let word = projectedOffset + row * PROJECTED_LENGTH;
  return TrainingSplat(
    vec3f(projected[word], projected[word + 1u], projected[word + 2u]),
    projected[word + 3u],
    vec2f(projected[word + 4u], projected[word + 5u]),
    vec3f(projected[word + 6u], projected[word + 7u], projected[word + 8u]),
    projected[word + 9u]);
}
`,I=`
override IMAGE_WIDTH: u32;
override IMAGE_HEIGHT: u32;
override TILE_COLUMNS: u32;
override TILE_CAPACITY: u32;

fn tileOrigin(tile: u32) -> vec2u {
  return vec2u(tile % TILE_COLUMNS, tile / TILE_COLUMNS) * TILE_SIZE;
}
`,ne=`
${P}
${I}
${F}
override SPLAT_COUNT: u32;
`,re=`
  let origin = tileOrigin(index);
  let firstCentre = vec2f(origin) + vec2f(0.5);
  let lastCentre = vec2f(min(origin + vec2u(TILE_SIZE), vec2u(IMAGE_WIDTH, IMAGE_HEIGHT))) - vec2f(0.5);
  var stored = 0u;
  var overflow = 0u;
  for (var rank = 0u; rank < SPLAT_COUNT; rank++) {
    let lookup = rankSlotsOffset + index * SPLAT_COUNT + rank;
    rankSlots[lookup] = MISSING_SLOT;
    let row = sortedRows[sortedRowsOffset + rank];
    if (invalidSplats[invalidSplatsOffset + row] != 0u) { continue; }
    let splat = readTrainingSplat(row);
    // Axis extrema of L times the support disk are sigma times the Euclidean row norms.
    // A one-pixel pad makes the broad phase conservative under float32 rounding.
    let radius = SUPPORT_SIGMA * vec2f(splat.cholesky.x, length(splat.cholesky.yz)) + vec2f(1.0);
    if (any(splat.mean + radius < firstCentre) || any(splat.mean - radius > lastCentre)) {
      continue;
    }
    if (stored == TILE_CAPACITY) {
      overflow = 1u;
      continue;
    }
    tileRows[tileRowsOffset + index * TILE_CAPACITY + stored] = row;
    rankSlots[lookup] = stored;
    stored++;
  }
  tileCounts[tileCountsOffset + index] = stored;
  tileOverflow[tileOverflowOffset + index] = overflow;
`,L=`
fn getStandardizedOffset(splat: TrainingSplat, centre: vec2f) -> vec2f {
  let displacement = centre - splat.mean;
  let standardizedX = displacement.x / splat.cholesky.x;
  return vec2f(standardizedX, (displacement.y - splat.cholesky.y * standardizedX) / splat.cholesky.z);
}

fn getGaussianFalloff(standardized: vec2f) -> f32 {
  let distanceSquared = dot(standardized, standardized);
  if (distanceSquared > SUPPORT_SIGMA * SUPPORT_SIGMA) { return 0.0; }
  return exp(-0.5 * distanceSquared);
}

fn getTapeWord(pixel: u32, slot: u32) -> u32 {
  return pixelTapeOffset + (pixel * TILE_CAPACITY + slot) * 2u;
}
`,R=`
${P}
${F}
${L}
override IMAGE_WIDTH: u32;
override TILE_COLUMNS: u32;
override TILE_CAPACITY: u32;

fn getPixelCoordinate(pixel: u32) -> vec2u {
  return vec2u(pixel % IMAGE_WIDTH, pixel / IMAGE_WIDTH);
}

fn getTileIndex(coordinate: vec2u) -> u32 {
  let tile = coordinate / vec2u(TILE_SIZE);
  return tile.y * TILE_COLUMNS + tile.x;
}
`,ie=`
${R}

fn readSupervision(pixel: u32) -> vec3f {
  let word = targetColorsOffset + pixel * 3u;
  return vec3f(targetColors[word], targetColors[word + 1u], targetColors[word + 2u]);
}

${T}
${k}
override PIXEL_COUNT: u32;

fn getColorAdditionError(first: vec3f, second: vec3f, sum: vec3f) -> vec3f {
  return vec3f(getAdditionRoundingError(first.x, second.x, sum.x),
    getAdditionRoundingError(first.y, second.y, sum.y),
    getAdditionRoundingError(first.z, second.z, sum.z));
}

fn encodeLossSlope(residual: vec3f) -> u32 {
  let channels = vec3u(sign(residual) + vec3f(1.0));
  return channels.x | (channels.y << 2u) | (channels.z << 4u);
}

fn isSupervisionValid(color: vec3f) -> bool {
  return isFiniteValue(color.x) && isFiniteValue(color.y) && isFiniteValue(color.z) &&
    all(color >= vec3f(0.0)) && all(color <= vec3f(1.0));
}
`,ae=`
  let coordinate = getPixelCoordinate(index);
  let centre = vec2f(coordinate) + vec2f(0.5);
  let tile = getTileIndex(coordinate);
  let listed = tileCounts[tileCountsOffset + tile];
  var transmittance = 1.0;
  var color = vec3f(0.0);
  var correction = vec3f(0.0);
  for (var slot = 0u; slot < listed; slot++) {
    let row = tileRows[tileRowsOffset + tile * TILE_CAPACITY + slot];
    let splat = readTrainingSplat(row);
    let alpha = splat.opacity * getGaussianFalloff(getStandardizedOffset(splat, centre));
    pixelTape[getTapeWord(index, slot)] = transmittance;
    let contribution = (transmittance * alpha) * splat.color;
    let nextColor = color + contribution;
    correction += getColorAdditionError(color, contribution, nextColor);
    color = nextColor;
    transmittance *= 1.0 - alpha;
  }

  let word = renderedColorsOffset + index * 3u;
  let roundedColor = color + correction;
  renderedColors[word] = roundedColor.x;
  renderedColors[word + 1u] = roundedColor.y;
  renderedColors[word + 2u] = roundedColor.z;
  let supervision = readSupervision(index);
  let valid = isSupervisionValid(supervision);
  pixelAdjoints[pixelAdjointsOffset + index] = select(1u, 0u, valid);
  var residual = vec3f(0.0);
  if (valid) {
    // Score before rounding the published RGB so a residual below one RGB ulp still has a sign.
    let leading = color - supervision;
    residual = leading + (correction + getColorAdditionError(color, -supervision, leading));
  }
  pixelAdjoints[pixelAdjointsOffset + PIXEL_COUNT + index] = encodeLossSlope(residual);
  let absoluteResidual = abs(residual);
  pixelLoss[pixelLossOffset + index] = absoluteResidual.x + absoluteResidual.y + absoluteResidual.z;
`,z=`
override PIXEL_COUNT: u32;
fn getLossSlope(pixel: u32) -> vec3f {
  let encoded = pixelAdjoints[pixelAdjointsOffset + PIXEL_COUNT + pixel];
  let channels = vec3u(encoded, encoded >> 2u, encoded >> 4u) & vec3u(3u);
  return vec3f(channels) - vec3f(1.0);
}
`,oe=`
${R}
${z}
`,se=`
  let coordinate = getPixelCoordinate(index);
  let centre = vec2f(coordinate) + vec2f(0.5);
  let tile = getTileIndex(coordinate);
  var remaining = tileCounts[tileCountsOffset + tile];
  let lossSlope = getLossSlope(index);
  var suffixColor = vec3f(0.0);
  while (remaining > 0u) {
    remaining--;
    let row = tileRows[tileRowsOffset + tile * TILE_CAPACITY + remaining];
    let splat = readTrainingSplat(row);
    let alpha = splat.opacity * getGaussianFalloff(getStandardizedOffset(splat, centre));
    let word = getTapeWord(index, remaining);
    // color = prefix + T * (alpha * color_i + (1 - alpha) * suffixColor).
    // Differentiating this form requires neither division by (1 - alpha) nor subtraction of
    // the already-composited prefix, including when a nearer splat is fully opaque.
    pixelTape[word + 1u] = pixelTape[word] * dot(lossSlope, splat.color - suffixColor);
    suffixColor = alpha * splat.color + (1.0 - alpha) * suffixColor;
  }
`,ce=`
${P}
${I}
${F}
${L}
${z}
override SPLAT_COUNT: u32;
`,le=`
  let tile = index / SPLAT_COUNT;
  let rank = index % SPLAT_COUNT;
  let slot = rankSlots[rankSlotsOffset + index];
  var colorGradient = vec3f(0.0);
  var opacityGradient = 0.0;
  var meanGradient = vec2f(0.0);
  var covarianceGradient = vec3f(0.0);
  var choleskyGradient = vec3f(0.0);
  if (slot != MISSING_SLOT) {
    let origin = tileOrigin(tile);
    let row = sortedRows[sortedRowsOffset + rank];
    let splat = readTrainingSplat(row);
    for (var localPixel = 0u; localPixel < TILE_SIZE * TILE_SIZE; localPixel++) {
      let coordinate = origin + vec2u(localPixel % TILE_SIZE, localPixel / TILE_SIZE);
      if (coordinate.x >= IMAGE_WIDTH || coordinate.y >= IMAGE_HEIGHT) { continue; }
      let pixel = coordinate.y * IMAGE_WIDTH + coordinate.x;
      let standardized = getStandardizedOffset(splat, vec2f(coordinate) + vec2f(0.5));
      let falloff = getGaussianFalloff(standardized);
      if (falloff == 0.0) { continue; }
      let tapeWord = getTapeWord(pixel, slot);
      let alpha = splat.opacity * falloff;
      let alphaCotangent = pixelTape[tapeWord + 1u];
      let exponentCotangent = alphaCotangent * alpha;
      colorGradient += (pixelTape[tapeWord] * alpha) * getLossSlope(pixel);
      opacityGradient += alphaCotangent * falloff;

      // w = L^-1 (pixel - mean); precisionOffset = L^-T w. The symmetric covariance
      // gradient is (1/2) * exponentCotangent * precisionOffset * precisionOffset^T.
      // The single XY parameter contributes from both equal off-diagonal entries.
      let precisionY = standardized.y / splat.cholesky.z;
      let precisionX = (standardized.x - splat.cholesky.y * precisionY) / splat.cholesky.x;
      meanGradient += exponentCotangent * vec2f(precisionX, precisionY);
      covarianceGradient += exponentCotangent *
        vec3f(0.5 * precisionX * precisionX, precisionX * precisionY, 0.5 * precisionY * precisionY);
      // Differentiate L directly to avoid cancellation from a covariance-to-L pullback.
      // Its lower-triangular gradient entries are exponentCotangent * precisionOffset * w^T.
      choleskyGradient += exponentCotangent * vec3f(
        precisionX * standardized.x * splat.cholesky.x,
        precisionY * standardized.x,
        precisionY * standardized.y * splat.cholesky.z);
    }
  }
  let word = tilePartialsOffset + index * PARTIAL_LENGTH;
  tilePartials[word] = colorGradient.x;
  tilePartials[word + 1u] = colorGradient.y;
  tilePartials[word + 2u] = colorGradient.z;
  tilePartials[word + 3u] = opacityGradient;
  tilePartials[word + 4u] = meanGradient.x;
  tilePartials[word + 5u] = meanGradient.y;
  tilePartials[word + 6u] = covarianceGradient.x;
  tilePartials[word + 7u] = covarianceGradient.y;
  tilePartials[word + 8u] = covarianceGradient.z;
  tilePartials[word + 9u] = choleskyGradient.x;
  tilePartials[word + 10u] = choleskyGradient.y;
  tilePartials[word + 11u] = choleskyGradient.z;
`,ue=`
  let rejected = invalidSplatCount[invalidSplatCountOffset] + invalidPixelCount[invalidPixelCountOffset];
  let overflow = overflowFlag[overflowFlagOffset];
  let usable = rejected == 0u && overflow == 0u;
  complete[completeOffset] = select(0u, 1u, usable);
  invalidCount[invalidCountOffset] = rejected;
  candidateOverflow[candidateOverflowOffset] = overflow;
  loss[lossOffset] = select(getNaN(), summedLoss[summedLossOffset] / f32(3u * PIXEL_COUNT), usable);
`,de=`
${P}
${E}
override PIXEL_COUNT: u32;
`,fe=`
  let rank = index / WEIGHT_LENGTH;
  let component = index % WEIGHT_LENGTH;
  let row = sortedRows[sortedRowsOffset + rank];
  let destination = row * WEIGHT_LENGTH + component;
  if (index == 0u) { approximation[approximationOffset] = 1u; }
  if (complete[completeOffset] == 0u) {
    gradients[gradientsOffset + destination] = getNaN();
    optimizerGradients[optimizerGradientsOffset + destination] = getNaN();
    return;
  }
  let word = summedGradientsOffset + rank * PARTIAL_LENGTH;
  let normalizer = f32(3u * PIXEL_COUNT);
  let physicalDerivative = summedGradients[word + component] / normalizer;
  var optimizerDerivative = physicalDerivative;
  if (component == 3u) {
    optimizerDerivative *= projected[projectedOffset + row * PROJECTED_LENGTH + 9u];
  }
  if (component >= 6u) {
    optimizerDerivative = summedGradients[word + component + 3u] / normalizer;
  }
  gradients[gradientsOffset + destination] = physicalDerivative;
  optimizerGradients[optimizerGradientsOffset + destination] = optimizerDerivative;
`,pe=`
${P}

fn getWeightLimit(component: u32) -> f32 {
  switch component {
    case 0u, 1u, 2u: { return 16.0; }
    case 3u: { return 32.0; }
    case 4u, 5u: { return ${i}.0; }
    case 7u: { return 16.0; }
    default: { return 3.0; }
  }
}
`,me=`
  let proposed = adamWeights[adamWeightsOffset + index];
  let bits = bitcast<u32>(proposed);
  let magnitude = bits & 0x7fffffffu;
  let limit = getWeightLimit(index % WEIGHT_LENGTH);
  if (magnitude > 0x7f800000u) {
    // Retain the previous accepted coordinate if the proposal is NaN.
    return;
  }
  if (magnitude > bitcast<u32>(limit)) {
    weights[weightsOffset + index] = select(limit, -limit, (bits & 0x80000000u) != 0u);
    return;
  }
  weights[weightsOffset + index] = proposed;
`;function B(e,t){let{id:r,width:i,height:o,tileCount:c,tileColumns:l,pixelCount:u,splatCount:d,maximumTileSplats:f,maximumIterations:p,depths:m,targetColors:h,optimizerParameters:g,output:_}=t,{status:v}=_,y=c*d,w=d*12,T=d*9,k=s(e,`${r}-adam-proposal`,`float32`,T),A=s(e,`${r}-depth-keys`,`uint32`,d),j=s(e,`${r}-source-indices`,`uint32`,d),M=s(e,`${r}-sorted-depth-keys`,`uint32`,d),N=s(e,`${r}-sorted-rows`,`uint32`,d),P=s(e,`${r}-invalid-splats`,`uint32`,d),F=s(e,`${r}-projected`,`float32`,d*10),I=s(e,`${r}-tile-counts`,`uint32`,c),L=s(e,`${r}-tile-overflow`,`uint32`,c),R=s(e,`${r}-tile-rows`,`uint32`,c*f),z=s(e,`${r}-rank-slots`,`uint32`,y),B=s(e,`${r}-pixel-adjoints`,`uint32`,2*u),V=e.createDataView(B.buffer,{format:`uint32`,length:u}),H=s(e,`${r}-pixel-loss`,`float32`,u),U=s(e,`${r}-pixel-tape`,`float32`,u*f*2),W=s(e,`${r}-tile-partials`,`float32`,c*w),G=s(e,`${r}-invalid-splat-count`,`uint32`,1),K=s(e,`${r}-invalid-pixel-count`,`uint32`,1),q=s(e,`${r}-overflow-flag`,`uint32`,1),J=s(e,`${r}-summed-loss`,`float32`,1),Y=s(e,`${r}-summed-gradients`,`float32`,w),he={IMAGE_WIDTH:i,TILE_COLUMNS:l,TILE_CAPACITY:f},ge={...he,PIXEL_COUNT:u},X={...he,IMAGE_HEIGHT:o,SPLAT_COUNT:d},Z=(t,n)=>O(e,{...n,id:`${r}-${t}`,operation:a,variant:t}),Q=D,_e=[Q(`projected`,F),Q(`tileCounts`,I),Q(`tileRows`,R),Q(`pixelTape`,U,`read_write`)],[ve,$]=new n({id:`${r}-adam`,gradients:_.optimizerGradients,loss:_.loss,parameters:g,maximumIterations:p,output:{..._.optimizer,weights:k}}).getCommandNodes(e);S(r,$?.type===`compute`&&$.condition?.source===`gpu`,`GPUAdamStep update must supply its indirect dispatch`);let ye=$.condition;return[Z(`prepare`,{invocationCount:d,bindings:[Q(`weights`,_.optimizer.weights),Q(`depths`,m),Q(`projected`,F,`read_write`),Q(`depthKeys`,A,`read_write`),Q(`indices`,j,`read_write`),Q(`invalidSplats`,P,`read_write`),Q(`adamWeights`,k,`read_write`)],declarations:ee,body:te}),...new x({id:`${r}-depth-sort`,keys:A,values:j,outputKeys:M,outputValues:N,algorithm:`bitonic`}).getCommandNodes(e),Z(`bin`,{invocationCount:c,bindings:[Q(`projected`,F),Q(`sortedRows`,N),Q(`invalidSplats`,P),Q(`tileCounts`,I,`read_write`),Q(`tileRows`,R,`read_write`),Q(`rankSlots`,z,`read_write`),Q(`tileOverflow`,L,`read_write`)],constants:X,declarations:ne,body:re}),Z(`forward`,{invocationCount:u,bindings:[..._e,Q(`targetColors`,h),Q(`renderedColors`,_.renderedColors,`read_write`),Q(`pixelAdjoints`,B,`read_write`),Q(`pixelLoss`,H,`read_write`)],constants:ge,declarations:ie,body:ae}),Z(`reverse`,{invocationCount:u,bindings:[..._e,Q(`pixelAdjoints`,B)],constants:ge,declarations:oe,body:se}),Z(`tile-gradients`,{invocationCount:y,bindings:[Q(`projected`,F),Q(`sortedRows`,N),Q(`rankSlots`,z),Q(`pixelTape`,U),Q(`pixelAdjoints`,B),Q(`tilePartials`,W,`read_write`)],constants:{...X,PIXEL_COUNT:u},declarations:ce,body:le}),...new b({id:`${r}-reduce-invalid-splats`,input:P,output:G,operation:`sum`}).getCommandNodes(e),...new b({id:`${r}-reduce-invalid-pixels`,input:V,output:K,operation:`sum`}).getCommandNodes(e),...new b({id:`${r}-reduce-overflow`,input:L,output:q,operation:`max`}).getCommandNodes(e),...new C({id:`${r}-reduce-loss`,rowCount:u,parameterCount:1,gradients:H,output:{sums:J}}).getCommandNodes(e),...new C({id:`${r}-reduce-gradients`,rowCount:c,parameterCount:w,gradients:W,output:{sums:Y}}).getCommandNodes(e),Z(`publish-status`,{invocationCount:1,bindings:[Q(`invalidSplatCount`,G),Q(`invalidPixelCount`,K),Q(`overflowFlag`,q),Q(`summedLoss`,J),Q(`complete`,v.complete,`read_write`),Q(`invalidCount`,v.invalidCount,`read_write`),Q(`candidateOverflow`,v.candidateOverflow,`read_write`),Q(`loss`,_.loss,`read_write`)],constants:{PIXEL_COUNT:u},declarations:`${E}\noverride PIXEL_COUNT: u32;`,body:ue}),Z(`publish-gradients`,{invocationCount:T,bindings:[Q(`sortedRows`,N),Q(`projected`,F),Q(`summedGradients`,Y),Q(`complete`,v.complete),Q(`approximation`,v.approximation,`read_write`),Q(`gradients`,_.gradients,`read_write`),Q(`optimizerGradients`,_.optimizerGradients,`read_write`)],constants:{PIXEL_COUNT:u},declarations:de,body:fe}),ve,$,Z(`project-weights`,{invocationCount:T,condition:{...ye,id:`${r}-project-weights-gate`},extraResources:[{buffer:ye.buffer,usage:`indirect`}],bindings:[Q(`adamWeights`,k),Q(`weights`,_.optimizer.weights,`read_write`)],declarations:pe,body:me})]}var V=[`complete`,`invalidCount`,`candidateOverflow`,`approximation`],H=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`],U=31,W=8,G=class{id;output;spatialContext;estimatedCommandNodeCount=U;plan;bindings;constructor(e){let n=c(e,[`id`,`search`,`width`,`height`,`depths`,`targetColors`,`spatialContext`,`maximumTileSplats`,`maximumIterations`,`optimizerParameters`,`output`]),r=n.id??`gpu-splat-training-step`;this.id=r,S(r,n.search===`exhaustive`,`search must be 'exhaustive'`);let{width:i,height:a,depths:s,targetColors:u,optimizerParameters:f,maximumIterations:m}=n;for(let[e,t]of[[`width`,i],[`height`,a]])g(r,e,t,1,256);this.spatialContext=o(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`]}),S(r,this.spatialContext.frame===void 0,`spatialContext.frame must be omitted for image pixels`),_(s,[`float32`],`${r} depths`,r);let b=s.length;g(r,`depths.length`,b,1,256);let x=n.maximumTileSplats??Math.min(b,64);g(r,`maximumTileSplats`,x,1,64),g(r,`maximumIterations`,m,1,t),v(r,this.estimatedCommandNodeCount),S(r,n.output!=null,`output must be given`);let C=c(n.output,[`renderedColors`,`loss`,`gradients`,`optimizerGradients`,`status`,`optimizer`]);S(r,C.status!=null&&typeof C.status==`object`,`output.status must be an object`);let w=l(r,C.status,V);S(r,C.optimizer!=null,`output.optimizer must be given`);let T=c(C.optimizer,[`weights`,`firstMoment`,`secondMoment`,`lossHistory`,`status`]);S(r,T.status!=null&&typeof T.status==`object`,`output.optimizer.status must be an object`);let E=l(r,T.status,H,`output.optimizer.status`),D=Object.freeze({...T,status:E}),O=Object.freeze({...C,status:w,optimizer:D}),k=i*a,A=b*9,j=[[`output.renderedColors`,O.renderedColors,`float32x3`,k],[`output.loss`,O.loss,`float32`,1],[`output.gradients`,O.gradients,`float32`,A],[`output.optimizerGradients`,O.optimizerGradients,`float32`,A],[`output.optimizer.weights`,D.weights,`float32`,A],[`output.optimizer.firstMoment`,D.firstMoment,`float32`,A],[`output.optimizer.secondMoment`,D.secondMoment,`float32`,A],[`output.optimizer.lossHistory`,D.lossHistory,`float32`,m+1],...V.map(e=>[`output.status.${e}`,w[e],`uint32`,1]),...H.map(e=>[`output.optimizer.status.${e}`,E[e],`uint32`,1])];for(let[e,t,n,i]of[[`targetColors`,u,`float32x3`,k],[`optimizerParameters`,f,`float32`,6],...j])_(t,[n],`${r} ${e}`,r),p(r,e,t,i);let M={depths:s,targetColors:u,optimizerParameters:f},N=Object.fromEntries(j.map(([e,t])=>[e,t]));d(r,N,{separateDispatches:!0});for(let[e,t]of Object.entries(M))d(r,{...N,[e]:t},{separateDispatches:!0});let P=(e,t={})=>{d(r,e),h(r,e,t)};P({"output.renderedColors":O.renderedColors},{targetColors:u}),P({"output.status.complete":w.complete,"output.status.invalidCount":w.invalidCount,"output.status.candidateOverflow":w.candidateOverflow,"output.loss":O.loss}),P({"output.gradients":O.gradients,"output.optimizerGradients":O.optimizerGradients,"output.status.approximation":w.approximation},{"output.status.complete":w.complete}),P({"output.optimizer.lossHistory":D.lossHistory,...Object.fromEntries(H.map(e=>[`output.optimizer.status.${e}`,E[e]]))},{"output.loss":O.loss,optimizerParameters:f}),P({"output.optimizer.firstMoment":D.firstMoment,"output.optimizer.secondMoment":D.secondMoment},{"output.optimizerGradients":O.optimizerGradients,optimizerParameters:f,"output.optimizer.status.iterationCount":E.iterationCount}),this.output=O,this.bindings={...M,...N},this.plan={id:r,width:i,height:a,pixelCount:k,splatCount:b,maximumTileSplats:x,maximumIterations:m,depths:s,targetColors:u,optimizerParameters:f,output:O,...y(i,a,8)}}getCommandNodes(e){let{id:t,plan:n}=this;u(e,t,this.bindings),m(t,`storage bindings per training kernel`,W,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);for(let[r,i]of[[`pixelTape`,n.pixelCount*n.maximumTileSplats*2],[`tileGradientPartials`,n.tileCount*n.splatCount*12]]){let n=i*Float32Array.BYTES_PER_ELEMENT;f(e.device,t,r,n,`reduce the image, splat count or tile candidate capacity`),g(t,`${r} byteLength`,n,0,e.device.limits.maxBufferSize)}return B(e,n)}};function K({aspect:e}){let t=Math.min(112,Math.max(40,Math.round(40*e))),n=[{color:[.32,.26,.63],opacity:.58,mean:[.64*t,23],covariance:[94,-26,52]},{color:[.62,.3,.16],opacity:.68,mean:[.48*t,16],covariance:[38,9,30]},{color:[.26,.55,.35],opacity:.52,mean:[.34*t,24],covariance:[66,21,47]}],i=Float32Array.of(2,-1,.5),a=Float32Array.from(n.flatMap(e=>Array.from(r(e)))),o=[[.15,.43,1],[1,.47,.12],[.09,.86,.67]],s=[0,2,1],c=new Float32Array(t*40*3);for(let e=0;e<40;e++)for(let r=0;r<t;r++){let i=3*(e*t+r);for(let t of s){let{mean:a,covariance:s,opacity:l}=n[t],[u,d,f]=s,p=r+.5-a[0],m=e+.5-a[1],h=(f*p**2-2*d*p*m+u*m**2)/(u*f-d**2),g=h<=16?l*Math.exp(-h/2):0;for(let e=0;e<3;e++){let n=i+e;c[n]+=g*(o[t][e]-c[n])}}}return{width:t,height:40,depths:i,initialWeights:a,targetColors:c}}var q=A({parameters:N,caption:`One Adam update from deterministic illustrative weights. The readout compares mean RGB L1.`,createInputs:K,build(t,n){let{width:r,height:i,initialWeights:a}=n,o=a.length,s=t.upload(`supervision`,`float32x3`,n.targetColors),c=t.upload(`depths`,`float32`,n.depths),l=t.upload(`adam-settings`,`float32`,e()),u=t.upload(`weights`,`float32`,a),d=t.allocate(`first-moment`,`float32`,o),f=t.allocate(`second-moment`,`float32`,o),p=t.allocate(`loss-history`,`float32`,2),m=M(t,`adam`,[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`]),h=M(t,`raster`,[`complete`,`invalidCount`,`candidateOverflow`,`approximation`]),g=t.allocate(`render`,`float32x3`,r*i),_={search:`exhaustive`,width:r,height:i,depths:c.view,targetColors:s.view,maximumIterations:1,optimizerParameters:l.view,output:{renderedColors:g.view,loss:t.allocate(`loss`,`float32`,1).view,gradients:t.allocate(`physical-gradients`,`float32`,o).view,optimizerGradients:t.allocate(`optimizer-gradients`,`float32`,o).view,status:h.views,optimizer:{weights:u.view,firstMoment:d.view,secondMoment:f.view,lossHistory:p.view,status:m.views}}};t.graph.add(new G({..._,id:`fit`})),t.graph.add(new G({..._,id:`score`}));let v=new Float32Array(o),y=Uint32Array.of(0);return{outputs:{renderedColors:g,targetColors:s,lossHistory:p},update({learningRate:t,epsilon:n}){l.write(e({learningRate:t,epsilon:n})),u.write(a),d.write(v),f.write(v);for(let e of Object.values(m.buffers))e.write(y)}}},interaction:j(N,{kind:`pad`,hint:`tune Adam`,x:`learningRate`,y:{parameter:`epsilon`,scale:`logarithmic`},decorate(e,t,{outputs:n,peek:r}){let i=r(n.lossHistory);return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:i?`L1 ${i[0].toFixed(4)} → ${i[1].toFixed(4)}`:`Mean RGB L1 …`}}}),draw:({inputs:{width:e,height:t},outputs:n})=>[{layer:`image`,colors:n.targetColors,columns:e,rows:t,smoothing:!0,context:!0},{layer:`image`,colors:n.renderedColors,columns:e,rows:t,smoothing:!0}]});export{q as default};