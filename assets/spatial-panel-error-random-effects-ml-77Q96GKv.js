import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,M as r,N as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as u,n as d}from"./construction-snapshot-DoJVhTks.js";import{a as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as p,d as m}from"./spatial-weights-PUAK1p6Y.js";import{t as h}from"./regression-output-dispatches-BS2cuspK.js";import{a as g,i as _,n as v}from"./regression-weights-completeness-IaNDD53t.js";import{t as y}from"./regression-weights-snapshot-BvDmLWMU.js";import{d as b,o as x,s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{n as T}from"./dense-solve-wgsl-TACaV1qx.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{c as O,n as k,o as A}from"./text-fVlFSh6m.js";import{Mi as j}from"./entry-preview-BpX85BBF.js";var M=`spatial-panel-error-random-effects-maximum-likelihood`,N=0x16345785d8a0000,P=[`code`,`converged`,`iterationCount`,`iterationLimitReached`,`approximation`];function F(t,n,r,i,o){a(t,`weights entityCount`,n,2,16),a(t,`periodCount`,r,2,16),a(t,`predictorCount`,i,1,7),a(t,`maximumIterations`,o,1,8),e(t,n*r>i+1,`response rowCount must exceed predictorCount + 1`)}function I(t={}){let{maximumScaledLambda:n=.9,maximumVarianceRatio:r=32,tolerance:i=.001}=t,a=M;return l(a,`maximumScaledLambda`,n),l(a,`maximumVarianceRatio`,r),l(a,`tolerance`,i),e(a,n>=0&&n<=.95,`maximumScaledLambda must be in [0, 0.95]`),e(a,r>=0&&r<=64,`maximumVarianceRatio must be in [0, 64]`),e(a,Math.fround(i)>=Math.fround(1e-6)&&Math.fround(i)<=1,`tolerance must round to a float32 in [1e-6, 1]`),Float32Array.of(n,r,i)}var L=Object.freeze({lambda:0,varianceRatio:1,innovationVariance:2,randomEffectVariance:3,logLikelihood:4,boundary:5}),R=Object.freeze({OK:0,INVALID_INPUT:1,NUMERICAL_FAILURE:2,INCOMPLETE_WEIGHTS:3});function z(e,t,n){let r=e*t,i=n+1;return`
const ENTITY_COUNT = ${e}u;
const PERIOD_COUNT = ${t}u;
const ROW_COUNT = ${r}u;
const COEFFICIENT_COUNT = ${n}u;
const COLUMN_COUNT = ${i}u;
const RESPONSE_COLUMN = COEFFICIENT_COUNT;
const LOG_TWO_PI = 1.8378770664093453f;

${C}
${w}
${T(e)}
${e===n?``:T(n)}

struct Profile {
  usable: bool,
  likelihood: f32,
  innovationVariance: f32,
  coefficients: array<f32, ${n}>,
  bread: array<f32, ${n**2}>,
  whitenedMean: array<f32, ${e*i}>,
  breadValid: bool,
};

fn spatialEntry(row: u32, column: u32, scaledLambda: f32) -> f32 {
  return select(0.0, 1.0, row == column) -
    scaledLambda * denseWeights[denseWeightsOffset + row * ENTITY_COUNT + column];
}

fn columnOrigin(column: u32) -> f32 {
  return components[componentsOffset + 2u * (ROW_COUNT + ENTITY_COUNT) * COLUMN_COUNT + column];
}

fn filteredValue(row: u32, column: u32, scaledLambda: f32) -> f32 {
  let entry = componentsOffset + 2u * (row * COLUMN_COUNT + column);
  return components[entry] - scaledLambda * components[entry + 1u];
}

// The time mean and deviations are orthogonal. For a deviation, multiplying by A = I-lambda W
// whitens the spatial error. In the mean block, the same filter leaves relative covariance
// M = I + T * ratio * A A'. The unfiltered panel covariance has
// log determinant log|M| - T * log|A A'|, after excluding the innovation variance.
fn fitProfile(scaledLambda: f32, logRatio: f32, needBread: bool) -> Profile {
  var result: Profile;
  let meanScale = exp(logRatio) - 1.0;
  var spatialProduct: array<f32, ${e**2}>;
  var meanCovariance: array<f32, ${e**2}>;
  for (var row = 0u; row < ENTITY_COUNT; row++) {
    for (var column = 0u; column <= row; column++) {
      var product = 0.0;
      for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
        product += spatialEntry(row, entity, scaledLambda) * spatialEntry(column, entity, scaledLambda);
      }
      spatialProduct[row * ENTITY_COUNT + column] = product;
      meanCovariance[row * ENTITY_COUNT + column] =
        select(0.0, 1.0, row == column) + meanScale * product;
    }
  }
  var spatialFactor = factorDenseCholesky_${e}(&spatialProduct, ENTITY_COUNT, true, 0.0);
  var meanFactor = factorDenseCholesky_${e}(&meanCovariance, ENTITY_COUNT, true, 0.0);
  if (spatialFactor.status != 0u || meanFactor.status != 0u) { return result; }
  let logDeterminant =
    getDenseCholeskyLogDeterminant_${e}(&meanCovariance, &meanFactor) -
    f32(PERIOD_COUNT) * getDenseCholeskyLogDeterminant_${e}(&spatialProduct, &spatialFactor);

  var filteredMean: array<f32, ${e*i}>;
  var inverseMean: array<f32, ${e*i}>;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    var meanColumn: array<f32, ${e}>;
    for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
      let value = filteredValue(ROW_COUNT + entity, column, scaledLambda);
      meanColumn[entity] = value;
      filteredMean[entity * COLUMN_COUNT + column] = value;
    }
    if (!solveDenseCholesky_${e}(&meanCovariance, &meanFactor, &meanColumn)) {
      return result;
    }
    for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
      inverseMean[entity * COLUMN_COUNT + column] = meanColumn[entity];
    }
  }

  var gram: array<f32, ${i**2}>;
  for (var row = 0u; row < ROW_COUNT; row++) {
    var rowValues: array<f32, ${i}>;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      rowValues[column] = filteredValue(row, column, scaledLambda);
      if (!isFiniteValue(rowValues[column])) { return result; }
    }
    for (var first = 0u; first < COLUMN_COUNT; first++) {
      for (var second = 0u; second <= first; second++) {
        gram[first * COLUMN_COUNT + second] += rowValues[first] * rowValues[second];
      }
    }
  }
  for (var first = 0u; first < COLUMN_COUNT; first++) {
    for (var second = 0u; second <= first; second++) {
      var between = 0.0;
      for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
        between += filteredMean[entity * COLUMN_COUNT + first] * inverseMean[entity * COLUMN_COUNT + second];
      }
      gram[first * COLUMN_COUNT + second] += f32(PERIOD_COUNT) * between;
    }
  }

  var normal: array<f32, ${n**2}>;
  var coefficients: array<f32, ${n}>;
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    coefficients[first] = gram[RESPONSE_COLUMN * COLUMN_COUNT + first];
    for (var second = 0u; second <= first; second++) {
      normal[first * COEFFICIENT_COUNT + second] = gram[first * COLUMN_COUNT + second];
    }
  }
  // Reject numerically rank-deficient coefficient designs, using an equilibrated pivot ratio.
  var normalFactor = factorDenseCholesky_${n}(&normal, COEFFICIENT_COUNT, true, 1e-6);
  if (normalFactor.status != 0u ||
      !solveDenseCholesky_${n}(&normal, &normalFactor, &coefficients)) {
    return result;
  }

  // Recompute the residual directly. A difference of normal-equation moments loses small RSS.
  var residualSum = 0.0;
  for (var row = 0u; row < ROW_COUNT; row++) {
    var residual = filteredValue(row, RESPONSE_COLUMN, scaledLambda);
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      residual -= filteredValue(row, column, scaledLambda) * coefficients[column];
    }
    residualSum += residual * residual;
  }
  var meanResidual: array<f32, ${e}>;
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    var residual = filteredMean[entity * COLUMN_COUNT + RESPONSE_COLUMN];
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      residual -= filteredMean[entity * COLUMN_COUNT + column] * coefficients[column];
    }
    meanResidual[entity] = residual;
  }
  var meanPrecisionResidual = meanResidual;
  if (!solveDenseCholesky_${e}(&meanCovariance, &meanFactor, &meanPrecisionResidual)) {
    return result;
  }
  var betweenResidualSum = 0.0;
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    betweenResidualSum += meanResidual[entity] * meanPrecisionResidual[entity];
  }
  residualSum += f32(PERIOD_COUNT) * betweenResidualSum;
  let responseNorm = gram[RESPONSE_COLUMN * COLUMN_COUNT + RESPONSE_COLUMN];
  // An apparently positive RSS at the float32 solve-noise floor cannot certify a Gaussian fit.
  if (!isFiniteValue(responseNorm) || !(residualSum > 1e-12 * responseNorm) ||
      !isFiniteValue(residualSum)) { return result; }
  result.innovationVariance = residualSum / f32(ROW_COUNT);
  result.likelihood = -0.5 * (f32(ROW_COUNT) * (LOG_TWO_PI + 1.0 + log(result.innovationVariance)) + logDeterminant);
  if (!isFiniteValue(result.likelihood)) { return result; }
  result.usable = true;
  result.coefficients = coefficients;
  if (needBread) {
    var bread: array<f32, ${n**2}>;
    result.breadValid = invertDenseCholesky_${n}(&normal, &normalFactor, &bread);
    result.bread = bread;
    // Equilibration factors S M S = L L'. The forward solve applies L^-1 S,
    // which equals the inverse of the ordinary lower Cholesky factor of M.
    for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
      for (var column = 0u; column < COLUMN_COUNT; column++) {
        let slot = entity * COLUMN_COUNT + column;
        var value = filteredMean[slot] * meanFactor.scale[entity];
        for (var previous = 0u; previous < entity; previous++) {
          value -= meanCovariance[entity * ENTITY_COUNT + previous] *
            result.whitenedMean[previous * COLUMN_COUNT + column];
        }
        result.whitenedMean[slot] = value / meanCovariance[entity * ENTITY_COUNT + entity];
      }
    }
  }
  return result;
}
`}function B(e,t){return`
fn publishClusteredCovariance(profile: Profile, scaledLambda: f32) {
  var fitted = profile;
  var covariance: array<f32, ${t**2}>;
  // Transform each column by A(v_t - mean(v)) + chol(M)^-1 A mean(v).
  // Cluster products of the transformed design and residual in the resulting row order.
  for (var group = 0u; group < ${e===`entity`?`ENTITY_COUNT`:`PERIOD_COUNT`}; group++) {
    var score: array<f32, ${t}>;
    for (var item = 0u; item < ${e===`entity`?`PERIOD_COUNT`:`ENTITY_COUNT`}; item++) {
      let entity = ${e===`entity`?`group`:`item`};
      let period = ${e===`entity`?`item`:`group`};
      let row = period * ENTITY_COUNT + entity;
      var design: array<f32, ${t}>;
      var residual = filteredValue(row, RESPONSE_COLUMN, scaledLambda) +
        fitted.whitenedMean[entity * COLUMN_COUNT + RESPONSE_COLUMN];
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        design[column] = filteredValue(row, column, scaledLambda) +
          fitted.whitenedMean[entity * COLUMN_COUNT + column];
        residual -= design[column] * fitted.coefficients[column];
      }
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        score[column] += design[column] * residual;
      }
    }
    var influence: array<f32, ${t}>;
    for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
      for (var second = 0u; second < COEFFICIENT_COUNT; second++) {
        influence[first] += fitted.bread[first * COEFFICIENT_COUNT + second] * score[second];
      }
    }
    // Map the intercept component of the influence back to the caller's predictor origins.
    for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
      influence[0] -= columnOrigin(column) * influence[column];
    }
    for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
      for (var second = 0u; second < COEFFICIENT_COUNT; second++) {
        covariance[first * COEFFICIENT_COUNT + second] += influence[first] * influence[second];
      }
    }
  }
  var usable = fitted.breadValid;
  for (var slot = 0u; slot < COEFFICIENT_COUNT * COEFFICIENT_COUNT; slot++) {
    usable = usable && isFiniteValue(covariance[slot]);
  }
  covarianceValidity[covarianceValidityOffset] = u32(usable);
  for (var slot = 0u; slot < COEFFICIENT_COUNT * COEFFICIENT_COUNT; slot++) {
    covarianceOut[covarianceOutOffset + slot] = select(getNaN(), covariance[slot], usable);
  }
}
`}var V=`GPUSpatialPanelErrorRandomEffectsMaximumLikelihood`,H=289,U=16,W=`
const WEIGHT_SCALE = 0u;
const LAMBDA_BOUND = 1u;
const LOG_RATIO_BOUND = 2u;
const RATIO_BOUND = 3u;
const TOLERANCE = 4u;
const LAMBDA_LOW = 5u;
const LAMBDA_HIGH = 6u;
const LOG_RATIO_LOW = 7u;
const LOG_RATIO_HIGH = 8u;
const BEST_LAMBDA = 9u;
const BEST_LOG_RATIO = 10u;
const BEST_LIKELIHOOD = 11u;
const ITERATION_COUNT = 12u;
const CONVERGED = 13u;
const LIMIT_REACHED = 14u;
const CODE = 15u;
const CENTERED_COEFFICIENTS = 16u;
const GRID_SIDE = 17u;
const GRID_POINT_COUNT = ${H}u;
const GRID_INTERVAL_COUNT = f32(GRID_SIDE - 1u);

fn gridValue(low: f32, high: f32, slot: u32) -> f32 {
  if (slot == 0u) { return low; }
  if (slot == GRID_SIDE - 1u) { return high; }
  return low + (high - low) * (f32(slot) / GRID_INTERVAL_COUNT);
}

fn candidateLambda(slot: u32) -> f32 {
  return gridValue(search[searchOffset + LAMBDA_LOW], search[searchOffset + LAMBDA_HIGH], slot % GRID_SIDE);
}

fn candidateLogRatio(slot: u32) -> f32 {
  return gridValue(search[searchOffset + LOG_RATIO_LOW], search[searchOffset + LOG_RATIO_HIGH], slot / GRID_SIDE);
}
`,ee=16;function G(e,n){let{id:r,props:i,entityCount:a,maximumIterations:o}=n,{periodCount:s,predictorCount:c,weights:l,output:d}=i,f=a*s,p=c+1,m=p+1,h=a*m+m,_=(f+a)*m,v=2*_+m,y=ee+p;for(let[n,i]of[[`dense weights`,a**2],[`panel means and origins`,h],[`panel components and origins`,v],[`profile likelihoods`,H],[`profile search state`,y],[`dispatch gate`,3]])t(e.device,r,n,i*4,`reduce the entity, period or predictor count`);let T=g(e,r,l),E=u(e,`${r}-dense-weights`,`float32`,a**2),D=u(e,`${r}-means`,`float32`,h),O=u(e,`${r}-components`,`float32`,v),k=u(e,`${r}-search`,`float32`,y),A=u(e,`${r}-likelihoods`,`float32`,H),j=x(e,{id:`${r}-dispatch`,operation:V,shapes:[[H,U]]}),M=`
const ENTITY_COUNT = ${a}u;
const PERIOD_COUNT = ${s}u;
const ROW_COUNT = ${f}u;
const PREDICTOR_COUNT = ${c}u;
const COLUMN_COUNT = ${m}u;`,P=z(a,s,p),F=b(`search`,k),I=b(`search`,k,`read_write`),G=b(`denseWeights`,E),K=b(`components`,O),q=b(`predictors`,i.predictors),J=b(`response`,i.response),Y=[...T.nodes,S(e,{id:`${r}-prepare-weights`,operation:V,invocationCount:1,bindings:[b(`offsets`,l.offsets),b(`neighbors`,l.neighbors),b(`weightValues`,l.weights),b(`parameters`,i.parameters),b(`denseWeights`,E,`read_write`),I,j.binding,...T.loss?[b(`loss`,T.loss)]:[]],declarations:`${M}\n${W}\n${w}\n${C}`,body:`
${j.disarmWGSL}
search[searchOffset + CODE] = ${R.INVALID_INPUT}.0;
search[searchOffset + ITERATION_COUNT] = 0.0;
search[searchOffset + CONVERGED] = 0.0;
search[searchOffset + LIMIT_REACHED] = 0.0;
search[searchOffset + BEST_LAMBDA] = 0.0;
search[searchOffset + BEST_LOG_RATIO] = 0.0;
search[searchOffset + BEST_LIKELIHOOD] = getNaN();
${T.loss?`if (loss[lossOffset] != 0u) {
  search[searchOffset + CODE] = ${R.INCOMPLETE_WEIGHTS}.0;
  return;
}`:``}
let lambdaBound = parameters[parametersOffset];
let ratioBound = parameters[parametersOffset + 1u];
let tolerance = parameters[parametersOffset + 2u];
if (!isFiniteValue(lambdaBound) || !(lambdaBound >= 0.0 && lambdaBound <= 0.95) ||
    !isFiniteValue(ratioBound) || !(ratioBound >= 0.0 && ratioBound <= 64.0) ||
    !isFiniteValue(tolerance) || !(tolerance >= 1e-6 && tolerance <= 1.0)) { return; }

let edgeCount = offsets[offsetsOffset + ENTITY_COUNT];
if (offsets[offsetsOffset] != 0u || edgeCount > ${l.neighbors.length}u) { return; }
for (var slot = 0u; slot < ENTITY_COUNT * ENTITY_COUNT; slot++) {
  denseWeights[denseWeightsOffset + slot] = 0.0;
}
var weightScale = 0.0;
for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
  let begin = offsets[offsetsOffset + entity];
  let end = offsets[offsetsOffset + entity + 1u];
  if (end < begin || end > edgeCount || end - begin >= ENTITY_COUNT) { return; }
  var rowSum = 0.0;
  var previous = 0u;
  for (var slot = begin; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let value = weightValues[weightValuesOffset + slot];
    if (neighbor >= ENTITY_COUNT || neighbor == entity || (slot > begin && neighbor <= previous) ||
        !isFiniteValue(value) || value < 0.0) { return; }
    denseWeights[denseWeightsOffset + entity * ENTITY_COUNT + neighbor] = value;
    rowSum += value;
    previous = neighbor;
  }
  if (!isFiniteValue(rowSum)) { return; }
  weightScale = max(weightScale, rowSum);
}
// An all-zero graph has no spatial parameter to estimate. Fit with lambda fixed to zero.
let effectiveBound = select(0.0, lambdaBound, weightScale > 0.0);
let divisor = select(1.0, weightScale, weightScale > 0.0);
if (!isFiniteValue(effectiveBound / divisor)) { return; }
for (var slot = 0u; slot < ENTITY_COUNT * ENTITY_COUNT; slot++) {
  denseWeights[denseWeightsOffset + slot] /= divisor;
}
let logRatioBound = log(1.0 + f32(PERIOD_COUNT) * ratioBound);
search[searchOffset + WEIGHT_SCALE] = divisor;
search[searchOffset + LAMBDA_BOUND] = effectiveBound;
search[searchOffset + RATIO_BOUND] = ratioBound;
search[searchOffset + LOG_RATIO_BOUND] = logRatioBound;
search[searchOffset + TOLERANCE] = tolerance;
search[searchOffset + LAMBDA_LOW] = -effectiveBound;
search[searchOffset + LAMBDA_HIGH] = effectiveBound;
search[searchOffset + LOG_RATIO_LOW] = 0.0;
search[searchOffset + LOG_RATIO_HIGH] = logRatioBound;
search[searchOffset + CODE] = 0.0;
${j.armWGSL}
`}),S(e,{id:`${r}-entity-means`,operation:V,invocationCount:m,bindings:[q,J,b(`means`,D,`read_write`)],declarations:`${M}
${w}
${C}
fn inputValue(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  if (column == COLUMN_COUNT - 1u) { return response[responseOffset + row]; }
  return predictors[predictorsOffset + row * PREDICTOR_COUNT + column - 1u];
}`,body:`
let originSlot = meansOffset + ENTITY_COUNT * COLUMN_COUNT + index;
if (index == 0u) {
  means[originSlot] = 0.0;
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    means[meansOffset + entity * COLUMN_COUNT] = 1.0;
  }
  return;
}
var minimum = inputValue(0u, index);
var maximum = minimum;
var finite = true;
for (var row = 0u; row < ROW_COUNT; row++) {
  let value = inputValue(row, index);
  finite = finite && isFiniteValue(value);
  minimum = min(minimum, value);
  maximum = max(maximum, value);
}
let origin = 0.5 * minimum + 0.5 * maximum;
let maximumMagnitude = max(abs(minimum - origin), abs(maximum - origin));
let usable = finite && maximumMagnitude <= ${N.toExponential()}f;
means[originSlot] = select(getNaN(), origin, usable);
for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
  var entityMean = 0.0;
  for (var period = 0u; period < PERIOD_COUNT; period++) {
    let value = inputValue(period * ENTITY_COUNT + entity, index) - origin;
    entityMean += value / f32(PERIOD_COUNT);
  }
  means[meansOffset + entity * COLUMN_COUNT + index] = select(getNaN(), entityMean, usable);
}
`}),S(e,{id:`${r}-panel-components`,operation:V,invocationCount:_+m,bindings:[q,J,G,F,b(`means`,D),b(`components`,O,`read_write`)],declarations:`${M}\n${W}
fn unfilteredValue(row: u32, entity: u32, column: u32) -> f32 {
  let entityMean = means[meansOffset + entity * COLUMN_COUNT + column];
  if (row >= ROW_COUNT) { return entityMean; }
  if (column == 0u) { return 0.0; }
  let origin = means[meansOffset + ENTITY_COUNT * COLUMN_COUNT + column];
  if (column == COLUMN_COUNT - 1u) { return (response[responseOffset + row] - origin) - entityMean; }
  return (predictors[predictorsOffset + row * PREDICTOR_COUNT + column - 1u] - origin) - entityMean;
}`,body:`
if (search[searchOffset + CODE] != 0.0) { return; }
let pairCount = (ROW_COUNT + ENTITY_COUNT) * COLUMN_COUNT;
if (index >= pairCount) {
  components[componentsOffset + pairCount + index] =
    means[meansOffset + ENTITY_COUNT * COLUMN_COUNT + index - pairCount];
  return;
}
let row = index / COLUMN_COUNT;
let entity = row % ENTITY_COUNT;
let column = index % COLUMN_COUNT;
let periodStart = row - entity;
let value = unfilteredValue(row, entity, column);
var laggedValue = 0.0;
for (var neighbor = 0u; neighbor < ENTITY_COUNT; neighbor++) {
  let weight = denseWeights[denseWeightsOffset + entity * ENTITY_COUNT + neighbor];
  if (weight != 0.0) {
    laggedValue += weight * unfilteredValue(periodStart + neighbor, neighbor, column);
  }
}
components[componentsOffset + 2u * index] = value;
components[componentsOffset + 2u * index + 1u] = laggedValue;
`})];for(let t=0;t<o;t++)Y.push(S(e,{id:`${r}-profile-${t}`,operation:V,invocationCount:H,workgroupSize:U,...j.getGate(0),bindings:[F,G,K,b(`likelihoods`,A,`read_write`)],declarations:`${W}\n${P}`,body:`
let fitted = fitProfile(candidateLambda(index), candidateLogRatio(index), false);
likelihoods[likelihoodsOffset + index] = select(getNaN(), fitted.likelihood, fitted.usable);
`}),S(e,{id:`${r}-refine-${t}`,operation:V,invocationCount:1,bindings:[I,b(`likelihoods`,A),j.binding],declarations:`${W}\n${C}`,body:`
if (search[searchOffset + CODE] != 0.0 || search[searchOffset + CONVERGED] != 0.0) { return; }
let previousIterations = search[searchOffset + ITERATION_COUNT];
search[searchOffset + ITERATION_COUNT] = previousIterations + 1.0;
var bestLikelihood = search[searchOffset + BEST_LIKELIHOOD];
var bestLambda = search[searchOffset + BEST_LAMBDA];
var bestLogRatio = search[searchOffset + BEST_LOG_RATIO];
for (var slot = 0u; slot < GRID_POINT_COUNT; slot++) {
  let likelihood = likelihoods[likelihoodsOffset + slot];
  if (!isFiniteValue(likelihood)) { continue; }
  let scaledLambda = candidateLambda(slot);
  let logRatio = candidateLogRatio(slot);
  // Resolve exact ties deterministically toward the simpler nested model.
  let betterTie = logRatio < bestLogRatio ||
    (logRatio == bestLogRatio && abs(scaledLambda) < abs(bestLambda));
  if (!isFiniteValue(bestLikelihood) || likelihood > bestLikelihood ||
      (likelihood == bestLikelihood && betterTie)) {
    bestLikelihood = likelihood;
    bestLambda = scaledLambda;
    bestLogRatio = logRatio;
  }
}
if (!isFiniteValue(bestLikelihood)) {
  search[searchOffset + CODE] = ${R.NUMERICAL_FAILURE}.0;
  ${j.disarmWGSL}
  return;
}
search[searchOffset + BEST_LIKELIHOOD] = bestLikelihood;
search[searchOffset + BEST_LAMBDA] = bestLambda;
search[searchOffset + BEST_LOG_RATIO] = bestLogRatio;
let lambdaSpacing = (search[searchOffset + LAMBDA_HIGH] - search[searchOffset + LAMBDA_LOW]) / GRID_INTERVAL_COUNT;
let ratioSpacing = (search[searchOffset + LOG_RATIO_HIGH] - search[searchOffset + LOG_RATIO_LOW]) / GRID_INTERVAL_COUNT;
if (max(lambdaSpacing, ratioSpacing) <= search[searchOffset + TOLERANCE]) {
  search[searchOffset + CONVERGED] = 1.0;
  ${j.disarmWGSL}
  return;
}
if (previousIterations + 1.0 >= ${o}.0) {
  search[searchOffset + LIMIT_REACHED] = 1.0;
  ${j.disarmWGSL}
  return;
}
let lambdaBound = search[searchOffset + LAMBDA_BOUND];
let logRatioBound = search[searchOffset + LOG_RATIO_BOUND];
search[searchOffset + LAMBDA_LOW] = max(-lambdaBound, bestLambda - lambdaSpacing);
search[searchOffset + LAMBDA_HIGH] = min(lambdaBound, bestLambda + lambdaSpacing);
search[searchOffset + LOG_RATIO_LOW] = max(0.0, bestLogRatio - ratioSpacing);
search[searchOffset + LOG_RATIO_HIGH] = min(logRatioBound, bestLogRatio + ratioSpacing);
`}));let X=d.clusteredCovariance,Z=L;return Y.push(S(e,{id:`${r}-publish-fit`,operation:V,invocationCount:1,bindings:[I,G,K,b(`coefficientsOut`,d.coefficients,`read_write`),b(`summaryOut`,d.summary,`read_write`),b(`codeOut`,d.status.code,`read_write`),...X?[b(`covarianceOut`,X.matrix,`read_write`),b(`covarianceValidity`,X.validity,`read_write`)]:[]],declarations:`${W}\n${P}\n${X?B(X.axis,p):``}`,body:`
var code = u32(search[searchOffset + CODE]);
var fitted: Profile;
let scaledLambda = search[searchOffset + BEST_LAMBDA];
let logRatio = search[searchOffset + BEST_LOG_RATIO];
if (code == 0u) {
  fitted = fitProfile(scaledLambda, logRatio, ${!!X});
  if (!fitted.usable) { code = ${R.NUMERICAL_FAILURE}u; }
}
var lambda = getNaN();
var ratio = getNaN();
var randomVariance = getNaN();
var boundary = getNaN();
var intercept = getNaN();
if (code == 0u) {
  let lambdaBound = search[searchOffset + LAMBDA_BOUND];
  let logRatioBound = search[searchOffset + LOG_RATIO_BOUND];
  lambda = scaledLambda / search[searchOffset + WEIGHT_SCALE];
  ratio = min((exp(logRatio) - 1.0) / f32(PERIOD_COUNT), search[searchOffset + RATIO_BOUND]);
  randomVariance = ratio * fitted.innovationVariance;
  boundary = f32(
    select(0u, 1u, lambdaBound > 0.0 && abs(scaledLambda) == lambdaBound) |
    select(0u, 2u, logRatio == 0.0) |
    select(0u, 4u, logRatioBound > 0.0 && logRatio == logRatioBound)
  );
  intercept = fitted.coefficients[0];
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    intercept -= columnOrigin(column) * fitted.coefficients[column];
  }
  intercept += columnOrigin(RESPONSE_COLUMN);
  if (!isFiniteValue(lambda) || !isFiniteValue(randomVariance) || !isFiniteValue(intercept)) {
    code = ${R.NUMERICAL_FAILURE}u;
  }
}
codeOut[codeOutOffset] = code;
search[searchOffset + CODE] = f32(code);
let usable = code == 0u;
for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
  search[searchOffset + CENTERED_COEFFICIENTS + column] = fitted.coefficients[column];
  let coefficient = select(fitted.coefficients[column], intercept, column == 0u);
  coefficientsOut[coefficientsOutOffset + column] = select(getNaN(), coefficient, usable);
}
summaryOut[summaryOutOffset + ${Z.lambda}u] = select(getNaN(), lambda, usable);
summaryOut[summaryOutOffset + ${Z.varianceRatio}u] = select(getNaN(), ratio, usable);
summaryOut[summaryOutOffset + ${Z.innovationVariance}u] = select(getNaN(), fitted.innovationVariance, usable);
summaryOut[summaryOutOffset + ${Z.randomEffectVariance}u] = select(getNaN(), randomVariance, usable);
summaryOut[summaryOutOffset + ${Z.logLikelihood}u] = select(getNaN(), fitted.likelihood, usable);
summaryOut[summaryOutOffset + ${Z.boundary}u] = select(getNaN(), boundary, usable);
${X?`
if (usable) {
  publishClusteredCovariance(fitted, scaledLambda);
} else {
  covarianceValidity[covarianceValidityOffset] = 0u;
  for (var slot = 0u; slot < COEFFICIENT_COUNT * COEFFICIENT_COUNT; slot++) {
    covarianceOut[covarianceOutOffset + slot] = getNaN();
  }
}`:``}
`}),S(e,{id:`${r}-publish-status`,operation:V,invocationCount:1,bindings:[F,b(`iterationOut`,d.status.iterationCount,`read_write`),b(`convergedOut`,d.status.converged,`read_write`),b(`limitOut`,d.status.iterationLimitReached,`read_write`),b(`approximationOut`,d.status.approximation,`read_write`)],declarations:W,body:`
let usable = search[searchOffset + CODE] == 0.0;
iterationOut[iterationOutOffset] = u32(search[searchOffset + ITERATION_COUNT]);
convergedOut[convergedOutOffset] = select(0u, u32(search[searchOffset + CONVERGED]), usable);
limitOut[limitOutOffset] = select(0u, u32(search[searchOffset + LIMIT_REACHED]), usable);
approximationOut[approximationOutOffset] = select(0u, 1u, usable);
`})),d.residuals&&Y.push(S(e,{id:`${r}-publish-residuals`,operation:V,invocationCount:f,bindings:[q,J,F,K,b(`residualsOut`,d.residuals,`read_write`)],declarations:`${M}\n${W}\n${w}`,body:`
if (search[searchOffset + CODE] != 0.0) {
  residualsOut[residualsOutOffset + index] = getNaN();
  return;
}
let originStart = componentsOffset + 2u * (ROW_COUNT + ENTITY_COUNT) * COLUMN_COUNT;
let coefficientStart = searchOffset + CENTERED_COEFFICIENTS;
var residual = (response[responseOffset + index] - components[originStart + COLUMN_COUNT - 1u]) -
  search[coefficientStart];
for (var predictor = 0u; predictor < PREDICTOR_COUNT; predictor++) {
  let centered = predictors[predictorsOffset + index * PREDICTOR_COUNT + predictor] -
    components[originStart + predictor + 1u];
  residual -= centered * search[coefficientStart + predictor + 1u];
}
residualsOut[residualsOutOffset + index] = residual;
`})),Y}var K=class{id;props;entityCount;maximumIterations;estimatedCommandNodeCount;constructor(t){let n=d(t,[`id`,`predictors`,`response`,`weights`,`periodCount`,`predictorCount`,`parameters`,`maximumIterations`,`output`]);this.id=n.id??`spatial-panel-error-random-effects-maximum-likelihood`;let{id:a}=this,l={id:a,contributor:`GPUSpatialPanelErrorRandomEffectsMaximumLikelihood`};e(a,!!n.output,`output must supply caller-owned result views`),e(a,!!n.weights,`weights must supply the packed entity CSR`);let u=d(n.output,[`coefficients`,`summary`,`residuals`,`clusteredCovariance`,`status`]);e(a,!!u.status,`output.status must supply the five scalar result views`),r(a,u.status,P,e=>`output.status.${String(e)} is not a supported status field`),this.props=Object.freeze({...n,weights:y(n.weights),output:Object.freeze({...u,clusteredCovariance:u.clusteredCovariance?d(u.clusteredCovariance,[`axis`,`matrix`,`validity`]):void 0,status:d(u.status,P)})});let{props:f}=this,g=p(a,f.weights);m(a,f.weights.status);for(let t of[`unresolvedCount`,`invalidCount`])e(a,f.weights.status?.[t]===void 0,`weights.status.${t} is unsupported; verify the input result before omitting this evidence`);this.entityCount=g,this.maximumIterations=f.maximumIterations??5,F(a,g,f.periodCount,f.predictorCount,this.maximumIterations);let b=g*f.periodCount,x=f.predictorCount+1,S=f.output.clusteredCovariance;e(a,S===void 0||S.axis===`entity`||S.axis===`time`,`output.clusteredCovariance.axis must be 'entity' or 'time'`);let C=[[`predictors`,f.predictors,b*f.predictorCount],[`response`,f.response,b],[`parameters`,f.parameters,3],[`output.coefficients`,f.output.coefficients,x],[`output.summary`,f.output.summary,6],...f.output.residuals?[[`output.residuals`,f.output.residuals,b]]:[],...S?[[`output.clusteredCovariance.matrix`,S.matrix,x**2]]:[]];for(let[e,t,n]of C)o(t,[`float32`],l,e),i(a,e,t,n);for(let[e,t]of[...P.map(e=>[`output.status.${e}`,f.output.status[e]]),...S?[[`output.clusteredCovariance.validity`,S.validity]]:[]])o(t,[`uint32`],l,e),i(a,e,t,1);for(let e of v(f.weights))o(e,[`uint32`],l,`weights.status`),i(a,`weights.status`,e,1);let w=this.getOutputViews();h(a,w,[[`output.coefficients`,`output.summary`,`output.clusteredCovariance.matrix`,`output.clusteredCovariance.validity`,`output.status.code`],P.filter(e=>e!==`code`).map(e=>`output.status.${e}`)]),c(a,w,this.getInputViews());let T=_(f.weights);this.estimatedCommandNodeCount=5+this.maximumIterations*2+Number(!!f.output.residuals)+T+Number(T>0),s(a,this.estimatedCommandNodeCount)}getInputViews(){let{props:e}=this;return{predictors:e.predictors,response:e.response,parameters:e.parameters,offsets:e.weights.offsets,neighbors:e.weights.neighbors,weights:e.weights.weights,...Object.fromEntries(v(e.weights).map((e,t)=>[`weights status ${t}`,e]))}}getOutputViews(){let{output:e}=this.props;return{"output.coefficients":e.coefficients,"output.summary":e.summary,"output.residuals":e.residuals,"output.clusteredCovariance.matrix":e.clusteredCovariance?.matrix,"output.clusteredCovariance.validity":e.clusteredCovariance?.validity,...Object.fromEntries(P.map(t=>[`output.status.${t}`,e.status[t]]))}}getCommandNodes(e){let t={...this.getInputViews(),...this.getOutputViews()};return n(this.id,e,Object.values(t)),f(e,this.id,t),G(e,this)}},q=3,J=2,Y=3,X=[.1,.24,.46,.87],Z=[.6,.24,.96,.87],Q=[-3,16],$=[-.1,1.5],te=E({parameters:j,caption:`Synthetic panel responses on the left. Time-clustered covariance on the right.`,createInputs:()=>({predictors:Float32Array.of(-3,1,0,-2,2,3,1,-1,-1,2,1,0,3,-1,-2,1,0,-1,3,2,-1,-2,2,0),response:Float32Array.of(-2,4,12,9,1,5,15,3,1,7,3,13),offsets:Uint32Array.of(0,2,3,4,5),neighbors:Uint32Array.of(1,3,2,3,0),weights:Float32Array.of(.75,.25,.5,.75,.25)}),build(e,t){let n=e.upload(`response`,`float32`,t.response),r=e.allocate(`profile`,`float32`,3),i=e.allocate(`summary`,`float32`,6),a=e.allocate(`covariance`,`float32`,Y**2);return e.graph.add(new K({predictors:e.upload(`predictors`,`float32`,t.predictors).view,response:n.view,periodCount:q,predictorCount:J,weights:{offsets:e.upload(`offsets`,`uint32`,t.offsets).view,neighbors:e.upload(`neighbors`,`uint32`,t.neighbors).view,weights:e.upload(`weights`,`float32`,t.weights).view},parameters:r.view,output:{coefficients:e.allocate(`coefficients`,`float32`,Y).view,summary:i.view,clusteredCovariance:{axis:`time`,matrix:a.view,validity:e.allocate(`covariance-validity`,`uint32`,1).view},status:{code:e.allocate(`code`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{response:n,summary:i,covariance:a},update:({maximumScaledLambda:e,maximumVarianceRatio:t})=>r.write(I({maximumScaledLambda:e,maximumVarianceRatio:t}))}},interaction:D(j,{kind:`pad`,hint:`adjust search bounds`,x:`maximumScaledLambda`,y:`maximumVarianceRatio`,decorate:(e,t,{outputs:n,peek:r})=>{let i=r(n.summary);return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:i&&Number.isFinite(i[L.lambda])?`λ ${i[L.lambda].toFixed(2)} · variance ratio ${i[L.varianceRatio].toFixed(2)}`:void 0}}}),draw:({outputs:e,world:t})=>{let n=k({rectangle:A(t,X),y:{range:Q,ticks:[0,8,16],title:`Observed response`}}),r=k({rectangle:A(t,Z),y:{range:$,ticks:[0,.5,1,1.5],title:`Clustered covariance`}});return[{layer:`text`,...O(n.grid,r.grid)},{layer:`chart`,kind:`bars`,context:!0,values:e.response,rectangle:X,range:Q},{layer:`chart`,kind:`bars`,values:e.covariance,rectangle:Z,range:$},{layer:`text`,...O(n,r)}]}});export{te as default};