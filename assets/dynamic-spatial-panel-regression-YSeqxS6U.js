import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,j as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,n as u,r as d}from"./construction-snapshot-DoJVhTks.js";import{n as f}from"./status-MPS6789t.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as h,u as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as _}from"./spatial-weights-PUAK1p6Y.js";import{i as v}from"./weights-construction-snapshot-BSTQgOz3.js";import{a as y,i as b}from"./regression-weights-completeness-IaNDD53t.js";import{r as x}from"./dense-solve-wgsl-TACaV1qx.js";import{p as S,r as C}from"./wgsl-common-BKrfDSni.js";import{n as w}from"./define-run-CmSjKmXo.js";import{c as T,n as E,o as D}from"./text-fVlFSh6m.js";import{sa as O}from"./entry-preview-BpX85BBF.js";import{t as k}from"./labels-BymUYkjU.js";var A=2048,j=1e-4,M=65536,N=2**-32,P=[`complete`,`overflow`,`candidateOverflow`,`requiredCount`,`count`,`invalidCount`],F=Object.freeze({OK:0,INSUFFICIENT_PERIODS:1,RANK_DEFICIENT_INSTRUMENTS:2,UNDERIDENTIFIED:3,INVALID_INPUT:4,INPUT_INCOMPLETE:5,NUMERICAL_FAILURE:6});function I(e,t,n=!0){a(e,`periodCount`,t.periodCount,1,n?16:void 0),a(e,`predictorCount`,t.predictorCount,0,n?4:4294967293),a(e,`instrumentCount`,t.instrumentCount,t.predictorCount+2,n?8:void 0)}function L(e,t,n,r,i){let a=n+t+2,o=a+1,s=F;return`
const ENTITY_COUNT: u32 = ${e}u;
const EQUATION_STRIDE: u32 = ${o+1}u;
const MAXIMUM_INPUT_MAGNITUDE: f32 = ${g(M)};
const STOP_ON_FIRST_FAILURE: bool = ${!i};

fn inputStatus(word: u32) -> u32 {
  let magnitude = word & 0x7fffffffu;
  if (magnitude >= 0x7f800000u) { return ${s.INVALID_INPUT}u; }
  if (magnitude > bitcast<u32>(MAXIMUM_INPUT_MAGNITUDE)) { return ${s.NUMERICAL_FAILURE}u; }
  return ${s.OK}u;
}

fn mergeInputStatus(firstStatus: u32, secondStatus: u32) -> u32 {
  if (firstStatus == ${s.INVALID_INPUT}u || secondStatus == ${s.INVALID_INPUT}u) {
    return ${s.INVALID_INPUT}u;
  }
  return max(firstStatus, secondStatus);
}

fn pairStatus(first: u32, second: u32) -> u32 {
  return mergeInputStatus(inputStatus(first), inputStatus(second));
}

fn assembleEquation(equation: u32, destination: u32) -> u32 {
  let entity = equation % ENTITY_COUNT;
  let periodRow = equation + 2u * ENTITY_COUNT;
  let begin = offsets[offsetsOffset + entity];
  let end = offsets[offsetsOffset + entity + 1u];
  let retained = offsets[offsetsOffset + ENTITY_COUNT];
  if (offsets[offsetsOffset] != 0u || begin > end || end > retained ||
      retained > ${r}u) { return ${s.INVALID_INPUT}u; }

  let current = response[responseOffset + periodRow];
  let previous = response[responseOffset + periodRow - ENTITY_COUNT];
  let earliest = response[responseOffset + periodRow - 2u * ENTITY_COUNT];
  let responseStatus = pairStatus(current, previous);
  if (STOP_ON_FIRST_FAILURE && responseStatus != ${s.OK}u) { return responseStatus; }
  var equationStatus = mergeInputStatus(responseStatus, inputStatus(earliest));
  if (STOP_ON_FIRST_FAILURE && equationStatus != ${s.OK}u) { return equationStatus; }
  if (equationStatus == ${s.OK}u) {
    equations[destination + ${n}u] = bitcast<f32>(previous) - bitcast<f32>(earliest);
    equations[destination + ${a}u] = bitcast<f32>(current) - bitcast<f32>(previous);
  }

  // With covariance, keep checking the row after a range failure while skipping unsafe arithmetic.
  // At the caps this sum is at most 2^11 * 2^16 * 2^17 = 2^44 in magnitude.
  var spatialDifference = 0.0;
  ${r===0?``:`
  var previousNeighbor = ENTITY_COUNT;
  for (var edge = begin; edge < end; edge++) {
    let neighbor = neighbors[neighborsOffset + edge];
    let weightWord = weights[weightsOffset + edge];
    if (neighbor >= ENTITY_COUNT || neighbor == entity ||
        (edge > begin && neighbor <= previousNeighbor)) { return ${s.INVALID_INPUT}u; }
    let weightStatus = inputStatus(weightWord);
    if (STOP_ON_FIRST_FAILURE && weightStatus != ${s.OK}u) { return weightStatus; }
    if (weightStatus == ${s.OK}u && weightWord > 0x80000000u) {
      return ${s.INVALID_INPUT}u;
    }
    let neighborRow = periodRow - entity + neighbor;
    let neighborCurrent = response[responseOffset + neighborRow];
    let neighborPrevious = response[responseOffset + neighborRow - ENTITY_COUNT];
    let edgeStatus = mergeInputStatus(weightStatus, pairStatus(neighborCurrent, neighborPrevious));
    equationStatus = mergeInputStatus(equationStatus, edgeStatus);
    if (STOP_ON_FIRST_FAILURE && equationStatus != ${s.OK}u) { return equationStatus; }
    if (equationStatus == ${s.OK}u) {
      spatialDifference += bitcast<f32>(weightWord) *
        (bitcast<f32>(neighborCurrent) - bitcast<f32>(neighborPrevious));
    }
    previousNeighbor = neighbor;
  }`}
  equations[destination + ${n+1}u] = spatialDifference;
  ${t===0?``:`
  for (var predictor = 0u; predictor < ${t}u; predictor++) {
    let source = predictorsOffset + periodRow * ${t}u + predictor;
    let currentPredictor = predictors[source];
    let previousPredictor = predictors[source - ENTITY_COUNT * ${t}u];
    equationStatus = mergeInputStatus(equationStatus, pairStatus(currentPredictor, previousPredictor));
    if (STOP_ON_FIRST_FAILURE && equationStatus != ${s.OK}u) { return equationStatus; }
    if (equationStatus == ${s.OK}u) {
      equations[destination + ${n+2}u + predictor] =
        bitcast<f32>(currentPredictor) - bitcast<f32>(previousPredictor);
    }
  }`}
  for (var instrument = 0u; instrument < ${n}u; instrument++) {
    let word = instruments[instrumentsOffset + periodRow * ${n}u + instrument];
    equationStatus = mergeInputStatus(equationStatus, inputStatus(word));
    if (STOP_ON_FIRST_FAILURE && equationStatus != ${s.OK}u) { return equationStatus; }
    if (equationStatus == ${s.OK}u) {
      equations[destination + instrument] = bitcast<f32>(word);
    }
  }
  return equationStatus;
}

fn recordEquation(equation: u32) {
  let destination = equationsOffset + equation * EQUATION_STRIDE;
  let equationStatus = assembleEquation(equation, destination);
  equations[destination + ${o}u] = f32(equationStatus);
}
`}function R(e,t,n){return`
const ENTITY_COUNT: u32 = ${n}u;
// 32 float32 unit roundoffs screen for cancellation in structural residuals.
const RESIDUAL_ROUNDOFF_SCALE: f32 = ${g(2**-19)};
// Leave headroom for products and their sum across all entities (at most 2^126).
const INFLUENCE_SUM_SQUARES_ROOT_LIMIT: f32 = ${g(2**63)};

fn covarianceDesignIndex(row: u32, column: u32) -> u32 {
  return equationsOffset + EQUATION_COUNT * EQUATION_STRIDE + row * 2u * COEFFICIENT_COUNT + column;
}

// Reconstruct P_Z D in equation order. The first instrumentCount coordinates are Q' D
// from the instrument factorization. Zero the remaining coordinates, then apply Q by
// running the retained Householder reflectors in reverse.
fn projectDesignRows(reflectors: ptr<function, array<vec2<f32>, ${t}>>) {
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let projectedColumn = COEFFICIENT_COUNT + column;
    for (var row = 0u; row < EQUATION_COUNT; row++) {
      equations[covarianceDesignIndex(row, projectedColumn)] =
        select(0.0, equations[equationIndex(row, INSTRUMENT_COUNT + column)], row < INSTRUMENT_COUNT);
    }
    for (var offset = 0u; offset < INSTRUMENT_COUNT; offset++) {
      let step = INSTRUMENT_COUNT - 1u - offset;
      let reflector = (*reflectors)[step];
      let firstIndex = covarianceDesignIndex(step, projectedColumn);
      var product = reflector.x * equations[firstIndex];
      for (var row = step + 1u; row < EQUATION_COUNT; row++) {
        product += equations[equationIndex(row, step)] *
          equations[covarianceDesignIndex(row, projectedColumn)];
      }
      let projection = product * reflector.y;
      equations[firstIndex] -= reflector.x * projection;
      for (var row = step + 1u; row < EQUATION_COUNT; row++) {
        equations[covarianceDesignIndex(row, projectedColumn)] -=
          equations[equationIndex(row, step)] * projection;
      }
    }
  }
}

fn publishEntityCovariance(
  inverseRoot: ptr<function, array<f32, ${e**2}>>,
  coefficientOrder: ptr<function, array<u32, ${e}>>,
  designNorms: ptr<function, array<f32, ${e}>>,
  estimate: ptr<function, array<f32, ${e}>>
) {
  // The bread in normalized, pivoted coordinates is R^-1 R^-T.
  var bread: array<f32, ${e**2}>;
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    for (var second = 0u; second < COEFFICIENT_COUNT; second++) {
      var sum = 0.0;
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        sum += (*inverseRoot)[first * COEFFICIENT_COUNT + column] *
          (*inverseRoot)[second * COEFFICIENT_COUNT + column];
      }
      bread[first * COEFFICIENT_COUNT + second] = sum;
    }
  }
  var matrix: array<f32, ${e**2}>;
  var maximumObservedInfluence: array<f32, ${e}>;
  var totalInfluenceScale: array<f32, ${e}>;
  let influenceLimit = INFLUENCE_SUM_SQUARES_ROOT_LIMIT / sqrt(f32(ENTITY_COUNT));
  for (var entity = 0u; entity < ENTITY_COUNT; entity++) {
    var score: array<f32, ${e}>;
    var scoreScale: array<f32, ${e}>;
    for (var row = entity; row < EQUATION_COUNT; row += ENTITY_COUNT) {
      let responseDifference = equations[equationIndex(row, STATUS_COLUMN)];
      var fitted = 0.0;
      var residualScale = abs(responseDifference);
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let originalColumn = (*coefficientOrder)[column];
        let term = equations[covarianceDesignIndex(row, originalColumn)] * (*estimate)[column];
        fitted += term;
        residualScale += abs(term);
      }
      let residual = responseDifference - fitted;
      for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
        let projectedColumn = COEFFICIENT_COUNT + (*coefficientOrder)[column];
        let projected = equations[covarianceDesignIndex(row, projectedColumn)];
        score[column] += projected * residual;
        scoreScale[column] += abs(projected) * residualScale;
      }
    }
    // Scatter each influence to the caller's coefficient order and restore original units.
    var influence: array<f32, ${e}>;
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      var sum = 0.0;
      var influenceScale = 0.0;
      for (var inner = 0u; inner < COEFFICIENT_COUNT; inner++) {
        let breadEntry = bread[column * COEFFICIENT_COUNT + inner];
        sum += breadEntry * score[inner];
        influenceScale += abs(breadEntry) * scoreScale[inner];
      }
      let originalColumn = (*coefficientOrder)[column];
      let designNorm = (*designNorms)[originalColumn];
      // Check before restoring units or multiplying any pair of influences.
      if (abs(sum) > influenceLimit * designNorm) { return; }
      influence[originalColumn] = sum / designNorm;
      maximumObservedInfluence[column] = max(maximumObservedInfluence[column], abs(sum));
      totalInfluenceScale[column] += influenceScale;
    }
    for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
      for (var second = 0u; second <= first; second++) {
        matrix[first * COEFFICIENT_COUNT + second] += influence[first] * influence[second];
      }
    }
  }
  // Compare in normalized coordinates. Summing absolute error scales and using the
  // maximum observed influence conservatively screens the standard error of each coefficient.
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let roundoff = totalInfluenceScale[column] * RESIDUAL_ROUNDOFF_SCALE;
    if (roundoff > 0.0 && maximumObservedInfluence[column] <= roundoff) { return; }
  }
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    for (var second = 0u; second <= first; second++) {
      if (!isFiniteValue(matrix[first * COEFFICIENT_COUNT + second])) { return; }
    }
  }
  for (var first = 0u; first < COEFFICIENT_COUNT; first++) {
    for (var second = 0u; second <= first; second++) {
      let value = matrix[first * COEFFICIENT_COUNT + second];
      covariance[covarianceOffset + first * COEFFICIENT_COUNT + second] = value;
      covariance[covarianceOffset + second * COEFFICIENT_COUNT + first] = value;
    }
  }
  covarianceValidity[covarianceValidityOffset] = 1u;
}
`}function z(e,t,n,r,i){let a=t+e,o=a+1,s=F,c=Array.from({length:e},(e,t)=>`${t}u`).join(`, `),l=i!==void 0,u=l?`, &instrumentReflectors`:``;return`
${C}
const COEFFICIENT_COUNT: u32 = ${e}u;
const EQUATION_COUNT: u32 = ${n}u;

fn publishFit() {
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    coefficients[coefficientsOffset + column] = getNaN();
  }
  validity[validityOffset] = 0u;
  rowCount[rowCountOffset] = 0u;
  ${l?`
  for (var entry = 0u; entry < COEFFICIENT_COUNT * COEFFICIENT_COUNT; entry++) {
    covariance[covarianceOffset + entry] = getNaN();
  }
  covarianceValidity[covarianceValidityOffset] = 0u;`:``}
  ${r?`
  if (weightsLoss[weightsLossOffset] != 0u) {
    code[codeOffset] = ${s.INPUT_INCOMPLETE}u;
    return;
  }`:``}
  ${n===0?`
  code[codeOffset] = ${s.INSUFFICIENT_PERIODS}u;
  `:`
  code[codeOffset] = fitEquations();
  `}
}
${n===0?``:`
${S}
${x(e)}

const INSTRUMENT_COUNT: u32 = ${t}u;
const RESPONSE_COLUMN: u32 = ${a}u;
const STATUS_COLUMN: u32 = ${o}u;
const EQUATION_STRIDE: u32 = ${o+1}u;
const MINIMUM_PIVOT_RATIO: f32 = ${g(j)};
const MINIMUM_COLUMN_NORM: f32 = ${g(N)};
${i===void 0?``:R(e,t,i)}

fn equationIndex(row: u32, column: u32) -> u32 {
  return equationsOffset + row * EQUATION_STRIDE + column;
}

fn columnSquares(column: u32, firstRow: u32, lastRow: u32) -> f32 {
  var squares = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    let value = equations[equationIndex(row, column)];
    squares += value * value;
  }
  return squares;
}

// Pivoted Householder QR on one panel block, applying each reflector to all columns to its
// right. The instrument block transforms D and y into instrument-space coordinates in its
// leading rows. The second block uses only those rows to fit the projected regression.
fn factorPanelColumns(
  columnStart: u32,
  columnCount: u32,
  usedRows: u32,
  coefficientOrder: ptr<function, array<u32, ${e}>>${l?`,
  instrumentReflectors: ptr<function, array<vec2<f32>, ${t}>>`:``}
) -> bool {
  for (var step = 0u; step < columnCount; step++) {
    let column = columnStart + step;
    var pivot = column;
    var pivotSquares = columnSquares(column, step, usedRows);
    for (var candidate = column + 1u; candidate < columnStart + columnCount; candidate++) {
      let squares = columnSquares(candidate, step, usedRows);
      if (squares > pivotSquares) {
        pivotSquares = squares;
        pivot = candidate;
      }
    }
    if (pivotSquares <= MINIMUM_PIVOT_RATIO) { return false; }
    if (pivot != column) {
      for (var row = 0u; row < usedRows; row++) {
        let columnIndex = equationIndex(row, column);
        let pivotIndex = equationIndex(row, pivot);
        let held = equations[columnIndex];
        equations[columnIndex] = equations[pivotIndex];
        equations[pivotIndex] = held;
      }
      if (columnStart == INSTRUMENT_COUNT) {
        let pivotPosition = pivot - columnStart;
        let held = (*coefficientOrder)[step];
        (*coefficientOrder)[step] = (*coefficientOrder)[pivotPosition];
        (*coefficientOrder)[pivotPosition] = held;
      }
    }

    let diagonal = equations[equationIndex(step, column)];
    let pivotNorm = sqrt(pivotSquares);
    let signedNorm = select(-pivotNorm, pivotNorm, diagonal >= 0.0);
    let reflectorFirst = diagonal + signedNorm;
    // With v = x + signedNorm * e1, v'v = 2 * signedNorm * v[0].
    let projectionScale = 1.0 / (signedNorm * reflectorFirst);
    ${l?`
    if (columnStart == 0u) {
      (*instrumentReflectors)[step] = vec2<f32>(reflectorFirst, projectionScale);
    }`:``}
    for (var other = column + 1u; other <= RESPONSE_COLUMN; other++) {
      let firstIndex = equationIndex(step, other);
      var product = reflectorFirst * equations[firstIndex];
      for (var row = step + 1u; row < usedRows; row++) {
        product += equations[equationIndex(row, column)] * equations[equationIndex(row, other)];
      }
      let projection = product * projectionScale;
      equations[firstIndex] -= reflectorFirst * projection;
      for (var row = step + 1u; row < usedRows; row++) {
        equations[equationIndex(row, other)] -= equations[equationIndex(row, column)] * projection;
      }
    }
    // Previous columns are never read again by QR. Only their upper triangle is used by the solve.
    equations[equationIndex(step, column)] = -signedNorm;
  }
  return true;
}

fn fitEquations() -> u32 {
  var outsideRange = false;
  for (var equation = 0u; equation < EQUATION_COUNT; equation++) {
    let equationStatus = u32(equations[equationIndex(equation, STATUS_COLUMN)]);
    if (equationStatus == ${s.INVALID_INPUT}u) { return ${s.INVALID_INPUT}u; }
    outsideRange = outsideRange || equationStatus == ${s.NUMERICAL_FAILURE}u;
  }
  rowCount[rowCountOffset] = EQUATION_COUNT;
  if (outsideRange) { return ${s.NUMERICAL_FAILURE}u; }
  if (EQUATION_COUNT < INSTRUMENT_COUNT) { return ${s.RANK_DEFICIENT_INSTRUMENTS}u; }

  // At most 512 terms of size 2^88 enter a raw squared norm. After normalization, each
  // column has norm at most one and every accepted Householder pivot has magnitude > 0.01.
  ${l?`
  // Equation checks are complete. Reuse their scratch column to save the original response.
  for (var row = 0u; row < EQUATION_COUNT; row++) {
    equations[equationIndex(row, STATUS_COLUMN)] =
      equations[equationIndex(row, RESPONSE_COLUMN)];
  }`:``}
  var designNorms: array<f32, ${e}>;
  for (var column = 0u; column < RESPONSE_COLUMN; column++) {
    let columnNorm = max(sqrt(columnSquares(column, 0u, EQUATION_COUNT)), MINIMUM_COLUMN_NORM);
    if (column >= INSTRUMENT_COUNT) {
      designNorms[column - INSTRUMENT_COUNT] = columnNorm;
    }
    for (var row = 0u; row < EQUATION_COUNT; row++) {
      equations[equationIndex(row, column)] /= columnNorm;
      ${l?`
      if (column >= INSTRUMENT_COUNT) {
        equations[covarianceDesignIndex(row, column - INSTRUMENT_COUNT)] =
          equations[equationIndex(row, column)];
      }`:``}
    }
  }
  var coefficientOrder = array<u32, ${e}>(${c});
  ${l?`var instrumentReflectors: array<vec2<f32>, ${t}>;`:``}
  if (!factorPanelColumns(0u, INSTRUMENT_COUNT, EQUATION_COUNT, &coefficientOrder${u})) {
    return ${s.RANK_DEFICIENT_INSTRUMENTS}u;
  }
  ${l?`projectDesignRows(&instrumentReflectors);`:``}
  if (!factorPanelColumns(INSTRUMENT_COUNT, COEFFICIENT_COUNT, INSTRUMENT_COUNT, &coefficientOrder${u})) {
    return ${s.UNDERIDENTIFIED}u;
  }

  var triangle: array<f32, ${e**2}>;
  var rightHandSide: array<f32, ${e}>;
  for (var row = 0u; row < COEFFICIENT_COUNT; row++) {
    rightHandSide[row] = equations[equationIndex(row, RESPONSE_COLUMN)];
    for (var column = row; column < COEFFICIENT_COUNT; column++) {
      triangle[row * COEFFICIENT_COUNT + column] =
        equations[equationIndex(row, INSTRUMENT_COUNT + column)];
    }
  }
  var factorization = factorDenseLU_${e}(&triangle, COEFFICIENT_COUNT, 0u, 0.0, 0.0);
  if (factorization.status != 0u ||
      !solveDenseLU_${e}(&triangle, &factorization, &rightHandSide)) {
    return ${s.NUMERICAL_FAILURE}u;
  }
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let originalColumn = coefficientOrder[column];
    coefficients[coefficientsOffset + originalColumn] =
      rightHandSide[column] / designNorms[originalColumn];
  }
  validity[validityOffset] = 1u;
  ${l?`
  var inverseRoot: array<f32, ${e**2}>;
  if (invertDenseLU_${e}(&triangle, &factorization, &inverseRoot)) {
    publishEntityCovariance(&inverseRoot, &coefficientOrder, &designNorms, &rightHandSide);
  }`:``}
  return ${s.OK}u;
}`}
`}var B=[`code`,`validity`],V=class{id;estimatedCommandNodeCount;props;entityCount;equationCount;coefficientCount;equationStride;constructor(t){let n=u(t,[`id`,`periodCount`,`predictorCount`,`instrumentCount`,`weights`,`response`,`predictors`,`instruments`,`output`]);this.id=n.id??`dynamic-spatial-panel-regression`;let l=this.id,p={id:l,contributor:`GPUDynamicSpatialPanelRegression`};e(l,!!n.weights&&typeof n.weights==`object`,`weights must contain the three packed CSR views`),e(l,!(`chunks`in n.weights),`weights must be one packed entity CSR`),e(l,!!n.output&&typeof n.output==`object`,`output must contain coefficients, rowCount and status views`);let{coefficients:h,rowCount:g,status:y,clusteredCovariance:x}=u(n.output,[`coefficients`,`rowCount`,`status`,`clusteredCovariance`]);e(l,!!y&&typeof y==`object`,`output.status must contain code and validity views`),e(l,x===void 0||typeof x==`object`&&!!x,`output.clusteredCovariance must be omitted or contain matrix and validity views`);let S=x===void 0?void 0:u(x,[`matrix`,`validity`]),C=Object.freeze({coefficients:h,rowCount:g,clusteredCovariance:S,status:d(l,y,B)}),w=v(n.weights);this.props=Object.freeze({...n,weights:w,output:C}),I(l,n);for(let[t,n]of Object.entries(w.status??{}))e(l,n===void 0||P.some(e=>e===t),`weights.status.${t} must be omitted; supported fields: ${P.join(`, `)}`);w.neighbors?.length===0?(o(w.offsets,[`uint32`],p,`weights.offsets`),a(l,`weights.offsets length`,w.offsets.length,2),o(w.neighbors,[`uint32`],p,`weights.neighbors`),o(w.weights,[`float32`],p,`weights.weights`),r(l,`weights.weights`,w.weights,0),w.distances&&(o(w.distances,[`float32`],p,`weights.distances`),r(l,`weights.distances`,w.distances,0)),w.status&&f(`${l} weights.status`,w.status),this.entityCount=w.offsets.length-1,w.information&&e(l,w.information.rowCount===this.entityCount,`weights.information.rowCount must equal ${this.entityCount}`)):this.entityCount=_(l,w),i(l,`weights.neighbors length`,w.neighbors.length,A);let T=this.entityCount*n.periodCount;i(l,`entityCount * periodCount`,T,512);for(let e of P){let t=w.status?.[e];t&&o(t,[`uint32`],p,`weights.status.${e}`)}e(l,!!n.predictors==n.predictorCount>0,`predictors must be supplied exactly when predictorCount is positive`),o(n.response,[`float32`],p,`response`),r(l,`response`,n.response,T),o(n.instruments,[`float32`],p,`instruments`),r(l,`instruments`,n.instruments,T*n.instrumentCount),n.predictors&&(o(n.predictors,[`float32`],p,`predictors`),r(l,`predictors`,n.predictors,T*n.predictorCount)),this.coefficientCount=n.predictorCount+2,o(C.coefficients,[`float32`],p,`output.coefficients`),r(l,`output.coefficients`,C.coefficients,this.coefficientCount),S&&(o(S.matrix,[`float32`],p,`output.clusteredCovariance.matrix`),r(l,`output.clusteredCovariance.matrix`,S.matrix,this.coefficientCount**2),o(S.validity,[`uint32`],p,`output.clusteredCovariance.validity`),r(l,`output.clusteredCovariance.validity`,S.validity,1));for(let[e,t]of Object.entries({"output.rowCount":C.rowCount,"output.status.code":C.status.code,"output.status.validity":C.status.validity}))o(t,[`uint32`],p,e),r(l,e,t,1);let E=this.getOutputViews();c(l,E,this.getInputViews()),m(l,E,{strictAlignedBindings:!0}),this.equationCount=this.entityCount*Math.max(0,n.periodCount-2),this.equationStride=this.coefficientCount+n.instrumentCount+2;let D=b(w);this.estimatedCommandNodeCount=(this.equationCount>0?2:1)+(D>0?D+1:0)+Number(!!(w.status?.count||w.status?.invalidCount)),s(l,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,props:i,entityCount:a,equationCount:o,coefficientCount:s}=this,{weights:c,predictors:u,instruments:d,response:f,output:m,instrumentCount:g,predictorCount:_}=i,v=this.getInputViews(),b=this.getOutputViews();n(r,e,[...Object.values(v),...Object.values(b)]),p(e,r,{...v,"weights.distances":void 0,"weights.neighbors":c.neighbors.length>0?c.neighbors:void 0,"weights.weights":c.weights.length>0?c.weights:void 0,...b});let x=m.clusteredCovariance,S=o*(this.equationStride+(x?2*s:0));S>0&&t(e.device,r,`first-difference equations`,S*Float32Array.BYTES_PER_ELEMENT,`reduce entityCount, periodCount or column counts`);let{nodes:C,loss:w}=y(e,r,c),T=w,{count:E,invalidCount:D}=c.status??{};if(E||D){T??=l(e,`${r}-weights-diagnostics`,`uint32`,1);let t=[{name:`loss`,view:T,type:`u32`,access:`read_write`}],n=[];w&&n.push(`loss[lossOffset] != 0u`),E&&(t.push({name:`retainedCount`,view:E,type:`u32`,access:`read`},{name:`offsets`,view:c.offsets,type:`u32`,access:`read`}),n.push(`retainedCount[retainedCountOffset] != offsets[offsetsOffset + ${a}u]`)),D&&(t.push({name:`invalidCount`,view:D,type:`u32`,access:`read`}),n.push(`invalidCount[invalidCountOffset] != 0u`)),C.push(h(e,{id:`${r}-check-weights-diagnostics`,operation:`GPUDynamicSpatialPanelRegression`,invocationCount:1,bindings:t,body:`loss[lossOffset] = select(0u, 1u, ${n.join(` || `)});`}))}let O=S>0?l(e,`${r}-equations`,`float32`,S):void 0;if(O){let t=[{name:`response`,view:f,type:`u32`,access:`read`},{name:`instruments`,view:d,type:`u32`,access:`read`},{name:`offsets`,view:c.offsets,type:`u32`,access:`read`},{name:`equations`,view:O,type:`f32`,access:`read_write`}];u&&t.push({name:`predictors`,view:u,type:`u32`,access:`read`}),c.neighbors.length>0&&t.push({name:`neighbors`,view:c.neighbors,type:`u32`,access:`read`},{name:`weights`,view:c.weights,type:`u32`,access:`read`}),T&&t.push({name:`weightsLoss`,view:T,type:`u32`,access:`read`}),C.push(h(e,{id:`${r}-assemble`,operation:`GPUDynamicSpatialPanelRegression`,variant:`first-difference-equations`,invocationCount:o,bindings:t,declarations:L(a,_,g,c.neighbors.length,!!x),body:`${T?`if (weightsLoss[weightsLossOffset] != 0u) { return; }`:``}
recordEquation(index);`}))}let k=[{name:`coefficients`,view:m.coefficients,type:`f32`,access:`read_write`},{name:`rowCount`,view:m.rowCount,type:`u32`,access:`read_write`},{name:`code`,view:m.status.code,type:`u32`,access:`read_write`},{name:`validity`,view:m.status.validity,type:`u32`,access:`read_write`}];return O&&k.push({name:`equations`,view:O,type:`f32`,access:`read_write`}),T&&k.push({name:`weightsLoss`,view:T,type:`u32`,access:`read`}),x&&k.push({name:`covariance`,view:x.matrix,type:`f32`,access:`read_write`},{name:`covarianceValidity`,view:x.validity,type:`u32`,access:`read_write`}),C.push(h(e,{id:`${r}-fit`,operation:`GPUDynamicSpatialPanelRegression`,variant:`first-difference-2sls`,invocationCount:1,workgroupSize:2,bindings:k,declarations:z(s,g,o,!!T,x?a:void 0),body:`publishFit();`})),C}getInputViews(){let{response:e,instruments:t,predictors:n,weights:r}=this.props;return{response:e,instruments:t,predictors:n,"weights.offsets":r.offsets,"weights.neighbors":r.neighbors,"weights.weights":r.weights,"weights.distances":r.distances,...Object.fromEntries(P.map(e=>[`weights.status.${e}`,r.status?.[e]]))}}getOutputViews(){let{output:e}=this.props;return{"output.coefficients":e.coefficients,"output.clusteredCovariance.matrix":e.clusteredCovariance?.matrix,"output.clusteredCovariance.validity":e.clusteredCovariance?.validity,"output.rowCount":e.rowCount,"output.status.code":e.status.code,"output.status.validity":e.status.validity}}},H=3,U=6,W=10,G=[.09,.24,.45,.81],K=[.55,.24,.96,.81],q=[0,40],J=[-4,4],Y=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,0,0,0],[0,0,0,1]],X={[F.INSUFFICIENT_PERIODS]:`Need three periods`,[F.RANK_DEFICIENT_INSTRUMENTS]:`Rank-deficient instruments`,[F.UNDERIDENTIFIED]:`Underidentified fit`,[F.INVALID_INPUT]:`Invalid panel data`,[F.INPUT_INCOMPLETE]:`Incomplete weights`,[F.NUMERICAL_FAILURE]:`Numerical failure`},Z=w({parameters:O,rebuildOn:[`periodCount`,`instrumentCount`],caption:`Synthetic three-entity panel. Move across the chart to change one instrument entry in the fourth period.`,createInputs:()=>({response:Float32Array.of(10,20,30,12,19,33,15,23,32,14,25,37),predictors:Float32Array.of(0,0,0,5,8,-2,5,9,0,7,6,1),instrumentEntry:0}),build(e,t,{periodCount:n,instrumentCount:r}){let i=n*H,a=e.upload(`response`,`float32`,t.response.subarray(0,i)),o=new Float32Array(i*r);for(let e=U;e<i;e++)o.set(Y[e-U].slice(0,r),e*r);let s=e.upload(`instruments`,`float32`,o),c=e.allocate(`coefficients`,`float32`,3),l=e.allocate(`row-count`,`uint32`,1),u=e.allocate(`code`,`uint32`,1);return e.graph.add(new V({periodCount:n,predictorCount:1,instrumentCount:r,weights:{offsets:e.upload(`offsets`,`uint32`,Uint32Array.of(0,1,2,2)).view,neighbors:e.upload(`neighbors`,`uint32`,Uint32Array.of(1,2)).view,weights:e.upload(`weights`,`float32`,Float32Array.of(2,.5)).view},response:a.view,predictors:e.upload(`predictors`,`float32`,t.predictors.subarray(0,i)).view,instruments:s.view,output:{coefficients:c.view,rowCount:l.view,status:{code:u.view,validity:e.allocate(`validity`,`uint32`,1).view}}})),{outputs:{response:a,coefficients:c,rows:l,code:u},update:()=>{if(i>W){let e=11*r-1;o[e]=t.instrumentEntry,s.write(o)}}}},interaction:{kind:`drag`,hint:`adjust instrument entry`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=i(n.code)?.[0],o=i(n.rows)?.[0];if(r.periodCount*H<=W)return{readout:X[a??-1]??`${o??`…`} equations`};let s=Math.round((2*e.unitX-1)*20)/20,c=s!==t.instrumentEntry;return t.instrumentEntry=s,{rerun:c,glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:X[a??-1]??`Instrument ${s.toFixed(2)} · ${o??`…`} equations`}}},draw({outputs:e,world:t}){let n=E({rectangle:D(t,G),y:{range:q,ticks:[0,20,40],title:`Observed response`}}),r=D(t,K),i=E({rectangle:r,y:{range:J,ticks:[-4,0,4],title:`Fitted coefficients`}});return[{layer:`text`,...T(n.grid,i.grid)},{layer:`chart`,kind:`bars`,context:!0,values:e.response,rectangle:G,range:q},{layer:`chart`,kind:`bars`,values:e.coefficients,rectangle:K,range:J,ramp:`diverging`},{layer:`text`,...T(T(n,i),k(r,[`Temporal lag`,`Spatial lag`,`Predictor`]))}]}});export{Z as default};