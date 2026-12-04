import{C as e,D as t,N as n,O as r,_ as i,i as a,j as o,v as s,w as c,x as l,y as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as d}from"./analysis-validation-error-CvcPbFHS.js";import{S as f,c as p,d as m,l as h}from"./raster-band-utils-CSuUYOxG.js";import{R as g}from"./dist-DkmyNt-b.js";import{t as _}from"./gpu-raster-DyQ7IG51.js";import{b as v}from"./spatial-context-DmS4L1rK.js";import{d as y,n as b,r as x}from"./construction-snapshot-DoJVhTks.js";import{a as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as C}from"./gpu-scan-DYqXBYCv.js";import{d as w,r as T,s as E,u as D}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as O}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{l as k,p as A,r as j}from"./wgsl-common-BKrfDSni.js";import{n as M}from"./uint64-wgsl-j3I60ZlC.js";import{n as ee}from"./raster-grid-metadata-DO6MhI3g.js";import{t as N}from"./gpu-raster-grid-Czdi1kaA.js";import{n as P}from"./define-run-CmSjKmXo.js";import{M as F,N as I}from"./pointer-overlay-BrluZLp7.js";import{Mc as L}from"./entry-preview-BpX85BBF.js";import{a as R}from"./gestures-1xRYRQUE.js";var z=`
struct TensorScaled {
  fraction: f32,
  exponent: i32,
}

// Decode subnormal inputs from their bits as well. The fraction calculation only uses normal
// numbers, and all nonzero results have 0.5 <= abs(fraction) < 1.
fn tensorScaled(value: f32) -> TensorScaled {
  let bits = bitcast<u32>(value);
  let biasedExponent = (bits >> 23u) & 255u;
  let fractionBits = bits & 0x7fffffu;
  if (biasedExponent == 0u) {
    if (fractionBits == 0u) { return TensorScaled(0.0, 0i); }
    let parts = frexp(f32(fractionBits));
    let fraction = select(parts.fract, -parts.fract, (bits >> 31u) != 0u);
    return TensorScaled(fraction, parts.exp - 149i);
  }
  return TensorScaled(bitcast<f32>((bits & 0x807fffffu) | 0x3f000000u),
    i32(biasedExponent) - 126i);
}

fn tensorNegate(value: TensorScaled) -> TensorScaled {
  return TensorScaled(-value.fraction, value.exponent);
}

fn tensorMultiply(first: TensorScaled, second: TensorScaled) -> TensorScaled {
  let result = tensorScaled(first.fraction * second.fraction);
  return TensorScaled(result.fraction, result.exponent + first.exponent + second.exponent);
}

fn tensorAdd(first: TensorScaled, second: TensorScaled) -> TensorScaled {
  if (first.fraction == 0.0) { return second; }
  if (second.fraction == 0.0) { return first; }
  let exponent = max(first.exponent, second.exponent);
  // A fraction more than 26 bits away cannot affect cancellation or change a normal f32 sum
  // by an ulp. Bound ldexp's arguments independently of the input exponent range.
  let firstShift = first.exponent - exponent;
  let secondShift = second.exponent - exponent;
  if (firstShift < -26i) { return second; }
  if (secondShift < -26i) { return first; }
  let result = tensorScaled(ldexp(first.fraction, firstShift) + ldexp(second.fraction, secondShift));
  return TensorScaled(result.fraction, result.exponent + exponent);
}

fn tensorDivide(first: TensorScaled, second: TensorScaled) -> TensorScaled {
  let result = tensorScaled(first.fraction / second.fraction);
  return TensorScaled(result.fraction, result.exponent + first.exponent - second.exponent);
}

fn tensorFitsFloat32(value: TensorScaled) -> bool {
  return value.fraction == 0.0 || value.exponent <= 128i;
}

// Call only after tensorFitsFloat32. Encode normal values without an intermediate 2^exponent,
// which can be outside float32 range even when the final value is finite.
fn tensorToFloat32(value: TensorScaled) -> f32 {
  if (value.fraction == 0.0 || value.exponent < -149i) { return 0.0; }
  if (value.exponent >= -125i) {
    let signAndFraction = bitcast<u32>(value.fraction) & 0x807fffffu;
    return bitcast<f32>(signAndFraction | (u32(value.exponent + 126i) << 23u));
  }
  return ldexp(value.fraction, value.exponent);
}
`;function B(e,t,n,r,i){let a=i===`horizontal`;return{declarations:`
${a?``:z}
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const RADIUS: i32 = ${n.length-1}i;
const WEIGHTS = array<f32, ${n.length}>(${n.map(D).join(`, `)});

fn extendCoordinate(coordinate: i32, extent: i32) -> u32 {
  ${r===`nearest`?`return u32(clamp(coordinate, 0i, extent - 1i));`:`let period = 2i * extent;
  let folded = ((coordinate % period) + period) % period;
  return u32(min(folded, period - 1i - folded));`}
}
${a?``:`
// The horizontal pass leaves headroom for both bounded sums. Restore the factor of two
// together with the division by the surviving weight, then check the final output range.
fn finishTensorIntegration(term: f32, weight: TensorScaled) -> TensorScaled {
  let result = tensorDivide(tensorScaled(term), weight);
  return TensorScaled(result.fraction, result.exponent + 1i);
}
`}`,body:`
  let row = index / WIDTH;
  let column = index % WIDTH;
  var weightedTerms = vec4<f32>(0.0);
  var productOverflow = false;
  for (var offset = -RADIUS; offset <= RADIUS; offset += 1i) {
    ${a?`let neighbor = row * WIDTH + extendCoordinate(i32(column) + offset, i32(WIDTH));`:`let neighbor = extendCoordinate(i32(row) + offset, i32(HEIGHT)) * WIDTH + column;`}
    let word = sourceTermsOffset + 4u * neighbor;
    let weight = WEIGHTS[u32(abs(offset))];
    let sourceWeight = sourceTerms[word + 3u];
    if (sourceWeight < 0.0) {
      productOverflow = productOverflow || weight > 0.0;
      continue;
    }
    let spatialTerms = vec3<f32>(sourceTerms[word], sourceTerms[word + 1u], sourceTerms[word + 2u]);
    weightedTerms += weight *
      vec4<f32>(${a?`0.5 * spatialTerms`:`spatialTerms`}, sourceWeight);
  }
  ${a?`if (productOverflow) { weightedTerms.w = -1.0; }`:`let centerWeight = products[productsOffset + 4u * index + 3u];
  var tensorResult = vec4<f32>(0.0);
  if (!productOverflow && centerWeight > 0.0 && weightedTerms.w > 0.0) {
    let weight = tensorScaled(weightedTerms.w);
    let squaredX = finishTensorIntegration(weightedTerms.x, weight);
    let crossProduct = finishTensorIntegration(weightedTerms.y, weight);
    let squaredY = finishTensorIntegration(weightedTerms.z, weight);
    if (tensorFitsFloat32(squaredX) && tensorFitsFloat32(crossProduct) && tensorFitsFloat32(squaredY)) {
      tensorResult = vec4<f32>(tensorToFloat32(squaredX), tensorToFloat32(crossProduct),
        tensorToFloat32(squaredY), 1.0);
    }
  }
  weightedTerms = tensorResult;`}
  let word = destinationTermsOffset + 4u * index;
  destinationTerms[word] = weightedTerms.x;
  destinationTerms[word + 1u] = weightedTerms.y;
  destinationTerms[word + 2u] = weightedTerms.z;
  destinationTerms[word + 3u] = weightedTerms.w;`}}var V=`
${A}
${j}
${O}
${k}
${z}
override INTEGRATION_RADIUS: u32;

fn tensorHarrisDeterminant(cellTensor: vec3<f32>) -> TensorScaled {
  // Keep the exponents separate: the products can differ by more than the float32 range.
  let diagonal = tensorMultiply(tensorScaled(cellTensor.x), tensorScaled(cellTensor.z));
  let crossSquared = tensorMultiply(tensorScaled(cellTensor.y), tensorScaled(cellTensor.y));
  let determinant = tensorAdd(diagonal, tensorNegate(crossSquared));
  // Each coefficient accumulates at most two passes of N taps, with a margin of eight
  // roundings for product formation and normalization. Weighted |xy| is bounded by
  // sqrt(Axx * Ayy) by Cauchy–Schwarz. Each determinant product uses two coefficients.
  // Eight times the per-coefficient bound covers both products and the final subtraction.
  let tapCount = 2u * INTEGRATION_RADIUS + 1u;
  let relativeRoundoff = 8.0 * f32(2u * tapCount + 8u) * 0x1p-24;
  let roundoff = tensorMultiply(diagonal, tensorScaled(relativeRoundoff));
  let negativeMagnitude = TensorScaled(-abs(determinant.fraction), determinant.exponent);
  if (tensorAdd(roundoff, negativeMagnitude).fraction >= 0.0) {
    return TensorScaled(0.0, 0i);
  }
  return determinant;
}
`,H=`
  let sourceWord = integratedOffset + 4u * index;
  var cellTensor = vec3<f32>(integrated[sourceWord], integrated[sourceWord + 1u],
    integrated[sourceWord + 2u]);
  let harrisK = parameters[parametersOffset + 4u];
  var usable = integrated[sourceWord + 3u] > 0.0 &&
    isFiniteValue(cellTensor.x) && isFiniteValue(cellTensor.y) && isFiniteValue(cellTensor.z) &&
    isFiniteValue(harrisK) && harrisK >= 0.0 && harrisK <= 1.0;
  var largest = 0.0;
  var smallest = 0.0;
  var cellCoherence = 0.0;
  var angle = 0.0;
  var harris = 0.0;
  let scale = max(cellTensor.x, cellTensor.z);
  if (usable && scale > 0.0) {
    let normalized = cellTensor / scale;
    let difference = normalized.x - normalized.z;
    let twiceCross = 2.0 * normalized.y;
    let gap = length(vec2<f32>(difference, twiceCross));
    let trace = tensorAdd(tensorScaled(cellTensor.x), tensorScaled(cellTensor.z));
    var largestScaled = trace;
    var determinant = TensorScaled(0.0, 0i);
    cellCoherence = 1.0;
    if (INTEGRATION_RADIUS != 0u) {
      let normalizedTrace = normalized.x + normalized.z;
      largestScaled = tensorScaled(scale);
      if (cellTensor.y != 0.0) {
        largestScaled = tensorMultiply(tensorScaled(0.5 * (normalizedTrace + gap)), largestScaled);
      }
      smallest = max(0.0, getSmallestSymmetricEigen2(cellTensor.x, cellTensor.y, cellTensor.z).value);
      cellCoherence = clamp(gap / normalizedTrace, 0.0, 1.0);
      determinant = tensorHarrisDeterminant(cellTensor);
    }
    if (difference != 0.0 || twiceCross != 0.0) {
      angle = select(0.5 * guardedAtan2(twiceCross, difference), 1.5707963267948966,
        twiceCross == 0.0 && difference < 0.0);
    }
    let penalty = tensorMultiply(tensorScaled(harrisK), tensorMultiply(trace, trace));
    let response = tensorAdd(determinant, tensorNegate(penalty));
    usable = tensorFitsFloat32(largestScaled) && tensorFitsFloat32(response);
    if (usable) {
      largest = tensorToFloat32(largestScaled);
      harris = tensorToFloat32(response);
    }
  }
  if (!usable) {
    let missing = getNaN();
    cellTensor = vec3<f32>(missing);
    largest = missing;
    smallest = missing;
    cellCoherence = missing;
    angle = missing;
    harris = missing;
  }
  let tensorWord = tensorOffset + 3u * index;
  tensor[tensorWord] = cellTensor.x;
  tensor[tensorWord + 1u] = cellTensor.y;
  tensor[tensorWord + 2u] = cellTensor.z;
  eigenvalues[eigenvaluesOffset + 2u * index] = largest;
  eigenvalues[eigenvaluesOffset + 2u * index + 1u] = smallest;
  coherence[coherenceOffset + index] = cellCoherence;
  orientation[orientationOffset + index] = angle;
  harrisResponse[harrisResponseOffset + index] = harris;
  validity[validityOffset + index] = u32(usable);`;function U(e,t,n,r){return{declarations:`
${A}
const WIDTH: i32 = ${e}i;
const HEIGHT: i32 = ${t}i;
const SUPPRESSION_RADIUS: i32 = ${n}i;

fn readResponse(cell: u32) -> f32 {
  return responses[responsesOffset + ${r===`harris`?`cell`:`2u * cell + 1u`}];
}`,body:`
  flags[flagsOffset + index] = 0u;
  let threshold = parameters[parametersOffset + 5u];
  if (validity[validityOffset + index] == 0u || !isFiniteValue(threshold)) { return; }
  let response = readResponse(index);
  if (!(response > threshold)) { return; }
  let row = i32(index / u32(WIDTH));
  let column = i32(index % u32(WIDTH));
  for (var rowOffset = -SUPPRESSION_RADIUS; rowOffset <= SUPPRESSION_RADIUS; rowOffset += 1i) {
    let neighborRow = row + rowOffset;
    if (neighborRow < 0i || neighborRow >= HEIGHT) { continue; }
    for (var columnOffset = -SUPPRESSION_RADIUS; columnOffset <= SUPPRESSION_RADIUS; columnOffset += 1i) {
      let neighborColumn = column + columnOffset;
      if (neighborColumn < 0i || neighborColumn >= WIDTH) { continue; }
      let neighbor = u32(neighborRow) * u32(WIDTH) + u32(neighborColumn);
      if (validity[validityOffset + neighbor] == 0u) { continue; }
      let neighborResponse = readResponse(neighbor);
      if (neighborResponse > response || (neighborResponse == response && neighbor < index)) { return; }
    }
  }
  flags[flagsOffset + index] = 1u;`}}var W=`
${M}

fn basisFactor(value: u32) -> vec3<u32> {
  let exponent = (value >> 23u) & 255u;
  let significand = (value & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return vec3<u32>(0u); }
  let trailing = countTrailingZeros(significand);
  // Normalize each factor to an odd significand. Then equal products must have equal
  // sign and exponent even when their unscaled values are outside the float32 range.
  return vec3<u32>(significand >> trailing, max(exponent, 1u) + trailing, value >> 31u);
}

fn isTensorBasisUsable(matrix: vec4<u32>) -> bool {
  if (any(((matrix >> vec4<u32>(23u)) & vec4<u32>(255u)) == vec4<u32>(255u))) {
    return false;
  }
  let first = basisFactor(matrix.x);
  let second = basisFactor(matrix.y);
  let third = basisFactor(matrix.z);
  let fourth = basisFactor(matrix.w);
  let diagonalZero = first.x == 0u || fourth.x == 0u;
  let offDiagonalZero = second.x == 0u || third.x == 0u;
  if (diagonalZero || offDiagonalZero) { return diagonalZero != offDiagonalZero; }
  if ((first.z ^ fourth.z) != (second.z ^ third.z) || first.y + fourth.y != second.y + third.y) {
    return true;
  }
  return any(multiplyUint32Wide(first.x, fourth.x) != multiplyUint32Wide(second.x, third.x));
}
`;function G(e,t,n,r,i,a,o){let s={float32:`f32`,sint32:`i32`,uint32:`u32`}[n],c=n===`float32`?r===void 0||Number.isNaN(r)?void 0:D(r):r===void 0?void 0:n===`sint32`?`bitcast<i32>(${r>>>0}u)`:`${r}u`,l=[a?`inputValidity[inputValidityOffset + cell] != 0u`:``,n===`float32`?`isFiniteValue(value)`:``,c===void 0?``:`value != ${c}`].filter(Boolean);return{declarations:`
${A}
${M}
${z}
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const BAND_SCALE: f32 = ${D(i)};
const SOBEL: bool = ${o};

struct TensorDerivative {
  gradient: TensorScaled,
  usable: bool,
}

fn tensorSourceCell(coordinate: vec2<i32>) -> u32 {
  // Nearest and half-sample reflection coincide for the one-pixel derivative halo.
  let clipped = clamp(coordinate, vec2<i32>(0i), vec2<i32>(i32(WIDTH) - 1i, i32(HEIGHT) - 1i));
  return u32(clipped.y) * WIDTH + u32(clipped.x);
}

fn tensorSourceValid(cell: u32, value: ${s}) -> bool {
  return ${l.length?l.join(` && `):`true`};
}

fn tensorRawDifference(forward: ${s}, backward: ${s}) -> TensorScaled {
  ${n===`float32`?`return tensorAdd(tensorScaled(forward), tensorNegate(tensorScaled(backward)));`:`// Subtract ordered native words before either input is converted to float.
  let forwardKey = ${n===`sint32`?`bitcast<u32>(forward) ^ 0x80000000u`:`forward`};
  let backwardKey = ${n===`sint32`?`bitcast<u32>(backward) ^ 0x80000000u`:`backward`};
  let magnitude = f32(max(forwardKey, backwardKey) - min(forwardKey, backwardKey));
  return tensorScaled(select(-magnitude, magnitude, forwardKey >= backwardKey));`}
}

fn tensorPairedDifference(coordinate: vec2<i32>, direction: vec2<i32>) -> TensorDerivative {
  let forward = tensorSourceCell(coordinate + direction);
  let backward = tensorSourceCell(coordinate - direction);
  let forwardValue = source[sourceOffset + forward];
  let backwardValue = source[sourceOffset + backward];
  if (!tensorSourceValid(forward, forwardValue) || !tensorSourceValid(backward, backwardValue)) {
    return TensorDerivative(TensorScaled(0.0, 0i), false);
  }
  return TensorDerivative(tensorRawDifference(forwardValue, backwardValue), true);
}

fn tensorSobelSum(first: TensorScaled, second: TensorScaled, third: TensorScaled) -> TensorScaled {
  let sum = tensorAdd(first, second);
  if (first.fraction == 0.0 || second.fraction == 0.0) {
    return tensorAdd(sum, third);
  }
  var larger = first;
  var smaller = second;
  if (second.exponent > first.exponent ||
      (second.exponent == first.exponent && abs(second.fraction) > abs(first.fraction))) {
    larger = second;
    smaller = first;
  }
  // FastTwoSum in the scaled representation. A later cancellation can expose the low addend.
  let residual = tensorAdd(tensorAdd(larger, tensorNegate(sum)), smaller);
  return tensorAdd(tensorAdd(sum, third), residual);
}

fn tensorDerivative(coordinate: vec2<i32>, direction: vec2<i32>) -> TensorDerivative {
  var center = tensorPairedDifference(coordinate, direction);
  if (!SOBEL) {
    center.gradient.exponent -= 1i;
    return center;
  }
  let transverse = direction.yx;
  let first = tensorPairedDifference(coordinate - transverse, direction);
  let last = tensorPairedDifference(coordinate + transverse, direction);
  center.gradient.exponent += 1i;
  return TensorDerivative(tensorSobelSum(first.gradient, center.gradient, last.gradient),
    first.usable && center.usable && last.usable);
}

fn tensorSignificand(fraction: f32) -> u32 {
  return (bitcast<u32>(fraction) & 0x7fffffu) | 0x800000u;
}

fn tensorAffineDot(
  column: TensorScaled, row: TensorScaled, columnFactor: TensorScaled, rowFactor: TensorScaled
) -> TensorScaled {
  let columnNegative = (column.fraction < 0.0) != (columnFactor.fraction < 0.0);
  let rowNegative = (row.fraction < 0.0) != (rowFactor.fraction < 0.0);
  let columnExponent = column.exponent + columnFactor.exponent;
  let rowExponent = row.exponent + rowFactor.exponent;
  if (columnNegative == rowNegative || abs(columnExponent - rowExponent) > 2i ||
      column.fraction == 0.0 || row.fraction == 0.0 ||
      columnFactor.fraction == 0.0 || rowFactor.fraction == 0.0) {
    return tensorAdd(tensorMultiply(columnFactor, column), tensorMultiply(rowFactor, row));
  }
  // Close opposing products can cancel all 24 rounded bits. Align their exact 48-bit
  // significands before taking the difference, then convert the surviving magnitude.
  let exponent = min(columnExponent, rowExponent);
  let columnProduct = shiftLeftUint64(
    multiplyUint32Wide(tensorSignificand(column.fraction), tensorSignificand(columnFactor.fraction)),
    u32(columnExponent - exponent));
  let rowProduct = shiftLeftUint64(
    multiplyUint32Wide(tensorSignificand(row.fraction), tensorSignificand(rowFactor.fraction)),
    u32(rowExponent - exponent));
  var magnitude = columnProduct;
  var subtrahend = rowProduct;
  var negative = columnNegative;
  if (isLessUint64(columnProduct, rowProduct)) {
    magnitude = rowProduct;
    subtrahend = columnProduct;
    negative = rowNegative;
  }
  let difference = uint64ToFloat(subtractUint64(magnitude, subtrahend));
  let result = tensorScaled(select(difference, -difference, negative));
  return TensorScaled(result.fraction, result.exponent + exponent - 48i);
}

fn tensorWorldDerivative(column: TensorScaled, row: TensorScaled, word: u32) -> TensorScaled {
  let columnFactor = tensorScaled(parameters[word]);
  let rowFactor = tensorScaled(parameters[word + 1u]);
  return tensorMultiply(tensorScaled(BAND_SCALE), tensorAffineDot(column, row, columnFactor, rowFactor));
}
`,body:`
  var terms = vec4<f32>(0.0);
  if (basisValidity[basisValidityOffset] != 0u && tensorSourceValid(index, source[sourceOffset + index])) {
    let coordinate = vec2<i32>(i32(index % WIDTH), i32(index / WIDTH));
    let column = tensorDerivative(coordinate, vec2<i32>(1i, 0i));
    let row = tensorDerivative(coordinate, vec2<i32>(0i, 1i));
    if (column.usable && row.usable) {
      let worldX = tensorWorldDerivative(column.gradient, row.gradient, parametersOffset);
      let worldY = tensorWorldDerivative(column.gradient, row.gradient, parametersOffset + 2u);
      let squaredX = tensorMultiply(worldX, worldX);
      let crossProduct = tensorMultiply(worldX, worldY);
      let squaredY = tensorMultiply(worldY, worldY);
      if (tensorFitsFloat32(squaredX) && tensorFitsFloat32(crossProduct) && tensorFitsFloat32(squaredY)) {
        terms = vec4<f32>(tensorToFloat32(squaredX), tensorToFloat32(crossProduct),
          tensorToFloat32(squaredY), 1.0);
      } else {
        // A negative weight reports overflow. Zero weight is reserved for missing gradients.
        terms.w = -1.0;
      }
    }
  }
  let word = productsOffset + 4u * index;
  products[word] = terms.x;
  products[word + 1u] = terms.y;
  products[word + 2u] = terms.z;
  products[word + 3u] = terms.w;`}}var K=`GPURasterStructureTensor`;function q(e,t,n,r,i){let{grid:o,input:s,parameters:c,output:l,gradientOperator:u,boundaryMode:d}=n,{width:p,height:m}=o,h=[],g,_=s.validity;if(s.storage.kind===`texture`){let n=y(e,`${t}-raw-values`,s.format,i),r=y(e,`${t}-raw-validity`,`uint32`,i),o=new f({id:`${t}-gather-native`,input:s,output:n,outputValidity:r,applyCalibration:!1});h.push(...a(e,()=>o.addToGraph(e))),g=n,_=r}else g=s.storage.values;let v=y(e,`${t}-basis-buffer`,`uint32`,1),b=y(e,`${t}-products-buffer`,`float32x4`,i);h.push(E(e,{id:`${t}-validate-basis`,operation:K,invocationCount:1,bindings:[{name:`basisWords`,view:c,type:`u32`,access:`read`},w(`basisValidity`,v,`read_write`)],declarations:W,body:`
    let word = basisWordsOffset;
    let matrix = vec4<u32>(basisWords[word], basisWords[word + 1u],
      basisWords[word + 2u], basisWords[word + 3u]);
    basisValidity[basisValidityOffset] = u32(isTensorBasisUsable(matrix));`}),E(e,{id:`${t}-products`,operation:K,invocationCount:i,bindings:[w(`source`,g),..._?[w(`inputValidity`,_)]:[],w(`parameters`,c),w(`basisValidity`,v),w(`products`,b,`read_write`)],...G(p,m,s.format,s.noDataValue,s.scale??1,_!==void 0,u===`sobel`)}));let x=b;if(r.length>1){let n=y(e,`${t}-horizontal-buffer`,`float32x4`,i);x=y(e,`${t}-integrated-buffer`,`float32x4`,i);for(let[a,o,s]of[[`horizontal`,b,n],[`vertical`,n,x]])h.push(E(e,{id:`${t}-integrate-${a}`,operation:K,invocationCount:i,bindings:[w(`sourceTerms`,o),w(`destinationTerms`,s,`read_write`),...a===`vertical`?[w(`products`,b)]:[]],...B(p,m,r,d,a)}))}return h.push(E(e,{id:`${t}-metrics`,operation:K,invocationCount:i,bindings:[w(`integrated`,x),w(`parameters`,c),w(`tensor`,l.tensor,`read_write`),w(`eigenvalues`,l.eigenvalues,`read_write`),w(`coherence`,l.coherence,`read_write`),w(`orientation`,l.orientation,`read_write`),w(`harrisResponse`,l.harrisResponse,`read_write`),w(`validity`,l.validity,`read_write`)],declarations:V,constants:{INTEGRATION_RADIUS:r.length-1},body:H})),l.corners&&h.push(...J(e,t,n,i,l.corners)),h}function J(e,t,{grid:n,parameters:r,output:i,cornerSuppressionRadius:a,cornerResponse:o},s,c){let l=y(e,`${t}-corner-flags`,`uint32`,s),u=y(e,`${t}-corner-prefix`,`uint32`,s),d=o===`harris`?i.harrisResponse:i.eigenvalues,f=[E(e,{id:`${t}-mark-corners`,operation:K,invocationCount:s,bindings:[w(`validity`,i.validity),w(`parameters`,r),w(`responses`,d),w(`flags`,l,`read_write`)],...U(n.width,n.height,a,o)}),...new C({id:`${t}-scan-corners`,input:l,output:u,mode:`inclusive`}).getCommandNodes(e)];c.ids.length>0&&f.push(E(e,{id:`${t}-scatter-corners`,operation:K,invocationCount:s,bindings:[w(`flags`,l),w(`prefix`,u),w(`ids`,c.ids,`read_write`)],declarations:`override CORNER_CAPACITY: u32;`,constants:{CORNER_CAPACITY:c.ids.length},body:`
  if (flags[flagsOffset + index] != 0u) {
    let destination = prefix[prefixOffset + index] - 1u;
    if (destination < CORNER_CAPACITY) { ids[idsOffset + destination] = index; }
  }`}));let p=e.createDataView(u.buffer,{format:`uint32`,length:1,byteOffset:u.byteOffset+(s-1)*4});return f.push(T(e,{id:`${t}-publish-corners`,operation:K,requiredCount:p,output:c})),f}var Y=65535,X=2**30;function Z(e,t){let[n,r,,i,a]=t.affine,o=n*a-r*i;d(e,Number.isFinite(o)&&o!==0,`grid.affine must have a finite, nonzero determinant`);let s=[a,-i,-r,n].map(e=>Math.fround(e/o)),[c,l,u,f]=s;return d(e,s.every(Number.isFinite)&&c*f-l*u!==0,`grid.affine inverse transpose must remain finite and nonsingular in float32`),s}function te(e,t,n=new Float32Array(6)){let r=`GPURasterStructureTensor`,i=e.harrisK??.05,a=e.minimumResponse??0;return h(r,n,6),l(r,`harrisK`,i,0,1),l(r,`minimumResponse`,a),n.set(Z(r,t)),n[4]=i,n[5]=a,n}function ne(e,t){i(e,`grid.width`,t.width,1,Y),i(e,`grid.height`,t.height,1,Y);let n=t.width*t.height;return r(e,`grid cell count`,n,X),n}function re(e){let t=Math.floor(4*e+.5),n=Array.from({length:t+1},(t,n)=>n===0?1:Math.exp(-.5*(n/e)**2)),r=2*n.reduce((e,t)=>e+t,0)-1;return n.map(e=>e/r)}var ie=class{id;estimatedCommandNodeCount;props;weights;cellCount;bindingViews;constructor(e){let t=b(e,[`id`,`input`,`grid`,`spatialContext`,`cellSizeMode`,`gradientOperator`,`integrationSigma`,`boundaryMode`,`cornerSuppressionRadius`,`cornerResponse`,`parameters`,`output`]),r=t.id??`GPURasterStructureTensor`,a=ee(t.grid),f=Object.freeze(p(t.input)),m=b(t.output,[`tensor`,`eigenvalues`,`coherence`,`orientation`,`harrisResponse`,`validity`,`corners`]),h=m.corners&&b(m.corners,[`ids`,`status`]);h&&d(r,h.status!==null&&typeof h.status==`object`,`output.corners.status must contain count, requiredCount and overflow uint32 views`);let y=Object.freeze({...m,corners:h&&Object.freeze({ids:h.ids,status:x(r,h.status,[`count`,`requiredCount`,`overflow`],`output.corners.status`)})}),S=ne(r,a),C=v(r,t.spatialContext),w=t.cellSizeMode??`uniform`,T=t.gradientOperator??`sobel`,E=t.integrationSigma??1,D=t.boundaryMode??`reflect`,O=t.cornerSuppressionRadius??1,k=t.cornerResponse??`harris`;d(r,w===`uniform`,`cellSizeMode must be uniform`),d(r,T===`sobel`||T===`central-difference`,`gradientOperator must be sobel or central-difference`),d(r,Number.isFinite(E)&&E>=0&&E<=8,`integrationSigma must be in [0, 8]`),d(r,D===`nearest`||D===`reflect`,`boundaryMode must be nearest or reflect`),i(r,`cornerSuppressionRadius`,O,0,8),d(r,k===`harris`||k===`shi-tomasi`,`cornerResponse must be harris or shi-tomasi`),Z(r,a),new _({id:`${r} input`,metadata:a,bands:[f]}),f.scale!==void 0&&l(r,`input.scale`,f.scale),f.offset!==void 0&&l(r,`input.offset`,f.offset),f.storage.kind===`texture`&&d(r,(f.storage.view.texture.usage&g.SAMPLE)!==0,`input.storage.view.texture.usage must include Texture.SAMPLE`);let A=t.parameters;o(A,[`float32`],`${r} parameters`),n(r,`parameters`,A,6);let j=[[`output.tensor`,y.tensor,`float32x3`],[`output.eigenvalues`,y.eigenvalues,`float32x2`],[`output.coherence`,y.coherence,`float32`],[`output.orientation`,y.orientation,`float32`],[`output.harrisResponse`,y.harrisResponse,`float32`],[`output.validity`,y.validity,`uint32`]].map(([e,t,i])=>(o(t,[i],`${r} ${e}`),n(r,e,t,S),[e,t]));if(y.corners){let{ids:e,status:t}=y.corners;u(r,y.corners,`output.corners`),n(r,`output.corners.status.requiredCount`,t.requiredCount,1),i(r,`output.corners.ids.length`,e.length,0,S),j.push([`output.corners.ids`,e],[`output.corners.status.count`,t.count],[`output.corners.status.requiredCount`,t.requiredCount],[`output.corners.status.overflow`,t.overflow])}let M={"input.storage.values":f.storage.kind===`buffer`?f.storage.values:void 0,"input.validity":f.validity,parameters:A};c(r,Object.fromEntries(j),M);for(let[e,[t,n]]of j.entries())c(r,{[t]:n},Object.fromEntries(j.slice(e+1)));this.id=r,this.props=Object.freeze({...t,input:f,grid:a,spatialContext:C,cellSizeMode:w,gradientOperator:T,integrationSigma:E,boundaryMode:D,cornerSuppressionRadius:O,cornerResponse:k,output:y}),this.weights=re(E),this.cellCount=S,this.bindingViews={...M,...Object.fromEntries(j.filter(([,e])=>e.length>0))},this.estimatedCommandNodeCount=+(f.storage.kind===`texture`)+(this.weights.length>1?5:3)+(y.corners?10:0),s(r,this.estimatedCommandNodeCount)}getCommandNodes(n){let{id:i,props:a,cellCount:o}=this;m(i,n,a.input,[]),t(i,n,[a.output.corners?.ids]);let s=o*4*Float32Array.BYTES_PER_ELEMENT;return e(n.device,i,`grid tensor scratch`,s,`reduce grid.width or grid.height`),r(i,`grid tensor scratch byteLength`,s,n.device.limits.maxBufferSize),S(n,i,this.bindingViews),q(n,i,a,this.weights,o)}},Q={columns:65,rows:41},$=Q.columns*Q.rows,ae=P({parameters:L,rebuildOn:[`integrationSigma`],caption:`Harris response at synthetic checkerboard junctions. Probe the local gradient axis.`,createInputs({world:e}){let t=new Float32Array(2*$);return{values:Float32Array.from({length:$},(n,r)=>{let i=r%Q.columns,a=Math.floor(r/Q.columns);return t.set(R(Q,e,i,a),r*2),Math.sign(i-16)*Math.sign(i-32)*Math.sign(i-48)*(Math.sign(a-10)*Math.sign(a-20)*Math.sign(a-30))}),centers:I(t),probeCell:-1}},build(e,t,n){let r=N({width:Q.columns,height:Q.rows,origin:[0,Q.rows]}),i=e.upload(`input`,`float32`,t.values),a=e.allocate(`settings`,`float32`,6),o=e.allocate(`tensor`,`float32x3`,$),s=e.allocate(`eigenvalues`,`float32x2`,$),c=e.allocate(`coherence`,`float32`,$),l=e.allocate(`orientation`,`float32`,$),u=e.allocate(`harris-response`,`float32`,$),d=e.allocate(`validity`,`uint32`,$);return e.graph.add(new ie({grid:r,input:{id:`checkerboard`,format:`float32`,storage:{kind:`buffer`,values:i.view}},integrationSigma:n.integrationSigma,parameters:a.view,output:{tensor:o.view,eigenvalues:s.view,coherence:c.view,orientation:l.view,harrisResponse:u.view,validity:d.view}})),{outputs:{input:i,harrisResponse:u,orientation:l,coherence:c},update:e=>a.write(te({harrisK:e.harrisK},r))}},interaction:{kind:`probe`,hint:`probe gradient axis`,rest:[35.5/Q.columns,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=F(t.centers,e.x,e.y,t.probeCell);t.probeCell=a;let o=R(Q,r,a%Q.columns,Math.floor(a/Q.columns)),s=i(n.orientation)?.[a],c=i(n.coherence)?.[a];if(s===void 0||c===void 0)return{glyphs:[{shape:`crosshair`,at:o}],readout:`Reading tensor…`};if(!Number.isFinite(s)||!Number.isFinite(c))return{glyphs:[{shape:`crosshair`,at:o}],readout:`Invalid tensor`};if(c<.01)return{glyphs:[{shape:`dot`,at:o}],readout:`Coherence ${c.toFixed(2)} · no clear axis`};let l=2*Math.cos(s)*r.width/Q.columns,u=2*Math.sin(s)*r.height/Q.rows;return{glyphs:[{shape:`line`,from:[o[0]-l,o[1]-u],to:[o[0]+l,o[1]+u]}],readout:`Axis ${Math.round(s*180/Math.PI)}° · coherence ${c.toFixed(2)}`}}},draw:({outputs:e})=>[{...Q,layer:`raster`,context:!0,values:e.input,range:[-1,1],ramp:`grey`},{...Q,layer:`raster`,values:e.harrisResponse,range:[-100,100],ramp:`diverging`,alpha:.88}]});export{ae as default};