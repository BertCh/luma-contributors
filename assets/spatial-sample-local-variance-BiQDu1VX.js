import{b as e,s as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./spatial-output-validation-j0DABPkV.js";import{n as f}from"./point-process-utils-BGEM_7jZ.js";import{C as p,s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as h}from"./dense-solve-wgsl-TACaV1qx.js";import{t as g}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{p as _}from"./wgsl-common-BKrfDSni.js";import{n as v}from"./define-run-CmSjKmXo.js";import{n as y,o as b}from"./text-fVlFSh6m.js";import{Rp as x}from"./entry-preview-BpX85BBF.js";var S=2**-17,C=`GPUSpatialSampleLocalVariance`;function w(e,t,r){let i=r.positions.length,a=i*i,o=n(e,`${t}-squared-distances`,`float32x4`,a),s=n(e,`${t}-nearest`,`uint32`,i),c=n(e,`${t}-neighborhoods`,`uint32`,i+Number(r.parameters!==void 0)),l=n(e,`${t}-prior-weights`,`float32`,a),u=`
const SITE_COUNT = ${i}u;
fn readPoint(row: u32) -> vec2f {
  let start = positionsOffset + 2u * row;
  return vec2f(positions[start], positions[start + 1u]);
}
fn isFinitePoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y);
}`,d=`
// Minimum positive normal f32, avoiding subnormal input and a nonportable reciprocal.
fn isUsableProbability(probability: f32) -> bool {
  return isFiniteValue(probability) && probability >= 1.17549435e-38 && probability <= 1.0;
}`,f=`
const SITE_COUNT = ${i}u;
fn siteBit(row: u32) -> u32 { return 1u << row; }
fn isNearer(center: u32, first: u32, second: u32) -> bool {
  if (second == SITE_COUNT || first == center) { return true; }
  if (second == center) { return false; }
  let firstOffset = distancesOffset + 4u * (center * SITE_COUNT + first);
  let secondOffset = distancesOffset + 4u * (center * SITE_COUNT + second);
  let firstExponent = distances[firstOffset];
  let secondExponent = distances[secondOffset];
  let firstSignificand = distances[firstOffset + 1u];
  let secondSignificand = distances[secondOffset + 1u];
  let firstTail = distances[firstOffset + 2u];
  let secondTail = distances[secondOffset + 2u];
  return firstExponent < secondExponent ||
    (firstExponent == secondExponent && (firstSignificand < secondSignificand ||
      (firstSignificand == secondSignificand && (firstTail < secondTail ||
        (firstTail == secondTail && first < second)))));
}`;return[m(e,{id:`${t}-distance`,operation:C,variant:`planar-squared-distance`,invocationCount:a,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`distances`,view:o,type:`f32`,access:`read_write`}],modules:[p],declarations:`${_}${u}${E}`,body:`
  let center = readPoint(index / SITE_COUNT);
  let other = readPoint(index % SITE_COUNT);
  // A zero distance sorts before every representable nonzero squared float32 difference.
  var key = vec3f(-1024.0, 0.0, 0.0);
  if (isFinitePoint(center) && isFinitePoint(other)) {
    key = squaredDistanceKey(center, other);
  }
  distances[distancesOffset + 4u * index] = key.x;
  distances[distancesOffset + 4u * index + 1u] = key.y;
  distances[distancesOffset + 4u * index + 2u] = key.z;
  distances[distancesOffset + 4u * index + 3u] = 0.0;`}),m(e,{id:`${t}-nearest`,operation:C,variant:`three-nearest-sites`,invocationCount:i,bindings:[{name:`distances`,view:o,type:`f32`,access:`read`},{name:`nearest`,view:s,type:`u32`,access:`read_write`}],declarations:f,body:`
  var included = siteBit(index);
  for (var rank = 1u; rank < min(4u, SITE_COUNT); rank++) {
    var closest = SITE_COUNT;
    for (var candidate = 0u; candidate < SITE_COUNT; candidate++) {
      if ((included & siteBit(candidate)) == 0u && isNearer(index, candidate, closest)) {
        closest = candidate;
      }
    }
    included |= siteBit(closest);
  }
  nearest[nearestOffset + index] = included;`}),m(e,{id:`${t}-priors`,operation:C,variant:`symmetric-neighborhood-rank-taper`,invocationCount:i,bindings:[{name:`distances`,view:o,type:`f32`,access:`read`},{name:`nearest`,view:s,type:`u32`,access:`read`},{name:`probabilities`,view:r.inclusionProbabilities,type:`f32`,access:`read`},...r.parameters?[{name:`parameters`,view:r.parameters,type:`u32`,access:`read`}]:[],{name:`neighbors`,view:c,type:`u32`,access:`read_write`},{name:`priors`,view:l,type:`f32`,access:`read_write`}],declarations:`${_}${d}${f}`,body:`
  var included = nearest[nearestOffset + index];
  for (var other = 0u; other < SITE_COUNT; other++) {
    if ((nearest[nearestOffset + other] & siteBit(index)) != 0u) { included |= siteBit(other); }
  }
  neighbors[neighborsOffset + index] = included;
  ${r.parameters?`if (index == 0u) {
    neighbors[neighborsOffset + SITE_COUNT] = parameters[parametersOffset];
  }`:``}
  let degree = countOneBits(included);
  var minimumProbability = 1.0;
  for (var column = 0u; column < SITE_COUNT; column++) {
    if ((included & siteBit(column)) == 0u) { continue; }
    let probability = probabilities[probabilitiesOffset + column];
    if (isUsableProbability(probability)) {
      minimumProbability = min(minimumProbability, probability);
    }
  }
  var rawWeights: array<f32, ${i}>;
  var weightSum = 0.0;
  for (var column = 0u; column < SITE_COUNT; column++) {
    if ((included & siteBit(column)) == 0u) { continue; }
    let probability = probabilities[probabilitiesOffset + column];
    if (!isUsableProbability(probability)) { continue; }
    var rank = 0u;
    for (var other = 0u; other < SITE_COUNT; other++) {
      if (other != column && (included & siteBit(other)) != 0u && isNearer(index, other, column)) {
        rank++;
      }
    }
    let weight = f32(degree - rank) * (minimumProbability / probability);
    rawWeights[column] = weight;
    weightSum += weight;
  }
  for (var column = 0u; column < SITE_COUNT; column++) {
    priors[priorsOffset + index * SITE_COUNT + column] = rawWeights[column] / max(1.0, weightSum);
  }`}),m(e,{id:`${t}-estimate`,operation:C,variant:`stevens-olsen-local-variance`,modules:[p],invocationCount:1,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`values`,view:r.values,type:`f32`,access:`read`},{name:`probabilities`,view:r.inclusionProbabilities,type:`f32`,access:`read`},{name:`neighbors`,view:c,type:`u32`,access:`read`},{name:`priors`,view:l,type:`f32`,access:`read`},{name:`variance`,view:r.output.variance,type:`f32`,access:`read_write`},{name:`validity`,view:r.output.validity,type:`u32`,access:`read_write`},{name:`invalidCount`,view:r.output.status.invalidCount,type:`u32`,access:`read_write`}],declarations:`${_}${g}${h(i)}${u}
${d}
${D}
fn siteBit(row: u32) -> u32 { return 1u << row; }
fn prior(row: u32, column: u32) -> f32 { return priors[priorsOffset + row * SITE_COUNT + column]; }
fn neighborhood(row: u32) -> u32 { return neighbors[neighborsOffset + row]; }
`,body:T(i,r.parameters!==void 0)})]}function T(e,t){return`
  variance[varianceOffset] = bitcast<f32>(0x7fc00000u | (index & 0u));
  validity[validityOffset] = 0u;
  var rejected = 0u;
  var census = true;
  var responseExponents: array<i32, ${e}>;
  for (var row = 0u; row < SITE_COUNT; row++) {
    let probability = probabilities[probabilitiesOffset + row];
    let response = values[valuesOffset + row];
    if (!isFinitePoint(readPoint(row)) || !isUsableProbability(probability) ||
        !isFiniteValue(response)) {
      rejected++;
      continue;
    }
    let responseParts = frexp(response);
    let probabilityParts = frexp(probability);
    let quotientExponent = responseParts.exp - probabilityParts.exp;
    // At exponent 128 the significand ratio must be strictly below one. The adjacent
    // float32 significands then guarantee it is at most 1 - 2^-24, the finite endpoint.
    if (response != 0.0 && (quotientExponent > 128 ||
        (quotientExponent == 128 && abs(responseParts.fract) >= probabilityParts.fract))) {
      rejected++;
      continue;
    }
    responseExponents[row] = select(quotientExponent, -512, response == 0.0);
    census = census && probability == 1.0;
  }
  invalidCount[invalidCountOffset] = rejected;
  if (rejected > 0u) { return; }
  ${t?`let populationCount = neighbors[neighborsOffset + SITE_COUNT];
  if (populationCount < SITE_COUNT || (census && populationCount != SITE_COUNT)) { return; }`:``}
  if (census) {
    variance[varianceOffset] = 0.0;
    validity[validityOffset] = 1u;
    return;
  }
  if (SITE_COUNT < 4u) { return; }

  // One pinned column potential per connected component removes exactly the nullspace of
  // D - A^T D^-1 A, where A is symmetric neighborhood incidence and D is the degree diagonal.
  var visited = 0u;
  var anchors = 0u;
  for (var start = 0u; start < SITE_COUNT; start++) {
    if ((visited & siteBit(start)) != 0u) { continue; }
    anchors |= siteBit(start);
    var component = siteBit(start);
    for (var expansion = 0u; expansion < SITE_COUNT; expansion++) {
      var expanded = component;
      for (var row = 0u; row < SITE_COUNT; row++) {
        if ((component & siteBit(row)) != 0u) { expanded |= neighborhood(row); }
      }
      if (expanded == component) { break; }
      component = expanded;
    }
    visited |= component;
  }

  var inverseDegree: array<f32, ${e}>;
  for (var row = 0u; row < SITE_COUNT; row++) {
    inverseDegree[row] = 1.0 / f32(countOneBits(neighborhood(row)));
  }
  // If x is the column potential, the least-squares change on edge (i,j) is
  // x[j] - mean(x[k] over neighbors of i). Eliminating the row potentials yields the system below.
  var matrix: array<f32, ${e*e}>;
  var potentials: array<f32, ${e}>;
  for (var row = 0u; row < SITE_COUNT; row++) {
    if ((anchors & siteBit(row)) != 0u) {
      matrix[row * SITE_COUNT + row] = 1.0;
      continue;
    }
    let rowNeighborhood = neighborhood(row);
    var priorColumnSum = 0.0;
    for (var other = 0u; other < SITE_COUNT; other++) {
      priorColumnSum += prior(other, row);
    }
    potentials[row] = 1.0 - priorColumnSum;
    for (var column = 0u; column <= row; column++) {
      if ((anchors & siteBit(column)) != 0u) { continue; }
      let sharedNeighbors = rowNeighborhood & neighborhood(column);
      var entry = select(0.0, f32(countOneBits(rowNeighborhood)), row == column);
      for (var other = 0u; other < SITE_COUNT; other++) {
        if ((sharedNeighbors & siteBit(other)) != 0u) { entry -= inverseDegree[other]; }
      }
      matrix[row * SITE_COUNT + column] = entry;
    }
  }
  var factor = factorDenseCholesky_${e}(&matrix, SITE_COUNT, false, 0.0);
  if (factor.status != 0u || !solveDenseCholesky_${e}(&matrix, &factor, &potentials)) { return; }

  var columnSums: array<f32, ${e}>;
  var estimate = getPlanarDistanceValue(0.0, 0);
  var magnitude = getPlanarDistanceValue(0.0, 0);
  for (var row = 0u; row < SITE_COUNT; row++) {
    let included = neighborhood(row);
    var meanPotential = 0.0;
    var scaleExponent = -512;
    for (var column = 0u; column < SITE_COUNT; column++) {
      if ((included & siteBit(column)) != 0u) {
        meanPotential += potentials[column] * inverseDegree[row];
        scaleExponent = max(scaleExponent, responseExponents[column]);
      }
    }
    // Scale each neighborhood on its own so a remote, high-magnitude component cannot erase
    // small contrasts here. Accumulate the resulting local variances with separate exponents.
    var rowSum = 0.0;
    var centeredMean = 0.0;
    var weights: array<f32, ${e}>;
    var differences: array<f32, ${e}>;
    for (var column = 0u; column < SITE_COUNT; column++) {
      if ((included & siteBit(column)) == 0u) { continue; }
      let weight = prior(row, column) + (potentials[column] - meanPotential);
      weights[column] = weight;
      rowSum += weight;
      columnSums[column] += weight;
      let difference = centeredWeightedResponse(column, row, scaleExponent);
      differences[column] = difference;
      centeredMean += weight * difference;
    }
    if (abs(rowSum - 1.0) > 0.0002) { return; }
    var neighborhoodEstimate = 0.0;
    var neighborhoodMagnitude = 0.0;
    for (var column = 0u; column < SITE_COUNT; column++) {
      if ((included & siteBit(column)) == 0u) { continue; }
      let contrast = differences[column] - centeredMean;
      let term = weights[column] * contrast * contrast;
      neighborhoodEstimate += term;
      neighborhoodMagnitude += abs(term);
    }
    if (!isFiniteValue(neighborhoodEstimate)) { return; }
    estimate = addPlanarDistanceValues(estimate,
      getPlanarDistanceValue(neighborhoodEstimate, 2 * scaleExponent));
    magnitude = addPlanarDistanceValues(magnitude,
      getPlanarDistanceValue(neighborhoodMagnitude, 2 * scaleExponent));
  }
  for (var column = 0u; column < SITE_COUNT; column++) {
    if (abs(columnSums[column] - 1.0) > 0.0002) { return; }
  }
  if (estimate.significand < 0.0) {
    let roundoff = multiplyPlanarDistanceValues(magnitude,
      getPlanarDistanceValue(${S}, 0));
    if (addPlanarDistanceValues(estimate, roundoff).significand < 0.0) { return; }
    estimate = getPlanarDistanceValue(0.0, 0);
  }
  if (estimate.exponent > 128) { return; }
  let restored = convertPlanarDistanceValue(estimate);
  if (isFiniteValue(restored)) {
    variance[varianceOffset] = restored;
    validity[validityOffset] = 1u;
  }`}var E=`
fn alignDistanceWords(words: vec2f, shift: i32) -> vec2f {
  if (shift < -110 || words.x == 0.0) { return vec2f(0.0); }
  return vec2f(ldexp(words.x, shift), ldexp(words.y, shift));
}
fn squaredAxisKey(first: f32, second: f32) -> vec3f {
  if (first == second) { return vec3f(-1024.0, 0.0, 0.0); }
  let scale = clamp(frexp(max(abs(first), abs(second))).exp, -126, 126);
  let difference = sub_fp64(vec2f(ldexp(first, -scale), 0.0),
    vec2f(ldexp(second, -scale), 0.0));
  if (difference.x == 0.0) { return vec3f(-1024.0, 0.0, 0.0); }
  let normalization = frexp(difference.x).exp;
  let words = alignDistanceWords(difference, -normalization);
  return vec3f(f32(2 * (scale + normalization)), mul_fp64(words, words));
}
fn squaredDistanceKey(first: vec2f, second: vec2f) -> vec3f {
  let horizontal = squaredAxisKey(first.x, second.x);
  let vertical = squaredAxisKey(first.y, second.y);
  let exponent = i32(max(horizontal.x, vertical.x));
  if (exponent == -1024) { return vec3f(-1024.0, 0.0, 0.0); }
  let sum = sum_fp64(alignDistanceWords(horizontal.yz, i32(horizontal.x) - exponent),
    alignDistanceWords(vertical.yz, i32(vertical.x) - exponent));
  let normalization = frexp(sum.x).exp;
  return vec3f(f32(exponent + normalization), alignDistanceWords(sum, -normalization));
}
`,D=`
fn scaleResponseSignificand(significand: f32, shift: i32) -> f32 {
  if (significand == 0.0 || shift < -110) { return 0.0; }
  return ldexp(significand, shift);
}
fn centeredWeightedResponse(row: u32, center: u32, scale: i32) -> f32 {
  let rowProbability = frexp(probabilities[probabilitiesOffset + row]);
  let centerProbability = frexp(probabilities[probabilitiesOffset + center]);
  let rowResponse = frexp(values[valuesOffset + row]);
  let centerResponse = frexp(values[valuesOffset + center]);
  let first = vec2f(scaleResponseSignificand(rowResponse.fract,
    rowResponse.exp - rowProbability.exp - scale), 0.0);
  let second = vec2f(scaleResponseSignificand(centerResponse.fract,
    centerResponse.exp - centerProbability.exp - scale), 0.0);
  let firstProbability = vec2f(rowProbability.fract, 0.0);
  let secondProbability = vec2f(centerProbability.fract, 0.0);
  // Equal significands admit subtraction before division even if the probabilities have
  // different binary exponents. Otherwise subtract extended-precision cross-products.
  if (firstProbability.x == secondProbability.x) {
    return div_fp64(sub_fp64(first, second), firstProbability).x;
  }
  let numerator = sub_fp64(mul_fp64(first, secondProbability),
    mul_fp64(second, firstProbability));
  return div_fp64(numerator, mul_fp64(firstProbability, secondProbability)).x;
}
`;function O(n,r){return e(n,r,{...t,metrics:[`native`],measure:`distance`})}var k=class{id;props;spatialContext;constructor(e){let t=r(e,[`id`,`spatialContext`,`positions`,`values`,`inclusionProbabilities`,`parameters`,`output`]),n=t.id??`spatial-sample-local-variance`,a=r(t.output,[`variance`,`validity`,`status`]),o=i(n,a.status,[`invalidCount`]),s=Object.freeze({...t,output:Object.freeze({...a,status:o})});this.id=n,this.spatialContext=O(n,s.spatialContext),l(s.positions,[`float32x2`],{id:n,contributor:`point-process`},`positions`);let p=s.positions.length;c(n,`positions rows`,p,1,32),s.parameters!==void 0&&f(n,`parameters`,s.parameters,[`uint32`],1),f(n,`values`,s.values,[`float32`],p),f(n,`inclusionProbabilities`,s.inclusionProbabilities,[`float32`],p),f(n,`output.variance`,a.variance,[`float32`],1),f(n,`output.validity`,a.validity,[`uint32`],1),f(n,`output.status.invalidCount`,o.invalidCount,[`uint32`],1);let m={"output.variance":a.variance,"output.validity":a.validity,"output.status.invalidCount":o.invalidCount};u(n,m,{positions:s.positions,values:s.values,inclusionProbabilities:s.inclusionProbabilities,parameters:s.parameters}),d(n,m,[Object.values(m)]),this.props=s}getCommandNodes(e){let{id:t,props:n}=this,r={positions:n.positions,values:n.values,inclusionProbabilities:n.inclusionProbabilities,parameters:n.parameters,"output.variance":n.output.variance,"output.validity":n.output.validity,"output.status.invalidCount":n.output.status.invalidCount};return s(t,e,Object.values(r)),a(e,t,r),o(e.device,t,`squared distance scratch`,n.positions.length**2*16,`reduce positions rows`),w(e,t,n)}},A=[.12,.64,.18,.79,.25,.6,.31,.73,.64,.6,.7,.78,.83,.7],j=[.75,.46],M=[.12,.15,.88,.42],N=[0,10],P=v({parameters:x,createInputs:({world:e})=>({positions:Float32Array.from([...A,j[0],1-j[1]],(t,n)=>n%2==0?t*e.width:t),responses:Float32Array.of(0,0,0,.25,.8,.8,.8,1.5),probabilities:new Float32Array(8)}),build(e,t){let n=e.upload(`positions`,`float32x2`,t.positions),r=e.upload(`values`,`float32`,t.responses),i=e.allocate(`inclusion-probabilities`,`float32`,r.length),a=e.allocate(`variance`,`float32`,1),o=e.allocate(`validity`,`uint32`,1),s=e.allocate(`invalid-count`,`uint32`,1);return e.graph.add(new k({positions:n.view,values:r.view,inclusionProbabilities:i.view,output:{variance:a.view,validity:o.view,status:{invalidCount:s.view}}})),{outputs:{positions:n,responses:r,variance:a,validity:o,invalidCount:s},update(e){t.responses[t.responses.length-1]=e.values,n.write(t.positions),r.write(t.responses),i.write(t.probabilities.fill(e.inclusionProbabilities))}}},interaction:{kind:`drag`,hint:`move sampled site`,rest:j,resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=Math.fround(Math.max(.07*r.width,Math.min(.93*r.width,e.x))),o=Math.fround(Math.max(.48,Math.min(.9,e.y))),s=t.positions.length-2,c=t.positions[s]!==a||t.positions[s+1]!==o;t.positions[s]=a,t.positions[s+1]=o;let l=i(n.variance)?.[0],u=i(n.validity)?.[0],d=i(n.invalidCount)?.[0],f=`Estimating design variance`;return u===1&&l!==void 0&&(f=`Design variance ${l.toFixed(2)}`),u===0&&(f=d?`Invalid sites ${d}`:`Variance unavailable`),{rerun:c,glyphs:[{shape:`crosshair`,at:[a,o]}],readout:f}}},draw:({outputs:e,world:t,theme:n})=>{let{grid:r,...i}=y({rectangle:b(t,M),y:{title:`Design variance`,range:N,ticks:[0,5,10]}});return[{layer:`dots`,context:!0,positions:e.positions,values:e.responses,range:[-.5,2],radius:5},{layer:`text`,...r},{layer:`chart`,kind:`bars`,values:e.variance,range:N,rectangle:M,color:[...n.categories[0],1]},{layer:`text`,...i}]},caption:`Design variance for a synthetic survey stratum with eight observed sites.`});export{P as default};