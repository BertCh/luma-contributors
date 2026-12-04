import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{s as n,t as r,u as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as a,_ as o,j as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as l,t as u}from"./float32-values-tgmhwQkW.js";import{c as d,o as f}from"./spatial-weights-PUAK1p6Y.js";import{t as p}from"./spatial-autocorrelation-kernels-Ugacgch5.js";import{t as m}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{o as g,u as _}from"./spatial-weights-loss-CW3ZOBX8.js";import{t as v}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as y}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as b}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as x}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{r as S}from"./analysis-validation-error-CvcPbFHS.js";import{n as C}from"./define-run-CmSjKmXo.js";import{f as w,o as T}from"./inputs-whB07slW.js";import{c as E}from"./text-fVlFSh6m.js";import{M as D,N as O}from"./pointer-overlay-BrluZLp7.js";import{Ji as k}from"./entry-preview-BpX85BBF.js";import{_ as A,a as j,m as M,w as N,y as P}from"./weights-D9RRnpbk.js";var F=[`unresolvedCount`,`invalidCount`,`approximation`],I=[`iterationLimitReached`,`converged`],L=[`overflow`,`candidateOverflow`];function R(e){if(e)return t(e,[...L,...I,`complete`,`requiredCount`,...F,`count`,`iterationCount`,`uncertainCount`])}function z(e,t,n,r=``){for(let i of F)S(e,n?.[i]===void 0,`${t}.${i} must be omitted; received a status view. Pass the producer's overflow and candidateOverflow for capacity loss${r}. Verify the CSR is complete before omitting this view`)}function B(e,t,n,r=I){for(let i of r)S(e,n?.[i]===void 0,`${t}.${i} must be omitted; received a child status binding. Supply an aggregate weights.status.${i} covering the entire matrix instead`)}function V(e,t,n){z(e,t,n,`, and outer iterationLimitReached and converged for stopping`),S(e,n?.requiredCount===void 0,`${t}.requiredCount must be omitted; received a status view. Supply overflow and candidateOverflow for capacity loss and retain requiredCount for capacity planning`),S(e,n?.complete===void 0,`${t}.complete is unsupported; use computeNeighborhoodSummaryOnCPU with the intact CPU producer result, or verify the CSR is complete before omitting this view and retain any overflow and candidateOverflow views`)}var H=`GPUNeighborhoodSummary`,U=`
fn getScaledWeightedMean(row: u32, begin: u32, visits: u32, scale: f32, weightExponent: i32) -> f32 {
  var relativeWeightSum = 0.0;
  var productSum = 0.0;
  var productExponent = 0i;
  var minimum = bitcast<f32>(0x7f7fffffu);
  var maximum = -minimum;
  for (var visit = 0u; visit < visits; visit++) {
    let member = getMember(row, begin, visit, scale);
    if (!member.valid || member.weight <= 0.0) {
      continue;
    }
    relativeWeightSum += ldexp(member.weight, -weightExponent);
    let value = values[valuesOffset + member.row];
    minimum = min(minimum, value);
    maximum = max(maximum, value);
    if (value == 0.0) {
      continue;
    }
    // Decompose each product before aligning the sum. A small weight on a large value
    // can contribute even if dividing that weight by the largest weight would lose it.
    let valueParts = frexp(value);
    let weightParts = frexp(member.weight);
    let memberExponent = valueParts.exp + weightParts.exp;
    if (productSum == 0.0) {
      productExponent = memberExponent;
    } else if (memberExponent > productExponent) {
      productSum = ldexp(productSum, productExponent - memberExponent);
      productExponent = memberExponent;
    }
    productSum += ldexp(valueParts.fract * weightParts.fract, memberExponent - productExponent);
  }
  if (relativeWeightSum == 0.0) { return 0.0; }
  if (productSum == 0.0) { return clamp(productSum, minimum, maximum); }
  let numerator = frexp(productSum);
  let denominator = frexp(relativeWeightSum);
  let quotient = frexp(numerator.fract / denominator.fract);
  let exponent = numerator.exp - denominator.exp + productExponent - weightExponent + quotient.exp;
  // Compare at the quotient's exponent so restoring it cannot overflow. A bound with a
  // larger exponent already has magnitude at least one at this scale, so cap its shift.
  let lower = frexp(minimum);
  let upper = frexp(maximum);
  if (quotient.fract < ldexp(lower.fract, min(lower.exp - exponent, 1i))) { return minimum; }
  if (quotient.fract > ldexp(upper.fract, min(upper.exp - exponent, 1i))) { return maximum; }
  return ldexp(quotient.fract, exponent);
}
`,W=`
${x}
fn getWeightedDeviation(row: u32, begin: u32, visits: u32, scale: f32, anchor: f32) -> f32 {
  var weightSum = PlanarDistanceValue(0.0, 0);
  var centeredSum = PlanarDistanceValue(0.0, 0);
  for (var visit = 0u; visit < visits; visit++) {
    let member = getMember(row, begin, visit, scale);
    if (!member.valid || member.weight <= 0.0) { continue; }
    let weight = getPlanarDistanceValue(member.weight, 0);
    let centered = getPlanarDistanceDifference(values[valuesOffset + member.row], anchor);
    weightSum = addPlanarDistanceValues(weightSum, weight);
    centeredSum = addPlanarDistanceValues(centeredSum, multiplyPlanarDistanceValues(weight, centered));
  }
  let mean = getPlanarDistanceValue(centeredSum.significand / weightSum.significand,
    centeredSum.exponent - weightSum.exponent);
  var squares = PlanarDistanceValue(0.0, 0);
  for (var visit = 0u; visit < visits; visit++) {
    let member = getMember(row, begin, visit, scale);
    if (!member.valid || member.weight <= 0.0) { continue; }
    let centered = getPlanarDistanceDifference(values[valuesOffset + member.row], anchor);
    let deviation = addPlanarDistanceValues(centered, negatePlanarDistanceValue(mean));
    let square = multiplyPlanarDistanceValues(deviation, deviation);
    let weighted = multiplyPlanarDistanceValues(getPlanarDistanceValue(member.weight, 0), square);
    squares = addPlanarDistanceValues(squares, weighted);
  }
  let exponent = squares.exponent - weightSum.exponent;
  let odd = exponent & 1i;
  let significand = squares.significand / weightSum.significand;
  return convertPlanarDistanceValue(
    getPlanarDistanceValue(sqrt(significand * f32(1i + odd)), (exponent - odd) / 2i));
}

fn getDeviationValue(value: f32, exponent: i32) -> f32 {
  if (exponent > 0) {
    return ldexp(value, -exponent);
  }
  return value;
}
`,G=4294967295,K=[`count`,`weightSum`,`sum`,`mean`,`min`,`max`,`standardDeviation`,`median`],q=class{id;props;weightsLossViews;constructor(e){let{status:t,chunks:n,...r}=e.weights;e={...e,statistics:e.statistics?[...e.statistics]:void 0,weights:{...r,...n===void 0?{}:{chunks:n},information:e.weights.information?{...e.weights.information}:void 0,status:R(t)},output:{...e.output,status:e.output.status?{...e.output.status}:void 0}};let i=e.id??`neighborhood-summary`;this.id=i,this.props=e,V(i,`weights.status`,e.weights.status);let a=d(i,e.weights),u=e.statistics??[];for(let e of u)if(!K.includes(e))throw Error(`${i} unknown statistic ${e}`);if(new Set(u).size!==u.length)throw Error(`${i} statistics must not repeat`);let{output:f}=e,p=!!(f.modes||f.entropy);if(u.length===0&&!p)throw Error(`${i} requests no statistic`);if(u.length>0){if(!e.values||!f.table)throw Error(`${i} statistics require values and output.table`);if(l(e.values,`${i} values`)!==a)throw Error(`${i} values needs one row per weights row`);if(s(f.table,[`float32`],`${i} output.table`),f.table.length!==a*u.length)throw Error(`${i} output.table needs rows * statistics.length values`)}else if(f.table||e.values)throw Error(`${i} values and output.table require statistics`);let m=f.status?.overflow;if(u.includes(`median`)&&!m)throw Error(`${i} median requires output.status.overflow`);if(m&&(s(m,[`uint32`],`${i} output.status.overflow`),m.length<1))throw Error(`${i} output.status.overflow needs one row`);if(o(i,`maximumNeighbors`,e.maximumNeighbors??32,1,64),p){if(!e.categories)throw Error(`${i} modes and entropy require categories`);if(s(e.categories,[`uint32`],`${i} categories`),e.categories.length!==a)throw Error(`${i} categories needs one row per weights row`)}if(f.modes&&(s(f.modes,[`uint32`],`${i} output.modes`),f.modes.length!==a))throw Error(`${i} output.modes needs one row per weights row`);if(f.entropy&&(s(f.entropy,[`float32`],`${i} output.entropy`),f.entropy.length!==a))throw Error(`${i} output.entropy needs one row per weights row`);if(e.mask&&(s(e.mask,[`uint32`],`${i} mask`),e.mask.length!==a))throw Error(`${i} mask needs one row per weights row`);let g=n?.map((e,t)=>{let n=R(e.weights.status),r=`weights.chunks[${t}].weights.status`;return V(i,r,n),B(i,r,n),{weights:{status:n}}}),v=_(i,[{status:e.weights.status,chunks:g}]);this.weightsLossViews=Object.freeze([...v]);for(let t of I){let n=e.weights.status?.[t];n&&(s(n,[`uint32`],`${i} weights.status.${t}`),o(i,`weights.status.${t} length`,n.length,1))}let y=e.focalWeight??1;if(!Number.isFinite(Math.fround(y))||y<0)throw Error(`${i} focalWeight must round to a finite non-negative float32`);h(i,{...f,status:void 0,...f.status}),c(i,[f.table,m,f.modes,f.entropy],[e.weights.offsets,e.weights.neighbors,e.weights.weights,...v,...Object.values(e.weights.status??{}),e.values,e.categories,e.mask])}getCommandNodes(t){let{id:o,props:s}=this,{weights:c,mask:l,output:d}=s;m(t,o,{...s,weights:{...c,chunks:void 0},weightsLossViews:this.weightsLossViews}),a(o,t,[c.offsets,c.neighbors,c.weights,...this.weightsLossViews,...Object.values(c.status??{}),s.values,s.categories,l,d.table,d.status?.overflow,d.modes,d.entropy]);let h=c.offsets.length-1,_=s.statistics??[],x=!!s.includeFocal,S=this.weightsLossViews.length?e(t,`${o}-weights-loss`,`uint32`,1):void 0,C=S,w=f(c),T=s.maximumNeighbors??32,E=`const ROWS: u32 = ${h}u;
const CAPACITY: u32 = ${c.neighbors.length}u;
const FOCAL_COUNT: u32 = ${+!!x}u;
const FOCAL_WEIGHT: f32 = ${i(s.focalWeight??1)};
${p}
fn getMemberRange(row: u32) -> vec2<u32> {
  let begin = min(offsets[offsetsOffset + row], CAPACITY);
  let end = min(offsets[offsetsOffset + row + 1u], CAPACITY);
  return vec2<u32>(begin, max(end, begin));
}`,D=e=>l?`mask[maskOffset + ${e}] != 0u`:`true`,O=(e,t=!1)=>`
struct Member {
  row: u32,
  weight: ${t?`vec2<f32>`:`f32`},
  valid: bool
}
fn getMember(row: u32, begin: u32, visit: u32, scale: ${t?`vec2<f32>`:`f32`}) -> Member {
  var member = Member(row, ${t?`vec2<f32>(FOCAL_WEIGHT, 0.0)`:`FOCAL_WEIGHT`}, false);
  if (visit >= FOCAL_COUNT) {
    let slot = begin + visit - FOCAL_COUNT;
    member.row = neighbors[neighborsOffset + slot];
    member.weight = ${t?`vec2<f32>(weights[weightsOffset + slot], 0.0)`:`weights[weightsOffset + slot]`};
    // Only active slots are members: another row with a positive weight.
    if (member.row >= ROWS || member.row == row || !(${t?`member.weight.x`:`member.weight`} > 0.0)) {
      return member;
    }
    ${t?``:`member.weight = member.weight * scale;`}
  }
  ${t&&w?`else if (scale.x > 0.0) {
    // The focal mass and competing category masses retain the same two-lane precision.
    let product = getRoundedDifference(FOCAL_WEIGHT * scale.x, 0.0, offsets[offsetsOffset]);
    let remainder = getMultiplicationRoundingError(FOCAL_WEIGHT, scale.x, product);
    member.weight = addCategoryMass(vec2<f32>(product, remainder),
      vec2<f32>(FOCAL_WEIGHT * scale.y, 0.0), offsets[offsetsOffset]);
  }`:``}
  member.valid = ${D(`member.row`)} && ${e(`member.row`)};
  return member;
}
// Valid slot-weight mass for categories, its reciprocal for numeric values (1 for raw weights).
fn getRowScale(row: u32, begin: u32, visits: u32) -> ${t?`vec2<f32>`:`f32`} {
  ${w?`var sum = ${t?`vec2<f32>(0.0)`:`0.0`};
  for (var visit = FOCAL_COUNT; visit < visits; visit++) {
    let member = getMember(row, begin, visit, ${t?`vec2<f32>(1.0, 0.0)`:`1.0`});
    if (member.valid) {
      ${t?`sum = addCategoryMass(sum, member.weight, offsets[offsetsOffset]);`:`sum += member.weight;`}
    }
  }
  return ${t?`sum`:`select(0.0, 1.0 / sum, sum > 0.0)`};`:`return ${t?`vec2<f32>(1.0, 0.0)`:`1.0`};`}
}`,k=S?g(t,`${o}-weights-loss`,this.weightsLossViews,S):[],A=[[`overflow`,S],[`iterationLimitReached`,c.status?.iterationLimitReached],[`converged`,c.status?.converged]].flatMap(([e,t])=>t?[[e,t]]:[]);if(A.some(([e])=>e!==`overflow`)&&(C=e(t,`${o}-input-incomplete`,`uint32`,1),k.push(n(t,{id:`${o}-input-completeness`,operation:H,variant:`input-completeness`,invocationCount:1,bindings:[...A.map(([e,t])=>({name:e,view:t,type:`u32`,access:`read`})),{name:`incomplete`,view:C,type:`u32`,access:`read_write`}],body:`incomplete[incompleteOffset] = select(0u, 1u, ${A.map(([e])=>`${e}[${e}Offset] ${e===`converged`?`==`:`!=`} 0u`).join(` || `)});`}))),d.status?.overflow&&!_.includes(`median`)&&k.push(r(t,{id:`${o}-overflow-clear`,operation:H,view:d.status.overflow,type:`u32`,value:`0u`,componentCount:1})),_.length>0){let e=u(t,`${o}-values`,s.values);k.push(...e.nodes);let i=e.view,a=d.table,f=_.length,p=_.includes(`mean`),m=_.includes(`standardDeviation`),g=_.includes(`median`),y=p||m,b=p||_.includes(`sum`),x=[{name:`offsets`,view:c.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:c.neighbors,type:`u32`,access:`read`},{name:`weights`,view:c.weights,type:`f32`,access:`read`},{name:`values`,view:i,type:`f32`,access:`read`},...l?[{name:`mask`,view:l,type:`u32`,access:`read`}]:[],{name:`output`,view:a,type:`f32`,access:`read_write`},...C?[{name:`truncation`,view:C,type:`u32`,access:`read`}]:[]];g&&(x.push({name:`overflow`,view:d.status.overflow,type:`atomic<u32>`,access:`read_write`}),k.push(r(t,{id:`${o}-overflow-clear`,operation:H,view:d.status.overflow,type:`u32`,value:`0u`,componentCount:1})));let S=e=>{switch(e){case`count`:return`f32(count)`;case`weightSum`:return`weightSum`;case`sum`:return`weightedSum`;case`mean`:return`select(nan, mean, maximumMemberWeight > 0.0)`;case`min`:return`select(nan, minimum, count > 0u)`;case`max`:return`select(nan, maximum, count > 0u)`;case`standardDeviation`:return`select(nan, standardDeviation, maximumMemberWeight > 0.0)`;default:return`median`}},w=_.map((e,t)=>`output[outputOffset + index * ${f}u + ${t}u] = ${e===`count`?`0.0`:`nan`};`).join(`
    `),A=_.map((e,t)=>`output[outputOffset + index * ${f}u + ${t}u] = nan;`).join(`
    `),j=_.map((e,t)=>`output[outputOffset + index * ${f}u + ${t}u] = ${S(e)};`).join(`
    `);k.push(n(t,{id:`${o}-numeric`,operation:H,variant:_.join(`-`),bindings:x,invocationCount:h,declarations:`${E}
${v}
const MAXIMUM_NEIGHBORS: u32 = ${T}u;
${O(e=>`isFiniteFloat(values[valuesOffset + ${e}])`)}
${p?U:``}
${m?W:``}`,body:`let nan = getQuietNaN(index);
  if (!(${D(`index`)})) {
    ${w}
    return;
  }
  ${C?`// Truncated weights: no statistic from them is trustworthy.
  if (truncation[truncationOffset] != 0u) {
    ${A}
    return;
  }`:``}
  let range = getMemberRange(index);
  let visits = range.y - range.x + FOCAL_COUNT;
  let scale = getRowScale(index, range.x, visits);
  var count = 0u;
  var weightSum = 0.0;
  ${b?`var weightedSum = 0.0;`:``}
  ${m?`var anchor = 0.0;
  var hasAnchor = false;
  var heaviestAnchor = 0.0;`:``}
  ${y?`var maximumMemberWeight = 0.0;
  var maximumMemberMagnitude = 0.0;
  var minimumMemberWeight = bitcast<f32>(0x7f7fffffu);
  var minimumMemberMagnitude = bitcast<f32>(0x7f7fffffu);`:``}
  var minimum = bitcast<f32>(0x7f7fffffu);
  var maximum = -bitcast<f32>(0x7f7fffffu);
  ${g?`var sorted: array<f32, ${T}>;`:``}
  for (var visit = 0u; visit < visits; visit++) {
    let member = getMember(index, range.x, visit, scale);
    if (!member.valid) {
      continue;
    }
    let value = values[valuesOffset + member.row];
    ${y?`if (member.weight > 0.0) {
      ${m?`if (!hasAnchor) { anchor = value; hasAnchor = true; }
      if (member.weight > maximumMemberWeight) { heaviestAnchor = value; }`:``}
      maximumMemberWeight = max(maximumMemberWeight, member.weight);
      maximumMemberMagnitude = max(maximumMemberMagnitude, abs(value));
      minimumMemberWeight = min(minimumMemberWeight, member.weight);
      if (value != 0.0) { minimumMemberMagnitude = min(minimumMemberMagnitude, abs(value)); }
    }`:``}
    weightSum += member.weight;
    ${b?`weightedSum += member.weight * value;`:``}
    minimum = min(minimum, value);
    maximum = max(maximum, value);
    ${g?`if (count < MAXIMUM_NEIGHBORS) {
      var position = count;
      loop {
        if (position == 0u || sorted[position - 1u] <= value) {
          break;
        }
        sorted[position] = sorted[position - 1u];
        position--;
      }
      sorted[position] = value;
    }`:``}
    count++;
  }
  ${y?`// Upper bounds in powers of two, with headroom for additions in member order.
  let weightExponent = i32((bitcast<u32>(maximumMemberWeight) >> 23u) & 255u) - 126;
  let valueExponent = i32((bitcast<u32>(maximumMemberMagnitude) >> 23u) & 255u) - 126;
  let countExponent = i32((bitcast<u32>(f32(count)) >> 23u) & 255u) - 126;
  let minimumWeightExponent = i32((bitcast<u32>(minimumMemberWeight) >> 23u) & 255u) - 127;
  let minimumValueExponent = i32((bitcast<u32>(minimumMemberMagnitude) >> 23u) & 255u) - 127;`:``}
  ${p?`var mean = nan;
  if (weightExponent + max(valueExponent, 0) + countExponent > 126 ||
      minimumWeightExponent + minimumValueExponent < -126) {
    mean = getScaledWeightedMean(index, range.x, visits, scale, weightExponent);
  } else {
    mean = weightedSum / weightSum;
  }`:``}
  ${m?`// Allow two additional bits for differences and leave headroom for the sum of squares.
  let deviationExponent = max(0, valueExponent + 2 - (126 - countExponent) / 2);
  // The smallest spacing between packed members can be 24 bits below their magnitudes.
  // Include the relative weight and the denominator when bounding the weighted squares.
  let minimumRelativeWeightExponent = minimumWeightExponent - weightExponent;
  let minimumSquareExponent = minimumRelativeWeightExponent
    + 2 * (minimumValueExponent - 24 - deviationExponent) - countExponent;
  var standardDeviation = nan;
  if (maximumMemberWeight > 0.0 &&
      (minimumRelativeWeightExponent < -126 || minimumSquareExponent < -126)) {
    standardDeviation = getWeightedDeviation(index, range.x, visits, scale, heaviestAnchor);
  } else {
    let scaledAnchor = getDeviationValue(anchor, deviationExponent);
    // ldexp avoids a reciprocal of a huge weight, which Metal may flush to zero.
    var relativeSum = 0.0;
    var relativeWeightSum = 0.0;
    var squares = 0.0;
    for (var visit = 0u; visit < visits; visit++) {
      let member = getMember(index, range.x, visit, scale);
      if (member.valid && member.weight > 0.0) {
        let relativeWeight = ldexp(member.weight, -weightExponent);
        relativeWeightSum += relativeWeight;
        let value = getDeviationValue(values[valuesOffset + member.row], deviationExponent);
        relativeSum += relativeWeight * getRoundedDifference(value, scaledAnchor, offsets[offsetsOffset]);
      }
    }
    let relativeMean = relativeSum / relativeWeightSum;
    for (var visit = 0u; visit < visits; visit++) {
      let member = getMember(index, range.x, visit, scale);
      if (member.valid && member.weight > 0.0) {
        let value = getDeviationValue(values[valuesOffset + member.row], deviationExponent);
        let centered = getRoundedDifference(value, scaledAnchor, offsets[offsetsOffset]);
        let deviation = getRoundedDifference(centered, relativeMean, offsets[offsetsOffset]);
        squares += ldexp(member.weight, -weightExponent) * deviation * deviation;
      }
    }
    standardDeviation = sqrt(squares / relativeWeightSum);
    if (deviationExponent > 0) {
      standardDeviation = ldexp(standardDeviation, deviationExponent);
    }
  }`:``}
  ${g?`var median = nan;
  if (count > MAXIMUM_NEIGHBORS) {
    atomicMax(&overflow[overflowOffset], 1u);
  } else if (count > 0u) {
    let middle = count / 2u;
    if ((count & 1u) == 1u) { median = sorted[middle]; }
    else if (max(abs(sorted[middle - 1u]), abs(sorted[middle])) > 1.5e38) {
      // offsets[0] is the CSR's runtime zero; the XOR prevents Metal reassociating
      // the two half-values back into an overflowing sum before division by two.
      let firstHalf = bitcast<f32>(bitcast<u32>(0.5 * sorted[middle - 1u]) ^ offsets[offsetsOffset]);
      median = firstHalf + 0.5 * sorted[middle];
    } else { median = 0.5 * (sorted[middle - 1u] + sorted[middle]); }
  }`:``}
  ${j}`}))}if(d.modes||d.entropy){let e=[{name:`offsets`,view:c.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:c.neighbors,type:`u32`,access:`read`},{name:`weights`,view:c.weights,type:`f32`,access:`read`},{name:`categories`,view:s.categories,type:`u32`,access:`read`},...l?[{name:`mask`,view:l,type:`u32`,access:`read`}]:[],...d.modes?[{name:`modes`,view:d.modes,type:`u32`,access:`read_write`}]:[],...d.entropy?[{name:`entropy`,view:d.entropy,type:`f32`,access:`read_write`}]:[],...C?[{name:`truncation`,view:C,type:`u32`,access:`read`}]:[]];k.push(n(t,{id:`${o}-categorical`,operation:H,variant:`categorical${d.modes?`-mode`:``}${d.entropy?`-entropy`:``}`,bindings:e,invocationCount:h,declarations:`${E}
${v}
${y}
${b}
const NO_MODE: u32 = ${G}u;
const MAXIMUM_NEIGHBORS: u32 = ${T}u;
fn addCategoryMass(total: vec2<f32>, value: vec2<f32>, zero: u32) -> vec2<f32> {
  let next = getRoundedDifference(total.x + value.x, 0.0, zero);
  let remainder = total.y + value.y + getAdditionRoundingError(total.x, value.x, next);
  let high = getRoundedDifference(next + remainder, 0.0, zero);
  return vec2<f32>(high, getAdditionRoundingError(next, remainder, high));
}
fn isGreaterMass(first: vec2<f32>, second: vec2<f32>) -> bool {
  return first.x > second.x || (first.x == second.x && first.y > second.y);
}
// Sum raw category masses before a common normalization. Focal mass is converted
// into the same units, preserving exact ties between differently partitioned slots.
${O(e=>`categories[categoriesOffset + ${e}] != NO_MODE`,!0)}`,body:`let nan = getQuietNaN(index);
  if (!(${D(`index`)})) {
    ${d.modes?`modes[modesOffset + index] = NO_MODE;`:``}
    ${d.entropy?`entropy[entropyOffset + index] = nan;`:``}
    return;
  }
  ${C?`// Truncated weights: no statistic from them is trustworthy.
  if (truncation[truncationOffset] != 0u) {
    ${d.modes?`modes[modesOffset + index] = NO_MODE;`:``}
    ${d.entropy?`entropy[entropyOffset + index] = nan;`:``}
    return;
  }`:``}
  let range = getMemberRange(index);
  let visits = range.y - range.x + FOCAL_COUNT;
  let scale = getRowScale(index, range.x, visits);
  // Decode the members once. Up to MAXIMUM_NEIGHBORS of them are kept in private arrays so the
  // quadratic frequency scan below reads registers instead of re-decoding every member (four
  // global loads) for every pair; larger rows take the unbounded decoding scan.
  var memberCategories: array<u32, ${T}>;
  var memberWeights: array<vec2<f32>, ${T}>;
  var memberCount = 0u;
  var weightSum = vec2<f32>(0.0);
  for (var visit = 0u; visit < visits; visit++) {
    let member = getMember(index, range.x, visit, scale);
    if (member.valid) {
      weightSum = addCategoryMass(weightSum, member.weight, offsets[offsetsOffset]);
      if (memberCount < MAXIMUM_NEIGHBORS) {
        memberCategories[memberCount] = categories[categoriesOffset + member.row];
        memberWeights[memberCount] = member.weight;
      }
      memberCount++;
    }
  }
  var bestCategory = NO_MODE;
  var bestFrequency = vec2<f32>(-1.0, 0.0);
  var entropyTotal = 0.0;
  if (memberCount <= MAXIMUM_NEIGHBORS) {
    for (var member = 0u; member < memberCount; member++) {
      let category = memberCategories[member];
      // Frequency of this category, summed in member order, at its first occurrence only.
      var frequency = vec2<f32>(0.0);
      var firstOccurrence = true;
      for (var other = 0u; other < memberCount; other++) {
        if (memberCategories[other] == category) {
          if (other < member) {
            firstOccurrence = false;
            break;
          }
          frequency = addCategoryMass(frequency, memberWeights[other], offsets[offsetsOffset]);
        }
      }
      if (!firstOccurrence) {
        continue;
      }
      if (isGreaterMass(frequency, bestFrequency) || (all(frequency == bestFrequency) && category < bestCategory)) {
        bestFrequency = frequency;
        bestCategory = category;
      }
      if (frequency.x > 0.0) {
        let share = (frequency.x + frequency.y) / (weightSum.x + weightSum.y);
        entropyTotal -= share * log(share);
      }
    }
  } else {
    for (var visit = 0u; visit < visits; visit++) {
      let member = getMember(index, range.x, visit, scale);
      if (!member.valid) {
        continue;
      }
      let category = categories[categoriesOffset + member.row];
      // Frequency of this category, summed in member order, at its first occurrence only.
      var frequency = vec2<f32>(0.0);
      var firstOccurrence = true;
      for (var other = 0u; other < visits; other++) {
        let candidate = getMember(index, range.x, other, scale);
        if (candidate.valid && categories[categoriesOffset + candidate.row] == category) {
          if (other < visit) {
            firstOccurrence = false;
            break;
          }
          frequency = addCategoryMass(frequency, candidate.weight, offsets[offsetsOffset]);
        }
      }
      if (!firstOccurrence) {
        continue;
      }
      if (isGreaterMass(frequency, bestFrequency) || (all(frequency == bestFrequency) && category < bestCategory)) {
        bestFrequency = frequency;
        bestCategory = category;
      }
      if (frequency.x > 0.0) {
        let share = (frequency.x + frequency.y) / (weightSum.x + weightSum.y);
        entropyTotal -= share * log(share);
      }
    }
  }
  ${d.modes?`modes[modesOffset + index] = bestCategory;`:``}
  ${d.entropy?`entropy[entropyOffset + index] = select(nan, entropyTotal, weightSum.x > 0.0);`:``}`}))}return k}},J=[`count`,`weightSum`,`sum`,`mean`,`min`,`max`,`standardDeviation`,`median`],Y=[e=>[0,e+1],e=>[0,e+1],e=>[0,e+1],()=>[0,1],()=>[0,1],()=>[0,1],()=>[0,.5],()=>[0,1]],X=C({parameters:k,caption:`Input values (left) and one statistic of each neighborhood (right).`,createInputs:({random:e,world:t})=>{let n={width:t.width/2,height:t.height},r=P(w(e,n,260,.35),n),i=Array.from(r.values.keys()).sort((e,t)=>r.values[e]-r.values[t]),a=new Float32Array(r.count);return i.forEach((e,t)=>{a[e]=t/(r.count-1)}),{world:t,...r,values:a,index:O(r.positions),focus:{row:-1}}},build(e,t,n){let{world:r}=t,i=Float32Array.from(t.positions,(e,t)=>t%2==0?e+r.width/2:e),a=e.upload(`positions`,`float32x2`,t.positions),o=e.upload(`shifted-positions`,`float32x2`,i),s=e.upload(`values`,`float32`,t.values),c=N(e,`neighbors`,T(t.positions,n.k)),l=e.allocate(`table`,`float32`,t.count*J.length),u=e.allocate(`overflow`,`uint32`,1);return e.graph.add(new q({weights:c.input,values:s.view,statistics:J,includeFocal:n.includeFocal===1,output:{table:l.view,status:{overflow:u.view}}})),{outputs:{positions:a,shifted:o,sourceValues:s,columns:J.map((n,r)=>j(e,`summary`,l,J.length,r,t.count)),weights:c}}},rebuildOn:[`includeFocal`,`k`],interaction:{kind:`probe`,hint:`hover a point`,rest:[.25,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=t.world.width/2,o=e.x>a?e.x-a:e.x,s=D(t.index,o,e.y,t.focus.row);t.focus.row=s;let c=A(i,n.weights,s),l=i(n.columns[r.statistic]);if(s<0||!c||!l)return{};let u=[t.positions[s*2],t.positions[s*2+1]],d=[u[0]+a,u[1]];return{focus:s,glyphs:[{shape:`ring`,at:u,radius:.02},{shape:`ring`,at:d,radius:.02},...M(t.positions,c).flatMap(e=>{let t=[e[0]+a,e[1]];return[{shape:`line`,from:u,to:e},{shape:`dot`,at:e},{shape:`line`,from:d,to:t,dashed:!0},{shape:`dot`,at:t}]})],readout:`${J[r.statistic]} of ${c.length} neighbors ${l[s].toFixed(2)} (own ${t.values[s].toFixed(2)})`}}},draw:({inputs:e,outputs:t,values:n})=>[{layer:`dots`,positions:t.positions,values:t.sourceValues,ramp:`sequential`,range:[0,1],radius:4.5},{layer:`dots`,positions:t.shifted,values:t.columns[n.statistic],ramp:`sequential`,range:Y[n.statistic](n.k),radius:4.5},{layer:`text`,...E({labels:[{text:`input value`,at:[e.world.width/4,e.world.height],offset:[0,-12],role:`title`,priority:5},{text:`${J[n.statistic]} of ${n.k} nearest`,at:[e.world.width*3/4,e.world.height],offset:[0,-12],role:`title`,priority:5}]})}]});export{X as default};